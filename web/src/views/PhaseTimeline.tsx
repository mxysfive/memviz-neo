import { stageLanes, firstVisible, indexUsage } from "../compute/regions";
import { RegionMarks } from "./RegionMarks";
import { blockLabel } from "./canvasLabel";
import { useRef, useEffect, useCallback, useMemo, useState } from "react";
import type {
  TimelineData,
  TimelineAlloc,
} from "../types/timeline";
import type { FrameRecord } from "../types/snapshot";
import { STRIP_FLOATS } from "../types/timeline";
import { formatBytes, formatTopFrame } from "../utils";
import { useDataStore } from "../stores/dataStore";
import { eventIdxAt } from "../compute/eventTimes";
import { buildStripIndex } from "../compute/stripIndex";
import { initGL, uploadStrips, drawStrips, type GLState } from "./glRenderer";
import { useNavigation } from "./phaseTimeline/useNavigation";
import { drawRuler, drawSelectionRect, type Ruler, type RulerType } from "./phaseTimeline/overlays";

import type { Anomaly } from "../compute";

interface Props {
  data: TimelineData;
  allocs: TimelineAlloc[];
  anomalies: Anomaly[];
  width: number;
  height: number;
  currentRank: number;
  /** Optional shared ref so sibling views (SegmentTimeline) pan in lockstep. */
  viewRangeRef?: React.MutableRefObject<[number, number]>;
}

const ANOMALY_COLORS: Record<string, string> = {
  pending_free: "#f87171",
  leak: "#fbbf24",
};
const FLAG_SIZE = 8;
// Cap flags drawn on the timeline to avoid visual overload.
// The panel still shows all anomalies. Sorted by severity, so we keep the worst.
const TIMELINE_FLAG_LIMIT = 40;

import {
  COLOR_BG,
  COLOR_GRID,
  COLOR_AXIS,
  COLOR_AXIS_DIM,
  COLOR_ACCENT,
  COLOR_PEAK,
  FONT_MONO,
  FONT_MONO_SM,
  FONT_DISPLAY_SM,
} from "./theme";

const ROW = 21;
const DOUBLE_CLICK_RESET_MS = 220;
const DOUBLE_CLICK_RESET_PX = 4;

type StoredRuler =
  | { id: number; type: "vertical"; xFrac: number; bStart: number; bEnd: number }
  | { id: number; type: "horizontal"; yFrac: number; tStart: number; tEnd: number };

interface RulerHit {
  id: number;
  close: boolean;
}

function normalizeStackTerms(raw: string): string[] {
  return raw.trim().toLowerCase().split(/\s+/).filter(Boolean);
}

function frameText(f: FrameRecord | undefined): string {
  if (!f) return "";
  return `${f.name} ${f.filename} ${f.line} ${f.filename}:${f.line}`.toLowerCase();
}

function allocMatchesStackTerms(
  alloc: TimelineAlloc,
  terms: string[],
  frameTexts: string[],
  stackPool: Uint32Array[],
): boolean {
  if (alloc.isHidden) return false;
  if (terms.length === 0) return false;
  const stack = stackPool[alloc.stack_idx];
  if (stack && stack.length > 0) {
    for (const term of terms) {
      let found = false;
      for (let i = 0; i < stack.length; i++) {
        if ((frameTexts[stack[i]] ?? "").includes(term)) {
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
    return true;
  }
  const top = frameTexts[alloc.top_frame_idx] ?? "";
  return terms.every((term) => top.includes(term));
}


export default function PhaseTimeline({
  data,
  allocs,
  anomalies,
  width,
  height,
  viewRangeRef: sharedViewRangeRef,
}: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);   // 2D overlay
  const glCanvasRef = useRef<HTMLCanvasElement>(null);  // WebGL strips
  const glRef = useRef<GLState | null>(null);
  const uploadedStripBufferRef = useRef<Float32Array | null>(null);

  // Imperative state: these change at 60+Hz (pan, drag, ruler move).
  // Keeping them in refs means mousemove/keydown don't cause React to
  // re-render PhaseTimeline. The single rAF loop at the bottom reads
  // these refs each frame and repaints when dirtyRef is set.
  const localViewRangeRef = useRef<[number, number]>([data.time_min, data.time_max]);
  const viewRangeRef = sharedViewRangeRef ?? localViewRangeRef;
  // Track the range we painted last frame; if the shared ref drifts
  // (because the sibling SegmentTimeline panned it), treat it as a
  // cross-view pan and mark dirty to follow along.
  const lastPaintedViewRef = useRef<[number, number]>([data.time_min, data.time_max]);
  // Y-axis view. `manualYRangeRef` overrides auto-fit — set by selection
  // rectangle (drag zoom) or Shift+W/S; null means "auto-fit yMax to the
  // max alloc top in the current X window, floor at 0". `yRangeRef`
  // always holds the range we painted last frame so mouse handlers and
  // hitTest can project bytes ↔ pixels without recomputing.
  const manualYRangeRef = useRef<[number, number] | null>(null);
  const yRangeRef = useRef<[number, number]>([0, 1]);
  const rulersRef = useRef<StoredRuler[]>([]);
  const nextRulerIdRef = useRef(1);
  const hoverRulerIdRef = useRef<number | null>(null);
  const lastPlotClickRef = useRef<{ t: number; x: number; y: number } | null>(null);
  const selRectRef = useRef<{ x1: number; y1: number; x2: number; y2: number } | null>(null);
  const selStartRef = useRef<{ x: number; y: number } | null>(null);
  const panDragRef = useRef<{
    x: number;
    y: number;
    xRange: [number, number];
    yRange: [number, number];
    moved: boolean;
  } | null>(null);
  // Single source of "please repaint". Set by every ref mutation above
  // and by effect setups; the rAF loop clears it after each frame.
  // Default true so first paint happens.
  const dirtyRef = useRef(true);
  const invalidate = () => { dirtyRef.current = true; };

  // Scratch buffers for the per-frame "which allocs intersect viewRange"
  // dedup. Allocating fresh each frame would hit GC hard.
  const visitedBIsRef = useRef<Uint32Array | null>(null);
  const visitGenRef = useRef<number>(0);

  const hoverAllocRef = useRef<TimelineAlloc | null>(null);
  const hoverAnomalyRef = useRef<{ anomaly: Anomaly; x: number; y: number } | null>(null);
  const hoverCardRef = useRef<HTMLDivElement>(null);
  const hcEyebrowRef = useRef<HTMLDivElement>(null);
  const hcPrimaryRef = useRef<HTMLDivElement>(null);
  const hcSecondaryRef = useRef<HTMLDivElement>(null);
  const hcTertiaryRef = useRef<HTMLDivElement>(null);

  // Selection lives in dataStore so SegmentTimeline can set it too.
  // PhaseTimeline's only job on click is to call setSelectedAlloc — the
  // selected rectangle we draw here is derived from that store field.
  const focusedAddr = useDataStore((s) => s.focusedAddr);
  const focusRange = useDataStore((s) => s.focusRange);
  const storeSelectedAlloc = useDataStore((s) => s.selectedAlloc);
  const setSelectedAlloc = useDataStore((s) => s.setSelectedAlloc);
  const animRef = useRef<number>(0);

  const selectedAlloc = useMemo<TimelineAlloc | null>(
    () => {
      if (!storeSelectedAlloc) return null;
      return allocs.find(
        (a) => a.addr === storeSelectedAlloc.addr && a.alloc_us === storeSelectedAlloc.alloc_us,
      ) ?? null;
    },
    [storeSelectedAlloc, allocs],
  );

  useEffect(() => {
    if (!focusRange) return;
    cancelAnimationFrame(animRef.current);
    const from: [number, number] = [...viewRangeRef.current];
    // focusRange lives in μs (the anomaly's alloc/free wall-clock). In
    // event mode viewRangeRef holds event indices, so convert before
    // easing or the animation lands at garbage coordinates.
    const mode = useDataStore.getState().xAxisMode;
    const evt = useDataStore.getState().eventTimes;
    const to: [number, number] =
      mode === "event" && evt && evt.length > 0
        ? [
            eventIdxAt(evt, focusRange[0] - data.time_min),
            eventIdxAt(evt, focusRange[1] - data.time_min),
          ]
        : focusRange;
    const start = performance.now();
    const duration = 350;
    function tick(now: number) {
      const t = Math.min(1, (now - start) / duration);
      const ease = t * (2 - t); // ease-out quad
      viewRangeRef.current = [from[0] + (to[0] - from[0]) * ease, from[1] + (to[1] - from[1]) * ease];
      invalidate();
      if (t < 1) animRef.current = requestAnimationFrame(tick);
    }
    animRef.current = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(animRef.current);
    // viewRangeRef + invalidate are imperative (ref + render-loop ping);
    // re-running this effect on their identity would cancel the in-flight
    // animation frame and restart the easing from the current position.
  }, [focusRange]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (focusedAddr == null) return;
    // Focus arrives as addr-only (from anomaly panel), so disambiguate
    // via alloc_us by matching it against the in-memory allocs list.
    const a = allocs.find((x) => x.addr === focusedAddr);
    if (a) setSelectedAlloc({ addr: a.addr, alloc_us: a.alloc_us });
  }, [focusedAddr, allocs, setSelectedAlloc]);

  const rulerDragRef = useRef<{ type: RulerType; startPx: { x: number; y: number }; endPx: { x: number; y: number } } | null>(null);
  const keysDownRef = useRef<Set<string>>(new Set());

  const marks = useDataStore((s) => s.marks[s.summary?.rank ?? -1]);
  const regions = useMemo(() => [...data.annotations, ...(marks ?? [])], [data.annotations, marks]);
  const lanes = useMemo(() => stageLanes(regions), [regions]);
  const [laneOffset, setLaneOffset] = useState(0);
  const count = Math.min(lanes.length, Math.max(1, Math.floor((height - 190) / ROW)));
  const firstLane = Math.min(laneOffset, lanes.length - count);
  const [selection, select] = useState<[number, number] | null>(null);
  const events = useDataStore((s) => s.traceEvents);
  const active = useDataStore((s) => s.summary?.active_bytes ?? 0);
  const query = useMemo(() => indexUsage(events, active), [events, active]);
  const range = selection ?? data.region;
  const stats = range && query(...range);
  const MARGIN = { top: 50 + count * ROW + (stats ? 24 : 0), right: 24, bottom: 44, left: 88 };
  const plotW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom;

  const maxBytesFull = useDataStore((s) => s.timelineMaxBytesFull);
  const stripBufferTime = useDataStore((s) => s.timelineStripBuffer);
  const stripBufferEvent = useDataStore((s) => s.timelineStripBufferEvent);
  const xAxisMode = useDataStore((s) => s.xAxisMode);
  const displayXAxisMode = xAxisMode === "event" || data.time_axis === "event_ordinal" ? "event" : "time";
  // Active buffer for the current X-axis mode. Swapping this drives the
  // WebGL upload + bucket index rebuild. In event mode t values in the
  // buffer are event indices with origin 0; in time mode they're μs
  // relative to data.time_min.
  const stripBuffer = xAxisMode === "event" ? stripBufferEvent : stripBufferTime;
  const timeOrigin = xAxisMode === "event" ? 0 : data.time_min;
  const eventTimesArr = useDataStore((s) => s.eventTimes);
  // Total X-axis range in the same units the stripBuffer uses.
  const totalXRange = xAxisMode === "event"
    ? (eventTimesArr ? Math.max(1, eventTimesArr.length - 1) : 1)
    : (data.time_max - data.time_min);
  const stripCount = useDataStore((s) => s.timelineStripCount);
  const framePool = useDataStore((s) => s.framePool);
  const stackPool = useDataStore((s) => s.stackPool);
  const load = useDataStore((s) => s.setCurrentRank);
  const busy = useDataStore((s) => s.switching);
  const saveMark = useDataStore((s) => s.saveMark);
  const loadRegion = useCallback((region: [number, number] | null) => {
    if (busy) return;
    select(null);
    void load(useDataStore.getState().currentRank, { region });
  }, [busy, load]);
  const [stackQuery, setStackQuery] = useState("");
  const stackTerms = useMemo(() => normalizeStackTerms(stackQuery), [stackQuery]);
  const stackFrameTexts = useMemo(() => stackTerms.length ? framePool.map(frameText) : [], [framePool, stackTerms.length]);
  const stackMatches = useMemo(() => {
    if (stackTerms.length === 0) return [];
    const out: TimelineAlloc[] = [];
    for (const alloc of allocs) {
      if (allocMatchesStackTerms(alloc, stackTerms, stackFrameTexts, stackPool)) out.push(alloc);
    }
    return out;
  }, [allocs, stackTerms, stackFrameTexts, stackPool]);
  const stackMatchSet = useMemo(() => {
    const set = new Set<number>();
    for (const alloc of stackMatches) set.add(alloc.idx);
    return set;
  }, [stackMatches]);
  const selectedStackMatchOrdinal = useMemo(() => {
    if (!selectedAlloc || stackMatches.length === 0) return -1;
    return stackMatches.findIndex((alloc) => alloc.idx === selectedAlloc.idx);
  }, [selectedAlloc, stackMatches]);

  // One-pass bucket index: per-bucket max-y (Y auto-fit) + per-bucket
  // candidate alloc lists (hit-test). O(B) reads per frame instead of
  // O(N allocs).
  const stripIndex = useMemo(
    () => (stripBuffer ? buildStripIndex(allocs, stripBuffer, totalXRange) : null),
    [allocs, stripBuffer, totalXRange, xAxisMode],
  );

  // maxBytes is computed inside the rAF loop from viewRangeRef — no
  // useMemo because viewRangeRef isn't reactive. Mouse handlers read
  // yRangeRef (updated every paint) for bytes ↔ pixel projection.
  function computeMaxBytes(): number {
    const [tMin, tMax] = viewRangeRef.current;
    // Full-view fast path. In time mode we compare to [time_min, time_max];
    // in event mode to [0, totalXRange].
    const fullMin = xAxisMode === "event" ? 0 : data.time_min;
    const fullMax = xAxisMode === "event" ? totalXRange : data.time_max;
    if (tMin <= fullMin && tMax >= fullMax && maxBytesFull > 0) {
      return maxBytesFull;
    }
    if (!stripIndex) return data.peak_bytes * 1.1;
    const { bMax, bw, B } = stripIndex;
    // Bucket boundaries share units with stripBuffer — view range
    // must be converted to the same frame.
    const originOff = xAxisMode === "event" ? 0 : data.time_min;
    const bStart = Math.max(0, Math.floor((tMin - originOff) / bw));
    const bEnd = Math.min(B - 1, Math.floor((tMax - originOff) / bw));
    let maxB = 0;
    for (let b = bStart; b <= bEnd; b++) if (bMax[b] > maxB) maxB = bMax[b];
    return (maxB || data.peak_bytes) * 1.1;
  }

  useEffect(() => {
    // Reset view + transient selection on rank or X-axis mode change —
    // view-range units differ between modes. viewRangeRef / manualYRangeRef
    // / rulersRef / invalidate are all imperative plumbing; deliberately
    // omitted from deps so this only fires when the x-axis basis changes.
    if (data.region && data.region[1] > data.region[0]) {
      const [a, b] = data.region;
      viewRangeRef.current = [usToView(a), Math.max(usToView(a) + 1, usToView(b))];
    } else if (xAxisMode === "event") {
      viewRangeRef.current = [0, totalXRange];
    } else {
      viewRangeRef.current = [data.time_min, data.time_max];
    }
    manualYRangeRef.current = null;
    setSelectedAlloc(null);
    rulersRef.current = [];
    hoverRulerIdRef.current = null;
    lastPlotClickRef.current = null;
    invalidate();
  }, [data.time_min, data.time_max, data.region, xAxisMode, totalXRange]); // eslint-disable-line react-hooks/exhaustive-deps

  // Scale helpers: read the current ref each call, so mouse handlers
  // and hitTest always see the latest pan/zoom without needing the
  // component to re-render.
  const timeToX = useCallback(
    (t: number) => {
      const [vMin, vMax] = viewRangeRef.current;
      return MARGIN.left + ((t - vMin) / (vMax - vMin)) * plotW;
    },
    [plotW],
  );
  // Absolute μs → whatever the view's X-axis is. In time mode that's
  // absolute μs (viewRange is absolute). In event mode, map to the
  // event-index space stripBuffer uses. Anomaly flags + hover-range
  // overlays need this because they carry raw alloc_us values, not
  // stripBuffer-normalized ones.
  const usToView = useCallback(
    (us: number) => {
      if (xAxisMode !== "event" || !eventTimesArr || eventTimesArr.length === 0) return us;
      return eventIdxAt(eventTimesArr, us - data.time_min);
    },
    [xAxisMode, eventTimesArr, data.time_min],
  );
  const xToTime = useCallback(
    (x: number) => {
      const [vMin, vMax] = viewRangeRef.current;
      return vMin + ((x - MARGIN.left) / plotW) * (vMax - vMin);
    },
    [plotW],
  );
  const bytesToY = useCallback(
    (b: number) => {
      const [yMin, yMax] = yRangeRef.current;
      return MARGIN.top + plotH - ((b - yMin) / (yMax - yMin)) * plotH;
    },
    [plotH],
  );
  const yToBytes = useCallback(
    (y: number) => {
      const [yMin, yMax] = yRangeRef.current;
      return yMin + ((MARGIN.top + plotH - y) / plotH) * (yMax - yMin);
    },
    [plotH],
  );

  const clampXRange = useCallback(
    (min: number, max: number): [number, number] => {
      const absMin = xAxisMode === "event" ? 0 : data.time_min;
      const absMax = xAxisMode === "event" ? totalXRange : data.time_max;
      const full = Math.max(1, absMax - absMin);
      let span = Math.max(xAxisMode === "event" ? 1 : 100, max - min);
      if (span >= full) return [absMin, absMax];
      if (min < absMin) { min = absMin; max = min + span; }
      if (max > absMax) { max = absMax; min = max - span; }
      return [min, max];
    },
    [xAxisMode, data.time_min, data.time_max, totalXRange],
  );

  const clampYRange = useCallback(
    (min: number, max: number): [number, number] => {
      const span = Math.max(1, max - min);
      const cap = Math.max(data.peak_bytes, yRangeRef.current[1], maxBytesFull) * 1.2;
      if (span >= cap) return [0, cap];
      if (min < 0) { min = 0; max = span; }
      if (max > cap) { max = cap; min = cap - span; }
      return [min, max];
    },
    [data.peak_bytes, maxBytesFull],
  );

  const selectStackMatch = useCallback((direction: -1 | 1 | 0) => {
    if (stackMatches.length === 0) return;
    const current = selectedAlloc
      ? stackMatches.findIndex((alloc) => alloc.idx === selectedAlloc.idx)
      : -1;
    const nextIdx = direction === 0 || current < 0
      ? (direction < 0 ? stackMatches.length - 1 : 0)
      : (current + direction + stackMatches.length) % stackMatches.length;
    const match = stackMatches[nextIdx];
    setSelectedAlloc({ addr: match.addr, alloc_us: match.alloc_us });

    const start = usToView(match.alloc_us);
    const end = usToView(match.free_us);
    const [v0, v1] = viewRangeRef.current;
    const currentSpan = Math.max(1, v1 - v0);
    const minSpan = xAxisMode === "event" ? 1 : 100;
    const matchSpan = Math.max(minSpan, end - start);
    const targetSpan = Math.max(matchSpan * 1.8, currentSpan * 0.18, xAxisMode === "event" ? 24 : 10000);
    const center = (start + end) / 2;
    viewRangeRef.current = clampXRange(center - targetSpan / 2, center + targetSpan / 2);
    invalidate();
  }, [stackMatches, selectedAlloc, setSelectedAlloc, usToView, viewRangeRef, xAxisMode, clampXRange]);

  const zoomSelection = () => {
    if (!selection) return;
    viewRangeRef.current = clampXRange(usToView(selection[0]), usToView(selection[1]));
    manualYRangeRef.current = null;
    invalidate();
  };

  const resetView = useCallback(() => {
    if (xAxisMode === "event") viewRangeRef.current = [0, totalXRange];
    else viewRangeRef.current = [data.time_min, data.time_max];
    manualYRangeRef.current = null;
    lastPlotClickRef.current = null;
    invalidate();
  }, [xAxisMode, viewRangeRef, totalXRange, data.time_min, data.time_max]);

  useEffect(() => {
    invalidate();
  }, [stackMatchSet, lanes, firstLane]);

  const maybeResetFromShortDoubleClick = useCallback((mx: number, my: number): boolean => {
    const now = performance.now();
    const prev = lastPlotClickRef.current;
    lastPlotClickRef.current = { t: now, x: mx, y: my };
    if (!prev) return false;
    const dt = now - prev.t;
    const dx = mx - prev.x;
    const dy = my - prev.y;
    if (dt <= DOUBLE_CLICK_RESET_MS && Math.hypot(dx, dy) <= DOUBLE_CLICK_RESET_PX) {
      resetView();
      return true;
    }
    return false;
  }, [resetView]);

  const toStoredRuler = useCallback((ruler: Ruler): StoredRuler => {
    const id = nextRulerIdRef.current++;
    if (ruler.type === "vertical") {
      return {
        id,
        type: "vertical",
        xFrac: (ruler.startPx.x - MARGIN.left) / plotW,
        bStart: yToBytes(ruler.startPx.y),
        bEnd: yToBytes(ruler.endPx.y),
      };
    }
    return {
      id,
      type: "horizontal",
      yFrac: (ruler.startPx.y - MARGIN.top) / plotH,
      tStart: xToTime(ruler.startPx.x),
      tEnd: xToTime(ruler.endPx.x),
    };
  }, [plotW, plotH, yToBytes, xToTime]);

  const materializeRuler = useCallback((ruler: StoredRuler): Ruler | null => {
    if (ruler.type === "vertical") {
      const y1 = bytesToY(ruler.bStart);
      const y2 = bytesToY(ruler.bEnd);
      if ((y1 < MARGIN.top && y2 < MARGIN.top) || (y1 > MARGIN.top + plotH && y2 > MARGIN.top + plotH)) return null;
      const x = MARGIN.left + Math.max(0, Math.min(1, ruler.xFrac)) * plotW;
      return {
        type: "vertical",
        startPx: { x, y: y1 },
        endPx: { x, y: y2 },
      };
    }
    const x1 = timeToX(ruler.tStart);
    const x2 = timeToX(ruler.tEnd);
    if ((x1 < MARGIN.left && x2 < MARGIN.left) || (x1 > MARGIN.left + plotW && x2 > MARGIN.left + plotW)) return null;
    const y = MARGIN.top + Math.max(0, Math.min(1, ruler.yFrac)) * plotH;
    return {
      type: "horizontal",
      startPx: { x: x1, y },
      endPx: { x: x2, y },
    };
  }, [bytesToY, timeToX, plotW, plotH]);

  const closeRectForRuler = useCallback((ruler: Ruler) => {
    const size = 14;
    if (ruler.type === "vertical") {
      const y = (ruler.startPx.y + ruler.endPx.y) / 2;
      return {
        x: Math.max(MARGIN.left + 4, Math.min(MARGIN.left + plotW - size - 4, ruler.startPx.x - size - 8)),
        y: Math.max(MARGIN.top + 4, Math.min(MARGIN.top + plotH - size - 4, y - size / 2)),
        size,
      };
    }
    const x = (ruler.startPx.x + ruler.endPx.x) / 2;
    return {
      x: Math.max(MARGIN.left + 4, Math.min(MARGIN.left + plotW - size - 4, x - size / 2)),
      y: Math.max(MARGIN.top + 4, Math.min(MARGIN.top + plotH - size - 4, ruler.startPx.y - size - 8)),
      size,
    };
  }, [plotW, plotH]);

  const hitTestRuler = useCallback((mx: number, my: number): RulerHit | null => {
    const rulers = rulersRef.current;
    for (let i = rulers.length - 1; i >= 0; i--) {
      const stored = rulers[i];
      const ruler = materializeRuler(stored);
      if (!ruler) continue;
      const close = closeRectForRuler(ruler);
      if (
        mx >= close.x &&
        mx <= close.x + close.size &&
        my >= close.y &&
        my <= close.y + close.size
      ) {
        return { id: stored.id, close: true };
      }
      if (ruler.type === "vertical") {
        const yTop = Math.min(ruler.startPx.y, ruler.endPx.y) - 8;
        const yBot = Math.max(ruler.startPx.y, ruler.endPx.y) + 8;
        if (Math.abs(mx - ruler.startPx.x) <= 8 && my >= yTop && my <= yBot) return { id: stored.id, close: false };
      } else {
        const xL = Math.min(ruler.startPx.x, ruler.endPx.x) - 8;
        const xR = Math.max(ruler.startPx.x, ruler.endPx.x) + 8;
        if (Math.abs(my - ruler.startPx.y) <= 8 && mx >= xL && mx <= xR) return { id: stored.id, close: false };
      }
    }
    return null;
  }, [materializeRuler, closeRectForRuler]);

  const deleteRuler = useCallback((id: number) => {
    rulersRef.current = rulersRef.current.filter((r) => r.id !== id);
    if (hoverRulerIdRef.current === id) hoverRulerIdRef.current = null;
    invalidate();
  }, []);

  // --- WebGL strip upload (zero-copy from pre-packed buffer) ---
  useEffect(() => {
    const glCanvas = glCanvasRef.current;
    if (!glCanvas || !stripBuffer) return;
    if (!glRef.current) glRef.current = initGL(glCanvas);
    if (!glRef.current) return;
    // Upload exactly when the backing buffer changes. Re-loading another
    // file can keep the same rank + stripCount while carrying different
    // bytes, so caching by metadata can stale-GPU the timeline.
    if (stripBuffer !== uploadedStripBufferRef.current) {
      uploadStrips(glRef.current, stripBuffer, stripCount);
      uploadedStripBufferRef.current = stripBuffer;
      invalidate();
    }
  }, [stripBuffer, stripCount]);

  // --- Render: WebGL strips + 2D overlay, driven by a single rAF loop ---
  //
  // The loop owns pan/zoom/hover/ruler painting. Mousemove/keyboard
  // updates only touch refs; we read them here each frame. React never
  // re-renders PhaseTimeline during navigation, so hover and drag stay
  // at a solid 60fps regardless of how busy the rest of the page is.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    canvas.style.width = `${width}px`;
    canvas.style.height = `${height}px`;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    dirtyRef.current = true;
    let rafId = 0;
    const draw = () => {
      rafId = requestAnimationFrame(draw);
      // Auto-sync: if the sibling view panned the shared viewRange,
      // mark ourselves dirty so we repaint in lockstep.
      const vr = viewRangeRef.current;
      const last = lastPaintedViewRef.current;
      if (vr[0] !== last[0] || vr[1] !== last[1]) dirtyRef.current = true;
      // Skip frame entirely when nothing changed — rAF stays armed so
      // the next mutation gets picked up, but idle CPU drops to ~0.
      if (!dirtyRef.current) return;
      dirtyRef.current = false;
      lastPaintedViewRef.current = [vr[0], vr[1]];
      // Y range: manual override (selection drag / Shift+W/S) wins; else
      // anchor yMin at the pre-window baseline so the plot shows only
      // the in-window delta on top. Baseline bytes still exist — they
      // just live off-axis and the bottom tick carries the label.
      let yMin: number, yMax: number;
      if (manualYRangeRef.current) {
        [yMin, yMax] = manualYRangeRef.current;
      } else {
        yMin = data.baseline;
        yMax = computeMaxBytes();
      }
      yRangeRef.current = [yMin, yMax];
      const maxBytes = yMax; // back-compat alias for existing uses below
      const [tMin, tMax] = viewRangeRef.current;
      const selRect = selRectRef.current;

      // WebGL: draw strips (one draw call, GPU-accelerated)
      if (glRef.current) {
        drawStrips(glRef.current, width, height, MARGIN.left, MARGIN.top, plotW, plotH, tMin, tMax, yMin, yMax, timeOrigin);
      }

      // 2D overlay canvas: clear transparent, then fill margins opaque
      ctx.clearRect(0, 0, width, height);
      ctx.fillStyle = COLOR_BG;
      ctx.fillRect(0, 0, width, MARGIN.top);
      ctx.fillRect(0, MARGIN.top + plotH, width, height - MARGIN.top - plotH);
      ctx.fillRect(0, MARGIN.top, MARGIN.left, plotH);
      ctx.fillRect(MARGIN.left + plotW, MARGIN.top, MARGIN.right, plotH);

      // The pre-window baseline no longer paints a hatched band — the
      // Y axis starts at data.baseline when auto-fitting, and the
      // bottom tick label carries that number. If the user manually
      // Y-pans below baseline (Shift+A), empty space below is fine.

      const yScale = plotH / maxBytes;

      // stripBuffer layout: STRIP_FLOATS floats per strip. In time mode
      // t values are "μs - time_min"; in event mode they're event
      // indices. `timeOrigin` chosen at the top of this component picks
      // the right offset for whichever buffer is active.
      const buf = stripBuffer; // may be null during the first paint before upload
      const t0 = timeOrigin;
      const tMinN = tMin - t0;
      const tMaxN = tMax - t0;

      const drawAllocOutline = (alloc: TimelineAlloc, strokeStyle: string, lineWidth: number) => {
        if (!buf) return;
        const off0 = alloc.stripOffset;
        const count = alloc.stripCount;
        const sz = alloc.size;
        type Seg = { x1: number; x2: number; yTop: number; yBot: number };
        const run: Seg[] = [];
        const flush = () => {
          if (run.length === 0) return;
          ctx.save();
          ctx.strokeStyle = strokeStyle;
          ctx.lineWidth = lineWidth;
          ctx.lineJoin = "round";
          ctx.beginPath();
          const first = run[0];
          ctx.moveTo(first.x1, first.yTop);
          for (let j = 0; j < run.length; j++) {
            ctx.lineTo(run[j].x2, run[j].yTop);
            if (j < run.length - 1) ctx.lineTo(run[j + 1].x1, run[j + 1].yTop);
          }
          const last = run[run.length - 1];
          ctx.lineTo(last.x2, last.yBot);
          for (let j = run.length - 1; j >= 0; j--) {
            ctx.lineTo(run[j].x1, run[j].yBot);
            if (j > 0) ctx.lineTo(run[j - 1].x2, run[j - 1].yBot);
          }
          ctx.closePath();
          ctx.stroke();
          ctx.restore();
          run.length = 0;
        };
        let lastTe = -Infinity;
        for (let si = 0; si < count; si++) {
          const off = (off0 + si) * STRIP_FLOATS;
          const ts = buf[off], te = buf[off + 1];
          if (te > tMinN && ts < tMaxN) {
            const yo = buf[off + 2];
            const x1 = Math.max(timeToX(ts + t0), MARGIN.left);
            const x2 = Math.min(timeToX(te + t0), MARGIN.left + plotW);
            if (x2 - x1 >= 0.3) {
              const yTop = bytesToY(yo + sz);
              const yBot = bytesToY(yo);
              if (run.length > 0 && Math.abs(ts - lastTe) > 1e-6) flush();
              run.push({ x1, x2, yTop, yBot });
            }
          }
          lastTe = te;
        }
        flush();
      };

      // Compute visible alloc indices via the time-bucket index.
      // Without this we'd scan all N allocs twice per frame (labels +
      // pending-free overlay), which at 50k allocs = ~100k-plus ops per
      // frame of pure overhead even for allocs entirely off-screen.
      let visibleBIs: Int32Array | null = null;
      let visibleCount = 0;
      if (buf && stripIndex) {
        const { packed, bw, B } = stripIndex;
        const bStart = Math.max(0, Math.floor((tMin - t0) / bw));
        const bEnd = Math.min(B - 1, Math.floor((tMax - t0) / bw));
        let total = 0;
        for (let b = bStart; b <= bEnd; b++) total += packed[b].length;
        visibleBIs = new Int32Array(total);
        // Dedup via a visited Uint8Array — a fresh one per frame is
        // cheaper than allocating a Set. Size is stable once allocs
        // lands; we keep a persistent buffer on visitedBIsRef.
        const vis = (visitedBIsRef.current && visitedBIsRef.current.length >= allocs.length)
          ? visitedBIsRef.current
          : (visitedBIsRef.current = new Uint32Array(allocs.length));
        visitGenRef.current++;
        const gen = visitGenRef.current;
        for (let b = bStart; b <= bEnd; b++) {
          const list = packed[b];
          for (let k = 0; k < list.length; k++) {
            const bi = list[k];
            if (vis[bi] === gen) continue;
            vis[bi] = gen;
            visibleBIs[visibleCount++] = bi;
          }
        }
      }

      // Labels — anchor to each alloc's widest visible strip. Hoist the
      // view transform out of the inner loop (ref read + 3 ops per call
      // × ~100k calls = our zoom slowdown) and early-break once strips
      // slide past the right edge: stripBuffer is time-ordered per alloc.
      if (buf) {
        ctx.globalAlpha = 0.92;
        ctx.font = FONT_MONO;
        const plotLeftM = MARGIN.left;
        const plotRightM = MARGIN.left + plotW;
        const plotBotM = MARGIN.top + plotH;
        const xSpan = tMaxN - tMinN || 1;
        const xScale = plotW / xSpan;
        const ySpanB = maxBytes - yMin || 1;
        const yScaleB = plotH / ySpanB;
        const n = visibleBIs ? visibleCount : allocs.length;
        // Two upper-bound filters before the per-strip scan:
        //   1. alloc.size is the bar's height in bytes; if it renders to
        //      fewer than 14 px it can't fit a label regardless of view.
        //   2. the alloc's full visible span (its [firstTs, lastTe] ∩ view)
        //      is an upper bound on any single strip's clamped width;
        //      if < 100 px there's no room for a label either.
        // Both checks are ~O(1) per alloc; together they cut a 17k-alloc
        // crowded-view frame from ~50 ms of pointless scanning to ~1 ms.
        const minLabelPx = 100;
        const minLabelSpan = minLabelPx / xScale;
        const minLabelBytes = 14 / yScaleB;
        for (let idx = 0; idx < n; idx++) {
          const alloc = allocs[visibleBIs ? visibleBIs[idx] : idx];
          if (alloc.size < minLabelBytes) continue;
          let bestX1 = 0, bestY1 = 0, bestW = 0, bestH = 0;
          const off0 = alloc.stripOffset;
          const count = alloc.stripCount;
          const firstTs = buf[off0 * STRIP_FLOATS];
          const lastTe = buf[(off0 + count - 1) * STRIP_FLOATS + 1];
          const vStart = firstTs > tMinN ? firstTs : tMinN;
          const vEnd = lastTe < tMaxN ? lastTe : tMaxN;
          if (vEnd - vStart < minLabelSpan) continue;
          // Binary-search for first strip whose te > tMinN. Strips are
          // time-sorted + contiguous (te_i = ts_{i+1}) per alloc, so this
          // skips the long tail of pre-view strips in O(log n) instead of
          // O(n). Without this, extreme zoom on long-lived allocs spends
          // most of its time linearly walking past strips that ended
          // before the view started.
          let siStart = 0;
          {
            let lo = 0, hi = count;
            while (lo < hi) {
              const mid = (lo + hi) >> 1;
              if (buf[(off0 + mid) * STRIP_FLOATS + 1] > tMinN) hi = mid;
              else lo = mid + 1;
            }
            siStart = lo;
          }
          for (let si = siStart; si < count; si++) {
            const off = (off0 + si) * STRIP_FLOATS;
            const ts = buf[off], te = buf[off + 1];
            if (ts >= tMaxN) break;
            if (te <= tMinN) continue;
            const yo = buf[off + 2];
            const xr1 = plotLeftM + (ts - tMinN) * xScale;
            const xr2 = plotLeftM + (te - tMinN) * xScale;
            const x1 = xr1 < plotLeftM ? plotLeftM : xr1;
            const x2 = xr2 > plotRightM ? plotRightM : xr2;
            const sw = x2 - x1;
            if (sw > bestW) {
              bestW = sw; bestX1 = x1;
              bestY1 = plotBotM - (yo + alloc.size - yMin) * yScaleB;
              bestH = alloc.size * yScaleB;
            }
          }
          if (bestW < 100 || bestH < 14) continue;
          const label = alloc.isHidden
            ? "hidden allocations"
            : (formatTopFrame(alloc.top_frame_idx, framePool) || `0x${alloc.addr.toString(16)}`);
          const top = Math.max(bestY1, MARGIN.top);
          const visibleH = Math.min(plotBotM, bestY1 + bestH) - top;
          if (visibleH < 16) continue;
          ctx.fillStyle = "#fff";
          blockLabel(ctx, label, bestX1, top, bestW, Math.min(visibleH, 18), true);
          if (visibleH >= 34) {
            blockLabel(ctx, formatBytes(alloc.size), bestX1, top + 17, bestW, 15, true);
          }
        }
        ctx.globalAlpha = 1;

        // Pending-free red overlay — same inlined transform + early break.
        const nPending = visibleBIs ? visibleCount : allocs.length;
        for (let idx = 0; idx < nPending; idx++) {
          const alloc = allocs[visibleBIs ? visibleBIs[idx] : idx];
          if (alloc.isHidden) continue;
          if (alloc.free_requested_us <= 0) continue;
          if (alloc.size * yScale < 0.5) continue;
          const frqN = usToView(alloc.free_requested_us) - t0;
          ctx.fillStyle = "rgba(248,113,113,0.38)";
          const off0 = alloc.stripOffset;
          const count = alloc.stripCount;
          // Seek to first strip with te > max(tMinN, frqN) — the overlay
          // only starts at free_requested_us, so anything earlier is dead
          // weight.
          const seekT = tMinN > frqN ? tMinN : frqN;
          let siStartP = 0;
          {
            let lo = 0, hi = count;
            while (lo < hi) {
              const mid = (lo + hi) >> 1;
              if (buf[(off0 + mid) * STRIP_FLOATS + 1] > seekT) hi = mid;
              else lo = mid + 1;
            }
            siStartP = lo;
          }
          for (let si = siStartP; si < count; si++) {
            const off = (off0 + si) * STRIP_FLOATS;
            const ts = buf[off], te = buf[off + 1];
            if (ts >= tMaxN) break;
            const os = ts > frqN ? ts : frqN;
            if (os >= te || te <= tMinN || os >= tMaxN) continue;
            const yo = buf[off + 2];
            const xr1 = plotLeftM + (os - tMinN) * xScale;
            const xr2 = plotLeftM + (te - tMinN) * xScale;
            const x1 = xr1 < plotLeftM ? plotLeftM : xr1;
            const x2 = xr2 > plotRightM ? plotRightM : xr2;
            if (x2 - x1 < 0.5) continue;
            ctx.fillRect(
              x1,
              plotBotM - (yo + alloc.size - yMin) * yScaleB,
              x2 - x1,
              alloc.size * yScaleB,
            );
          }
        }

        if (stackMatchSet.size > 0) {
          const nSearch = visibleBIs ? visibleCount : allocs.length;
          let outlined = 0;
          for (let idx = 0; idx < nSearch; idx++) {
            const alloc = allocs[visibleBIs ? visibleBIs[idx] : idx];
            if (!stackMatchSet.has(alloc.idx)) continue;
            if (selectedAlloc && alloc.idx === selectedAlloc.idx) continue;
            drawAllocOutline(alloc, "rgba(255,255,255,0.60)", 3);
            drawAllocOutline(alloc, "rgba(10,10,11,0.86)", 1.5);
            outlined++;
            if (outlined >= 1200) break;
          }
        }

        if (selectedAlloc) {
          drawAllocOutline(selectedAlloc, "rgba(0,0,0,0.94)", 3);
        }
      }

      // Anomaly flags — capped to top N by severity to keep the plot readable
      let lastFlag = -Infinity;
      const flagLimit = Math.min(anomalies.length, TIMELINE_FLAG_LIMIT);
      for (let ai = 0; ai < flagLimit; ai++) {
        const anomaly = anomalies[ai];
        const vAlloc = usToView(anomaly.alloc_us);
        if (vAlloc > tMax || vAlloc < tMin) continue;
        const x = timeToX(vAlloc);
        if (x < MARGIN.left || x > MARGIN.left + plotW) continue;
        if (Math.abs(x - lastFlag) < 12) continue;
        lastFlag = x;
        const color = ANOMALY_COLORS[anomaly.type] || "#f87171";
        ctx.fillStyle = color;
        ctx.beginPath();
        ctx.moveTo(x, MARGIN.top); ctx.lineTo(x - FLAG_SIZE / 2, MARGIN.top - FLAG_SIZE); ctx.lineTo(x + FLAG_SIZE / 2, MARGIN.top - FLAG_SIZE);
        ctx.closePath(); ctx.fill();
        ctx.strokeStyle = color; ctx.globalAlpha = 0.22; ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
        ctx.beginPath(); ctx.moveTo(x, MARGIN.top); ctx.lineTo(x, MARGIN.top + plotH); ctx.stroke();
        ctx.setLineDash([]); ctx.globalAlpha = 1;
      }

      // Y axis — labels + grid lines
      ctx.fillStyle = COLOR_AXIS; ctx.font = FONT_MONO; ctx.textAlign = "right";
      for (let i = 0; i <= 5; i++) {
        const b = yMin + ((yMax - yMin) / 5) * i, y = bytesToY(b);
        ctx.fillText(formatBytes(b), MARGIN.left - 12, y + 4);
        ctx.strokeStyle = COLOR_GRID; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(MARGIN.left, y); ctx.lineTo(MARGIN.left + plotW, y); ctx.stroke();
      }
      // Y axis label
      ctx.save();
      ctx.translate(16, MARGIN.top + plotH / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.fillStyle = COLOR_AXIS_DIM;
      ctx.font = FONT_DISPLAY_SM;
      ctx.fillText("BYTES", 0, 0);
      ctx.restore();

      // X axis — ticks + labels
      ctx.textAlign = "center"; ctx.fillStyle = COLOR_AXIS; ctx.font = FONT_MONO;
      const xTicks = Math.max(1, Math.min(8, Math.floor(plotW / 100)));
      for (let i = 0; i <= xTicks; i++) {
        const t = tMin + ((tMax - tMin) / xTicks) * i;
        const tx = timeToX(t);
        ctx.strokeStyle = COLOR_AXIS_DIM; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(tx, MARGIN.top + plotH); ctx.lineTo(tx, MARGIN.top + plotH + 4); ctx.stroke();
        const label = displayXAxisMode === "event"
          ? `#${Math.round(t).toLocaleString()}`
          : `${((t - data.time_min) / 1e6).toFixed(2)}s`;
        ctx.fillText(label, Math.min(tx, width - 3 - ctx.measureText(label).width / 2), height - 14);
      }
      // X axis label
      ctx.textAlign = "right";
      ctx.fillStyle = COLOR_AXIS_DIM;
      ctx.font = FONT_DISPLAY_SM;
      ctx.fillText(displayXAxisMode === "event" ? "EVENT →" : "TIME →", MARGIN.left + plotW, height - 2);

      // Peak line
      const peakY = bytesToY(data.peak_bytes);
      if (peakY >= MARGIN.top && peakY <= MARGIN.top + plotH) {
        ctx.strokeStyle = "rgba(248,113,113,0.45)"; ctx.lineWidth = 1; ctx.setLineDash([2, 4]);
        ctx.beginPath(); ctx.moveTo(MARGIN.left, peakY); ctx.lineTo(MARGIN.left + plotW, peakY); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = COLOR_PEAK; ctx.textAlign = "left"; ctx.font = FONT_MONO_SM;
        ctx.fillText(`PEAK · ${formatBytes(data.peak_bytes)}`, MARGIN.left + 6, peakY - 5);
      }
      // Border — only bottom + left axis, flat style
      ctx.strokeStyle = COLOR_AXIS_DIM; ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(MARGIN.left, MARGIN.top);
      ctx.lineTo(MARGIN.left, MARGIN.top + plotH);
      ctx.lineTo(MARGIN.left + plotW, MARGIN.top + plotH);
      ctx.stroke();

    // --- Overlay effects (hover, rulers, selection) ---

    // Range highlight: hover wins while the cursor is on something,
    // otherwise the clicked (selected) alloc keeps the column visible so
    // the user can see when it lived without hovering. Color is the
    // theme accent (--accent = #d9f99d) throughout for consistency.
    const hoverAlloc = hoverAllocRef.current;
    const hoverAnomaly = hoverAnomalyRef.current;
    const hoverResolved =
      hoverAlloc ||
      (hoverAnomaly ? allocs.find((b) => b.addr === hoverAnomaly.anomaly.addr) ?? null : null);
    const rangeAlloc = hoverResolved ?? selectedAlloc;
    if (rangeAlloc && !selRect) {
      const hb = rangeAlloc;
      {
        const rx1 = Math.max(timeToX(usToView(hb.alloc_us)), MARGIN.left);
        const rx2 = Math.min(timeToX(usToView(hb.free_us)), MARGIN.left + plotW);
        ctx.fillStyle = "rgba(217,249,157,0.08)";
        ctx.fillRect(rx1, MARGIN.top, rx2 - rx1, plotH);
        ctx.strokeStyle = "rgba(217,249,157,0.55)"; ctx.lineWidth = 1; ctx.setLineDash([3, 3]);
        ctx.beginPath();
        if (rx1 >= MARGIN.left) { ctx.moveTo(rx1, MARGIN.top); ctx.lineTo(rx1, MARGIN.top + plotH); }
        if (rx2 <= MARGIN.left + plotW) { ctx.moveTo(rx2, MARGIN.top); ctx.lineTo(rx2, MARGIN.top + plotH); }
        ctx.stroke(); ctx.setLineDash([]);
        if (hb.free_requested_us > 0 && hb.free_requested_us < hb.free_us) {
          const px1 = Math.max(timeToX(usToView(hb.free_requested_us)), MARGIN.left);
          const px2 = Math.min(timeToX(usToView(hb.free_us)), MARGIN.left + plotW);
          ctx.fillStyle = "rgba(248,113,113,0.12)"; ctx.fillRect(px1, MARGIN.top, px2 - px1, plotH);
          ctx.strokeStyle = "rgba(248,113,113,0.55)"; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
          ctx.beginPath();
          if (px1 >= MARGIN.left) { ctx.moveTo(px1, MARGIN.top); ctx.lineTo(px1, MARGIN.top + plotH); }
          if (px2 <= MARGIN.left + plotW) { ctx.moveTo(px2, MARGIN.top); ctx.lineTo(px2, MARGIN.top + plotH); }
          ctx.stroke(); ctx.setLineDash([]);
        }
      }
    }

    if (hoverResolved && buf && !selRect) {
      drawAllocOutline(hoverResolved, "rgba(255,255,255,0.92)", 4);
      drawAllocOutline(hoverResolved, "rgba(0,0,0,0.96)", 2);
    }

    // Rulers
    for (const stored of rulersRef.current) {
      const ruler = materializeRuler(stored);
      if (!ruler) continue;
      drawRuler(ctx,
        ruler,
        { left: MARGIN.left, top: MARGIN.top, w: plotW, h: plotH },
        displayXAxisMode, data.time_min, yToBytes, xToTime);
      if (hoverRulerIdRef.current === stored.id) {
        const close = closeRectForRuler(ruler);
        ctx.save();
        ctx.fillStyle = "rgba(10,10,11,0.92)";
        ctx.strokeStyle = "rgba(217,249,157,0.75)";
        ctx.lineWidth = 1;
        ctx.fillRect(close.x, close.y, close.size, close.size);
        ctx.strokeRect(close.x, close.y, close.size, close.size);
        ctx.fillStyle = COLOR_ACCENT;
        ctx.font = "12px var(--font-mono)";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText("x", close.x + close.size / 2, close.y + close.size / 2 + 0.5);
        ctx.restore();
      }
    }

    const activeRuler = rulerDragRef.current;
    if (activeRuler) {
      drawRuler(ctx,
        { type: activeRuler.type, startPx: activeRuler.startPx, endPx: activeRuler.endPx },
        { left: MARGIN.left, top: MARGIN.top, w: plotW, h: plotH },
        displayXAxisMode, data.time_min, yToBytes, xToTime);
    }

    // Stages use allocator coordinates, so they track both display axes.
    ctx.save();
    ctx.font = FONT_MONO;
    const sourceStart = xAxisMode === "event" && eventTimesArr
      ? data.time_min + eventTimesArr[Math.max(0, Math.floor(tMin))] : tMin;
    for (let lane = 0; lane < count; lane++) {
      const row = lanes[firstLane + lane];
      const y = 35 + lane * ROW;
      ctx.fillStyle = COLOR_AXIS_DIM;
      blockLabel(ctx, "L" + (firstLane+lane+1), 34, y, 52, ROW-2);
      for (let j = firstVisible(row, sourceStart); j < row.length; j++) {
        const r = row[j];
        const left = Math.max(MARGIN.left, timeToX(usToView(r.start)));
        if (left > MARGIN.left + plotW) break;
        const right = Math.min(MARGIN.left + plotW, timeToX(usToView(r.end)));
        const span = Math.max(1, right - left - 1);
        ctx.fillStyle = lane % 2 ? "rgba(154,200,255,.15)" : "rgba(217,249,157,.14)";
        ctx.fillRect(left, y, span, ROW-2);
        ctx.fillStyle = lane % 2 ? "#b3d6fe" : COLOR_ACCENT;
        const label = r.name.replace(/^(Forward|Backward) · (?:model\.)?layers\.(\d+)(.*)$/, "$1 · L$2$3");
        blockLabel(ctx, label, left, y, span, ROW-2);
      }
    }
    if (range) {
      const left = Math.max(MARGIN.left, timeToX(usToView(range[0])));
      const right = Math.min(MARGIN.left + plotW, timeToX(usToView(range[1])));
      if (right > left) {
        ctx.fillStyle = COLOR_ACCENT;
        ctx.fillRect(left, 34 + count * ROW, right - left, 2);
        if (selection) {
          ctx.fillStyle = "rgba(217,249,157,.10)";
          ctx.fillRect(left, MARGIN.top, right - left, plotH);
        }
      }
    }
    ctx.restore();
    // Selection rectangle
    if (selRect) {
      drawSelectionRect(ctx, selRect,
        { left: MARGIN.left, top: MARGIN.top, w: plotW, h: plotH });
    }
    }; // end of draw fn
    rafId = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(rafId);
  // Deps intentionally minimal — the rAF loop re-reads refs every
  // frame, so we only restart the loop when inputs that feed draw()
  // but live in React land actually change.
  // hoverAlloc / hoverAnomaly are NOT in deps: they live in refs and
  // the rAF loop picks up changes via invalidate(). Adding them would
  // undo the whole point of the refactor.
  }, [data, allocs, stripBuffer, anomalies, width, height, timeToX, xToTime, usToView, bytesToY, yToBytes, plotW, plotH, selectedAlloc, stripIndex, framePool, maxBytesFull, materializeRuler, closeRectForRuler, stackMatchSet, timeOrigin, displayXAxisMode, selection, lanes, firstLane, count, xAxisMode, eventTimesArr]);


  const hitTest = useCallback(
    (mx: number, my: number): TimelineAlloc | null => {
      if (mx < MARGIN.left || mx > MARGIN.left + plotW) return null;
      if (my < MARGIN.top || my > MARGIN.top + plotH) return null;
      if (!stripBuffer) return null;
      const t = xToTime(mx);
      const mouseBytes = yToBytes(my);
      if (mouseBytes < 0) return null;
      const tN = t - timeOrigin;

      if (stripIndex) {
        const { packed, bw, B } = stripIndex;
        const bIdx = Math.min(B - 1, Math.max(0, Math.floor(tN / bw)));
        const cand = packed[bIdx];
        // Scan newest-first so later allocations win on overlap (matches
        // the previous full-scan's visual layering).
        for (let k = cand.length - 1; k >= 0; k--) {
          const bi = cand[k];
          const alloc = allocs[bi];
          const off0 = alloc.stripOffset;
          const count = alloc.stripCount;
          const sz = alloc.size;
          for (let si = 0; si < count; si++) {
            const off = (off0 + si) * STRIP_FLOATS;
            const ts = stripBuffer[off];
            const te = stripBuffer[off + 1];
            if (tN < ts || tN >= te) continue;
            const yo = stripBuffer[off + 2];
            if (mouseBytes >= yo && mouseBytes < yo + sz) return alloc;
            break;
          }
        }
        return null;
      }

      // Fallback (no stripBuffer): full scan.
      for (let bi = allocs.length - 1; bi >= 0; bi--) {
        const alloc = allocs[bi];
        const off0 = alloc.stripOffset;
        const count = alloc.stripCount;
        const sz = alloc.size;
        for (let si = 0; si < count; si++) {
          const off = (off0 + si) * STRIP_FLOATS;
          const ts = stripBuffer[off];
          const te = stripBuffer[off + 1];
          if (tN < ts || tN >= te) continue;
          const yo = stripBuffer[off + 2];
          if (mouseBytes >= yo && mouseBytes < yo + sz) return alloc;
          break;
        }
      }
      return null;
    },
    [allocs, stripBuffer, timeOrigin, xToTime, yToBytes, plotW, plotH, stripIndex],
  );

  // rAF-throttle the hover hit-test. For 20k+ allocs the per-mousemove
  // scan would otherwise eat 5-10ms each at 60+Hz, dropping frames on
  // the canvas redraw that hoverAlloc itself triggers.
  const hoverRafRef = useRef<number | null>(null);
  const hoverPendingRef = useRef<{ mx: number; my: number } | null>(null);

  // Imperative DOM update for the hover card. Bypasses React entirely
  // so 60Hz hover motion doesn't re-render this 1000-line component.
  const updateHoverCard = useCallback(() => {
    const card = hoverCardRef.current;
    if (!card) return;
    const hb = hoverAllocRef.current;
    const ha = hoverAnomalyRef.current;
    if (!hb && !ha) {
      if (card.style.display !== "none") card.style.display = "none";
      return;
    }
    const eb = hcEyebrowRef.current!;
    const pr = hcPrimaryRef.current!;
    const se = hcSecondaryRef.current!;
    const te = hcTertiaryRef.current!;
    if (ha) {
      const color = ANOMALY_COLORS[ha.anomaly.type];
      card.style.borderLeft = `2px solid ${color}`;
      eb.style.color = color;
      eb.textContent = ha.anomaly.type === "pending_free" ? "Pending Free" : "Leak Suspect";
      pr.textContent = formatBytes(ha.anomaly.size);
      se.textContent = ha.anomaly.label;
      te.textContent = formatTopFrame(ha.anomaly.top_frame_idx, framePool);
    } else if (hb) {
      if (hb.isHidden) {
        card.style.borderLeft = "2px solid rgba(250,250,250,0.72)";
        eb.style.color = "var(--fg-faint)";
        eb.textContent = "Hidden Allocations";
        pr.textContent = formatBytes(hb.size);
        se.textContent = `${(hb.hiddenCount ?? 1).toLocaleString()} allocations grouped in this interval`;
        te.textContent = hb.hiddenReason || "Current display budget is too small to expand detailed stacks here.";
      } else {
        card.style.borderLeft = "2px solid var(--accent)";
        eb.style.color = "var(--fg-faint)";
        eb.textContent = "Block";
        pr.textContent = formatBytes(hb.size);
        se.textContent = formatTopFrame(hb.top_frame_idx, framePool) || `0x${hb.addr.toString(16)}`;
        const span = hb.free_us - hb.alloc_us;
        const dur = data.time_axis === "event_ordinal"
          ? `${Math.round(span).toLocaleString()} events`
          : `${(span / 1e6).toFixed(4)}s`;
        te.textContent = hb.alive ? `${dur} · alive` : dur;
      }
    }
    card.style.display = "block";
  }, [framePool, data.time_axis]);

  const runHoverDetection = useCallback(() => {
    hoverRafRef.current = null;
    const pos = hoverPendingRef.current;
    hoverPendingRef.current = null;
    if (!pos) return;
    const { mx, my } = pos;

    // Compute new hover targets first; only commit + redraw if anything
    // actually changed. (Equivalent to React's automatic bail-out when
    // setState is called with the same identity — which we lost going
    // imperative. Without this, mouse-moves inside a single alloc
    // trigger a redraw every frame.)
    let nextAnomaly: { anomaly: Anomaly; x: number; y: number } | null = null;
    let nextBlock: TimelineAlloc | null = null;
    if (my < MARGIN.top && my >= MARGIN.top - FLAG_SIZE - 2) {
      const flagLimit = Math.min(anomalies.length, TIMELINE_FLAG_LIMIT);
      for (let ai = 0; ai < flagLimit; ai++) {
        const anomaly = anomalies[ai];
        const fx = timeToX(usToView(anomaly.alloc_us));
        if (Math.abs(mx - fx) < FLAG_SIZE) {
          nextAnomaly = { anomaly, x: mx, y: my };
          break;
        }
      }
    }
    if (!nextAnomaly) nextBlock = hitTest(mx, my);

    const prevAnomaly = hoverAnomalyRef.current;
    const prevBlock = hoverAllocRef.current;
    const anomalySame = prevAnomaly?.anomaly === nextAnomaly?.anomaly;
    if (anomalySame && prevBlock === nextBlock) return;

    hoverAnomalyRef.current = nextAnomaly;
    hoverAllocRef.current = nextBlock;
    updateHoverCard();
    invalidate();
  }, [anomalies, timeToX, usToView, hitTest, updateHoverCard]);

  const handleMouseMove = useCallback(
    (e: React.MouseEvent) => {
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      // Ruler dragging — clamp to plot area, update immediately.
      if (rulerDragRef.current) {
        const drag = rulerDragRef.current;
        const cy = Math.max(MARGIN.top, Math.min(MARGIN.top + plotH, my));
        const cx = Math.max(MARGIN.left, Math.min(MARGIN.left + plotW, mx));
        drag.endPx = drag.type === "vertical" ? { x: drag.startPx.x, y: cy } : { x: cx, y: drag.startPx.y };
        invalidate();
        return;
      }

      // Selection rectangle dragging — immediate.
      if (selStartRef.current) {
        const cx = Math.max(MARGIN.left, Math.min(MARGIN.left + plotW, mx));
        const cy = Math.max(MARGIN.top, Math.min(MARGIN.top + plotH, my));
        selRectRef.current = { x1: selStartRef.current.x, y1: selStartRef.current.y, x2: cx, y2: cy };
        invalidate();
        return;
      }

      // Pan while Ctrl/Cmd is held.
      if (panDragRef.current) {
        const pan = panDragRef.current;
        const dx = mx - pan.x;
        const dy = my - pan.y;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) pan.moved = true;
        const [x0, x1] = pan.xRange;
        const xSpan = x1 - x0;
        const xShift = -(dx / plotW) * xSpan;
        viewRangeRef.current = clampXRange(x0 + xShift, x1 + xShift);

        const [y0, y1] = pan.yRange;
        const ySpan = y1 - y0;
        if (Math.abs(dy) > 0) {
          const yShift = (dy / plotH) * ySpan;
          manualYRangeRef.current = clampYRange(y0 + yShift, y1 + yShift);
        }
        invalidate();
        return;
      }

      const rulerHit = hitTestRuler(mx, my);
      const nextHoverRulerId = rulerHit?.id ?? null;
      if (hoverRulerIdRef.current !== nextHoverRulerId) {
        hoverRulerIdRef.current = nextHoverRulerId;
        invalidate();
      }

      // Non-drag hover — coalesce to rAF so fast mouse motion doesn't
      // trigger N hitTests per frame.
      hoverPendingRef.current = { mx, my };
      if (hoverRafRef.current === null) {
        hoverRafRef.current = requestAnimationFrame(runHoverDetection);
      }
    },
    [plotW, plotH, runHoverDetection, viewRangeRef, clampXRange, clampYRange, hitTestRuler],
  );

  const handleWheel = useCallback(
    (e: WheelEvent) => {
      e.preventDefault();
      const rect = canvasRef.current!.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      if (mx < MARGIN.left || mx > MARGIN.left + plotW || my < MARGIN.top || my > MARGIN.top + plotH) return;

      const zoom = Math.exp(-e.deltaY * 0.0015);
      const [x0, x1] = viewRangeRef.current;
      const cursorT = xToTime(mx);
      const leftFrac = (cursorT - x0) / Math.max(1e-9, x1 - x0);
      const newSpan = (x1 - x0) / zoom;
      const newMin = cursorT - newSpan * leftFrac;
      viewRangeRef.current = clampXRange(newMin, newMin + newSpan);

      if (e.shiftKey) {
        const [y0, y1] = manualYRangeRef.current ?? yRangeRef.current;
        const cursorB = yToBytes(my);
        const yFrac = (cursorB - y0) / Math.max(1e-9, y1 - y0);
        const ySpan = (y1 - y0) / zoom;
        const yMin = cursorB - ySpan * yFrac;
        manualYRangeRef.current = clampYRange(yMin, yMin + ySpan);
      }
      invalidate();
    },
    [plotW, plotH, viewRangeRef, xToTime, yToBytes, clampXRange, clampYRange],
  );


  useEffect(() => {
    const canvas = canvasRef.current!;
    canvas.addEventListener("wheel", handleWheel, { passive: false });
    return () => canvas.removeEventListener("wheel", handleWheel);
  }, [handleWheel]);

  const handleKeyDown = (e: React.KeyboardEvent) => {
    const key = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      if (key === "0") {
        e.preventDefault();
        select(null);
        resetView();
        if (data.region) loadRegion(null);
      } else if (key === "f") {
        e.preventDefault();
        canvasRef.current?.parentElement?.querySelector<HTMLInputElement>("input[type=search]")?.focus();
      }
      return;
    }
    if (key === "z" && e.shiftKey) { zoomSelection(); return; }
    if (key === "k" && selection && !busy && !e.repeat) {
      saveMark(selection);
      return;
    }
    keysDownRef.current.add(key);

    // Escape dismisses ruler
    if (key === "escape") {
      select(null);
      rulersRef.current = [];
      hoverRulerIdRef.current = null;
      rulerDragRef.current = null;
      invalidate();
      e.preventDefault();
      return;
    }

    if (key === "delete" || key === "backspace") {
      if (hoverRulerIdRef.current != null) {
        deleteRuler(hoverRulerIdRef.current);
        e.preventDefault();
      }
      return;
    }

    // Ctrl/Cmd+C copy trace is handled by <TimelineDetailPanel /> since
    // that component owns the current AllocationDetail.

    // Navigation keys are handled by rAF loop below
    if ("adws".includes(key) || key.startsWith("arrow")) {
      e.preventDefault();
    }
  };

  const handleKeyUp = useCallback((e: React.KeyboardEvent) => {
    keysDownRef.current.delete(e.key.toLowerCase());
  }, []);

  useNavigation({
    keysDownRef, viewRangeRef, yRangeRef, manualYRangeRef,
    peakBytes: data.peak_bytes,
    timeMin: data.time_min,
    timeMax: data.time_max,
    xAxisMode, totalXRange, invalidate,
  });

  const handleMouseDown = useCallback(
    (e: React.MouseEvent) => {
      if (e.button !== 0) return;
      (e.currentTarget as HTMLElement).focus();
      const rect = e.currentTarget.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;

      if (my >= 35 && my < 35 + count * ROW && mx >= MARGIN.left && mx <= MARGIN.left + plotW) {
        const t = xToTime(mx);
        const row = lanes[firstLane + Math.floor((my - 35) / ROW)];
        const source = xAxisMode === "event" && eventTimesArr
          ? data.time_min + eventTimesArr[Math.max(0, Math.floor(t))] : t;
        const hit = row[firstVisible(row, source)];
        if (hit && usToView(hit.start) <= t) loadRegion([hit.start, hit.end]);
        return;
      }
      const rulerHit = hitTestRuler(mx, my);
      if (rulerHit?.close) {
        deleteRuler(rulerHit.id);
        e.preventDefault();
        return;
      }

      // Start ruler if R or T is held — clamp to plot area
      const cy = Math.max(MARGIN.top, Math.min(MARGIN.top + plotH, my));
      const cx = Math.max(MARGIN.left, Math.min(MARGIN.left + plotW, mx));
      if (keysDownRef.current.has("r")) {
        rulerDragRef.current = { type: "vertical", startPx: { x: cx, y: cy }, endPx: { x: cx, y: cy } };
        return;
      }
      if (keysDownRef.current.has("t")) {
        rulerDragRef.current = { type: "horizontal", startPx: { x: cx, y: cy }, endPx: { x: cx, y: cy } };
        return;
      }

      if (mx < MARGIN.left || mx > MARGIN.left + plotW || my < MARGIN.top || my > MARGIN.top + plotH) {
        return;
      }

      if (!e.ctrlKey && !e.metaKey) {
        // Shift+drag = selection rectangle / zoom-to-box.
        const sx = Math.max(MARGIN.left, Math.min(MARGIN.left + plotW, mx));
        const sy = Math.max(MARGIN.top, Math.min(MARGIN.top + plotH, my));
        selStartRef.current = { x: sx, y: sy };
        return;
      }

      // Ctrl/Cmd drag = pan. Seed Y from the current painted range so
      // panning vertically works even when auto-fit is active.
      panDragRef.current = {
        x: mx,
        y: my,
        xRange: [...viewRangeRef.current],
        yRange: manualYRangeRef.current ?? [...yRangeRef.current],
        moved: false,
      };
    },
    [plotW, plotH, viewRangeRef, hitTestRuler, deleteRuler, lanes, firstLane, count, eventTimesArr, xAxisMode, data.time_min, xToTime, usToView, loadRegion],
  );

  const handleMouseUp = useCallback(
    (e: React.MouseEvent) => {
      // Finish ruler drag
      if (rulerDragRef.current) {
        const ruler = {
          type: rulerDragRef.current.type,
          startPx: rulerDragRef.current.startPx,
          endPx: rulerDragRef.current.endPx,
        };
        const span = ruler.type === "vertical"
          ? Math.abs(ruler.endPx.y - ruler.startPx.y)
          : Math.abs(ruler.endPx.x - ruler.startPx.x);
        if (span > 4) {
          const stored = toStoredRuler(ruler);
          rulersRef.current = [...rulersRef.current, stored];
          hoverRulerIdRef.current = stored.id;
        }
        rulerDragRef.current = null;
        invalidate();
        return;
      }

      if (panDragRef.current) {
        const pan = panDragRef.current;
        panDragRef.current = null;
        const rect = e.currentTarget.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        if (!pan.moved) {
          if (!maybeResetFromShortDoubleClick(mx, my)) {
            const anomHover = hoverAnomalyRef.current;
            if (anomHover) {
              const a = allocs.find((x) => x.addr === anomHover.anomaly.addr);
              setSelectedAlloc(a ? { addr: a.addr, alloc_us: a.alloc_us } : null);
            } else {
              const hit = hoverAllocRef.current ?? hitTest(mx, my);
              setSelectedAlloc(hit && !hit.isHidden ? { addr: hit.addr, alloc_us: hit.alloc_us } : null);
            }
          }
        }
        invalidate();
        return;
      }

      if (selStartRef.current) {
        const rect = e.currentTarget.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;
        const dx = Math.abs(mx - selStartRef.current.x);
        const dy = Math.abs(my - selStartRef.current.y);

        if (dx > 5 || dy > 5) {
          // Selection rectangle → zoom both X and Y into the region.
          // Clamp to plot bounds so dragging past the axis doesn't produce
          // a negative / out-of-range span.
          const cx1 = Math.max(MARGIN.left, Math.min(selStartRef.current.x, mx));
          const cx2 = Math.min(MARGIN.left + plotW, Math.max(selStartRef.current.x, mx));
          const cy1 = Math.max(MARGIN.top, Math.min(selStartRef.current.y, my));
          const cy2 = Math.min(MARGIN.top + plotH, Math.max(selStartRef.current.y, my));
          const newTMin = xToTime(cx1);
          const newTMax = xToTime(cx2);
          if (!e.shiftKey && !e.altKey) {
            if (dx > 5) {
              const events = eventTimesArr;
              const source = (t: number) => xAxisMode === "event" && events?.length
                ? data.time_min + events[Math.max(0, Math.min(events.length - 1, t))] : t;
              select([source(Math.floor(newTMin)), source(Math.ceil(newTMax))]);
            }
            selStartRef.current = null;
            selRectRef.current = null;
            invalidate();
            return;
          }
          const minSpan = xAxisMode === "event" ? 1 : 100;
          if (newTMax - newTMin > minSpan) {
            viewRangeRef.current = [newTMin, newTMax];
          }
          // Y: top of rect → larger bytes, bottom → smaller. Only commit
          // if the drag is tall enough to distinguish from a pure X drag.
          if (Math.abs(cy2 - cy1) > 8) {
            const [yMinCur, yMaxCur] = yRangeRef.current;
            const bTop = yToBytes(cy1);
            const bBot = yToBytes(cy2);
            const minY = Math.max(0, Math.min(bTop, bBot));
            const maxY = Math.min(yMaxCur, Math.max(bTop, bBot));
            if (maxY - minY > (yMaxCur - yMinCur) * 0.01) {
              manualYRangeRef.current = [minY, maxY];
            }
          }
          invalidate();
        } else {
          // Click → commit whatever hover was already locked on to. The
          // rAF-tracked hoverAllocRef / hoverAnomalyRef is what the user
          // was seeing in the hover card, so selecting the same thing is
          // "what you see is what you pick" — avoids losing thin strips
          // to 1-2 px mousedown drift that a fresh hitTest would catch.
          if (!maybeResetFromShortDoubleClick(mx, my)) {
            const anomHover = hoverAnomalyRef.current;
            if (anomHover) {
              // Anomaly flags carry an addr only — resolve the exact
              // alloc via alloc_us from the live list.
              const a = allocs.find((x) => x.addr === anomHover.anomaly.addr);
              setSelectedAlloc(a ? { addr: a.addr, alloc_us: a.alloc_us } : null);
            } else {
              const hit = hoverAllocRef.current ?? hitTest(mx, my);
              setSelectedAlloc(hit && !hit.isHidden ? { addr: hit.addr, alloc_us: hit.alloc_us } : null);
            }
          }
        }
      }
      selStartRef.current = null;
      selRectRef.current = null;
      invalidate();
    },
    [hitTest, xToTime, yToBytes, plotW, plotH, xAxisMode, setSelectedAlloc, allocs, toStoredRuler, maybeResetFromShortDoubleClick, eventTimesArr, data.time_min],
  );

  const cursorStyle = rulerDragRef.current
    ? (rulerDragRef.current.type === "vertical" ? "ns-resize" : "ew-resize")
    : panDragRef.current
      ? "grabbing"
      : "crosshair";
  const stackMatchLabel = stackTerms.length === 0
    ? ""
    : `${selectedStackMatchOrdinal >= 0 ? selectedStackMatchOrdinal + 1 : 0}/${stackMatches.length}`;

  return (
    <div>
      <div style={{ position: "relative", cursor: cursorStyle }}>
        {stats && <div className="region-stats" style={{top: 36 + count * ROW}}>
          <strong>{regions.find((r) => r.start === range?.[0] && r.end === range?.[1])?.name ?? "Selection"}</strong>
          {([["Peak",stats.peak], ["Allocated",stats.volume], ["Freed",stats.released],
             ["Net",stats.net], ["Live at end",stats.live]] as const).map(([k,v]) =>
            <span key={k} title={v.toLocaleString()+" bytes"}>{k} <b>{v<0?"−":""}{formatBytes(Math.abs(v))}</b></span>)}
        </div>}
        <div className="region-tools">
          {lanes.length > count && <>
            <button disabled={!firstLane} onClick={() => setLaneOffset(firstLane-1)}>↑</button>
            <button disabled={firstLane+count === lanes.length} onClick={() => setLaneOffset(firstLane+1)}>↓</button>
          </>}
          <RegionMarks data={data} selection={selection}/>
          {selection && <>
            <span>{selection.join(" – ")}</span>
            <button onClick={zoomSelection}>Zoom</button>
            <button className="primary" disabled={busy} onClick={() => loadRegion(selection)}>Load stacks</button>
            <button aria-label="Clear selection" onClick={() => select(null)}>×</button>
          </>}
          {!selection && regions.length > 0 && (
            <select aria-label="Load training region" value="" disabled={busy}
              onChange={(e) => {
                const r = regions[Number(e.target.value)];
                if (r) loadRegion([r.start, r.end]);
              }}>
              <option disabled value="">Load region…</option>
              {regions.map((r, i) => <option key={i} value={i}>{r.name} · {r.start}–{r.end}</option>)}
            </select>
          )}
          {data.region && <button disabled={busy} title={data.region.join(" – ")} onClick={() => loadRegion(null)}>Full trace</button>}
          {!selection && !data.region && !regions.length && <span>Drag to select a region</span>}
        </div>
        <div
          className="tl-stack-search"
          onMouseDown={(e) => e.stopPropagation()}
          onMouseMove={(e) => e.stopPropagation()}
          onWheel={(e) => e.stopPropagation()}
        >
          <input
            type="search"
            value={stackQuery}
            placeholder="stack search"
            spellCheck={false}
            onChange={(e) => setStackQuery(e.target.value)}
            onKeyDown={(e) => {
              e.stopPropagation();
              if (e.key === "Enter") {
                selectStackMatch(e.shiftKey ? -1 : 1);
                e.preventDefault();
              } else if (e.key === "Escape") {
                setStackQuery("");
                e.preventDefault();
              }
            }}
          />
          <button
            type="button"
            aria-label="Previous stack match"
            disabled={stackMatches.length === 0}
            onClick={() => selectStackMatch(-1)}
          >
            Prev
          </button>
          <button
            type="button"
            aria-label="Next stack match"
            disabled={stackMatches.length === 0}
            onClick={() => selectStackMatch(1)}
          >
            Next
          </button>
          <span>{stackMatchLabel}</span>
        </div>
        <canvas
          ref={glCanvasRef}
          style={{ position: "absolute", top: 0, left: 0, zIndex: 0, pointerEvents: "none" }}
        />
        <canvas
          ref={canvasRef}
          className="tl-canvas"
          style={{ position: "relative", zIndex: 1, background: "transparent" }}
          tabIndex={0}
          onKeyDown={handleKeyDown}
          onKeyUp={handleKeyUp}
          onMouseMove={handleMouseMove}
          onBlur={() => keysDownRef.current.clear()}

          onMouseDown={handleMouseDown}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            if (hoverRafRef.current !== null) {
              cancelAnimationFrame(hoverRafRef.current);
              hoverRafRef.current = null;
            }
            hoverPendingRef.current = null;
            hoverAllocRef.current = null;
            hoverAnomalyRef.current = null;
            hoverRulerIdRef.current = null;
            updateHoverCard();
            selStartRef.current = null;
            selRectRef.current = null;
            panDragRef.current = null;
            if (rulerDragRef.current) rulerDragRef.current = null;
            invalidate();
          }}
        />
        {/* Hover card skeleton — content is written imperatively by
            updateHoverCard() to avoid re-rendering PhaseTimeline on
            every mousemove. display:none when not hovered. */}
        <div
          ref={hoverCardRef}
          className="tl-hover-card"
          style={{
            right: MARGIN.right + 8,
            top: MARGIN.top + 8,
            display: "none",
            borderLeft: "2px solid var(--accent)",
          }}
        >
          <div
            ref={hcEyebrowRef}
            className="eyebrow"
            style={{ letterSpacing: "0.14em", marginBottom: 4 }}
          />
          <div
            ref={hcPrimaryRef}
            className="mono"
            style={{ color: "var(--fg)", fontSize: 14, marginBottom: 2 }}
          />
          <div
            ref={hcSecondaryRef}
            className="mono"
            style={{ color: "var(--fg-muted)", fontSize: 11, marginBottom: 2 }}
          />
          <div
            ref={hcTertiaryRef}
            className="mono faint"
            style={{ fontSize: 10 }}
          />
        </div>
      </div>

      <style>{`
        /* Each canvas keeps tabIndex for keyboard nav, but we hide their
           individual focus rings. The wrapping .tl-frame picks up
           :focus-within and draws a single outline around the two plots
           so they read as one unit. */
        .tl-canvas:focus,
        .tl-canvas:focus-visible { outline: none; }
        .tl-frame {
          position: relative;
          outline: 1px solid transparent;
          outline-offset: 0;
          transition: outline-color 160ms var(--ease, ease);
        }
        .tl-frame:focus-within {
          outline-color: rgba(217,249,157,0.7);
        }

        .tl-tooltip {
          position: absolute;
          background: rgba(10,10,11,0.96);
          border: 1px solid var(--border-strong);
          padding: 10px 14px;
          font-size: 12px;
          pointer-events: none;
          max-width: 360px;
          line-height: 1.5;
          backdrop-filter: blur(12px);
          box-shadow: 0 8px 24px rgba(0,0,0,0.5);
        }
        .tl-stack-search {
          position: absolute;
          top: 4px;
          left: 96px;
          z-index: 4;
          display: grid;
          grid-template-columns: minmax(150px, 260px) auto auto 52px;
          align-items: center;
          gap: 6px;
          pointer-events: auto;
          font-family: var(--font-mono);
          font-size: 11px;
        }
        .tl-stack-search input,
        .tl-stack-search button,
        .tl-stack-search span {
          height: 24px;
          box-sizing: border-box;
          border: 1px solid rgba(250,250,250,0.16);
          background: rgba(10,10,11,0.78);
          color: var(--fg-muted);
          backdrop-filter: blur(12px);
          -webkit-backdrop-filter: blur(12px);
        }
        .tl-stack-search input {
          min-width: 0;
          padding: 0 8px;
          outline: none;
        }
        .tl-stack-search input:focus {
          border-color: rgba(255,255,255,0.45);
          color: var(--fg);
        }
        .tl-stack-search button {
          padding: 0 8px;
          cursor: pointer;
        }
        .tl-stack-search button:disabled {
          color: var(--fg-dim);
          cursor: default;
          opacity: 0.55;
        }
        .tl-stack-search button:not(:disabled):hover {
          border-color: rgba(255,255,255,0.38);
          color: var(--fg);
        }
        .tl-stack-search span {
          display: inline-flex;
          align-items: center;
          justify-content: center;
          padding: 0 6px;
          color: var(--fg-faint);
        }
        .tl-hover-card {
          position: absolute;
          background: rgba(10,10,11,0.55);
          border: 1px solid rgba(42,42,47,0.6);
          padding: 10px 14px;
          font-size: 12px;
          pointer-events: none;
          max-width: 340px;
          min-width: 180px;
          line-height: 1.5;
          backdrop-filter: blur(16px) saturate(1.1);
          -webkit-backdrop-filter: blur(16px) saturate(1.1);
          z-index: 3;
        }
        .tl-hint {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 6px;
          margin-top: 8px;
          padding: 8px 12px;
          border-top: 1px solid var(--divider);
          font-size: 11px;
          color: var(--fg-muted);
          letter-spacing: 0.02em;
        }
        .tl-hint-sep {
          color: var(--fg-dim);
          margin: 0 4px;
        }
        .tl-hint-slash {
          color: var(--fg-dim);
          margin: 0 2px;
        }
        .tl-kbd {
          display: inline-flex;
          align-items: center;
          padding: 1px 6px;
          min-width: 20px;
          justify-content: center;
          font-family: var(--font-mono);
          font-size: 10px;
          font-weight: 500;
          color: var(--fg);
          background: var(--bg-elev-2);
          border: 1px solid var(--border-strong);
          border-bottom-width: 2px;
          letter-spacing: 0.04em;
        }
      `}</style>
    </div>
  );
}
