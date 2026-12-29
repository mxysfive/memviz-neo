/**
 * Two-stage worker pool.
 *
 * Stage 1 — parse: K WASM workers, pickle → IR JSON.
 * Stage 2 — layout: K pure-JS workers, IR → full RankData. Layout
 *   workers retain the indexed JSON locally. During load they emit
 *   only a summary to the main thread. This is the key move
 *   that keeps main-thread long tasks near-zero during a 128-rank
 *   load: no structured-clone-a-full-RankData-per-flush.
 *
 * requestFull expands indexed snapshots once. Per-layout GPU buffers
 * transfer to the main thread, which keeps a bounded recent region cache.
 */

// @ts-ignore — Vite handles this URL pattern for WASM
import wasmUrl from "../../../wasm/pkg/memviz_wasm_bg.wasm?url";
import type { RankData } from "./index";
import { regionCache } from "./regionCache";

export interface WorkerTask {
  rank: number;
  file?: File;
  getBuffer?: () => Promise<ArrayBuffer>;
  size?: number;
}

import type { RankSummary } from "../types/snapshot";
export type { RankSummary };

export type LoadPhase =
  | "compile_wasm"
  | "init_workers"
  | "parsing"
  | "done";

export interface ProgressSnapshot {
  completed: number;
  inFlight: number;
  total: number;
  progress: number;
  bytesLoaded: number;
  bytesTotal: number;
  activeMs: number;
  phase: LoadPhase;
  inFlightRanks: number[];
  poolSize: number;
}

export interface WorkerPool {
  processAll: (tasks: WorkerTask[]) => Promise<void>;
  requestFull: (rank: number, opts?: { layoutLimit?: number; region?: [number, number] }) => Promise<RankData>;
  terminate: () => void;
}

interface PendingRequest {
  resolve: (data: RankData) => void;
  reject: (err: Error) => void;
}

export function createWorkerPool(
  onSummary: (rank: number, summary: RankSummary) => void,
  onError: (rank: number, error: string) => void,
  onProgress: (snap: ProgressSnapshot) => void,
  opts?: { poolSize?: number; summaryOnly?: boolean },
): WorkerPool {
  const requested = opts?.poolSize ?? Math.min(navigator.hardwareConcurrency || 4, 8);
  const K = Math.max(1, Math.min(requested, 32));

  const parseWorkers: Worker[] = [];
  for (let i = 0; i < K; i++) {
    parseWorkers.push(new Worker(new URL("./parseWorker.ts", import.meta.url), { type: "module" }));
  }
  const layoutWorkers: Worker[] = [];
  for (let i = 0; i < K; i++) {
    layoutWorkers.push(new Worker(new URL("./layoutWorker.ts", import.meta.url), { type: "module" }));
  }

  // Which layout worker produced each rank — used to route requestFull.
  const rankOwner = new Map<number, Worker>();
  // Outstanding requestFull promises keyed by requestId.
  const pendingFullRequests = new Map<number, PendingRequest>();
  const deferred = new Map<number, { file: File; worker: Worker }>();
  const expanding = new Map<number, {resolve: () => void; reject: (e: Error) => void; ready: Promise<void>}>();
  const recent = regionCache();
  let last: RankData | undefined;
  let nextRequestId = 1;

  let terminated = false;

  // Hot-path timing. Aggregated into window.__memvizStats on each
  // processAll run so the extension can pull it out after a load and
  // identify which handler is producing main-thread long tasks.
  const stats: Record<string, { count: number; sumMs: number; maxMs: number }> = {};
  function timed<T>(label: string, fn: () => T): T {
    const t0 = performance.now();
    const r = fn();
    const dur = performance.now() - t0;
    const s = stats[label] || (stats[label] = { count: 0, sumMs: 0, maxMs: 0 });
    s.count++;
    s.sumMs += dur;
    if (dur > s.maxMs) s.maxMs = dur;
    return r;
  }
  if (typeof window !== "undefined" && import.meta.env.DEV) {
    (window as any).__memvizStats = stats;
  }

  async function processAll(tasks: WorkerTask[]) {
    if (terminated || tasks.length === 0) return;

    const total = tasks.length;
    const parseBusyRank: number[] = new Array(K).fill(-1);
    const parseBusyTaskIdx: number[] = new Array(K).fill(-1);
    const layoutBusyRank: number[] = new Array(K).fill(-1);
    const readLoadedByTask = new Float64Array(total);
    const readTotalByTask = new Float64Array(total);
    const readDoneByTask = new Uint8Array(total);
    for (let i = 0; i < total; i++) {
      readTotalByTask[i] = tasks[i].size ?? tasks[i].file?.size ?? 0;
    }
    const wallStart = performance.now();

    const snap = (completed: number, phase: LoadPhase): ProgressSnapshot => {
      const inFlightRanks: number[] = [];
      for (const r of parseBusyRank) if (r >= 0) inFlightRanks.push(r);
      for (const r of layoutBusyRank) if (r >= 0) inFlightRanks.push(r);
      let partial = 0;
      for (let i = 0; i < parseBusyTaskIdx.length; i++) {
        const taskIdx = parseBusyTaskIdx[i];
        if (taskIdx < 0) continue;
        const totalBytes = readTotalByTask[taskIdx];
        const readFrac = totalBytes > 0
          ? Math.min(1, readLoadedByTask[taskIdx] / totalBytes)
          : (readDoneByTask[taskIdx] ? 1 : 0);
        // File read is observable; pickle decode is a synchronous WASM
        // call, so hold the bar at a known "decoding" band until the IR
        // arrives. The worker grid + elapsed time show that work is alive.
        partial += readDoneByTask[taskIdx] ? 0.55 : readFrac * 0.5;
      }
      for (const r of layoutBusyRank) if (r >= 0) partial += 0.85;
      let bytesLoaded = 0;
      let bytesTotal = 0;
      for (let i = 0; i < total; i++) {
        bytesLoaded += readLoadedByTask[i];
        bytesTotal += readTotalByTask[i];
      }
      return {
        completed,
        inFlight: inFlightRanks.length,
        total,
        progress: Math.min(1, Math.max(0, (completed + partial) / Math.max(1, total))),
        bytesLoaded,
        bytesTotal,
        activeMs: performance.now() - wallStart,
        phase,
        inFlightRanks,
        poolSize: K,
      };
    };

    // Coalesce onProgress to one call per animation frame. Without this,
    // worker messages (128 ranks × ~8 events = ~1000 pumps) fire per-message
    // fileStore.set()s that slice vsync windows and drop frames in the
    // timeline's WebGL render.
    let rafPending = false;
    let pendingSnap: ProgressSnapshot | null = null;
    const flushProgress = () => {
      rafPending = false;
      if (pendingSnap && !terminated) {
        const s = pendingSnap;
        pendingSnap = null;
        timed("onProgress", () => onProgress(s));
      }
    };
    const scheduleProgress = (s: ProgressSnapshot) => {
      pendingSnap = s;
      if (rafPending) return;
      rafPending = true;
      (typeof requestAnimationFrame === "function"
        ? requestAnimationFrame
        : (cb: FrameRequestCallback) => setTimeout(cb, 16))(flushProgress);
    };

    // Phase transitions (compile_wasm, init_workers, done) are rare —
    // emit these synchronously so the UI gate flips instantly.
    onProgress(snap(0, "compile_wasm"));
    const wasmBytes = await fetch(wasmUrl).then((r) => r.arrayBuffer());
    const wasmModule = await WebAssembly.compile(wasmBytes);
    onProgress(snap(0, "init_workers"));

    await Promise.all(parseWorkers.map((w) => new Promise<void>((resolve, reject) => {
      w.onmessage = (e) => {
        if (e.data.type === "ready") resolve();
        else if (e.data.type === "error") reject(new Error(e.data.error));
      };
      w.postMessage({ type: "init", wasmModule });
    })));

    let completed = 0;
    let nextTaskIdx = 0;
    const layoutQueue: { rank: number; ir: string }[] = [];
    const idleParseWorkers: Worker[] = [...parseWorkers];
    const idleLayoutWorkers: Worker[] = [...layoutWorkers];

    interface Timing { rank: number; wasmMs: number; irKB: number; layoutMs: number; totalMs: number; }
    const timings = new Map<number, Timing>();
    const startedAt = new Map<number, number>();
    const heartbeat = setInterval(() => {
      if (!terminated) scheduleProgress(snap(completed, completed >= total ? "done" : "parsing"));
    }, 1000);

    scheduleProgress(snap(0, "parsing"));

    await new Promise<void>((resolveAll) => {
      function maybeFinish() {
        const parseDone = nextTaskIdx >= tasks.length && idleParseWorkers.length === parseWorkers.length;
        const layoutDone = layoutQueue.length === 0 && idleLayoutWorkers.length === layoutWorkers.length;
        if (parseDone && layoutDone) resolveAll();
      }

      function dispatchParseIfPossible() {
        while (idleParseWorkers.length > 0 && nextTaskIdx < tasks.length) {
          const worker = idleParseWorkers.shift()!;
          const wIdx = parseWorkers.indexOf(worker);
          const taskIdx = nextTaskIdx++;
          const task = tasks[taskIdx];
          parseBusyRank[wIdx] = task.rank;
          parseBusyTaskIdx[wIdx] = taskIdx;
          startedAt.set(task.rank, performance.now());
          scheduleProgress(snap(completed, "parsing"));
          if (task.file) {
            worker.postMessage({ type: "parse", rank: task.rank, summaryOnly: opts?.summaryOnly, file: task.file });
          } else if (task.getBuffer) {
            task.getBuffer().then((buffer) => {
              if (readTotalByTask[taskIdx] <= 0) readTotalByTask[taskIdx] = buffer.byteLength;
              readLoadedByTask[taskIdx] = buffer.byteLength;
              readDoneByTask[taskIdx] = 1;
              scheduleProgress(snap(completed, "parsing"));
              worker.postMessage({ type: "parse", rank: task.rank, summaryOnly: opts?.summaryOnly, buffer }, [buffer]);
            }).catch((err) => {
              onError(task.rank, `File read failed: ${err}`);
              parseBusyRank[wIdx] = -1;
              parseBusyTaskIdx[wIdx] = -1;
              idleParseWorkers.push(worker);
              dispatchParseIfPossible();
              maybeFinish();
            });
          } else {
            onError(task.rank, "No file or reader for task");
            parseBusyRank[wIdx] = -1;
            parseBusyTaskIdx[wIdx] = -1;
            idleParseWorkers.push(worker);
            dispatchParseIfPossible();
            maybeFinish();
          }
        }
      }

      function dispatchLayoutIfPossible() {
        while (idleLayoutWorkers.length > 0 && layoutQueue.length > 0) {
          const worker = idleLayoutWorkers.shift()!;
          const { rank, ir } = layoutQueue.shift()!;
          const wIdx = layoutWorkers.indexOf(worker);
          layoutBusyRank[wIdx] = rank;
          rankOwner.set(rank, worker);
          scheduleProgress(snap(completed, "parsing"));
          worker.postMessage({ type: "layout", rank, ir, summaryOnly: opts?.summaryOnly || deferred.has(rank) });
        }
      }

      for (const worker of parseWorkers) {
        worker.onmessage = (e: MessageEvent) => timed("parse:msg", () => {
          const { type, rank, ir, error, wasmMs, irBytes, loaded, total: readTotal, done } = e.data;
          const wIdx = parseWorkers.indexOf(worker);
          if (type === "expanded") {
            const job = expanding.get(rank);
            if (!job) return;
            expanding.delete(rank);
            if (error) job.reject(new Error(error));
            else {
              // Messages to one layout worker are FIFO: install before requestFull.
              rankOwner.get(rank)!.postMessage({type:"install",rank,ir});
              deferred.delete(rank);
              job.resolve();
            }
            return;
          }
          const taskIdx = parseBusyTaskIdx[wIdx];
          if (type === "readProgress") {
            if (taskIdx >= 0) {
              if (readTotal > 0) readTotalByTask[taskIdx] = readTotal;
              readLoadedByTask[taskIdx] = Math.max(readLoadedByTask[taskIdx], loaded || 0);
              if (done) {
                readDoneByTask[taskIdx] = 1;
                if (readTotalByTask[taskIdx] > 0) readLoadedByTask[taskIdx] = readTotalByTask[taskIdx];
              }
              scheduleProgress(snap(completed, "parsing"));
            }
            return;
          }
          if (type === "ir") {
            if (taskIdx >= 0) {
              readDoneByTask[taskIdx] = 1;
              if (readTotalByTask[taskIdx] > 0) readLoadedByTask[taskIdx] = readTotalByTask[taskIdx];
            }
            timings.set(rank, {
              rank,
              wasmMs: Math.round(wasmMs),
              irKB: Math.round((irBytes || 0) / 1024),
              layoutMs: 0,
              totalMs: 0,
            });
            if (e.data.deferred && !opts?.summaryOnly) {
              deferred.set(rank, {file: tasks[taskIdx].file!, worker});
            }
            layoutQueue.push({ rank, ir });
            parseBusyRank[wIdx] = -1;
            parseBusyTaskIdx[wIdx] = -1;
            idleParseWorkers.push(worker);
            dispatchParseIfPossible();
            dispatchLayoutIfPossible();
          } else if (type === "error") {
            onError(rank, error);
            parseBusyRank[wIdx] = -1;
            parseBusyTaskIdx[wIdx] = -1;
            idleParseWorkers.push(worker);
            dispatchParseIfPossible();
            maybeFinish();
          }
        });
        worker.onerror = (e) => {
          const wIdx = parseWorkers.indexOf(worker);
          for (const [rank, job] of expanding) {
            if (deferred.get(rank)?.worker === worker) {
              job.reject(new Error(e.message));
              expanding.delete(rank);
            }
          }
          onError(-1, `Parse worker crashed: ${e.message}`);
          parseBusyRank[wIdx] = -1;
          parseBusyTaskIdx[wIdx] = -1;
          idleParseWorkers.push(worker);
          maybeFinish();
        };
      }

      for (const worker of layoutWorkers) {
        worker.onmessage = (e: MessageEvent) => timed(`layout:${e.data.type}`, () => {
          const { type, rank, summary, error, layoutMs, requestId, data } = e.data;
          const wIdx = layoutWorkers.indexOf(worker);
          if (type === "summary") {
            timed("onSummary", () => onSummary(rank, summary));
            completed++;
            const t = timings.get(rank);
            if (t) {
              t.layoutMs = Math.round(layoutMs);
              const start = startedAt.get(rank) ?? wallStart;
              t.totalMs = Math.round(performance.now() - start);
            }
            layoutBusyRank[wIdx] = -1;
            idleLayoutWorkers.push(worker);
            scheduleProgress(snap(completed, completed >= total ? "done" : "parsing"));
            dispatchLayoutIfPossible();
            maybeFinish();
          } else if (type === "full") {
            const p = pendingFullRequests.get(requestId);
            if (p) { pendingFullRequests.delete(requestId); p.resolve(data); }
          } else if (type === "fullMiss") {
            const p = pendingFullRequests.get(requestId);
            if (p) { pendingFullRequests.delete(requestId); p.reject(new Error(`rank ${rank} not held by worker`)); }
          } else if (type === "error") {
            if (requestId != null) {
              pendingFullRequests.get(requestId)?.reject(new Error(error));
              pendingFullRequests.delete(requestId);
              return;
            }
            onError(rank, error);
            completed++;
            layoutBusyRank[wIdx] = -1;
            idleLayoutWorkers.push(worker);
            scheduleProgress(snap(completed, completed >= total ? "done" : "parsing"));
            dispatchLayoutIfPossible();
            maybeFinish();
          }
        });
        worker.onerror = (e) => {
          const wIdx = layoutWorkers.indexOf(worker);
          onError(-1, `Layout worker crashed: ${e.message}`);
          layoutBusyRank[wIdx] = -1;
          idleLayoutWorkers.push(worker);
          maybeFinish();
        };
      }

      dispatchParseIfPossible();
    });
    clearInterval(heartbeat);
    flushProgress();

    const wallMs = Math.round(performance.now() - wallStart);
    const rows = [...timings.values()].sort((a, b) => a.rank - b.rank);
    if (rows.length > 0) {
      const sumWasm = rows.reduce((s, r) => s + r.wasmMs, 0);
      const sumLayout = rows.reduce((s, r) => s + r.layoutMs, 0);
      // eslint-disable-next-line no-console
      console.groupCollapsed(`[memviz] loaded ${rows.length} ranks in ${wallMs}ms (K=${K}) · parse Σ=${sumWasm}ms · layout Σ=${sumLayout}ms`);
      // eslint-disable-next-line no-console
      console.table(rows);
      // eslint-disable-next-line no-console
      console.groupEnd();
    }
  }

  async function requestFull(rank: number, opts?: { layoutLimit?: number; region?: [number, number] }): Promise<RankData> {
    const worker = rankOwner.get(rank);
    if (!worker) return Promise.reject(new Error(`no worker owns rank ${rank}`));
    const source = deferred.get(rank);
    if (source) {
      if (!expanding.has(rank)) {
        let resolve!: () => void, reject!: (e: Error) => void;
        const ready = new Promise<void>((ok, fail) => { resolve = ok; reject = fail; });
        expanding.set(rank, {ready, resolve, reject});
        source.worker.postMessage({ type: "expand", rank, file: source.file });
      }
      await expanding.get(rank)!.ready;
      if (terminated) throw new Error("pool terminated");
    }
    const key = JSON.stringify([rank, opts?.layoutLimit, opts?.region]);
    const hit = recent.get(key);
    if (hit) return Promise.resolve(hit);
    // Rank-wide tables never change with a new selection. Keep references
    // for this request even when other ranks finish out of order.
    const prev = last?.summary.rank === rank ? last : undefined;
    const requestId = nextRequestId++;
    return new Promise<RankData>((resolve, reject) => {
      pendingFullRequests.set(requestId, { reject, resolve(data) {
        if (prev) {
          data.traceEvents = prev.traceEvents;
          data.segments = prev.segments;
          data.framePool = prev.framePool;
          data.eventTimes = prev.eventTimes;
        }
        last = data;
        recent.put(key, data);
        resolve(data);
      }});
      worker.postMessage({ type: "requestFull", rank, requestId, reuse: !!prev, ...opts });
    });
  }

  function terminate() {
    terminated = true;
    for (const p of pendingFullRequests.values()) p.reject(new Error("pool terminated"));
    pendingFullRequests.clear();
    for (const job of expanding.values()) job.reject(new Error("pool terminated"));
    expanding.clear();
    deferred.clear();
    recent.clear();
    last = undefined;
    rankOwner.clear();
    for (const w of parseWorkers) w.terminate();
    for (const w of layoutWorkers) w.terminate();
    parseWorkers.length = 0;
    layoutWorkers.length = 0;
  }

  return { processAll, requestFull, terminate };
}
