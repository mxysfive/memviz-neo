/**
 * Layout worker (pool, N workers). Accepts IR JSON from the parse
 * worker and produces the summary for the main thread during load.
 * Keep the JSON for ranks opened in detail and one decoded input per
 * worker. Preview-only ranks need no cached IR until first expansion.
 *
 * Main → Worker: { type: "layout", rank, ir }
 * Worker → Main: { type: "summary", rank, summary, layoutMs, irBytes }
 *
 * Main → Worker: { type: "requestFull", rank, requestId }
 * Worker → Main: { type: "full", rank, requestId, data }
 *              | { type: "fullMiss", rank, requestId }
 *
 * Worker → Main: { type: "error", rank, error }
 */

import { indexRank, parseRank } from "./parseRank";

const irStore = new Map<number, ReturnType<typeof indexRank>>();

function extractTopLevelObject(json: string, key: string): string {
  const keyToken = `"${key}":`;
  const keyIdx = json.indexOf(keyToken);
  if (keyIdx < 0) throw new Error(`missing ${key}`);
  const start = json.indexOf("{", keyIdx + keyToken.length);
  if (start < 0) throw new Error(`missing ${key} object`);
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < json.length; i++) {
    const ch = json.charCodeAt(i);
    if (inString) {
      if (escaped) {
        escaped = false;
      } else if (ch === 92) {
        escaped = true;
      } else if (ch === 34) {
        inString = false;
      }
      continue;
    }
    if (ch === 34) {
      inString = true;
    } else if (ch === 123) {
      depth++;
    } else if (ch === 125) {
      depth--;
      if (depth === 0) return json.slice(start, i + 1);
    }
  }
  throw new Error(`unterminated ${key} object`);
}

self.onmessage = (e: MessageEvent) => {
  const { type } = e.data;

  if (type === "install") {
    irStore.set(e.data.rank, indexRank(e.data.ir));
    return;
  }

  if (type === "layout") {
    const { rank, ir } = e.data as { rank: number; ir: string };
    try {
      // Only pull `summary` out of the IR during load — it's tiny and
      // is all the main thread needs to render the rank selector.
      const t0 = performance.now();
      const summary = JSON.parse(extractTopLevelObject(ir, "summary"));
      const layoutMs = performance.now() - t0;
      if (!e.data.summaryOnly) irStore.set(rank, indexRank(ir));
      (self as any).postMessage({
        type: "summary",
        rank,
        summary,
        layoutMs,
        irBytes: ir.length,
      });
    } catch (err: any) {
      (self as any).postMessage({ type: "error", rank, error: String(err) });
    }
    return;
  }

  if (type === "requestFull") {
    const { rank, requestId, layoutLimit, region } = e.data;
    const ir = irStore.get(rank);
    if (!ir) {
      (self as any).postMessage({ type: "fullMiss", rank, requestId });
      return;
    }
    try {
      const { data } = parseRank(ir, rank, { layoutLimit, region });
      const message = e.data.reuse ? { ...data, traceEvents: undefined, segments: undefined,
        framePool: undefined, eventTimes: undefined } : data;
      // Only transfer per-request buffers. The worker retains the input tables.
      const transfer = [...new Set([data.stripBuffer.buffer, data.stripBufferEvent.buffer])];
      (self as any).postMessage({ type: "full", rank, requestId, data: message }, transfer);
    } catch (err: any) {
      (self as any).postMessage({ type: "error", rank, requestId, error: String(err) });
    }
    return;
  }
};
