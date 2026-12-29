import type { RankSummary } from "../types/snapshot";

// Only accept the versioned *first* dictionary field written by MemoryCapture.
// No pickle evaluation. Unknown formats, partial files and large headers fall
// back to the normal WASM reader.
const decoder = new TextDecoder();
const marker = "}\x94(\x8c\x11memviz_summary_v1\x94X";
const numeric = ["total_reserved","small_reserved","large_reserved","total_allocated",
  "total_active","segment_count","block_count","active_bytes","inactive_bytes",
  "baseline","peak_bytes"] as const;
export async function preview(file: Blob, rank: number): Promise<RankSummary | null> {
  const prefix = new Uint8Array(await file.slice(0, 65536).arrayBuffer());
  if (prefix[0] !== 128 || prefix[1] !== 4 || prefix[2] !== 149) return null;
  const off = 11 + marker.length;
  if (prefix.length < off+4 || String.fromCharCode(...prefix.subarray(11,off)) !== marker) return null;
  const size = new DataView(prefix.buffer).getUint32(off,true);
  const start = off + 4, end = start + size;
  if (size > 4 * 1024 * 1024 || end >= file.size) return null;
  const json = end <= prefix.length ? decoder.decode(prefix.subarray(start,end))
    : await file.slice(start,end).text();
  try {
    const { bytes, ...s } = JSON.parse(json);
    if (Number(bytes) !== file.size || !Array.isArray(s.ranges) ||
        !numeric.every(k => Number.isFinite(s[k]) && s[k] >= 0) ||
        !s.ranges.every((r: {name: string; start: number; end: number; volume: number}) =>
          typeof r.name === "string" && Number.isSafeInteger(r.start) && Number.isSafeInteger(r.end) &&
          Number.isFinite(r.volume) && r.volume >= 0 && r.start <= r.end)) return null;
    return { ...s, rank };
  } catch { return null; }
}
