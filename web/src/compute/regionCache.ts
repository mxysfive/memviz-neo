import type { RankData } from "./index";

// Each open run owns one bounded cache, shared by all ranks on the main thread.
// Weights are conservative estimates, not measurements of browser heap usage.
export function regionCache(budget = 128 * 1024 * 1024) {
  const entries = new Map<string, {data: RankData; bytes: number}>();
  let total = 0;
  function remove(key: string) {
    const item = entries.get(key);
    if (item) total -= item.bytes;
    entries.delete(key);
  }
  return {
    get(key: string) {
      const item = entries.get(key);
      if (!item) return;
      entries.delete(key);
      entries.set(key, item);
      return item.data;
    },
    put(key: string, data: RankData) {
      remove(key);
      const bytes = data.stripBuffer.byteLength +
        (data.stripBuffer === data.stripBufferEvent ? 0 : data.stripBufferEvent.byteLength) +
        data.traceEvents.length * 128 + data.timelineAllocs.length * 272 +
        data.stackByIdentity.size * 384 + data.eventTimes.byteLength +
        data.framePool.length * 256 + data.flame.nodes.length * 96 +
        data.summary.block_count * 128 +
        data.stackPool.reduce((n, row) => n + row.byteLength + 96, 0);
      if (bytes > budget) return;
      while (entries.size && (entries.size >= 6 || total + bytes > budget)) {
        remove(entries.keys().next().value!);
      }
      entries.set(key, {data, bytes});
      total += bytes;
    },
    clear() { total = 0; entries.clear(); },
  };
}
