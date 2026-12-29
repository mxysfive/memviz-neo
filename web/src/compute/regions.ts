import type { TraceEvent } from "./index";
import type { TimelineAnnotation } from "../types/timeline";

// Inclusive allocator-event ranges. Peak includes bytes live on entry.
// A free only reduces live memory when it actually completes.
export function indexUsage(events: TraceEvent[], activeAtEnd: number) {
  const n = events.length + 1;
  const allocated = new Float64Array(n);
  const freed = new Float64Array(n);
  const tree = new Float64Array(2 * n);
  for (let i = 0; i < events.length; ++i) {
    const { action, size } = events[i];
    allocated[i+1] = allocated[i] + (action === "alloc" ? size : 0);
    freed[i+1] = freed[i] + (action === "free_completed" ? size : 0);
    tree[n+i+1] = allocated[i+1] - freed[i+1];
  }
  const baseline = Math.max(0, activeAtEnd - tree[2*n-1]);
  for (let i = n-1; i; --i) tree[i] = Math.max(tree[2*i], tree[2*i+1]);
  function bound(time: number, upper: boolean) {
    let lo = 0, hi = events.length;
    while (lo < hi) {
      const mid = (lo+hi) >>> 1;
      const t = events[mid].time_us;
      if (t < time || (upper && t === time)) lo = mid+1;
      else hi = mid;
    }
    return lo;
  }
  return (start: number, end: number) => {
    const i = bound(start, false), j = bound(end, true);
    let peak = -Infinity;
    for (let l=i+n, r=j+n+1; l<r; l>>=1, r>>=1) {
      if (l & 1) peak = Math.max(peak, tree[l++]);
      if (r & 1) peak = Math.max(peak, tree[--r]);
    }
    const volume = allocated[j] - allocated[i];
    const released = freed[j] - freed[i];
    return { peak: peak + baseline, volume, released, net: volume - released,
      live: tree[n+j] + baseline };
  };
}

// Outer scopes precede nested ones. Overlapping siblings get separate rows.
export function stageLanes(ranges: TimelineAnnotation[]) {
  const rows: TimelineAnnotation[][] = [];
  for (const item of [...ranges].sort((a,b) => a.start-b.start || b.end-a.end)) {
    const row = rows.find((r) => r[r.length-1].end < item.start);
    if (row) row.push(item);
    else rows.push([item]);
  }
  return rows;
}

export function firstVisible(row: TimelineAnnotation[], time: number) {
  let a = 0, b = row.length;
  while (a < b) {
    const mid = (a+b) >>> 1;
    if (row[mid].end < time) a = mid+1;
    else b = mid;
  }
  return a;
}
