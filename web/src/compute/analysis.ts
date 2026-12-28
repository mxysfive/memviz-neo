import type { RankSummary } from "../types/snapshot";

export const metrics = [
  ["total_reserved", "Reserved"],
  ["total_allocated", "Allocated"],
  ["peak_bytes", "Peak"],
] as const;
export type Metric = typeof metrics[number][0];
export type SnapshotSet = Record<number, RankSummary>;

export function value(row: RankSummary, key: Metric) {
  return row[key] ?? row.active_bytes;
}

export function spread(rows: RankSummary[], key: Metric) {
  if (!rows.length) return { min: 0, max: 0, gap: 0, lowest: [], highest: [] };
  const values = rows.map((r) => value(r, key));
  const min = Math.min(...values), max = Math.max(...values);
  const ranks = (v: number) => rows.filter((r) => value(r, key) === v).map((r) => r.rank);
  return { min, max, gap: max - min, lowest: ranks(min), highest: ranks(max) };
}

export function compare(a: SnapshotSet, b: SnapshotSet) {
  return Object.keys({ ...a, ...b }).map(Number).sort((x, y) => x - y).map((rank) => {
    const left = a[rank], right = b[rank];
    const delta = (key: Metric) => left && right ? value(right, key) - value(left, key) : null;
    return { rank, left, right, delta };
  });
}
