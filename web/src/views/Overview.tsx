import { useEffect, useRef, useState } from "react";
import { compare, metrics, spread, value, type Metric, type SnapshotSet } from "../compute/analysis";
import { createWorkerPool } from "../compute/workerPool";
import { extractRank, useFileStore } from "../stores/fileStore";
import { useRankSummaries } from "../stores/rankStore";
import { useDataStore } from "../stores/dataStore";
import { formatBytes } from "../utils";
import type { RankSummary } from "../types/snapshot";

function precise(n: number) {
  return n >= 1024 ** 2 ? (n / 1024 ** 2).toLocaleString("en-US", { maximumFractionDigits: 2 }) + " MiB"
    : formatBytes(n);
}

function binary(n: number) {
  return formatBytes(n).replace(/([KMGT])B$/, "$1iB");
}

function delta(n: number | null) {
  if (n === null) return "—";
  if (!n) return "0";
  return (n > 0 ? "+" : "−") + binary(Math.abs(n));
}

function labels(ranks: number[]) {
  return ranks.slice(0, 4).map((n) => "R" + n).join(", ") +
    (ranks.length > 4 ? " +" + (ranks.length - 4) : "");
}

function volume(row?: RankSummary) {
  const result = new Map<string, number>();
  for (const r of row?.ranges ?? []) result.set(r.name, (result.get(r.name) ?? 0) + r.volume);
  return result;
}

function summarize(rows: SnapshotSet) {
  return Object.values(rows).map((r) => ({
    rank: r.rank, reserved: r.total_reserved, allocated: r.total_allocated,
    smallPoolReserved: r.small_reserved, largePoolReserved: r.large_reserved,
    peak: r.peak_bytes, segments: r.segment_count, blocks: r.block_count,
    volume: Object.fromEntries(volume(r)),
  }));
}

const providers = [
  ["codex", "Codex · CLI login"], ["openai", "Codex · OpenAI API"],
  ["claude", "Claude Code · CLI login"], ["anthropic", "Claude · Anthropic API"],
  ["deepseek", "DeepSeek · API"],
];

function Assistant({ a, b }: { a: SnapshotSet; b: SnapshotSet }) {
  const [provider, setProvider] = useState("codex");
  const [question, setQuestion] = useState(navigator.language.startsWith("zh") ? "哪些 rank 或训练阶段的显存差异值得排查？请列出证据、可能原因和验证步骤。" : "Which ranks and stages explain the memory gaps? Cite evidence and suggest one test.");
  const [busy, setBusy] = useState(false);
  const [answer, setAnswer] = useState("");
  const current = useDataStore((s) => s._currentData);
  const selected = useDataStore((s) => s.selectedAlloc);
  const [symbols, setSymbols] = useState(false);
  const detail = selected && current?.stackByIdentity.get(`${selected.addr}-${selected.alloc_us}`);
  const report = {
    unit: "bytes", A: summarize(a), B: summarize(b),
    focusedRank: current?.summary.rank, axis: current?.timeline.time_axis,
    region: current?.timeline.region, detailCount: current?.timeline.rendered_allocation_count,
    displayedSamplesByPressure: current?.topAllocations.slice(0, 6).map((t) => ({
      bytes: t.size, symbol: symbols ? current.framePool[t.top_frame_idx]?.name : undefined,
    })),
    selectedBytes: detail?.size,
    selectedStack: symbols && detail && current
      ? Array.from(current.stackPool[detail.stack_idx] ?? [], (i) => current.framePool[i]?.name).slice(0, 30)
      : undefined,
  };
  const payload = JSON.stringify({ provider, question, report }, null, 2);
  const [sent, setSent] = useState("");
  async function ask() {
    setBusy(true);
    setSent(payload);
    setAnswer("");
    try {
      const session = new URLSearchParams(location.hash.slice(1)).get("session");
      if (!session) throw new Error("Run python -m memviz_neo.serve and open the printed session URL.");
      const res = await fetch("/api/analyze", {
        method: "POST", headers: { "Content-Type": "application/json", "X-Memviz-Session": session },
        body: payload,
      });
      if (!res.headers.get("Content-Type")?.includes("application/json")) {
        throw new Error("Start the AI viewer with python -m memviz_neo.serve and open its local URL.");
      }
      const result = await res.json();
      setAnswer(res.ok ? result.text : "Analysis unavailable · " + result.text);
    } catch (err) {
      setAnswer(String(err));
    } finally {
      setBusy(false);
    }
  }

  return <section className="ai-panel">
    <h3>Ask about memory</h3>
    <p>Only the question and previewed data are sent to the chosen provider. API keys stay on the local server.</p>
    <select aria-label="AI provider" value={provider} onChange={(e) => setProvider(e.target.value)}>
      {providers.map(([id, name]) => <option key={id} value={id}>{name}</option>)}
    </select>
    <textarea aria-label="Analysis question" rows={4} value={question} onChange={(e) => setQuestion(e.target.value)} />
    <label><input type="checkbox" checked={symbols} onChange={(e) => setSymbols(e.target.checked)} /> Include function names</label>
    <details><summary>Preview request</summary><pre>{payload}</pre></details>
    <button className="primary" disabled={busy || !question.trim()} onClick={ask}>{busy ? "Analyzing…" : "Send for analysis"}</button>
    {answer && <div role="status">
      {sent !== payload && <p>Previous request · data or settings changed</p>}
      <div className="ai-answer">{answer}</div>
    </div>}
  </section>;
}

type OpenRank = (rank: number, region?: [number, number]) => void;

function StageComparison({a, b, openRank}: {a: SnapshotSet; b: SnapshotSet; openRank: OpenRank}) {
  const [choice, choose] = useState("");
  const [occurrence, select] = useState(0);
  const rows = compare(a, b);
  const names = new Set<string>();
  for (const row of [...Object.values(a), ...Object.values(b)]) {
    for (const r of row.ranges ?? []) names.add(r.name);
  }
  if (!names.size || rows.length < 2) return null;
  const name = names.has(choice) ? choice : [...names][0];
  const matches = (row?: RankSummary) => row?.ranges?.filter((r) => r.name === name) ?? [];
  const aligned = rows.map(({rank,left,right}) => ({rank, A:matches(left), B:matches(right)}));
  const times = Math.max(...aligned.map(({A,B}) => Math.max(A.length,B.length)));
  const index = Math.min(occurrence, times-1);
  const available = aligned.filter((r) => r.A[index]);
  const values = available.map((r) => r.A[index].volume);
  const lo = Math.min(...values), hi = Math.max(...values);
  const comparing = !!Object.keys(b).length;
  return <section className="stage-compare">
    <h3>Stage across ranks</h3>
    <div className="ov-top">
      <select aria-label="Compare stage" value={name} onChange={(e) => {choose(e.target.value); select(0);}}>
        {[...names].map((n) => <option value={n} key={n}>{n}</option>)}
      </select>
      {times > 1 && <select aria-label="Occurrence" value={index} onChange={(e) => select(Number(e.target.value))}>
        {Array.from({length:times},(_,i) => <option key={i} value={i}>Occurrence {i+1}</option>)}
      </select>}
      {available.length > 0 && <span>A · allocation spread {binary(hi-lo)}</span>}
    </div>
    <p>Match by stage name and occurrence. Click a rank to inspect its interval in A.</p>
    <div className="ov-table"><table>
      <thead><tr><th>Rank</th><th>A · allocated volume</th>
        {comparing && <><th>B · allocated volume</th><th>Δ</th></>}</tr></thead>
      <tbody>{aligned.map(({rank,A,B}) => {
        const x=A[index], y=B[index];
        return <tr key={rank}><td><button disabled={!x} onClick={() => openRank(rank,[x.start,x.end])}>R{rank}</button></td>
          <td>{x ? precise(x.volume) : "—"}
            {x && hi > lo && <small>{x.volume === hi ? "Max" : x.volume === lo ? "Min" : ""}</small>}
          </td>
          {comparing && <><td>{y ? precise(y.volume) : "—"}</td>
            <td>{delta(x && y ? y.volume-x.volume : null)}</td></>}
        </tr>;
      })}</tbody>
    </table></div>
  </section>;
}

export default function Overview({ openRank }: { openRank: OpenRank }) {
  const a = useRankSummaries((s) => s.summaries);
  const expected = useFileStore((s) => s.totalCount);
  const currentRank = useDataStore((s) => s.currentRank);
  const [b, setB] = useState<SnapshotSet>({});
  const [sort, setSort] = useState<Metric | "rank">("rank");
  const [descending, setDescending] = useState(false);
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const picker = useRef<HTMLInputElement>(null);
  const poolRef = useRef<ReturnType<typeof createWorkerPool> | null>(null);
  useEffect(() => () => poolRef.current?.terminate(), []);
  const [showB, setShowB] = useState(false);
  const rows = Object.values(showB ? b : a);
  const gap = spread(rows, "total_reserved");
  const active = showB ? b : a;
  const low = active[gap.lowest[0]], high = active[gap.highest[0]];
  const comparing = Object.keys(b).length > 0;
  const ordered = compare(a, b);
  const key = (r: typeof ordered[number]) => sort === "rank" ? r.rank : value(r.left ?? r.right, sort);
  ordered.sort((x, y) => (key(x) - key(y)) * (descending ? -1 : 1));

  async function openB(files: File[]) {
    const tasks = files.map((file) => ({ rank: extractRank(file.name), file, size: file.size }));
    if (new Set(tasks.map((t) => t.rank)).size !== tasks.length) {
      setMessage("Duplicate ranks in B. Select one snapshot per rank.");
      return;
    }
    setBusy(true);
    setMessage("Reading B…");
    const next: SnapshotSet = {};
    const errors: string[] = [];
    const pool = createWorkerPool(
      (rank, summary) => { next[rank] = summary; },
      (rank, reason) => errors.push(`R${rank} · ${reason}`),
      (p) => setMessage(`Reading B · ${p.completed}/${tasks.length}`),
      { poolSize: Math.min(2, tasks.length), summaryOnly: true },
    );
    poolRef.current = pool;
    try {
      await pool.processAll(tasks);
      if (errors.length) throw new Error(errors.join(", "));
      setB(next);
      setShowB(false);
      setMessage("");
    } catch (err) {
      setMessage(String(err));
    } finally {
      pool.terminate();
      poolRef.current = null;
      setBusy(false);
    }
  }

  const va = volume(a[currentRank]), vb = volume(b[currentRank]);
  const stages = [...new Set([...va.keys(), ...vb.keys()])];
  const sortBy = (id: typeof sort, label: string) => (
    <button className="sort" onClick={() => { setSort(id); setDescending(id === sort ? !descending : true); }}>
      {label}{sort === id ? descending ? " ↓" : " ↑" : ""}
    </button>
  );
  return <div className="overview">
    <div className="ov-main">
      <div className="ov-top">
        <h2>Rank overview</h2>
        <span>A · {Object.keys(a).length}/{expected} ranks</span>
        {comparing && <span>B · {Object.keys(b).length} ranks</span>}
        <input type="file" hidden ref={picker} multiple accept=".pickle"
          onChange={(e) => {
            const files = Array.from(e.target.files ?? []);
            e.target.value = "";
            if (files.length) void openB(files);
          }} />
        <button disabled={busy} onClick={() => picker.current?.click()}>{comparing ? "Replace B" : "Compare run B"}</button>
        {comparing && <button disabled={busy} onClick={() => { setB({}); setShowB(false); setMessage(""); }}>Clear B</button>}
      </div>
      {message && <p role="status">{message}</p>}
      <p>Reserved and allocated are measured at snapshot end. Peak covers the recorded window. {comparing && "Each delta is B − A for the same rank."}</p>
      {comparing && <button onClick={() => setShowB(!showB)}>Show {showB ? "A" : "B"} spread</button>}
      <div className="metric-row">
        {rows.length > 0 && metrics.map(([id, name]) => {
          const m = spread(rows, id);
          return <article key={id}>
            <span>{name} · {showB ? "B" : "A"} spread</span>
            <strong>{binary(m.gap)}</strong>
            {[["Max", labels(m.highest), m.max], ["Min", labels(m.lowest), m.min]].map(([k, ranks, n]) =>
              <div key={k}><span>{k} {m.gap ? ranks : "all"}</span><b title={n + " bytes"}>{precise(Number(n))}</b></div>)}
          </article>;
        })}
      </div>
      {low && high && gap.gap > 0 && <p className="pool-note">
        Reserved · R{high.rank} − R{low.rank} · Small pool {delta(high.small_reserved - low.small_reserved)}
        {" · "}Large pool {delta(high.large_reserved - low.large_reserved)}
        {high.small_reserved + high.large_reserved - low.small_reserved - low.large_reserved !== gap.gap &&
          <> · Other {delta(gap.gap - high.small_reserved - high.large_reserved + low.small_reserved + low.large_reserved)}</>}
      </p>}
      <div className="ov-table">
        <table>
          <thead><tr><th>{sortBy("rank", "Rank")}</th>
            {metrics.map(([id, label]) => <th key={id}>{sortBy(id, label)}{comparing && <small>A → B · Δ</small>}</th>)}
            {!comparing && <th>Reserved − allocated</th>}
          </tr></thead>
          <tbody>{ordered.map(({ rank, left, right, delta: diff }) =>
            <tr key={rank} className={rank === currentRank ? "active" : ""}>
              <td><button disabled={!left} onClick={() => openRank(rank)}>R{rank}</button></td>
              {metrics.map(([id]) => {
                const d = diff(id);
                const base = left && value(left, id);
                return <td key={id}>
                  <span title={base != null ? base.toLocaleString() + " bytes" : "Missing A"}>{left ? precise(base) : "—"}</span>
                  {comparing && <>
                    <span title={right ? value(right, id).toLocaleString() + " bytes" : "Missing B"}> → {right ? precise(value(right, id)) : "—"}</span>
                    <small className={d ? d > 0 ? "rise" : "fall" : ""}>{delta(d)}
                      {d != null && base > 0 && d !== 0 && ` (${(100 * d / base).toFixed(2)}%)`}</small>
                  </>}
                </td>;
              })}
              {!comparing && <td>{delta(left.total_reserved - left.total_allocated)}</td>}
            </tr>)}</tbody>
        </table>
      </div>
      <StageComparison a={a} b={b} openRank={openRank} />
      {stages.length > 0 && <>
        <h3>R{currentRank} · Allocation volume by stage</h3>
        <p>Sum of allocation sizes, including repeated allocations. Matching names are grouped.</p>
        <div className="ov-table"><table>
          <thead><tr><th>Stage</th><th>A</th>{comparing && <><th>B</th><th>Δ</th></>}</tr></thead>
          <tbody>{stages.map((name) => <tr key={name}>
            <td>{name}</td><td>{va.has(name) ? binary(va.get(name)!) : "—"}</td>
            {comparing && <><td>{vb.has(name) ? binary(vb.get(name)!) : "—"}</td>
              <td>{delta(va.has(name) && vb.has(name) ? vb.get(name)! - va.get(name)! : null)}</td></>}
          </tr>)}</tbody>
        </table></div>
      </>}
    </div>
    <Assistant a={a} b={b} />
  </div>;
}
