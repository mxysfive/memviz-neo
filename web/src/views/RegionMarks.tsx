import { useRef, useState } from "react";
import { useDataStore } from "../stores/dataStore";
import type { TimelineAnnotation, TimelineData } from "../types/timeline";

export function RegionMarks({ data, selection }: {
  data: TimelineData; selection: [number, number] | null;
}) {
  const rank = useDataStore((s) => s.summary!.rank);
  const marks = useDataStore((s) => s.marks[rank]) ?? [];
  const update = useDataStore((s) => s.updateMarks);
  const save = useDataStore((s) => s.saveMark);
  const input = useRef<HTMLInputElement>(null);
  const [error, setError] = useState("");
  const identity = [rank, data.time_axis, data.time_min, data.time_max, data.allocation_count, data.peak_bytes];
  function download() {
    const a = document.createElement("a");
    a.download = `rank${rank}.regions.json`;
    a.href = URL.createObjectURL(new Blob([JSON.stringify({identity, marks},null,2)], {type:"application/json"}));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  async function restore(file: File) {
    try {
      if (file.size > 2_000_000) throw Error();
      const parsed = JSON.parse(await file.text());
      if (JSON.stringify(parsed.identity) !== JSON.stringify(identity) || !Array.isArray(parsed.marks) ||
          !parsed.marks.every((r: TimelineAnnotation) => typeof r.name === "string" && r.name.length <= 160 &&
            Number.isSafeInteger(r.start) && Number.isSafeInteger(r.end) &&
            r.start >= data.time_min && r.end <= data.time_max && r.end >= r.start)) throw Error();
      if (useDataStore.getState().timeline !== data) return;
      const merged = [...marks];
      const ids = new Set(marks.map((r) => JSON.stringify([r.name,r.start,r.end])));
      for (const {name,start,end} of parsed.marks) {
        const id = JSON.stringify([name,start,end]);
        if (!ids.has(id)) merged.push({name,start,end});
        ids.add(id);
      }
      update(merged);
      setError("");
    } catch { setError("Invalid marks or different rank / timeline."); }
  }
  return <details className="mark-menu">
    <summary>Marks{marks.length ? " · " + marks.length : ""}</summary>
    <div>
      <div className="mark-actions">
        {selection && <button onClick={() => save(selection)}>Save selection</button>}
        <button disabled={!marks.length} onClick={download}>Export</button>
        <button onClick={() => input.current?.click()}>Import</button>
        <input ref={input} type="file" hidden accept=".json" onChange={(e) => {
          const file = e.target.files?.[0]; e.target.value = ""; if (file) void restore(file);
        }}/>
      </div>
      {error && <p role="alert">{error}</p>}
      {!marks.length && <p>Drag across the timeline and press K to save a range.</p>}
      {marks.map((r,i) => <div className="mark-actions" key={i}>
        <input aria-label={`Mark ${i+1} name`} maxLength={160} value={r.name}
          onChange={(e) => update(marks.map((m,j) => j===i ? {...m, name:e.target.value} : m))}/>
        <span>{r.start}–{r.end}</span>
        <button aria-label={`Delete mark ${i+1}`} onClick={() => update(marks.filter((_,j) => j!==i))}>×</button>
      </div>)}
    </div>
  </details>;
}
