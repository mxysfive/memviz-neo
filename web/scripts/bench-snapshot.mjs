// Run in web/ with Node 22+. Use the same pickle, Node and budget on both revisions.
import { readFileSync } from "node:fs";
import { createServer } from "vite";
import { initSync, parse_intern } from "../../wasm/pkg/memviz_wasm.js";
import assert from "node:assert/strict";
initSync({module: readFileSync("../wasm/pkg/memviz_wasm_bg.wasm")});
const server = await createServer({ server: {middlewareMode:true}, appType:"custom" });
try {
  const mod = await server.ssrLoadModule("/src/compute/parseRank.ts");
  const input = readFileSync(process.argv[2]);
  const stats = {};
  function timed(key, fn) {
    const start = performance.now();
    const d = fn();
    (stats[key] ??= []).push(performance.now() - start);
    return d;
  }
  for (let i=0; i<4; ++i) {
    const raw = timed("pickleToJson",()=>parse_intern(input,0,0));
    const rank = timed("index",()=>mod.indexRank(raw));
    const load = (key, opts) => timed(key,()=>mod.parseRank(rank,0,opts).data);
    const first = load("outline",{layoutLimit:-1});
    const result = [];
    for (let pass=0; pass<2; ++pass) {
      for (const {start,end} of first.timeline.annotations.slice(0,3)) {
        const r=load(pass ? "revisit" : "firstRegion",{layoutLimit:-1,region:[start,end]});
        const digest=[r.timeline.rendered_allocation_count,r.timeline.hidden_allocation_count,r.stripCount,r.flame.totalWeight,r.summary.peak_bytes,r.traceEvents.length];
        if(pass===0) result.push(digest);
        else assert.deepEqual(digest,result.shift());
      }
      if (i===0 && pass===0) console.log("counts, strips, flame weight, peak, events",result);
    }
    if(i===0) for(const a of Object.values(stats)) a.length=0;
  }
  for (const [key,ms] of Object.entries(stats)) console.log(key,"median ms",ms.sort((a,b)=>a-b)[ms.length>>1].toFixed(3));
} finally {await server.close()}
