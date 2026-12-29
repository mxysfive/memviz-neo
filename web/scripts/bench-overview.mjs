// Compare complete summary objects, including every stage, on identical files.
// Optional baseline directory contains the previous wasm-pack web output.
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { createServer } from "vite";
import assert from "node:assert/strict";
const path = resolve(process.argv[2]);
const baseline = resolve(process.argv[3] ?? "../wasm/pkg");
const mod = await import(pathToFileURL(baseline + "/memviz_wasm.js"));
mod.initSync({module:readFileSync(baseline+"/memviz_wasm_bg.wasm")});
const server = await createServer({server:{middlewareMode:true},appType:"custom"});
try {
  const {preview} = await server.ssrLoadModule("/src/compute/preview.ts");
  const files = Array.from({length:8},(_,i) => new Blob([readFileSync(path+"/rank"+i+".pickle")]));
  const median = (a) => a.sort((a,b)=>a-b)[a.length>>1];
  const t1=[], t2=[];
  for (const [rank, file] of files.entries()) {
    const start = performance.now();
    const fast = await preview(file,rank);
    t2.push(performance.now()-start);
    const t = performance.now();
    const raw = mod.parse_intern(new Uint8Array(await file.arrayBuffer()),rank,0);
    const summary = JSON.parse(raw.slice(0,raw.indexOf(',"timeline":'))+"}").summary;
    t1.push(performance.now()-t);
    assert.deepEqual(fast,summary);
    assert.equal(await preview(file.slice(0, file.size-1),rank),null);
  }
  console.log("8 ranks equal; per-file ms",t1,t2,"median",median(t1),median(t2),"ratio",median(t1)/median(t2));
} finally {await server.close()}
