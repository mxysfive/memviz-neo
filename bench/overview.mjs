// node bench/overview.mjs OLD_DIST NEW_DIST path/to/rank*.pickle
// Serve only compiled JS and WASM. Snapshots are browser-local File objects.
import {chromium} from "playwright";
import {createServer} from "node:http";
import {readFileSync, readdirSync} from "node:fs";
import {resolve} from "node:path";
import assert from "node:assert/strict";

const [oldDist, newDist, ...files] = process.argv.slice(2);
assert(files.length, "Expected two web/dist directories and at least one snapshot");
const assets = new Map();
const builds = [oldDist,newDist].map((dist, i) => {
  const dir = resolve(dist,"assets");
  function add(pattern) {
    const file = readdirSync(dir).find(name => pattern.test(name));
    assert(file, "Missing compiled asset in " + dir);
    const url = "/" + i + "/" + file;
    assets.set(url,readFileSync(resolve(dir,file)));
    return url;
  }
  return {parser:add(/^parseWorker-.*\.js$/), wasm:add(/^memviz_wasm_bg-.*\.wasm$/)};
});
const host = createServer((req,res) => {
  if (req.url === "/") { res.setHeader("Content-Type","text/html"); return res.end('<input type="file" multiple>'); }
  if (!assets.has(req.url)) {res.writeHead(404);res.end();return;}
  res.setHeader("Content-Type",req.url.endsWith(".js") ? "text/javascript" : "application/wasm");
  res.end(assets.get(req.url));
});
const browser = await chromium.launch();
try {
  await new Promise(done => host.listen(0,"127.0.0.1",done));
  const page = await browser.newPage();
  await page.goto("http://127.0.0.1:" + host.address().port);
  await page.locator("input").setInputFiles(files.map(file => resolve(file)));
  const results = await page.evaluate(async (builds) => {
    const runs = [];
    for (const {parser, wasm} of builds) {
      const module = await WebAssembly.compile(await (await fetch(wasm)).arrayBuffer());
      const worker = new Worker(parser, {type:"module"});
      const call = (msg) => new Promise((ok,fail) => {
        worker.onmessage = ({data}) => {
          if (data.type === "error") fail(Error(data.error));
          else if (data.type !== "readProgress") ok(data);
        };
        worker.onerror = e => fail(Error(e.message));
        worker.postMessage(msg);
      });
      await call({type:"init",wasmModule:module});
      const samples=[];
      for (const [rank,file] of Array.from(document.querySelector("input").files).entries()) {
        const t = performance.now();
        const {ir} = await call({type:"parse",rank,file,summaryOnly:true});
        const end = ir.indexOf(',"timeline":');
        const summary = JSON.parse(end === -1 ? ir : ir.slice(0,end)+"}").summary;
        samples.push({ms:performance.now()-t,summary});
      }
      worker.terminate();
      runs.push(samples);
    }
    return runs;
  }, builds);
  assert.deepEqual(...results.map(run=>run.map(s=>s.summary)));
  const median = a => {
    const sorted = [...a].sort((a,b) => a-b);
    return (sorted[(a.length-1)>>1] + sorted[a.length>>1])/2;
  };
  const times = results.map(run=>run.map(s=>s.ms));
  const [before,after] = times.map(median);
  console.log({equal:files.length,times,before,after,speedup:before/after});
} finally {
  host.close();
  await browser.close();
}
