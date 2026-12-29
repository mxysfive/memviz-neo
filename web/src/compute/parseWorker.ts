/**
 * Parse worker (serial, singleton). Runs WASM parse_intern — the
 * expensive pickle decode + frame intern + alloc pairing stage. Emits
 * an IR JSON string that a layout worker post-processes.
 *
 * Main → Worker: { type: "init", wasmModule }
 * Main → Worker: { type: "parse", rank, file | buffer }
 *                 // File is read inside this worker so large snapshots
 *                 // can report byte progress and avoid main-thread
 *                 // ArrayBuffer ownership churn. display limits are
 *                 // applied later by the layout worker so "show more"
 *                 // avoids reparsing.
 * Worker → Main: { type: "ready" }
 * Worker → Main: { type: "readProgress", rank, loaded, total, done }
 * Worker → Main: { type: "ir", rank, ir }
 * Worker → Main: { type: "error", rank, error }
 */

import { preview } from "./preview";
import { initSync, parse_intern, parse_summary } from "../../../wasm/pkg/memviz_wasm.js";

let wasmModule: WebAssembly.Module | null = null;
let ready = false;

function readFileWithProgress(file: File, rank: number): Promise<ArrayBuffer> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const total = file.size || 0;
    reader.onprogress = (ev) => {
      (self as any).postMessage({
        type: "readProgress",
        rank,
        loaded: ev.loaded,
        total: ev.total || total,
        done: false,
      });
    };
    reader.onerror = () => reject(reader.error || new Error("File read failed"));
    reader.onload = () => {
      (self as any).postMessage({
        type: "readProgress",
        rank,
        loaded: total,
        total,
        done: true,
      });
      resolve(reader.result as ArrayBuffer);
    };
    reader.readAsArrayBuffer(file);
  });
}

self.onmessage = async (e: MessageEvent) => {
  const { type } = e.data;

  if (type === "init") {
    try {
      wasmModule = e.data.wasmModule;
      initSync({ module: wasmModule! });
      ready = true;
      (self as any).postMessage({ type: "ready" });
    } catch (err: any) {
      (self as any).postMessage({ type: "error", rank: -1, error: `WASM init: ${err}` });
    }
    return;
  }

  if (type === "expand") {
    const {rank, file} = e.data;
    try {
      const ir = parse_intern(new Uint8Array(await file.arrayBuffer()), rank, 0);
      self.postMessage({type:"expanded", rank, ir});
    } catch (error) {
      self.postMessage({type:"expanded", rank, error:String(error)});
    }
    return;
  }
  if (type === "parse") {
    const { rank, file } = e.data;
    let { buffer } = e.data;
    try {
      if (!ready || !wasmModule) throw new Error("WASM not initialized");
      const start = performance.now();
      const summary = file && await preview(file, rank);
      if (summary) {
        const ir = JSON.stringify({summary});
        self.postMessage({ type: "ir", rank, deferred: true, ir, wasmMs: performance.now()-start, irBytes: ir.length });
        return;
      }
      if (!buffer && file) buffer = await readFileWithProgress(file, rank);
      if (!buffer) throw new Error("No snapshot buffer");
      const t0 = performance.now();
      const ir = e.data.summaryOnly ? parse_summary(new Uint8Array(buffer), rank) : parse_intern(new Uint8Array(buffer), rank, 0);
      const wasmMs = performance.now() - t0;
      (self as any).postMessage({ type: "ir", rank, ir, wasmMs, irBytes: ir.length });
      initSync({ module: wasmModule });
    } catch (err: any) {
      (self as any).postMessage({ type: "error", rank, error: String(err) });
    }
    return;
  }
};
