<div align="center">

<img src="./docs/title.svg" alt="memviz/neo — high-performance, browser-native, multi-rank PyTorch GPU memory snapshot viewer" width="760"/>

Explore PyTorch CUDA and Ascend NPU allocator snapshots in the browser.
Compare runs and load stacks for a selected training region.

[中文使用说明与实测结果](docs/guide-zh.md)

[![License: 0BSD](https://img.shields.io/badge/license-0BSD-d9f99d?style=flat-square&labelColor=0a0a0b)](./LICENSE)
[![Stack: rust · wasm · webgl2](https://img.shields.io/badge/stack-rust%20%C2%B7%20wasm%20%C2%B7%20webgl2-d9f99d?style=flat-square&labelColor=0a0a0b)](#architecture)

</div>

---

## Why

PyTorch's `torch.cuda.memory._dump_snapshot()` gives you the data; the
default viewer makes it hard to see. `memviz/neo` is a rebuild around:

1. **Multi-rank in parallel** — every rank parses in its own worker; the
   dashboard paints the moment *any* worker reports back.
2. **WebGL2 instanced strips** — 50 k+ allocs pan/zoom at 120 fps.
3. **Better lenses** — address-reuse-aware selection, cross-linked
   Memory + Segment timelines, `bytes × lifetime` flame graph, per-rank
   peak bars.

![Rank overview and comparison](./docs/screenshots/comparison.png)

## How it compares

|                                   | [pytorch/memory_viz][pv] | [desktop_memory_viz][cj] | **memviz/neo**                        |
| --------------------------------- | ------------------------ | ------------------------ | ------------------------------------- |
| Runs in                           | browser, static site     | native Rust desktop app  | **browser, static site**              |
| Install                           | — (URL)                  | `cargo build` + Python   | **— (URL)**                           |
| Pickle path                       | JS unpickler in-browser  | Python pre-extract → JSON, then Rust | **Rust → WASM with frame interning** |
| Renderer                          | SVG via D3               | eframe / egui (wgpu)     | **WebGL2 instanced**                  |
| Multi-rank view                   | pickle dropdown, one at a time | single file             | **whole run in parallel on a worker pool** |
| Views                             | Active / Segment / State / Settings | Active Memory Timeline only | **Multi-rank · Memory · Segment · Flame · Anomalies** |
| Call-stack flame (bytes × lifetime) | —                     | —                        | **✓**                                 |
| Cross-view selection linking      | —                        | —                        | **timeline ↔ segment ↔ detail panel** |
| Address-reuse-aware selection     | —                        | —                        | **keyed on `(addr, alloc_us)`**       |

### Benchmarks

12.1 MiB pickle (50 k events, 90 segments, ~18 k allocs). Framework
laptop, Intel iGPU, 120 Hz.

|                               | pytorch        | desktop_memory_viz | **memviz/neo**      |
| ----------------------------- | -------------- | ------------------ | ------------------- |
| Parse → interactive           | 163 ms         | 1588 ms            | **1040 ms**         |
| Layout + first paint          | —              | —                  | ~2100 ms            |
| JS heap after load            | —              | —                  | ~420 MiB            |
| Pan/zoom @ ~18 k allocs       | —              | —                  | **120 fps · p95 8.3 ms** |
| 8-rank wall-clock             | ~1440 ms (seq.)| —                  | **~1000 ms (parallel)** |

These historical results predate regional stack loading. The current worker caches JSON per rank and computes the requested layout on demand.

Reproduce: `node bench/{memviz,pytorch,desktop,render}.mjs` — see
[`bench/README.md`](./bench/README.md).

[pv]: https://docs.pytorch.org/memory_viz
[cj]: https://github.com/C-J-Cundy/desktop_memory_viz

## Views

- **Overview · AI** compares reserved, allocated and peak bytes across ranks. Select **Compare run B** to load a second set of pickle files. Deltas use B minus A. Missing ranks stay visible. Named stages report cumulative allocation volume.
- **Memory Timeline** uses WebGL2 strips. Drag to select a region and choose **Load stacks**. Press `K` to bookmark it, `Shift+Z` to zoom, `Ctrl/Cmd+0` to reset. Use Ctrl/Cmd-drag to pan, Alt-drag to zoom, WASD for navigation and R/T-drag for rulers.
- **Segment Timeline** — one row per caching-allocator segment, allocs at their in-segment offset. Pan/zoom locks to Memory Timeline; selecting an alloc expands its row 30 → 120 px.
- **Allocator State** — replays allocator trace events and draws the segment/block layout after each event, including segment alloc/free and pending-free blocks.
- **Anomalies** — pending-free stalls + leak suspects, each cross-linked back to the timeline.
- **Memory Flame Graph** — call-stack rolled up by `bytes × lifetime`. Drill-in breadcrumb, hover tooltip.

![flame graph](./docs/screenshots/flamegraph.png)

## Usage

Open the site (or run locally), point **Open Directory** at a folder of
`rank*.pickle` files, pick worker count + detail level (`Region`/`3k`/`10k`/`20k`/`all`).
Firefox/Safari fall back to multi-select file picker.

Static viewing and comparison run locally. **Region** draws an aggregate until
you load a time or event range. It expands up to 20,000 intersecting allocations.
Choose **all** to expand all matches. New captures include a JSON overview
inside the native pickle. Opening a rank reads its full event history. Legacy
files still use the full decoder for the overview. Only the selected detail stacks are decoded from the
worker's JSON cache for layout and sent to the main thread.

For named ranges, install the Python package in your existing PyTorch environment
with `python -m pip install ./python`. For dense instrumentation use
`MemoryCapture(mode="tracker")` and `capture.modules(model, include=...)`.
The first run compiles a small C++17 observer against the installed allocator.
For the optional AI service, build the web
app and run `python -m memviz_neo.serve` from the repository root. Open the
printed session URL. Review the question, stage names, metrics and optional
function names before sending. Only explicit requests contact the configured
provider. [Capture example, credentials and validation](docs/guide-zh.md).

## Architecture

```
rank*.pickle ──► Parse worker ──► Rust/WASM pickle parser ──► interned frames / stacks
                                                            │
                                                            ├─► timeline strips (Float32Array, event + time variants)
                                                            ├─► segment rows (per-segment alloc buckets)
                                                            ├─► flame graph (stack-weighted prefix trie)
                                                            └─► anomalies (leak + pending-free flags)

main thread ──► Zustand stores ──► React views ──► WebGL2 instanced draw
```

- **Rust + `wasm-bindgen`** pickle parser (`wasm/`). Hand-rolled streaming parser; `Rc`-shared values handle `MEMOIZE`/`BINGET` reuse without cloning frame lists.
- **Frame / stack interning** — 3.5 M frame entries collapse to ~1400 unique frames, one `u32` per event.
- **Worker pool** — parse + layout per rank in parallel, first rank back drives the dashboard.
- **Pre-packed GPU buffers** — event-mode *and* time-mode variants precomputed, X-axis toggle is one `bufferData` call.
- **Address-reuse-aware selection** — keys off `(addr, alloc_us)`, not `addr`.
- **React 19 + Zustand + AntD (dark)**, Vite + `vite-plugin-wasm`.

## Develop

Prereqs: `rustup target add wasm32-unknown-unknown`, `wasm-pack` (or matching `wasm-bindgen-cli`), `pnpm`,
Node 22.

```bash
cd web
pnpm install
pnpm dev          # auto-builds wasm if pkg/ is missing
```

Other commands:

```bash
pnpm build:wasm   # wasm-pack build --release
pnpm build        # typecheck + vite build (runs build:wasm first)
```

Synthetic snapshots for perf work:

```bash
python scripts/gen_test_data.py --ranks 8 --events 20000 --out test_data/
```

## Release

Tag-driven. Push `main` → [`ci.yml`](./.github/workflows/ci.yml) runs
typecheck + build, no deploy. Push a `v*` tag → [`release.yml`](./.github/workflows/release.yml)
builds with `VITE_APP_VERSION=${tag}`, deploys to GitHub Pages, and
creates a GitHub Release with auto-generated notes.

```bash
git tag v0.1.0 && git push origin v0.1.0
```

First-time setup: **Settings → Pages → Source: GitHub Actions**.

## Roadmap

Tracked in [#5](https://github.com/junjzhang/memviz-neo/issues/5).

- [x] [**Multi-rank diff + insights**](https://github.com/junjzhang/memviz-neo/issues/2) — side-by-side comparison across ranks of the same run, auto-surfaced observations (peak skew, allocator stalls, leak suspects concentrated on one rank).
- [ ] [**Agent-friendly interface**](https://github.com/junjzhang/memviz-neo/issues/3) — headless CLI + exposed parser/analysis primitives so code agents can consume snapshots via scripted calls and skill invocations, not just the browser UI.
- [ ] [**Better anomaly detection**](https://github.com/junjzhang/memviz-neo/issues/4) — beyond pending-free + large-long-lived: fragmentation patterns, cross-rank outliers, allocator misconfiguration heuristics.

## Acknowledgements

- [pytorch/memory_viz](https://docs.pytorch.org/memory_viz) — official viewer; defined the pickle schema.
- [C-J-Cundy/desktop_memory_viz](https://github.com/C-J-Cundy/desktop_memory_viz) — desktop rework, seeded several interactions here.

## License

[0BSD](./LICENSE) — take it, ship it, no attribution required.
