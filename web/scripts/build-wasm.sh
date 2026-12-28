#!/bin/sh
set -eu
cd "$(dirname "$0")/../../wasm"
if command -v wasm-pack >/dev/null 2>&1; then
  exec wasm-pack build --target web --release
fi
# A local wasm-bindgen CLI matching Cargo.lock also supports offline builds.
cargo build --locked --target wasm32-unknown-unknown --release
wasm-bindgen --target web --out-dir pkg \
  "${CARGO_TARGET_DIR:-target}/wasm32-unknown-unknown/release/memviz_wasm.wasm"
