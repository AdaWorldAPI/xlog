#!/usr/bin/env bash
# Reproducible runner: executes research/helix-ir-01/xlog_runner.rs on xlog-cube's CPU cube
# without leaving tracked modifications under crates/. Temporary example file is cleaned by trap.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XLOG_SRC="${XLOG_SRC:-/mnt/agents/work/xlog}"
CRATE_DIR="$XLOG_SRC/crates/xlog-cube"
TMP_EX="$CRATE_DIR/examples/helix_ir_xlog_runner_tmp.rs"
cleanup() { rm -f "$TMP_EX"; }
trap cleanup EXIT
mkdir -p "$CRATE_DIR/examples"
cp "$SCRIPT_DIR/xlog_runner.rs" "$TMP_EX"

export RUSTUP_HOME="${RUSTUP_HOME:-/tmp/rustup}"
export CARGO_HOME="${CARGO_HOME:-/tmp/cargo}"
export PATH="/tmp/cargo/bin:$PATH"
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/cube-target}"
export CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0
export CARGO_PROFILE_TEST_DEBUG=0
export CARGO_BUILD_JOBS=1
export CARGO_NET_OFFLINE=true
export MALLOC_ARENA_MAX=1

cd "$CRATE_DIR"
exec cargo run --locked --quiet --example helix_ir_xlog_runner_tmp -- "$@"
