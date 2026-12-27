# HELIX-IR-01 — Resident Relational Compilation and Self-Analysis (Research Witnesses)

Status: **research branch only**. Nothing under tracked `crates/` or `scripts/` is modified.
Canonical findings are published on Linear **EXO-655** (cross-referenced on EXO-377, EXO-653, EXO-656 and the Codegraph ownership cards).

## Pins and environment

- `xlog` base: `e579a287a27b5ab28587d0a9ef41b0e8c4bab447` (contains PR #42 `19f8adde` and PR #43 `4f1560d5`). Scanner audited: `scripts/map_retirement.py` unmodified.
- `lance-graph` read-only source pin: `6f4de2b9b4c7e82f60fa51f7063d70b854b50db8` (`lance-graph-r2il`, `lance-graph-relalg`, `lance-graph-codegraph`, `crepe-plan-probe`, `egglog-r2il-probe`, `xlog-coverage-probe`).
- ONNX normalization source pin (`norm.rs` reviewed read-only): PR #2529 commit `b7b97fb168c21aab38212f118c7be65d1829e092` (branch `onnx/step0-carriers` stack; `layer_normalization` lines 84–122, `broadcast_flat` line 52). Flash owns `onnx/step0-carriers` / PR #2527 — do not touch those files.
- Runtime facts in `compare_static.py`: `rust-analyzer` + `rustc` **1.101.0** (`4fe83d8`), `llvm-cov` / `llvm-profdata` from the matching toolchain `llvm-tools` component.
- Constrained-machine env (mandatory on ~4 GiB RAM / 2 cores):
  `export RUSTUP_HOME=/tmp/rustup CARGO_HOME=/tmp/cargo PATH=/tmp/cargo/bin:$PATH`
  plus `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=1 MALLOC_ARENA_MAX=1`.
  `run_xlog_cube.sh` sets these itself and expects the xlog-cube dependency cache (it uses `CARGO_TARGET_DIR` default `/tmp/cube-target` or your exported value, and `--locked --offline`; generate `Cargo.lock` once inside `crates/xlog-cube` via `cargo generate-lockfile` if absent — `Cargo.lock` there is gitignored).

## Layout

- `gen_fixture.py` + `fixture_sources.py` (→ gitignored `fixtures/adversarial/`) — standalone std-only Cargo package, materialized from Python data so committed `.rs` files never trip the repository `no-new-maps` ratchet (`cargo check` and `cargo test` pass). Marker comments `// @S_*`, `// @T_*`, `// @N_*`, `// @M_SWAP` are **grader-only locators**; neither XLOG nor the scanners read them.
- `extract_lsp_facts.py` — rust-analyzer LSP extractor producing the 12 EDB relations (`canonical_coll`, `alias_edge`, `binding_decl_type`, `binding_canon_type`, `call_recv`, `method_owner_kind`, `method_mut_self`, `item_scope`, `site_item`, `root_item`, `call_edge`, `coverage_gap`). Semantic IDs (FNV-1a of structural keys) are default; `id_mode="position"` exists for the churn control. Handles module-level `#[cfg(test)] mod m;` propagation, compiler hover signatures for `method_mut_self`, receiver `typeDefinition` owner, `definition` alias chains. Bounded retries handle cold-index empty hover responses and are logged in `lsp_retries`.
- `rules_model.py` + `gen_dl.py` → `xlog_rules.dl` — single source of truth for 16 positive Datalog rules, rendered verbatim into XLOG syntax so Python model and XLOG program never drift.
- `xlog_runner.rs` + `run_xlog_cube.sh` — executes the `.dl` on the **real `xlog-cube` CubeExecutor** (compiled by `xlog` compiler, `CubeExecutor::demand`, `relation()`). Strict contract: `None` from `relation()` panics (never coerced to empty); empty binary EDB relations loaded with `put_relation(name, &[])`, unary with `put_set`. Script copies runner temporarily into `crates/xlog-cube/examples/` and removes it via `trap` (leaves `git status` clean).
- `compare_static.py` — compilation gate → fresh LSP extraction → XLOG cube full + demand runs + Python model parity → unmodified `map_retirement.uses()` comparison (asserted exact statement reconstruction) → LLVM instrument-coverage runtime execution check → partial-Codegraph arm (type/scope facts withheld, `coverage_gap` codes 1..5 asserted via `cannot_prove_clean`).
- `diff_reducer.py` — exact SCC-topological differential maintenance: DRed with per-rule support counts on non-recursive SCCs (anchored delta joins), local fixpoint recomputation on recursive SCCs only when external inputs changed. Includes 100-step random parity self-test and `naive_count_dred_cycle_demo()` (naive count-DRed stale-support counterexample on cycles).
- `maintenance_experiment.py` — 9 sequential source edits M1–M9 on one persistent LSP session (`didChange`), `cargo check` gate on every version, full vs demand-cone vs differential work counters, exact derived-relation parity at every version, final state cross-checked on `xlog-cube`.
- `position_churn_control.py` — same 9 edits with `id_mode="position"` (line/column keys), quantifying false tuple churn from physical span IDs.
- `counterexamples.py` — executable counterexamples and normalization elimination checks mirroring `norm.rs` f32 rounding points (LayerNorm and MVN), bag-vs-position scale, marginal-vs-correlation, partial withdrawal on presence-only state, CR-073 context-keyed guard, tolerance non-chaining.
- `real_scanner_check.py` — runs unmodified `scripts/map_retirement.py` on real `xlog-cube` `lib.rs`, `count.rs`, `continuation.rs` (private alias `type Rows = BTreeSet<Vec<u32>>` at `lib.rs:477`).

## Reproduce (from this directory)

```bash
export RUSTUP_HOME=/tmp/rustup CARGO_HOME=/tmp/cargo PATH=/tmp/cargo/bin:$PATH
export CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 CARGO_BUILD_JOBS=1 MALLOC_ARENA_MAX=1

python3 gen_fixture.py
(cd fixtures/adversarial && cargo check && cargo test)
python3 gen_dl.py
python3 compare_static.py results_static
python3 real_scanner_check.py
python3 maintenance_experiment.py
python3 position_churn_control.py
python3 counterexamples.py
python3 diff_reducer.py
```

Note on XLOG EDB ingestion: `put_*` deduplicates rows (`BTreeSet` semantics in current `xlog-cube`). All witness relations are sets of IDs so multiplicity is not silently conflated; bag/multiplicity counterexamples are modelled explicitly in `counterexamples.py` and the report.

## What the witnesses do and do not prove

- Proven (Measured/Verified): XLOG on `xlog-cube` executes the Register Contract relational rules over resolved integer facts and reproduces the independent Python model on both full and partial EDBs; the semantic-fact witness resolves all six target classes where `map_retirement.py` has structural blind spots; incremental differential maintenance preserves exact parity on every edit while reducing rule instantiations; physical span IDs cause large false churn; consumer-indexed normalization readout can avoid scale broadcast and `xs` scratch copies bit-exactly **only** by preserving the exact f32 rounding stages and reduction order.
- Not proven / explicitly bounded: this is not an incremental LSP index (`extract_lsp_facts.py` re-extracts whole-fixture facts per version; only downstream Datalog maintenance is incremental). Static reachability (`reaches` over syntactic/LSP `call_edge`) is **potential** execution, not dynamic causality (see `@S_UNEXEC_BRANCH`: reachable statically, LLVM execution count 0). Codegraph Charon `.rows.tsv` lacks the Rust type-alias/receiver/cfg-target facts needed for this witness today — the partial arm proves XLOG reports gaps via `cannot_prove_clean` rather than guessing. `xlog-cube` `put_*` dedups facts.
