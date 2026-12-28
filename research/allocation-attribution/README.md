# Continuation allocation attribution investigation

Reproduce both public-boundary measurements and temporary source-instrumented phase attribution from the checkout root:
`python3 research/allocation-attribution/measure_continuation_allocation.py`

The script restores `src/lib.rs` and `src/continuation.rs` byte-for-byte in `finally` and deletes its temporary test file; no patch files are written or committed. The script preserves inherited `RUSTUP_HOME`, `CARGO_HOME` and `PATH` (pass alternatives explicitly if needed). Probe source template lives in `probe_test.rs.txt` (never compiled unless copied by the script).

Baseline audited: `origin/main` `e08afbdb690c54c98feba6effac9a5edd0f39684`. Workload: binary transitive closure `r(X,Z) :- r(X,Y), e(Y,Z)` over chain `e` with `N=80` (3,160 closure pairs) and `N=160` (12,720 pairs). Both runs took the presence continuation (`report.continued == ["r"]`, `rounds` 79 and 159).

## Four distinct metrics (never conflated)
- **Allocation count:** `fresh_allocs` (`GlobalAlloc::alloc` calls) and `reallocs` (`GlobalAlloc::realloc` calls) counted separately.
- **Allocated bytes:** `fresh_alloc_bytes` (sum of `layout.size()` for `alloc` calls only). Realloc new-buffer byte sizes are tracked separately and never mixed into `fresh_alloc_bytes`. (In raw `ATTR_PHASE` lines the key is `fresh_alloc_bytes`.)
- **Peak live memory:** maximum live heap bytes during the window minus live heap bytes at window entry, computed from per-event size deltas on the measuring thread (`peak_live_delta`; phase rows use `peak_live_rel`).
- **Bytes copied (operand preparation):** derived from `CubeStats.operand_words * 8` bytes (forward plus transposed `u64` words written into preallocated `BodyScratch` by `Cube::prepare`). This is scratch write traffic, not heap allocation.

## Public boundaries (committed test `crates/xlog-cube/tests/allocation_attribution.rs`, no source hooks)
| Window | N | Fresh allocs | Reallocs | Fresh alloc bytes | Peak live delta | Wall ms | Output rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| `execute_plan` before any `relation()` call | 80 | 3,390 | 29 | 241,541 B | 250,964 B | ~7.1–7.2 | 3,160 rows internally decoded |
| Separate `ex.relation("r")` deep clone after `execute_plan` | 80 | 3,161 | 0 | 101,120 B | 101,120 B | ~0.28 | 3,160 |
| `execute_plan` before any `relation()` call | 160 | 13,030 | 33 | 805,069 B | 889,756 B | ~26.4–26.6 | 12,720 rows internally decoded |
| Separate `ex.relation("r")` deep clone after `execute_plan` | 160 | 12,721 | 0 | 407,040 B | 407,040 B | ~1.26–1.31 | 12,720 |

## Phase attribution (temporary uncommitted phase tags; exact source restoration verified)
| Code region | N=80: fresh allocs / fresh alloc B / phase peak live rel | N=160: fresh allocs / fresh alloc B / phase peak live rel |
|---|---|---|
| Unbracketed plan prelude/other (index 0) | 96 allocs (+3 realloc), 11,282 B, peak 8,486 B | 96 allocs (+3 realloc), 14,570 B, peak 11,774 B |
| Continuation seed setup & plane init (index 10) | 110 allocs (+16 realloc), 29,280 B, peak 25,598 B | 190 allocs (+18 realloc), 45,288 B, peak 36,486 B |
| **Semi-naive fixpoint rounds (index 11)** | **10 allocs, 0 realloc, 23,312 B, peak 23,312 B** (79 rounds) | **10 allocs, 0 realloc, 30,992 B, peak 30,992 B** (159 rounds) |
| **Egress `Self::decode` to `Vec<Vec<u32>>` (index 12)** | **3,162 allocs, 0 realloc, 101,216 B, peak 101,216 B** | **12,722 allocs, 0 realloc, 407,136 B, peak 407,136 B** |
| Post-continuation `distinct` + `store.keep` + `produced` (index 20) | 7 allocs, 10 reallocs, 76,376 B fresh (+realloc new sizes separate), peak 109,016 B | 7 allocs, 12 reallocs, 307,008 B fresh, peak 437,952 B |
| `self.out` + Report construction (index 21) | 5 allocs, 75 B fresh (no realloc) | 5 allocs, 75 B fresh (no realloc) |
| Count-only consumption (`PairAnswer::pairs()` sum, index 30) | **0 allocs, 0 B** | **0 allocs, 0 B** |
| Borrowed plane consumption (`rows()` word scan + `contains` probes, index 31) | **0 allocs, 0 B** | **0 allocs, 0 B** |

Phases 30 and 31 emit no nonzero rows in raw `ATTR_PHASE` output because they allocated **zero** heap blocks (results passed through `std::hint::black_box`).

## Causal controls (ablation and direct boundary measurement, not correlation)
1. **Internal row-decode ablation:** a temporary local flag skipped ONLY the `Self::decode` egress loop while all other continuation setup and fixpoint work ran unchanged:
   - Rounds and plane work identical: `rounds` 79/159, `operands_prepared` 79/159, `operand_words` 50,560 / 203,520.
   - Fixpoint allocations identical: phase 11 stays **10 allocs, 23,312 B (N=80)** and **10 allocs, 30,992 B (N=160)** in both full and ablated runs.
   - Total `execute_plan` fresh allocs drop **3,390 → 223** (N=80) and **13,030 → 303** (N=160); fresh alloc bytes **241,541 → 63,958 B** and **805,069 → 90,934 B**; peak live delta **250,964 → 57,152 B** and **889,756 → 79,008 B**.
   - `ex.demand(&["e"])` (excluding `r`) leaves `execute_plan` at **3,390 / 13,030** fresh allocs and still materializes 3,160 / 12,720 rows of `r` (`relation("r")` non-empty): `demand` does not suppress continued-head internal decode on this baseline.
2. **External download is a second row materialization:** `ex.relation("r")` (`.to_vec()` deep clone) performs an additional **3,161 / 12,721** fresh allocs and **101,120 / 407,040 B** after `execute_plan` already decoded rows internally. By contrast, direct count-only (`PairAnswer::pairs()`) and borrowed slice probes on live planes allocated **0** heap blocks.
3. **Operand preparation vs heap allocation:** `operand_words` of 50,560 / 203,520 corresponds to **404,480 B / 1,628,160 B** of scratch writes (forward plus transposed), while fixpoint heap allocation is **10 total**. Bytes copied and heap allocated bytes are separate quantities.
4. **Warm repeated execution on the same `CubeExecutor`:** 5 consecutive `execute_plan` calls produce **identical** fresh allocation counts (3,390 / 13,030) and fresh alloc bytes (241,541 / 805,069 B) on every iteration; wall times remain ~6.8–7.0 ms and ~26.7–27.9 ms. Warm reuse does not amortize row allocations.

## Derived observations for future owner decision (not implemented — no production expansion)
- Continued heads currently decode into `self.out` unconditionally during `run_continuation`; deferring decode until an actual consumer asks (or exposing borrowed `PairAnswer` planes / counts) would directly remove the measured phase-12 and phase-20 costs for consumers that do not download rows.
- Binary egress from `PairAnswer` popcount enumeration is already distinct by construction; running `distinct()` again collects a second outer `Vec<Vec<u32>>` with doubling reallocations (phase 20 realloc traffic) and could be avoided for that source. This is a source-level deduction, not yet implemented or benchmarked as a production patch.
