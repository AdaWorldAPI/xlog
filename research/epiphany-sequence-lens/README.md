# State-only `sequence_lens` witness (ONNX LSTM)

Run: `python3 sequence_lens_witness.py` (needs `numpy`; also cross-checks the live upstream ONNX `op_lstm.py` when present at `/tmp/op_lstm.py`). Writes `results/sequence_lens.json`.

Primary-source findings (pins in JSON):
- lance-graph `main` `f7ee3858`: `RecurrentDemand` (`recurrent.rs:127-140`) has only `sequence`, `final_hidden`, `final_cell`; `lstm_f32_demand` (`746-761`) has NO `sequence_lens` argument. Gate loop (`626-672`) uses order `i,o,f,c`, peepholes `Pi,Po,Pf`.
- Upstream ONNX Python reference `CommonLSTM._run` (`op_lstm.py`): parameter is `sequence_lens=None, # noqa: ARG002` — **ignored**. Executed live here: different `sequence_lens` inputs give **bitwise identical** `(Y, Y_h, Y_c)`.
- Tract `0ccc7125` `onnx/src/ops/rec/common.rs:85-97`: expansion bails with `Non constant seq_len is not supported`, `Non uniform seq_len is not supported`, `seq_len only supported for trivial noop case`; shape inference (`415-418`) only checks rank 1 and batch size.

Executable results:
- Trivial `sequence_lens == T`: state-only activity-mask runner matches full reference **bitwise** across forward/reverse/bidirectional and all 4 output-demand combinations; 0 skipped row steps and 0 retained internal trajectory rows.
- Non-trivial `[0,3,6,2]`: full unmasked reference diverges (can-it-fire falsifier passes). Under the explicit `t_lt_L` convention, active `Y` rows and final `Y_h` match independent per-batch window reference runs **bitwise (max abs error 0.0)** for all three directions, including zero-length (`L=0` keeps nonzero `h0,c0` unchanged) and nonzero initial states. 13 of 24 batch row steps (54.1667%) skipped per direction for this length vector.
- Non-trivial conventions are genuinely ambiguous today: reverse `t_lt_L` vs `visit_prefix` changes `Y_h`; padded `Y` policy `zero` vs `carry` changes `Y` but not `Y_h`.
- Omitted logical output slots represented by `OmittedSlot` sentinels (`__getitem__`/`__setitem__` raise) are never touched across 12 direction×demand cases; `RecurrentDemand` flag mapping by logical identity preserved.
- Invalid lengths (`<0`, `>T`, float dtype, bool, wrong batch length, non-list) produce typed refusals (`SequenceLensNegative`, `SequenceLensOutOfRange`, `SequenceLensType`, `SequenceLensShape`).
- Strict admission boundary: `admit_sequence_lens_continuation` is the admission entrypoint. It admits trivial `sequence_lens == T` (verified bitwise) and raises typed `Refusal("NonTrivialSequenceLensUnsupported", ...)` for non-trivial lengths (`[0,3,6,2]`, `[5,5,5,5]`, `[0,0,0,0]` all asserted to refuse). Non-trivial convention comparisons use `run_state_only` directly and are labelled EXPLORATORY only.
- Equivalent allocation boundaries (executed runs, `tracemalloc` peak minus returned tensor `nbytes`, identical `demand` on both runners): both runners allocate identical required output bytes (`1,984` / `19,264` / `192,064 B` for full `Y` demand; `64 B` for final-state demand). Auxiliary peak storage above returned outputs is flat in T for BOTH Python runners (~3.7–3.9 KB full reference vs ~4.3–4.8 KB state-only, the latter slightly larger due to last-active snapshot buffers). So this Python model demonstrates **no** auxiliary-memory saving over `run_full` — `run_full` materializes `Y` only as a required output; the trajectory-retention saving of lance-graph #2541 belongs to that session's own Rust harness (externally supplied), not this Python model.
- Upstream comparison gate: `max_abs` between the embedded step model and live upstream `CommonLSTM` (`1.49e-8`) is checked with an explicit `assert <= 1e-5` tolerance before marking the upstream comparison verified.

Decision: admit trivial `sequence_lens == T` (the Tract no-op case). Refuse non-trivial `sequence_lens` with typed refusal until an owner contract fixes reverse alignment, padded-`Y` policy and Tract/lance-graph API wiring.
