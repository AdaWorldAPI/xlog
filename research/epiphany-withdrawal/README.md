# Causal withdrawal and checkpoint-log replay executable witnesses

Run: `python3 withdrawal.py` (Python stdlib only). Writes `results/withdrawal.json`.

- Ground stratified Datalog; root `i` is the presence of EDB fact `edb_pool[i]`.
- Oracle: full stratified least-fixpoint recomputation from surviving source facts after every transaction.
- Nine witness families: independent support roots, diamond, cycles without surviving roots, cycles with surviving roots, repeated withdrawal, delete & reinsert, mixed insert/delete transactions, stratified negative dependencies, atomic reader visibility.
- Strategy A (root-by-coordinate minimal support sets): exact over **all** `2^R` root masks on positive families; typed refusal on negative bodies; naive monotone shadow mismatch count measured on the negation family.
- Strategy B (factorized AND/OR/NOT provenance circuit DAG): verified exhaustively over **all** `2^R` root masks on all nine families (including non-monotone stratified negation).
- Strategy C (affected-SCC reconstruction): exact on every scheduled transaction; scheduled rule-evaluation counts reported alongside full-oracle evaluation counts.
- Strategy D (checkpoint interval 3 + checkpoint-log replay): on every transaction, restores the checkpoint `(root_mask, derived_state)` and **executes each logged delta record `(added_mask, removed_mask)` in order** via `replay_checkpoint_log`, advancing derived state incrementally per logged transaction and checking **every intermediate replayed state** against full recomputation from surviving source facts. `replay_transactions_executed_total` and `replay_rule_evals_executed_total` count only work actually executed during replay. Checkpoint replacement uses only the replayed state.
- Mixed insert/delete family now starts with root 2 absent and commits single atomic transactions that each delete one present root and insert one absent root (`mixed_insert_delete_atomic_steps_observed` asserted `>= 2`); the removal-only intermediate root mask is asserted never to appear in committed snapshots.
- Replay-corruption negative control: a two-record replay log is verified clean (`honest_ok=True`), then its first delta is corrupted to a no-op while keeping the expected target mask fixed; verification MUST return `False` (`replay_corruption_negative_control_detected` asserted on all nine families).
- Naive reference-count decrement (NCR): negative control, mismatch counts reported (never used for publication).
- Unstratified negative recursion: typed refusal (`ValueError`) asserted.
- Atomic publication: staged privately and committed as one `(intake_epoch, derived_epoch, frame_epoch, derived)` triple; deterministic interleaved reads and retained reader snapshots verified consistent. This is a deterministic interleaving model, not OS-thread race fuzzing.
- Root×coordinate incidence matrix: full matrix shown NOT necessary for survival-only consumers on the 4×4 group gadget (`k+1` internal DAG nodes vs 256 minimal support sets and 16 matrix bits/coordinate); minimal-support set enumeration itself has output-size lower bound `g^k = 256`.
