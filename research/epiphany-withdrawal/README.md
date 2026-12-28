# Stage D — Causal withdrawal executable witnesses

Run: `python3 withdrawal.py` (Python stdlib only). Writes `results/withdrawal.json`.

- Ground stratified Datalog; root `i` is the presence of EDB fact `edb_pool[i]`.
- Oracle: full stratified least-fixpoint recomputation from surviving source facts after every transaction.
- Nine witness families: independent support roots, diamond, cycles without surviving roots, cycles with surviving roots, repeated withdrawal, delete & reinsert, mixed insert/delete transactions, stratified negative dependencies, atomic reader visibility.
- Strategy A (root-by-coordinate minimal support sets): exact over **all** `2^R` root masks on positive families; typed refusal on negative bodies; naive monotone shadow mismatch count measured on the negation family.
- Strategy B (factorized AND/OR/NOT provenance circuit DAG): verified exhaustively over **all** `2^R` root masks on all nine families (including non-monotone stratified negation).
- Strategy C (affected-SCC reconstruction) and Strategy D (checkpoint interval 3 + replay log): exact on every scheduled transaction; rule-evaluation counts reported separately from full oracle evals.
- Naive reference-count decrement (NCR): negative control, mismatch counts reported (never used for publication).
- Unstratified negative recursion: typed refusal (`ValueError`) asserted.
- Atomic publication: staged privately and committed as one `(intake_epoch, derived_epoch, frame_epoch, derived)` triple; deterministic interleaved reads and retained reader snapshots verified consistent. This is a deterministic interleaving model, not OS-thread race fuzzing.
- Root×coordinate incidence matrix: full matrix shown NOT necessary for survival-only consumers on the 4×4 group gadget (`k+1` internal DAG nodes vs 256 minimal support sets and 16 matrix bits/coordinate); minimal-support set enumeration itself has output-size lower bound `g^k = 256`.
