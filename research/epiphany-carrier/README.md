# Stage E — HELIX-IR carrier admission prototype planner pass

Run: `python3 carrier_pass.py` (stdlib only; exact `Fraction` rational arithmetic). Writes `results/carrier_admission.json`.

Consumes all 8 required inputs (`consumer`, `demand`, `interventions`, `continuation`, `numerical_contract`, `context_identity`, `physical_capabilities`, `resource_budget`) and emits all 10 required outputs (`selected_representation`, `elimination_class`, `required_residual`, `continuation_representation`, `context_dependencies`, `rebase_invalidation_law`, `numerical_error_budget`, `re_anchor_policy`, `cost_evidence`, `typed_refusal_reason`), plus explicit `decisions` for the three independent gates.

Implemented in Python deliberately: `ENGINEERING.md` forbids unwired public Rust API without a production consumer. Cost evidence is labelled `model_estimate_not_measured_runtime`, never measured Rust runtime.

Verified executable contracts (14 named scenarios + 64-case gate-independence sweep):
- Semantic / physical / economic gates computed by separate pure functions; `admitted == sem ∧ phys ∧ econ` across all 64 toggles. Precedence of `typed_refusal_reason`: semantic first, then physical (explicitly marked "NOT mathematical impossibility"), then economic (explicitly marked "not a semantic failure"); no silent fallback (`selected_representation` is `None` when not admitted).
- Exact money and exact ordinal arithmetic refused on BF16 / FPU9 approximate carriers.
- Presence bridges: Codec9 `P` is polarity, not presence (negative lanes touched; `decode(⊥)=NaN` vs Abakus `add_pm(⊥,x)=x` — explicit bridge contract required); FPU9 `P<K` sign is numerical, not epistemic presence (separate presence plane required). Missing bridge physical capability fails `physical_executability`, not semantics.
- Unknown consumers break closed-world intermediate elimination unless explicitly isolated.
- Continuation state-only elimination refuses late unrequested past-timestep demands when replay from inputs is unavailable (lance-graph #2541 boundary).
- Carrier sufficiency `S(x)==S(x') ⇒ O(w·x)==O(w·x')` with context inside `x`: swap counterexample detected with minimal word `['swap']`; positive finite-state closure admitted.
- Gain-aware envelope `E(n) = L·E(n-1) + ε`, `E(0)`: for `L=1.1, ε=0.01` exact `E(5)=61051/1000000=0.061051`. Budget `0.009` without trusted reference refuses (re-encoding a degraded state is NOT a re-anchor); budget `0.05` with trusted reference admits via largest safe anchor spacing `k=4` (`E(4)=0.04641 ≤ 0.05`).
