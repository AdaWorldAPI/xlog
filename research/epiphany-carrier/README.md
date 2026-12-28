# HELIX-IR carrier admission planner pass

Run: `python3 carrier_pass.py` (stdlib only; exact `Fraction` rational arithmetic). Writes `results/carrier_admission.json`.

Consumes all 8 required inputs (`consumer`, `demand`, `interventions`, `continuation`, `numerical_contract`, `context_identity`, `physical_capabilities`, `resource_budget`) and emits all 10 required outputs (`selected_representation`, `elimination_class`, `required_residual`, `continuation_representation`, `context_dependencies`, `rebase_invalidation_law`, `numerical_error_budget`, `re_anchor_policy`, `cost_evidence`, `typed_refusal_reason`), plus explicit `decisions` for the three independent gates.

Implemented in Python deliberately: `ENGINEERING.md` forbids unwired public Rust API without a production consumer. Cost evidence is labelled `model_estimate_not_measured_runtime`, never measured Rust runtime.

Verified executable contracts (21 named scenarios + 64-case gate-independence sweep):
- Semantic / physical / economic gates computed by separate pure functions; `admitted == sem ∧ phys ∧ econ` across all 64 toggles. Precedence of `typed_refusal_reason`: semantic first, then physical (explicitly marked "NOT mathematical impossibility"), then economic (explicitly marked "not a semantic failure"); no silent fallback (`selected_representation` is `None` when not admitted).
- Exact money and exact ordinal arithmetic refused on BF16 / FPU9 approximate carriers.
- Presence bridges: Codec9 `P` is polarity, not presence (negative lanes touched; `decode(⊥)=NaN` vs Abakus `add_pm(⊥,x)=x` — explicit bridge contract required); FPU9 `P<K` sign is numerical, not epistemic presence (separate presence plane required). Missing bridge physical capability fails `physical_executability`, not semantics.
- Unknown consumers break closed-world intermediate elimination unless explicitly isolated.
- Continuation state-only elimination refuses late unrequested past-timestep demands when replay from inputs is unavailable (lance-graph #2541 boundary).
- Carrier sufficiency `S(x)==S(x') ⇒ O(w·x)==O(w·x')` with context inside `x`: swap counterexample detected with minimal word `['swap']`; positive finite-state closure admitted.
- Gain-aware envelope `E(n) = L·E(n-1) + ε`, `E(0)`: for `L=1.1, ε=0.01` exact `E(5)=61051/1000000=0.061051`. Budget `0.009` without trusted reference refuses (re-encoding a degraded state is NOT a re-anchor); budget `0.05` with trusted reference admits via largest safe anchor spacing `k=4` (`E(4)=0.04641 ≤ 0.05`).

Additional fail-closed and safety guarantees verified:
- Requested intervention words and alphabet are validated against `sufficiency_model`: checked words are the union of model words and requested words, actions outside `intervention_actions` refuse with `INTERVENTION_ALPHABET_COVERAGE_MISSING`, and non-trivial intervention requests with no sufficiency model refuse with `INTERVENTION_COVERAGE_MODEL_MISSING`.
- Numerical budget is checked over the **maximum envelope across `E(0)..E(horizon)`**, not just the last step. With `L=19/20, E0=1, budget=0.2, horizon=100`, terminal `E(100) ≤ 0.2` alone would pass, but the peak fails and is refused without a trusted re-anchor. Missing `trusted_reference_available` is treated as unavailable (unknown is never true).
- Mandatory continuation storage is charged in full (`state_bytes`) whenever elimination is not permitted, even if `retain_state=False`; a `1,000,000 B` mandatory state against a `2,000 B` memory budget is rejected by the economic gate while semantics pass independently.
- Epistemic presence declarations must be affirmative (`presence_semantics_contract_declared` key missing or False refuses with `EPISTEMIC_PRESENCE_SEMANTICS_UNDEFINED`).
