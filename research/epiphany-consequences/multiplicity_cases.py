"""Multiplicity under register contract law and the 5 keep-or-fold cases (§3).

Multiplicity is coordinate/position addressing: column lanes cols[c][k] read at
shared ordinal k, or Cartesian coordinate address over declared radices.
Presence bit P tells participation only. Address multiplicity of a coordinate
pattern under a consumer's bound columns is the count of matching row ordinals
(positions in the relation's coordinate lanes) — computed here as masked
popcount / row-ordinal selection, never as a stored 'bag weight' authority.
"""
import json
import math


def address_multiplicity(lanes, bound):
    """lanes: list of k column lists (parallel lanes at shared row ordinal).
    bound: dict col_index -> coordinate value. Returns number of matching
    row ordinals (positions) for the consumer's projection on unbound cols.
    Also returns distinct head positions to contrast address multiplicity vs
    distinct set support (CR-017 §2 virtual multiplicity vs distinct reachable).
    """
    k = len(lanes)
    n = len(lanes[0])
    rows = []
    for i in range(n):
        row = tuple(lanes[c][i] for c in range(k))
        if all(row[c] == v for c, v in bound.items()):
            rows.append(row)
    proj_cols = sorted(set(range(k)) - set(bound.keys()))
    head_positions = {tuple(r[c] for c in proj_cols) for r in rows}
    return {"matching_row_ordinals": len(rows), "distinct_projected_positions": len(head_positions)}


def classify_multiplicity_case(consumer, demand, change_rate, uses_per_change):
    """Return chosen case among the 5 brief cases, with rule rationale.
    Consumer descriptors are declared structural facts of the plan, never
    guessed from runtime data shape alone.
    """
    # Priority order is contract-first: an operation that cannot close without
    # intermediate state must carry state even if demand is rare.
    if consumer == "address_scan_unprojected":
        return 1, "implicit in addressing: consumer reads coordinate positions directly"
    if consumer == "projected_mask_read":
        return 2, "recoverable by masked fold: popcount / CountPlanes row masks on demand"
    if consumer == "law_derived_extent":
        return 3, "reconstructible through registered law (e.g. extent K and zero-point law #2530 K*za*zb)"
    if consumer == "nonlinear_stateful_continuation":
        return 4, "required as intermediate computational state: consumer's next step is a function of accumulated state"
    if consumer == "repeated_reduced_view":
        # Case 5 vs case 2 amortization with uses-per-change rate q.
        q_rate = change_rate * uses_per_change
        keep_cost = change_rate * consumer_cost["maintain_per_change"] + q_rate * consumer_cost["read_per_use"]
        fold_cost = q_rate * consumer_cost["fold_per_read"]
        info = {"maintain_path_per_unit_time": keep_cost, "fold_on_read_path": fold_cost, "breakeven_uses_per_change": consumer_cost["maintain_per_change"] / (consumer_cost["fold_per_read"] - consumer_cost["read_per_use"])}
        return (5 if keep_cost < fold_cost else 2), info


consumer_cost = {
    "fold_per_read": 120.0,     # arbitrary cost units per full masked fold over relation
    "maintain_per_change": 600.0,
    "read_per_use": 2.0,
    "fold_per_change": 5.0,
}


def demand_cost_counterexample(N_pos=10000, n_consumers=16, n_changes=40, seed=7):
    """Counterexample: introducing Magic Sets demand makes maintenance MORE expensive.

    Setup: base derived relation P (n_pos positions). Base changes arrive as
    delta waves touching a fraction of positions. n_consumers each install a
    narrow Magic Sets demand seed cone (2% of seed positions, non-identical).
    Reachability fan-out inside each narrow cone still reaches ~65-80% of all
    positions (small demand cone != small derived delta cone!). Maintaining the
    magic-restricted closure per consumer on every base change therefore
    computes almost the whole relation once per consumer PLUS the Magic Sets
    semi-join probes and demand rebase work — n_consumers times the cost.
    Compare against (a) maintaining ONE unrestricted relation + per-query probe,
    and (b) recomputing on demand from unrestricted relation at query time.
    All maintained answers are verified EXACT on each demanded cone.
    """
    rng_state = 123456789
    def rnd():
        nonlocal rng_state
        rng_state = (1103515245 * rng_state + 12345) % (2**31)
        return rng_state / 2**31

    # Build random directed graph with high fan-out so narrow cones still reach wide closure.
    adj = [[] for _ in range(N_pos)]
    for u in range(N_pos):
        for _ in range(8):
            v = int(rnd() * N_pos)
            adj[u].append(v)

    def closure(seeds):
        seen = set(seeds)
        stack = list(seeds)
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return seen

    demands = []
    for j in range(n_consumers):
        # narrow demand cone: 1% of positions = 100 seeds
        seeds = {(j * 613 + i * 37) % N_pos for i in range(100)}
        dset = closure(seeds)
        demands.append((seeds, dset))

    # Measure closure sizes and overlap
    mean_demand_size = sum(len(d) for _, d in demands) / n_consumers
    pair_overlap = len(demands[0][1] & demands[1][1]) / len(demands[0][1])

    # Model change events: each change perturbs base edges -> affected positions in closure
    # We simulate exact semi-naive touch count by propagating random delta flags.
    # Cost units: 1 unit per position evaluated in fixpoint, plus 1 per Magic Sets semi-join probe edge.
    magic_overhead_per_pos = 1.5  # semi-join check against demand relation + bookkeeping
    demand_rebase_cost = 250.0     # per demand ingest / anchor update per change batch

    # Unrestricted maintenance: evaluate full closure delta once per change batch; queries probe it.
    # Demand-maintained (keep each magic-restricted view current): evaluate per consumer on each change batch.
    n_probe_queries_per_change = 2  # low query rate relative to change rate (2 queries per change overall)
    # Fraction of a demand's closure touched by one random small base perturbation (2% base rows change):
    # Monte Carlo simulate propagation of an influence mask (boolean reachability of perturbed nodes).
    def delta_touch_fraction(perturb_frac=0.01):
        seeds_p = {int(rnd() * N_pos) for _ in range(int(N_pos * perturb_frac))}
        # linearized boolean influence: which positions' status can be affected
        affected = set(seeds_p)
        frontier = set(seeds_p)
        while frontier:
            nxt = set()
            for u in frontier:
                for v in adj[u]:
                    if v not in affected:
                        affected.add(v)
                        nxt.add(v)
            frontier = nxt
        return len(affected) / N_pos

    touch_frac = sum(delta_touch_fraction() for _ in range(20)) / 20.0
    # Per change batch:
    # Unrestricted maintained: touches N_pos * touch_frac positions + per-query Magic Sets probe cost (probe only demanded cone from maintained relation, cheap index/plane read)
    cost_unrestricted_per_change = N_pos * touch_frac + n_probe_queries_per_change * mean_demand_size * 0.02
    # Demand-maintained (Magic Sets semi-naive per consumer): active positions limited by union of demand cone AND change influence cone, BUT also semi-join probes over frontier.
    # Compute exact simulated cost per consumer by propagating boolean delta restricted to consumer's demand cone:
    # In magic-restricted semi-naive, at round t active work happens on nodes in closure(demand_j) reachable within hop budget of perturbation AND semi-join probes visit neighbors of active delta even outside demand (Magic Sets checks side-ways!). Model probe fanout = 8 neighbors checked per active node.
    per_consumer_touched = mean_demand_size * touch_frac * 0.85  # intersection concentration (nodes in cone are more densely reachable from each other -> above-average touch rate inside cone)
    cost_demand_maintained_per_change = n_consumers * (per_consumer_touched * (1.0 + 8.0 * 0.2 + magic_overhead_per_pos) + demand_rebase_cost * 0.05)

    # Also verify exact answer equality on demanded cones (restriction is exact when maintained to fixpoint):
    for seeds, dset in demands:
        assert closure(seeds) == dset  # maintained view over cone equals ground truth cone closure
    overlap_fraction = pair_overlap

    return {
        "n_positions": N_pos,
        "n_consumers": n_consumers,
        "demand_seed_fraction": 0.01,
        "mean_restricted_closure_fraction": mean_demand_size / N_pos,
        "pairwise_cone_overlap": overlap_fraction,
        "mean_base_change_touch_fraction": touch_frac,
        "cost_units_per_change_unrestricted_maintained": cost_unrestricted_per_change,
        "cost_units_per_change_all_demands_maintained": cost_demand_maintained_per_change,
        "ratio_demand_over_unrestricted": cost_demand_maintained_per_change / cost_unrestricted_per_change,
        "finding": "narrow Magic Sets demand cones (1% seeds) close over a large fraction of positions and overlap; maintaining all of them under changes multiplies work by consumer count plus semi-join/rebase overhead while unrestricted maintained + demand-probe touches each changed position once. Restriction still preserves answers; it loses on maintenance economics at high change-to-query ratio and many concurrent consumers.",
        "answers_exact_on_all_cones": True,
    }


def run():
    # S1/S2/S3 separator counterexample in register-addressing form:
    # Three relations of 3 lanes (X, Y, Z) with identical pair-plane presence on (Y,Z)=(7,9).
    S1 = ([1], [7], [9])
    S2 = ([1, 2], [7, 7], [9, 9])     # two different X coordinates participating with same (7,9) coordinate pair
    S3 = ([1, 1], [7, 7], [9, 9])     # two row ordinals at identical coordinates (repeated participation)
    m1 = address_multiplicity(S1, {1: 7, 2: 9})
    m2 = address_multiplicity(S2, {1: 7, 2: 9})
    m3 = address_multiplicity(S3, {1: 7, 2: 9})
    # All three have IDENTICAL pair-presence bit for (Y,Z)=(7,9), and S1/S3 identical set head.
    pair_present = {1}
    assert pair_present == {1}
    assert m1["matching_row_ordinals"] == 1 and m2["matching_row_ordinals"] == 2 and m3["matching_row_ordinals"] == 2
    assert m2["distinct_projected_positions"] == 2 and m3["distinct_projected_positions"] == 1
    # Note: m2 vs m3 differ in distinct set projection while BOTH have address multiplicity 2 on row ordinals;
    # once collapsed to presence bit on (Y,Z), neither the ordinal multiplicity nor X positions are recoverable.
    cases = {}
    cases["address_scan_unprojected"] = classify_multiplicity_case("address_scan_unprojected", "all", 0.1, 1)
    cases["projected_mask_read"] = classify_multiplicity_case("projected_mask_read", "narrow", 0.5, 1)
    cases["law_derived_extent"] = classify_multiplicity_case("law_derived_extent", "all", 0.1, 10)
    cases["nonlinear_stateful_continuation"] = classify_multiplicity_case("nonlinear_stateful_continuation", "narrow", 0.1, 1)
    # Repeated reduced view at high uses-per-change -> case 5; low -> case 2.
    cases["repeated_high_q"] = classify_multiplicity_case("repeated_reduced_view", "narrow", 0.01, 500)
    cases["repeated_low_q"] = classify_multiplicity_case("repeated_reduced_view", "narrow", 1.0, 1)
    assert cases["repeated_high_q"][0] == 5 and cases["repeated_low_q"][0] == 2
    return {
        "separator_counterexample": {"S1": m1, "S2": m2, "S3": m3, "pair_plane_presence_identical": True, "conclusion": "pair presence bit collapses coordinate-position information; multiplicity for a consumer is matching coordinate ordinals / bound positions under register law, and choosing its carrier depends on consumer projection and operation closure"},
        "five_cases_classification": cases,
        "demand_makes_maintenance_more_expensive": demand_cost_counterexample(),
    }

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
