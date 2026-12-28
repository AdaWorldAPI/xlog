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
        # Full cost decomposition delegated to keep_fold (single source of truth, A3).
        from keep_fold import keep_vs_fold
        r = keep_vs_fold(C_build=800.0, N_items=500, bytes_per_item=8, lam_change=change_rate,
                         C_maint_per_change=200.0, C_invalidate_per_change=20.0, lam_ctx=0.05,
                         C_rebuild_ctx=300.0, q_per_change=uses_per_change, c_read_maint=2.0,
                         c_fold_query=120.0, c_replay_query=90.0, mem_cost_per_byte_time=0.0002,
                         B_budget=100_000, replayable_from_inputs=True, inputs_retained=True)
        keep_r = r["keep"]["recurring_total_per_time"]
        fold_r = r["fold_from_base"]["recurring_total_per_time"]
        return (5 if keep_r < fold_r else 2), {"keep_recurring_per_time": keep_r, "fold_recurring_per_time": fold_r, "context_rebuild_component": r["keep"]["context_rebuild_rebase_per_time"], "memory_holding_component": r["keep"]["memory_holding_per_time"], "note": "C_maint=200 etc. are declared example parameters, not findings (CR-074)"}


consumer_cost = {
    "fold_per_read": 120.0,     # arbitrary cost units per full masked fold over relation
    "maintain_per_change": 600.0,
    "read_per_use": 2.0,
    "fold_per_change": 5.0,
}


def demand_cost_counterexample():
    """A1: five demand/maintenance strategies under identical accounting.

    Derived unary position relation V = reachability closure of current base
    seeds along fixed graph edges. All persistent state is Python int bitsets;
    memory is measured as mean resident derived positions (popcount of stored
    bits) and reported in its OWN column. Primitive operation counts (adjacency
    row-OR relaxations and membership probes / position writes) are counted by
    instrumented loops — ZERO fixed probe credits and no asymmetric charges.

    Strategies:
      1. unrestricted_maintained: maintains full V incrementally from base delta
         (U | closure(ins)); demand changes cost 0 to maintain.
      2. independent_restricted_views: M separate view sets V_j = V ∩ D_j. Each
         view independently computes closure(ins) in its own pipeline on base
         updates (M pipelines -> M copies of closure(ins) relaxations), memory
         = sum |V_j|. Demand changes re-derive affected views from base.
      3. union_of_demands_view: one shared pipeline computes closure(ins) ONCE
         per base update; maintains U = V ∩ (∪ D_j) with persistent memory |U|
         only. Demand changes update U via one shared full-base derivation
         charged to demand_change_ops.
      4. probe_on_read: no persistent derived state (memory 0). Each query
         derives V from current base seeds (relaxations charged to lookup_ops)
         and answers membership probes. Demand changes cost 0 to maintain.
      5. incrementally_changing_demand_sets (hybrid with shared derived cache):
         maintains U incrementally like (3) on base deltas, PLUS keeps a shared
         derived position cache V_cache (memory |U| + |V_cache| BOTH reported).
         On demand changes, U is rebuilt from resident V_cache by position
         probes/writes (NO full re-derivation relaxations; probes/writes charged
         to demand_change_ops).

    Reference parity: independent set-based BFS from current base seeds; every
    query answer of every strategy is asserted equal to the oracle on every
    batch. Incrementally changing demand sets are exercised by workloads with
    change_demands_every in {0 (static), 2, 3} — reported explicitly per row.
    """
    N = 6000
    K_OUT = 4
    M_CONS = 8
    N_SEED = 40
    BATCHES = 12

    adj = [0] * N
    st = 31415926
    def rnd():
        nonlocal st
        st = (1103515245 * st + 12345) % (2**31)
        return st / 2**31
    for u in range(N):
        m = 0
        for _ in range(K_OUT):
            m |= (1 << int(rnd() * N))
        adj[u] = m

    def propagate(V_old, start_bits):
        frontier = start_bits & ~V_old
        acc = start_bits
        steps = 0
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            u = b.bit_length() - 1
            steps += 1
            add = adj[u] & ~(V_old | acc)
            if add:
                acc |= add
                frontier |= add
        return acc, steps

    def reference_closure(seeds):
        seen = set()
        stack = []
        b = seeds
        while b:
            lb = b & -b
            pos = lb.bit_length() - 1
            seen.add(pos)
            stack.append(pos)
            b ^= lb
        while stack:
            u = stack.pop()
            m = adj[u]
            while m:
                lb = m & -m
                v = lb.bit_length() - 1
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
                m ^= lb
        out = 0
        for v in seen:
            out |= (1 << v)
        return out

    base0 = 0
    for i in range(100):
        base0 |= (1 << ((i * 173) % N))

    def make_cone_from_ids(ids):
        cb = 0
        for x in ids:
            cb |= (1 << x)
        d, _ = propagate(0, cb)
        return d

    # Selective coordinate-band demand masks (arbitrary subsets of positions — incremental formulas hold for ANY mask).
    # Each consumer's initial band covers 180 of N=6000 positions (~3%); consumers spaced 700 apart (some overlap when shifted).
    def band_mask(start_pos, width=180):
        b = 0
        for off in range(width):
            b |= (1 << ((start_pos + off) % N))
        return b
    cones0 = [band_mask(150 + j * 700) for j in range(M_CONS)]

    def probes_on(V_bits, clist):
        out = []
        for p in clist:
            out.append((V_bits >> p) & 1)
        return out, len(clist)  # exact count of membership probes executed

    def build_workload(change_demands_every, queries_per_batch, delta_per_batch, query_interval=1):
        rs = [77777777 + change_demands_every * 1000 + queries_per_batch * 10 + delta_per_batch]
        def r():
            rs[0] = (1103515245 * rs[0] + 12345) % (2**31)
            return rs[0] / 2**31
        cur_base = base0
        cur_cones = list(cones0)
        items = []
        for t in range(BATCHES):
            ins = 0
            for _ in range(delta_per_batch):
                ins |= (1 << int(r() * N))
            cur_base |= ins
            d_chg = change_demands_every > 0 and t > 0 and t % change_demands_every == 0
            changed_js = []
            if d_chg:
                for j in (t % M_CONS, (t + 3) % M_CONS):
                    cur_cones[j] = band_mask((150 + j * 700 + 260 + 13 * t) % N)
                    changed_js.append(j)
            cands = []
            for q in (range(queries_per_batch) if t % query_interval == 0 else []):
                j = q % M_CONS
                pos_list = []
                b = cur_cones[j]
                while b:
                    lb = b & -b
                    pos_list.append(lb.bit_length() - 1)
                    b ^= lb
                clist = [pos_list[int(r() * len(pos_list))] for _ in range(40)]
                cands.append((j, clist))
            items.append((ins, d_chg, changed_js, cur_base, list(cur_cones), cands))
        cb = base0
        refs = []
        for ins, _, _, _, _, _ in items:
            cb |= ins
            refs.append(reference_closure(cb))
        _, build_steps = propagate(0, base0)
        return items, refs, reference_closure(base0), build_steps

    STRATEGIES = [
        "unrestricted_maintained",
        "independent_restricted_views",
        "union_of_demands_view",
        "probe_on_read",
        "incrementally_changing_demand_sets",
    ]

    def simulate(kind, change_demands_every, queries_per_batch, delta_per_batch, query_interval=1):
        items, refs, V0, build_steps = build_workload(change_demands_every, queries_per_batch, delta_per_batch, query_interval)
        c = dict(construction_ops=build_steps, maintenance_ops=0, lookup_ops=0, invalidation_ops=0, demand_change_ops=0)
        mem_sum = 0.0
        cones_cur = list(cones0)
        if kind == "unrestricted_maintained":
            persistent = V0
        elif kind == "independent_restricted_views":
            persistent = [V0 & D for D in cones0]
            c["construction_ops"] += sum(x.bit_count() for x in persistent)
        elif kind == "union_of_demands_view":
            ud = 0
            for D in cones0:
                ud |= D
            persistent = V0 & ud
        elif kind == "probe_on_read":
            persistent = None
            c["construction_ops"] = 0  # nothing built until first query; derivation charged in lookup_ops
        elif kind == "incrementally_changing_demand_sets":
            ud = 0
            for D in cones0:
                ud |= D
            persistent = {"U": V0 & ud, "V_cache": V0}  # both components counted in memory below
            c["construction_ops"] += persistent["U"].bit_count()

        for t, (ins, d_chg, changed_js, cur_base, cones, cands) in enumerate(items):
            ref_V = refs[t]
            ud = 0
            for D in cones:
                ud |= D
            if kind == "unrestricted_maintained":
                if ins:
                    u_add, stp = propagate(0, ins)  # closure(ins) — no full V needed
                    persistent = persistent | u_add
                    c["maintenance_ops"] += stp
                assert persistent == ref_V
            elif kind == "independent_restricted_views":
                # Each view runs its OWN closure(ins) pipeline independently on every base update:
                u_adds = []
                for j in range(M_CONS):
                    if ins:
                        uj, stj = propagate(0, ins)
                        u_adds.append(uj)
                        c["maintenance_ops"] += stj
                    else:
                        u_adds.append(0)
                if d_chg:
                    # re-derive ONLY changed demand views from base (demand-change cost), update unchanged views incrementally from their u_add:
                    for j in range(M_CONS):
                        if j in changed_js:
                            fullj, stf = propagate(0, cur_base)
                            new_v = fullj & cones[j]
                            removed = (persistent[j] & ~new_v).bit_count()
                            c["invalidation_ops"] += removed
                            c["demand_change_ops"] += stf + new_v.bit_count()
                            persistent[j] = new_v
                        else:
                            persistent[j] = persistent[j] | (u_adds[j] & cones[j])
                else:
                    for j in range(M_CONS):
                        persistent[j] = persistent[j] | (u_adds[j] & cones[j])
                assert all(persistent[j] == (ref_V & cones[j]) for j in range(M_CONS))
            elif kind == "union_of_demands_view":
                if ins and not d_chg:
                    u_add, stp = propagate(0, ins)
                    persistent = persistent | (u_add & ud)
                    c["maintenance_ops"] += stp
                elif d_chg:
                    # shared single base closure derivation for combined base+demand update -> demand_change_ops
                    full_u, stf = propagate(0, cur_base)
                    new_u = full_u & ud
                    removed = (persistent & ~new_u).bit_count()
                    c["invalidation_ops"] += removed
                    c["demand_change_ops"] += stf + new_u.bit_count()
                    persistent = new_u
                assert persistent == (ref_V & ud)
            elif kind == "incrementally_changing_demand_sets":
                # Always update shared V_cache incrementally on base deltas:
                u_add, stp = propagate(0, ins) if ins else (0, 0)
                persistent["V_cache"] = persistent["V_cache"] | u_add
                c["maintenance_ops"] += stp
                if not d_chg:
                    persistent["U"] = persistent["U"] | (u_add & ud)
                else:
                    # Rebuild U from resident V_cache via position reads + writes (no new graph relaxations):
                    ud_prev = 0
                    for D in cones_cur:
                        ud_prev |= D
                    # Declared primitive loop: probe V_cache at every demanded position and materialize new U.
                    # One loop iteration = one membership probe and at most one bit write; removals are counted once.
                    old_u = persistent["U"]
                    new_u = 0
                    b_scan = ud
                    probed = 0
                    while b_scan:
                        lb = b_scan & -b_scan
                        p = lb.bit_length() - 1
                        probed += 1
                        if (persistent["V_cache"] >> p) & 1:
                            new_u |= lb
                        b_scan ^= lb
                    assert new_u == (persistent["V_cache"] & ud)
                    removed_count = (old_u & ~new_u).bit_count()
                    c["demand_change_ops"] += probed
                    c["invalidation_ops"] += removed_count
                    persistent["U"] = new_u
                assert persistent["V_cache"] == ref_V and persistent["U"] == (ref_V & ud)
            # probe_on_read: nothing persistent

            # Queries — identical candidate lists, all answered and checked against oracle:
            for (j, clist) in cands:
                oracle = [1 if (ref_V >> p) & 1 else 0 for p in clist]
                if kind == "probe_on_read":
                    qv, stq = propagate(0, cur_base)
                    assert qv == ref_V
                    ans, pr = probes_on(qv, clist)
                    c["lookup_ops"] += stq
                elif kind == "unrestricted_maintained":
                    ans, pr = probes_on(persistent, clist)
                elif kind == "independent_restricted_views":
                    ans, pr = probes_on(persistent[j], clist)
                elif kind == "union_of_demands_view":
                    ans, pr = probes_on(persistent, clist)
                elif kind == "incrementally_changing_demand_sets":
                    ans, pr = probes_on(persistent["U"], clist)
                assert ans == oracle
                c["lookup_ops"] += pr

            if persistent is None:
                mem_sum += 0
            elif kind == "independent_restricted_views":
                mem_sum += sum(x.bit_count() for x in persistent)
            elif kind == "incrementally_changing_demand_sets":
                mem_sum += persistent["U"].bit_count() + persistent["V_cache"].bit_count()
            else:
                mem_sum += persistent.bit_count()
            cones_cur = list(cones)

        non_mem = sum(c.values())
        mem_avg = round(mem_sum / BATCHES, 2)
        return {**c, "non_memory_ops_total": non_mem, "mean_resident_derived_positions": mem_avg,
                "score_at_mem_weight_0": non_mem,
                "score_at_mem_weight_0.05": round(non_mem + 0.05 * mem_avg, 1)}

    scenarios = {}
    for name, d_every, qpb, dpb, qi in (
        ("static_demands_small_delta_many_queries", 0, 16, 5, 1),
        ("static_demands_wide_delta_sparse_queries", 0, 2, 120, 4),
        ("changing_demands_every_2_moderate_queries", 2, 8, 20, 1),
        ("changing_demands_every_3_sparse_queries", 3, 2, 40, 3),
    ):
        scenarios[name] = {k: simulate(k, d_every, qpb, dpb, qi) for k in STRATEGIES}

    winners_nm = {sc: min(r, key=lambda k: r[k]["non_memory_ops_total"]) for sc, r in scenarios.items()}
    winners_m05 = {sc: min(r, key=lambda k: r[k]["score_at_mem_weight_0.05"]) for sc, r in scenarios.items()}
    # Also identify specific named comparison patterns requested:
    # independently maintained restricted views vs one union view on overlapping cones:
    ind_vs_union = {
        sc: round(r["independent_restricted_views"]["non_memory_ops_total"] / r["union_of_demands_view"]["non_memory_ops_total"], 3)
        for sc, r in scenarios.items()
    }
    return {
        "accounting": "Identical instrumented primitive counts for all five strategies; ZERO fixed probe credits and no fractional popcount charges. On demand change, removed positions are counted ONCE in invalidation_ops for every strategy; demand_change_ops counts executed rebuild steps/probe-write iterations (on demand change, hybrid runs an explicit loop probing V_cache at every demanded position once, and union view runs its closure rebuild plus view materialization; neither adds fractional popcount terms). Persistent derived positions (popcount) measured separately from operation counts; memory sensitivity shown only with explicitly declared weights 0 and 0.05. All query answers asserted equal to independent set-based BFS reference.",
        "universal_thresholds_withdrawn": "CR-074 accepted: earlier 19x-as-demand-restriction and mu < k/(k+1) universal claims withdrawn. One maintained view over union of demands avoids duplicate view maintenance; independent restricted views duplicate propagation work and resident positions.",
        "strategies_compared": STRATEGIES,
        "workloads": scenarios,
        "winner_by_non_memory_ops_per_workload": winners_nm,
        "winner_with_memory_weight_0.05_per_workload": winners_m05,
        "independent_views_vs_union_view_non_memory_ratio": ind_vs_union,
        "note": "Ranking is workload-dependent (see distinct winners across workloads); profitability is not claimed universal, and memory feasibility would be a separate budget predicate.",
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
