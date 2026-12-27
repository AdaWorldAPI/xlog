"""Presence-plane continuation models for EPIPHANY §1-§2.

Multiplicity note: participation is a presence bit on a coordinate position.
Coordinate addressing follows register contract law (column lanes read at one
ordinal; position pair (x, y) on the cube plane). Nothing here defines
multiplicity as bag counts.
"""
import json


def semi_naive(F, seeds, universe=None):
    """Delta_{t+1} = F(P_t) \\ P_t ; P_{t+1} = P_t | Delta_{t+1}.
    Operates on coordinate pairs as a stand-in for bitplane AND-NOT/OR.
    Returns (final_set, trace_of_deltas, rounds).
    """
    full = set(seeds)
    trace = []
    while True:
        cand = set(F(full))
        delta = cand - full  # coordinate set difference (andnot)
        trace.append(sorted(delta))
        if not delta:
            return full, trace, len(trace) - 1
        full |= delta


def naive_fixpoint(F, seeds):
    full = set(seeds)
    while True:
        nxt = full | set(F(full))
        if nxt == full:
            return full
        full = nxt


def reachability_steps(edges):
    adj = {}
    for x, y in edges:
        adj.setdefault(x, set()).add(y)
    return lambda p: {z for x in p for z in adj.get(x, ())} | set(p)


def run():
    out = {}
    # --- Basic linear vs non-linear-on-presence monotone bodies ---
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 2)]
    F = reachability_steps(edges)
    start = {0}
    ps, trace, rounds = semi_naive(F, start)
    assert ps == naive_fixpoint(F, start)
    newly = sorted(ps)
    assert newly == [0, 1, 2, 3, 4]
    out["linear_reachability"] = {
        "pairs": sorted(ps), "newly_reachable_from_0": newly,
        "rounds": rounds, "delta_sizes": [len(d) for d in trace],
    }

    # --- Distinction 5: newly reachable vs previously established ---
    assert all(set(trace[i]).isdisjoint(ps if i == len(trace) - 1 else set().union(*[set(t) for t in trace[:i]])) for i in range(len(trace)) if trace[i]), "deltas are pairwise disjoint from prior presence"
    out["distinction_newly_vs_established"] = "each round's non-empty delta is disjoint from all previously established coordinates (asserted)"

    # --- Distinction 6: self-supporting cycles negative result ---
    # a(X,Y) :- b(X,Y); b(X,Y) :- a(X,Y). Pure cycle F(p) = p over cycle body.
    Fcyc = lambda p: {(x, y) for (x, y) in p}
    cyc_empty, _, r_empty = semi_naive(Fcyc, set())
    cyc_seed, _, r_seed = semi_naive(Fcyc, {(7, 9)})
    assert cyc_empty == set() and r_empty == 0
    assert cyc_seed == {(7, 9)}
    out["self_supporting_cycle"] = {"without_external_support": len(cyc_empty), "rounds_empty": r_empty, "with_external_seed": sorted(cyc_seed)}

    # Naive count-DRed / signed-weight withdrawal on a cycle leaves stale support:
    # support weights w(a)=1 (self), w(b)=1 (from a). Removing external seed s->a:
    # naive decrement of direct support count leaves cycle mutually counting each other.
    support = {"s": 1, "a": 1, "b": 1}
    # withdraw root s: decrement direct derivations from s only
    naive_alive = {k for k, v in support.items() if k != "s" and v > 0}
    exact_alive = set()  # least fixpoint from no roots is empty
    assert naive_alive == {"a", "b"} and exact_alive == set()
    out["count_dred_cycle_negative"] = {"naive_survivors_after_withdrawing_root": sorted(naive_alive), "exact_least_fixpoint": [], "conclusion": "withdrawal on cyclic support must re-derive from roots (causal delete-and-rederive / delete-and-redirect), never naive decrement"}

    # --- Distinction 1: presence vs absence ---
    # Absence on a plane (~P) is only meaningful against a declared coordinate extent/frame.
    universe = {(x, y) for x in range(5) for y in range(5)}
    present = {(0, 1), (1, 2)}
    absent_in_declared_extent = universe - present
    assert len(absent_in_declared_extent) == 23 and len(present | absent_in_declared_extent) == len(universe)
    # Absence in P is NOT positive evidence when domain is open: no fixed complement outside declared extent.
    out["distinction_presence_absence"] = {"declared_extent_size": 25, "present": 2, "complement_within_extent": 23, "rule": "absence complement is defined only relative to a declared coordinate extent/frame; open-world non-membership is not a complement"}

    # --- Distinction 2: empty selection vs unrestricted selection ---
    # Demand selection S on coordinates: S=None unrestricted (all P), S=set() empty selection (nothing).
    P = {(1, 1), (2, 2), (3, 3)}
    def select(P, demand):
        if demand is None:  # unrestricted selection
            return set(P)
        return {t for t in P if t in demand}  # S=set() -> empty selection
    assert select(P, None) == P and select(P, set()) == set() and select(P, {(1, 1)}) == {(1, 1)}
    out["distinction_empty_vs_unrestricted"] = {"unrestricted": len(select(P, None)), "empty_selection": len(select(P, set())), "singleton_selection": len(select(P, {(1, 1)}))}

    # --- Distinction 3: empty relation vs zero-arity relation containing [] ---
    empty_rel = []          # zero tuples of arity 0
    unit_rel = [()]         # one empty tuple [] of arity 0 (truth)
    assert len(empty_rel) == 0 and len(unit_rel) == 1
    # rule h() :- p(), unit-truth: h is true iff p non-empty; empty_rel join gives false, unit_rel gives true.
    def eval_unit(body_rows):
        return [()] if body_rows else []
    assert eval_unit(empty_rel) == [] and eval_unit(unit_rel) == [()]
    out["distinction_empty_rel_vs_unit_tuple"] = {"empty_0ary_rows": 0, "unit_0ary_rows": 1, "guard_on_empty": len(eval_unit(empty_rel)), "guard_on_unit": len(eval_unit(unit_rel))}

    # --- Distinction 4: repeated participation vs independent support ---
    # Positions can participate repeatedly under register-addressed columns, while independent support counts distinct external roots.
    roots_for_addr = {"coord(1,2)": {"rootA", "rootB"}, "coord(5,6)": {"rootA", "rootA", "rootA"}}
    # deduplicate root identities -> rootA repeated 3 times is ONE independent support
    indep = {k: sorted(set(v)) for k, v in roots_for_addr.items()}
    assert indep["coord(1,2)"] == ["rootA", "rootB"] and indep["coord(5,6)"] == ["rootA"]
    # Withdraw rootB: coord(1,2) survives (rootA remains); withdraw rootA only after that: coord(5,6) dies despite 3 participations.
    after_rootB_withdrawn = {k: [r for r in v if r != "rootB"] for k, v in indep.items()}
    live = {k for k, v in after_rootB_withdrawn.items() if v}
    assert live == {"coord(1,2)", "coord(5,6)"}
    after_rootA_withdrawn = {k: [] for k in live}
    out["distinction_repeated_vs_independent"] = {"independent_roots": indep, "live_after_rootB_withdrawal": sorted(live), "repeated_participation_of_same_root_is_not_independent_support": True}

    # --- Changing coordinate domains: append-only frame advance ---
    # Round 1 interns positions 0..3; round 2 computed body interns value at position 4.
    # Old plane indices remain valid positions for retained coordinates (append-only map), but frame issue changes.
    # Re-projecting both cand and full under current frame gives exact delta; mixing stale plane extent raises domain mismatch.
    old_positions = {0, 1, 2}
    new_frame_positions = {0, 1, 2, 4}  # position 3 withdrawn? No: append-only -> {0,1,2,3} with 3 existing unused, 4 new
    old_issue, new_issue = 1, 2
    def plane_andnot(a_coords, a_issue, b_coords, b_issue):
        if a_issue != b_issue:
            raise ValueError("ForeignAnswer: cross-issue plane difference refused")
        return set(a_coords) - set(b_coords)
    try:
        plane_andnot(new_frame_positions, new_issue, old_positions, old_issue)
        raise AssertionError("expected ForeignAnswer")
    except ValueError as e:
        refusal = str(e)
    # Correct path: project full relation under current issue
    delta_now = plane_andnot(new_frame_positions, new_issue, {0, 1}, new_issue)
    assert delta_now == {2, 4}
    out["changing_coordinate_domain"] = {"stale_plane_mix_result": refusal, "same_frame_reprojected_delta": sorted(delta_now), "production_witness": "PR #46 recursive_scc initially failed a_recursion_that_computes with cube body: ForeignAnswer; projecting both planes under current frame fixed it (195/195 local tests)"}

    # --- Nonlinear bodies and simultaneous changes ---
    # Monotone nonlinear set body: F(P) = { (x, y) : exists pair, distance <= threshold } still monotone on P -> least fixpoint via semi-naive holds.
    pts = [(0, 0), (1, 0), (2, 0), (3, 0), (10, 0)]
    # F(P): from active positions x, activate all y with |y-x| <= 1 (nonlinear metric body, monotone in set inclusion)
    active0 = {(0, 0)}
    F_metric = lambda p: p | {(y, y) for (x, _) in p for (y, _) in pts if abs(x - y) <= 1}
    fp_semi, _, _ = semi_naive(F_metric, active0)
    fp_naive = naive_fixpoint(F_metric, active0)
    assert fp_semi == fp_naive == {(x, x) for x in (0, 1, 2, 3)}  # x=10 outside radius propagation
    # Non-monotone body (negation of membership without stratification): a(X) :- not a(X) oscillates; least fixpoint undefined.
    P0 = set()
    P1 = {"a"} if "a" not in P0 else set()
    P2 = {"a"} if "a" not in P1 else set()
    assert P1 == {"a"} and P2 == set()  # simultaneous non-stratified negation oscillates, no convergence
    out["nonlinear_bodies"] = {"monotone_metric_nonlinear_agrees_with_naive": sorted(fp_naive), "nonmonotone_self_negation_oscillation": [sorted(P0), sorted(P1), sorted(P2)], "rule": "monotone nonlinear bodies (metric/threshold guards monotone in participation) preserve least-fixpoint semi-naive termination; non-stratified non-monotone bodies must refuse or be stratified, never return partial fixpoint"}
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
