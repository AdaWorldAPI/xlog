"""Intervention distinguishability contract (A4).

Contract for carrier S(x), observation O(x), context inside state x, and admitted
intervention alphabet A:
    for all reachable x, x' and all finite words w over A:
        S(x) == S(x')  =>  O(w.x) == O(w.x')

Finite closed model exact method: greatest-fixpoint computation over reachable
S-compatible state pairs (equivalent to exhaustive verification of all finite
intervention words — convergence over finite relation proves unbounded word
length on the closed finite state set, NOT a sample). Minimal counterexample
word is found by BFS over S-equivalent reachable state pairs.
Bounded word-length tests are provided separately and ALWAYS labelled bounded.
"""
import json
from collections import deque


def reachable_states(states, initial_states, transitions):
    trans = transitions  # dict action -> dict state -> state (totalized)
    seen = set(initial_states)
    q = deque(sorted(seen, key=repr))
    while q:
        s = q.popleft()
        for a, tmap in sorted(trans.items()):
            ns = tmap.get(s, ("SINK",))
            if ns not in seen:
                seen.add(ns)
                q.append(ns)
    return seen


def exact_sufficiency(states, initial_states, transitions, S_of, O_of):
    actions = sorted(transitions.keys())
    trans = transitions
    R = reachable_states(states, initial_states, trans)
    # Greatest fixpoint over S-equal pairs starting from those with equal current O.
    pairs = {(x, y) for x in R for y in R if S_of(x) == S_of(y) and O_of(x) == O_of(y)}
    iterations = 0
    while True:
        nxt = {(x, y) for (x, y) in pairs if all((trans[a].get(x, ("SINK",)), trans[a].get(y, ("SINK",))) in pairs for a in actions)}
        iterations += 1
        if nxt == pairs:
            break
        pairs = nxt
    # Check whether every S-equal pair (including those with different O) is in the fixpoint relation.
    s_equal = {(x, y) for x in R for y in R if S_of(x) == S_of(y)}
    bad = s_equal - pairs
    # Minimal counterexample word by BFS over S-equivalent pairs from initial/current S-equal pairs:
    minimal_word = None
    if bad:
        parent = {}
        queue = deque()
        for (x, y) in sorted(s_equal, key=repr):
            if (x, y) not in parent:
                parent[(x, y)] = None
                queue.append((x, y))
        found = None
        while queue and found is None:
            cur = queue.popleft()
            x, y = cur
            if O_of(x) != O_of(y):
                found = cur
                break
            for a in actions:
                ns = (trans[a].get(x, ("SINK",)), trans[a].get(y, ("SINK",)))
                if S_of(ns[0]) != S_of(ns[1]):
                    # Note: contract only constrains pairs that REMAIN S-equal? No —
                    # S(x)==S(x') at t=0 constrains O(w.x)==O(w.x') AFTER w, regardless
                    # of whether S stays equal mid-way. Do not prune on S of successors!
                    pass
                if ns not in parent:
                    parent[ns] = (cur, a)
                    queue.append(ns)
        if found is not None:
            word = []
            c = found
            while parent[c] is not None:
                prev, a = parent[c]
                word.append(a)
                c = prev
            minimal_word = list(reversed(word))
    return {
        "sufficient_all_words": len(bad) == 0,
        "method": "EXACT greatest-fixpoint over reachable S-equal pairs on finite closed model (proves all finite words over admitted alphabet on this model; not a finite-sample claim about an unbounded domain)",
        "reachable_states": len(R),
        "fixpoint_iterations": iterations,
        "S_equal_pairs_checked": len(s_equal),
        "minimal_counterexample_word": minimal_word,
    }


def bounded_word_test(transitions, initial_states, S_of, O_of, max_len):
    """Exhaustively test all words of length <= max_len from S-equal initial states
    AND pairs reached under words from reachable set (bounded scope only!)."""
    actions = sorted(transitions.keys())
    R = reachable_states([], initial_states, transitions)
    pairs0 = [(x, y) for x in R for y in R if S_of(x) == S_of(y)]
    tested = 0
    for length in range(0, max_len + 1):
        # iterate product of words of given length
        # BFS level by level from pairs0 applying word letters uniformly to both members
        level = list(pairs0)
        for _ in range(length):
            nxt_level = []
            for (x, y) in level:
                for a in actions:
                    nxt_level.append((transitions[a].get(x, ("SINK",)), transitions[a].get(y, ("SINK",))))
            level = nxt_level
        for (x, y) in level:
            tested += 1
            if O_of(x) != O_of(y):
                return {"bounded_test_passed": False, "max_word_length_tested": max_len, "first_failing_length": length, "scope": "BOUNDED finite-length check only; failure IS a genuine counterexample, pass is NOT a proof"}
    return {"bounded_test_passed": True, "max_word_length_tested": max_len, "pairs_per_word_average_basis": len(pairs0), "word_end_pairs_checked_total": tested, "scope": "BOUNDED finite-length check only — PASS is not a proof for longer words"}


def run():
    out = {}

    # 1. Empty-word static residual witness: S keeps a, b hidden; static read O(x)=a.
    # With empty admitted intervention alphabet, residual b never surfaces -> passes.
    # Add swap intervention -> fails with minimal word [swap].
    states = [(a, b) for a in (0, 1) for b in (0, 1)]
    init = states
    res_no_actions = exact_sufficiency(states, init, {}, lambda s: s[0], lambda s: s[0])
    trans_swap = {"swap": {s: ((s[1], s[0]) if s != ("SINK",) else ("SINK",)) for s in states + [("SINK",)]}}
    res_with_swap = exact_sufficiency(states, init, trans_swap, lambda s: s[0], lambda s: s[0])
    assert res_no_actions["sufficient_all_words"] and not res_with_swap["sufficient_all_words"]
    assert res_with_swap["minimal_counterexample_word"] == ["swap"]
    out["empty_word_static_residual"] = {"empty_alphabet_verdict": res_no_actions, "with_swap_verdict": res_with_swap}

    # 2. Swap counterexample: states (0,0) and (0,1) share S=a=0 and O=a=0; swap swaps lanes.
    s0, s1 = (0, 0), (0, 1)
    assert s0[0] == s1[0] == 0
    r2 = exact_sufficiency(states, init, trans_swap, lambda s: s[0], lambda s: s[0])
    b0 = bounded_word_test(trans_swap, init, lambda s: s[0], lambda s: s[0], max_len=0)
    b1 = bounded_word_test(trans_swap, init, lambda s: s[0], lambda s: s[0], max_len=1)
    assert not r2["sufficient_all_words"] and b0["bounded_test_passed"] and not b1["bounded_test_passed"]
    out["swap_counterexample"] = {"pair_0_0_and_0_1_equal_on_S_and_O_at_empty_word": True, "bounded_len0": b0, "bounded_len1": b1, "exact_all_words": r2}

    # 3. Multi-intervention separating witness: single interventions indistinguishable, 2-step sequence separates.
    # States (a, b, mode): S=(a,), O=a. prepare: mode 0->1 (hides b in mode 1? keep b hidden always). reveal: if mode==1 then a'=b else identity.
    states3 = [(a, b, m) for a in (0, 1) for b in (0, 1) for m in (0, 1)]
    init3 = [(0, 0, 0), (0, 1, 0)]  # S-equal pair (a=0) with hidden b 0 vs 1
    prepare_map = {s: ((s[0], s[1], 1) if s != ("SINK",) else ("SINK",)) for s in states3 + [("SINK",)]}
    reveal_map = {s: ((s[1], s[1], s[2]) if (s != ("SINK",) and s[2] == 1) else s) for s in states3 + [("SINK",)]}
    trans3 = {"prepare": prepare_map, "reveal": reveal_map}
    # Tagged carrier: at mode 0 S stores (a,), at mode 1 S stores (a, b)
    S3 = lambda s: ((s[0], None) if s[2] == 0 else (s[0], s[1])) if s != ("SINK",) else ("SINK",)
    O3 = lambda s: s[0] if s != ("SINK",) else "sink"
    r3 = exact_sufficiency(states3, init3, trans3, S3, O3)
    b_len1 = bounded_word_test(trans3, init3, S3, O3, max_len=1)
    b_len2 = bounded_word_test(trans3, init3, S3, O3, max_len=2)
    assert b_len1["bounded_test_passed"] and not b_len2["bounded_test_passed"]
    assert not r3["sufficient_all_words"]
    out["multi_intervention_separating"] = {
        "bounded_len1": b_len1, "bounded_len2": b_len2, "exact_all_words": r3,
        "explanation": "no single intervention exposes hidden b, so bounded length-1 testing passes; sequence [prepare, reveal] moves mode then exposes b into a",
    }

    # 4. Context-change witness: context origin is part of x; S omits context; intervention set_origin changes context without data row change.
    # state (origin, delta); consumer reads delta + origin > threshold. S = (delta,). rebase: origin -5 (delta unchanged).
    states4 = [(o, d) for o in (10.0, 5.0) for d in (-9.5, -4.5, -0.2)]
    init4 = states4
    trans4 = {"rebase_origin": {s: ((s[0] - 5.0, s[1]) if s != ("SINK",) else ("SINK",)) for s in states4 + [("SINK",)]}}
    trans4["rebase_origin"][("SINK",)] = ("SINK",)
    S4_noctx = lambda s: (s[1],) if s != ("SINK",) else ("SINK",)
    S4_ctx = lambda s: (s[0], s[1]) if s != ("SINK",) else ("SINK",)
    O4 = lambda s: bool(s[0] + s[1] > 1.0) if s != ("SINK",) else False
    r4_omit = exact_sufficiency(states4, init4, trans4, S4_noctx, O4)
    r4_incl = exact_sufficiency(states4, init4, trans4, S4_ctx, O4)
    assert not r4_omit["sufficient_all_words"] and r4_incl["sufficient_all_words"]
    out["context_change_witness"] = {
        "S_omits_context_origin": r4_omit, "S_includes_context_origin": r4_incl,
        "context_is_part_of_state_x": True,
    }

    # 5. Continuation-dependent witness: S keeps current value v, omits continuation phase p; tick advances phase and writes different next value.
    states5 = [(p, v) for p in (0, 1) for v in range(5)]
    init5 = states5
    tick_map = {s: ((1 - s[0], s[1] + (1 if s[0] == 0 else -1)) if s != ("SINK",) else ("SINK",)) for s in states5 + [("SINK",)]}
    tick_map["SINK" if "SINK" in tick_map else ("SINK",)] = ("SINK",)
    tick_map[("SINK",)] = ("SINK",)
    # restrict states to closure under tick (values 0..4 might hit -1 or 5 -> include wider range or clamp in closed domain)
    # Use cyclic step delta mod 5 so closed finite set: pos = (v + 1) % 5 on p=0 else (v - 1) % 5
    tick_map = {s: (((1 - s[0]), (s[1] + (1 if s[0] == 0 else -1)) % 5) if s != ("SINK",) else ("SINK",)) for s in states5 + [("SINK",)]}
    S5_vis = lambda s: (s[1],) if s != ("SINK",) else ("SINK",)
    S5_full = lambda s: s  # includes phase -> context of continuation
    O5 = lambda s: s[1] if s != ("SINK",) else -1
    r5_omit = exact_sufficiency(states5, init5, {"tick": tick_map}, S5_vis, O5)
    r5_incl = exact_sufficiency(states5, init5, {"tick": tick_map}, S5_full, O5)
    assert not r5_omit["sufficient_all_words"] and r5_incl["sufficient_all_words"]
    out["continuation_dependent_witness"] = {
        "S_omits_continuation_phase": r5_omit, "S_includes_continuation_phase": r5_incl,
        "interpretation": "a continuation is a resident cause: two states with identical visible value but different continuation phase diverge after one admitted tick; carrier must carry phase (or registered phase-congruent class)",
    }

    # 6. Positive finite-state closure witness: 6-state counter, S = n mod 2 (2 carrier values for 6 physical states), interventions inc2 and reset0.
    states6 = list(range(6))
    t6 = {
        "inc2": {s: (s + 2) % 6 if s != -1 else -1 for s in states6},
        "reset0": {s: 0 if s != -1 else -1 for s in states6},
    }
    # keep all states reachable from 0 and 1: inc2 cycles 0->2->4->0 (parity stays even), 1->3->5->1 (odd) -> parity classes closed!
    t6["inc2"][-1] = -1
    t6["reset0"][-1] = -1
    r6 = exact_sufficiency(states6 + [-1], [0, 1], t6, lambda n: n % 2, lambda n: n % 2)
    assert r6["sufficient_all_words"] and r6["reachable_states"] == 6
    out["positive_finite_state_closure"] = {
        "verdict": r6, "carrier_values": 2, "physical_states": 6,
        "meaning": "S is strictly smaller than full state (2 values vs 6 states) yet EXACTLY sufficient for ALL finite words of inc2 and reset0 — certified by greatest-fixpoint convergence, not sampled words",
    }
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
