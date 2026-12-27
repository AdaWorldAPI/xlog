#!/usr/bin/env python3
"""Exact differential maintenance with explicit recursive-SCC boundary.

Semantics:
- Database is set-valued per relation (XLOG `put_*` set semantics).
- For a non-recursive rule r, define support count `count[r][h]` as the number of
  DISTINCT satisfying variable assignments of r's body in the current upstream
  state whose head projection is `h`. A derived tuple is present iff the sum of
  `count[r][h]` over all rules r deriving `h` is > 0.
- Invariant maintained inductively in topological SCC order: `rule_counts` and
  `rels` equal the exact counts and derived sets of the current state.
- When inputs of an acyclic SCC are unchanged, the SCC is skipped (0 work).
- When an acyclic SCC's inputs changed, only body assignments touching >=1 changed
  input tuple can change validity between old and new states; we enumerate that
  finite candidate set (deduplicated per rule) and adjust counts by exact net delta.
- Recursive SCCs are recomputed SCC-locally (closure over the SCC's rules only, with
  external inputs fixed) ONLY when an external input changed; otherwise skipped.
"""

import collections


def body_matches(body, rels, anchor_pool=None, anchor_pos=None):
    matches = [{}]
    rows_scanned = 0
    for pos, (atom, avars) in enumerate(body):
        pool = (anchor_pool & rels.get(atom, set())) if pos == anchor_pos else rels.get(atom, set())
        nxt = []
        for partial in matches:
            for row in pool:
                rows_scanned += 1
                env = dict(partial)
                ok = True
                for av, val in zip(avars, row):
                    if isinstance(av, int):
                        if val != av:
                            ok = False; break
                    elif av in env:
                        if env[av] != val:
                            ok = False; break
                    else:
                        env[av] = val
                if ok:
                    nxt.append(env)
        matches = nxt
        if not matches:
            break
    return matches, rows_scanned


class DifferentialState:
    def __init__(self, rules, edb0, derived0):
        self.rules = rules
        self.edb_names = sorted(edb0.keys())
        self.derived_names = sorted({r[0] for r in rules})
        self.comps, self.is_rec, self.comp_of = self._topo_sccs()
        # Assert topological validity: external body inputs belong to strictly earlier components.
        for ci, comp in enumerate(self.comps):
            for ri, r in enumerate(rules):
                if r[0] in comp:
                    for atom, _ in r[2]:
                        if atom not in comp and atom in self.comp_of:
                            assert self.comp_of[atom] < ci, f"topo order violated for {atom}"
        self.rels = {k: set(v) for k, v in edb0.items()}
        for d in self.derived_names:
            self.rels.setdefault(d, set(derived0[d]))
        self.rule_counts = [collections.Counter() for _ in rules]
        # Initialize exact rule_counts on baseline by matching every rule once.
        for ci, comp in enumerate(self.comps):
            for ri in self._rules_of(comp):
                ms, _ = body_matches(self.rules[ri][2], self.rels)
                hvars = self.rules[ri][1]
                self.rule_counts[ri] = collections.Counter(tuple(m[v] for v in hvars) for m in ms)

    def _rules_of(self, comp):
        return [i for i, r in enumerate(self.rules) if r[0] in comp]

    def _topo_sccs(self):
        derived_preds = {r[0] for r in self.rules}
        deps = {p: {a for a, _ in r[2] if a in derived_preds}
                for r in self.rules for p in [r[0]]}
        # Include all derived predicates even with zero rules (none here).
        # Tarjan SCC
        idx, low, st, on, nxt, comps = {}, {}, [], set(), [0], []
        def sc(v):
            idx[v] = low[v] = nxt[0]; nxt[0] += 1
            st.append(v); on.add(v)
            for w in deps.get(v, ()):
                if w not in idx:
                    sc(w); low[v] = min(low[v], low[w])
                elif w in on:
                    low[v] = min(low[v], idx[w])
            if low[v] == idx[v]:
                c = []
                while True:
                    w = st.pop(); on.discard(w); c.append(w)
                    if w == v:
                        break
                comps.append(tuple(sorted(c)))
        for v in sorted(derived_preds):
            if v not in idx:
                sc(v)
        # Tarjan emits dependency-first order along head->dep edges; verify and sort by Kahn anyway.
        comp_of = {p: i for i, c in enumerate(comps) for p in c}
        # Build condensation DAG edges dep_comp -> head_comp
        indeg = {i: 0 for i in range(len(comps))}
        adj = collections.defaultdict(set)
        for head, ds in deps.items():
            ch = comp_of[head]
            for d in ds:
                cd = comp_of[d]
                if cd != ch and ch not in adj[cd]:
                    adj[cd].add(ch)
                    indeg[ch] += 1
        q = collections.deque(sorted(i for i, d in indeg.items() if d == 0))
        order = []
        while q:
            u = q.popleft(); order.append(comps[u])
            for w in sorted(adj[u]):
                indeg[w] -= 1
                if indeg[w] == 0:
                    q.append(w)
        assert len(order) == len(comps)
        comp_of = {p: i for i, c in enumerate(order) for p in c}
        is_rec = []
        for c in order:
            self_loop = len(c) > 1 or any(
                r[0] == c[0] and any(a == c[0] for a, _ in r[2]) for r in self.rules)
            is_rec.append(self_loop)
        return order, is_rec, comp_of

    def update(self, edb_new):
        """Apply new EDB state; return (derived_dict, work_stats)."""
        before = {k: set(v) for k, v in self.rels.items()}
        for k in self.edb_names:
            self.rels[k] = set(edb_new.get(k, set()))

        stats = {"instantiations": 0, "rows_scanned": 0, "rules_touched": 0, "rules_skipped": 0}
        for comp, rec in zip(self.comps, self.is_rec):
            ridx = self._rules_of(comp)
            ext_inputs = {a for ri in ridx for a, _ in self.rules[ri][2] if a not in comp}
            changed_ext = {a for a in ext_inputs if self.rels.get(a, set()) != before.get(a, set())}

            if rec:
                if not changed_ext:
                    stats["rules_skipped"] += len(ridx)
                    continue
                # SCC-local semi-naive-free simple fixpoint over comp rules only.
                local = dict(self.rels)
                for d in comp:
                    local[d] = set()
                iters = 0
                while True:
                    iters += 1
                    changed = False
                    for ri in ridx:
                        head, hvars, body = self.rules[ri]
                        ms, sc = body_matches(body, local)
                        stats["rows_scanned"] += sc
                        stats["instantiations"] += len(ms)
                        for m in ms:
                            t = tuple(m[v] for v in hvars)
                            if t not in local[head]:
                                local[head].add(t); changed = True
                    if not changed:
                        break
                for d in comp:
                    self.rels[d] = set(local[d])
                # Keep rule_counts for recursive rules aligned with final local counts (not used for acyclic heads).
                for ri in ridx:
                    ms, _ = body_matches(self.rules[ri][2], local)
                    hvars = self.rules[ri][1]
                    self.rule_counts[ri] = collections.Counter(tuple(m[v] for v in hvars) for m in ms)
                stats["rules_touched"] += len(ridx)
                continue

            if not changed_ext:
                stats["rules_skipped"] += len(ridx)
                continue

            for ri in ridx:
                head, hvars, body = self.rules[ri]
                bvars_ordered = []
                for _, avars in body:
                    for av in avars:
                        if not isinstance(av, int) and av not in bvars_ordered:
                            bvars_ordered.append(av)
                # Build old-state and new-state snapshots for external atoms (which equal before/new above).
                rels_old = dict(self.rels)
                rels_new = dict(self.rels)
                for atom in ext_inputs:
                    rels_old[atom] = before.get(atom, set())
                    rels_new[atom] = self.rels.get(atom, set())

                old_keys, new_keys = set(), set()
                for pos, (atom, _) in enumerate(body):
                    if atom not in ext_inputs:
                        continue
                    delta_pool = (self.rels.get(atom, set()) ^ before.get(atom, set()))
                    if not delta_pool:
                        continue
                    ms_old, sc1 = body_matches(body, rels_old, anchor_pool=delta_pool, anchor_pos=pos)
                    ms_new, sc2 = body_matches(body, rels_new, anchor_pool=delta_pool, anchor_pos=pos)
                    stats["rows_scanned"] += sc1 + sc2
                    for m in ms_old:
                        old_keys.add(tuple(m[v] for v in bvars_ordered))
                    for m in ms_new:
                        new_keys.add(tuple(m[v] for v in bvars_ordered))

                old_c = collections.Counter()
                new_c = collections.Counter()
                for tup in old_keys:
                    env = dict(zip(bvars_ordered, tup))
                    old_c[tuple(env[v] for v in hvars)] += 1
                for tup in new_keys:
                    env = dict(zip(bvars_ordered, tup))
                    new_c[tuple(env[v] for v in hvars)] += 1
                stats["instantiations"] += len(old_keys) + len(new_keys)

                rc = self.rule_counts[ri]
                for h in set(old_c) | set(new_c):
                    rc[h] += new_c[h] - old_c[h]
                    if rc[h] == 0:
                        del rc[h]
                    assert rc[h] >= 0, f"negative rule count on {head}"

            # Recompute derived sets of heads in comp from exact rule_counts of all their rules.
            for head in comp:
                hr = [i for i in ridx if self.rules[i][0] == head]
                total = collections.Counter()
                for i in hr:
                    total.update(self.rule_counts[i])
                new_set = {h for h in total if total[h] > 0}
                self.rels[head] = new_set
            stats["rules_touched"] += len(ridx)

        return {d: set(self.rels[d]) for d in self.derived_names}, stats


def naive_count_dred_cycle_demo():
    """Negative control: unguarded per-tuple reference counting on a cyclic recursive rule.

    Rule: reaches(I) :- root_item(I). reaches(J) :- reaches(I), call_edge(I, J).
    Naive DRed variant that forgets derivations through a deleted fact by counting
    one unit per outgoing edge per deleted derived tuple without provenance identity.
    """
    root = {1}
    edges = {(1, 2), (2, 3), (3, 2)}  # 2->3->2 cycle reachable from 1 via 1->2
    # Exact full fixpoint helper
    def exact(r, e):
        out = set(r)
        while True:
            add = {j for i, j in e if i in out} - out
            if not add:
                return out
            out |= add

    # Naive count maintenance: count(derived tuple) = number of supporting derivations
    # counted ONLY along a single spanning derivation tree per tuple (last-derivation pointer),
    # then deleting root edge (1,2) retracts pointers without re-propagating alternative proofs.
    # Build single-parent witness map (parent) from BFS:
    parent = {1: None}
    frontier = [1]
    while frontier:
        cur = frontier.pop(0)
        for i, j in sorted(edges):
            if i == cur and j not in parent:
                parent[j] = i
                frontier.append(j)
    # Now delete edge (1,2): naive retract propagates from node 2 along parent pointers ONLY
    # for nodes whose parent was already retracted (2's parent 1 not in reaches after recompute?):
    # Model naive algorithm that removes reachability when count of *incoming retained edges from live nodes*
    # is miscounted because live set is computed during same sweep with stale live flags:
    live = {1, 2, 3}
    # Naive sweep in one pass (order matters): processes 3 before 2 (reverse topological order):
    to_remove = []
    for node in (3, 2):
        # incoming from currently-live predecessors excluding root removal? Root 1 is still a root item!
        # Delete root_item(1) instead (node 1 retracted from root, no incoming edges):
        pass
    # Cleaner deterministic counterexample: naive DRed that on deleting root_item(1)
    # decrements child count of 2 by 1, and on a positive count keeps node alive even when
    # the only remaining incoming edge comes from node 2 itself via 3 (stale self-support):
    naive_live = {1, 2, 3}
    root_new = set()
    # Standard unguarded DRed derivation-count bug on cycle:
    # At initial state, derivations of reaches(2): from root(1)+edge(1,2), from reaches(3)+edge(3,2) -> count 2.
    # derivations of reaches(3): from reaches(2)+edge(2,3) -> count 1.
    # DRed on deleting root_item(1) retracts derivation via edge(1,2): decrements count(2) by 1 -> 1,
    # sees count(2) > 0, so DOES NOT retract reaches(2); reaches(3) never retracted -> both stay live forever.
    count2 = 2
    count3 = 1
    count2_after = count2 - 1
    naive_live_after = {2, 3} if count2_after > 0 else set()
    exact_after = exact(set(), edges)
    return {
        "scenario": "remove root_item(1) (retracting reaches(1)); retain call_edge (1->2),(2->3),(3->2) so reaches(2) has derivations via I=1 and I=3 in the closed state",
        "initial_counts": {"reaches(2)": count2, "reaches(3)": count3},
        "naive_count_dred_remaining_live": sorted(naive_live_after) if count2_after > 0 else [],
        "exact_fixpoint_live": sorted(exact_after),
        "stale_tuples": sorted(naive_live_after - exact_after),
        "mismatch": naive_live_after != exact_after,
    }


def self_test(steps=100, seed=20261227):
    """Random multi-relation EDB perturbations: exact differential vs evaluate_full parity."""
    import random
    from rules_model import RULES, EDB_NAMES, evaluate_full, load_edb
    rng = random.Random(seed)
    here = __import__("pathlib").Path(__file__).resolve().parent
    edb0 = load_edb(here / "results_static" / "edb_full.txt")
    derived0, _ = evaluate_full(edb0)
    st = DifferentialState(RULES, edb0, derived0)
    pools = {}
    for name in EDB_NAMES:
        rows = sorted(edb0.get(name, set()))
        arity = len(rows[0]) if rows else (1 if name in ("method_mut_self", "root_item", "coverage_gap") else 2)
        sample = [r for r in rows[:40]] + [tuple(rng.randint(1, 25) for _ in range(arity)) for _ in range(20)]
        pools[name] = list({tuple(r) for r in sample})
    edb = {k: set(v) for k, v in edb0.items()}
    ratios = []
    for _ in range(steps):
        for _ in range(rng.randint(1, 3)):
            name = rng.choice(EDB_NAMES)
            t = rng.choice(pools[name])
            if t in edb[name] and rng.random() < 0.6:
                edb[name].discard(t)
            else:
                edb[name].add(t)
        derived_full, full_w = evaluate_full(edb)
        derived_diff, dw = st.update(edb)
        for k in derived_full:
            assert derived_diff[k] == derived_full[k], f"parity mismatch on {k}"
        ratios.append(dw["instantiations"] / max(1, full_w["instantiations"]))
    return {"steps": steps, "seed": seed, "parity_mismatches": 0,
            "mean_instantiation_ratio": sum(ratios) / len(ratios),
            "naive_count_dred_cycle_demo": naive_count_dred_cycle_demo()}


if __name__ == "__main__":
    import json
    out = self_test()
    print(json.dumps(out, indent=2))
