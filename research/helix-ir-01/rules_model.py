#!/usr/bin/env python3
"""Reference Datalog rule model for HELIX-IR-01 (shared by XLOG witness and maintenance study).

All rules are positive, function-free, stratifiable, and mirror `xlog_rules.dl` 1:1.
The model evaluator computes set fixpoints (matching XLOG's set semantics on input
relations: `put_rows` / `put_set` deduplicate rows) and counts rule instantiations
so work comparisons are deterministic operation counts, not machine timing.
"""

# Rules as tuples: (head_name, [head_var_positions... as symbolic vars], [(atom_name, [args...]), ...])
# Variables are strings; integer literals in body patterns are ints.
RULES = [
    # Transitive collection type identity over resolved alias edges.
    ("is_coll", ["T", "K"], [("canonical_coll", ["T", "K"])]),
    ("is_coll", ["T", "K"], [("alias_edge", ["T", "U"]), ("is_coll", ["U", "K"])]),

    # Binding-level collection identity from written type annotation (alias-chain resolved).
    ("binding_coll", ["B", "K"], [("binding_decl_type", ["B", "T"]), ("is_coll", ["T", "K"])]),
    # Cross-check arm: binding identity from rustc canonical typeDefinition.
    ("binding_coll_canon", ["B", "K"], [("binding_canon_type", ["B", "T"]), ("is_coll", ["T", "K"])]),

    # Method-only collection call: typed receiver binding AND resolved method owner kind equal.
    ("static_coll_site", ["S", "K"], [
        ("call_recv", ["S", "B"]), ("binding_coll", ["B", "K"]), ("method_owner_kind", ["S", "K"])
    ]),
    ("mut_static_coll_site", ["S", "K"], [
        ("static_coll_site", ["S", "K"]), ("method_mut_self", ["S"])
    ]),

    # Scope relations from compiler/target + attribute scope facts.
    ("prod_scope_item", ["I"], [("item_scope", ["I", 0])]),
    ("test_scope_item", ["I"], [("item_scope", ["I", 1])]),
    ("test_scope_item", ["I"], [("item_scope", ["I", 2])]),

    # Syntactic item scope classification of collection call sites.
    ("site_prod_coll", ["S", "K"], [
        ("static_coll_site", ["S", "K"]), ("site_item", ["S", "I"]), ("prod_scope_item", ["I"])
    ]),
    ("site_test_coll", ["S", "K"], [
        ("static_coll_site", ["S", "K"]), ("site_item", ["S", "I"]), ("test_scope_item", ["I"])
    ]),
    ("mut_site_prod_coll", ["S", "K"], [
        ("mut_static_coll_site", ["S", "K"]), ("site_item", ["S", "I"]), ("prod_scope_item", ["I"])
    ]),

    # Static production call-path reachability from root_item (distinct from item_scope).
    ("reaches", ["I"], [("root_item", ["I"])]),
    ("reaches", ["J"], [("reaches", ["I"]), ("call_edge", ["I", "J"])]),
    ("site_reach_coll", ["S", "K"], [
        ("static_coll_site", ["S", "K"]), ("site_item", ["S", "I"]), ("reaches", ["I"])
    ]),

    # Explicit missing-fact guard: absence of evidence is never reported as clean.
    ("cannot_prove_clean", ["G"], [("coverage_gap", ["G"])]),
]

EDB_NAMES = [
    "canonical_coll", "alias_edge", "binding_decl_type", "binding_canon_type",
    "call_recv", "method_owner_kind", "method_mut_self", "item_scope", "site_item",
    "root_item", "call_edge", "coverage_gap",
]

DERIVED_NAMES = sorted({r[0] for r in RULES})


def evaluate_full(edb, rules=RULES, demanded=None):
    """Semi-naive fixpoint over all rules (or only rules in `demanded` cone computed outside).

    Returns (derived_dict_set, stats) where stats['instantiations'] counts every rule
    body assignment that produced a head candidate and stats['iterations'] counts passes.
    """
    rels = {name: set(t) for name, t in edb.items() if isinstance(t, set) or isinstance(t, list)}
    for d in DERIVED_NAMES:
        rels.setdefault(d, set())
    out_heads = demanded if demanded is not None else None
    active_rules = [r for r in rules if out_heads is None or r[0] in out_heads]
    total_inst = 0
    rows_scanned = 0
    iterations = 0
    while True:
        iterations += 1
        new_facts = {d: set() for d in DERIVED_NAMES}
        for head, hvars, body in active_rules:
            matches = [{}]
            for atom, avars in body:
                next_matches = []
                table = rels.get(atom, ())
                for partial in matches:
                    for row in table:
                        rows_scanned += 1
                        env = dict(partial)
                        ok = True
                        for av, val in zip(avars, row):
                            if isinstance(av, int):
                                if val != av:
                                    ok = False
                                    break
                            elif av in env:
                                if env[av] != val:
                                    ok = False
                                    break
                            else:
                                env[av] = val
                        if ok:
                            next_matches.append(env)
                matches = next_matches
            total_inst += len(matches)
            for env in matches:
                key = tuple(env[v] for v in hvars)
                new_facts[head].add(key)
        changed = False
        for d in DERIVED_NAMES:
            if new_facts[d] - rels[d]:
                rels[d] |= new_facts[d]
                changed = True
        if not changed:
            break
    return {d: rels[d] for d in DERIVED_NAMES}, {"instantiations": total_inst, "iterations": iterations, "rows_scanned": rows_scanned}


def demand_cone(demanded_heads, rules=RULES):
    """Backward predicate-dependency cone of demanded output heads (exact for positive rules)."""
    wanted = set(demanded_heads)
    changed = True
    while changed:
        changed = False
        for head, _, body in rules:
            if head in wanted:
                for atom, _ in body:
                    if atom not in wanted:
                        wanted.add(atom)
                        changed = True
    return {r[0] for r in rules if r[0] in wanted}


def load_edb(path):
    edb = {n: set() for n in EDB_NAMES}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        rel = parts[0]
        tup = tuple(int(x) for x in parts[1:])
        edb.setdefault(rel, set()).add(tup)
    return edb
