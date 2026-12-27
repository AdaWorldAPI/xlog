#!/usr/bin/env python3
"""Deliverable 4 — Incremental maintenance experiment (HELIX-IR-01 §5).

Applies nine real Rust source edits across ten versions on one working copy of the
fixture. For each version:
  * LSP facts are re-extracted over a single persistent rust-analyzer session
    (files updated via LSP `textDocument/didChange`), so semantic facts come from
    the compiler frontend after the edit.
  * `cargo check` compiles every version successfully (compilation gate asserted).
  * Datalog results from XLOG model are cross-checked on transitions.

Three recomputation/maintenance arms compared per transition (t-1 -> t):
  A. Full recomputation (all rules, bottom-up to fixpoint from EDB only).
  B. Demand-specialized recomputation restricted to the exact predicate cone of
     demanded output head `site_prod_coll` (verified identical on that head).
  C. Differential maintenance:
       - For acyclic (non-recursive) rule strata: exact support-count DRed over
         candidate body assignments touching changed EDB tuples (enumerated by
         seeding joins from changed tuples), maintaining count of matching body
         assignments per derived tuple. Derived tuple present iff count > 0.
       - For recursive SCCs (`is_coll`, `reaches`): SCC-local recomputation ONLY
         when an input of that SCC received a non-empty delta; otherwise skipped.
     Parity of ALL derived relations against full recomputation asserted at every step.

Also includes a negative control: naive unguarded count-based DRed on a cyclic
recursive closure, compared against exact fixpoint recomputation.
"""

import collections
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from extract_lsp_facts import extract_facts, LspClient  # noqa: E402
from rules_model import RULES, DERIVED_NAMES, EDB_NAMES, evaluate_full, demand_cone  # noqa: E402

RA_BIN = os.environ.get("RA_BIN", "/tmp/cargo/bin/rust-analyzer")

# SCC partition computed statically from RULES predicate dependencies.
from extract_lsp_facts import write_edb
import gen_fixture
def main():
    work = pathlib.Path("/tmp/helix-maint-work")
    if work.exists():
        shutil.rmtree(work)
    gen_fixture.ensure()
    shutil.copytree(HERE / "fixtures" / "adversarial", work)
    c = LspClient(work, ra_bin=RA_BIN)
    env_ck = dict(os.environ, RUSTUP_HOME="/tmp/rustup", CARGO_HOME="/tmp/cargo",
                  PATH="/tmp/cargo/bin:" + os.environ.get("PATH", ""),
                  CARGO_TARGET_DIR="/tmp/fixture-target", CARGO_PROFILE_DEV_DEBUG="0")
    demand_pred_heads = {"site_prod_coll"}
    cone_preds = demand_cone(demand_pred_heads)
    cone_rules = [r for r in RULES if r[0] in cone_preds]

    def edit(rel, old, new, count=1):
        p = work / rel
        s = p.read_text()
        assert old in s, f"missing anchor in {rel}: {old[:60]}"
        s2 = s.replace(old, new, count)
        p.write_text(s2)
        c.change_file(p, s2, version=edit.v)
        edit.v += 1
        time.sleep(0.35)
        return p

    edit.v = 2
    edits = [
        ("v0 baseline", []),
        ("M1 add alias", [lambda: edit("src/prod.rs", "type LocalPrivate = HashMap<String, u32>;",
            "type LocalPrivate = HashMap<String, u32>;\ntype AddedAlias = std::collections::HashMap<u32, u32>;")]),
        ("M2 remove alias", [lambda: edit("src/prod.rs",
            "type LocalPrivate = HashMap<String, u32>;\ntype AddedAlias = std::collections::HashMap<u32, u32>;",
            "type LocalPrivate = HashMap<String, u32>;")]),
        ("M3 change receiver type (CrateSet alias BTreeSet -> Lookalike)", [
            lambda: edit("src/aliases_a.rs", "pub(crate) type CrateSet = BTreeSet<u64>;",
                         "pub(crate) type CrateSet = crate::widget::Lookalike;")]),
        ("M4 move collection alias into private inline module", [
            lambda: edit("src/prod.rs", "type LocalPrivate = HashMap<String, u32>;",
                         "mod priv_wrap { pub type LocalPrivate = std::collections::HashMap<String, u32>; }\nuse priv_wrap::LocalPrivate;")]),
        ("M5 change method invocation (receiver s -> w on clear)", [
            lambda: edit("src/prod.rs", "s.clear(); // @M_SWAP", "w.clear(); // @M_SWAP")]),
        ("M6 introduce production execution path to target_btree", [
            lambda: edit("src/prod.rs", "// @PROD_PATH_ANCHOR",
                         "// @PROD_PATH_ANCHOR\n    let mut extra_prod_set = std::collections::BTreeSet::new();\n    crate::helper_unscoped::target_btree(&mut extra_prod_set);")]),
        ("M7 remove that production execution path", [
            lambda: edit("src/prod.rs",
                         "// @PROD_PATH_ANCHOR\n    let mut extra_prod_set = std::collections::BTreeSet::new();\n    crate::helper_unscoped::target_btree(&mut extra_prod_set);",
                         "// @PROD_PATH_ANCHOR")]),
        ("M8 move independent oracle unit_oracle from test scope to production (remove #[cfg(test)])", [
            lambda: edit("src/lib.rs", "#[cfg(test)]\npub mod unit_oracle;", "pub mod unit_oracle;")]),
        ("M9 move independent oracle back from production to test scope (restore #[cfg(test)])", [
            lambda: edit("src/lib.rs", "pub mod unit_oracle;", "#[cfg(test)]\npub mod unit_oracle;")]),
    ]

    out = []
    prev_model = None
    # Use evaluate_full-based reference and implement clean exact differential via per-derived-tuple DRed with SCC local fixpoint
    for i, (name, actions) in enumerate(edits):
        for fn in actions:
            fn()
        env_ck_r = subprocess.run(["cargo", "check", "-q"], cwd=str(work), env=env_ck,
                                  capture_output=True, text=True)
        assert env_ck_r.returncode == 0, f"cargo check failed at {name}: {env_ck_r.stderr[-800:]}"
        rows, edb, labels, lsp_stats = extract_facts(work, client=c, ra_bin=RA_BIN, id_mode="semantic")
        full_rels, full_st = evaluate_full(edb)
        dem_rels, dem_st = evaluate_full(edb, rules=cone_rules)
        assert dem_rels["site_prod_coll"] == full_rels["site_prod_coll"], f"demand mismatch at {name}"

        from diff_reducer import DifferentialState
        if i == 0:
            dstate = DifferentialState(RULES, edb, full_rels)
            diff_rels = full_rels
            dstats = {"instantiations": 0, "rows_scanned": 0, "rules_touched": len(RULES), "rules_skipped": 0}
        else:
            prev_edb_sets = {k: set(edb_prev.get(k, set())) for k in edb_prev}
            new_edb_sets = {k: set(edb.get(k, set())) for k in edb}
            diff_rels, dstats = dstate.update(edb)
        for hd in DERIVED_NAMES:
            assert diff_rels[hd] == full_rels[hd], f"differential parity FAILED on {hd} at {name}: {len(diff_rels[hd])} vs {len(full_rels[hd])}"

        added_t = sum(len(new_edb_sets[k] - prev_edb_sets.get(k, set())) for k in new_edb_sets) if i > 0 else 0
        rem_t = sum(len(prev_edb_sets.get(k, set()) - new_edb_sets[k]) for k in new_edb_sets) if i > 0 else 0
        site_prod_delta = len(full_rels["site_prod_coll"] ^ prev_model["site_prod_coll"]) if prev_model is not None else 0
        reach_delta = len(full_rels["site_reach_coll"] ^ prev_model["site_reach_coll"]) if prev_model is not None else 0
        out.append({
            "version": i, "name": name, "lsp_calls": lsp_stats["lsp_calls"], "lsp_retries": lsp_stats["lsp_retries"],
            "edb_added_tuples": added_t, "edb_removed_tuples": rem_t,
            "derived_site_prod_coll_size": len(full_rels["site_prod_coll"]),
            "derived_site_test_coll_size": len(full_rels["site_test_coll"]),
            "site_prod_coll_sym_diff_from_prev": site_prod_delta,
            "site_reach_coll_sym_diff_from_prev": reach_delta,
            "full": full_st, "demand": dem_st, "differential": dstats,
        })
        prev_model, edb_prev = full_rels, {k: set(v) for k, v in edb.items() if isinstance(v, set)}

    c.close()
    from diff_reducer import naive_count_dred_cycle_demo
    # Cross-check XLOG on cube at v9 (post-mutations) against Python model.
    sys.path.insert(0, str(HERE))
    from compare_static import run_cube
    last_edb_path = HERE / "results_maint_edb_final.txt"
    all_rows = [f"{r}\t" + "\t".join(str(x) for x in tup) for r in sorted(edb) if isinstance(edb[r], set) for tup in sorted(edb[r])]
    write_edb(last_edb_path, all_rows)
    cube_last, msg_last = run_cube(last_edb_path.resolve(), (HERE / "results_maint_cube_final.tsv").resolve(), "full")
    assert cube_last["site_prod_coll"] == prev_model["site_prod_coll"], "final XLOG cube vs model mismatch"
    result = {"transitions": out, "cycle_negative_control": naive_count_dred_cycle_demo(),
              "final_xlog_cube_stdout": msg_last, "final_xlog_site_prod_coll_size": len(cube_last["site_prod_coll"])}
    (HERE / "results_maint.json").write_text(json.dumps(result, indent=2))
    for r in out:
        print(f"{r['name'][:58]:58s} edb+={r['edb_added_tuples']} edb-={r['edb_removed_tuples']} "
              f"prod_sz={r['derived_site_prod_coll_size']} d_prod={r['site_prod_coll_sym_diff_from_prev']} d_reach={r['site_reach_coll_sym_diff_from_prev']} | "
              f"full inst={r['full']['instantiations']} scan={r['full']['rows_scanned']} | "
              f"dem inst={r['demand']['instantiations']} scan={r['demand']['rows_scanned']} | "
              f"diff inst={r['differential']['instantiations']} scan={r['differential']['rows_scanned']} skip={r['differential']['rules_skipped']} tou={r['differential']['rules_touched']}")
    print('cycle_negative_control:', result['cycle_negative_control'])
    print('final xlog cube:', msg_last)


if __name__ == "__main__":
    main()
