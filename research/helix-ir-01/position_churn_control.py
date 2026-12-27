#!/usr/bin/env python3
"""Control: run the same 9 source edits with physical position-keyed IDs (`id_mode="position"`).

Replays the exact edit sequence from maintenance_experiment.py on a fresh working copy
and reports EDB and derived-tuple churn caused purely by coordinate renumbering.
"""
import json, os, pathlib, shutil, subprocess, sys
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract_lsp_facts import extract_facts, LspClient
from rules_model import evaluate_full
import gen_fixture

RA_BIN = os.environ.get("RA_BIN", "/tmp/cargo/bin/rust-analyzer")


def main():
    work = pathlib.Path("/tmp/helix-pos-work")
    if work.exists():
        shutil.rmtree(work)
    gen_fixture.ensure()
    shutil.copytree(HERE / "fixtures" / "adversarial", work)
    c = LspClient(work, ra_bin=RA_BIN)
    env_ck = dict(os.environ, RUSTUP_HOME="/tmp/rustup", CARGO_HOME="/tmp/cargo",
                  PATH="/tmp/cargo/bin:" + os.environ.get("PATH", ""),
                  CARGO_TARGET_DIR="/tmp/fixture-target", CARGO_PROFILE_DEV_DEBUG="0")

    def edit(rel, old, new):
        p = work / rel
        s = p.read_text()
        assert old in s, f"missing {old[:50]}"
        s2 = s.replace(old, new, 1)
        p.write_text(s2)
        c.change_file(p, s2, version=edit.v)
        edit.v += 1
        time.sleep(0.35) if False else None

    import time
    edit.v = 2
    # Use sleep helper directly
    def apply_step(actions):
        for rel, old, new in actions:
            edit(rel, old, new)
            time.sleep(0.35)

    steps = [
        ("v0 baseline", []),
        ("M1 add alias", [("src/prod.rs", "type LocalPrivate = HashMap<String, u32>;",
            "type LocalPrivate = HashMap<String, u32>;\ntype AddedAlias = std::collections::HashMap<u32, u32>;")]),
        ("M2 remove alias", [("src/prod.rs",
            "type LocalPrivate = HashMap<String, u32>;\ntype AddedAlias = std::collections::HashMap<u32, u32>;",
            "type LocalPrivate = HashMap<String, u32>;")]),
        ("M3 change receiver type", [("src/aliases_a.rs", "pub(crate) type CrateSet = BTreeSet<u64>;",
                         "pub(crate) type CrateSet = crate::widget::Lookalike;")]),
        ("M4 move collection alias into private inline module", [
            ("src/prod.rs", "type LocalPrivate = HashMap<String, u32>;",
             "mod priv_wrap { pub type LocalPrivate = std::collections::HashMap<String, u32>; }\nuse priv_wrap::LocalPrivate;")]),
        ("M5 change method invocation", [("src/prod.rs", "s.clear(); // @M_SWAP", "w.clear(); // @M_SWAP")]),
        ("M6 introduce production execution path", [
            ("src/prod.rs", "// @PROD_PATH_ANCHOR",
             "// @PROD_PATH_ANCHOR\n    let mut extra_prod_set = std::collections::BTreeSet::new();\n    crate::helper_unscoped::target_btree(&mut extra_prod_set);")]),
        ("M7 remove that production execution path", [
            ("src/prod.rs",
             "// @PROD_PATH_ANCHOR\n    let mut extra_prod_set = std::collections::BTreeSet::new();\n    crate::helper_unscoped::target_btree(&mut extra_prod_set);",
             "// @PROD_PATH_ANCHOR")]),
        ("M8 oracle test -> prod", [("src/lib.rs", "#[cfg(test)]\npub mod unit_oracle;", "pub mod unit_oracle;")]),
        ("M9 oracle prod -> test", [("src/lib.rs", "pub mod unit_oracle;", "#[cfg(test)]\npub mod unit_oracle;")]),
    ]
    out = []
    prev_edb, prev_rels = None, None
    for i, (name, acts) in enumerate(steps):
        apply_step(acts)
        assert subprocess.run(["cargo", "check", "-q"], cwd=str(work), env=env_ck, capture_output=True).returncode == 0
        _, edb, _, _ = extract_facts(work, client=c, ra_bin=RA_BIN, id_mode="position")
        rels, _ = evaluate_full(edb)
        if i == 0:
            out.append({"version": 0, "name": name})
        else:
            ea = sum(len(edb.get(k, set()) - prev_edb.get(k, set())) for k in edb)
            er = sum(len(prev_edb.get(k, set()) - edb.get(k, set())) for k in edb)
            out.append({
                "version": i, "name": name, "edb_added": ea, "edb_removed": er,
                "site_prod_coll_sym_diff": len(rels["site_prod_coll"] ^ prev_rels["site_prod_coll"]),
                "site_prod_coll_size": len(rels["site_prod_coll"]),
            })
        prev_edb = {k: set(v) for k, v in edb.items() if isinstance(v, set)}
        prev_rels = rels
    c.close()
    (HERE / "results_maint_position.json").write_text(json.dumps(out, indent=2))
    for r in out[1:]:
        print(f"{r['version']} {r['name'][:42]:42s} edb+={r['edb_added']} edb-={r['edb_removed']} prod_sym_diff={r['site_prod_coll_sym_diff']} prod_sz={r['site_prod_coll_size']}")


if __name__ == "__main__":
    main()
