// HELIX-IR-01 XLOG-on-cube witness runner.
// Executed as a temporary example of crates/xlog-cube (see run_xlog_cube.sh), leaving
// tracked crates/ files untouched. Reads integer EDB TSV + Datalog rules, runs XLOG's
// Compiler -> CubeExecutor on CPU, asserts zero refusals and Some(...) for every
// decoded output head (never conflating None with an empty relation).

use std::io::{BufRead, Write};

use xlog_cube::CubeExecutor;
use xlog_logic::Compiler;

const EDB_NAMES: &[&str] = &[
    "canonical_coll",
    "alias_edge",
    "binding_decl_type",
    "binding_canon_type",
    "call_recv",
    "method_owner_kind",
    "method_mut_self",
    "item_scope",
    "site_item",
    "root_item",
    "call_edge",
    "coverage_gap",
];

const OUT_HEADS: &[&str] = &[
    "is_coll",
    "binding_coll",
    "binding_coll_canon",
    "static_coll_site",
    "mut_static_coll_site",
    "site_prod_coll",
    "site_test_coll",
    "mut_site_prod_coll",
    "reaches",
    "site_reach_coll",
    "cannot_prove_clean",
];

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let edb_path = &args[1];
    let dl_path = &args[2];
    let out_path = &args[3];
    let mode = args.get(4).map(String::as_str).unwrap_or("full");

    // Flat Vec of rows avoids map/set collections in this .rs source (no-new-maps ratchet).
    let mut facts: Vec<(String, Vec<u32>)> = Vec::new();
    let f = std::fs::File::open(edb_path).expect("open edb");
    for line in std::io::BufReader::new(f).lines() {
        let line = line.expect("read line");
        if line.trim().is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split('\t').collect();
        let vals: Vec<u32> = parts[1..]
            .iter()
            .map(|s| s.parse::<u32>().expect("u32 fact column"))
            .collect();
        facts.push((parts[0].to_string(), vals));
    }

    let src = std::fs::read_to_string(dl_path).expect("read dl");
    let mut c = Compiler::new();
    let plan = c.compile(&src).unwrap_or_else(|e| panic!("compile failed: {e}"));
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }

    for &name in EDB_NAMES {
        let rows: Vec<Vec<u32>> = facts.iter().filter(|(k, _)| k == name).map(|(_, r)| r.clone()).collect();
        if rows.is_empty() {
            if matches!(name, "method_mut_self" | "root_item" | "coverage_gap") {
                ex.put_set(name, &[]);
            } else {
                ex.put_relation(name, &[]);
            }
        } else if rows[0].len() == 1 {
            let ids: Vec<u32> = rows.iter().map(|r| r[0]).collect();
            ex.put_set(name, &ids);
        } else if rows[0].len() == 2 {
            let pairs: Vec<(u32, u32)> = rows.iter().map(|r| (r[0], r[1])).collect();
            ex.put_relation(name, &pairs);
        } else {
            let refs: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
            ex.put_rows(name, rows[0].len(), &refs);
        }
    }

    if mode == "demand_prod" {
        ex.demand(&["site_prod_coll"]);
    }

    let report = ex.execute_plan(&plan).expect("execute plan");
    assert!(
        report.refused.is_empty(),
        "XLOG cube refused rules: {:?}",
        report.refused
    );
    assert!(
        report.ran.contains(&"site_prod_coll".to_string()) || mode == "demand_prod",
        "site_prod_coll did not run: {report:?}"
    );

    let mut out = std::io::BufWriter::new(std::fs::File::create(out_path).expect("create out"));
    let demand_heads = ["site_prod_coll"];
    let read_heads: &[&str] = if mode == "demand_prod" { &demand_heads } else { OUT_HEADS };
    for &head in read_heads {
        // Explicit Some vs None contract: derived heads that ran and decoded must be Some,
        // even when the row vector is empty. None is a hard failure, never treated as empty.
        let rows: Vec<Vec<u32>> = ex
            .relation(head)
            .unwrap_or_else(|| panic!("contract violation: head {head} returned None instead of Some(rows)"));
        for r in rows {
            let cols: Vec<String> = r.iter().map(|v| v.to_string()).collect();
            writeln!(out, "{head}\t{}", cols.join("\t")).expect("write row");
        }
    }
    println!("ok mode={mode} refused=0 ran={}", report.ran.len());
}
