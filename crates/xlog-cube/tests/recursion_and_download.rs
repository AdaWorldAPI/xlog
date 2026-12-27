//! Causality of recursive support and exact download rows from the flat `Rows`
//! arena. Expected values come from an independent `Vec` fixpoint oracle or
//! written-out tuples; no ordered-map/set containers are used in this file.

use xlog_cube::{CubeExecutor, Report};
use xlog_logic::Compiler;

fn exec(src: &str, seed: &[(u32, u32)], demand: &[&str]) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    if !seed.is_empty() {
        ex.put_relation("a", seed);
    }
    ex.demand(demand);
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

fn sorted(mut rows: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn got(ex: &CubeExecutor, name: &str) -> Vec<Vec<u32>> {
    sorted(
        ex.relation(name)
            .unwrap_or_else(|| panic!("demanded head {name} must decode to Some")),
    )
}

/// FAILS IF: a mutually recursive SCC with no external support invents rows.
#[test]
fn a_pure_cycle_without_external_support_derives_nothing() {
    let src = r#"
        pred a(u32, u32). pred b(u32, u32).
        a(X, Y) :- b(X, Y).
        b(X, Y) :- a(X, Y).
    "#;
    let (ex, r) = exec(src, &[], &["a", "b"]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert_eq!(
        r.rounds, 0,
        "no new-row round is causally supported without a seed"
    );
    assert_eq!(got(&ex, "a"), Vec::<Vec<u32>>::new());
    assert_eq!(got(&ex, "b"), Vec::<Vec<u32>>::new());
}

/// FAILS IF: an external seed on one member fails to propagate causally around
/// the mutual cycle to both members, or leaves `None` where `Some(rows)` is due.
#[test]
fn an_external_seed_supports_both_sides_of_a_cycle() {
    let src = r#"
        pred a(u32, u32). pred b(u32, u32).
        a(X, Y) :- b(X, Y).
        b(X, Y) :- a(X, Y).
    "#;
    let (ex, r) = exec(src, &[(7, 9)], &["a", "b"]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert_eq!(got(&ex, "a"), vec![vec![7, 9]]);
    assert_eq!(got(&ex, "b"), vec![vec![7, 9]]);
}

/// FAILS IF: reachability crosses into a disconnected closed component, or
/// two paths deriving the same tuple produce duplicate downloaded rows.
#[test]
fn download_rows_match_an_independent_vec_reachability_oracle() {
    let src = r#"
        pred s(u32, u32). pred e(u32, u32).
        a(X, Y) :- s(X, Y).
        a(X, Z) :- a(X, Y), e(Y, Z).
    "#;
    // Disconnected component {8,9} has its own closed cycle in `e` but no seed.
    let e: Vec<(u32, u32)> = vec![
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 4),
        (3, 4),
        (4, 5),
        (8, 9),
        (9, 8),
    ];
    let seed = vec![(1, 1)];

    // Independent Vec-only fixpoint over pairs (position-free reference).
    let mut pairs: Vec<(u32, u32)> = seed.clone();
    loop {
        let before = pairs.len();
        let snapshot = pairs.clone();
        for &(x, y) in &snapshot {
            for &(ey, z) in &e {
                if ey == y && !pairs.contains(&(x, z)) {
                    pairs.push((x, z));
                }
            }
        }
        if pairs.len() == before {
            break;
        }
    }
    let want = sorted(pairs.into_iter().map(|(x, y)| vec![x, y]).collect());

    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("s", &seed);
    ex.put_relation("e", &e);
    ex.demand(&["a"]);
    let r = ex.execute_plan(&plan).expect("plan");
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert_eq!(got(&ex, "a"), want);
    assert!(!got(&ex, "a").iter().any(|row| row[1] == 8 || row[1] == 9));
}

/// FAILS IF: host `put_rows` wide download or `Rows` batch merging changes the
/// documented host-surface row set (each tuple once, in deterministic order).
#[test]
fn wide_download_rows_are_exact_and_deterministic() {
    let src = r#"
        pred w(u32, u32, u32).
        h(X, Y, Z) :- w(X, Y, Z).
    "#;
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    let r1 = [1u32, 10, 100];
    let r2 = [2, 10, 200];
    let r3 = [3, 20, 300];
    // Repeated row in the host input: documented contract counts it once.
    ex.put_rows("w", 3, &[&r1, &r2, &r1, &r3, &r2]);
    ex.demand(&["h"]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(
        got(&ex, "h"),
        vec![vec![1, 10, 100], vec![2, 10, 200], vec![3, 20, 300]]
    );
}
