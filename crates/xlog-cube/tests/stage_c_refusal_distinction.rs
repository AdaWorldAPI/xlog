//! Optimized-plan refusal (a continuation declines and the fallback answers)
//! is NOT a query refusal (a rule is refused on the typed `Report::refused`
//! channel). No map or set containers are used in this file.

use xlog_cube::CubeExecutor;
use xlog_logic::Compiler;

fn run(
    src: &str,
    binary_seeds: &[(&str, &[(u32, u32)])],
    demand: &[&str],
) -> (CubeExecutor, xlog_cube::Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (name, rows) in binary_seeds {
        ex.put_relation(name, rows);
    }
    ex.demand(demand);
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

fn sorted_rows(ex: &CubeExecutor, name: &str) -> Vec<Vec<u32>> {
    let mut rows = ex.relation(name).unwrap_or_default();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// FAILS IF: a recursive SCC that `continuation` declines reports a query
/// refusal or fails to produce the exact fallback fixpoint.
#[test]
fn declined_continuation_falls_back_without_query_refusal() {
    // Two unary members mutually recurse: `continuation` handles only binary
    // projection shapes here, while the fallback (`recursive_scc` unary plane
    // path, or set routing) must answer exactly.
    let src = r#"
        pred e(u32, u32). pred u(u32). pred v(u32).
        u(X) :- e(X, Y).
        v(X) :- u(X).
        u(X) :- v(X).
    "#;
    let e: Vec<(u32, u32)> = (0..79).map(|i| (i, i + 1)).collect();
    let (ex, report) = run(src, &[("e", &e)], &["u", "v"]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.continued.is_empty(), "{:?}", report.continued);
    let expected: Vec<Vec<u32>> = (0..79).map(|i| vec![i]).collect();
    assert_eq!(sorted_rows(&ex, "u"), expected);
    assert_eq!(sorted_rows(&ex, "v"), expected);
}

/// FAILS IF: an admitted binary SCC leaves the continuation path, or pays a
/// query refusal despite staying in presence between rounds.
#[test]
fn admitted_binary_scc_is_continued_with_no_refusals() {
    let src = r#"
        pred e(u32, u32). pred r(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
    "#;
    let e: Vec<(u32, u32)> = (0..11).map(|i| (i, i + 1)).collect();
    let (ex, report) = run(src, &[("e", &e)], &["r"]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(report.continued, vec!["r".to_string()]);
    assert_eq!(report.rounds, 11);
    assert_eq!(sorted_rows(&ex, "r").len(), 66);
}

/// FAILS IF: an unsupported wide self-join inside a recursive SCC silently
/// produces a partial answer instead of a non-empty typed refusal entry.
#[test]
fn wide_self_join_scc_is_a_typed_rule_refusal_not_silent_partial() {
    let src = r#"
        pred e(u32, u32). pred t(u32, u32, u32). pred w(u32, u32, u32).
        w(X, Y, Z) :- t(X, Y, Z).
        w(X, Y, Z2) :- w(X, Y, Z1), e(Z1, Z2).
    "#;
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("e", &[(0, 1), (1, 2)]);
    let t_rows: Vec<[u32; 3]> = (0..8).map(|i| [i, i % 3, i * 2]).collect();
    let t_refs: Vec<&[u32]> = t_rows.iter().map(|r| &r[..]).collect();
    ex.put_rows("t", 3, &t_refs);
    ex.demand(&["w"]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(
        !report.refused.is_empty(),
        "expected typed refusal, got {:?}",
        report
    );
    assert!(report
        .refused
        .iter()
        .any(|(head, why)| head == "w" && why.contains("wide member")));
}
