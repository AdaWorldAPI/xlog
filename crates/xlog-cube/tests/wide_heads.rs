//! Heads wider than two, held as cube n-ary relations.
//!
//! A recursive SCC through a three-column head (`tri`, `echo`) used to be
//! refused, because each round re-adds its members to the cube and the cube
//! held only binary relations. The heads are now cube n-ary relations: `k`
//! coordinate lanes at one row ordinal, read back by scan. The oracle is a
//! naive evaluation over the input pairs, independent of the cube.

use std::collections::BTreeSet;
use xlog_cube::CubeExecutor;
use xlog_logic::Compiler;

fn run(src: &str, pairs: &[(&str, &[(u32, u32)])]) -> (CubeExecutor, xlog_cube::Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

fn rows(ex: &CubeExecutor, name: &str) -> BTreeSet<Vec<u32>> {
    ex.relation(name).unwrap_or_default().into_iter().collect()
}

const STABLE_TRIANGLE_RECURSIVE: &str = r#"
    pred e1(u32, u32).
    pred e2(u32, u32).
    pred e3(u32, u32).
    pred tri(u32, u32, u32).
    pred echo(u32, u32, u32).
    tri(X, Y, Z) :- e1(X, Y), e2(Y, Z), e3(X, Z).
    echo(X, Y, Z) :- tri(X, Y, Z).
    tri(X, Y, Z) :- echo(X, Y, Z).
"#;

/// The triangles over three edge relations, by brute force.
fn triangles(e1: &[(u32, u32)], e2: &[(u32, u32)], e3: &[(u32, u32)]) -> BTreeSet<Vec<u32>> {
    let mut out = BTreeSet::new();
    for &(x, y) in e1 {
        for &(y2, z) in e2 {
            if y2 == y && e3.contains(&(x, z)) {
                out.insert(vec![x, y, z]);
            }
        }
    }
    out
}

/// FAILS IF: a recursive SCC through a three-column head is refused, or its
/// heads differ from the naive triangles.
#[test]
fn a_recursive_scc_through_a_three_column_head_runs_on_the_cube() {
    let e1: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3), (5, 6), (6, 7)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (6, 7), (7, 8)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 4), (5, 7), (6, 9)];
    let want = triangles(e1, e2, e3);
    assert!(want.len() >= 3, "the fixture has triangles: {want:?}");
    let (ex, report) = run(
        STABLE_TRIANGLE_RECURSIVE,
        &[("e1", e1), ("e2", e2), ("e3", e3)],
    );
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(rows(&ex, "tri"), want);
    assert_eq!(rows(&ex, "echo"), want);
}

/// FAILS IF: an SCC whose three-column heads have no rows is refused or
/// derives a row. Twin of the test above: no triangle exists.
#[test]
fn a_three_column_head_with_no_triangle_stays_empty() {
    let e1: &[(u32, u32)] = &[(1, 2), (5, 6)];
    let e2: &[(u32, u32)] = &[(2, 3), (6, 7)];
    let e3: &[(u32, u32)] = &[(1, 4), (5, 8)];
    assert!(triangles(e1, e2, e3).is_empty());
    let (ex, report) = run(
        STABLE_TRIANGLE_RECURSIVE,
        &[("e1", e1), ("e2", e2), ("e3", e3)],
    );
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(rows(&ex, "tri").is_empty());
    assert!(rows(&ex, "echo").is_empty());
}

/// FAILS IF: a filter on the third column of a three-column head is refused
/// or reads another column.
#[test]
fn a_filter_on_the_third_column_of_a_wide_head_reads_that_column() {
    let src = r#"
        pred e1(u32, u32).
        pred e2(u32, u32).
        pred e3(u32, u32).
        pred tri(u32, u32, u32).
        pred tri4(u32, u32).
        tri(X, Y, Z) :- e1(X, Y), e2(Y, Z), e3(X, Z).
        tri4(X, Y) :- tri(X, Y, 4).
    "#;
    let e1: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3), (5, 6)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (6, 7)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 4), (5, 7)];
    let tri = triangles(e1, e2, e3);
    let want: BTreeSet<Vec<u32>> = tri
        .iter()
        .filter(|r| r[2] == 4)
        .map(|r| vec![r[0], r[1]])
        .collect();
    assert!(!want.is_empty() && want.len() < tri.len(), "{tri:?}");
    let (ex, report) = run(src, &[("e1", e1), ("e2", e2), ("e3", e3)]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(rows(&ex, "tri4"), want);
}

/// FAILS IF: a rule reading every column of a recursive three-column head in
/// another order is refused, or reads a column other than the one it names.
#[test]
fn a_reordered_projection_of_a_recursive_wide_head_reads_every_column() {
    let src = format!(
        "{STABLE_TRIANGLE_RECURSIVE}
        pred rot(u32, u32, u32).
        rot(Z, X, Y) :- echo(X, Y, Z).
    "
    );
    let e1: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3), (5, 6), (6, 7)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (6, 7), (7, 8)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 4), (5, 7), (6, 9)];
    let want: BTreeSet<Vec<u32>> = triangles(e1, e2, e3)
        .into_iter()
        .map(|r| vec![r[2], r[0], r[1]])
        .collect();
    assert!(want.len() >= 3);
    let (ex, report) = run(&src, &[("e1", e1), ("e2", e2), ("e3", e3)]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(rows(&ex, "rot"), want);
}

/// FAILS IF: a non-recursive copy of a recursive three-column head, and a
/// rule reading that copy, are refused, fail the plan, or differ from the
/// naive triangles.
#[test]
fn a_copy_of_a_recursive_wide_head_is_read_by_a_later_rule() {
    let src = format!(
        "{STABLE_TRIANGLE_RECURSIVE}
        pred copy(u32, u32, u32).
        pred out(u32, u32, u32).
        copy(X, Y, Z) :- echo(X, Y, Z).
        out(Z, Y, X) :- copy(X, Y, Z).
        pred pair(u32, u32).
        pair(X, Z) :- copy(X, Y, Z).
    "
    );
    let e1: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3), (5, 6), (6, 7)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (6, 7), (7, 8)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 4), (5, 7), (6, 9)];
    let tri = triangles(e1, e2, e3);
    let want: BTreeSet<Vec<u32>> = tri.iter().map(|r| vec![r[2], r[1], r[0]]).collect();
    let (ex, report) = run(&src, &[("e1", e1), ("e2", e2), ("e3", e3)]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(rows(&ex, "copy"), tri);
    assert_eq!(rows(&ex, "out"), want);
    // Two columns of a wide head that has no recipes read its rows too.
    let pair: BTreeSet<Vec<u32>> = tri.iter().map(|r| vec![r[0], r[2]]).collect();
    assert_eq!(rows(&ex, "pair"), pair);
}

/// FAILS IF: a join naming a three-column head fails the whole plan instead
/// of refusing that rule. A recipe leaf is a two-column cube relation, so the
/// rule is refused by name and every other head still runs.
#[test]
fn a_join_over_a_wide_head_is_refused_not_a_plan_error() {
    let src = format!(
        "{STABLE_TRIANGLE_RECURSIVE}
        pred j(u32, u32).
        j(X, W) :- echo(X, Y, Z), e1(Z, W), e2(W, X).
    "
    );
    let e1: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3), (5, 6), (6, 7)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4), (2, 4), (6, 7), (7, 8)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 4), (5, 7), (6, 9)];
    let (ex, report) = run(&src, &[("e1", e1), ("e2", e2), ("e3", e3)]);
    assert_eq!(
        report.refused,
        vec![(
            "j".to_string(),
            "a body atom wider than two columns is not a recipe leaf".to_string()
        )]
    );
    assert_eq!(rows(&ex, "tri"), triangles(e1, e2, e3));
}
