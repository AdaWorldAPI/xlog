//! Recursive SCCs whose state stays presence between rounds.
//!
//! The oracle is a naive evaluation over the input pairs, independent of the
//! cube. The second reference is the row-based semi-naive loop, taken for
//! the same program when an (empty) relation is put for the binary member,
//! which sends the SCC there.

use std::collections::BTreeSet;
use xlog_cube::{CubeExecutor, Report};
use xlog_logic::Compiler;

fn run(src: &str, pairs: &[(&str, &[(u32, u32)])]) -> (CubeExecutor, Report) {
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

const LINEAR_REC_TRIANGLE: &str = r#"
    pred e1_seed(u32, u32).
    pred e1(u32, u32).
    pred e2(u32, u32).
    pred e3(u32, u32).
    pred tri(u32, u32, u32).
    e1(X, Y) :- e1_seed(X, Y).
    e1(X, Y) :- tri(X, Z, Y).
    tri(X, Y, Z) :- e1(X, Y), e2(Y, Z), e3(X, Z).
"#;

/// The naive fixpoint of `LINEAR_REC_TRIANGLE`: `(e1, tri)`.
fn naive(
    seed: &[(u32, u32)],
    e2: &[(u32, u32)],
    e3: &[(u32, u32)],
) -> (BTreeSet<Vec<u32>>, BTreeSet<Vec<u32>>) {
    let mut e1: BTreeSet<(u32, u32)> = seed.iter().copied().collect();
    let mut tri: BTreeSet<Vec<u32>> = BTreeSet::new();
    loop {
        let mut grew = false;
        for &(x, y) in e1.clone().iter() {
            for &(y2, z) in e2 {
                if y2 == y && e3.contains(&(x, z)) {
                    grew |= tri.insert(vec![x, y, z]);
                    grew |= e1.insert((x, z));
                }
            }
        }
        if !grew {
            return (e1.into_iter().map(|(a, b)| vec![a, b]).collect(), tri);
        }
    }
}

/// A chain of `n` triangle steps from `(0, 1)`: seed `(0, 1)`, `e2(i, i+1)`,
/// `e3(0, i+1)`. Each round extends `e1` by one pair, so the SCC runs `n`
/// rounds that derive something.
type Pairs = Vec<(u32, u32)>;

fn chain(n: u32) -> (Pairs, Pairs, Pairs) {
    let seed = vec![(0, 1)];
    let e2 = (1..=n).map(|i| (i, i + 1)).collect();
    let e3 = (1..=n).map(|i| (0, i + 1)).collect();
    (seed, e2, e3)
}

/// FAILS IF: the continuation is not taken for `LINEAR_REC_TRIANGLE`, or its
/// `e1` / `tri` differ from the naive fixpoint or the row-based loop.
#[test]
fn the_linear_recursive_triangle_continues_in_presence() {
    let seed: &[(u32, u32)] = &[(1, 2)];
    let e2: &[(u32, u32)] = &[(2, 3), (3, 4)];
    let e3: &[(u32, u32)] = &[(1, 3), (1, 4)];
    let (ex, report) = run(
        LINEAR_REC_TRIANGLE,
        &[("e1_seed", seed), ("e2", e2), ("e3", e3)],
    );
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(report.continued, vec!["e1".to_string()]);
    let (want_e1, want_tri) = naive(seed, e2, e3);
    assert_eq!(want_tri.len(), 2, "the fixture recurses");
    assert_eq!(rows(&ex, "e1"), want_e1);
    assert_eq!(rows(&ex, "tri"), want_tri);

    let none: &[(u32, u32)] = &[];
    let (old, old_report) = run(
        LINEAR_REC_TRIANGLE,
        &[("e1_seed", seed), ("e2", e2), ("e3", e3), ("e1", none)],
    );
    assert!(
        old_report.continued.is_empty(),
        "a put member takes the row loop"
    );
    assert_eq!(rows(&old, "e1"), want_e1);
    assert_eq!(rows(&old, "tri"), want_tri);
}

/// FAILS IF: on random inputs the continuation disagrees with the naive
/// fixpoint, for either member.
#[test]
fn the_continuation_agrees_with_the_naive_fixpoint_on_random_inputs() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u32| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % u64::from(n)) as u32
    };
    let mut recursed = 0;
    for _ in 0..30 {
        let n = 4 + next(20);
        let seed: Vec<(u32, u32)> = (0..1 + next(3)).map(|_| (next(n), next(n))).collect();
        let e2: Vec<(u32, u32)> = (0..2 * n).map(|_| (next(n), next(n))).collect();
        let e3: Vec<(u32, u32)> = (0..n * n / 2).map(|_| (next(n), next(n))).collect();
        let (ex, report) = run(
            LINEAR_REC_TRIANGLE,
            &[("e1_seed", &seed), ("e2", &e2), ("e3", &e3)],
        );
        assert_eq!(report.continued, vec!["e1".to_string()]);
        let (want_e1, want_tri) = naive(&seed, &e2, &e3);
        assert_eq!(rows(&ex, "e1"), want_e1);
        assert_eq!(rows(&ex, "tri"), want_tri);
        recursed += usize::from(report.rounds > 2);
    }
    assert!(recursed > 5, "the fixtures recurse: {recursed}");
}

/// FAILS IF: a round adds a relation to the cube, or the number of relations
/// added depends on how many rounds ran. The row loop adds the delta and the
/// full relation of every member each round; this path adds the seed once
/// and the members once, after the fixpoint.
#[test]
fn no_round_adds_a_relation() {
    let mut seen = Vec::new();
    for n in [2u32, 6, 12] {
        let (seed, e2, e3) = chain(n);
        let (ex, report) = run(
            LINEAR_REC_TRIANGLE,
            &[("e1_seed", &seed), ("e2", &e2), ("e3", &e3)],
        );
        assert_eq!(report.continued, vec!["e1".to_string()]);
        let (want_e1, _) = naive(&seed, &e2, &e3);
        assert_eq!(rows(&ex, "e1"), want_e1);
        let s = report.stats;
        // One seed relation; after the fixpoint, `e1` (binary) and `tri`
        // (n-ary) are added for later readers.
        assert_eq!(s.relations_added, 2, "n = {n}");
        assert_eq!(s.nary_relations_added, 1, "n = {n}");
        // Each round prepares one operand (the delta, at the step's one
        // member atom); the egress prepares the final plane once for
        // `tri`'s recipe.
        assert_eq!(s.operands_prepared as usize, report.rounds + 1, "n = {n}");
        seen.push((n, report.rounds));

        let none: &[(u32, u32)] = &[];
        let (_, old) = run(
            LINEAR_REC_TRIANGLE,
            &[("e1_seed", &seed), ("e2", &e2), ("e3", &e3), ("e1", none)],
        );
        assert!(
            old.stats.relations_added + old.stats.nary_relations_added > 2 * old.rounds as u64,
            "the row loop re-adds members each round: {:?}",
            old.stats
        );
    }
    assert!(
        seen.windows(2).all(|w| w[0].1 < w[1].1),
        "longer chains run more rounds: {seen:?}"
    );
}

/// FAILS IF: a plain transitive closure (a binary member read by a join)
/// is not continued, or differs from the naive closure.
#[test]
fn a_transitive_closure_continues_in_presence() {
    let src = r#"
        pred edge(u32, u32).
        pred path(u32, u32).
        path(X, Y) :- edge(X, Y).
        path(X, Z) :- path(X, Y), edge(Y, Z).
    "#;
    let edge: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 2), (5, 6)];
    let (ex, report) = run(src, &[("edge", edge)]);
    let mut want: BTreeSet<(u32, u32)> = edge.iter().copied().collect();
    loop {
        let add: Vec<_> = want
            .iter()
            .flat_map(|&(x, y)| edge.iter().filter(move |e| e.0 == y).map(move |e| (x, e.1)))
            .collect();
        let before = want.len();
        want.extend(add);
        if want.len() == before {
            break;
        }
    }
    let want: BTreeSet<Vec<u32>> = want.into_iter().map(|(a, b)| vec![a, b]).collect();
    assert_eq!(rows(&ex, "path"), want);
    // A two-column closure is no set route: it is continued.
    assert!(report.routed.is_empty(), "{:?}", report.routed);
    assert_eq!(report.continued, vec!["path".to_string()]);
}

/// Runs `src` twice over the same inputs: as given, and with an empty
/// relation put for `member`, which sends the SCC to the row loop. Returns
/// both reports.
fn both_paths(
    src: &str,
    member: &str,
    pairs: &[(&str, &[(u32, u32)])],
) -> ((CubeExecutor, Report), (CubeExecutor, Report)) {
    let none: &[(u32, u32)] = &[];
    let mut forced: Vec<(&str, &[(u32, u32)])> = pairs.to_vec();
    forced.push((member, none));
    (run(src, pairs), run(src, &forced))
}

fn refusals(r: &Report) -> BTreeSet<(String, String)> {
    r.refused.iter().cloned().collect()
}

const WIDE_INPUTS: [(&str, &[(u32, u32)]); 3] = [
    ("e1_seed", &[(1, 2)]),
    ("e2", &[(2, 3), (3, 4)]),
    ("e3", &[(1, 3), (1, 4)]),
];

/// FAILS IF: a wide member whose head drops a body variable answers
/// differently on the continuation and on the row loop.
#[test]
fn a_wide_head_dropping_a_variable_agrees_on_both_paths() {
    // `w` keeps X and Z but drops Y.
    let src = r#"
        pred e1_seed(u32, u32).
        pred e1(u32, u32).
        pred e2(u32, u32).
        pred e3(u32, u32).
        pred w(u32, u32, u32).
        e1(X, Y) :- e1_seed(X, Y).
        e1(X, Z) :- w(X, Z, Q).
        w(X, Z, Q) :- e1(X, Y), e2(Y, Z), e3(X, Q).
    "#;
    let ((ex, cont), (ex2, rows)) = both_paths(src, "e1", &WIDE_INPUTS);
    assert!(rows.continued.is_empty());
    assert_eq!(cont.continued, ["e1"]);
    assert_eq!(refusals(&cont), refusals(&rows));
    assert!(cont.refused.is_empty(), "{:?}", cont.refused);
    // e1 = {12, 13, 14}; 1 -> 2 -> 3 and 1 -> 3 -> 4, each with Q in {3, 4}.
    let mut w = ex.relation("w").unwrap();
    w.sort();
    let want = [[1, 3, 3], [1, 3, 4], [1, 4, 3], [1, 4, 4]];
    assert_eq!(w, want.map(|r| r.to_vec()));
    for head in ["w", "e1"] {
        let (mut a, mut b) = (ex.relation(head).unwrap(), ex2.relation(head).unwrap());
        a.sort();
        b.sort();
        assert_eq!(a, b, "{head}");
    }
}

/// FAILS IF: a wide member whose head repeats a body variable answers
/// differently on the continuation and on the row loop. The head still names
/// every variable, so its rows are its witnesses.
#[test]
fn a_wide_head_repeating_a_variable_agrees_on_both_paths() {
    let src = r#"
        pred e1_seed(u32, u32).
        pred e1(u32, u32).
        pred e2(u32, u32).
        pred e3(u32, u32).
        pred w(u32, u32, u32).
        e1(X, Y) :- e1_seed(X, Y).
        e1(Y, X) :- w(X, Y, Q).
        w(X, Y, Y) :- e1(X, Y), e3(X, Y).
    "#;
    let inputs: [(&str, &[(u32, u32)]); 3] = [
        ("e1_seed", &[(1, 2), (5, 6)]),
        ("e2", &[]),
        ("e3", &[(1, 2), (2, 1), (6, 5)]),
    ];
    let ((ex, cont), (forced, rows_loop)) = both_paths(src, "e1", &inputs);
    assert_eq!(cont.continued, ["e1"]);
    assert!(rows_loop.continued.is_empty());
    for (ex, r) in [(&ex, &cont), (&forced, &rows_loop)] {
        assert!(r.refused.is_empty(), "{:?}", r.refused);
        // (1,2) turns to (2,1), which turns back; (5,6) is not in e3.
        assert_eq!(rows(ex, "w"), [vec![1, 2, 2], vec![2, 1, 1]].into());
        assert_eq!(rows(ex, "e1"), [vec![1, 2], vec![2, 1], vec![5, 6]].into());
    }
}

/// FAILS IF: tightening the wide-head admission also turns away the shapes
/// it must keep: a wide head that keeps every variable, and a binary member
/// projecting two columns of it.
#[test]
fn a_wide_head_keeping_every_variable_is_still_continued() {
    let ((cont_ex, cont), (loop_ex, row_loop)) =
        both_paths(LINEAR_REC_TRIANGLE, "e1", &WIDE_INPUTS);
    assert_eq!(cont.continued, vec!["e1".to_string()]);
    assert!(cont.refused.is_empty() && row_loop.refused.is_empty());
    for name in ["e1", "tri"] {
        assert_eq!(rows(&cont_ex, name), rows(&loop_ex, name), "{name}");
    }
}
