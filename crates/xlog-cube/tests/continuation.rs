//! Recursive SCCs whose state stays presence between rounds.
//!
//! The oracle is a naive evaluation over the input pairs, independent of the
//! cube. The second reference is the row-based semi-naive loop, taken for
//! the same program when an (empty) relation is put for a wide member, which
//! sends the SCC there.

use std::collections::BTreeSet;
use xlog_cube::{CubeExecutor, Report};
use xlog_logic::Compiler;

fn run(src: &str, pairs: &[(&str, &[(u32, u32)])]) -> (CubeExecutor, Report) {
    run_putting(src, pairs, None)
}

/// [`run`] with no rows put for the three-column relation `wide`.
fn run_putting(
    src: &str,
    pairs: &[(&str, &[(u32, u32)])],
    wide: Option<&str>,
) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    if let Some(n) = wide {
        ex.put_rows(n, 3, &[]);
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

    let (old, old_report) = run_putting(
        LINEAR_REC_TRIANGLE,
        &[("e1_seed", seed), ("e2", e2), ("e3", e3)],
        Some("tri"),
    );
    assert!(
        old_report.continued.is_empty(),
        "a put wide member takes the row loop"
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

        let (_, old) = run_putting(
            LINEAR_REC_TRIANGLE,
            &[("e1_seed", &seed), ("e2", &e2), ("e3", &e3)],
            Some("tri"),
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
/// relation put for the wide member `wide`, which sends the SCC to the row loop. Returns
/// both reports.
fn both_paths(
    src: &str,
    wide: &str,
    pairs: &[(&str, &[(u32, u32)])],
) -> ((CubeExecutor, Report), (CubeExecutor, Report)) {
    (run(src, pairs), run_putting(src, pairs, Some(wide)))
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
    let ((ex, cont), (ex2, rows)) = both_paths(src, "w", &WIDE_INPUTS);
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
    let ((ex, cont), (forced, rows_loop)) = both_paths(src, "w", &inputs);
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
        both_paths(LINEAR_REC_TRIANGLE, "tri", &WIDE_INPUTS);
    assert_eq!(cont.continued, vec!["e1".to_string()]);
    assert!(cont.refused.is_empty() && row_loop.refused.is_empty());
    for name in ["e1", "tri"] {
        assert_eq!(rows(&cont_ex, name), rows(&loop_ex, name), "{name}");
    }
}

/// A binary atom, and a rule over them: variables are numbers.
type AtomOf = (&'static str, [usize; 2]);
type Rule = (AtomOf, &'static [AtomOf]);

/// Ids run from zero to this.
const N: usize = 7;
type Grid = [[bool; N]; N];

/// The naive fixpoint of `rules` over the grids of `names`: every rule under
/// every assignment of four variables, until nothing is new.
fn naive_grids(rules: &[Rule], names: &[&str], grids: &mut [Grid]) {
    let of = |n: &str| names.iter().position(|m| *m == n).expect("a name");
    loop {
        let mut grew = false;
        for (head, body) in rules {
            for i in 0..N.pow(4) {
                let v = [i % N, i / N % N, i / (N * N) % N, i / (N * N * N)];
                let holds = |(n, [a, b]): &AtomOf| grids[of(n)][v[*a]][v[*b]];
                if body.iter().all(holds) {
                    let cell = &mut grids[of(head.0)][v[head.1[0]]][v[head.1[1]]];
                    grew |= !*cell;
                    *cell = true;
                }
            }
        }
        if !grew {
            return;
        }
    }
}

fn source(rules: &[Rule], names: &[&str]) -> String {
    let atom = |(n, [a, b]): &AtomOf| format!("{n}(V{a}, V{b})");
    let mut src: String = names
        .iter()
        .map(|n| format!("pred {n}(u32, u32).\n"))
        .collect();
    for (head, body) in rules {
        let body: Vec<String> = body.iter().map(atom).collect();
        src += &format!("{} :- {}.\n", atom(head), body.join(", "));
    }
    src
}

/// FAILS IF: an SCC with several binary members, a rule reading a member
/// twice or three times, or rows put for a member (`e` and `f` are given; the
/// others are the members), is not continued or differs from the naive
/// fixpoint.
#[test]
fn several_members_and_put_rows_agree_with_the_naive_fixpoint() {
    let programs: [(&[&str], &[Rule]); 5] = [
        // Mutual recursion.
        (
            &["a", "b"],
            &[
                (("a", [0, 1]), &[("e", [0, 1])]),
                (("a", [0, 2]), &[("b", [0, 1]), ("f", [1, 2])]),
                (("b", [0, 2]), &[("a", [0, 1]), ("e", [1, 2])]),
            ],
        ),
        // Two members in one body, each deriving the other.
        (
            &["a", "b"],
            &[
                (("a", [0, 1]), &[("e", [0, 1])]),
                (("b", [0, 1]), &[("f", [0, 1])]),
                (("a", [0, 2]), &[("b", [0, 1]), ("a", [1, 2])]),
                (("b", [2, 0]), &[("a", [0, 1]), ("b", [1, 2])]),
            ],
        ),
        // One member, read twice.
        (
            &["a"],
            &[
                (("a", [0, 1]), &[("e", [0, 1])]),
                (("a", [0, 2]), &[("a", [0, 1]), ("a", [1, 2])]),
            ],
        ),
        // One member, read three times.
        (
            &["a"],
            &[
                (("a", [0, 1]), &[("e", [0, 1])]),
                (
                    ("a", [0, 3]),
                    &[("a", [0, 1]), ("a", [1, 2]), ("a", [2, 3])],
                ),
            ],
        ),
        // Three members in a ring; only one has a rule of its own.
        (
            &["a", "b", "c"],
            &[
                (("a", [0, 1]), &[("e", [0, 1])]),
                (("b", [1, 0]), &[("a", [0, 1])]),
                (("c", [0, 2]), &[("b", [0, 1]), ("f", [1, 2])]),
                (("a", [0, 2]), &[("c", [0, 1]), ("c", [1, 2])]),
            ],
        ),
    ];
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u32| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        ((state >> 33) % u64::from(n)) as u32
    };
    for (members, rules) in programs {
        let names: Vec<&str> = [&["e", "f"], members].concat();
        let src = source(rules, &names);
        let mut deep = 0;
        for trial in 0..30 {
            // Every second trial puts rows for the members too.
            let given = if trial % 2 == 0 { 2 } else { names.len() };
            let mut grids = vec![[[false; N]; N]; names.len()];
            let mut inputs: Vec<(&str, Vec<(u32, u32)>)> = Vec::new();
            for (name, grid) in names.iter().zip(&mut grids).take(given) {
                let pairs: Vec<(u32, u32)> = (0..1 + next(7))
                    .map(|_| (next(N as u32), next(N as u32)))
                    .collect();
                for &(x, y) in &pairs {
                    grid[x as usize][y as usize] = true;
                }
                inputs.push((name, pairs));
            }
            naive_grids(rules, &names, &mut grids);
            let pairs: Vec<(&str, &[(u32, u32)])> =
                inputs.iter().map(|(n, p)| (*n, &p[..])).collect();
            let (ex, report) = run(&src, &pairs);
            assert!(report.refused.is_empty(), "{src}{:?}", report.refused);
            let mut continued = report.continued.clone();
            continued.sort();
            assert_eq!(continued, members, "{src}");
            for (name, grid) in names.iter().zip(&grids).skip(2) {
                let want: Vec<Vec<u32>> = (0..N * N)
                    .filter(|i| grid[i / N][i % N])
                    .map(|i| vec![(i / N) as u32, (i % N) as u32])
                    .collect();
                assert_eq!(ex.relation(name), Some(want), "{src}{inputs:?} {name}");
            }
            deep += usize::from(report.rounds > 2);
        }
        assert!(deep > 1, "{src}recursed {deep} times");
    }
}

/// FAILS IF: with several members, the relations added to the cube depend on
/// how many rounds ran.
#[test]
fn no_round_of_a_mutual_recursion_adds_a_relation() {
    let src = r#"
        pred e(u32, u32). pred odd(u32, u32). pred even(u32, u32).
        odd(X, Y) :- e(X, Y).
        odd(X, Z) :- even(X, Y), e(Y, Z).
        even(X, Z) :- odd(X, Y), e(Y, Z).
    "#;
    for n in [4u32, 9, 20] {
        let e: Vec<(u32, u32)> = (0..n).map(|i| (i, i + 1)).collect();
        let (ex, r) = run(src, &[("e", &e)]);
        assert_eq!(
            rows(&ex, "odd").len() + rows(&ex, "even").len(),
            (n * (n + 1) / 2) as usize
        );
        assert_eq!(r.rounds, n as usize);
        // The seed of `odd`, and both members for later readers.
        assert_eq!(r.stats.relations_added, 3, "{n}");
        // One operand per round: only one member has new pairs.
        assert_eq!(r.stats.operands_prepared, r.rounds as u64, "{n}");
        // The seed rule's rows, and none in a round.
        assert_eq!(r.stats.rows_materialized, u64::from(n));
    }
}

/// FAILS IF: a head naming one variable twice, which the planes do not
/// derive, is continued or loses a row.
#[test]
fn a_diagonal_head_takes_the_row_loop() {
    let src = r#"
        pred e(u32, u32). pred t(u32, u32).
        t(X, Y) :- e(X, Y).
        t(X, Z) :- t(X, Y), e(Y, Z).
        t(X, X) :- t(X, Y).
    "#;
    let (ex, r) = run(src, &[("e", &[(1, 2), (2, 3)])]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert!(r.continued.is_empty());
    let want = [[1, 1], [1, 2], [1, 3], [2, 2], [2, 3]];
    assert_eq!(rows(&ex, "t"), want.map(|r| r.to_vec()).into());
}

/// FAILS IF: a body reading members more often than a round has operands for
/// is continued, or its answer changes.
#[test]
fn a_body_with_too_many_member_atoms_takes_the_row_loop() {
    let chain = |n: usize| {
        let atoms: Vec<String> = (0..n)
            .map(|i| format!("t(V{}, V{})", i % 6, (i + 1 + i / 6) % 6))
            .collect();
        format!(
            "pred e(u32, u32). pred t(u32, u32).\nt(X, Y) :- e(X, Y).\nt(V0, V1) :- {}.",
            atoms.join(", ")
        )
    };
    let e: Vec<(u32, u32)> = (0..6).flat_map(|x| (0..6).map(move |y| (x, y))).collect();
    for (n, continued) in [(16, true), (17, false)] {
        let (ex, r) = run(&chain(n), &[("e", &e)]);
        assert!(r.refused.is_empty(), "{:?}", r.refused);
        assert_eq!(!r.continued.is_empty(), continued, "{n} atoms");
        assert_eq!(rows(&ex, "t").len(), 36);
    }
}

/// FAILS IF: a step that reads no member is not run: here the wide member
/// has a rule of its own, whose rows seed `t`.
#[test]
fn a_wide_rule_reading_no_member_seeds_the_planes() {
    let src = r#"
        pred e(u32, u32). pred t(u32, u32). pred w(u32, u32, u32).
        t(X, Y) :- w(X, Y, Z).
        w(X, Y, Z) :- e(X, Y), e(Y, Z).
        w(X, Z, Z) :- t(X, Y), e(Y, Z).
    "#;
    let (ex, r) = run(src, &[("e", &[(1, 2), (2, 3), (3, 4)])]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert_eq!(r.continued, ["t"]);
    let want = [[1, 2], [1, 3], [1, 4], [2, 3], [2, 4]];
    assert_eq!(rows(&ex, "t"), want.map(|r| r.to_vec()).into());
    let want = [[1, 2, 3], [1, 3, 3], [1, 4, 4], [2, 3, 4], [2, 4, 4]];
    assert_eq!(rows(&ex, "w"), want.map(|r| r.to_vec()).into());
}

/// FAILS IF: a recursive rule with a negated pair, which no round runs, is
/// continued without it.
#[test]
fn a_negated_pair_in_recursion_takes_the_row_loop() {
    let step = "t(X, Z) :- t(X, Y), e(Y, Z), not f(X, Z).";
    let wide = "pred w(u32, u32, u32). t(X, Z) :- w(X, Y, Z).
        w(X, Y, Z) :- t(X, Y), e(Y, Z), not f(X, Z).";
    for rules in [step, wide] {
        let src = format!(
            "pred e(u32, u32). pred f(u32, u32). pred t(u32, u32). t(X, Y) :- e(X, Y). {rules}"
        );
        let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
        let (ex, r) = run(&src, &[("e", e), ("f", &[(1, 4), (2, 5)])]);
        assert!(r.refused.is_empty(), "{:?}", r.refused);
        assert!(r.continued.is_empty());
        let want = [[1, 2], [1, 3], [2, 3], [2, 4], [3, 4], [3, 5], [4, 5]];
        assert_eq!(rows(&ex, "t"), want.map(|r| r.to_vec()).into(), "{rules}");
    }
}

/// FAILS IF: an SCC with one-column members beside a binary one differs from
/// the naive fixpoint. A rule here reads two members at once, so a round that
/// read only the last one's new rows would miss answers.
#[test]
fn one_column_members_beside_a_binary_one() {
    let src = r#"
        pred e(u32, u32). pred g(u32, u32). pred s(u32). pred o(u32). pred t(u32, u32).
        s(X) :- g(X, Y).
        s(Y) :- t(X, Y).
        o(Y) :- s(X), e(X, Y).
        t(X, Y) :- e(X, Y), s(X), o(Y).
        t(X, Z) :- t(X, Y), t(Y, Z), s(Z).
    "#;
    let mut state = 7u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as u32 % 9
    };
    let mut grown = 0;
    for _ in 0..40 {
        let e: Vec<(u32, u32)> = (0..12).map(|_| (next(), next())).collect();
        let g = [(next(), 0)];
        let (ex, r) = run(src, &[("e", &e), ("g", &g)]);
        assert!(r.refused.is_empty(), "{:?}", r.refused);
        assert!(r.continued.is_empty());
        let (mut s, mut o, mut t) = ([false; 9], [false; 9], [[false; 9]; 9]);
        s[g[0].0 as usize] = true;
        loop {
            let before = (s, o, t);
            for &(x, y) in &e {
                let (x, y) = (x as usize, y as usize);
                o[y] |= s[x];
                t[x][y] |= s[x] && o[y];
            }
            for x in 0..9 {
                for y in 0..9 {
                    s[y] |= t[x][y];
                    for z in 0..9 {
                        t[x][z] |= t[x][y] && t[y][z] && s[z];
                    }
                }
            }
            if (s, o, t) == before {
                break;
            }
        }
        let ones = |v: [bool; 9]| (0..9).filter(|&i| v[i as usize]).map(|i| vec![i]).collect();
        assert_eq!(rows(&ex, "s"), ones(s), "{e:?} {g:?}");
        assert_eq!(rows(&ex, "o"), ones(o), "{e:?} {g:?}");
        let pairs = (0..81u32).map(|i| (i / 9, i % 9));
        let pairs = pairs.filter(|&(x, y)| t[x as usize][y as usize]);
        assert_eq!(rows(&ex, "t"), pairs.map(|(x, y)| vec![x, y]).collect());
        grown += usize::from(s.iter().filter(|&&b| b).count() > 3);
    }
    assert!(grown > 10, "{grown}");
}
