//! Negated atoms inside a body. Expected rows are written out by hand, or
//! computed by the nested loops next to the check.

use std::collections::BTreeSet;

use xlog_cube::{CubeExecutor, Report};
use xlog_logic::Compiler;

type Sets<'a> = &'a [(&'a str, &'a [u32])];
type Pairs<'a> = &'a [(&'a str, &'a [(u32, u32)])];

fn try_run(
    src: &str,
    sets: Sets<'_>,
    pairs: Pairs<'_>,
    triples: &[[u32; 3]],
    demand: &[&str],
) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, ids) in sets {
        ex.put_set(n, ids);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    if !triples.is_empty() {
        let rows: Vec<&[u32]> = triples.iter().map(|r| r.as_slice()).collect();
        ex.put_rows("t", 3, &rows);
    }
    if !demand.is_empty() {
        ex.demand(demand);
    }
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

/// Every rule ran.
fn run(src: &str, sets: Sets<'_>, pairs: Pairs<'_>, triples: &[[u32; 3]]) -> CubeExecutor {
    let (ex, r) = try_run(src, sets, pairs, triples, &[]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    ex
}

fn rows(ex: &CubeExecutor, name: &str) -> BTreeSet<Vec<u32>> {
    ex.relation(name)
        .unwrap_or_else(|| panic!("no relation {name}"))
        .into_iter()
        .collect()
}

fn set<const N: usize>(v: &[[u32; N]]) -> BTreeSet<Vec<u32>> {
    v.iter().map(|r| r.to_vec()).collect()
}

/// One negated atom beside one positive atom: over either column, both, both
/// swapped, with a constant, a wildcard and a repeated variable.
#[test]
fn one_negated_atom_beside_one_atom() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32).
        pred first(u32, u32). pred second(u32, u32). pred both(u32, u32).
        pred swapped(u32, u32). pred constant(u32, u32). pred wild(u32, u32).
        pred loops(u32, u32). pred apart(u32, u32).
        first(X, Y) :- e(X, Y), not s(X).
        second(X, Y) :- e(X, Y), not s(Y).
        both(X, Y) :- e(X, Y), not f(X, Y).
        swapped(X, Y) :- e(X, Y), not f(Y, X).
        constant(X, Y) :- e(X, Y), not f(X, 3).
        wild(X, Y) :- e(X, Y), not f(_, Y).
        loops(X, Y) :- e(X, Y), not f(X, X).
        apart(X, Y) :- e(X, Y), not s(Y), X != Y.
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 3), (4, 1)];
    let f: &[(u32, u32)] = &[(1, 2), (3, 2), (2, 3), (4, 4), (3, 9)];
    let ex = run(src, &[("s", &[2, 4])], &[("e", e), ("f", f)], &[]);
    assert_eq!(rows(&ex, "first"), set(&[[1, 2], [3, 3]]));
    assert_eq!(rows(&ex, "second"), set(&[[2, 3], [3, 3], [4, 1]]));
    assert_eq!(rows(&ex, "both"), set(&[[3, 3], [4, 1]]));
    assert_eq!(rows(&ex, "swapped"), set(&[[1, 2], [3, 3], [4, 1]]));
    assert_eq!(rows(&ex, "constant"), set(&[[1, 2], [3, 3], [4, 1]]));
    assert_eq!(rows(&ex, "wild"), set(&[[4, 1]]));
    assert_eq!(rows(&ex, "loops"), set(&[[1, 2], [2, 3], [3, 3]]));
    assert_eq!(rows(&ex, "apart"), set(&[[2, 3], [4, 1]]));
}

/// The negated variable is not in the head: `Y` is any middle node the edge
/// back does not reach, so one good middle node is enough.
#[test]
fn a_negated_variable_the_head_drops() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred q(u32, u32). pred p(u32).
        pred some(). pred none().
        q(X, Z) :- e(X, Y), e(Y, Z), not f(Y, X).
        p(X) :- e(X, Y), not f(X, Y).
        some() :- e(X, Y), e(Y, Z), not f(Y, X).
        none() :- e(X, Y), not e(X, Y).
    "#;
    // 1 -> {2, 3} -> 4; only the way over 2 is blocked. 5 -> 2 is not.
    let e: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 4), (3, 4), (5, 2)];
    let ex = run(src, &[], &[("e", e), ("f", &[(2, 1), (5, 2)])], &[]);
    assert_eq!(rows(&ex, "q"), set(&[[1, 4], [5, 4]]));
    assert_eq!(rows(&ex, "p"), set(&[[1], [2], [3]]));
    assert_eq!(rows(&ex, "some"), BTreeSet::from([vec![]]));
    assert!(rows(&ex, "none").is_empty());
    let ex = run(src, &[], &[("e", e), ("f", &[(2, 1), (3, 1)])], &[]);
    assert_eq!(rows(&ex, "q"), set(&[[5, 4]]));
}

/// A one-column body whose negated atom is no set term.
#[test]
fn a_one_column_body() {
    let src = r#"
        pred s(u32). pred e(u32, u32). pred p(u32). pred l(u32). pred any().
        p(X) :- s(X), not e(X, 3).
        l(X) :- s(X), not e(X, X).
        any() :- s(X), not e(X, 3).
    "#;
    let ex = run(
        src,
        &[("s", &[1, 2, 4])],
        &[("e", &[(1, 3), (2, 2), (4, 1)])],
        &[],
    );
    assert_eq!(rows(&ex, "p"), set(&[[2], [4]]));
    assert_eq!(rows(&ex, "l"), set(&[[1], [4]]));
    assert_eq!(rows(&ex, "any"), BTreeSet::from([vec![]]));
}

/// `X != X` holds for nothing, in a body of one variable too.
#[test]
fn a_variable_differs_from_itself_nowhere() {
    let src = r#"
        pred s(u32). pred e(u32, u32). pred p(u32). pred q(u32). pred any().
        p(X) :- s(X), X != X.
        q(X) :- s(X), not e(X, 3), X != X.
        any() :- s(X), X != X.
    "#;
    let ex = run(src, &[("s", &[1, 2])], &[("e", &[(1, 3)])], &[]);
    for head in ["p", "q", "any"] {
        assert!(rows(&ex, head).is_empty(), "{head}");
    }
}

/// Relations of three columns on both sides, and a wide head.
#[test]
fn wide_relations() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32). pred s(u32).
        pred w(u32, u32, u32). pred q(u32, u32). pred k(u32, u32). pred j(u32, u32).
        w(X, Y, Z) :- e(X, Y), e(Y, Z), not e(X, Z), not s(Y).
        q(X, Y) :- e(X, Y), not t(X, _, Y).
        k(X, Y) :- e(X, Y), not t(_, Y, 3).
        j(X, Z) :- t(X, Y, Z), not e(X, Y).
    "#;
    let ex = run(
        src,
        &[("s", &[5])],
        &[("e", &[(1, 2), (2, 3), (1, 3), (3, 4), (3, 5), (5, 6)])],
        &[[1, 9, 2], [2, 4, 3], [1, 2, 7]],
    );
    assert_eq!(
        rows(&ex, "w"),
        set(&[[1, 3, 4], [1, 3, 5], [2, 3, 4], [2, 3, 5]])
    );
    assert_eq!(rows(&ex, "q"), set(&[[1, 3], [3, 4], [3, 5], [5, 6]]));
    assert_eq!(
        rows(&ex, "k"),
        set(&[[1, 2], [2, 3], [1, 3], [3, 5], [5, 6]])
    );
    assert_eq!(rows(&ex, "j"), set(&[[1, 2], [2, 3]]));
}

/// A recursive rule with a negated atom of an earlier component, over one
/// variable and over two.
#[test]
fn inside_recursion() {
    let src = r#"
        pred e(u32, u32). pred shut(u32). pred cut(u32, u32).
        pred r(u32, u32). pred c(u32, u32).
        r(X, Y) :- e(X, Y), not shut(Y).
        r(X, Z) :- r(X, Y), e(Y, Z), not shut(Z).
        c(X, Y) :- e(X, Y).
        c(X, Z) :- c(X, Y), e(Y, Z), not cut(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let ex = run(src, &[("shut", &[4])], &[("e", e), ("cut", &[(3, 4)])], &[]);
    assert_eq!(rows(&ex, "r"), set(&[[1, 2], [1, 3], [2, 3], [4, 5]]));
    assert_eq!(
        rows(&ex, "c"),
        set(&[[1, 2], [2, 3], [3, 4], [4, 5], [1, 3], [3, 5]])
    );
}

/// The recursion runs through a wide head whose rule negates a pair.
#[test]
fn inside_recursion_through_a_wide_head() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred r(u32, u32). pred w(u32, u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- w(X, Y, Z).
        w(X, Y, Z) :- r(X, Y), e(Y, Z), not f(X, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4)];
    let ex = run(src, &[], &[("e", e), ("f", &[(1, 3)])], &[]);
    assert_eq!(rows(&ex, "w"), set(&[[2, 3, 4]]));
    assert_eq!(rows(&ex, "r"), set(&[[1, 2], [2, 3], [3, 4], [2, 4]]));
}

/// Derived heads on both sides, one of them never built as rows, together
/// with a negated zero-column atom.
#[test]
fn derived_heads_and_a_ground_atom() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred off().
        pred two(u32, u32). pred keep(u32, u32). pred last(u32, u32).
        two(X, Z) :- e(X, Y), e(Y, Z).
        keep(X, Z) :- two(X, Z), not f(X, Z).
        last(X, U) :- keep(X, Z), e(Z, U), not two(Z, U), not off().
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5), (3, 5)];
    let pairs: Pairs<'_> = &[("e", e), ("f", &[(2, 4)])];
    let want = set(&[[1, 4]]);
    for demand in [&[][..], &["last"][..]] {
        let (ex, r) = try_run(src, &[], pairs, &[], demand);
        assert!(r.refused.is_empty(), "{:?}", r.refused);
        // two = {13, 24, 25, 35}, keep = {13, 25, 35}; 3 -> 5 is in two.
        assert_eq!(rows(&ex, "last"), want, "{demand:?}");
    }
}

/// `X = Z` makes the two columns of the negated atom one variable, so only its
/// own diagonal counts; and a ground atom may stand before a negated one.
#[test]
fn an_equality_and_a_ground_atom_first() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred off().
        pred q(u32). pred g(u32, u32).
        q(X) :- e(X, Y), e(Y, Z), not f(X, Z), X = Z.
        g(X, Z) :- e(X, Y), e(Y, Z), not off(), not f(Y, X), not s(Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 1), (2, 2), (3, 3), (1, 2), (2, 3)];
    let ex = run(
        src,
        &[("s", &[3])],
        &[("e", e), ("f", &[(1, 9), (2, 2)])],
        &[],
    );
    assert_eq!(rows(&ex, "q"), set(&[[1], [3]]));
    assert_eq!(rows(&ex, "g"), set(&[[1, 1], [1, 2]]));
}

/// Facts the negated relation lacks because nobody supplied it.
#[test]
fn an_unsupplied_negated_relation_removes_nothing() {
    let src = "pred e(u32, u32). pred f(u32, u32). pred q(u32, u32). pred p(u32, u32). \
               q(X, Y) :- e(X, Y), not f(X, Y). p(X, Z) :- e(X, Y), e(Y, Z), not f(Y, Y).";
    let ex = run(src, &[], &[("e", &[(1, 2), (2, 3)])], &[]);
    assert_eq!(rows(&ex, "q"), set(&[[1, 2], [2, 3]]));
    assert_eq!(rows(&ex, "p"), set(&[[1, 3]]));
}

/// More than two free variables in the negated atom is refused by name.
#[test]
fn a_negated_atom_of_three_variables_is_refused() {
    let src = "pred t(u32, u32, u32). pred e(u32, u32). pred q(u32, u32). \
               q(X, Z) :- e(X, Y), e(Y, Z), not t(X, Y, Z).";
    let (ex, r) = try_run(src, &[], &[("e", &[(1, 2), (2, 3)])], &[[1, 2, 3]], &[]);
    let why = "a negated atom with 3 free variables".to_string();
    assert_eq!(r.refused, [("q".to_string(), why)]);
    assert!(ex.relation("q").is_none());
}

/// 200 of the tile's 256 positions hold ids: every pair of the answer is over
/// those ids, for a restriction, an answer and an operand. The three-column
/// relation then fills the tile with ids nothing uses.
#[test]
fn unused_positions_never_enter_an_answer() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred t(u32, u32, u32).
        pred a(u32, u32). pred b(u32, u32). pred c(u32, u32). pred d(u32, u32).
        a(X, Y) :- e(X, Y), not s(X).
        b(X, Y) :- e(X, Y), not f(X, Y).
        c(X, Z) :- e(X, Y), e(Y, Z), not f(Y, X).
        d(X, Z) :- t(X, Y, Z), e(Z, X), not f(X, Y).
    "#;
    let e: Vec<(u32, u32)> = (0..200).map(|i| (i, (i + 1) % 200)).collect();
    for t in [&[][..], &[[1, 7, 0], [5, 9, 4]][..]] {
        let ex = run(
            src,
            &[("s", &[3])],
            &[("e", &e), ("f", &[(8, 9), (6, 5), (5, 9)])],
            t,
        );
        let edges = |skip: u32| -> BTreeSet<Vec<u32>> {
            let keep = e.iter().filter(|&&(x, _)| x != skip);
            keep.map(|&(x, y)| vec![x, y]).collect()
        };
        assert_eq!(rows(&ex, "a"), edges(3));
        assert_eq!(rows(&ex, "b"), edges(8));
        let two: BTreeSet<Vec<u32>> = (0..200)
            .filter(|&x| x != 5)
            .map(|x| vec![x, (x + 2) % 200])
            .collect();
        assert_eq!(rows(&ex, "c"), two);
        let d = if t.is_empty() {
            set::<2>(&[])
        } else {
            set(&[[1, 0]])
        };
        assert_eq!(rows(&ex, "d"), d);
    }
}

/// Random relations against nested loops.
#[test]
fn negation_agrees_with_nested_loops() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32).
        pred q0(u32, u32). pred q1(u32, u32). pred q2(u32, u32). pred q3(u32, u32).
        pred q4(u32, u32, u32). pred q5(u32). pred q6(u32, u32). pred q7(u32, u32).
        q0(X, Y) :- e(X, Y), not f(Y, X).
        q1(X, Z) :- e(X, Y), f(Y, Z), not e(X, Z).
        q2(X, Z) :- e(X, Y), f(Y, Z), not e(Y, X), not f(Z, Y).
        q3(X, Z) :- e(X, Y), f(Y, Z), not s(Y), not e(Z, X), not f(Y, X).
        q4(X, Y, Z) :- e(X, Y), f(Y, Z), not e(X, Z), not e(Z, 11).
        q5(X) :- e(X, Y), not f(X, Y), not s(Y).
        q6(X, Z) :- q0(X, Y), e(Y, Z), not q1(X, Y).
        q7(X, Z) :- e(X, Y), f(Y, Z), not f(Y, Y), X != Z.
    "#;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n) as u32
    };
    let mut full = 0;
    for round in 0..120 {
        let size = 6 + next(12);
        let mut pairs =
            || -> Vec<(u32, u32)> { (0..size).map(|_| (next(7) + 10, next(7) + 10)).collect() };
        let (e, f) = (pairs(), pairs());
        let s = [next(7) + 10, next(7) + 10];
        let ex = run(src, &[("s", &s)], &[("e", &e), ("f", &f)], &[]);
        let ine = |a, b| e.contains(&(a, b));
        let inf = |a, b| f.contains(&(a, b));
        let mut want: [BTreeSet<Vec<u32>>; 8] = Default::default();
        for &(x, y) in &e {
            if !inf(y, x) {
                want[0].insert(vec![x, y]);
            }
            if !inf(x, y) && !s.contains(&y) {
                want[5].insert(vec![x]);
            }
            for &(_, z) in f.iter().filter(|r| r.0 == y) {
                let mut put = |i: usize, holds: bool, row: Vec<u32>| {
                    if holds {
                        want[i].insert(row);
                    }
                };
                put(1, !ine(x, z), vec![x, z]);
                put(2, !ine(y, x) && !inf(z, y), vec![x, z]);
                let free = !s.contains(&y) && !ine(z, x) && !inf(y, x);
                put(3, free, vec![x, z]);
                put(4, !ine(x, z) && !ine(z, 11), vec![x, y, z]);
                put(7, !inf(y, y) && x != z, vec![x, z]);
            }
        }
        for &(x, y) in &e {
            for &(_, z) in e.iter().filter(|r| r.0 == y) {
                if !inf(y, x) && !want[1].contains(&vec![x, y]) {
                    want[6].insert(vec![x, z]);
                }
            }
        }
        full += usize::from(want.iter().all(|w| !w.is_empty()));
        for (i, want) in want.iter().enumerate() {
            assert_eq!(&rows(&ex, &format!("q{i}")), want, "round {round}: q{i}");
        }
    }
    assert!(full > 30, "{full} rounds with every answer non-empty");
}
