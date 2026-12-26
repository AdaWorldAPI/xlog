//! `count` in a rule head. Expected rows are written out by hand, or counted by
//! the nested loops next to the check.

use std::collections::{BTreeMap, BTreeSet};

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

/// Rows, distinct values and bindings are three different numbers: 1 reaches 4
/// over 2 and 3, and each middle node has two colours nothing else names.
#[test]
fn a_count_counts_bindings() {
    let src = r#"
        pred e(u32, u32). pred c(u32, u32).
        q(X, count(Z)) :- e(X, Y), e(Y, Z), c(Y, W).
        rows(X, count(Z)) :- e(X, Y), e(Y, Z).
        wild(X, count(Y)) :- e(X, Y), c(Y, _).
        two(X, Z) :- e(X, Y), e(Y, Z).
        values(X, count(Z)) :- two(X, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 4), (3, 4), (1, 5)];
    let c: &[(u32, u32)] = &[(2, 7), (2, 8), (3, 7), (3, 8)];
    let ex = run(src, &[], &[("e", e), ("c", c)], &[]);
    assert_eq!(rows(&ex, "q"), set(&[[1, 4]]));
    assert_eq!(rows(&ex, "rows"), set(&[[1, 2]]));
    assert_eq!(rows(&ex, "wild"), set(&[[1, 4]]));
    assert_eq!(rows(&ex, "values"), set(&[[1, 1]]));
}

/// A derived relation nobody asked for is kept as its rule, and must still be
/// counted by its rows.
#[test]
fn an_undemanded_relation_is_counted_by_its_rows() {
    let src = r#"
        pred e(u32, u32).
        two(X, Z) :- e(X, Y), e(Y, Z).
        n(X, count(Z)) :- two(X, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 4), (3, 4)];
    let (ex, r) = try_run(src, &[], &[("e", e)], &[], &["n"]);
    assert!(r.refused.is_empty(), "{:?}", r.refused);
    assert_eq!(rows(&ex, "n"), set(&[[1, 1]]));
}

/// No key, one, two, the key last, a key named twice, and two counts. A group
/// without a binding has no row, and neither has the count of nothing.
#[test]
fn keys() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred none(u32, u32).
        all(count(Y)) :- e(X, Y).
        paths(count(X)) :- e(X, Y), f(Y, Z).
        last(count(Y), X) :- e(X, Y).
        pair(X, Z, count(Y)) :- e(X, Y), f(Y, Z).
        flip(Z, count(Y), X) :- e(X, Y), f(Y, Z).
        same(X, X, count(Y)) :- e(X, Y).
        both(X, count(Y), count(X)) :- e(X, Y).
        empty(count(Y)) :- none(X, Y).
        ids(count(X)) :- s(X).
        each(X, count(X)) :- s(X).
        never(count(X)) :- s(X), X != X.
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (1, 3), (2, 3)];
    let f: &[(u32, u32)] = &[(2, 9), (3, 9), (3, 8)];
    let ex = run(src, &[("s", &[4, 5])], &[("e", e), ("f", f)], &[]);
    assert_eq!(rows(&ex, "all"), set(&[[3]]));
    assert_eq!(rows(&ex, "paths"), set(&[[5]]));
    assert_eq!(rows(&ex, "last"), set(&[[2, 1], [1, 2]]));
    let pair = [[1, 9, 2], [1, 8, 1], [2, 9, 1], [2, 8, 1]];
    assert_eq!(rows(&ex, "pair"), set(&pair));
    assert_eq!(rows(&ex, "flip"), set(&pair.map(|[x, z, n]| [z, n, x])));
    assert_eq!(rows(&ex, "same"), set(&[[1, 1, 2], [2, 2, 1]]));
    assert_eq!(rows(&ex, "both"), set(&[[1, 2, 2], [2, 1, 1]]));
    assert!(rows(&ex, "empty").is_empty());
    assert_eq!(rows(&ex, "ids"), set(&[[2]]));
    assert!(rows(&ex, "never").is_empty());
    assert_eq!(rows(&ex, "each"), set(&[[4, 1], [5, 1]]));
}

/// The bodies a rule may have, counted: filters, negated atoms of every kind,
/// and a relation of three columns, whose row is no binding of its own.
#[test]
fn bodies() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32). pred s(u32). pred off().
        ne(X, count(Y)) :- e(X, Y), X != Y.
        one(count(Y)) :- e(1, Y).
        no(X, count(Y)) :- e(X, Y), not s(Y).
        hidden(X, count(Z)) :- e(X, Y), e(Y, Z), not e(Y, X).
        ground(X, count(Y)) :- e(X, Y), not off().
        absent(X, count(Y)) :- e(X, Y), not e(4, 4).
        present(X, count(Y)) :- e(X, Y), not e(3, 4).
        wide(A, count(D)) :- t(A, B, C), e(C, D).
        whole(count(A)) :- t(A, B, C), e(C, D), not e(A, B).
    "#;
    let e: &[(u32, u32)] = &[(1, 1), (1, 2), (2, 1), (2, 3), (3, 4)];
    let t = &[[5, 6, 1], [5, 7, 1], [5, 7, 3], [1, 2, 3]];
    let ex = run(src, &[("s", &[3])], &[("e", e)], t);
    assert_eq!(rows(&ex, "ne"), set(&[[1, 1], [2, 2], [3, 1]]));
    assert_eq!(rows(&ex, "one"), set(&[[2]]));
    assert_eq!(rows(&ex, "no"), set(&[[1, 2], [2, 1], [3, 1]]));
    assert_eq!(rows(&ex, "hidden"), set(&[[2, 1]]));
    assert_eq!(rows(&ex, "ground"), set(&[[1, 2], [2, 2], [3, 1]]));
    assert_eq!(rows(&ex, "absent"), rows(&ex, "ground"));
    assert!(rows(&ex, "present").is_empty());
    assert_eq!(rows(&ex, "wide"), set(&[[1, 1], [5, 5]]));
    assert_eq!(rows(&ex, "whole"), set(&[[5]]));
}

/// A rule may hand counts on, select by them, or drop them; the counts here
/// are no ids of any relation. Two rules of a head are a union.
#[test]
fn a_relation_holding_counts_is_read_as_rows() {
    let src = r#"
        pred e(u32, u32).
        n(X, count(Y)) :- e(X, Y).
        copy(N, X) :- n(X, N).
        three(X) :- n(X, 3).
        node(X) :- n(X, N).
        next(Y) :- node(X), e(X, Y).
        any() :- n(X, 1).
        four() :- n(X, 4).
        u(X, count(Y)) :- e(X, Y).
        u(Y, count(X)) :- e(X, Y).
    "#;
    let e: &[(u32, u32)] = &[(10, 11), (10, 12), (10, 13), (11, 12)];
    let ex = run(src, &[], &[("e", e)], &[]);
    assert_eq!(rows(&ex, "copy"), set(&[[3, 10], [1, 11]]));
    assert_eq!(rows(&ex, "three"), set(&[[10]]));
    assert_eq!(rows(&ex, "node"), set(&[[10], [11]]));
    assert_eq!(rows(&ex, "next"), set(&[[11], [12], [13]]));
    assert_eq!(rows(&ex, "any"), BTreeSet::from([vec![]]));
    assert!(rows(&ex, "four").is_empty());
    let u = [[10, 3], [11, 1], [12, 2], [13, 1]];
    assert_eq!(rows(&ex, "u"), set(&u));
}

/// What is refused, by name: a third key, another aggregate, and joining,
/// counting or negating a relation that holds counts.
#[test]
fn refusals() {
    let why = |src: &str, head: &str| -> String {
        let e: &[(u32, u32)] = &[(1, 2), (2, 1)];
        let (ex, r) = try_run(src, &[], &[("e", e)], &[], &[]);
        assert!(ex.relation(head).is_none(), "{head}");
        let of = r.refused.iter().find(|(h, _)| h == head);
        of.unwrap_or_else(|| panic!("{head} ran: {r:?}")).1.clone()
    };
    let e = "pred e(u32, u32). n(X, count(Y)) :- e(X, Y). ";
    let keys = "q(X, Y, Z, count(W)) :- e(X, Y), e(Y, Z), e(Z, W).";
    assert_eq!(why(&format!("{e}{keys}"), "q"), "a count with 3 group keys");
    let sum = "q(X, sum(Y)) :- e(X, Y).";
    assert_eq!(why(&format!("{e}{sum}"), "q"), "aggregate Sum");
    for reader in [
        "q(X, Y) :- n(X, N), e(X, Y).",
        "q(N, count(X)) :- n(X, N).",
        "q(X, Y) :- e(X, Y), not n(X, _).",
        "q() :- n(X, N), e(X, Y).",
    ] {
        let want = "`n` holds counts, read other than as rows";
        assert_eq!(why(&format!("{e}{reader}"), "q"), want, "{reader}");
    }
}

/// XLOG's own counting example, its query included.
#[test]
fn the_example_program() {
    let src = include_str!("../../../examples/xlog/70-aggregates/01_out_degree_count.xlog");
    let ex = run(src, &[], &[("edge", &[(1, 2), (1, 3), (2, 4)])], &[]);
    assert_eq!(rows(&ex, "out_degree"), set(&[[1, 2], [2, 1]]));
    assert_eq!(rows(&ex, "__xlog_query_0"), set(&[[1, 2], [2, 1]]));
}

/// Random relations against nested loops.
#[test]
fn counts_agree_with_nested_loops() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32).
        q0(X, count(Z)) :- e(X, Y), f(Y, Z).
        q1(Y, count(Z)) :- e(X, Y), f(Y, Z), not e(X, Z).
        q2(count(Z)) :- e(X, Y), f(Y, Z), X != Z, not s(Y).
        q3(X, Z, count(Y)) :- e(X, Y), f(Y, Z), not f(Y, X).
        q4(X, count(W)) :- e(X, Y), f(Y, Z), e(X, W).
        q5(Z, X, count(W)) :- e(X, Y), f(Y, Z), e(Z, W).
    "#;
    let mut seed = 0xd1b5_4a32_d192_ed03u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n) as u32
    };
    let mut full = 0;
    for round in 0..120 {
        let size = 6 + next(14);
        let mut pairs = || -> BTreeSet<(u32, u32)> {
            (0..size).map(|_| (next(7) + 50, next(7) + 50)).collect()
        };
        let (e, f) = (pairs(), pairs());
        let s = next(7) + 50;
        let (el, fl): (Vec<_>, Vec<_>) = (e.iter().copied().collect(), f.iter().copied().collect());
        let ex = run(src, &[("s", &[s])], &[("e", &el), ("f", &fl)], &[]);
        let mut n: [BTreeMap<Vec<u32>, u32>; 6] = Default::default();
        for &(x, y) in &e {
            for &(_, z) in f.iter().filter(|r| r.0 == y) {
                let mut add = |i: usize, times: usize, key: &[u32]| {
                    if times > 0 {
                        *n[i].entry(key.to_vec()).or_default() += times as u32;
                    }
                };
                let from = |v: u32| e.iter().filter(|r| r.0 == v).count();
                add(0, 1, &[x]);
                add(1, usize::from(!e.contains(&(x, z))), &[y]);
                add(2, usize::from(x != z && y != s), &[]);
                add(3, usize::from(!f.contains(&(y, x))), &[x, z]);
                add(4, from(x), &[x]);
                add(5, from(z), &[z, x]);
            }
        }
        full += usize::from(n.iter().all(|w| !w.is_empty()));
        for (i, n) in n.iter().enumerate() {
            let want: BTreeSet<Vec<u32>> = n
                .iter()
                .map(|(k, &c)| k.iter().copied().chain([c]).collect())
                .collect();
            assert_eq!(rows(&ex, &format!("q{i}")), want, "round {round}: q{i}");
        }
    }
    assert!(full > 30, "{full} rounds with every answer non-empty");
}

/// Counts are products, not visits: five steps over a complete graph of 100
/// nodes. One that does not fit the result is refused, never cut off.
#[test]
fn a_large_count() {
    let e: Vec<(u32, u32)> = (0..100)
        .flat_map(|x| (0..100).map(move |y| (x, y)))
        .collect();
    let src = "pred e(u32, u32). \
               q(A, count(B)) :- e(A, B), e(B, C), e(C, D), e(D, E). \
               r(A, count(B)) :- e(A, B), e(B, C), e(C, D), e(D, E), e(E, F).";
    let (ex, r) = try_run(src, &[], &[("e", &e)], &[], &[]);
    assert_eq!(rows(&ex, "q").len(), 100);
    assert!(rows(&ex, "q").contains(&vec![7, 100_000_000]));
    let why = "a count of 10000000000 does not fit u32".to_string();
    assert_eq!(r.refused, [("r".to_string(), why)]);
}
