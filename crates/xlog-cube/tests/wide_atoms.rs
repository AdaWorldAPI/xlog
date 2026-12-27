//! Bodies that join or filter a relation of more than two columns. Expected
//! rows are written out by hand, or computed by the nested loops next to the
//! check.

use std::collections::BTreeSet;

use xlog_cube::{CubeExecutor, PlanRefusal, Report};
use xlog_logic::Compiler;

type Pairs<'a> = &'a [(&'a str, &'a [(u32, u32)])];
type Triples<'a> = &'a [(&'a str, &'a [[u32; 3]])];

fn try_run(
    src: &str,
    pairs: Pairs<'_>,
    triples: Triples<'_>,
) -> (CubeExecutor, Result<Report, PlanRefusal>) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    for (n, rows) in triples {
        let rows: Vec<&[u32]> = rows.iter().map(|r| r.as_slice()).collect();
        ex.put_rows(n, 3, &rows);
    }
    let report = ex.execute_plan(&plan);
    (ex, report)
}

/// Every rule ran.
fn run(src: &str, pairs: Pairs<'_>, triples: Triples<'_>) -> CubeExecutor {
    let (ex, r) = try_run(src, pairs, triples);
    let r = r.expect("plan");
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

/// A role table of three columns joined on its first, as in XLOG's permission
/// program: every column kept, and only two.
#[test]
fn a_wide_base_is_joined_on_one_column() {
    let src = r#"
        pred effective_role(u32, u32). pred role_perm(u32, u32, u32).
        pred user_grant(u32, u32, u32, u32). pred user_res(u32, u32).
        user_grant(U, R, Res, Perm) :- effective_role(U, R), role_perm(R, Res, Perm).
        user_res(U, Res) :- effective_role(U, R), role_perm(R, Res, Perm).
    "#;
    let ex = run(
        src,
        &[("effective_role", &[(10, 1), (10, 2), (11, 2), (12, 9)])],
        &[("role_perm", &[[1, 100, 3], [2, 100, 2], [2, 101, 2]])],
    );
    assert_eq!(
        rows(&ex, "user_grant"),
        set(&[
            [10, 1, 100, 3],
            [10, 2, 100, 2],
            [10, 2, 101, 2],
            [11, 2, 100, 2],
            [11, 2, 101, 2]
        ])
    );
    assert_eq!(
        rows(&ex, "user_res"),
        set(&[[10, 100], [10, 101], [11, 100], [11, 101]])
    );
}

/// XLOG's order program. A row is one row: order 1002 pairs customer 1 with
/// supplier 11, and reading its columns apart would match customer 1's city
/// with the supplier of another order.
#[test]
fn the_columns_of_one_row_stay_together() {
    let src = r#"
        pred order(u32, u32, u32). pred customer(u32, u32). pred supplier(u32, u32).
        pred local_order(u32, u32, u32, u32). pred same(u32, u32).
        local_order(O, C, S, City) :- order(O, C, S), customer(C, City), supplier(S, City).
        same(C, S) :- order(O, C, S), customer(C, City), supplier(S, City).
    "#;
    let ex = run(
        src,
        &[
            ("customer", &[(1, 100), (2, 100), (3, 200)]),
            ("supplier", &[(10, 100), (11, 200), (12, 300)]),
        ],
        &[(
            "order",
            &[
                [1001, 1, 10],
                [1002, 1, 11],
                [1003, 2, 10],
                [1004, 3, 11],
                [1005, 3, 12],
            ],
        )],
    );
    assert_eq!(
        rows(&ex, "local_order"),
        set(&[[1001, 1, 10, 100], [1003, 2, 10, 100], [1004, 3, 11, 200]])
    );
    assert_eq!(rows(&ex, "same"), set(&[[1, 10], [2, 10], [3, 11]]));
}

/// Rows are named by map positions, filled with ids the program does not use.
/// They are taken from the top of the range, where these ids lie.
#[test]
fn ids_at_the_top_of_the_range_join() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32). pred h(u32, u32, u32).
        h(A, B, D) :- t(A, B, C), e(C, D).
    "#;
    const TOP: u32 = u32::MAX;
    let ex = run(
        src,
        &[("e", &[(TOP, TOP - 1), (7, TOP - 200)])],
        &[(
            "t",
            &[[TOP - 1, TOP - 200, TOP], [TOP - 2, 5, 7], [1, 2, 3]],
        )],
    );
    assert_eq!(
        rows(&ex, "h"),
        set(&[[TOP - 1, TOP - 200, TOP - 1], [TOP - 2, 5, TOP - 200]])
    );
}

/// Columns no other atom names: dropped where only existence is asked, and
/// one row each where the head keeps them. A repeated row counts once.
#[test]
fn an_unused_column_is_existence_or_a_row_of_its_own() {
    let src = r#"
        pred r(u32, u32, u32). pred s(u32, u32).
        pred there(u32, u32). pred first(u32). pred all(u32, u32, u32, u32).
        there(A, D) :- r(A, B, C), s(B, D).
        first(A) :- r(A, B, C), s(B, D).
        all(A, B, C, D) :- r(A, B, C), s(B, D).
    "#;
    let ex = run(
        src,
        &[("s", &[(2, 9)])],
        &[("r", &[[1, 2, 5], [1, 2, 6], [1, 2, 6], [1, 3, 5]])],
    );
    assert_eq!(rows(&ex, "there"), set(&[[1, 9]]));
    assert_eq!(rows(&ex, "first"), set(&[[1]]));
    assert_eq!(rows(&ex, "all"), set(&[[1, 2, 5, 9], [1, 2, 6, 9]]));
}

/// Constants in one or two columns, alone and inside a join, a repeated
/// variable, `!=`, and a constant that occurs in no relation.
#[test]
fn constants_and_repeated_variables_select_rows() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32).
        pred one(u32, u32). pred two(u32). pred join(u32, u32). pred same(u32).
        pred apart(u32, u32). pred none(u32). pred ground().
        one(X, Y) :- t(X, 7, Y).
        two(X) :- t(X, 7, 8).
        join(X, Z) :- t(X, 7, Y), e(Y, Z).
        same(X) :- t(X, Y, X).
        apart(X, Y) :- t(X, 7, Y), e(Y, Z), X != Y.
        none(X) :- t(X, 7, 4000000000).
        ground() :- t(1, 7, 8).
    "#;
    let ex = run(
        src,
        &[("e", &[(8, 20), (9, 21), (3, 22)])],
        &[(
            "t",
            &[[1, 7, 8], [2, 7, 9], [3, 7, 3], [4, 6, 8], [5, 7, 10]],
        )],
    );
    assert_eq!(rows(&ex, "one"), set(&[[1, 8], [2, 9], [3, 3], [5, 10]]));
    assert_eq!(rows(&ex, "two"), set(&[[1]]));
    assert_eq!(rows(&ex, "join"), set(&[[1, 20], [2, 21], [3, 22]]));
    assert_eq!(rows(&ex, "same"), set(&[[3]]));
    assert_eq!(rows(&ex, "apart"), set(&[[1, 8], [2, 9]]));
    assert!(rows(&ex, "none").is_empty());
    assert_eq!(rows(&ex, "ground"), BTreeSet::from([vec![]]));
}

/// XLOG's support program: a wide head that only copies a wide base, joined
/// with another, under a seven-column head that names two variables twice.
#[test]
fn a_wide_head_may_name_a_variable_twice() {
    let src = r#"
        pred commit(u32, u32, u32). pred body(u32, u32, u32).
        pred usable(u32, u32, u32).
        pred support(u32, u32, u32, u32, u32, u32, u32).
        pred args(u32, u32).
        usable(P, A0, A1) :- commit(P, A0, A1).
        support(H, V0, V1, R, B, V0, V1) :- body(R, H, B), usable(B, V0, V1).
        args(X, Y) :- support(_, X, _, _, _, Y, _).
    "#;
    let ex = run(
        src,
        &[],
        &[
            ("commit", &[[12, 22, 23], [13, 24, 25], [14, 1, 1]]),
            ("body", &[[4, 6, 12], [5, 7, 13]]),
        ],
    );
    assert_eq!(
        rows(&ex, "support"),
        set(&[[6, 22, 23, 4, 12, 22, 23], [7, 24, 25, 5, 13, 24, 25]])
    );
    assert_eq!(rows(&ex, "args"), set(&[[22, 22], [24, 24]]));
}

/// Facts a host states for a wide head are part of it for every reader, and a
/// wide relation nobody supplies is empty.
#[test]
fn stated_and_unsupplied_wide_relations() {
    let src = r#"
        pred e(u32, u32). pred w(u32, u32, u32). pred unset(u32, u32, u32).
        pred h(u32, u32). pred g(u32, u32).
        w(X, Y, Z) :- e(X, Y), e(Y, Z).
        h(X, U) :- w(X, Y, Z), e(Z, U).
        g(X, U) :- unset(X, Y, Z), e(Z, U).
    "#;
    let ex = run(
        src,
        &[("e", &[(1, 2), (2, 3), (3, 4)])],
        &[("w", &[[7, 7, 1]])],
    );
    assert_eq!(rows(&ex, "w"), set(&[[1, 2, 3], [2, 3, 4], [7, 7, 1]]));
    assert_eq!(rows(&ex, "h"), set(&[[1, 4], [7, 2]]));
    assert!(rows(&ex, "g").is_empty());
}

/// Facts stated for a wide head reach a reader that only projects or filters
/// it, not just one that joins it.
#[test]
fn stated_wide_facts_reach_a_projection() {
    let src = r#"
        pred e(u32, u32). pred w(u32, u32, u32).
        pred p(u32, u32). pred q(u32, u32). pred f(u32, u32). pred v(u32, u32, u32).
        pred o(u32).
        w(X, Y, Z) :- e(X, Y), e(Y, Z).
        p(X, Z) :- w(X, Y, Z).
        q(Z, Y) :- w(X, Y, Z).
        f(X, Y) :- w(X, Y, 1).
        v(Z, Y, X) :- w(X, Y, Z).
        o(X) :- w(X, Y, Z).
    "#;
    let ex = run(src, &[("e", &[(1, 2), (2, 3)])], &[("w", &[[7, 7, 1]])]);
    assert_eq!(rows(&ex, "w"), set(&[[1, 2, 3], [7, 7, 1]]));
    assert_eq!(rows(&ex, "p"), set(&[[1, 3], [7, 1]]));
    assert_eq!(rows(&ex, "q"), set(&[[1, 7], [3, 2]]));
    assert_eq!(rows(&ex, "f"), set(&[[7, 7]]));
    assert_eq!(rows(&ex, "v"), set(&[[1, 7, 7], [3, 2, 1]]));
    assert_eq!(rows(&ex, "o"), set(&[[1], [7]]));
}

/// The limits, each refused by name and never answered in part: more rows
/// than the tile has positions, more than eight variables, and a wide member
/// of the reader's own recursive component. One row fewer still runs.
#[test]
fn past_a_limit_the_rule_is_refused_by_name() {
    let src = "pred t(u32, u32, u32). pred e(u32, u32). pred h(u32, u32). \
               h(X, U) :- t(X, Y, Z), e(Z, U).";
    let all: Vec<[u32; 3]> = (0..257).map(|i| [i / 20, i % 20, 3]).collect();
    let e: &[(u32, u32)] = &[(3, 4)];
    let ex = run(src, &[("e", e)], &[("t", &all[..256])]);
    assert_eq!(rows(&ex, "h").len(), 13);
    let (ex, r) = try_run(src, &[("e", e)], &[("t", &all)]);
    assert_eq!(
        r.expect("plan").refused,
        [(
            "h".to_string(),
            "a joined wide relation has 257 rows; one tile holds 256".to_string()
        )]
    );
    assert!(ex.relation("h").is_none());

    // Five columns and four rows: nine variables.
    let src = "pred t(u32, u32, u32). pred h(u32, u32). \
               h(A, E) :- t(A, B, C), t(B, C, D), t(C, D, E), t(D, E, A).";
    let (_, r) = try_run(src, &[], &[("t", &[[1, 1, 1]])]);
    assert_eq!(
        r.expect("plan").refused,
        [(
            "h".to_string(),
            "substitution refused: variable limit".to_string()
        )]
    );

    let src = "pred e(u32, u32). pred w(u32, u32, u32). \
               w(X, Y, Z) :- e(X, Y), e(Y, Z). \
               w(X, Y, Z) :- w(X, Y, U), e(U, Z).";
    let (_, r) = try_run(src, &[("e", &[(1, 2), (2, 3)])], &[]);
    let r = r.expect("plan");
    assert!(
        r.refused
            .iter()
            .any(|(h, why)| h == "w" && why.contains("wide member of its own recursive SCC")),
        "{r:?}"
    );
}

/// Rows of another width than the relation's are refused, whichever method
/// gave them.
#[test]
fn rows_of_another_width_are_refused() {
    let src = "pred t(u32, u32, u32). pred e(u32, u32). pred h(u32, u32). \
               h(X, U) :- t(X, Y, Z), e(Z, U).";
    for (pairs, triples, name) in [
        (&[("t", &[(1, 2)][..])][..], &[][..], "t"),
        (&[][..], &[("e", &[[1, 2, 3]][..])][..], "e"),
    ] {
        let (_, r) = try_run(src, pairs, triples);
        assert_eq!(r.unwrap_err(), PlanRefusal::RowWidth(name.to_string()));
    }
}

/// Random relations against nested loops: a wide atom in the middle of a
/// chain, twice in one body, under a constant, and behind a derived head.
#[test]
fn wide_joins_agree_with_nested_loops() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32).
        pred mid(u32, u32). pred twice(u32, u32, u32, u32). pred at(u32, u32).
        pred d(u32, u32). pred far(u32, u32).
        mid(A, F) :- e(A, B), t(B, C, D), e(D, F).
        twice(A, B, C, D) :- t(A, B, C), t(B, C, D).
        at(A, D) :- t(A, 11, C), e(C, D).
        d(A, C) :- t(A, B, C), B != C.
        far(A, F) :- d(A, C), t(C, D, E), e(E, F).
        pred pick(u32, u32). pred kept(u32, u32, u32). pred drop(u32, u32, u32).
        pick(A, C) :- t(A, 11, C).
        kept(A, C, F) :- pick(A, C), e(C, F).
        drop(A, F, C) :- e(A, B), t(B, C, D), e(D, F).
    "#;
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n) as u32
    };
    let mut full = 0;
    for round in 0..80 {
        let size = 4 + next(20);
        let t: Vec<[u32; 3]> = (0..size)
            .map(|_| [next(6) + 10, next(6) + 10, next(6) + 10])
            .collect();
        let e: Vec<(u32, u32)> = (0..size).map(|_| (next(6) + 10, next(6) + 10)).collect();
        let ex = run(src, &[("e", &e)], &[("t", &t)]);
        let mut want: [BTreeSet<Vec<u32>>; 7] = Default::default();
        let [mid, twice, at, d, far, kept, drop] = &mut want;
        for &[a, b, c] in &t {
            for &(x, y) in &e {
                for &(u, v) in &e {
                    if y == a && u == c {
                        mid.insert(vec![x, v]);
                        drop.insert(vec![x, v, b]);
                    }
                }
                if b == 11 && x == c {
                    at.insert(vec![a, y]);
                    kept.insert(vec![a, c, y]);
                }
            }
            if b != c {
                d.insert(vec![a, c]);
            }
            for &[a2, b2, c2] in &t {
                if a2 == b && b2 == c {
                    twice.insert(vec![a, b, c, c2]);
                }
                for &(x, y) in &e {
                    if b != c && a2 == c && x == c2 {
                        far.insert(vec![a, y]);
                    }
                }
            }
        }
        full += usize::from(want.iter().all(|w| !w.is_empty()));
        for (name, want) in ["mid", "twice", "at", "d", "far", "kept", "drop"]
            .iter()
            .zip(&want)
        {
            assert_eq!(&rows(&ex, name), want, "round {round}: {name}");
        }
    }
    assert!(full > 30, "{full} rounds with every answer non-empty");
}

/// A repeated variable in a wide atom inside a join: only the rows whose two
/// columns agree take part.
#[test]
fn a_repeated_variable_inside_a_join_selects_rows() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32). pred h(u32, u32).
        h(X, Z) :- t(X, Y, X), e(Y, Z).
    "#;
    let ex = run(
        src,
        &[("e", &[(5, 8), (6, 9)])],
        &[("t", &[[1, 5, 1], [2, 5, 3], [4, 6, 4]])],
    );
    assert_eq!(rows(&ex, "h"), set(&[[1, 8], [4, 9]]));
}

/// A derived head over a wide atom is substituted into its readers, a wide
/// one included: the hidden row and the constant do not count as variables
/// the reader's head drops, so the head never has to be stored first.
#[test]
fn a_head_over_a_wide_atom_is_substituted() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32).
        pred pick(u32, u32). pred kept(u32, u32, u32).
        pick(A, C) :- t(A, 11, C).
        kept(A, C, F) :- pick(A, C), e(C, F).
    "#;
    let (ex, r) = try_run(
        src,
        &[("e", &[(3, 8)])],
        &[("t", &[[1, 11, 3], [2, 12, 3]])],
    );
    let r = r.expect("plan");
    assert_eq!(rows(&ex, "kept"), set(&[[1, 3, 8]]));
    assert!(r.reingested.is_empty(), "{:?}", r.reingested);
}

/// Heads that keep some of the variables: of a wide atom's row, of a join whose
/// dropped part has many witnesses, beside a negated atom, and one variable
/// twice. A head read by a later rule is the same set.
#[test]
fn heads_that_drop_variables() {
    let src = r#"
        pred t(u32, u32, u32). pred e(u32, u32). pred f(u32, u32).
        pred perm(u32, u32, u32). pred some(u32, u32, u32). pred no(u32, u32, u32).
        pred twice(u32, u32). pred on(u32, u32, u32). pred back(u32, u32).
        perm(U, Res, P) :- e(U, R), t(R, Res, P).
        some(A, D, C) :- e(A, B), e(B, C), e(C, D), e(D, F).
        no(A, B, D) :- e(A, B), e(B, C), e(C, D), not f(C, A).
        twice(A, A) :- e(A, B).
        on(U, P, Z) :- perm(U, Res, P), e(P, Z).
        back(P, U) :- perm(U, Res, P).
    "#;
    // 1 and 2 share roles 3 and 4, which grant the same.
    let e: &[(u32, u32)] = &[(1, 3), (1, 4), (2, 3), (2, 4), (3, 1), (4, 1)];
    let t: &[[u32; 3]] = &[[3, 50, 1], [4, 50, 1], [4, 51, 9]];
    let ex = run(src, &[("e", e), ("f", &[(1, 1), (3, 4)])], &[("t", t)]);
    assert_eq!(
        rows(&ex, "perm"),
        set(&[[1, 50, 1], [1, 51, 9], [2, 50, 1], [2, 51, 9]])
    );
    let some = [[1, 3, 1], [1, 4, 1], [2, 3, 1], [2, 4, 1]];
    let odd = [[3, 1, 3], [3, 1, 4], [4, 1, 3], [4, 1, 4]];
    assert_eq!(rows(&ex, "some"), &set(&some) | &set(&odd));
    // 1 is cut off at C = 1; 4 loses C = 3 and keeps C = 4.
    let no = [
        [2, 3, 3],
        [2, 3, 4],
        [2, 4, 3],
        [2, 4, 4],
        [3, 1, 1],
        [4, 1, 1],
    ];
    assert_eq!(rows(&ex, "no"), set(&no));
    assert_eq!(rows(&ex, "twice"), set(&[[1, 1], [2, 2], [3, 3], [4, 4]]));
    assert_eq!(
        rows(&ex, "on"),
        set(&[[1, 1, 3], [1, 1, 4], [2, 1, 3], [2, 1, 4]])
    );
    assert_eq!(rows(&ex, "back"), set(&[[1, 1], [1, 2], [9, 1], [9, 2]]));
}
