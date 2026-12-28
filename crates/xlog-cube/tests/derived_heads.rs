//! Derived heads: a non-recursive derived binary head is a recipe. A
//! reader whose body names it gets the head's rules substituted in place of
//! the atom, and the head is not re-added to the cube as a relation. When
//! the substitution is refused (variable limit, expansion budget, a shape the
//! cube's walk does not take) the head is re-added and the rule reruns; the
//! report names it, with the reason. Every expected answer is written out by
//! hand from the facts.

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

fn set<const N: usize>(v: &[[u32; N]]) -> BTreeSet<Vec<u32>> {
    v.iter().map(|r| r.to_vec()).collect()
}

fn reingested(r: &Report, head: &str) -> bool {
    r.reingested.iter().any(|(h, _)| h == head)
}

fn kept(r: &Report, head: &str) -> bool {
    r.recipes.iter().any(|h| h == head)
}

fn refused(r: &Report, head: &str) -> bool {
    r.refused.iter().any(|(h, _)| h == head)
}

/// `q` is two hops, `r` one more: only `r` is wanted, and `q` is read by `r`
/// as its recipe, never as a cube relation. `q`'s rows are still returned
/// (the executor downloads every head).
#[test]
fn a_reader_composes_a_derived_head_without_reingesting_it() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred r(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z).
        r(X, W) :- q(X, Z), e(Z, W).
    "#;
    // e: 1->2, 2->3, 3->4, 4->5.
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (ex, rep) = run(src, &[("e", e)]);
    // q = two hops: (1,3) (2,4) (3,5). r = three hops: (1,4) (2,5).
    assert_eq!(rows(&ex, "q"), set(&[[1, 3], [2, 4], [3, 5]]));
    assert_eq!(rows(&ex, "r"), set(&[[1, 4], [2, 5]]));
    assert!(!reingested(&rep, "q"), "reingested: {:?}", rep.reingested);
    assert!(kept(&rep, "q"), "recipes: {:?}", rep.recipes);
    assert!(!refused(&rep, "r"), "{:?}", rep.refused);
}

/// Two rules for `q`: the reader's atom is their disjunction, ORed on the
/// planes. Neither disjunct may be dropped.
#[test]
fn every_rule_of_a_derived_head_reaches_the_reader() {
    let src = r#"
        pred e(u32, u32).
        pred f(u32, u32).
        pred q(u32, u32).
        pred r(u32, u32).
        q(X, Z) :- e(X, Z).
        q(X, Z) :- e(X, Y), e(Y, Z).
        r(X, W) :- q(X, Z), f(Z, W).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3)];
    let f: &[(u32, u32)] = &[(2, 7), (3, 8)];
    let (ex, rep) = run(src, &[("e", e), ("f", f)]);
    // q = e ∪ e∘e = (1,2) (2,3) (1,3).
    // r: (1,2)->f(2,7) = (1,7); (2,3)->f(3,8) = (2,8); (1,3)->f(3,8) = (1,8).
    assert_eq!(rows(&ex, "r"), set(&[[1, 7], [2, 8], [1, 8]]));
    // Each disjunct alone would miss one of these.
    assert!(rows(&ex, "r").contains(&vec![1, 7]));
    assert!(rows(&ex, "r").contains(&vec![1, 8]));
    assert!(!reingested(&rep, "q"), "reingested: {:?}", rep.reingested);
    assert!(kept(&rep, "q"), "recipes: {:?}", rep.recipes);
}

/// A distinctness pair inside the derived head is renamed into the reader.
#[test]
fn a_derived_heads_distinctness_survives_substitution() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred r(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z), X != Z.
        r(X, W) :- q(X, Z), e(Z, W).
    "#;
    // e: 1->2, 2->1, 1->3.
    let e: &[(u32, u32)] = &[(1, 2), (2, 1), (1, 3)];
    let (ex, rep) = run(src, &[("e", e)]);
    // e∘e: 1->2->1 (1,1); 2->1->2 (2,2); 2->1->3 (2,3). X != Z keeps (2,3).
    assert_eq!(rows(&ex, "q"), set(&[[2, 3]]));
    // r: q(2,3) then e(3,_) is empty. So r is empty; without the pair,
    // q(1,1)->e(1,2),(1,3) and q(2,2)->e(2,1) would give (1,2) (1,3) (2,1).
    assert!(rows(&ex, "r").is_empty(), "{:?}", rows(&ex, "r"));
    assert!(!reingested(&rep, "q"), "reingested: {:?}", rep.reingested);
    assert!(kept(&rep, "q"), "recipes: {:?}", rep.recipes);
}

/// A substitution past the eight-variable limit is refused before any body
/// is built; the head is re-added and the rule still answers correctly.
#[test]
fn past_the_variable_limit_the_head_is_reingested_with_its_reason() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred r(u32, u32).
        q(A, F) :- e(A, B), e(B, C), e(C, D), e(D, E2), e(E2, F).
        r(X, W) :- q(X, Y), q(Y, Z), e(Z, W).
    "#;
    // A path 1->2->...->12.
    let e: Vec<(u32, u32)> = (1..12).map(|i| (i, i + 1)).collect();
    let (ex, rep) = run(src, &[("e", &e)]);
    // q = five hops: (i, i+5) for i in 1..=7. r = 11 hops: (1, 12).
    assert_eq!(rows(&ex, "r"), set(&[[1, 12]]));
    let why = rep
        .reingested
        .iter()
        .find(|(h, _)| h == "q")
        .map(|(_, w)| w.as_str());
    assert!(
        why.is_some_and(|w| w.contains("variable limit")),
        "reingested: {:?}",
        rep.reingested
    );
    assert!(!kept(&rep, "q"));
}

/// A recursive SCC reading a derived head gets it as a relation: recursion
/// is not composed in this slice.
#[test]
fn a_recursive_reader_reads_the_derived_head_as_a_relation() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred t(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z).
        t(X, Y) :- q(X, Y).
        t(X, Z) :- t(X, Y), q(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (ex, rep) = run(src, &[("e", e)]);
    // q = (1,3) (2,4) (3,5); t = q⁺ = (1,3) (2,4) (3,5) (1,5).
    assert_eq!(rows(&ex, "t"), set(&[[1, 3], [2, 4], [3, 5], [1, 5]]));
    let why = rep
        .reingested
        .iter()
        .find(|(h, _)| h == "q")
        .map(|(_, w)| w.as_str());
    assert_eq!(why, Some("read by a recursive SCC"), "{:?}", rep.reingested);
}

/// What the demand fixture builds, measured from the cube's own counters.
/// `r` reads `q` through its recipe, so no derived relation is added to the
/// cube. `q`'s own three rows are built, by the join path, because every head
/// is downloaded; `r` adds none: the program without `r` builds the same.
#[test]
fn the_composed_reader_adds_no_relation_and_builds_no_rows() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred r(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z).
        r(X, W) :- q(X, Z), e(Z, W).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (_, rep) = run(src, &[("e", e)]);
    assert_eq!(rep.stats.relations_added, 0, "{:?}", rep.stats);
    assert_eq!(rep.stats.rows_materialized, 3, "q's rows: {:?}", rep.stats);
    assert_eq!(rep.recipes, vec!["q".to_string(), "r".to_string()]);
    let without_r = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z).
    "#;
    let (_, base) = run(without_r, &[("e", e)]);
    assert_eq!(base.stats.rows_materialized, rep.stats.rows_materialized);
}

fn run_demanded(
    src: &str,
    pairs: &[(&str, &[(u32, u32)])],
    demand: &[&str],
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
    ex.demand(demand);
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

const TWO_HOP: &str = r#"
    pred e(u32, u32).
    pred q(u32, u32).
    pred r(u32, u32).
    q(X, Z) :- e(X, Y), e(Y, Z).
    r(X, W) :- q(X, Z), e(Z, W).
"#;

/// FAILS IF: demanding only `r` changes `r`'s answer, or still builds `q`'s
/// rows. `q` is read by `r` as its recipe, so nothing needs its rows.
#[test]
fn an_undemanded_recipe_head_is_never_built() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (all_ex, all) = run(TWO_HOP, &[("e", e)]);
    let (ex, rep) = run_demanded(TWO_HOP, &[("e", e)], &["r"]);
    assert_eq!(rows(&ex, "r"), set(&[[1, 4], [2, 5]]));
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
    assert_eq!(ex.relation("q"), None, "q is not decoded");
    assert_eq!(rep.undecoded, vec!["q".to_string()]);
    assert!(all.undecoded.is_empty(), "no demand decodes everything");
    // The three rows `q`'s join built are gone; nothing replaced them.
    assert_eq!(all.stats.rows_materialized, 3);
    assert_eq!(rep.stats.rows_materialized, 0, "{:?}", rep.stats);
    assert_eq!(rep.ran, all.ran);
    assert!(rep.refused.is_empty() && rep.reingested.is_empty());
}

/// FAILS IF: a demanded head is skipped. Demanding both keeps both decoded.
#[test]
fn a_demanded_recipe_head_is_built() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (ex, rep) = run_demanded(TWO_HOP, &[("e", e)], &["q", "r"]);
    assert_eq!(rows(&ex, "q"), set(&[[1, 3], [2, 4], [3, 5]]));
    assert!(rep.undecoded.is_empty());
    assert_eq!(rep.stats.rows_materialized, 3);
}

/// FAILS IF: a head outside the demand loses the facts put for it. A head with
/// facts is built, so its reader joins them too.
#[test]
fn facts_put_for_an_undemanded_head_reach_its_reader() {
    let pairs: &[(&str, &[(u32, u32)])] =
        &[("e", &[(1, 2), (2, 3), (3, 4), (4, 5)]), ("q", &[(9, 1)])];
    let (ex, rep) = run_demanded(TWO_HOP, pairs, &["r"]);
    assert_eq!(rows(&ex, "r"), set(&[[1, 4], [2, 5], [9, 2]]));
    assert!(rep.undecoded.is_empty(), "{:?}", rep.undecoded);
}

/// FAILS IF: a continued head outside the demand is decoded anyway, or a
/// member of the same component that reads it through presence planes loses
/// its own answer.
#[test]
fn an_undemanded_continued_head_unread_outside_its_component_stays_undecoded() {
    let src = r#"
        pred e(u32, u32).
        pred r(u32, u32).
        pred s(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- s(X, Y), e(Y, Z).
        s(X, Y) :- e(X, Y).
        s(X, Z) :- r(X, Y), e(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (all_ex, all) = run(src, &[("e", e)]);
    assert!(all.continued.contains(&"r".to_string()) && all.continued.contains(&"s".to_string()));
    let (ex, rep) = run_demanded(src, &[("e", e)], &["s"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(ex.relation("r"), None);
    assert_eq!(rep.undecoded, vec!["r".to_string()]);
    assert_eq!(rows(&ex, "s"), rows(&all_ex, "s"));
    assert_eq!(rep.rounds, all.rounds);
}

/// FAILS IF: a later recipe join forces a continued head outside the demand
/// to be added to the cube or decoded during execution, or the explicit
/// download from its retained presence plane disagrees with the full answer.
#[test]
fn an_undemanded_continued_head_read_by_a_later_recipe_borrows_its_plane() {
    let src = r#"
        pred e(u32, u32).
        pred r(u32, u32).
        pred q(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
        q(X, Z) :- r(X, Y), e(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (all_ex, all) = run(src, &[("e", e)]);
    let (ex, rep) = run_demanded(src, &[("e", e)], &["q"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(rep.undecoded.is_empty(), "{:?}", rep.undecoded);
    assert!(
        !reingested(&rep, "r"),
        "r added to cube: {:?}",
        rep.reingested
    );
    assert!(rep.stats.relations_added < all.stats.relations_added);
    assert_eq!(rows(&ex, "q"), rows(&all_ex, "q"));
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
}

/// FAILS IF: a consumer that cannot read a borrowed plane (a negated atom
/// over the continued head) gets a partial answer instead of materializing
/// the plane once as a cube relation and joining the full answer.
#[test]
fn an_undemanded_continued_head_read_under_negation_is_materialized_lazily() {
    let src = r#"
        pred e(u32, u32). pred b(u32, u32).
        pred r(u32, u32). pred q(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
        q(X, Y) :- r(X, Y), not b(X, Y).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let b: &[(u32, u32)] = &[(2, 4), (3, 4)];
    let (all_ex, _) = run(src, &[("e", e), ("b", b)]);
    let (ex, rep) = run_demanded(src, &[("e", e), ("b", b)], &["q"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(
        reingested(&rep, "r"),
        "expected lazy relation add: {:?}",
        rep.reingested
    );
    assert!(rep.undecoded.is_empty());
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
    assert_eq!(rows(&ex, "q"), rows(&all_ex, "q"));
}

/// FAILS IF: map growth between a borrowed-plane continuation and its reader
/// leaves stale coordinates: every consumer and explicit download stays exact.
#[test]
fn borrowed_continued_planes_survive_map_growth_before_a_non_plane_reader() {
    let src = r#"
        pred e(u32, u32). pred v(u32, u32).
        pred r(u32, u32). pred val(u32, u32). pred q(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
        val(X, Z) :- v(X, Y), Z is Y + X.
        q(X, Y) :- r(X, Y), not val(X, Y).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let v: &[(u32, u32)] = &[(10, 50), (11, 60), (13, 80)];
    let typed_run = |demand: &[&str]| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        for (name, schema) in c.schemas() {
            let types: Vec<_> = schema.columns.iter().map(|col| col.1).collect();
            ex.declare(name, &types);
        }
        ex.put_relation("e", e);
        ex.put_relation("v", v);
        ex.demand(demand);
        let rep = ex.execute_plan(&plan).expect("plan");
        (ex, rep)
    };
    let (all_ex, _) = typed_run(&["r", "val", "q"]);
    let (ex, rep) = typed_run(&["q"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rows(&ex, "val"), rows(&all_ex, "val"));
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
    assert_eq!(rows(&ex, "q"), rows(&all_ex, "q"));
}

/// FAILS IF: facts the host put for an undemanded continued head disappear
/// when its derived rows are left undecoded.
#[test]
fn an_undemanded_continued_head_with_host_facts_is_decoded() {
    let src = r#"
        pred e(u32, u32).
        pred r(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4)];
    let (all_ex, _) = run(src, &[("e", e), ("r", &[(9, 9)])]);
    let (ex, rep) = run_demanded(src, &[("e", e), ("r", &[(9, 9)])], &["e"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(rep.undecoded.is_empty(), "{:?}", rep.undecoded);
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
}

/// FAILS IF: a deferred recipe cached while borrowing a continued plane keeps
/// a dangling operand after that head is materialized by another consumer.
#[test]
fn cached_recipe_operand_survives_later_materialization_of_borrowed_head() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32).
        pred r(u32, u32). pred q(u32, u32). pred s(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
        q(X, Z) :- r(X, Y), f(Y, Z).
        s(X, Y) :- q(X, Y), not r(X, Y).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let f: &[(u32, u32)] = &[(2, 9), (3, 8)];
    let (all_ex, _) = run(src, &[("e", e), ("f", f)]);
    let (ex, rep) = run_demanded(src, &[("e", e), ("f", f)], &["s"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(!rows(&ex, "s").is_empty(), "s is non-vacuous");
    assert_eq!(rows(&ex, "s"), rows(&all_ex, "s"));
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
}

/// FAILS IF: map growth while a borrowed plane is only recipe-read leaves its
/// rows unreachable from `relation`, or leaves cached recipes stale.
#[test]
fn borrowed_plane_rows_stay_downloadable_after_map_growth_without_materialization_retry() {
    let src = r#"
        pred e(u32, u32).
        pred r(u32, u32). pred q(u32, u32). pred val(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z).
        q(X, Z) :- r(X, Y), e(Y, Z).
        val(X, Z) :- q(X, Y), Z is Y + Y.
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let run_typed = |demand: &[&str]| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        for (name, schema) in c.schemas() {
            let types: Vec<_> = schema.columns.iter().map(|col| col.1).collect();
            ex.declare(name, &types);
        }
        ex.put_relation("e", e);
        ex.demand(demand);
        let rep = ex.execute_plan(&plan).expect("plan");
        (ex, rep)
    };
    let (all_ex, _) = run_typed(&["r", "q", "val"]);
    let (ex, rep) = run_typed(&["val"]);
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rows(&ex, "val"), rows(&all_ex, "val"));
    assert!(!rows(&ex, "val").is_empty(), "val non-vacuous");
    assert!(
        !reingested(&rep, "r"),
        "no materialization retry: {:?}",
        rep.reingested
    );
    assert!(
        ex.relation("r").is_some(),
        "r stayed downloadable after map growth"
    );
    assert_eq!(rows(&ex, "r"), rows(&all_ex, "r"));
}

/// FAILS IF: an undemanded head that a recursive reader must add to the cube
/// is added without its rows. It is decoded then, from its recipes.
#[test]
fn an_undemanded_head_read_by_recursion_is_decoded_when_added() {
    let src = r#"
        pred e(u32, u32).
        pred q(u32, u32).
        pred t(u32, u32).
        q(X, Z) :- e(X, Y), e(Y, Z).
        t(X, Y) :- q(X, Y).
        t(X, Z) :- t(X, Y), q(Y, Z).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (ex, rep) = run_demanded(src, &[("e", e)], &["t"]);
    assert_eq!(rows(&ex, "t"), set(&[[1, 3], [2, 4], [3, 5], [1, 5]]));
    assert!(reingested(&rep, "q"), "{:?}", rep.reingested);
    assert!(
        rep.undecoded.is_empty(),
        "q was decoded to be added: {:?}",
        rep.undecoded
    );
}

fn run_queries(src: &str, pairs: &[(&str, &[(u32, u32)])]) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    assert!(!plan.generated_query_rules.is_empty() || !src.contains("?-"));
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    ex.demand_queries();
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

/// FAILS IF: the demand is not the plan's query heads. With one `?-` over `r`,
/// only `__xlog_query_0` is demanded, so neither `q` nor `r` is built, and the
/// query's answer is unchanged.
#[test]
fn the_query_rules_are_the_demand() {
    let src = format!("{TWO_HOP}\n?- r(X, W).\n");
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (all_ex, _) = run(&src, &[("e", e)]);
    let (ex, rep) = run_queries(&src, &[("e", e)]);
    let want = rows(&all_ex, "__xlog_query_0");
    assert_eq!(want, set(&[[1, 4], [2, 5]]), "the query's answer");
    assert_eq!(rows(&ex, "__xlog_query_0"), want);
    assert_eq!(rep.undecoded, vec!["q".to_string(), "r".to_string()]);
    assert_eq!(ex.relation("r"), None);
}

/// FAILS IF: a plan without queries loses heads under `demand_queries`: it
/// asks nothing, so every head is decoded.
#[test]
fn a_plan_without_queries_decodes_every_head() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4), (4, 5)];
    let (ex, rep) = run_queries(TWO_HOP, &[("e", e)]);
    assert!(rep.undecoded.is_empty());
    assert_eq!(rows(&ex, "q"), set(&[[1, 3], [2, 4], [3, 5]]));
}

const MAGIC_REACH: &str = r#"
    #pragma magic_sets = on
    pred edge(u32, u32).
    pred reach(u32, u32).
    pred two(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
    two(X, Z) :- edge(X, Y), edge(Y, Z).
    ?- reach(1, Y).
"#;

fn run_magic(
    src: &str,
    report_src: &str,
    pairs: &[(&str, &[(u32, u32)])],
) -> Result<(CubeExecutor, Report), xlog_cube::PlanRefusal> {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let program = xlog_logic::parse_program(report_src).expect("parse");
    let rewrite = xlog_logic::rewrite_magic_sets(&program).expect("rewrite");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, rows) in pairs {
        ex.put_relation(n, rows);
    }
    ex.demand_magic_rewrite(&rewrite);
    let rep = ex.execute_plan(&plan)?;
    Ok((ex, rep))
}

/// The program without the pragma: the answer magic sets must preserve.
const PLAIN_REACH: &str = r#"
    pred edge(u32, u32). pred reach(u32, u32). pred two(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
    two(X, Z) :- edge(X, Y), edge(Y, Z).
    ?- reach(1, Y).
"#;

/// FAILS IF: the semijoin with the magic seed is dropped (`reach` grows to
/// every source), the query's answer differs from the program without
/// magic sets, or the demand keeps the unread recipe head `two`.
///
/// `?- reach(1, Y)` over `1->2->3, 10->11->12`. Without magic sets `reach`
/// has all six pairs; with them, only the seed's two, and the query answer
/// is unchanged.
#[test]
fn the_adorned_predicates_join_the_demand() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (10, 11), (11, 12)];
    let (plain, prep) = run(PLAIN_REACH, &[("edge", e)]);
    let (ex, rep) =
        run_magic(MAGIC_REACH, MAGIC_REACH, &[("edge", e)]).expect("the report matches the plan");
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(prep.refused.is_empty(), "{:?}", prep.refused);
    assert_eq!(
        rows(&plain, "reach"),
        set(&[[1, 2], [1, 3], [2, 3], [10, 11], [10, 12], [11, 12]])
    );
    assert_eq!(rows(&ex, "reach"), set(&[[1, 2], [1, 3]]));
    assert_eq!(
        rows(&ex, "__xlog_query_0"),
        rows(&plain, "__xlog_query_0"),
        "magic sets change no query answer"
    );
    assert!(!rows(&ex, "__xlog_query_0").is_empty());
    assert_eq!(rep.undecoded, vec!["two".to_string()]);
    assert_eq!(ex.relation("two"), None);
}

/// Compile `src` and register its relations, with `edge` as the only host
/// facts. Nothing from the compiler's magic-set report is read: whatever
/// the plan needs about its demand, it carries.
fn compiled_with_edges(src: &str, e: &[(u32, u32)]) -> (xlog_ir::ExecutionPlan, CubeExecutor) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("edge", e);
    ex.demand_queries();
    (plan, ex)
}

/// FAILS IF: a compiled magic plan is not self-contained: run with
/// `edge` as the only host facts and no rewrite report, it must answer as
/// the program without the pragma, and its derived rows must be only the
/// seed's.
#[test]
fn a_compiled_magic_plan_carries_its_own_seed() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (10, 11), (11, 12)];
    let (plain, _) = run(PLAIN_REACH, &[("edge", e)]);
    let (plan, mut ex) = compiled_with_edges(MAGIC_REACH, e);
    let seed = plan
        .magic
        .seed("__xlog_magic_reach_bf")
        .expect("the plan's seed");
    assert_eq!(seed.rows, vec![vec![xlog_ir::ConstValue::U32(1)]]);
    let rep = ex.execute_plan(&plan).expect("a seeded plan runs");
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rows(&ex, "reach"), set(&[[1, 2], [1, 3]]));
    assert_eq!(rows(&ex, "__xlog_query_0"), rows(&plain, "__xlog_query_0"));
    assert!(!rows(&ex, "__xlog_query_0").is_empty());
}

/// FAILS IF: a binary seed the plan carries loses its pairing: the bound
/// pairs must arrive as one relation of pairs, never as two sets.
#[test]
fn a_compiled_binary_seed_stays_a_relation_of_pairs() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (4, 5), (2, 5), (6, 7)];
    let (plain, _) = run(PLAIN_BB, &[("edge", e)]);
    let (plan, mut ex) = compiled_with_edges(MAGIC_BB, e);
    ex.execute_plan(&plan).expect("a seeded plan runs");
    assert_eq!(
        rows(&ex, "__xlog_magic_reach_bb"),
        set(&[[1, 3], [4, 5], [1, 7]])
    );
    let (got, all) = (rows(&ex, "reach"), rows(&plain, "reach"));
    assert!(got.is_subset(&all), "{got:?} not within {all:?}");
    assert!(got.contains(&vec![1, 3]) && got.contains(&vec![4, 5]));
    assert!(!got.contains(&vec![6, 7]));
}

/// FAILS IF: an established empty seed is confused with an absent one. A
/// seed the plan establishes with no rows is a demand for nothing: the plan
/// runs and answers nothing.
#[test]
fn an_established_empty_seed_runs_and_answers_nothing() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3)];
    let (mut plan, mut ex) = compiled_with_edges(MAGIC_REACH, e);
    plan.magic.seeds[0].rows.clear();
    let rep = ex
        .execute_plan(&plan)
        .expect("an empty seed is still a seed");
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert!(rows(&ex, "reach").is_empty());
    assert!(rows(&ex, "__xlog_query_0").is_empty());
}

/// FAILS IF: rows the host put for a magic relation are accepted when they
/// are not the plan's seed: they are another query's demand.
#[test]
fn a_seed_from_another_demand_is_refused() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (10, 11)];
    let (plan, mut ex) = compiled_with_edges(MAGIC_REACH, e);
    ex.put_set("__xlog_magic_reach_bf", &[10]);
    assert_eq!(
        ex.execute_plan(&plan).err(),
        Some(xlog_cube::PlanRefusal::MagicSeedConflict(
            "__xlog_magic_reach_bf".to_string()
        ))
    );
    // Silence twin: the plan's own seed, put by the host, runs.
    let (plan, mut ex) = compiled_with_edges(MAGIC_REACH, e);
    ex.put_set("__xlog_magic_reach_bf", &[1]);
    ex.execute_plan(&plan).expect("the same seed runs");
    assert_eq!(rows(&ex, "reach"), set(&[[1, 2], [1, 3]]));
}

/// FAILS IF: host pairs for a binary magic relation are accepted when they
/// are not the plan's pairs.
#[test]
fn a_pair_seed_from_another_demand_is_refused() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (4, 5)];
    let (plan, mut ex) = compiled_with_edges(MAGIC_BB, e);
    ex.put_relation("__xlog_magic_reach_bb", &[(1, 3), (4, 5)]);
    assert_eq!(
        ex.execute_plan(&plan).err(),
        Some(xlog_cube::PlanRefusal::MagicSeedConflict(
            "__xlog_magic_reach_bb".to_string()
        ))
    );
    // Silence twin: the plan's own pairs, in another order, run.
    let (plan, mut ex) = compiled_with_edges(MAGIC_BB, e);
    ex.put_relation("__xlog_magic_reach_bb", &[(1, 7), (4, 5), (1, 3)]);
    ex.execute_plan(&plan).expect("the same pairs run");
}

/// FAILS IF: a seed value the cube cannot hold is dropped instead of refused.
#[test]
fn a_seed_the_cube_cannot_hold_is_refused() {
    let (mut plan, mut ex) = compiled_with_edges(MAGIC_REACH, &[(1, 2)]);
    plan.magic.seeds[0].rows = vec![vec![xlog_ir::ConstValue::Symbol("a".into())]];
    assert_eq!(
        ex.execute_plan(&plan).err(),
        Some(xlog_cube::PlanRefusal::MagicSeedUnrepresentable(
            "__xlog_magic_reach_bf".to_string()
        ))
    );
}

/// FAILS IF: a plan naming a magic relation without a seed runs. Without a
/// seed every magic-guarded rule reads an empty set and the query answers
/// nothing, silently. A compiled plan always carries its seed; the seed is
/// removed here to stand for a plan built without one.
#[test]
fn a_magic_plan_without_its_seed_is_refused() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3)];
    let mut c = Compiler::new();
    let mut plan = c.compile(MAGIC_REACH).expect("compile");
    plan.magic.seeds.clear();
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("edge", e);
    assert_eq!(
        ex.execute_plan(&plan).err(),
        Some(xlog_cube::PlanRefusal::MagicSeedMissing(
            "__xlog_magic_reach_bf".to_string()
        ))
    );
    // Silence twin: the seed supplied by hand runs.
    ex.put_set("__xlog_magic_reach_bf", &[1]);
    let rep = ex.execute_plan(&plan).expect("seeded plan runs");
    assert!(rep.refused.is_empty(), "{:?}", rep.refused);
    assert_eq!(rows(&ex, "reach"), set(&[[1, 2], [1, 3]]));
}

/// FAILS IF: a report from another program is accepted: its adorned
/// predicate is not a head of this plan.
#[test]
fn a_report_from_another_program_is_refused() {
    let other = r#"
        #pragma magic_sets = on
        pred edge(u32, u32).
        pred path(u32, u32).
        path(X, Y) :- edge(X, Y).
        path(X, Z) :- path(X, Y), edge(Y, Z).
        ?- path(1, Y).
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3)];
    let got = run_magic(MAGIC_REACH, other, &[("edge", e)]).err();
    assert!(
        matches!(got, Some(xlog_cube::PlanRefusal::DemandMismatch(ref p)) if p == "path"),
        "{got:?}"
    );
}

/// Two bound arguments: XLOG generates a binary magic relation
/// (`__xlog_magic_reach_bb`), whose seeds are pairs.
const MAGIC_BB: &str = r#"
    #pragma magic_sets = on
    pred edge(u32, u32). pred reach(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
    ?- reach(1, 3).
    ?- reach(4, 5).
    ?- reach(1, 7).
"#;

const PLAIN_BB: &str = r#"
    pred edge(u32, u32). pred reach(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
    ?- reach(1, 3).
    ?- reach(4, 5).
    ?- reach(1, 7).
"#;

/// FAILS IF: a two-bound-argument demand loses its pairing or its seeds:
/// a demanded pair is derived differently from the program without magic
/// sets, or the undemanded component is still derived. The seeds `(1,3)`,
/// `(4,5)`, `(1,7)` are one binary relation: the body walk reads
/// `edge(X, Y), magic(X, Y)` as two atoms over the same two variables, never
/// as two independent masks. `1 -> 7` is unreachable (`6 -> 7` is another
/// component).
///
/// A ground query's head is a computed constant column, which the cube
/// refuses with and without magic sets; the refusals are asserted equal, so
/// the witness is `reach` on the demanded pairs.
#[test]
fn a_correlated_demand_is_a_binary_seed_relation() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (4, 5), (2, 5), (6, 7)];
    let (plain, prep) = run(PLAIN_BB, &[("edge", e)]);
    let (ex, rep) = run_magic(MAGIC_BB, MAGIC_BB, &[("edge", e)]).expect("plan");
    assert!(!refused(&rep, "reach"), "{:?}", rep.refused);
    assert_eq!(rep.refused, prep.refused, "magic sets change no refusal");
    assert_eq!(
        rows(&ex, "__xlog_magic_reach_bb"),
        set(&[[1, 3], [4, 5], [1, 7]]),
        "the seeds are one relation of pairs"
    );
    let (got, all) = (rows(&ex, "reach"), rows(&plain, "reach"));
    for pair in [[1u32, 3], [4, 5], [1, 7]] {
        assert_eq!(
            got.contains(pair.as_slice()),
            all.contains(pair.as_slice()),
            "{pair:?}"
        );
    }
    assert!(got.contains(&vec![1, 3]) && got.contains(&vec![4, 5]));
    assert!(!all.contains(&vec![1, 7]));
    // Every derived row is a real one, and the demand prunes: the component
    // 6 -> 7 is not derived.
    assert!(got.is_subset(&all), "{got:?} not within {all:?}");
    assert!(all.contains(&vec![6, 7]));
    assert!(!got.contains(&vec![6, 7]));
}

/// FAILS IF: a missing binary seed runs instead of being refused.
#[test]
fn a_missing_binary_seed_is_refused() {
    let mut c = Compiler::new();
    let mut plan = c.compile(MAGIC_BB).expect("compile");
    plan.magic.seeds.clear();
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("edge", &[(1, 2), (2, 3)]);
    assert_eq!(
        ex.execute_plan(&plan).err(),
        Some(xlog_cube::PlanRefusal::MagicSeedMissing(
            "__xlog_magic_reach_bb".to_string()
        ))
    );
    // Silence twin: supplied by hand, it runs.
    ex.put_relation("__xlog_magic_reach_bb", &[(1, 3)]);
    assert!(ex.execute_plan(&plan).is_ok());
}

/// A one-column recursive head with a bound query: `r(X)` holds when `X`
/// reaches a goal. The rewrite guards both rules with the unary seed and
/// derives the seed itself recursively (`magic(Y) :- magic(X), e(X, Y)`);
/// the cube's existing set algebra (Set and Reach routes) is expected to run
/// it, with no new path.
const MAGIC_UNARY: &str = r#"
    #pragma magic_sets = on
    pred e(u32, u32). pred start(u32). pred r(u32).
    r(X) :- start(X).
    r(X) :- e(X, Y), r(Y).
    ?- r(1).
"#;

const PLAIN_UNARY: &str = r#"
    pred e(u32, u32). pred start(u32). pred r(u32).
    r(X) :- start(X).
    r(X) :- e(X, Y), r(Y).
    ?- r(1).
"#;

/// FAILS IF: a one-column recursion that steps backwards (`r(X) :- e(X, Y),
/// r(Y)`: X reaches a start) is refused, answers differently from a hand
/// count, or changes its answer under magic sets.
///
/// `e` is `1 -> 2 -> 3` and `7 -> 8`, `start = {3, 8}`. Without magic sets
/// `r = {1, 2, 3, 7, 8}`. With them the demand of `?- r(1)` is `{1, 2, 3}`
/// (the positions reachable from 1), so `r` is `{1, 2, 3}`: the component
/// `7 -> 8`, which no query demands, is not derived. Every derived row is a
/// row of the plain answer, and the demanded position 1 is in both.
#[test]
fn a_unary_backward_recursion_runs_with_and_without_magic() {
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (7, 8)];
    let run_sets = |src: &str| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        ex.put_relation("e", e);
        ex.put_set("start", &[3, 8]);
        let rep = ex.execute_plan(&plan).expect("plan");
        (ex, rep)
    };
    let (plain, prep) = run_sets(PLAIN_UNARY);
    let (magic, mrep) = run_sets(MAGIC_UNARY);
    assert!(!refused(&prep, "r"), "{:?}", prep.refused);
    assert!(!refused(&mrep, "r"), "{:?}", mrep.refused);
    assert_eq!(rows(&plain, "r"), set(&[[1], [2], [3], [7], [8]]));
    assert_eq!(rows(&magic, "__xlog_magic_r_b"), set(&[[1], [2], [3]]));
    assert_eq!(rows(&magic, "r"), set(&[[1], [2], [3]]));
    assert!(rows(&magic, "r").is_subset(&rows(&plain, "r")));
    // Both heads take the Reach route: `r` backwards in both runs, the magic
    // demand forwards. The ground query's head is a computed column, refused
    // with and without magic sets alike, so `r` is the witness.
    let reach = |h: &str| (h.to_string(), "reach".to_string());
    assert_eq!(prep.routed, vec![reach("r")]);
    assert_eq!(mrep.routed, vec![reach("__xlog_magic_r_b"), reach("r")]);
    assert_eq!(mrep.refused, prep.refused, "magic sets change no refusal");
}
