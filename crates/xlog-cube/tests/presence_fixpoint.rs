//! Fixpoint membership on the row-loop fallback, with Vec-only oracles.

use xlog_core::ScalarType::{self, U32};
use xlog_cube::CubeExecutor;
use xlog_ir::ConstValue;
use xlog_logic::Compiler;

fn sorted(mut rows: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn got(ex: &CubeExecutor, name: &str) -> Vec<Vec<u32>> {
    sorted(ex.relation(name).expect("relation downloaded"))
}

#[test]
fn an_unrouted_unary_scc_derives_exact_presence_rows_over_rounds() {
    let src = r#"
        pred e(u32, u32). pred s(u32). pred r(u32).
        r(P) :- s(P).
        r(Q) :- r(P), e(P, M), e(M, Q).
    "#;
    let edges = [(1u32, 2u32), (2, 3), (3, 1), (3, 4)];
    // Independent Vec-only oracle for R <- s ∪ {Q | P in R, e(P,M), e(M,Q)}.
    let mut want: Vec<u32> = vec![1];
    loop {
        let mut next = want.clone();
        for p in &want {
            for &(a, m) in &edges {
                if a != *p {
                    continue;
                }
                for &(b, q) in &edges {
                    if b == m && !next.contains(&q) {
                        next.push(q);
                    }
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        if next == want {
            break;
        }
        want = next;
    }
    let want: Vec<Vec<u32>> = want.into_iter().map(|x| vec![x]).collect();

    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("e", &edges);
    ex.put_set("s", &[1]);
    ex.demand(&["r"]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.rounds >= 1, "ran {} fixpoint rounds", report.rounds);
    assert_eq!(got(&ex, "r"), want);
}

#[test]
fn a_negated_pair_recursive_scc_adds_only_new_pairs_each_round() {
    let src = r#"
        pred e(u32, u32). pred block(u32, u32). pred reach(u32, u32).
        reach(X, Y) :- e(X, Y).
        reach(X, Z) :- reach(X, Y), e(Y, Z), not block(X, Z).
    "#;
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("e", &[(1, 2), (2, 3), (3, 4)]);
    ex.put_relation("block", &[(1, 3)]);
    ex.demand(&["reach"]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    // (2,4) is derived in a later round from (2,3) + (3,4); (1,3) is blocked
    // and (1,4) has no unblocked derivation once (1,3) is absent. Every row
    // appears once (the Vec `got` sorts, so also check raw row count).
    assert_eq!(
        got(&ex, "reach"),
        vec![vec![1, 2], vec![2, 3], vec![2, 4], vec![3, 4]]
    );
    assert_eq!(ex.relation("reach").expect("reach").len(), 4);
}

#[test]
fn a_self_supporting_fallback_cycle_needs_external_support() {
    let src = r#"
        pred e(u32, u32). pred block(u32, u32). pred a(u32, u32). pred b(u32, u32).
        a(X, Y) :- e(X, Y).
        a(X, Y) :- b(X, Y), not block(X, Y).
        b(X, Y) :- a(X, Y).
    "#;
    let run = |edges: &[(u32, u32)]| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        if !edges.is_empty() {
            ex.put_relation("e", edges);
        }
        ex.demand(&["a", "b"]);
        let report = ex.execute_plan(&plan).expect("plan");
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        ex
    };
    let empty = run(&[]);
    assert!(got(&empty, "a").is_empty(), "pure cycle stays empty");
    assert!(got(&empty, "b").is_empty(), "cycle partner stays empty");

    let seeded = run(&[(7, 9)]);
    assert_eq!(got(&seeded, "a"), vec![vec![7, 9]]);
    assert_eq!(got(&seeded, "b"), vec![vec![7, 9]]);
}

#[test]
fn computing_recursion_stays_exact_when_interned_values_grow_the_map() {
    let src = "pred base(u32, u32). pred step(u32, u32). pred val(u32, u32).
        val(N, V) :- base(N, V).
        val(M, W) :- val(N, V), step(N, M), W is V + V.";
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (name, schema) in c.schemas() {
        let types: Vec<ScalarType> = schema.columns.iter().map(|col| col.1).collect();
        ex.declare(name, &types);
    }
    let put = |ex: &mut CubeExecutor, name: &str, rows: &[[u32; 2]]| {
        let types = [U32, U32];
        let vals: Vec<Vec<ConstValue>> = rows
            .iter()
            .map(|r| r.iter().map(|&v| ConstValue::U32(v)).collect())
            .collect();
        let refs: Vec<&[ConstValue]> = vals.iter().map(Vec::as_slice).collect();
        ex.put_values(name, &types, &refs).expect("typed rows");
    };
    put(&mut ex, "base", &[[0, 1], [0, 3]]);
    let steps: Vec<[u32; 2]> = (0..6).map(|i| [i, i + 1]).collect();
    put(&mut ex, "step", &steps);
    ex.demand(&["val"]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    let mut want = Vec::new();
    for n in 0..=6u32 {
        want.push(vec![n, 1 << n]);
        want.push(vec![n, 3 << n]);
    }
    assert_eq!(got(&ex, "val"), sorted(want));
}
