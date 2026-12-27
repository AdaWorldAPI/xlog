//! Ground constraints reduced to `Unit` truths, and ILP tensor joins with no
//! registered mask. Expected rows come from the constraints' Datalog bodies
//! and XLOG's reference no-mask behaviour.

use xlog_core::ScalarType::{self, U64};
use xlog_cube::{CubeExecutor, Report};
use xlog_ir::ConstValue;
use xlog_logic::Compiler;

fn run(src: &str, wide: &[u64]) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (name, schema) in c.schemas() {
        let types: Vec<ScalarType> = schema.columns.iter().map(|c| c.1).collect();
        ex.declare(name, &types);
    }
    let values: Vec<ConstValue> = wide.iter().map(|&v| ConstValue::U64(v)).collect();
    let rows: Vec<&[ConstValue]> = values.iter().map(std::slice::from_ref).collect();
    ex.put_values("wide", &[U64], &rows).expect("wide rows");
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

#[test]
fn a_ground_constraint_over_unit_holds_or_violates_by_its_body() {
    let src = r#"
        pred wide(u64).
        pred next(u64).
        next(Y) :- wide(X), Y is X + cast(1, u64).
        :- not wide(5).
        :- not wide(7).
        :- next(7).
        :- next(99).
        ?- next(N).
    "#;
    // wide = {5, 6}, next = {6, 7}: not wide(5) holds, not wide(7) fails,
    // next(7) holds, next(99) fails. A violated constraint has the one row
    // `[1]`; a constraint that holds derives no row. All four ran, so
    // `relation` returns `Some(rows)` (never `None`, which is reserved for
    // undecoded/refused/absent heads); assert `Some` explicitly so an absent
    // head could not masquerade as an empty one.
    let (ex, report) = run(src, &[5, 6]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(ex.relation("__xlog_constraint_0"), Some(Vec::new()));
    assert_eq!(ex.relation("__xlog_constraint_1"), Some(vec![vec![1]]));
    assert_eq!(ex.relation("__xlog_constraint_2"), Some(vec![vec![1]]));
    assert_eq!(ex.relation("__xlog_constraint_3"), Some(Vec::new()));

    // wide empty, next empty: every `not wide` constraint fails and every
    // positive `next` constraint holds.
    let (ex, report) = run(src, &[]);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(ex.relation("__xlog_constraint_0"), Some(vec![vec![1]]));
    assert_eq!(ex.relation("__xlog_constraint_1"), Some(vec![vec![1]]));
    assert_eq!(ex.relation("__xlog_constraint_2"), Some(Vec::new()));
    assert_eq!(ex.relation("__xlog_constraint_3"), Some(Vec::new()));
    // Contrast: a constraint name outside the program is genuinely `None`.
    assert_eq!(ex.relation("__xlog_constraint_99"), None);
}

#[test]
fn an_ilp_tensor_join_without_a_mask_derives_an_empty_head() {
    // `b1(1, 2), b2(2, 3)` would join to (1, 3) if the tensor join had a mask
    // and its body ran; with no mask XLOG's executor is a no-op and the head
    // is empty, whatever `rel_index` lists. This expectation holds ONLY
    // under the no-mask invariant (xlog-cube registers no ILP masks); if mask
    // registration is introduced later, a masked join must no longer take
    // the empty-head path.
    let src = r#"
        b1(1, 2).
        b2(2, 3).
        learnable(W) :: reach(X, Y) :- b1(X, Z), b2(Z, Y).
    "#;
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile ilp");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("b1", &[(1, 2)]);
    ex.put_relation("b2", &[(2, 3)]);
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert!(report.ran.contains(&"reach".to_string()), "{report:?}");
    assert_eq!(ex.relation("reach"), Some(Vec::new()));
}

#[test]
fn a_body_reading_a_behaviour_relation_is_still_refused() {
    // Unlike `TensorMaskedJoin`'s dimension table, an ordinary body atom on
    // `functor/3`'s helper relation is a read of behaviour, which executes no
    // word on the cube.
    let src = "p(F, A) :- functor(foo(bar), F, A).";
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    let report = ex.execute_plan(&plan).expect("plan");
    assert!(
        report
            .refused
            .iter()
            .any(|(h, why)| h == "p" && why == "XLOG word 0xfffff100/0"),
        "{report:?}"
    );
}
