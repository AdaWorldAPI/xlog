//! Comparisons of typed values. Expected rows come from nested loops over the
//! values themselves, ordered by the standard library's `total_cmp` and `cmp`.

use std::cmp::Ordering;

use xlog_core::ScalarType::{self, Bool, Symbol, F32, F64, I32, I64, U32, U64};
use xlog_cube::{CubeExecutor, PlanRefusal, Report, ValueRefusal};
use xlog_ir::ConstValue;
use xlog_logic::Compiler;

const OPS: [&str; 6] = ["<", "<=", ">", ">=", "=", "!="];

fn passes(op: &str, o: Ordering) -> bool {
    match op {
        "<" => o.is_lt(),
        "<=" => o.is_le(),
        ">" => o.is_gt(),
        ">=" => o.is_ge(),
        "=" => o.is_eq(),
        "!=" => o.is_ne(),
        _ => unreachable!(),
    }
}

/// The order of two values of one type.
fn order(a: &ConstValue, b: &ConstValue) -> Ordering {
    match (a, b) {
        (ConstValue::U32(a), ConstValue::U32(b)) => a.cmp(b),
        (ConstValue::U64(a), ConstValue::U64(b)) => a.cmp(b),
        (ConstValue::I32(a), ConstValue::I32(b)) => a.cmp(b),
        (ConstValue::I64(a), ConstValue::I64(b)) => a.cmp(b),
        (ConstValue::F32(a), ConstValue::F32(b)) => a.total_cmp(b),
        (ConstValue::F64(a), ConstValue::F64(b)) => a.total_cmp(b),
        (ConstValue::Bool(a), ConstValue::Bool(b)) => a.cmp(b),
        _ => panic!("{a:?} against {b:?}"),
    }
}

/// Values of a type at the edges of its order, in no order.
fn samples(t: ScalarType) -> Vec<ConstValue> {
    match t {
        U32 => vec![7, 0, u32::MAX, 1 << 31]
            .into_iter()
            .map(ConstValue::U32)
            .collect(),
        U64 => vec![7, 0, u64::from(u32::MAX), 1 << 31]
            .into_iter()
            .map(ConstValue::U64)
            .collect(),
        I32 => vec![3, -1, i32::MAX, 0, i32::MIN, 2, -7]
            .into_iter()
            .map(ConstValue::I32)
            .collect(),
        I64 => vec![3, -1, i64::MAX, 0, i64::MIN, 2, -(1 << 40), 1 << 40]
            .into_iter()
            .map(ConstValue::I64)
            .collect(),
        F32 => vec![
            1.5,
            -0.0,
            0.0,
            f32::NAN,
            -f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -2.5,
            f32::from_bits(1),
            f32::MAX,
        ]
        .into_iter()
        .map(ConstValue::F32)
        .collect(),
        F64 => vec![
            1.5,
            -0.0,
            0.0,
            f64::NAN,
            -f64::NAN,
            f64::from_bits(f64::NAN.to_bits() | 1),
            f64::INFINITY,
            f64::NEG_INFINITY,
            -2.5,
            f64::from_bits(1),
            f64::MAX,
        ]
        .into_iter()
        .map(ConstValue::F64)
        .collect(),
        Bool => vec![ConstValue::Bool(true), ConstValue::Bool(false)],
        Symbol => ["b", "a", "c"]
            .map(|s| ConstValue::Symbol(s.to_string()))
            .to_vec(),
    }
}

/// A type as the language writes it, and constants a program can state.
fn written(t: ScalarType) -> (&'static str, Vec<(&'static str, ConstValue)>) {
    let v = ConstValue::I32;
    match t {
        I32 => ("i32", vec![("0", v(0)), ("-1", v(-1)), ("3", v(3))]),
        I64 => (
            "i64",
            vec![
                ("0", ConstValue::I64(0)),
                ("-1", ConstValue::I64(-1)),
                ("5", ConstValue::I64(5)),
            ],
        ),
        F32 => (
            "f32",
            vec![
                ("0.0", ConstValue::F32(0.0)),
                ("-2.5", ConstValue::F32(-2.5)),
                ("1.0", ConstValue::F32(1.0)),
            ],
        ),
        F64 => (
            "f64",
            vec![
                ("0.0", ConstValue::F64(0.0)),
                ("-2.5", ConstValue::F64(-2.5)),
                ("1.0", ConstValue::F64(1.0)),
            ],
        ),
        U32 => ("u32", vec![("7", ConstValue::U32(7))]),
        U64 => ("u64", vec![("7", ConstValue::U64(7))]),
        Bool => ("bool", vec![]),
        Symbol => ("symbol", vec![]),
    }
}

type Table<'a> = (&'a str, &'a [ScalarType], Vec<Vec<ConstValue>>);

fn try_run(src: &str, tables: &[Table<'_>]) -> (CubeExecutor, Report) {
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
    for (name, types, rows) in tables {
        let rows: Vec<&[ConstValue]> = rows.iter().map(Vec::as_slice).collect();
        ex.put_values(name, types, &rows).expect("typed rows");
    }
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

/// The rows of `q`, as text in order: `{:?}` tells every value apart but the
/// NaNs, whose bits are written out.
fn text(rows: &[Vec<ConstValue>]) -> Vec<String> {
    let cell = |v: &ConstValue| match v {
        ConstValue::F32(v) => format!("{v:?}/{:x}", v.to_bits()),
        ConstValue::F64(v) => format!("{v:?}/{:x}", v.to_bits()),
        other => format!("{other:?}"),
    };
    let mut rows: Vec<String> = rows
        .iter()
        .map(|r| r.iter().map(cell).collect::<Vec<_>>().join(" "))
        .collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

#[track_caller]
fn check(src: &str, tables: &[Table<'_>], want: Vec<Vec<ConstValue>>) {
    let (ex, report) = try_run(src, tables);
    assert!(report.refused.is_empty(), "{:?}\n{src}", report.refused);
    let got = ex.values("q").unwrap_or_else(|| panic!("no q: {src}"));
    assert_eq!(text(&got), text(&want), "{src}");
}

/// Every type against constants, with a number beside the value and alone.
#[test]
fn a_column_against_a_constant() {
    let (mut kept, mut dropped) = (0, 0);
    for t in [U32, U64, I32, I64, F32, F64] {
        let (name, constants) = written(t);
        let values = samples(t);
        let one: Vec<Vec<ConstValue>> = values.iter().map(|v| vec![v.clone()]).collect();
        let two: Vec<Vec<ConstValue>> = (0..)
            .zip(&values)
            .map(|(i, v)| vec![ConstValue::U32(i), v.clone()])
            .collect();
        for op in OPS {
            for (literal, constant) in &constants {
                let ok = |v: &ConstValue| passes(op, order(v, constant));
                let want: Vec<_> = one.iter().filter(|r| ok(&r[0])).cloned().collect();
                kept += want.len();
                dropped += one.len() - want.len();
                check(
                    &format!("pred s({name}). q(X) :- s(X), X {op} {literal}."),
                    &[("s", &[t], one.clone())],
                    want,
                );
                let want = two.iter().filter(|r| ok(&r[1]));
                let want: Vec<_> = want.map(|r| vec![r[0].clone()]).collect();
                check(
                    &format!("pred e(u32, {name}). q(I) :- e(I, X), X {op} {literal}."),
                    &[("e", &[U32, t], two.clone())],
                    want,
                );
            }
        }
    }
    assert!(kept > 100 && dropped > 100, "{kept} {dropped}");
}

/// Two columns against each other: of one atom, across a join, and beside a
/// wide atom.
#[test]
fn a_column_against_a_column() {
    for t in [U32, U64, I32, I64, F32, F64, Bool] {
        let (name, _) = written(t);
        let values = samples(t);
        let all: Vec<Vec<ConstValue>> = values
            .iter()
            .flat_map(|a| values.iter().map(|b| vec![a.clone(), b.clone()]))
            .collect();
        let numbered: Vec<Vec<ConstValue>> = (0..)
            .zip(&values)
            .map(|(i, v)| vec![ConstValue::U32(i % 3), v.clone()])
            .collect();
        for op in OPS {
            let ok = |a: &ConstValue, b: &ConstValue| passes(op, order(a, b));
            let want: Vec<_> = all.iter().filter(|r| ok(&r[0], &r[1])).cloned().collect();
            assert!(!want.is_empty() && want.len() < all.len());
            check(
                &format!("pred e({name}, {name}). q(X, Y) :- e(X, Y), X {op} Y."),
                &[("e", &[t, t], all.clone())],
                want,
            );
            let mut want = Vec::new();
            let mut wide = Vec::new();
            for a in &numbered {
                for b in numbered.iter().filter(|b| a[0] == b[0]) {
                    if ok(&a[1], &b[1]) {
                        want.push(vec![a[1].clone(), b[1].clone()]);
                        if a[0] == ConstValue::U32(1) {
                            wide.push(vec![a[1].clone(), b[1].clone()]);
                        }
                    }
                }
            }
            check(
                &format!("pred e(u32, {name}). q(X, Y) :- e(I, X), e(I, Y), X {op} Y."),
                &[("e", &[U32, t], numbered.clone())],
                want,
            );
            let three: Vec<Vec<ConstValue>> = numbered
                .iter()
                .map(|r| vec![r[0].clone(), ConstValue::U32(9), r[1].clone()])
                .collect();
            check(
                &format!(
                    "pred w(u32, u32, {name}). q(X, Y) :- w(I, _, X), w(I, _, Y), X {op} Y, I = 1."
                ),
                &[("w", &[U32, U32, t], three)],
                wide,
            );
        }
    }
}

/// Equal values join and different ones do not: `-0.0` is not `0.0`, and NaNs
/// are told apart by their bits.
#[test]
fn a_join_on_values() {
    for t in [I32, I64, F32, F64, Bool, Symbol] {
        let (name, _) = written(t);
        let values = samples(t);
        let left: Vec<_> = values.iter().step_by(2).cloned().collect();
        let row = |(i, v): (u32, &ConstValue)| vec![ConstValue::U32(i), v.clone()];
        let e: Vec<_> = (0..).zip(&values).map(row).collect();
        let want = e.iter().step_by(2).map(|r| vec![r[0].clone()]);
        check(
            &format!("pred s({name}). pred e(u32, {name}). q(I) :- e(I, X), s(X)."),
            &[
                ("s", &[t], left.iter().map(|v| vec![v.clone()]).collect()),
                ("e", &[U32, t], e.clone()),
            ],
            want.collect(),
        );
    }
}

#[test]
fn symbols_and_truths_against_constants() {
    let s = samples(Symbol).into_iter().map(|v| vec![v]);
    let s: Vec<Vec<ConstValue>> = s.collect();
    let named = |n: &str| vec![ConstValue::Symbol(n.to_string())];
    let tables = [("s", &[Symbol][..], s)];
    check(
        "pred s(symbol). q(X) :- s(X), X != \"a\".",
        &tables,
        vec![named("b"), named("c")],
    );
    check(
        "pred s(symbol). q(X) :- s(X), X = \"a\".",
        &tables,
        vec![named("a")],
    );
}

/// Values through a recursion: a walk that only climbs.
#[test]
fn an_order_inside_a_recursion() {
    let v = |x: f64| ConstValue::F64(x);
    let edges = [
        (-3.5, -0.0),
        (-0.0, 0.0),
        (0.0, 1e300),
        (1e300, f64::INFINITY),
        (f64::INFINITY, -3.5),
        (0.0, -0.0),
        (f64::INFINITY, f64::NAN),
    ];
    let rows: Vec<Vec<ConstValue>> = edges.iter().map(|&(a, b)| vec![v(a), v(b)]).collect();
    let climb: Vec<(f64, f64)> = edges
        .iter()
        .copied()
        .filter(|(a, b)| a.total_cmp(b).is_lt())
        .collect();
    // The climbing edges are one chain, so every later vertex is reached.
    let chain: Vec<f64> = climb.iter().map(|e| e.0).chain([f64::NAN]).collect();
    let mut want = Vec::new();
    for (i, &a) in chain.iter().enumerate() {
        want.extend(chain[i + 1..].iter().map(|&b| vec![v(a), v(b)]));
    }
    assert_eq!(want.len(), 15);
    check(
        "pred e(f64, f64). q(X, Y) :- e(X, Y), X < Y. q(X, Z) :- q(X, Y), e(Y, Z), Y < Z.",
        &[("e", &[F64, F64], rows)],
        want,
    );
}

/// `X < X` holds for nothing and `X <= X` for everything.
#[test]
fn a_column_against_itself() {
    let s: Vec<Vec<ConstValue>> = samples(F64)
        .into_iter()
        .map(|v| vec![v, ConstValue::U32(1)])
        .collect();
    let all: Vec<Vec<ConstValue>> = s.iter().map(|r| vec![r[0].clone()]).collect();
    let tables = [("e", &[F64, U32][..], s)];
    let src = |op: &str| format!("pred e(f64, u32). q(X) :- e(X, I), X {op} X.");
    check(&src("<"), &tables, Vec::new());
    check(&src("!="), &tables, Vec::new());
    check(&src("<="), &tables, all);
}

/// Ids say nothing about values: with one relation put as plain ids, a
/// comparison of a type it may hold is refused, and one it cannot hold runs.
#[test]
fn plain_ids_are_not_compared_as_values() {
    let src = "pred s(f64). pred n(u32). pred g(f64). q(X) :- s(X), X > 0.0. p(X) :- n(X), X > 1.";
    let run = |raw: &str, declare: bool| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        if declare {
            for (name, t) in [("s", F64), ("n", U32), ("g", F64), ("q", F64)] {
                ex.declare(name, &[t]);
            }
        }
        let rows = [[ConstValue::F64(1.5)], [ConstValue::F64(-1.5)]];
        ex.put_values("s", &[F64], &[&rows[0], &rows[1]])
            .expect("rows");
        ex.put_set(raw, &[0, 1, 2]);
        let report = ex.execute_plan(&plan).expect("plan");
        let why: Vec<String> = report
            .refused
            .iter()
            .map(|(h, why)| format!("{h}: {why}"))
            .collect();
        (ex, why)
    };
    // A relation of numbers beside the typed one.
    let (ex, why) = run("n", true);
    assert_eq!(why, [""; 0]);
    assert_eq!(ex.values("q"), Some(vec![vec![ConstValue::F64(1.5)]]));
    // Not declared: it may hold floats.
    let (ex, why) = run("n", false);
    assert_eq!(why, ["q: compares F64 values, and n was put as plain ids"]);
    assert_eq!(ex.relation("p"), Some(vec![vec![2]]));
    // Declared to hold floats, and the relation compared itself.
    for raw in ["g", "s"] {
        let (ex, why) = run(raw, true);
        let want = format!("q: compares F64 values, and {raw} was put as plain ids");
        assert_eq!(why, [want]);
        assert_eq!(ex.values("s"), None);
    }
}

/// An order between columns needs both types, and the same one.
#[test]
fn an_order_needs_the_types_of_its_columns() {
    let mut c = Compiler::new();
    let src = "pred e(u32, u32). q(X, Y) :- e(X, Y), X < Y.";
    let plan = c.compile(src).expect("compile");
    let run = |types: Option<&[ScalarType]>| {
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        if let Some(types) = types {
            ex.declare("e", types);
        }
        ex.put_relation("e", &[(1, 2), (2, 1), (3, 3)]);
        let report = ex.execute_plan(&plan).expect("plan");
        let why = report.refused.first().map(|(_, why)| why.to_string());
        (ex.relation("q"), why)
    };
    assert_eq!(run(Some(&[U32, U32])), (Some(vec![vec![1, 2]]), None));
    let refused = "orders two columns whose types are undeclared or differ";
    assert_eq!(run(None).1.as_deref(), Some(refused));
    assert_eq!(run(Some(&[U32, U64])).1.as_deref(), Some(refused));
}

#[test]
fn rows_that_do_not_fit_their_types_are_refused() {
    let mut ex = CubeExecutor::new();
    let (one, big) = (ConstValue::U32(1), ConstValue::U64(1 << 32));
    let mut put = |types: &[ScalarType], row: &[ConstValue]| ex.put_values("r", types, &[row]);
    assert_eq!(
        put(&[U32, U32], std::slice::from_ref(&one)),
        Err(ValueRefusal::Width)
    );
    assert_eq!(
        put(&[F64], std::slice::from_ref(&one)),
        Err(ValueRefusal::Type(F64))
    );
    assert_eq!(put(&[U64], &[big]), Err(ValueRefusal::Range(1 << 32)));
    assert_eq!(put(&[U32], &[one]), Ok(()));
}

/// One executor runs a plan twice, and typed rows give way to plain ids.
#[test]
fn a_second_run_and_a_second_put() {
    let mut c = Compiler::new();
    let src = "pred s(i64). q(X) :- s(X), X < 0.";
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.declare("q", &[I64]);
    let row = |v: i64| [ConstValue::I64(v)];
    ex.put_values("s", &[I64], &[&row(5), &row(-5), &row(-5)])
        .expect("rows");
    for _ in 0..2 {
        assert!(ex.execute_plan(&plan).expect("plan").refused.is_empty());
        assert_eq!(ex.values("q"), Some(vec![row(-5).to_vec()]));
        assert_eq!(ex.values("s").map(|r| r.len()), Some(2));
    }
    ex.put_values("s", &[I64], &[&row(-9), &row(-7), &row(1)])
        .expect("rows");
    assert!(ex.execute_plan(&plan).expect("plan").refused.is_empty());
    let q = ex.values("q").expect("q");
    assert_eq!(q, [row(-9).to_vec(), row(-7).to_vec()]);
    ex.put_set("s", &[1]);
    assert_eq!(ex.execute_plan(&plan).expect("plan").refused.len(), 1);
}

/// Each column of a joined row has the type of its own atom's column.
#[test]
fn an_order_across_two_atoms() {
    let (n, v) = (ConstValue::U32, ConstValue::F64);
    check(
        "pred e(f64, u32). q(X, Y) :- e(X, I), e(Y, I), X < Y.",
        &[(
            "e",
            &[F64, U32],
            vec![vec![v(2.0), n(1)], vec![v(-2.0), n(1)], vec![v(5.0), n(2)]],
        )],
        vec![vec![v(-2.0), v(2.0)]],
    );
}

/// The keys of a counting head are ids of values, its counts are numbers.
#[test]
fn a_selection_of_counts() {
    let (n, v) = (ConstValue::U32, ConstValue::F64);
    let e = [(2.5, 4), (2.5, 5), (0.5, 4), (3.5, 4)];
    let e: Vec<_> = e.iter().map(|&(x, i)| vec![v(x), n(i)]).collect();
    for (filter, want) in [
        ("X > 1.5", vec![(2.5, 2), (3.5, 1)]),
        ("X > 1.5, C >= 2", vec![(2.5, 2)]),
    ] {
        check(
            &format!("pred e(f64, u32). n(X, count(I)) :- e(X, I). q(X, C) :- n(X, C), {filter}."),
            &[("e", &[F64, U32], e.clone())],
            want.iter()
                .map(|&(x, c)| vec![v(x), ConstValue::U64(c)])
                .collect(),
        );
    }
}

/// The program's own seeds: unsigned ones are numbers and hide no values,
/// signed ones do not fit values that are named by their rank.
#[test]
fn the_seeds_of_a_query_beside_typed_values() {
    let src = "#pragma magic_sets = on
        pred edge(u32, u32). pred reach(u32, u32). pred w(u32, f64). pred q(u32).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        q(I) :- w(I, X), X > 0.0.
        ?- reach(1, Y).
        ?- q(I).";
    let mut c = Compiler::new();
    let mut plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    let n = ConstValue::U32;
    let edges = [(1, 2), (2, 3), (7, 8)].map(|(a, b)| [n(a), n(b)]);
    let edges: Vec<&[ConstValue]> = edges.iter().map(|r| &r[..]).collect();
    ex.put_values("edge", &[U32, U32], &edges).expect("rows");
    let w = [(4, 1.5), (5, -1.5)].map(|(i, v)| [n(i), ConstValue::F64(v)]);
    ex.put_values("w", &[U32, F64], &[&w[0], &w[1]])
        .expect("rows");
    let report = ex.execute_plan(&plan).expect("unsigned seeds");
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    assert_eq!(ex.relation("reach"), Some(vec![vec![1, 2], vec![1, 3]]));
    assert_eq!(ex.relation("q"), Some(vec![vec![4]]));

    plan.magic.seeds[0].rows = vec![vec![ConstValue::I64(1)]];
    let report = ex.execute_plan(&plan).expect("no signed values were put");
    let why: Vec<String> = report.refused.iter().map(|r| r.1.to_string()).collect();
    assert!(why.iter().any(|w| w.contains("plain ids")), "{why:?}");
    ex.put_values("z", &[I64], &[&[ConstValue::I64(-1)]])
        .expect("rows");
    let signed = ex.execute_plan(&plan).map(|r| r.refused);
    assert!(
        matches!(signed, Err(PlanRefusal::MagicSeedUnrepresentable(_))),
        "{signed:?}"
    );
}
