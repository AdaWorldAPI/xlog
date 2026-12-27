//! Rules that compute. Expected rows come from Rust's own arithmetic over the
//! same facts.

use xlog_core::ScalarType::{self, F64, I32, I64, U32};
use xlog_cube::{CubeExecutor, Report};
use xlog_ir::{ConstValue, ProjectExpr, RirNode};
use xlog_logic::Compiler;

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

fn run(src: &str, tables: &[Table<'_>]) -> CubeExecutor {
    let (ex, report) = try_run(src, tables);
    assert!(report.refused.is_empty(), "{:?}\n{src}", report.refused);
    ex
}

/// The single refusal's text.
fn refused(src: &str, tables: &[Table<'_>], head: &str) -> String {
    let (_, report) = try_run(src, tables);
    let mut why = report.refused.into_iter().filter(|r| r.0 == head);
    why.next().unwrap_or_else(|| panic!("{head} ran: {src}")).1
}

fn numbers(rows: &[&[u32]]) -> Vec<Vec<ConstValue>> {
    let row = |r: &&[u32]| r.iter().map(|&v| ConstValue::U32(v)).collect();
    rows.iter().map(row).collect()
}

fn sorted(mut rows: Vec<Vec<u32>>) -> Vec<Vec<u32>> {
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn ids(ex: &CubeExecutor, head: &str) -> Vec<Vec<u32>> {
    sorted(ex.relation(head).unwrap_or_else(|| panic!("no {head}")))
}

const PAIRS: [(u32, u32); 9] = [
    (10, 5),
    (3, 4),
    (0, 0),
    (7, 0),
    (0, 7),
    (u32::MAX, 1),
    (u32::MAX, u32::MAX),
    (1, 2),
    (1 << 31, 2),
];

fn pairs() -> Table<'static> {
    let rows: Vec<[u32; 2]> = PAIRS.iter().map(|&(a, b)| [a, b]).collect();
    let rows: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
    ("p", &[U32, U32], numbers(&rows))
}

/// Each operator, with wrapping, and division and remainder by zero as the
/// language defines them.
#[test]
fn every_operator_on_u32() {
    type Op = fn(u32, u32) -> u32;
    let ops: [(&str, Op); 7] = [
        ("X + Y", |x, y| x.wrapping_add(y)),
        ("X - Y", |x, y| x.wrapping_sub(y)),
        ("X * Y", |x, y| x.wrapping_mul(y)),
        ("X / Y", |x, y| x.checked_div(y).unwrap_or(u32::MAX)),
        ("X % Y", |x, y| x.checked_rem(y).unwrap_or(0)),
        ("min(X, Y)", |x, y| x.min(y)),
        ("max(X, Y)", |x, y| x.max(y)),
    ];
    for (text, op) in ops {
        let src = format!(
            "pred p(u32, u32). q(X, Y, Z) :- p(X, Y), Z is {text}. z(Z) :- p(X, Y), Z is {text}."
        );
        let ex = run(&src, &[pairs()]);
        let all = PAIRS.iter().map(|&(x, y)| vec![x, y, op(x, y)]);
        assert_eq!(ids(&ex, "q"), sorted(all.collect()), "{text}");
        let one = PAIRS.iter().map(|&(x, y)| vec![op(x, y)]);
        assert_eq!(ids(&ex, "z"), sorted(one.collect()), "{text}");
    }
}

/// Steps over steps, and a comparison of a computed column with a constant,
/// with an operand and with another computed column.
#[test]
fn chains_and_filters_over_computed_columns() {
    let src = "pred p(u32, u32).
        squares(X, Y, S) :- p(X, Y), A is X * X, B is Y * Y, S is A + B.
        above(X, Z) :- p(X, Y), Z is X + Y, Z > 7.
        wrapped(X, Y) :- p(X, Y), Z is X + Y, Z < X.
        apart(X, Y) :- p(X, Y), A is X + Y, B is X * Y, A < B.";
    let ex = run(src, &[pairs()]);
    let of = |f: &dyn Fn(u32, u32) -> Option<Vec<u32>>| {
        sorted(PAIRS.iter().filter_map(|&(x, y)| f(x, y)).collect())
    };
    let squares = of(&|x, y| {
        let sum = x.wrapping_mul(x).wrapping_add(y.wrapping_mul(y));
        Some(vec![x, y, sum])
    });
    assert_eq!(ids(&ex, "squares"), squares);
    let above = of(&|x, y| Some(vec![x, x.wrapping_add(y)]).filter(|r| r[1] > 7));
    assert!(!above.is_empty() && above.len() < PAIRS.len());
    assert_eq!(ids(&ex, "above"), above);
    let wrapped = of(&|x, y| (x.wrapping_add(y) < x).then(|| vec![x, y]));
    assert!(!wrapped.is_empty());
    assert_eq!(ids(&ex, "wrapped"), wrapped);
    let apart = of(&|x, y| (x.wrapping_add(y) < x.wrapping_mul(y)).then(|| vec![x, y]));
    assert!(!apart.is_empty());
    assert_eq!(ids(&ex, "apart"), apart);
}

/// A computed value the program never stated joins, is compared, counted and
/// negated by later rules.
#[test]
fn later_rules_read_computed_values() {
    let src = "pred p(u32, u32). pred e(u32, u32).
        s(X, Z) :- p(X, Y), Z is X + Y.
        joined(X, W) :- s(X, Z), e(Z, W).
        twice(X, W) :- s(X, Z), s(Z, W).
        small(Z) :- s(X, Z), Z < 100, Z != 8.
        order(X, Z) :- s(X, Z), X < Z.
        without(X) :- e(X, W), not small(X).
        n(count(Z)) :- s(X, Z).
        three(X, Z, W) :- s(X, Z), W is X * Z.
        wide(X, W) :- three(X, Z, W), e(Z, V).";
    let p: &[&[u32]] = &[&[1, 2], &[3, 5], &[4, 4], &[30, 70], &[8, 1]];
    let e: &[&[u32]] = &[&[3, 1], &[8, 2], &[100, 3], &[5, 5]];
    let ex = run(
        src,
        &[
            ("p", &[U32, U32], numbers(p)),
            ("e", &[U32, U32], numbers(e)),
        ],
    );
    let s: Vec<(u32, u32)> = p.iter().map(|r| (r[0], r[0] + r[1])).collect();
    let rows = |v: Vec<Vec<u32>>| sorted(v);
    let joined = s.iter().flat_map(|&(x, z)| {
        let e = e.iter().filter(move |r| r[0] == z);
        e.map(move |r| vec![x, r[1]])
    });
    assert_eq!(ids(&ex, "joined"), rows(joined.collect()));
    let twice = s.iter().flat_map(|&(x, z)| {
        let s = s.iter().filter(move |r| r.0 == z);
        s.map(move |r| vec![x, r.1])
    });
    assert_eq!(ids(&ex, "twice"), rows(twice.collect()));
    assert!(!ids(&ex, "twice").is_empty());
    let small = |z: u32| z < 100 && z != 8 && s.iter().any(|r| r.1 == z);
    let want = s.iter().filter(|r| small(r.1)).map(|r| vec![r.1]);
    assert_eq!(ids(&ex, "small"), rows(want.collect()));
    let want = s.iter().filter(|r| r.0 < r.1).map(|r| vec![r.0, r.1]);
    assert_eq!(ids(&ex, "order"), rows(want.collect()));
    let want = e.iter().filter(|r| !small(r[0])).map(|r| vec![r[0]]);
    assert_eq!(ids(&ex, "without"), rows(want.collect()));
    assert_eq!(ids(&ex, "n"), [[5]]);
    let want = s.iter().map(|&(x, z)| vec![x, z, x * z]);
    assert_eq!(ids(&ex, "three"), rows(want.collect()));
    let want = s.iter().filter(|r| e.iter().any(|e| e[0] == r.1));
    assert_eq!(
        ids(&ex, "wide"),
        rows(want.map(|&(x, z)| vec![x, x * z]).collect())
    );
}

/// A recursion that computes: it ends when no round computes a new value.
#[test]
fn a_recursion_that_computes() {
    let src = "pred base(u32, u32). pred step(u32, u32). pred val(u32, u32).
        val(N, V) :- base(N, V).
        val(M, W) :- val(N, V), step(N, M), W is V + V.
        big(N) :- val(N, V), V > 1000.";
    let steps: Vec<[u32; 2]> = (0..40).map(|i| [i, i + 1]).collect();
    let steps: Vec<&[u32]> = steps.iter().map(|r| &r[..]).collect();
    let ex = run(
        src,
        &[
            ("base", &[U32, U32], numbers(&[&[0, 1], &[0, 3]])),
            ("step", &[U32, U32], numbers(&steps)),
        ],
    );
    let val = |v: u32, n: u32| v.checked_shl(n).unwrap_or(0);
    let want = (0..=40).flat_map(|n| [vec![n, val(1, n)], vec![n, val(3, n)]]);
    assert_eq!(ids(&ex, "val"), sorted(want.collect()));
    let want = (0..=40).filter(|&n| val(1, n) > 1000 || val(3, n) > 1000);
    assert_eq!(ids(&ex, "big"), sorted(want.map(|n| vec![n]).collect()));
}

/// Counting without end reaches the map's last id and is refused by name; a
/// bound on the computed value ends it.
#[test]
fn a_recursion_without_a_bound_is_refused() {
    let start: Table<'_> = ("start", &[U32], numbers(&[&[0]]));
    let src = |bound: &str| {
        format!(
            "pred start(u32). pred n(u32).
             n(X) :- start(X). n(Y) :- n(X), Y is X + cast(1, u32){bound}."
        )
    };
    let why = refused(&src(""), std::slice::from_ref(&start), "n");
    assert!(why.contains("more values than the map"), "{why}");
    let ex = run(&src(", Y < 256"), std::slice::from_ref(&start));
    assert_eq!(ids(&ex, "n").len(), 256);
    let why = refused(&src(", Y < 257"), &[start], "n");
    assert!(why.contains("more values than the map"), "{why}");
}

/// Signed and float values: new ones, ones the facts already hold, both
/// zeros, a quotient by zero.
#[test]
fn signed_and_float_values() {
    let i = ConstValue::I64;
    let src = "pred p(i64, i64). q(X, Z) :- p(X, Y), Z is X - Y. r(X) :- q(X, Z), Z < 0. s(X, Y) :- q(X, Z), p(Z, Y).";
    let p = [(5, 7), (-2, -2), (i64::MIN, 1), (0, 9), (-9, 4)];
    let rows = p.map(|(a, b)| vec![i(a), i(b)]).to_vec();
    let ex = run(src, &[("p", &[I64, I64], rows)]);
    let text = |head: &str| {
        let mut rows = ex.values(head).expect("typed");
        rows.sort_by_key(|r| format!("{r:?}"));
        format!("{rows:?}")
    };
    let show = |mut rows: Vec<Vec<ConstValue>>| {
        rows.sort_by_key(|r| format!("{r:?}"));
        rows.dedup();
        format!("{rows:?}")
    };
    let q = |a: i64, b: i64| a.wrapping_sub(b);
    let want = p.map(|(a, b)| vec![i(a), i(q(a, b))]).to_vec();
    assert_eq!(text("q"), show(want));
    let want = p
        .iter()
        .filter(|&&(a, b)| q(a, b) < 0)
        .map(|r| vec![i(r.0)]);
    assert_eq!(text("r"), show(want.collect()));
    let want = p.iter().flat_map(|&(a, b)| {
        let p = p.iter().filter(move |r| r.0 == q(a, b));
        p.map(move |r| vec![i(a), i(r.1)])
    });
    let want: Vec<_> = want.collect();
    assert_eq!(want.len(), 3);
    assert_eq!(text("s"), show(want));

    let f = ConstValue::F64;
    let src = "pred p(u32, f64, f64). q(I, V) :- p(I, A, B), V is A / B. over(I) :- q(I, V), V > 5.0. zero(I) :- q(I, V), V = 0.0.";
    let p = [
        (1, 0.0, 0.0),
        (2, 1.0, 0.0),
        (3, 10.0, 1.0),
        (4, -0.0, 2.0),
        (5, 0.0, 2.0),
        (6, 3.0, -1.0),
    ];
    let rows = p.map(|(n, a, b)| vec![ConstValue::U32(n), f(a), f(b)]);
    let ex = run(src, &[("p", &[U32, F64, F64], rows.to_vec())]);
    let q = ex.values("q").expect("typed");
    assert_eq!(q.len(), p.len());
    for row in &q {
        let [ConstValue::U32(n), ConstValue::F64(v)] = row[..] else {
            panic!("{row:?}");
        };
        let (_, a, b) = p[n as usize - 1];
        // The language has one NaN as the result of arithmetic, a positive one.
        let want: f64 = if n == 1 { f64::NAN } else { a / b };
        assert_eq!(v.to_bits(), want.to_bits(), "{n}");
    }
    assert_eq!(ids(&ex, "over"), [[1], [2], [3]]);
    assert_eq!(ids(&ex, "zero"), [[5]]);
}

#[test]
fn casts_and_conversions() {
    let src = "pred p(u32, i32). q(X, Z) :- p(X, Y), Z is cast(Y, f64) / cast(X, f64). r(X, Z) :- p(X, Y), Z is cast(Y, i64) + cast(X, i64).";
    let rows = [(2, -3), (4, i32::MAX), (1, 0)];
    let put = rows.map(|(x, y)| vec![ConstValue::U32(x), ConstValue::I32(y)]);
    let ex = run(src, &[("p", &[U32, I32], put.to_vec())]);
    let q = ex.values("q").expect("typed");
    let r = ex.values("r").expect("typed");
    for (x, y) in rows {
        let want = vec![
            ConstValue::U32(x),
            ConstValue::F64(f64::from(y) / f64::from(x)),
        ];
        assert!(q.contains(&want), "{q:?}");
        let want = vec![
            ConstValue::U32(x),
            ConstValue::I64(i64::from(y) + i64::from(x)),
        ];
        assert!(r.contains(&want), "{r:?}");
    }
    assert_eq!((q.len(), r.len()), (3, 3));
}

/// A head constant is a computed column too.
#[test]
fn a_constant_in_a_head() {
    let src = "pred p(u32, u32). q(X, 7) :- p(X, Y). r(X, W) :- q(X, Z), p(W, Z).";
    let ex = run(src, &[("p", &[U32, U32], numbers(&[&[1, 2], &[3, 7]]))]);
    assert_eq!(ids(&ex, "q"), [[1, 7], [3, 7]]);
    assert_eq!(ids(&ex, "r"), [[1, 3], [3, 3]]);
}

/// More rows of a joined wide relation than there are ids: rows are named by
/// ids nothing uses, and values computed later still find room.
#[test]
fn a_wide_relation_with_more_rows_than_ids() {
    let rows: Vec<[u32; 3]> = (0..60).map(|i| [i % 4, i % 3, i % 5]).collect();
    let t: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
    let src = "pred t(u32, u32, u32). q(A, S) :- t(A, B, C), t(C, B, D), S is A * 1000 + D.";
    let src = src.replace("1000", "cast(1000, u32)");
    let ex = run(&src, &[("t", &[U32, U32, U32], numbers(&t))]);
    let want = rows.iter().flat_map(|a| {
        let b = rows.iter().filter(move |b| b[0] == a[2] && b[1] == a[1]);
        b.map(move |b| vec![a[0], a[0] * 1000 + b[2]])
    });
    assert_eq!(ids(&ex, "q"), sorted(want.collect()));
}

/// Ids put without types have no values to compute with, and a `u64` past the
/// ids is refused.
#[test]
fn what_has_no_value_is_refused() {
    let mut c = Compiler::new();
    let src = "pred p(u32, u32). q(Z) :- p(X, Y), Z is X + Y.";
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("p", &[(1, 2)]);
    let why = |r: Report| r.refused.first().map(|r| r.1.clone());
    let got = why(ex.execute_plan(&plan).expect("plan"));
    assert!(got.is_some_and(|w| w.contains("types are undeclared")));
    ex.declare("p", &[U32, U32]);
    assert_eq!(why(ex.execute_plan(&plan).expect("plan")), None);
    assert_eq!(ex.relation("q"), Some(vec![vec![3]]));

    let v = ConstValue::U64(u64::from(u32::MAX));
    let table: Table<'_> = ("p", &[ScalarType::U64], vec![vec![v]]);
    let why = refused("pred p(u64). q(Z) :- p(X), Z is X + X.", &[table], "q");
    assert!(why.contains("outside the ids"), "{why}");
}

/// A negated atom beside a computed column, and one over a computed value
/// after an earlier rule negated over the ids before it.
#[test]
fn negation_beside_and_over_computed_values() {
    let src = "pred p(u32, u32). pred s(u32).
        early(X) :- p(X, Y), not s(X).
        one(X, Z) :- p(X, Y), not s(X), Z is X + Y.
        two(X, Z) :- p(X, Y), p(Y, W), not p(X, W), Z is X * W.
        late(X, Z) :- one(X, Z), not s(Z).
        value(X, Z) :- p(X, Y), Z is X + Y, not s(Z), Z != 4.
        both(X, Z) :- p(X, Y), not s(X), Z is X + Y, not s(Z).";
    let p: &[&[u32]] = &[&[1, 2], &[2, 3], &[1, 3], &[3, 90], &[5, 1]];
    let s: &[&[u32]] = &[&[2], &[3]];
    let ex = run(
        src,
        &[("p", &[U32, U32], numbers(p)), ("s", &[U32], numbers(s))],
    );
    assert_eq!(ids(&ex, "early"), [[1], [5]]);
    assert_eq!(ids(&ex, "one"), [[1, 3], [1, 4], [5, 6]]);
    // (1, 2, 3) is out: p(1, 3) holds.
    assert_eq!(ids(&ex, "two"), [[1, 90], [2, 180], [5, 10], [5, 15]]);
    assert_eq!(ids(&ex, "late"), [[1, 4], [5, 6]]);
    assert_eq!(ids(&ex, "value"), [[2, 5], [3, 93], [5, 6]]);
    assert_eq!(ids(&ex, "both"), [[1, 4], [5, 6]]);
    let src = "pred p(u32, u32). q(X, Z) :- p(X, Y), Z is X + Y, not p(X, Z).";
    let why = refused(src, &[("p", &[U32, U32], numbers(p))], "q");
    assert!(why.contains("one of them computed"), "{why}");
}

/// A rule that computes starts a recursion that does not.
#[test]
fn a_computed_seed_of_a_recursion() {
    let src = "pred p(u32, u32). t(X, Z) :- p(X, Y), Z is X + Y.
        t(X, Z) :- t(X, Y), t(Y, Z), Z > 43.";
    let p: &[&[u32]] = &[&[1, 2], &[3, 40], &[43, 1], &[44, 500], &[7, 7]];
    let ex = run(src, &[("p", &[U32, U32], numbers(p))]);
    let chain = [1, 3, 43, 44, 544];
    let pairs = (0..5).flat_map(|i| (i + 1..5).map(move |j| vec![chain[i], chain[j]]));
    // A pair of neighbours is a seed; a longer step ends above 43.
    let pairs = pairs.filter(|r| r[1] > 43 || r[1] == 3 || r == &[3, 43]);
    let want = pairs.chain([vec![7, 14]]).collect();
    assert_eq!(ids(&ex, "t"), sorted(want));
}

/// A head that reads no column of its body, over rows and over none.
#[test]
fn a_head_of_constants() {
    let src = "pred p(u32, u32). q(7) :- p(X, Y). none(7) :- p(X, Y), X = 99.
        joined(7) :- p(X, Y), p(Y, Z). apart(7) :- p(X, Y), p(Y, Z), X != Z.";
    let ex = run(src, &[("p", &[U32, U32], numbers(&[&[1, 2], &[2, 1]]))]);
    assert_eq!(ids(&ex, "q"), [[7]]);
    assert_eq!(ids(&ex, "joined"), [[7]]);
    assert!(ids(&ex, "apart").is_empty());
    assert!(ids(&ex, "none").is_empty());
}

/// Floats put as plain ids are not computed with, and an expression of
/// another type than the plan states is refused.
#[test]
fn values_of_the_wrong_kind_are_refused() {
    let run = |src: &str, change: &dyn Fn(&mut RirNode)| {
        let mut c = Compiler::new();
        let mut plan = c.compile(src).expect("compile");
        let rules = plan.rules_by_scc.iter_mut().flatten();
        rules.for_each(|r| change(&mut r.body));
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        for (name, schema) in c.schemas() {
            let types: Vec<ScalarType> = schema.columns.iter().map(|c| c.1).collect();
            ex.declare(name, &types);
        }
        ex.put_relation("p", &[(1, 2)]);
        let report = ex.execute_plan(&plan).expect("plan");
        report.refused.first().map(|r| r.1.clone())
    };
    let why = run("pred p(f64, f64). q(Z) :- p(X, Y), Z is X + Y.", &|_| ());
    assert!(why.is_some_and(|w| w.contains("plain ids")));
    let src = "pred p(u32, u32). q(X, Z) :- p(X, Y), Z is X + Y.";
    assert_eq!(run(src, &|_| ()), None);
    let why = run(src, &|n| {
        let mut n = n;
        while let RirNode::Project { input, columns } = n {
            for c in columns {
                if let ProjectExpr::Computed(_, t) = c {
                    *t = F64;
                }
            }
            n = input;
        }
    });
    assert!(why.is_some_and(|w| w.contains("the expression is no F64")));
}

/// A computed float may get an id the map already holds for a number: here
/// 4.0 is the second float and 1 is a key. The order is made again for it.
#[test]
fn a_new_value_under_an_id_the_map_holds() {
    let v = ConstValue::F64;
    let p: Table = ("p", &[U32, F64], vec![vec![ConstValue::U32(1), v(2.0)]]);
    let ex = run(
        "pred p(u32, f64).
         s(X, Y, V) :- p(X, Y), V is Y + Y.
         r(X) :- s(X, Y, V), Y < V.
         c(X) :- s(X, Y, V), V > 3.0.",
        &[p],
    );
    assert_eq!(ids(&ex, "r"), [[1]]);
    assert_eq!(ids(&ex, "c"), [[1]]);
}

/// A computed column nobody reads is computed all the same.
#[test]
fn a_computed_column_nobody_reads() {
    let p = ("p", &[U32, U32][..], numbers(&[&[1, 2], &[1, 3], &[4, 0]]));
    let ex = run(
        "pred p(u32, u32). q(X) :- p(X, Y), Z is X + Y.
         w(X, Y) :- p(X, Y), Z is Y * Y, W is Z + X.",
        &[p],
    );
    assert_eq!(ids(&ex, "q"), [[1], [4]]);
    assert_eq!(ids(&ex, "w"), [[1, 2], [1, 3], [4, 0]]);
}
