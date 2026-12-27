//! `sum`, `min`, `max` and `logsumexp` in a rule head, several aggregates in
//! one, any number of keys, and rules that read the answer. Expected rows are
//! counted by nested loops over the same facts.

use xlog_core::ScalarType::{self, F64, I64, U32};
use xlog_cube::{CubeExecutor, Report};
use xlog_ir::ConstValue;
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

fn numbers(name: &str, rows: &[&[u32]]) -> Table<'static> {
    let types: &[ScalarType] = [&[][..], &[U32], &[U32; 2], &[U32; 3]][rows[0].len()];
    let row = |r: &&[u32]| r.iter().map(|&v| ConstValue::U32(v)).collect();
    let name: &'static str = Box::leak(name.to_string().into_boxed_str());
    (name, types, rows.iter().map(row).collect())
}

fn ids(ex: &CubeExecutor, head: &str) -> Vec<Vec<u32>> {
    let mut rows = ex.relation(head).unwrap_or_else(|| panic!("no {head}"));
    rows.sort_unstable();
    rows
}

/// The groups of `bindings`, in key order, each folded.
fn grouped(mut bindings: Vec<(Vec<u32>, u32)>, fold: impl Fn(&[u32]) -> Vec<u32>) -> Vec<Vec<u32>> {
    bindings.sort_unstable();
    bindings
        .chunk_by(|a, b| a.0 == b.0)
        .map(|g| {
            let values: Vec<u32> = g.iter().map(|b| b.1).collect();
            [g[0].0.clone(), fold(&values)].concat()
        })
        .collect()
}

/// 1 reaches 9 over 2 and over 3: two bindings, so 9 is summed twice.
#[test]
fn a_value_two_bindings_share_counts_twice() {
    let src = "pred e(u32, u32).
         s(X, sum(Z)) :- e(X, Y), e(Y, Z).
         a(X, min(Z), max(Z), count(Z), sum(Z)) :- e(X, Y), e(Y, Z).
         b(sum(Z), X) :- e(X, Y), e(Y, Z).
         k(X, sum(X)) :- e(X, Y).";
    let e: &[&[u32]] = &[&[1, 2], &[1, 3], &[2, 9], &[3, 9], &[3, 4]];
    let ex = run(src, &[numbers("e", e)]);
    assert_eq!(ids(&ex, "s"), [[1, 22]]);
    assert_eq!(ids(&ex, "a"), [[1, 4, 9, 3, 22]]);
    assert_eq!(ids(&ex, "b"), [[22, 1]]);
    assert_eq!(ids(&ex, "k"), [[1, 2], [2, 2], [3, 6]]);
}

#[test]
fn aggregates_agree_with_nested_loops() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n) as u32
    };
    let sum = |v: &[u32]| vec![v.iter().sum()];
    let ends = |v: &[u32]| vec![*v.iter().min().unwrap(), *v.iter().max().unwrap()];
    let mut wide = 0;
    for round in 0..80 {
        let mut pairs = |size: u32| {
            let mut rows: Vec<[u32; 2]> = (0..size).map(|_| [next(7) + 20, next(7) + 20]).collect();
            rows.sort_unstable();
            rows.dedup();
            rows
        };
        let (e, f) = (pairs(14), pairs(14));
        let t: Vec<[u32; 3]> = e.iter().zip(&f).map(|(a, b)| [a[0], b[1], a[1]]).collect();
        let er: Vec<&[u32]> = e.iter().map(|r| &r[..]).collect();
        let fr: Vec<&[u32]> = f.iter().map(|r| &r[..]).collect();
        let tr: Vec<&[u32]> = t.iter().map(|r| &r[..]).collect();
        let ex = run(
            "pred e(u32, u32). pred f(u32, u32). pred t(u32, u32, u32).
             none(sum(Z)) :- e(X, Y), f(Y, Z).
             one(X, sum(Z)) :- e(X, Y), f(Y, Z).
             two(X, Z, sum(Y)) :- e(X, Y), f(Y, Z).
             ends(Z, X, min(Y), max(Y)) :- e(X, Y), f(Y, Z).
             three(X, Y, Z, sum(W)) :- e(X, Y), f(Y, Z), e(Z, W).
             less(X, W, sum(Y)) :- e(X, Y), f(Y, Z), e(Z, W), not f(X, Z), X != W.
             t2(A, B, sum(C)) :- t(A, B, C).",
            &[numbers("e", &er), numbers("f", &fr), numbers("t", &tr)],
        );
        let mut found: [Vec<(Vec<u32>, u32)>; 6] = Default::default();
        for &[x, y] in &e {
            for &[_, z] in f.iter().filter(|r| r[0] == y) {
                found[0].push((vec![], z));
                found[1].push((vec![x], z));
                found[2].push((vec![x, z], y));
                found[3].push((vec![z, x], y));
                for &[_, w] in e.iter().filter(|r| r[0] == z) {
                    found[4].push((vec![x, y, z], w));
                    if !f.contains(&[x, z]) && x != w {
                        found[5].push((vec![x, w], y));
                    }
                }
            }
        }
        wide += usize::from(!found[5].is_empty());
        let [none, one, two, both, three, less] = found;
        assert_eq!(ids(&ex, "none"), grouped(none, sum), "round {round}");
        assert_eq!(ids(&ex, "one"), grouped(one, sum), "round {round}");
        assert_eq!(ids(&ex, "two"), grouped(two, sum), "round {round}");
        assert_eq!(ids(&ex, "ends"), grouped(both, ends), "round {round}");
        assert_eq!(ids(&ex, "three"), grouped(three, sum), "round {round}");
        assert_eq!(ids(&ex, "less"), grouped(less, sum), "round {round}");
        let mut rows = t.clone();
        rows.sort_unstable();
        rows.dedup();
        let t2 = rows.iter().map(|r| (r[..2].to_vec(), r[2])).collect();
        assert_eq!(ids(&ex, "t2"), grouped(t2, sum), "round {round}");
    }
    assert!(wide > 20, "{wide} rounds with a four-variable answer");
}

/// The numbers are read by other rules as any derived column.
#[test]
fn the_answer_is_joined() {
    let src = "pred e(u32, u32). pred v(u64, u32).
         s(X, sum(Y)) :- e(X, Y).
         m(max(Y)) :- e(X, Y).
         w(X, Y, sum(Y)) :- e(X, Y).
         named(X, N) :- s(X, S), v(S, N).
         same(X, Y) :- s(X, S), s(Y, S), X < Y.
         top(X) :- e(X, Y), m(Y).
         rest(X, Y) :- e(X, Y), not m(Y).
         sums(count(X)) :- s(X, S).
         wide(X, N) :- w(X, Y, S), v(S, N).
         big(X, S) :- s(X, S), S > 700.";
    let e: &[&[u32]] = &[&[1, 300], &[1, 400], &[2, 700], &[3, 900]];
    let v = [(700, 7), (900, 9)];
    let v = v.map(|(s, n)| vec![ConstValue::U64(s), ConstValue::U32(n)]);
    let v: Table = ("v", &[ScalarType::U64, U32], v.to_vec());
    let ex = run(src, &[numbers("e", e), v]);
    assert_eq!(ids(&ex, "named"), [[1, 7], [2, 7], [3, 9]]);
    assert_eq!(ids(&ex, "same"), [[1, 2]]);
    assert_eq!(ids(&ex, "top"), [[3]]);
    assert_eq!(ids(&ex, "rest"), [[1, 300], [1, 400], [2, 700]]);
    assert_eq!(ids(&ex, "sums"), [[3]]);
    assert_eq!(ids(&ex, "wide"), [[2, 7], [3, 9]]);
    assert_eq!(ids(&ex, "big"), [[3, 900]]);
}

#[test]
fn log_sum_exp() {
    let inf = f64::INFINITY;
    // Per group its values; `p` doubles every binding of group 5.
    let groups: [&[f64]; 7] = [
        &[0.25],
        &[1000.0, 1000.5, -3.0],
        &[inf, 1.0, -inf],
        &[-inf],
        &[-f64::NAN, inf],
        &[0.5, 0.75],
        &[-inf, 2.0],
    ];
    let mut rows = Vec::new();
    for (g, values) in (0..).zip(groups) {
        for &v in values {
            rows.push(vec![ConstValue::U32(g), ConstValue::F64(v)]);
        }
    }
    let p: &[&[u32]] = &[
        &[0, 0],
        &[1, 0],
        &[2, 0],
        &[3, 0],
        &[4, 0],
        &[5, 0],
        &[5, 1],
        &[6, 0],
    ];
    let src = "pred o(u32, f64). pred p(u32, u32).
         q(X, logsumexp(V)) :- o(X, V), p(X, C).
         high(X) :- q(X, V), V > 1.6.";
    let ex = run(src, &[("o", &[U32, F64], rows), numbers("p", p)]);
    let mut got = ex.values("q").expect("typed");
    got.sort_by_key(|r| format!("{:?}", r[0]));
    let got: Vec<f64> = got
        .iter()
        .map(|r| match r[1] {
            ConstValue::F64(v) => v,
            ref v => panic!("{v:?}"),
        })
        .collect();
    assert_eq!(got[0], 0.25);
    // ln(e^1000 + e^1000.5): the smallest term is far below the last bit.
    let two = 1000.5 + ((-0.5f64).exp() + 1.0).ln();
    assert!((got[1] - two).abs() < 1e-12, "{} {two}", got[1]);
    assert_eq!(got[2], inf);
    assert_eq!(got[3], -inf);
    assert!(got[4].is_nan());
    let twice = (2.0 * 0.5f64.exp() + 2.0 * 0.75f64.exp()).ln();
    assert!((got[5] - twice).abs() < 1e-12, "{} {twice}", got[5]);
    assert_eq!(got[6], 2.0);
    // NaN is above every number in XLOG's order of floats.
    assert_eq!(ids(&ex, "high"), [[1], [2], [4], [5], [6]]);
}

#[test]
fn refusals() {
    let of = |src: &str, tables: &[Table<'_>], head: &str| {
        let (ex, report) = try_run(src, tables);
        assert!(ex.relation(head).is_none(), "{head}");
        let why = report.refused.into_iter().find(|r| r.0 == head);
        why.unwrap_or_else(|| panic!("{head} ran: {src}")).1
    };
    let top = u32::MAX;
    let src = "pred e(u32, u32). q(X, sum(Y)) :- e(X, Y).";
    let big = numbers("e", &[&[1, top], &[1, 1], &[1, 2]]);
    let why = "a sum of 4294967298 does not fit u32";
    assert_eq!(of(src, &[big], "q"), why);
    let ex = run(src, &[numbers("e", &[&[1, top - 1], &[1, 1]])]);
    assert_eq!(ids(&ex, "q"), [[1, top]]);

    // The rows put say `i64`; the program was compiled without a type.
    let rows = [-1, 4].map(|v| vec![ConstValue::U32(1), ConstValue::I64(v)]);
    let signed: Table = ("e", &[U32, I64], rows.to_vec());
    let why = "aggregate Min of I64 values";
    assert_eq!(of("q(X, min(Y)) :- e(X, Y).", &[signed], "q"), why);

    // A computed value has no id before the fold.
    let e = numbers("e", &[&[1, 2]]);
    let why = of(
        "pred e(u32, u32). q(X, sum(Z)) :- e(X, Y), Z is X + Y.",
        &[e],
        "q",
    );
    assert_eq!(why, "Project over Project");

    // Plain ids say nothing about floats, and neither does a column of no
    // declared type.
    let src = "pred o(u32, f64). q(X, logsumexp(V)) :- o(X, V).";
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("o", &[(1, 0)]);
    let why = |ex: &mut CubeExecutor| {
        let report = ex.execute_plan(&plan).expect("plan");
        assert_eq!(report.refused.len(), 1);
        report.refused[0].1.clone()
    };
    assert!(why(&mut ex).contains("undeclared"));
    ex.declare("o", &[U32, F64]);
    assert!(why(&mut ex).contains("plain ids"));

    // The map has room for 256 ids and the facts name 201. A hundred new sums
    // are an answer as long as no rule joins them.
    let rows = (0..100).flat_map(|x| [[x, x + 200], [x, 1000]]);
    let rows: Vec<[u32; 2]> = rows.collect();
    let rows: Vec<&[u32]> = rows.iter().map(|r| &r[..]).collect();
    let src = "pred e(u32, u32). s(X, sum(Y)) :- e(X, Y).
         copied(X, S) :- s(X, S), S > 1290.
         q(X, Y) :- s(X, S), s(Y, S).";
    let (ex, _) = try_run(src, &[numbers("e", &rows)]);
    assert_eq!(ids(&ex, "s").len(), 100);
    assert_eq!(ids(&ex, "s")[7], [7, 1207]);
    assert_eq!(ids(&ex, "copied").len(), 9);
    let why = of(src, &[numbers("e", &rows)], "q");
    assert!(why.contains("256"), "{why}");
}

/// Rules of one head that copy, join and follow the numbers of another.
#[test]
fn the_answer_beside_other_rules() {
    let src = "pred e(u32, u32).
         s(X, max(Y)) :- e(X, Y).
         both(Y, X) :- s(X, Y).
         both(X, Y) :- e(X, Y).
         reach(Y, X) :- s(X, Y).
         reach(X, Z) :- reach(X, Y), e(Y, Z).
         two(X, min(Y)) :- e(X, Y).
         two(X, max(Y)) :- e(X, Y).";
    let ex = run(src, &[numbers("e", &[&[1, 2], &[1, 3], &[5, 6], &[6, 1]])]);
    let both = [[1, 2], [1, 3], [1, 6], [3, 1], [5, 6], [6, 1], [6, 5]];
    assert_eq!(ids(&ex, "both"), both);
    let from = |x: u32, ys: &[u32]| ys.iter().map(|&y| vec![x, y]).collect::<Vec<_>>();
    let reach = [
        from(1, &[1, 2, 3, 6]),
        from(3, &[1, 2, 3]),
        from(6, &[1, 2, 3, 5, 6]),
    ];
    assert_eq!(ids(&ex, "reach"), reach.concat());
    assert_eq!(ids(&ex, "two"), [[1, 2], [1, 3], [5, 6], [6, 1]]);
}
