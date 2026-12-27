//! Comparisons of a column with a constant. Expected rows come from nested
//! loops over the same facts, comparing the numbers themselves.

use xlog_cube::{CubeExecutor, Report};
use xlog_ir::{Expr, RirNode};
use xlog_logic::Compiler;

const OPS: [&str; 6] = ["<", "<=", ">", ">=", "=", "!="];

fn passes(op: &str, a: u64, b: u64) -> bool {
    match op {
        "<" => a < b,
        "<=" => a <= b,
        ">" => a > b,
        ">=" => a >= b,
        "=" => a == b,
        "!=" => a != b,
        _ => unreachable!(),
    }
}

/// Ids at both ends of the range and a few between, with gaps.
const IDS: [u32; 9] = [0, 1, 2, 5, 9, 1000, 1 << 31, u32::MAX - 1, u32::MAX];

/// Bounds that are ids, that lie between ids, and that no id reaches.
const BOUNDS: [u64; 9] = [
    0,
    1,
    3,
    5,
    1001,
    1 << 31,
    u32::MAX as u64,
    1 << 32,
    u64::MAX,
];

/// A repeatable stream of numbers.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize % n
    }
    fn id(&mut self) -> u32 {
        IDS[self.below(IDS.len())]
    }
}

/// Rows in order, each once.
fn sorted(rows: impl IntoIterator<Item = Vec<u32>>) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = rows.into_iter().collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

struct Facts {
    e: Vec<(u32, u32)>,
    f: Vec<(u32, u32)>,
    s: Vec<u32>,
    t: Vec<[u32; 3]>,
}

fn facts(seed: u64) -> Facts {
    let mut r = Lcg(seed);
    let mut e: Vec<_> = (0..14).map(|_| (r.id(), r.id())).collect();
    let mut f: Vec<_> = (0..14).map(|_| (r.id(), r.id())).collect();
    let mut s: Vec<_> = (0..5).map(|_| r.id()).collect();
    let mut t: Vec<_> = (0..14).map(|_| [r.id(), r.id(), r.id()]).collect();
    e.sort_unstable();
    e.dedup();
    f.sort_unstable();
    f.dedup();
    s.sort_unstable();
    s.dedup();
    t.sort_unstable();
    t.dedup();
    Facts { e, f, s, t }
}

fn try_run(src: &str, facts: &Facts) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    ex.put_relation("e", &facts.e);
    ex.put_relation("f", &facts.f);
    ex.put_set("s", &facts.s);
    let rows: Vec<&[u32]> = facts.t.iter().map(|r| r.as_slice()).collect();
    ex.put_rows("t", 3, &rows);
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

fn rows(ex: &CubeExecutor, name: &str) -> Vec<Vec<u32>> {
    sorted(
        ex.relation(name)
            .unwrap_or_else(|| panic!("no relation {name}")),
    )
}

/// `src` with every column of the type `ty`, run; one head `q`.
fn answer(ty: &str, body: &str, facts: &Facts) -> Vec<Vec<u32>> {
    let src = format!(
        "pred e({ty}, {ty}). pred f({ty}, {ty}). pred s({ty}). pred t({ty}, {ty}, {ty}).\n{body}"
    );
    let (ex, report) = try_run(&src, facts);
    assert!(report.refused.is_empty(), "{:?}\n{src}", report.refused);
    rows(&ex, "q")
}

/// The constants a column of `ty` can be compared with.
fn bounds(ty: &str) -> impl Iterator<Item = u64> + '_ {
    let max = if ty == "u32" {
        u64::from(u32::MAX)
    } else {
        u64::MAX
    };
    BOUNDS.into_iter().filter(move |&b| b <= max)
}

/// Every operator, constant on either side, over each kind of atom alone.
#[test]
fn over_one_atom() {
    let facts = facts(3);
    let (mut kept, mut dropped) = (0, 0);
    for ty in ["u32", "u64"] {
        for op in OPS {
            for b in bounds(ty) {
                let q = |head: &str, atom: &str, var: &str| {
                    let right =
                        answer(ty, &format!("q({head}) :- {atom}, {var} {op} {b}."), &facts);
                    let left = match op {
                        "<" => ">",
                        "<=" => ">=",
                        ">" => "<",
                        ">=" => "<=",
                        same => same,
                    };
                    let src = format!("q({head}) :- {atom}, {b} {left} {var}.");
                    assert_eq!(answer(ty, &src, &facts), right, "{src}");
                    right
                };
                let ok = |v: u32| passes(op, u64::from(v), b);
                let want = |rows: Vec<(Vec<u32>, u32)>| -> Vec<Vec<u32>> {
                    let rows = rows.into_iter().filter(|r| ok(r.1));
                    sorted(rows.map(|r| r.0))
                };
                let s = want(facts.s.iter().map(|&x| (vec![x], x)).collect());
                kept += s.len();
                dropped += facts.s.len() - s.len();
                assert_eq!(q("X", "s(X)", "X"), s, "s(X) {op} {b}");
                let e = facts.e.iter();
                assert_eq!(
                    q("X, Y", "e(X, Y)", "Y"),
                    want(e.clone().map(|&(x, y)| (vec![x, y], y)).collect()),
                    "e(X, Y), Y {op} {b}"
                );
                assert_eq!(
                    q("Y", "e(X, Y)", "X"),
                    want(e.map(|&(x, y)| (vec![y], x)).collect()),
                    "e(X, Y), X {op} {b}"
                );
                let t = facts.t.iter();
                assert_eq!(
                    q("X, Y, Z", "t(X, Y, Z)", "Y"),
                    want(t.map(|r| (r.to_vec(), r[1])).collect()),
                    "t(X, Y, Z), Y {op} {b}"
                );
            }
        }
    }
    // The bounds keep some rows and drop some.
    assert!(kept > 50 && dropped > 50, "{kept} {dropped}");
}

/// Two comparisons over joins, wide atoms, one-column atoms, a negated atom
/// and a repeated variable.
#[test]
fn inside_a_body() {
    let mut r = Lcg(11);
    let mut answers = 0;
    for seed in 0..60 {
        let facts = facts(seed);
        let (op1, op2) = (OPS[r.below(6)], OPS[r.below(6)]);
        let (b1, b2) = (BOUNDS[r.below(BOUNDS.len())], BOUNDS[r.below(BOUNDS.len())]);
        let one = |v: u32| passes(op1, u64::from(v), b1);
        let two = |v: u32| passes(op2, u64::from(v), b2);
        let check = |body: &str, want: Vec<Vec<u32>>| {
            let src = format!("q(X, Z) :- {body}, X {op1} {b1}, Z {op2} {b2}.");
            assert_eq!(
                answer("u64", &src, &facts),
                sorted(want),
                "seed {seed}: {src}"
            );
        };
        let mut join = Vec::new();
        let mut apart = Vec::new();
        let mut semi = Vec::new();
        for &(x, y) in &facts.e {
            for &(y2, z) in &facts.f {
                if y == y2 && one(x) && two(z) {
                    join.push(vec![x, z]);
                    if x != z {
                        apart.push(vec![x, z]);
                    }
                    if facts.s.contains(&y) {
                        semi.push(vec![x, z]);
                    }
                }
            }
        }
        // The column both atoms share, bounded.
        let src = format!("q(X, Z) :- e(X, Y), f(Y, Z), Y {op1} {b1}.");
        let f = |y| facts.f.iter().filter(move |r| r.0 == y && one(y));
        let shared = facts
            .e
            .iter()
            .flat_map(|&(x, y)| f(y).map(move |r| vec![x, r.1]));
        assert_eq!(
            answer("u64", &src, &facts),
            sorted(shared),
            "seed {seed}: {src}"
        );
        answers += join.len();
        check("e(X, Y), f(Y, Z)", join);
        check("e(X, Y), f(Y, Z), X != Z", apart);
        check("e(X, Y), f(Y, Z), s(Y)", semi);
        let t = facts.t.iter().filter(|r| one(r[0]) && two(r[2]));
        let not = t.clone().filter(|r| !facts.e.contains(&(r[0], r[1])));
        check(
            "t(X, Y, Z), not e(X, Y)",
            not.map(|r| vec![r[0], r[2]]).collect(),
        );
        let wide = t.filter(|r| facts.e.iter().any(|&(a, _)| a == r[1]));
        check(
            "t(X, Y, Z), e(Y, W)",
            wide.map(|r| vec![r[0], r[2]]).collect(),
        );
        let loops = facts.t.iter().filter(|r| r[0] == r[1]);
        let loops = loops.filter(|r| one(r[0]) && two(r[2]));
        check("t(X, X, Z)", loops.map(|r| vec![r[0], r[2]]).collect());
    }
    assert!(answers > 100, "{answers}");
}

/// A bound on every step of a recursion, and a bound on a counted body.
#[test]
fn in_a_recursion_and_under_a_count() {
    let mut longer = 0;
    for seed in 0..40 {
        let facts = facts(seed);
        for (op, b) in [("<", 1001u64), (">=", 2), ("!=", 5)] {
            let ok = |v: u32| passes(op, u64::from(v), b);
            let step: Vec<_> = facts.e.iter().filter(|r| ok(r.1)).copied().collect();
            let mut want = step.clone();
            loop {
                let more: Vec<_> = want
                    .iter()
                    .flat_map(|&(x, y)| {
                        step.iter().filter(move |r| r.0 == y).map(move |r| (x, r.1))
                    })
                    .filter(|p| !want.contains(p))
                    .collect();
                if more.is_empty() {
                    break;
                }
                want.extend(more);
                want.sort_unstable();
                want.dedup();
            }
            longer += usize::from(want.len() > step.len());
            let src =
                format!("q(X, Y) :- e(X, Y), Y {op} {b}. q(X, Z) :- q(X, Y), e(Y, Z), Z {op} {b}.");
            let want = sorted(want.into_iter().map(|(x, y)| vec![x, y]));
            assert_eq!(answer("u32", &src, &facts), want, "seed {seed}: {src}");

            let src = format!("q(X, count(Y)) :- e(X, Y), Y {op} {b}.");
            let mut counts: Vec<Vec<u32>> = Vec::new();
            for &(x, _) in &step {
                match counts.iter_mut().find(|c| c[0] == x) {
                    Some(c) => c[1] += 1,
                    None => counts.push(vec![x, 1]),
                }
            }
            let want = sorted(counts);
            assert_eq!(answer("u32", &src, &facts), want, "seed {seed}: {src}");
        }
    }
    assert!(longer > 20, "{longer}");
}

/// The groups whose count passes a bound: the bound reads counts, not ids.
#[test]
fn over_the_counts_of_a_head() {
    let facts = facts(8);
    let mut c: Vec<(u32, u32)> = Vec::new();
    for &(x, _) in &facts.e {
        match c.iter_mut().find(|c| c.0 == x) {
            Some(c) => c.1 += 1,
            None => c.push((x, 1)),
        }
    }
    let src = "pred e(u32, u32). n(X, count(Y)) :- e(X, Y). q(X) :- n(X, C), C >= 2.";
    let (ex, report) = try_run(src, &facts);
    assert!(report.refused.is_empty(), "{:?}", report.refused);
    let want = sorted(c.iter().filter(|c| c.1 >= 2).map(|c| vec![c.0]));
    assert!(!want.is_empty() && want.len() < c.len());
    assert_eq!(rows(&ex, "q"), want);
}

/// A map of 256 ids: every id passes `>= 0`, and none is lost at the end.
#[test]
fn a_full_map() {
    let s: Vec<u32> = (0..256).map(|i| i * 3).collect();
    let facts = Facts {
        e: Vec::new(),
        f: Vec::new(),
        s: s.clone(),
        t: Vec::new(),
    };
    for (op, b) in [(">=", 0u64), ("<=", 765), ("<", 765), (">", 382), ("!=", 9)] {
        let want = s.iter().filter(|&&x| passes(op, u64::from(x), b));
        let want = sorted(want.map(|&x| vec![x]));
        assert_eq!(
            answer("u32", &format!("q(X) :- s(X), X {op} {b}."), &facts),
            want
        );
    }
}

/// What needs the columns' types is refused by name when they are not known:
/// an id orders as its value only when the column holds plain numbers.
#[test]
fn an_order_that_needs_a_type_is_refused() {
    let facts = facts(1);
    for (decl, body) in [
        ("pred g(f64).", "q(X) :- g(X), X > 1.5."),
        ("pred g(i64).", "q(X) :- g(X), X < 3."),
        ("pred g(i32).", "q(X) :- g(X), X < 3."),
        ("pred g(symbol).", "q(X) :- g(X), X != \"a\"."),
        ("pred e(u32, u32).", "q(X) :- e(X, Y), X < Y."),
    ] {
        let mut c = Compiler::new();
        let src = format!("{decl} {body}");
        let plan = c.compile(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        ex.put_relation("e", &facts.e);
        ex.put_set("g", &facts.s);
        let report = ex.execute_plan(&plan).expect("plan");
        let [(_, why)] = &report.refused[..] else {
            panic!("{src}: {:?}", report.refused);
        };
        let why = why.to_string();
        let named = ["was put as plain ids", "types are undeclared or differ"];
        assert!(named.iter().any(|n| why.ends_with(n)), "{src}: {why}");
    }
}

/// A plan whose filter names a column its input does not have is refused.
#[test]
fn a_column_the_atom_does_not_have_is_refused() {
    fn shift(n: &mut RirNode) {
        match n {
            RirNode::Project { input, .. } => shift(input),
            RirNode::Filter { predicate, .. } => {
                let Expr::Compare { left, .. } = predicate else {
                    panic!("{predicate:?}");
                };
                **left = Expr::Column(7);
            }
            other => panic!("{other:?}"),
        }
    }
    let facts = facts(1);
    for filter in ["X < 5", "X < Y"] {
        let src = &format!("pred e(u32, u32). q(X, Y) :- e(X, Y), {filter}.");
        let mut c = Compiler::new();
        let mut plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        ex.put_relation("e", &facts.e);
        let rules = plan.rules_by_scc.iter_mut().flatten();
        rules.for_each(|rule| shift(&mut rule.body));
        let report = ex.execute_plan(&plan).expect("plan");
        let [(_, why)] = &report.refused[..] else {
            panic!("{:?}", report.refused);
        };
        assert!(why.to_string().starts_with("filter column"), "{why}");
    }
}
