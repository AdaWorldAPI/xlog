//! One-column heads outside the routed shapes, and zero-column relations.
//! Expected rows are written out by hand from the facts, or computed by the
//! nested loops next to the check.

use std::collections::BTreeSet;

use xlog_cube::{CubeExecutor, Report};
use xlog_logic::Compiler;

#[derive(Default, Clone, Copy)]
struct Input<'a> {
    truths: &'a [(&'a str, bool)],
    sets: &'a [(&'a str, &'a [u32])],
    pairs: &'a [(&'a str, &'a [(u32, u32)])],
}

fn run(src: &str, input: Input<'_>) -> (CubeExecutor, Report) {
    let mut c = Compiler::new();
    let plan = c.compile(src).expect("compile");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    for (n, holds) in input.truths {
        ex.put_truth(n, *holds);
    }
    for (n, ids) in input.sets {
        ex.put_set(n, ids);
    }
    for (n, rows) in input.pairs {
        ex.put_relation(n, rows);
    }
    let report = ex.execute_plan(&plan).expect("plan");
    (ex, report)
}

fn all_ran(r: &Report) {
    assert!(r.refused.is_empty(), "{:?}", r.refused);
}

fn rows(ex: &CubeExecutor, name: &str) -> BTreeSet<Vec<u32>> {
    ex.relation(name)
        .unwrap_or_else(|| panic!("no relation {name}"))
        .into_iter()
        .collect()
}

fn ones(v: &[u32]) -> BTreeSet<Vec<u32>> {
    v.iter().map(|&x| vec![x]).collect()
}

fn holds(ex: &CubeExecutor, name: &str) -> bool {
    let r = rows(ex, name);
    assert!(r.iter().all(Vec::is_empty), "{name} has columns: {r:?}");
    !r.is_empty()
}

fn why(r: &Report, head: &str) -> Option<String> {
    r.refused
        .iter()
        .find(|(h, _)| h == head)
        .map(|(_, w)| w.clone())
}

/// XLOG's network program: the gateway itself, plus every node with a path to
/// it. The second rule is no set term, and `no_internet` reads the head.
#[test]
fn a_one_column_head_with_a_joined_rule_runs_and_is_read() {
    let src = r#"
        pred link(u32, u32). pred node(u32). pred gateway(u32).
        pred reachable(u32, u32). pred has_internet(u32). pred no_internet(u32).
        reachable(X, Y) :- link(X, Y).
        reachable(X, Z) :- reachable(X, Y), link(Y, Z).
        has_internet(X) :- gateway(X).
        has_internet(X) :- reachable(X, G), gateway(G).
        no_internet(X) :- node(X), not has_internet(X).
    "#;
    let link: &[(u32, u32)] = &[(2, 1), (3, 2), (4, 3), (5, 6), (6, 5), (1, 7)];
    let (ex, r) = run(
        src,
        Input {
            sets: &[("node", &[1, 2, 3, 4, 5, 6, 7, 8]), ("gateway", &[1])],
            pairs: &[("link", link)],
            ..Default::default()
        },
    );
    all_ran(&r);
    assert_eq!(rows(&ex, "has_internet"), ones(&[1, 2, 3, 4]));
    assert_eq!(rows(&ex, "no_internet"), ones(&[5, 6, 7, 8]));
}

/// One step is one step: a head joined along a pair relation is not its
/// closure. `e` is `1 -> 2 -> 3` and `s = {3}`, so only 2 has a successor in
/// `s`.
#[test]
fn a_joined_rule_takes_one_step_not_the_closure() {
    let src = r#"
        pred e(u32, u32). pred s(u32). pred h(u32).
        h(X) :- e(X, Y), s(Y).
    "#;
    let (ex, r) = run(
        src,
        Input {
            sets: &[("s", &[3])],
            pairs: &[("e", &[(1, 2), (2, 3)])],
            ..Default::default()
        },
    );
    all_ran(&r);
    assert_eq!(rows(&ex, "h"), ones(&[2]));
}

/// Facts stored for a one-column head stay part of its answer whichever path
/// runs its rules, also when a rule has to be run a second time because it
/// reads a head that must first become a relation (`d`).
#[test]
fn stored_facts_of_a_one_column_head_are_kept_on_every_path() {
    let e: &[(u32, u32)] = &[(1, 2)];
    let f: &[(u32, u32)] = &[(2, 3)];
    for rule in [
        "h(X) :- e(X, Y), f(Y, Z).",
        "d(X, Z) :- e(X, Y), f(Y, Z). h(X) :- d(X, _).",
    ] {
        let src = format!(
            "pred e(u32, u32). pred f(u32, u32). pred d(u32, u32). pred h(u32). \
             pred g(u32). {rule} g(X) :- h(X)."
        );
        let (ex, r) = run(
            &src,
            Input {
                sets: &[("h", &[9])],
                pairs: &[("e", e), ("f", f)],
                ..Default::default()
            },
        );
        all_ran(&r);
        assert_eq!(rows(&ex, "h"), ones(&[1, 9]), "{rule}");
        assert_eq!(rows(&ex, "g"), ones(&[1, 9]), "{rule}");
    }
}

/// `dry() :- not rain().` for both truths, and for a relation nobody states.
#[test]
fn a_negated_zero_column_relation_is_the_other_truth() {
    let src = "pred rain(). pred dry(). pred wet(). dry() :- not rain(). wet() :- rain().";
    for (truths, rain) in [
        (&[("rain", true)][..], true),
        (&[("rain", false)][..], false),
        (&[][..], false),
    ] {
        let (ex, r) = run(
            src,
            Input {
                truths,
                ..Default::default()
            },
        );
        all_ran(&r);
        assert_eq!(holds(&ex, "dry"), !rain, "{truths:?}");
        assert_eq!(holds(&ex, "wet"), rain, "{truths:?}");
    }
}

/// The same with no declaration: the plan then records no arity for `dry`,
/// a head nothing reads.
#[test]
fn an_undeclared_zero_column_head_runs() {
    for rain in [true, false] {
        let (ex, r) = run(
            "dry() :- not rain().",
            Input {
                truths: &[("rain", rain)],
                ..Default::default()
            },
        );
        all_ran(&r);
        assert_eq!(holds(&ex, "dry"), !rain);
    }
}

/// Every combination of two truths, as guards of bodies of each kind: a set,
/// a pair relation, a join, a multi-way join, and another zero-column head.
#[test]
fn truths_guard_bodies_of_every_width() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred a(). pred b().
        pred h(). pred p(u32). pred q(u32, u32). pred t(u32, u32). pred w(u32, u32).
        h() :- a(), not b().
        p(X) :- s(X), not a().
        p(X) :- s(X), b().
        q(X, Y) :- e(X, Y), not a(), not b().
        t(X, Z) :- e(X, Y), f(Y, Z), a().
        w(X, Z) :- e(X, Y), f(Y, Z), e(X, Z), a(), not b().
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (1, 3)];
    let f: &[(u32, u32)] = &[(2, 3)];
    let pairs = |on: bool, v: &[(u32, u32)]| -> BTreeSet<Vec<u32>> {
        v.iter().filter(|_| on).map(|&(x, y)| vec![x, y]).collect()
    };
    for (a, b) in [(false, false), (false, true), (true, false), (true, true)] {
        let (ex, r) = run(
            src,
            Input {
                truths: &[("a", a), ("b", b)],
                sets: &[("s", &[4, 5])],
                pairs: &[("e", e), ("f", f)],
            },
        );
        all_ran(&r);
        assert_eq!(holds(&ex, "h"), a && !b, "a={a} b={b}");
        let p: &[u32] = if !a || b { &[4, 5] } else { &[] };
        assert_eq!(rows(&ex, "p"), ones(p), "a={a} b={b}");
        assert_eq!(rows(&ex, "q"), pairs(!a && !b, e), "a={a} b={b}");
        assert_eq!(rows(&ex, "t"), pairs(a, &[(1, 3)]), "a={a} b={b}");
        assert_eq!(rows(&ex, "w"), pairs(a && !b, &[(1, 3)]), "a={a} b={b}");
    }
}

/// A zero-column head is the existence of its body's answer: a relation, a
/// chain (one that joins and one that does not), a set difference, `!=`.
#[test]
fn a_zero_column_head_is_existence() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred p(u32).
        pred some(). pred chain(). pred left(). pred loose(). pred both().
        some() :- e(X, Y).
        chain() :- e(X, Y), f(Y, Z).
        left() :- s(X), not p(X).
        loose() :- e(X, Y), X != Y.
        both() :- some(), not chain().
    "#;
    // e, f, s, p and the five expected truths in the order above.
    type Case<'a> = (
        &'a [(u32, u32)],
        &'a [(u32, u32)],
        &'a [u32],
        &'a [u32],
        [bool; 5],
    );
    let cases: [Case<'_>; 4] = [
        (&[], &[(2, 3)], &[1], &[1], [false; 5]),
        (
            &[(1, 2)],
            &[(2, 3)],
            &[1, 2],
            &[1],
            [true, true, true, true, false],
        ),
        (
            &[(1, 1)],
            &[(2, 3)],
            &[],
            &[1],
            [true, false, false, false, true],
        ),
        (
            &[(1, 2)],
            &[(1, 3)],
            &[1],
            &[1, 2],
            [true, false, false, true, true],
        ),
    ];
    for (e, f, s, p, want) in cases {
        let (ex, r) = run(
            src,
            Input {
                sets: &[("s", s), ("p", p)],
                pairs: &[("e", e), ("f", f)],
                ..Default::default()
            },
        );
        all_ran(&r);
        let got = ["some", "chain", "left", "loose", "both"].map(|h| holds(&ex, h));
        assert_eq!(got, want, "e={e:?} f={f:?} s={s:?} p={p:?}");
    }
}

/// Atoms with only constants, positive and negated, over one and two columns,
/// and over a derived head kept as a recipe (`d`).
#[test]
fn ground_atoms_over_constants() {
    let src = r#"
        pred e(u32, u32). pred s(u32). pred d(u32, u32).
        pred has(). pred hasnt(). pred three(). pred hop(). pred p(u32).
        d(X, Z) :- e(X, Y), e(Y, Z).
        has() :- e(1, 2).
        hasnt() :- not e(1, 2).
        three() :- s(3).
        hop() :- d(1, 3).
        p(X) :- s(X), not e(1, 2).
    "#;
    // (2, 1) and (1, 3) share a value with (1, 2) in each column.
    let near: &[(u32, u32)] = &[(2, 1), (1, 3), (3, 2)];
    let with: &[(u32, u32)] = &[(1, 2), (2, 3)];
    for (e, s, want, p) in [
        (near, &[4u32][..], [false, true, false, false], &[4u32][..]),
        (with, &[3, 4][..], [true, false, true, true], &[][..]),
    ] {
        let (ex, r) = run(
            src,
            Input {
                sets: &[("s", s)],
                pairs: &[("e", e)],
                ..Default::default()
            },
        );
        all_ran(&r);
        let got = ["has", "hasnt", "three", "hop"].map(|h| holds(&ex, h));
        assert_eq!(got, want, "e={e:?}");
        assert_eq!(rows(&ex, "p"), ones(p), "e={e:?}");
    }
}

/// A stated truth of a derived head is a fact of it, as for wider heads.
#[test]
fn a_stated_truth_joins_a_derived_one() {
    let src = "pred a(). pred h(). pred g(). h() :- a(). g() :- h().";
    for (stated, a) in [(true, false), (false, true), (false, false)] {
        let (ex, r) = run(
            src,
            Input {
                truths: &[("h", stated), ("a", a)],
                ..Default::default()
            },
        );
        all_ran(&r);
        assert_eq!(holds(&ex, "h"), stated || a);
        assert_eq!(holds(&ex, "g"), stated || a);
    }
}

/// A refused zero-column head is not false: a rule negating it is refused
/// too, never answered from its absence.
#[test]
fn a_rule_negating_a_refused_truth_is_refused() {
    let src = r#"
        pred e(u32, u32). pred big(). pred calm(). pred s(u32). pred p(u32).
        big() :- e(X, Y), X < Y.
        calm() :- not big().
        p(X) :- s(X), not big().
    "#;
    let (ex, r) = run(
        src,
        Input {
            sets: &[("s", &[4])],
            pairs: &[("e", &[(1, 2)])],
            ..Default::default()
        },
    );
    assert!(why(&r, "big").is_some(), "{r:?}");
    for h in ["calm", "p"] {
        assert_eq!(
            why(&r, h).as_deref(),
            Some("reads refused relation `big`"),
            "{r:?}"
        );
        assert!(ex.relation(h).is_none());
    }
}

/// One refused rule refuses the head, even when another rule already derives
/// it: a head is never reported with only some of its rules run.
#[test]
fn a_truth_with_one_refused_rule_is_refused() {
    let src = r#"
        pred a(). pred e(u32, u32). pred h().
        h() :- a().
        h() :- e(X, Y), X < Y.
    "#;
    let (ex, r) = run(
        src,
        Input {
            truths: &[("a", true)],
            pairs: &[("e", &[(1, 2)])],
            ..Default::default()
        },
    );
    assert!(why(&r, "h").is_some(), "{r:?}");
    assert!(ex.relation("h").is_none());
}

/// A zero-column relation that depends on itself is refused by name.
#[test]
fn a_recursive_truth_is_refused() {
    let src = "pred a(). pred b(). pred h(). h() :- a(). h() :- h(), b().";
    let (_, r) = run(
        src,
        Input {
            truths: &[("a", true), ("b", true)],
            ..Default::default()
        },
    );
    assert_eq!(
        why(&r, "h").as_deref(),
        Some("`h` is a zero-column member of a recursive SCC")
    );
}

/// A guard in a recursive component is evaluated before the rounds.
#[test]
fn a_truth_guards_recursion() {
    let src = r#"
        pred e(u32, u32). pred on(). pred r(u32, u32).
        r(X, Y) :- e(X, Y).
        r(X, Z) :- r(X, Y), e(Y, Z), on().
    "#;
    let e: &[(u32, u32)] = &[(1, 2), (2, 3), (3, 4)];
    let closed: BTreeSet<Vec<u32>> = [[1, 2], [2, 3], [3, 4], [1, 3], [2, 4], [1, 4]]
        .iter()
        .map(|p| p.to_vec())
        .collect();
    let base: BTreeSet<Vec<u32>> = e.iter().map(|&(x, y)| vec![x, y]).collect();
    for (on, want) in [(true, &closed), (false, &base)] {
        let (ex, r) = run(
            src,
            Input {
                truths: &[("on", on)],
                pairs: &[("e", e)],
                ..Default::default()
            },
        );
        all_ran(&r);
        assert_eq!(&rows(&ex, "r"), want, "on={on}");
    }
}

/// Random relations against nested loops.
#[test]
fn small_heads_agree_with_nested_loops() {
    let src = r#"
        pred e(u32, u32). pred f(u32, u32). pred s(u32). pred on().
        pred h(u32). pred m(u32). pred any(). pred n(u32).
        h(X) :- s(X).
        h(X) :- e(X, Y), f(Y, Z), s(Z).
        m(Y) :- e(X, Y), f(Y, Z), X != Z, not on().
        any() :- h(X), e(X, Y).
        n(X) :- s(X), not any().
        n(X) :- e(X, Y), h(Y).
    "#;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let (mut full, mut truths) = (0, [0; 2]);
    for round in 0..120 {
        let size = 1 + next(9);
        let mut pairs = |n: u64| -> Vec<(u32, u32)> {
            (0..n)
                .map(|_| (next(7) as u32 + 10, next(7) as u32 + 10))
                .collect()
        };
        let (e, f) = (pairs(size), pairs(size));
        let s: Vec<u32> = (0..next(4)).map(|_| next(7) as u32 + 10).collect();
        let on = next(2) == 1;
        let (ex, r) = run(
            src,
            Input {
                truths: &[("on", on)],
                sets: &[("s", &s)],
                pairs: &[("e", &e), ("f", &f)],
            },
        );
        all_ran(&r);
        let mut h: BTreeSet<u32> = s.iter().copied().collect();
        let mut m = BTreeSet::new();
        for &(x, y) in &e {
            for &(y2, z) in &f {
                if y == y2 && s.contains(&z) {
                    h.insert(x);
                }
                if y == y2 && x != z && !on {
                    m.insert(y);
                }
            }
        }
        let any = e.iter().any(|(x, _)| h.contains(x));
        let mut n: BTreeSet<u32> = s.iter().copied().filter(|_| !any).collect();
        n.extend(e.iter().filter(|(_, y)| h.contains(y)).map(|(x, _)| *x));
        let col = |v: &BTreeSet<u32>| ones(&v.iter().copied().collect::<Vec<_>>());
        assert_eq!(rows(&ex, "h"), col(&h), "round {round}");
        assert_eq!(rows(&ex, "m"), col(&m), "round {round}");
        assert_eq!(holds(&ex, "any"), any, "round {round}");
        assert_eq!(rows(&ex, "n"), col(&n), "round {round}");
        full += usize::from(!h.is_empty() && !m.is_empty() && !n.is_empty());
        truths[usize::from(any)] += 1;
    }
    assert!(full > 20, "{full} rounds with non-empty answers");
    assert!(truths.iter().all(|&t| t > 10), "{truths:?}");
}

/// Atoms sharing no variable: the head holds only when each has a row.
#[test]
fn independent_atoms_must_all_have_a_row() {
    let src = r#"
        pred e(u32, u32). pred s(u32). pred a(). pred b(). pred two(). pred mixed().
        two() :- a(), b().
        mixed() :- s(X), e(Y, Z).
    "#;
    for (l, r) in [(false, false), (false, true), (true, false), (true, true)] {
        let (ex, report) = run(
            src,
            Input {
                truths: &[("a", l), ("b", r)],
                sets: &[("s", if l { &[4] } else { &[] })],
                pairs: &[("e", if r { &[(1, 2)] } else { &[] })],
            },
        );
        all_ran(&report);
        assert_eq!(holds(&ex, "two"), l && r, "{l} {r}");
        assert_eq!(holds(&ex, "mixed"), l && r, "{l} {r}");
    }
}
