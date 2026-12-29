//! Which sources an answer rests on: `CubeExecutor::with_sources` and
//! `SourceQuery::of`, against a proof search that enumerates every derivation.

use xlog_core::ScalarType;
use xlog_cube::{CubeExecutor, Ledger, SourceQuery, Sources, SourcesRefusal};
use xlog_ir::ExecutionPlan;
use xlog_logic::Compiler;

type Fact = (&'static str, Vec<u32>);

/// `head :- body` over variables numbered from 0.
struct Rule {
    head: (&'static str, &'static [usize]),
    body: &'static [(&'static str, &'static [usize])],
}

const fn rule(
    head: (&'static str, &'static [usize]),
    body: &'static [(&'static str, &'static [usize])],
) -> Rule {
    Rule { head, body }
}

fn text(rules: &[Rule]) -> String {
    let mut declared: Vec<&str> = Vec::new();
    let mut out = String::new();
    for (name, vars) in rules.iter().flat_map(|r| r.body.iter().chain([&r.head])) {
        if !declared.contains(name) {
            declared.push(name);
            out += &format!("pred {name}({}).\n", vec!["u32"; vars.len()].join(", "));
        }
    }
    let atom = |(name, vars): &(&str, &[usize])| {
        let vars: Vec<String> = vars.iter().map(|v| format!("V{v}")).collect();
        format!("{name}({})", vars.join(", "))
    };
    for r in rules {
        let body: Vec<String> = r.body.iter().map(atom).collect();
        out += &format!("{} :- {}.\n", atom(&r.head), body.join(", "));
    }
    out
}

fn compile(source: &str) -> (CubeExecutor, ExecutionPlan) {
    let mut c = Compiler::new();
    let plan = c.compile(source).expect("the program compiles");
    let mut ex = CubeExecutor::new();
    for (name, id) in c.rel_ids() {
        ex.register_relation(*id, name);
    }
    (ex, plan)
}

fn put(ex: &mut CubeExecutor, name: &str, rows: &[Vec<u32>]) {
    match rows.first().map(Vec::len) {
        Some(1) => ex.put_set(name, &rows.iter().map(|r| r[0]).collect::<Vec<_>>()),
        Some(2) => ex.put_relation(name, &rows.iter().map(|r| (r[0], r[1])).collect::<Vec<_>>()),
        Some(k) => ex.put_rows(name, k, &rows.iter().map(Vec::as_slice).collect::<Vec<_>>()),
        None => {}
    }
}

/// Every instance of the rules' bodies over `facts`: the head and the body's
/// facts.
fn instances(rules: &[Rule], facts: &[Fact]) -> Vec<(Fact, Vec<Fact>)> {
    fn extend(
        rule: &Rule,
        at: usize,
        facts: &[Fact],
        bound: &mut Vec<Option<u32>>,
        used: &mut Vec<Fact>,
        out: &mut Vec<(Fact, Vec<Fact>)>,
    ) {
        let Some((name, vars)) = rule.body.get(at) else {
            let head = rule.head.1.iter().map(|&v| bound[v].unwrap()).collect();
            out.push(((rule.head.0, head), used.clone()));
            return;
        };
        for fact in facts.iter().filter(|(n, _)| n == name) {
            let before = bound.clone();
            let fits = vars
                .iter()
                .zip(&fact.1)
                .all(|(&v, &x)| *bound[v].get_or_insert(x) == x);
            if fits {
                used.push(fact.clone());
                extend(rule, at + 1, facts, bound, used, out);
                used.pop();
            }
            *bound = before;
        }
    }
    let mut out = Vec::new();
    for r in rules {
        extend(r, 0, facts, &mut vec![None; 10], &mut Vec::new(), &mut out);
    }
    out
}

fn model(rules: &[Rule], base: &[Fact]) -> Vec<Fact> {
    let mut facts = base.to_vec();
    loop {
        let before = facts.len();
        for (head, _) in instances(rules, &facts) {
            if !facts.contains(&head) {
                facts.push(head);
            }
        }
        if facts.len() == before {
            return facts;
        }
    }
}

/// The base facts used by some proof of `fact` in which no fact is proved from
/// itself, or `None` when there is no such proof beside `path`.
fn proofs(
    fact: &Fact,
    path: &mut Vec<Fact>,
    base: &[Fact],
    steps: &[(Fact, Vec<Fact>)],
) -> Option<Vec<Fact>> {
    if path.contains(fact) {
        return None;
    }
    let mut found = base.contains(fact).then(|| vec![fact.clone()]);
    path.push(fact.clone());
    for (_, body) in steps.iter().filter(|(head, _)| head == fact) {
        let parts: Option<Vec<_>> = body.iter().map(|b| proofs(b, path, base, steps)).collect();
        if let Some(parts) = parts {
            let all = found.get_or_insert_default();
            for f in parts.into_iter().flatten() {
                if !all.contains(&f) {
                    all.push(f);
                }
            }
        }
    }
    path.pop();
    found
}

/// Asks for every fact of the model. No source of a proof may be missing, and
/// without recursion there is none too many. Returns how many there were
/// beyond the proofs, and how many there were at all.
fn check(name: &str, rules: &[Rule], base: &[Fact], recursive: bool) -> (usize, usize) {
    let (mut ex, plan) = compile(&text(rules));
    let mut names: Vec<&str> = Vec::new();
    for (n, _) in base {
        if !names.contains(n) {
            names.push(n);
        }
    }
    for n in names {
        let rows: Vec<_> = base
            .iter()
            .filter(|f| f.0 == n)
            .map(|f| f.1.clone())
            .collect();
        put(&mut ex, n, &rows);
    }
    // Every third fact has a second source, and every fifth shares one.
    let mut ledger = Ledger::new();
    let roots = |i: usize| {
        let mut roots = vec![100 + i as u64];
        roots.extend(i.is_multiple_of(3).then_some(1000 + i as u64));
        roots.extend(i.is_multiple_of(5).then_some(7));
        roots
    };
    for (i, (n, fact)) in base.iter().enumerate() {
        for root in roots(i) {
            ledger.put(n, fact, root);
        }
    }
    let query = ex.with_sources(&plan).expect("the program runs");
    let facts = model(rules, base);
    let steps = instances(rules, &facts);
    let (mut extra, mut all) = (0, 0);
    for fact in &facts {
        let used = proofs(fact, &mut Vec::new(), base, &steps).expect("a proof");
        let at = |f: &Fact| base.iter().position(|b| b == f).unwrap();
        let mut expected: Vec<u64> = used.iter().flat_map(|f| roots(at(f))).collect();
        expected.sort_unstable();
        expected.dedup();
        let Sources::Of(found) = query.of(fact.0, &fact.1, &ledger).expect(name) else {
            panic!("{name}: {fact:?} is an answer");
        };
        assert!(found.is_sorted_by(|a, b| a < b), "{name}: {found:?}");
        for root in &expected {
            assert!(found.contains(root), "{name}: {fact:?} misses {root}");
        }
        if !recursive {
            assert_eq!(found, expected, "{name}: {fact:?}");
        }
        extra += found.len() - expected.len();
        all += found.len();
    }
    (extra, all)
}

fn pairs(name: &'static str, rows: &[(u32, u32)]) -> Vec<Fact> {
    rows.iter().map(|&(a, b)| (name, vec![a, b])).collect()
}

/// A graph over `n` nodes from a seed.
fn graph(name: &'static str, seed: u32, n: u32, edges: usize) -> Vec<Fact> {
    let mut x = seed;
    let mut rows = Vec::new();
    while rows.len() < edges {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let edge = ((x >> 8) % n, (x >> 20) % n);
        if !rows.contains(&edge) {
            rows.push(edge);
        }
    }
    pairs(name, &rows)
}

#[test]
fn a_program_without_recursion_names_exactly_the_sources_of_its_proofs() {
    let rules = [
        rule(("two", &[0, 2]), &[("a", &[0, 1]), ("b", &[1, 2])]),
        rule(("two", &[0, 1]), &[("c", &[0, 1])]),
        rule(("two", &[0, 0]), &[("c", &[1, 0])]),
        rule(("top", &[0, 2]), &[("two", &[0, 1]), ("two", &[1, 2])]),
        rule(("some", &[0]), &[("top", &[0, 1]), ("a", &[1, 2])]),
        rule(("both", &[0]), &[("some", &[0]), ("mark", &[0])]),
    ];
    for seed in 0..12 {
        let mut base = graph("a", seed, 5, 8);
        base.extend(graph("b", seed + 50, 5, 8));
        base.extend(graph("c", seed + 90, 5, 3));
        base.extend((0..4).map(|x| ("mark", vec![x])));
        let (extra, all) = check("layers", &rules, &base, false);
        assert!(extra == 0 && all > 0);
    }
}

#[test]
fn wide_atoms_and_wide_heads_keep_their_rows_apart() {
    let rules = [
        rule(("w", &[0, 1, 2]), &[("t", &[0, 1, 2]), ("a", &[0, 2])]),
        rule(("h", &[0, 3]), &[("w", &[0, 1, 2]), ("a", &[1, 3])]),
        // Needs some rows of `w`, and not the others their cells would make.
        rule(("pick", &[0]), &[("w", &[0, 1, 2]), ("b", &[1, 2])]),
        rule(("first", &[0]), &[("t", &[0, 1, 2])]),
    ];
    for seed in 0..6 {
        let mut base = graph("a", seed, 4, 9);
        base.extend(graph("b", seed + 30, 4, 6));
        base.extend(
            graph("", seed + 9, 16, 14)
                .into_iter()
                .map(|(_, r)| ("t", vec![r[0] % 4, r[0] / 4, r[1] % 4])),
        );
        base.sort();
        base.dedup();
        let (extra, all) = check("wide", &rules, &base, false);
        assert!(extra == 0 && all > 0);
    }
}

#[test]
fn recursion_misses_no_source_and_the_detours_are_counted() {
    let programs = [
        (
            "right linear",
            vec![
                rule(("r", &[0, 1]), &[("e", &[0, 1])]),
                rule(("r", &[0, 2]), &[("e", &[0, 1]), ("r", &[1, 2])]),
            ],
        ),
        (
            "left linear",
            vec![
                rule(("r", &[0, 1]), &[("e", &[0, 1])]),
                rule(("r", &[0, 2]), &[("r", &[0, 1]), ("e", &[1, 2])]),
            ],
        ),
        (
            "nonlinear",
            vec![
                rule(("r", &[0, 1]), &[("e", &[0, 1])]),
                rule(("r", &[0, 2]), &[("r", &[0, 1]), ("r", &[1, 2])]),
            ],
        ),
        (
            "mutual",
            vec![
                rule(("odd", &[0, 1]), &[("e", &[0, 1])]),
                rule(("odd", &[0, 2]), &[("even", &[0, 1]), ("e", &[1, 2])]),
                rule(("even", &[0, 2]), &[("odd", &[0, 1]), ("e", &[1, 2])]),
            ],
        ),
        (
            "one column",
            vec![
                rule(("n", &[0]), &[("start", &[0])]),
                rule(("n", &[1]), &[("n", &[0]), ("e", &[0, 1])]),
            ],
        ),
    ];
    for (name, rules) in &programs {
        let (mut extra, mut all) = (0, 0);
        for seed in 0..6 {
            let mut base = graph("e", seed, 4, 6);
            if *name == "one column" {
                base.push(("start", vec![base[0].1[0]]));
            }
            let (e, a) = check(name, rules, &base, true);
            extra += e;
            all += a;
        }
        println!("{name}: {extra} of {all} sources come from detours");
        assert!(all > extra);
    }
}

const REACH: &str = r#"
    pred edge(u32, u32). pred reach(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
"#;

fn ledger(rows: &[(&str, &[u32], u64)]) -> Ledger {
    let mut l = Ledger::new();
    for &(name, fact, root) in rows {
        l.put(name, fact, root);
    }
    l
}

#[test]
fn an_answer_far_from_its_facts_names_every_one_of_them() {
    let (mut ex, plan) = compile(REACH);
    let chain: Vec<(u32, u32)> = (0..200).map(|i| (i, i + 1)).collect();
    ex.put_relation("edge", &chain);
    let mut l = Ledger::new();
    for &(a, b) in &chain {
        l.put("edge", &[a, b], u64::from(a));
    }
    let query = ex.with_sources(&plan).unwrap();
    assert_eq!(
        query.of("reach", &[10, 190], &l),
        Ok(Sources::Of((10..190).collect()))
    );
}

#[test]
fn what_is_no_answer_has_no_sources() {
    let (mut ex, plan) = compile(REACH);
    ex.put_relation("edge", &[(1, 2), (2, 3)]);
    let query = ex.with_sources(&plan).unwrap();
    // Not an empty set, and no complaint about the ledger, which is empty.
    assert_eq!(
        query.of("reach", &[3, 1], &Ledger::new()),
        Ok(Sources::NoAnswer)
    );
}

#[test]
fn a_used_fact_without_a_source_is_named() {
    let (mut ex, plan) = compile(REACH);
    ex.put_relation("edge", &[(1, 2), (2, 3), (3, 4)]);
    let query = ex.with_sources(&plan).unwrap();
    let l = ledger(&[("edge", &[1, 2], 5), ("edge", &[3, 4], 6)]);
    assert_eq!(query.of("reach", &[1, 2], &l), Ok(Sources::Of(vec![5])));
    let missing = SourcesRefusal::NoSource {
        relation: "edge".into(),
        fact: vec![2, 3],
    };
    assert_eq!(query.of("reach", &[1, 4], &l), Err(missing));
}

#[test]
fn a_fact_stated_for_a_derived_relation_is_evidence_too() {
    let (mut ex, plan) = compile(REACH);
    ex.put_relation("edge", &[(1, 2), (2, 3)]);
    ex.put_relation("reach", &[(1, 2), (7, 2)]);
    let query = ex.with_sources(&plan).unwrap();
    let edges = [("edge", &[1u32, 2][..], 1), ("edge", &[2, 3], 2)];
    let missing = SourcesRefusal::NoSource {
        relation: "reach".into(),
        fact: vec![1, 2],
    };
    assert_eq!(query.of("reach", &[1, 3], &ledger(&edges)), Err(missing));
    let mut l = ledger(&edges);
    l.put("reach", &[1, 2], 3);
    l.put("reach", &[7, 2], 4);
    assert_eq!(
        query.of("reach", &[1, 3], &l),
        Ok(Sources::Of(vec![1, 2, 3]))
    );
    assert_eq!(query.of("reach", &[7, 3], &l), Ok(Sources::Of(vec![2, 4])));
    // A base fact rests on its own sources.
    assert_eq!(query.of("edge", &[2, 3], &l), Ok(Sources::Of(vec![2])));
}

#[test]
fn comparisons_and_constants_select_without_being_evidence() {
    let (mut ex, plan) = compile(
        "pred e(u32, u32). pred h(u32, u32). pred five(u32).
         h(X, Z) :- e(X, Y), e(Y, Z), X != Z, Y < 6.
         five(X) :- e(X, 5).",
    );
    ex.put_relation("e", &[(1, 5), (5, 2), (1, 7), (7, 2), (5, 1), (3, 5)]);
    let l = ledger(&[
        ("e", &[1, 5], 10),
        ("e", &[5, 2], 11),
        ("e", &[1, 7], 12),
        ("e", &[7, 2], 13),
        ("e", &[5, 1], 14),
        ("e", &[3, 5], 15),
    ]);
    let query = ex.with_sources(&plan).unwrap();
    assert_eq!(query.of("h", &[1, 2], &l), Ok(Sources::Of(vec![10, 11])));
    assert_eq!(query.of("h", &[1, 1], &l), Ok(Sources::NoAnswer));
    assert_eq!(query.of("five", &[3], &l), Ok(Sources::Of(vec![15])));
}

#[test]
fn an_answer_whose_absence_or_number_matters_is_refused_by_name() {
    let source = "pred e(u32, u32). pred f(u32, u32). pred no(u32, u32). pred up(u32, u32).
         pred n(u32, u64). pred s(u32, u32). pred ok(u32, u32).
         no(X, Y) :- e(X, Y), not f(X, Y).
         up(X, Z) :- no(X, Y), e(Y, Z).
         n(X, count(Y)) :- e(X, Y).
         s(X, Z) :- e(X, Y), Z is X + Y.
         ok(X, Y) :- e(X, Y), f(Y, X).";
    let (mut ex, plan) = compile(source);
    // Arithmetic needs to know what the ids stand for.
    ex.declare("e", &[ScalarType::U32; 2]);
    ex.put_relation("e", &[(1, 2), (2, 1)]);
    ex.put_relation("f", &[(2, 1)]);
    let l = ledger(&[("e", &[1, 2], 1), ("e", &[2, 1], 2), ("f", &[2, 1], 3)]);
    let query = ex.with_sources(&plan).unwrap();
    let refused = |r: Result<Sources, SourcesRefusal>| r.unwrap_err();
    assert_eq!(
        refused(query.of("no", &[1, 2], &l)),
        SourcesRefusal::Negates("no".into())
    );
    assert_eq!(
        refused(query.of("up", &[1, 1], &l)),
        SourcesRefusal::Negates("no".into())
    );
    assert_eq!(
        refused(query.of("n", &[1, 1], &l)),
        SourcesRefusal::Aggregates("n".into())
    );
    assert_eq!(
        refused(query.of("s", &[1, 3], &l)),
        SourcesRefusal::Computes("s".into())
    );
    // What rests on none of them is answered.
    assert_eq!(query.of("ok", &[1, 2], &l), Ok(Sources::Of(vec![1, 3])));
}

#[test]
fn a_question_about_no_such_relation_or_width_is_refused() {
    let (mut ex, plan) = compile(REACH);
    ex.put_relation("edge", &[(1, 2)]);
    let query = ex.with_sources(&plan).unwrap();
    let l = Ledger::new();
    assert_eq!(
        query.of("raech", &[1, 2], &l),
        Err(SourcesRefusal::Unknown("raech".into()))
    );
    assert_eq!(
        query.of("reach", &[1], &l),
        Err(SourcesRefusal::Width {
            relation: "reach".into(),
            columns: 2
        })
    );
}

#[test]
fn a_relation_without_columns_is_refused() {
    let (mut ex, plan) =
        compile("pred rain(). pred e(u32, u32). pred wet(u32, u32). wet(X, Y) :- e(X, Y), rain().");
    ex.put_relation("e", &[(1, 2)]);
    ex.put_truth("rain", true);
    let query = ex.with_sources(&plan).unwrap();
    let l = ledger(&[("e", &[1, 2], 1)]);
    assert_eq!(
        query.of("wet", &[1, 2], &l),
        Err(SourcesRefusal::NoColumns("rain".into()))
    );
}

#[test]
fn a_wide_relation_with_more_rows_than_the_tile_is_refused_by_name() {
    let (mut ex, plan) = compile("pred t(u32, u32, u32). pred first(u32). first(X) :- t(X, Y, Z).");
    let rows: Vec<Vec<u32>> = (0..300).map(|i| vec![i % 7, i / 20, i % 20]).collect();
    put(&mut ex, "t", &rows);
    let query = ex.with_sources(&plan).unwrap();
    let refusal = query.of("first", &[1], &Ledger::new()).unwrap_err();
    assert_eq!(
        refusal.to_string(),
        "a rule of `first`: a joined wide relation has 300 rows; one tile holds 256"
    );
}

#[test]
fn a_relation_that_was_not_run_is_refused_rather_than_called_no_answer() {
    // An atom with one variable twice is not taken by the cube's walk.
    let (mut ex, plan) =
        compile("pred e(u32, u32). pred h(u32, u32). h(X, Y) :- e(X, X), e(X, Y).");
    ex.put_relation("e", &[(1, 1), (1, 2)]);
    let query = ex.with_sources(&plan).unwrap();
    match query.of("h", &[1, 2], &Ledger::new()) {
        Err(SourcesRefusal::NotRun { head, .. }) => assert_eq!(head, "h"),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_plan_rewritten_for_one_query_is_refused() {
    let (mut ex, plan) = compile(&format!("#pragma magic_sets = on\n{REACH} ?- reach(1, Y)."));
    ex.put_relation("edge", &[(1, 2)]);
    let refusal = ex
        .with_sources(&plan)
        .map(|_: SourceQuery<'_>| ())
        .unwrap_err();
    assert_eq!(refusal, SourcesRefusal::Rewritten);
}

#[test]
fn asking_leaves_the_answers_and_the_demand_as_they_were() {
    let run = |ask: bool| {
        let (mut ex, plan) = compile(REACH);
        ex.put_relation("edge", &[(1, 2), (2, 3), (3, 1)]);
        if ask {
            let query = ex.with_sources(&plan).unwrap();
            let l = ledger(&[
                ("edge", &[1, 2], 1),
                ("edge", &[2, 3], 1),
                ("edge", &[3, 1], 1),
            ]);
            assert_eq!(query.of("reach", &[1, 1], &l), Ok(Sources::Of(vec![1])));
        } else {
            ex.execute_plan(&plan).unwrap();
        }
        ex.relation("reach")
    };
    assert_eq!(run(true), run(false));

    let (mut ex, plan) = compile(
        "pred a(u32, u32). pred h(u32, u32). pred g(u32, u32).
         h(X, Z) :- a(X, Y), a(Y, Z). g(X, Z) :- h(X, Y), a(Y, Z).",
    );
    ex.put_relation("a", &[(1, 2), (2, 3), (3, 4)]);
    ex.demand(&["g"]);
    let l = ledger(&[("a", &[1, 2], 1), ("a", &[2, 3], 2)]);
    // A head outside the demand can still be asked about.
    let query = ex.with_sources(&plan).unwrap();
    assert_eq!(query.of("h", &[1, 3], &l), Ok(Sources::Of(vec![1, 2])));
    let report = ex.execute_plan(&plan).unwrap();
    assert_eq!(report.undecoded, ["h"]);
}
