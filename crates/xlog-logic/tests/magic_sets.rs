use std::collections::{BTreeMap, BTreeSet, HashMap};

use xlog_logic::{
    parse_program, rewrite_magic_sets, Atom, BodyLiteral, Compiler, MagicSetStatus, MagicSetsMode,
    Program, Term,
};

#[test]
fn parses_magic_sets_pragmas() {
    let auto = parse_program("#pragma magic_sets = auto").expect("parse auto");
    assert_eq!(auto.directives.magic_sets, Some(MagicSetsMode::Auto));

    let on = parse_program("#pragma magic_sets = on").expect("parse on");
    assert_eq!(on.directives.magic_sets, Some(MagicSetsMode::On));

    let off = parse_program("#pragma magic_sets = off").expect("parse off");
    assert_eq!(off.directives.magic_sets, Some(MagicSetsMode::Off));
}

#[test]
fn rewrites_bound_recursive_query_to_magic_predicates() {
    let program = parse_program(
        r#"
        #pragma magic_sets = on
        edge(1, 2).
        edge(2, 3).
        edge(10, 11).
        edge(11, 12).

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).

        ?- reach(1, Y).
    "#,
    )
    .expect("parse");

    let rewritten = rewrite_magic_sets(&program).expect("rewrite");
    assert_eq!(rewritten.report.status, MagicSetStatus::Applied);
    assert_eq!(
        rewritten.report.generated_predicates,
        vec!["__xlog_magic_reach_bf".to_string()]
    );
    assert!(rewritten
        .program
        .rules
        .iter()
        .any(|rule| rule.head.predicate == "__xlog_magic_reach_bf"
            && rule.body.is_empty()
            && rule.head.terms == vec![Term::Integer(1)]));
    assert!(rewritten
        .program
        .rules
        .iter()
        .filter(|rule| rule.head.predicate == "reach")
        .all(|rule| matches!(
            rule.body.first(),
            Some(BodyLiteral::Positive(atom))
                if atom.predicate == "__xlog_magic_reach_bf"
        )));
}

#[test]
fn magic_rewrite_preserves_query_output_and_reduces_recursive_rows() {
    let program = parse_program(
        r#"
        #pragma magic_sets = on
        edge(1, 2).
        edge(2, 3).
        edge(10, 11).
        edge(11, 12).

        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).

        ?- reach(1, Y).
    "#,
    )
    .expect("parse");

    let rewritten = rewrite_magic_sets(&program).expect("rewrite");
    let original_relations = evaluate_positive_i64(&program);
    let rewritten_relations = evaluate_positive_i64(&rewritten.program);

    let original_query = query_rows(&program.queries[0].atom, &original_relations);
    let rewritten_query = query_rows(&rewritten.program.queries[0].atom, &rewritten_relations);
    assert_eq!(rewritten_query, original_query);
    assert_eq!(original_query, rows([vec![1, 2], vec![1, 3]]));

    let original_reach_rows = original_relations
        .get("reach")
        .expect("original reach")
        .len();
    let rewritten_reach_rows = rewritten_relations
        .get("reach")
        .expect("rewritten reach")
        .len();
    assert_eq!(original_reach_rows, 6);
    assert_eq!(rewritten_reach_rows, 2);
    assert!(
        rewritten_reach_rows * 2 <= original_reach_rows,
        "expected at least 50% recursive-row reduction"
    );
}

#[test]
fn declines_unsafe_magic_interactions_with_typed_diagnostics() {
    let auto = parse_program(
        r#"
        #pragma magic_sets = auto
        edge(1, 2).
        stop(2).
        p(X) :- edge(X, Y), not stop(Y).
        p(X) :- p(Y), edge(Y, X).
        ?- p(1).
    "#,
    )
    .expect("parse auto");

    let rewritten = rewrite_magic_sets(&auto).expect("auto decline should not fail");
    assert_eq!(rewritten.report.status, MagicSetStatus::Declined);
    assert!(rewritten
        .report
        .declined_reasons
        .iter()
        .any(|reason| reason.contains("negation")));

    let on = r#"
        #pragma magic_sets = on
        edge(1, 2).
        stop(2).
        p(X) :- edge(X, Y), not stop(Y).
        p(X) :- p(Y), edge(Y, X).
        ?- p(1).
    "#;
    let err = Compiler::new()
        .compile(on)
        .expect_err("magic_sets=on should fail");
    assert!(
        err.to_string().contains("magic_sets error") && err.to_string().contains("negation"),
        "unexpected diagnostic: {err}"
    );
}

#[test]
fn compiler_uses_magic_rewrite_before_lowering() {
    let source = r#"
        #pragma magic_sets = on
        edge(1, 2).
        edge(2, 3).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        ?- reach(1, Y).
    "#;
    let mut compiler = Compiler::new();
    compiler.compile(source).expect("magic program compiles");
    assert!(compiler
        .rel_ids()
        .keys()
        .any(|name| name == "__xlog_magic_reach_bf"));
}

#[test]
fn committed_magic_sets_example_compiles() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root");
    let path = "examples/language-completeness/magic_sets/reach_bound.xlog";
    let full_path = repo_root.join(path);
    let src = std::fs::read_to_string(&full_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", full_path.display()));
    Compiler::new()
        .compile(&src)
        .unwrap_or_else(|err| panic!("{path} failed to compile: {err}"));
}

type Row = Vec<i64>;
type Relations = BTreeMap<String, BTreeSet<Row>>;

fn rows<const N: usize>(items: [Row; N]) -> BTreeSet<Row> {
    items.into_iter().collect()
}

fn evaluate_positive_i64(program: &Program) -> Relations {
    let mut relations: Relations = BTreeMap::new();
    for rule in &program.rules {
        if rule.body.is_empty() {
            if let Some(row) = atom_ground_i64_row(&rule.head) {
                relations
                    .entry(rule.head.predicate.clone())
                    .or_default()
                    .insert(row);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for rule in &program.rules {
            if rule.body.is_empty()
                || rule
                    .body
                    .iter()
                    .any(|lit| !matches!(lit, BodyLiteral::Positive(_)))
            {
                continue;
            }

            let mut bindings = vec![HashMap::<String, i64>::new()];
            for lit in &rule.body {
                let BodyLiteral::Positive(atom) = lit else {
                    unreachable!();
                };
                let relation = relations.get(&atom.predicate).cloned().unwrap_or_default();
                let mut next = Vec::new();
                for binding in &bindings {
                    for row in &relation {
                        if let Some(merged) = match_atom_i64(atom, row, binding) {
                            next.push(merged);
                        }
                    }
                }
                bindings = next;
            }

            for binding in bindings {
                if let Some(row) = instantiate_atom_i64(&rule.head, &binding) {
                    changed |= relations
                        .entry(rule.head.predicate.clone())
                        .or_default()
                        .insert(row);
                }
            }
        }
    }

    relations
}

fn query_rows(atom: &Atom, relations: &Relations) -> BTreeSet<Row> {
    relations
        .get(&atom.predicate)
        .into_iter()
        .flat_map(|rows| rows.iter())
        .filter(|row| match_atom_i64(atom, row, &HashMap::new()).is_some())
        .cloned()
        .collect()
}

fn atom_ground_i64_row(atom: &Atom) -> Option<Row> {
    atom.terms
        .iter()
        .map(|term| match term {
            Term::Integer(value) => i64::try_from(*value).ok(),
            _ => None,
        })
        .collect()
}

fn instantiate_atom_i64(atom: &Atom, binding: &HashMap<String, i64>) -> Option<Row> {
    atom.terms
        .iter()
        .map(|term| match term {
            Term::Integer(value) => i64::try_from(*value).ok(),
            Term::Variable(name) => binding.get(name).copied(),
            _ => None,
        })
        .collect()
}

fn match_atom_i64(
    atom: &Atom,
    row: &[i64],
    binding: &HashMap<String, i64>,
) -> Option<HashMap<String, i64>> {
    if atom.terms.len() != row.len() {
        return None;
    }
    let mut out = binding.clone();
    for (term, value) in atom.terms.iter().zip(row) {
        match term {
            Term::Integer(expected) if *expected == i128::from(*value) => {}
            Term::Integer(_) => return None,
            Term::Variable(name) => match out.get(name) {
                Some(existing) if existing != value => return None,
                Some(_) => {}
                None => {
                    out.insert(name.clone(), *value);
                }
            },
            Term::Anonymous => {}
            _ => return None,
        }
    }
    Some(out)
}

const MAGIC_REACH: &str = r#"
    #pragma magic_sets = on
    pred edge(u32, u32).
    pred reach(u32, u32).
    reach(X, Y) :- edge(X, Y).
    reach(X, Z) :- reach(X, Y), edge(Y, Z).
    ?- reach(1, Y).
    ?- reach(4, Y).
"#;

/// FAILS IF: a compiled magic plan is not self-contained (EXO-462). The
/// plan must name each generated relation with the predicate and adornment
/// it guards, and carry the seed rows typed by the relation's schema, so no
/// runtime needs the rewrite's report or the `__xlog_magic_` name.
#[test]
fn a_compiled_magic_plan_carries_its_relations_and_seeds() {
    let plan = Compiler::new().compile(MAGIC_REACH).expect("compile");
    assert_eq!(
        plan.magic.relations,
        vec![xlog_ir::MagicRelation {
            name: "__xlog_magic_reach_bf".to_string(),
            target: "reach".to_string(),
            adornment: vec![true, false],
            columns: vec![xlog_core::ScalarType::U32],
        }]
    );
    assert_eq!(plan.magic.relations[0].arity(), 1);
    let seed = plan
        .magic
        .seed("__xlog_magic_reach_bf")
        .expect("the seed rows");
    let got: BTreeSet<String> = seed.rows.iter().map(|r| format!("{r:?}")).collect();
    let want: BTreeSet<String> = [
        vec![xlog_ir::ConstValue::U32(1)],
        vec![xlog_ir::ConstValue::U32(4)],
    ]
    .iter()
    .map(|r| format!("{r:?}"))
    .collect();
    assert_eq!(got, want);
    // Every seed belongs to a named relation.
    assert!(plan
        .magic
        .seeds
        .iter()
        .all(|s| plan.magic.relation(&s.relation).is_some()));
}

/// FAILS IF: a program that is not rewritten gets magic metadata: with the
/// pragma off, or declined, the plan's demand is empty.
#[test]
fn a_plan_that_was_not_rewritten_carries_no_magic() {
    let off = MAGIC_REACH.replace("magic_sets = on", "magic_sets = off");
    let plan = Compiler::new().compile(&off).expect("compile");
    assert!(plan.magic.is_empty());
    assert!(plan.magic.seeds.is_empty());
    // `auto` with no bound recursive query declines.
    let declined = r#"
        #pragma magic_sets = auto
        pred edge(u32, u32). pred reach(u32, u32).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        ?- reach(X, Y).
    "#;
    let plan = Compiler::new().compile(declined).expect("compile");
    assert!(plan.magic.is_empty());
}

/// FAILS IF: an authored predicate with the reserved prefix is mistaken for
/// a generated relation. The parser refuses identifiers starting with `__`,
/// so such a program can only be built through the AST. With magic sets
/// enabled (`auto` or `on`) it is refused, before any decline could leave
/// it in the program for the plan to read as a seed; with them off the plan
/// names no magic relation.
#[test]
fn an_authored_magic_prefix_is_refused() {
    let src = r#"
        #pragma magic_sets = auto
        pred edge(u32, u32). pred reach(u32, u32).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        ?- reach(1, Y).
    "#;
    let authored = |src: &str| {
        let mut program = parse_program(src).expect("parse");
        program.rules.push(xlog_logic::Rule {
            head: Atom {
                predicate: "__xlog_magic_reach_bf".to_string(),
                terms: vec![Term::Integer(7)],
            },
            body: vec![],
        });
        program
    };
    // Control: without the authored fact the rewrite applies.
    let applied = rewrite_magic_sets(&parse_program(src).expect("parse")).expect("rewrite");
    assert_eq!(applied.report.status, MagicSetStatus::Applied);

    for mode in ["auto", "on"] {
        let program = authored(&src.replace("magic_sets = auto", &format!("magic_sets = {mode}")));
        let err = rewrite_magic_sets(&program).expect_err(mode);
        assert!(format!("{err}").contains("__xlog_magic_"), "{mode}: {err}");
        assert!(Compiler::new().compile_program(&program).is_err(), "{mode}");
    }
    let off = authored(&src.replace("magic_sets = auto", "magic_sets = off"));
    let plan = Compiler::new().compile_program(&off).expect("compile");
    assert!(plan.magic.is_empty(), "{:?}", plan.magic);
}

/// FAILS IF: the allocation-owned compile path drops or changes the magic
/// demand: both paths must produce the same `magic` field.
#[test]
fn the_owned_compile_path_carries_the_same_magic() {
    let mut program = parse_program(MAGIC_REACH).expect("parse");
    program
        .prepare_authored_constraint_identity_at_root()
        .expect("prepare");
    let plain = Compiler::new()
        .compile_prepared_program(&program)
        .expect("compile");
    let mut reserve = |_bytes: u64| -> xlog_core::Result<std::sync::Arc<dyn Send + Sync>> {
        Ok(std::sync::Arc::new(()))
    };
    let mut scope = xlog_core::CompilationAllocationScope::new(&mut reserve);
    let owned = Compiler::new()
        .compile_prepared_program_with_allocation_owner(&program, &mut scope)
        .expect("owned compile");
    assert!(!plain.magic.is_empty());
    assert_eq!(owned.magic, plain.magic);
}

/// FAILS IF: a runtime loading the plan's seed would hold different bytes
/// than it holds for the same rows written as facts. `encode_seed` must
/// match the fact encoding column for column.
#[test]
fn a_seed_encodes_as_its_facts_encode() {
    let plan = Compiler::new().compile(MAGIC_REACH).expect("compile");
    let seed = plan
        .magic
        .seed("__xlog_magic_reach_bf")
        .expect("the seed rows");
    let (schema, columns) = plan.magic.encode_seed(seed).expect("encode");
    assert_eq!(schema.arity(), 1);
    let one = [Term::Integer(1)];
    let four = [Term::Integer(4)];
    let rows: Vec<&[Term]> = vec![&one, &four];
    let (facts, n) = xlog_logic::ground_term_encoding::encode_fact_columns(
        &rows,
        &[xlog_core::ScalarType::U32],
        false,
    )
    .expect("facts");
    assert_eq!(n, 2);
    assert_eq!(columns, facts);
}
