//! Which sources an answer rests on.
//!
//! A host may know where its facts come from. It names the sources in a
//! [`Ledger`], beside the facts and never as a column of them, so no rule, no
//! aggregate and no answer can see one. [`CubeExecutor::with_sources`] runs a
//! plan, and [`SourceQuery::of`] then asks for one answer: which sources do
//! its reasons use, all of them together?
//!
//! The answer's rules are read from the head down. The facts needed so far
//! bind the head's variables of every rule that derives them, and each atom
//! of the body is asked for its rows under that binding. Rows of a given
//! relation are facts the answer uses; rows of a derived one are needed next.
//! A fact is asked about once, so recursion ends.
//!
//! - Every source of every used fact is named. A derivation that goes round a
//!   cycle and proves a fact from itself is followed too, so in a recursive
//!   program the set may also name sources that no shortest reason needs. It
//!   never leaves one out.
//! - A used fact without a source refuses the question
//!   ([`SourcesRefusal::NoSource`]): a set known in part would look
//!   independent of evidence it shares.
//! - An answer that rests on the absence of a fact, on a number of facts or on
//!   a computed value is refused by name, and so is one of a rule this walk
//!   does not take. What the rest of the program does is no concern of it.
//! - A comparison is no evidence.

use lance_graph_xlog::cube::{Atom, CubeRefusal, Restrict, SetExpr};
use xlog_ir::{ExecutionPlan, JoinType, ProjectExpr, RirNode};

use crate::lanes::{Labels, Lane};
use crate::{
    distinct, flatten_body, lookup, refs, sorted_difference, CubeExecutor, Flat, Label,
    PlanRefusal, Recipe, Refusal, Shape, Store,
};

/// A fact and a source that states it.
type Stated = (Vec<u32>, u64);

/// The sources of facts, as the host knows them. A fact may have several.
///
/// A fact is named by its relation and its ids, as [`CubeExecutor::relation`]
/// gives them, not by where a copy of it is stored.
#[derive(Clone, Debug, Default)]
pub struct Ledger {
    relations: Vec<(String, Vec<Stated>)>,
}

impl Ledger {
    pub fn new() -> Self {
        Self::default()
    }

    /// `source` states `fact` of `relation`.
    pub fn put(&mut self, relation: &str, fact: &[u32], source: u64) {
        let row = (fact.to_vec(), source);
        match self.relations.iter_mut().find(|(n, _)| n == relation) {
            Some((_, rows)) => rows.push(row),
            None => self.relations.push((relation.to_string(), vec![row])),
        }
    }

    /// Add the sources of `facts`, which are in order and distinct, to `out`,
    /// in one pass over both. The error is the first fact without one.
    fn read<'f>(
        &self,
        relation: &str,
        facts: &'f [Vec<u32>],
        out: &mut Vec<u64>,
    ) -> Result<(), &'f Vec<u32>> {
        let rows = self.relations.iter().find(|(n, _)| n == relation);
        let mut rows: Vec<&Stated> = rows.iter().flat_map(|(_, r)| r).collect();
        rows.sort_unstable();
        let mut rows = rows.into_iter().peekable();
        for fact in facts {
            while rows.next_if(|(f, _)| f < fact).is_some() {}
            let before = out.len();
            while let Some((_, source)) = rows.next_if(|(f, _)| f == fact) {
                out.push(*source);
            }
            if out.len() == before {
                return Err(fact);
            }
        }
        Ok(())
    }
}

/// What an answer rests on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Sources {
    /// Its sources in order, each once. Never empty.
    Of(Vec<u64>),
    /// The fact is no answer of the program.
    NoAnswer,
}

/// Why the sources of an answer are not known.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourcesRefusal {
    /// The plan could not run.
    Plan(PlanRefusal),
    /// The plan was rewritten for the bindings of its queries. Its relations
    /// hold what those queries need, and its demand is no evidence. Compile
    /// the program without magic sets.
    Rewritten,
    /// The program has no relation of this name.
    Unknown(String),
    /// The fact asked about has another width than the relation.
    Width { relation: String, columns: usize },
    /// The rules of the relation asked about were refused.
    NotRun { head: String, reason: String },
    /// The answer may rest on a rule of this head that negates an atom. That a
    /// fact is absent has no source.
    Negates(String),
    /// The answer may rest on a rule of this head that aggregates.
    Aggregates(String),
    /// The answer may rest on a rule of this head that computes a column.
    Computes(String),
    /// The answer may rest on this relation, which has no columns.
    NoColumns(String),
    /// A rule of this head is no body this walk takes.
    Rule { head: String, reason: Refusal },
    /// A fact the answer uses has no source in the ledger.
    NoSource { relation: String, fact: Vec<u32> },
}

impl std::fmt::Display for SourcesRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Plan(e) => write!(f, "the plan did not run: {e:?}"),
            Self::Rewritten => write!(f, "the plan was rewritten for the bindings of its queries"),
            Self::Unknown(n) => write!(f, "the program has no relation `{n}`"),
            Self::Width { relation, columns } => {
                write!(f, "`{relation}` has {columns} columns")
            }
            Self::NotRun { head, reason } => write!(f, "`{head}` was not run: {reason}"),
            Self::Negates(h) => write!(f, "a rule of `{h}` rests on the absence of a fact"),
            Self::Aggregates(h) => write!(f, "a rule of `{h}` aggregates"),
            Self::Computes(h) => write!(f, "a rule of `{h}` computes a column"),
            Self::NoColumns(n) => write!(f, "`{n}` has no columns"),
            Self::Rule { head, reason } => write!(f, "a rule of `{head}`: {reason}"),
            Self::NoSource { relation, fact } => write!(f, "`{relation}`{fact:?} has no source"),
        }
    }
}

impl std::error::Error for SourcesRefusal {}

/// A plan that ran, to be asked what its answers rest on.
pub struct SourceQuery<'a> {
    executor: &'a CubeExecutor,
    plan: &'a ExecutionPlan,
    /// The heads that were refused, with the reason.
    refused: Vec<(String, String)>,
}

/// A rule's head and body.
type Headed<'p> = (Label, &'p RirNode);

/// A rule an answer may rest on: its body, and per atom the relation and the
/// variables of its columns.
struct Step {
    head: Label,
    body: Recipe,
    atoms: Vec<(Label, Vec<u8>)>,
}

impl CubeExecutor {
    /// Run `plan` as [`Self::execute_plan`] does, every head decoded whatever
    /// the demand, and hold it to be asked for the sources of its answers.
    pub fn with_sources<'a>(
        &'a mut self,
        plan: &'a ExecutionPlan,
    ) -> Result<SourceQuery<'a>, SourcesRefusal> {
        if !plan.magic.relations.is_empty() {
            return Err(SourcesRefusal::Rewritten);
        }
        let demand = std::mem::take(&mut self.demand);
        let report = self.execute_plan(plan);
        self.demand = demand;
        Ok(SourceQuery {
            refused: report.map_err(SourcesRefusal::Plan)?.refused,
            executor: self,
            plan,
        })
    }
}

impl SourceQuery<'_> {
    /// The sources that `fact` of `relation` rests on, by `ledger`.
    pub fn of(
        &self,
        relation: &str,
        fact: &[u32],
        ledger: &Ledger,
    ) -> Result<Sources, SourcesRefusal> {
        let vocab = &self.executor.vocab;
        let asked = vocab
            .index_of(relation)
            .ok_or_else(|| SourcesRefusal::Unknown(relation.to_string()))?;
        if let Some((head, reason)) = self.refused.iter().find(|(h, _)| h == relation) {
            return Err(SourcesRefusal::NotRun {
                head: head.clone(),
                reason: reason.clone(),
            });
        }
        let columns = self.columns();
        if let Some(&columns) = columns.get(asked).filter(|&&k| k != fact.len()) {
            return Err(SourcesRefusal::Width {
                relation: relation.to_string(),
                columns,
            });
        }
        if !self.rows(asked).iter().any(|row| row == fact) {
            return Ok(Sources::NoAnswer);
        }
        let used = self.used(asked, fact, columns)?;
        let derived = self.executor.heads(self.plan);
        let mut out = Vec::new();
        for (l, facts) in used.iter() {
            // Of a derived relation, the facts the host stated.
            let stated = derived.has(l).then(|| {
                let given = self.executor.given(l).rows().unwrap_or_default();
                let only_derived = sorted_difference(facts, &distinct(given.into_iter()));
                sorted_difference(facts, &only_derived)
            });
            let facts = stated.as_ref().unwrap_or(facts);
            let name = self.name(l);
            ledger
                .read(&name, facts, &mut out)
                .map_err(|fact| SourcesRefusal::NoSource {
                    relation: name.clone(),
                    fact: fact.clone(),
                })?;
        }
        out.sort_unstable();
        out.dedup();
        Ok(Sources::Of(out))
    }

    fn name(&self, l: Label) -> String {
        let name = self.executor.vocab.label(l);
        name.unwrap_or_default().to_string()
    }

    fn rows(&self, l: Label) -> Vec<Vec<u32>> {
        self.executor.relation(&self.name(l)).unwrap_or_default()
    }

    /// Every relation's width.
    fn columns(&self) -> Lane<Label, usize> {
        let known = self.plan.rel_arities.iter();
        let mut columns = known
            .filter_map(|(rel, &k)| Some((*self.executor.labels.get(*rel)?, k)))
            .collect();
        self.executor.head_widths(self.plan, &mut columns);
        columns
    }

    /// The rules `asked` may rest on, and the relations they read with it.
    fn cone(&self, asked: Label) -> Result<(Vec<Headed<'_>>, Labels), SourcesRefusal> {
        let mut reads: Labels = [asked].into_iter().collect();
        let mut open = vec![asked];
        let mut rules = Vec::new();
        while let Some(head) = open.pop() {
            let name = self.name(head);
            let own = self.plan.rules_by_scc.iter().flatten();
            for rule in own.filter(|r| r.head == name) {
                without_source(&rule.body).map_or(Ok(()), |why| Err(why(name.clone())))?;
                let mut unknown = None;
                rule.body
                    .visit_referenced_relations(&mut |rel| match self.executor.label(rel) {
                        Ok(l) if !reads.has(l) => {
                            reads.put(l);
                            open.push(l);
                        }
                        Ok(_) => {}
                        Err(e) => unknown = Some(e),
                    });
                if let Some(reason) = unknown {
                    return Err(SourcesRefusal::Rule { head: name, reason });
                }
                rules.push((head, &rule.body));
            }
        }
        Ok((rules, reads))
    }

    /// The facts that the reasons of `fact` use, by relation, each in order
    /// and once.
    fn used(
        &self,
        asked: Label,
        fact: &[u32],
        columns: Lane<Label, usize>,
    ) -> Result<Lane<Label, Vec<Vec<u32>>>, SourcesRefusal> {
        let (rules, reads) = self.cone(asked)?;
        if let Some(l) = reads.iter().find(|&l| columns.get(l) == Some(&0)) {
            return Err(SourcesRefusal::NoColumns(self.name(l)));
        }
        let (mut store, steps) = self.steps(&rules, reads, columns)?;
        let mut used: Lane<Label, Vec<Vec<u32>>> = Lane::default();
        used.put(asked, vec![fact.to_vec()]);
        let mut needed = used.clone();
        loop {
            let Some(head) = needed.keys().next() else {
                return Ok(used);
            };
            let facts = needed.take(head).unwrap_or_default();
            for step in steps.iter().filter(|s| s.head == head) {
                let refused = |reason| SourcesRefusal::Rule {
                    head: self.name(head),
                    reason,
                };
                // Rows of a wide head are named by positions of the map.
                let most = store.globals().map_err(cube)?.len();
                for facts in facts.chunks(most.max(1)) {
                    let body = bind(&mut store, &step.body, facts).map_err(cube)?;
                    for (l, vars) in &step.atoms {
                        let atom = Recipe {
                            head: vars.clone(),
                            ..body.clone()
                        };
                        let rows = CubeExecutor::run_recipe(&store, &atom).map_err(refused)?;
                        let known = used.at(*l);
                        let new = sorted_difference(&distinct(rows.into_iter()), known);
                        known.extend(new.iter().cloned());
                        known.sort_unstable();
                        if !new.is_empty() && steps.iter().any(|s| s.head == *l) {
                            needed.at(*l).extend(new);
                        }
                    }
                }
            }
        }
    }

    /// The complete relations of `reads` in a cube, and `rules` over them.
    fn steps(
        &self,
        rules: &[Headed<'_>],
        reads: Labels,
        columns: Lane<Label, usize>,
    ) -> Result<(Store, Vec<Step>), SourcesRefusal> {
        let ex = self.executor;
        let rows: Vec<(Label, Vec<Vec<u32>>)> = reads.iter().map(|l| (l, self.rows(l))).collect();
        let ids = rows.iter().flat_map(|(_, rows)| rows.iter().flatten());
        let wide = columns.iter().filter(|(_, &k)| k > 2);
        let shape = Shape {
            arity: self
                .plan
                .rel_arities
                .iter()
                .map(|(&r, &k)| (r, k))
                .collect(),
            wide: wide.map(|(l, &k)| (l, k)).collect(),
            columns,
            joined: reads,
        };
        let ids = ids.map(|&id| u64::from(id)).collect();
        let mut store =
            Store::over(ids, &[], shape, ex.read.clone()).map_err(SourcesRefusal::Plan)?;
        ex.compare_as(&mut store, self.plan)
            .map_err(SourcesRefusal::Plan)?;
        let mut current = Lane::default();
        for (l, rows) in &rows {
            store
                .keep(&mut current, *l, &refs(rows))
                .map_err(SourcesRefusal::Plan)?;
        }
        let steps = rules.iter().map(|&(head, body)| {
            let step = self.step(&store, &current, head, body);
            step.map_err(|reason| SourcesRefusal::Rule {
                head: self.name(head),
                reason,
            })
        });
        let steps = steps.collect::<Result<_, _>>()?;
        Ok((store, steps))
    }

    fn step(
        &self,
        store: &Store,
        current: &Lane<Label, u32>,
        head: Label,
        body: &RirNode,
    ) -> Result<Step, Refusal> {
        let arity = |rel| store.arity.get(rel).copied().unwrap_or(2);
        let Flat {
            leaves,
            widths,
            class,
            ..
        } = flatten_body(body, &arity)?;
        // The variables as `recipes` numbers them; it refuses one past `u8`.
        let mut variables = class.iter().map(|&v| v as u8);
        let atoms = leaves.iter().zip(&widths).map(|(&rel, &width)| {
            let own = variables.by_ref().take(width).collect();
            Ok((self.executor.label(rel)?, own))
        });
        let atoms = atoms.collect::<Result<_, _>>()?;
        let resolve = |l: Label, _: usize| lookup(current, l);
        // Every relation is complete, so no atom is substituted and the body is
        // one recipe.
        let mut recipes = self.executor.recipes(store, &resolve, body)?;
        let body = recipes.pop().ok_or(Refusal::Unfold("no recipe"))?;
        Ok(Step { head, body, atoms })
    }
}

fn cube(e: CubeRefusal) -> SourcesRefusal {
    SourcesRefusal::Plan(PlanRefusal::Cube(e))
}

/// `body` where its head is one of `facts`.
fn bind(store: &mut Store, body: &Recipe, facts: &[Vec<u32>]) -> Result<Recipe, CubeRefusal> {
    let mut body = body.clone();
    match body.head[..] {
        [u] => {
            let ids: Vec<u32> = facts.iter().map(|f| f[0]).collect();
            let set = SetExpr::Set(store.cube.add_set(&store.table, &ids)?);
            body.restrict.push(Restrict { var: u, set });
        }
        [u, v] if u == v => {
            let ids = facts.iter().filter(|f| f[0] == f[1]).map(|f| f[0]);
            let ids: Vec<u32> = ids.collect();
            let set = SetExpr::Set(store.cube.add_set(&store.table, &ids)?);
            body.restrict.push(Restrict { var: u, set });
        }
        [u, v] => {
            let pairs: Vec<(u32, u32)> = facts.iter().map(|f| (f[0], f[1])).collect();
            let rel = store.cube.add_relation(&store.table, &pairs)?;
            body.atoms.push(Atom { rel, vars: [u, v] });
        }
        // As a wide atom: the row is a variable, and each column a pair
        // relation of it.
        _ => {
            let row = body.k as u8;
            body.k += 1;
            let ids: Vec<u32> = store.globals()?.iter().map(|&g| g as u32).collect();
            for (c, &v) in body.head.iter().enumerate() {
                let cells = ids.iter().zip(facts).map(|(&id, f)| (id, f[c]));
                let cells: Vec<(u32, u32)> = cells.collect();
                let rel = store.cube.add_relation(&store.table, &cells)?;
                body.atoms.push(Atom {
                    rel,
                    vars: [row, v],
                });
            }
        }
    }
    Ok(body)
}

/// Why a body's answers rest on more than the facts it reads: the refusal, to
/// be given the rule's head.
fn without_source(body: &RirNode) -> Option<fn(String) -> SourcesRefusal> {
    let computes = |columns: &[ProjectExpr]| {
        let computed = columns
            .iter()
            .any(|c| matches!(c, ProjectExpr::Computed(..)));
        computed.then_some(SourcesRefusal::Computes as fn(String) -> SourcesRefusal)
    };
    match body {
        RirNode::GroupBy { .. } => Some(SourcesRefusal::Aggregates),
        RirNode::Diff { .. }
        | RirNode::Join {
            join_type: JoinType::Semi | JoinType::Anti,
            ..
        } => Some(SourcesRefusal::Negates),
        // An atom below matters more than the column made up to join it.
        RirNode::Project { input, columns } => without_source(input).or_else(|| computes(columns)),
        RirNode::Filter { input, .. } => without_source(input),
        RirNode::Join { left, right, .. } => without_source(left).or_else(|| without_source(right)),
        RirNode::ChainJoin {
            fallback,
            output_columns,
            ..
        }
        | RirNode::MultiWayJoin {
            fallback,
            output_columns,
            ..
        } => without_source(fallback).or_else(|| computes(output_columns)),
        // Any other body is refused where it is flattened.
        _ => None,
    }
}
