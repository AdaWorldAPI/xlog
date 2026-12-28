//! `count`, `sum`, `min`, `max` and `logsumexp` in a rule head, and rules that
//! hand such a head on.
//!
//! XLOG aggregates the rows a group has before anything is projected away:
//! one per binding of all the body's variables, whether the head names them or
//! not. A value two bindings share is therefore summed twice. The cube says
//! how many bindings hold each key and value (`Cube::body_group_pair_counts`)
//! without visiting them, and an aggregate is a fold of that.
//!
//! So a derived relation in an aggregated body is always read by its rows: put
//! in as its rules' bodies, their variables would be counted too.
//!
//! The answer is a number, not an id of the cube. A relation holding one keeps
//! it at the result ([`Store::values`]); a rule may copy or select its rows.
//! For any other reader the numbers join the map ([`Store::hold`]) and the
//! relation is read as every other.
//!
//! `sum` is exact and refused past `u32`, the largest number an id stands for.
//! `logsumexp` adds the smallest value first, so its last bits do not depend
//! on the ids: `NaN` gives `NaN`, `+inf` gives `+inf`, and `-inf` adds nothing.

use xlog_core::{AggOp, ScalarType};
use xlog_ir::{ProjectExpr, RirNode};
use xlog_logic::ArithmeticValue;

use crate::lanes::Lane;
use crate::{ground, negation, Conjuncts, CubeExecutor, Label, Recipe, Refusal, Store, TILE};
use lance_graph_xlog::cube::{CubeRefusal, Restrict, SetExpr};

/// The ids a group's bindings hold, each once, with how many hold it.
type Terms = Vec<(u32, u64)>;

/// What a head column of an aggregating rule holds.
#[derive(Clone, Copy)]
enum Out {
    /// This key of the group.
    Key(usize),
    /// This aggregate.
    Agg(usize),
}

/// An aggregating rule body, read.
pub(crate) struct Counted {
    /// The body to aggregate, its constant group column (XLOG's spelling of no
    /// key) removed.
    pub(crate) body: RirNode,
    /// The body's columns that are the group's keys.
    keys: Vec<usize>,
    /// The body's column each aggregate reads.
    aggs: Vec<(usize, AggOp)>,
    head: Vec<Out>,
}

/// `n` as an aggregating body. `None` when it has no aggregate at all.
pub(crate) fn counted(n: &RirNode) -> Option<Result<Counted, Refusal>> {
    let RirNode::Project { input, columns } = n else {
        return None;
    };
    let RirNode::GroupBy {
        input,
        key_cols,
        aggs,
    } = input.as_ref()
    else {
        return None;
    };
    Some(read(input, key_cols, aggs, columns))
}

fn read(
    input: &RirNode,
    key_cols: &[usize],
    aggs: &[(usize, AggOp)],
    columns: &[ProjectExpr],
) -> Result<Counted, Refusal> {
    // Without a key XLOG groups by a made-up constant column, the first.
    let marked = match input {
        RirNode::Project { input, columns } => match columns.split_first() {
            Some((ProjectExpr::Computed(xlog_ir::Expr::Const(_), _), rest)) if key_cols == [0] => {
                Some(ground::project(input.as_ref().clone(), rest.to_vec()))
            }
            _ => None,
        },
        _ => None,
    };
    let made_up = marked.is_some();
    let (body, keys) = match marked {
        Some(body) => (body, Vec::new()),
        None => (input.clone(), key_cols.to_vec()),
    };
    // The made-up column is gone, so what follows it moves up by one.
    let aggs = aggs
        .iter()
        .map(|&(c, op)| match c.checked_sub(usize::from(made_up)) {
            Some(c) => Ok((c, op)),
            None if op == AggOp::Count => Ok((c, op)),
            None => Err(Refusal::OutputColumn),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let body = plain(body);
    let head = columns
        .iter()
        .map(|c| match c {
            ProjectExpr::Column(i) if *i >= key_cols.len() && *i < key_cols.len() + aggs.len() => {
                Ok(Out::Agg(*i - key_cols.len()))
            }
            ProjectExpr::Column(i) if *i < key_cols.len() && !made_up => Ok(Out::Key(*i)),
            _ => Err(Refusal::OutputColumn),
        })
        .collect::<Result<_, _>>()?;
    Ok(Counted {
        body,
        keys,
        aggs,
        head,
    })
}

/// A projection over a multi-way or chain join as one over its fallback tree,
/// the form a body is flattened from.
fn plain(n: RirNode) -> RirNode {
    let RirNode::Project { input, columns } = &n else {
        return n;
    };
    match input.as_ref() {
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            ground::project(fallback.as_ref().clone(), columns.clone())
        }
        _ => n,
    }
}

impl Counted {
    /// Which head columns hold an aggregate.
    pub(crate) fn values(&self) -> Vec<bool> {
        self.head.iter().map(|c| matches!(c, Out::Agg(_))).collect()
    }
}

/// The aggregate `op` of a group's terms.
fn fold(store: &mut Store, op: AggOp, values: &[(u32, u64)]) -> Result<u32, Refusal> {
    let ids = values.iter().map(|v| v.0);
    match op {
        AggOp::Count => {
            let mut counts = values.iter().map(|v| v.1);
            let n = counts.try_fold(0u64, u64::checked_add);
            let n = n.ok_or(Refusal::CountRange(u64::MAX))?;
            u32::try_from(n).map_err(|_| Refusal::CountRange(n))
        }
        AggOp::Sum => {
            // At most 256 terms, each below 2^32 times 2^64.
            let terms = values.iter().map(|&(v, n)| u128::from(v) * u128::from(n));
            let sum = terms.sum();
            u32::try_from(sum).map_err(|_| Refusal::SumRange(sum))
        }
        AggOp::Min => ids.min().ok_or(Refusal::ValueRange),
        AggOp::Max => ids.max().ok_or(Refusal::ValueRange),
        AggOp::LogSumExp => {
            let read = |&(id, n): &(u32, u64)| match store.read.read(id, ScalarType::F64) {
                Some(ArithmeticValue::F64(v)) => Ok((v, n)),
                _ => Err(Refusal::ValueRange),
            };
            let terms = values.iter().map(read).collect::<Result<_, _>>()?;
            let v = ArithmeticValue::F64(log_sum_exp(terms));
            store.read.id_of(&v).ok_or(Refusal::ValueRange)
        }
    }
}

/// `ln(Σ n · exp(v))`.
fn log_sum_exp(mut terms: Vec<(f64, u64)>) -> f64 {
    if terms.iter().any(|t| t.0.is_nan()) {
        return f64::NAN;
    }
    terms.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let max = terms.last().map_or(f64::NEG_INFINITY, |t| t.0);
    if max.is_infinite() {
        return max;
    }
    let scaled = terms.iter().map(|&(v, n)| n as f64 * (v - max).exp());
    max + scaled.sum::<f64>().ln()
}

/// The rows a rule copies from a relation holding values: a projection of
/// plain columns over a scan, or over a selection of it.
fn copied(n: &RirNode) -> Option<(xlog_core::RelId, Conjuncts, Option<Vec<usize>>)> {
    let (inner, columns) = match n {
        RirNode::Project { input, columns } => {
            let plain = columns.iter().map(|c| match c {
                ProjectExpr::Column(i) => Some(*i),
                _ => None,
            });
            (input.as_ref(), Some(plain.collect::<Option<Vec<_>>>()?))
        }
        other => (other, None),
    };
    match inner {
        RirNode::Scan { rel } => Some((*rel, Conjuncts::default(), columns)),
        RirNode::Filter { input, predicate } => match input.as_ref() {
            RirNode::Scan { rel } => {
                let keep = Conjuncts::of(predicate).ok()?;
                keep.plain().then_some((*rel, keep, columns))
            }
            _ => None,
        },
        _ => None,
    }
}

impl CubeExecutor {
    /// The heads of an SCC some rule of which aggregates, or reads the value
    /// relation `read`. The head's value columns are recorded when every rule
    /// ran.
    pub(crate) fn value_scc(
        &self,
        store: &mut Store,
        current: &Lane<Label, u32>,
        rules: &[(Label, &RirNode)],
        produced: &Lane<Label, Vec<Vec<u32>>>,
        read: Option<Label>,
    ) -> Result<Lane<Label, Vec<Vec<u32>>>, Refusal> {
        let resolve = |l: Label, _: usize| crate::lookup(current, l);
        let mut heads: Lane<Label, Vec<Vec<u32>>> = Lane::default();
        let mut values: Lane<Label, Vec<bool>> = Lane::default();
        for &(head, body) in rules {
            let (rows, columns) = if let Some(l) = read {
                self.copy_values(store, produced, body, Refusal::ReadsValue(l))?
            } else if let Some(c) = counted(body) {
                let c = c?;
                (self.aggregate(store, &resolve, &c)?, c.values())
            } else {
                let rows = self.rule(store, &resolve, body)?;
                (rows.into_iter().collect(), Vec::new())
            };
            heads.at(head).extend(rows);
            let known = values.at(head);
            known.resize(known.len().max(columns.len()), false);
            for (known, new) in known.iter_mut().zip(columns) {
                *known |= new;
            }
        }
        for (head, columns) in values.into_iter() {
            if columns.contains(&true) {
                store.values.put(head, columns);
            }
        }
        Ok(heads)
    }

    /// The rows `body` copies from a relation holding values, and which of
    /// its columns are values.
    pub(crate) fn copy_values(
        &self,
        store: &Store,
        produced: &Lane<Label, Vec<Vec<u32>>>,
        body: &RirNode,
        refused: Refusal,
    ) -> Result<(Vec<Vec<u32>>, Vec<bool>), Refusal> {
        let Some((rel, keep, columns)) = copied(body) else {
            return Err(refused);
        };
        let l = self.label(rel)?;
        let (Some(rows), Some(values)) = (produced.get(l), store.values.get(l)) else {
            return Err(refused);
        };
        let columns = columns.unwrap_or_else(|| (0..values.len()).collect());
        let last = columns.iter().copied().chain(keep.last()).max();
        if last.is_some_and(|c| c >= values.len()) {
            return Err(Refusal::OutputColumn);
        }
        let rows = rows
            .iter()
            .filter(|r| keep.holds(r))
            .map(|r| columns.iter().map(|&c| r[c]).collect())
            .collect();
        Ok((rows, columns.iter().map(|&c| values[c]).collect()))
    }

    /// The rows of an aggregating rule: one per group with a binding.
    fn aggregate(
        &self,
        store: &mut Store,
        resolve: &crate::Resolve<'_>,
        c: &Counted,
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        let mut kept = None;
        c.body.visit_referenced_relations(&mut |rel| {
            let l = self.label(rel).ok();
            kept = kept.or(l.filter(|&l| store.deferred.has(l)));
        });
        if let Some(l) = kept {
            return Err(Refusal::Deferred(l, "read by an aggregate".to_string()));
        }
        let types = self.column_types(store, &c.body);
        for &(column, op) in &c.aggs {
            let t = types.get(column).copied().flatten();
            match (op, t) {
                (AggOp::Count, _) | (AggOp::Sum | AggOp::Min | AggOp::Max, None) => {}
                (AggOp::LogSumExp, Some(ScalarType::F64)) => self.typed(ScalarType::F64)?,
                (AggOp::LogSumExp, None) => return Err(Refusal::ColumnTypes),
                (AggOp::Sum | AggOp::Min | AggOp::Max, Some(t)) if crate::values::plain(t) => {}
                (op, Some(t)) => return Err(Refusal::Aggregate(op, t)),
            }
        }
        // No substitution, so one recipe.
        let rs = self.recipes(store, resolve, &c.body)?;
        let [r] = &rs[..] else {
            return Err(Refusal::Body("GroupBy"));
        };
        let var = |column: usize| r.head.get(column).copied().ok_or(Refusal::OutputColumn);
        let keys = c.keys.iter().map(|&k| var(k));
        let keys = keys.collect::<Result<Vec<u8>, _>>()?;
        let mut vars = keys.clone();
        vars.sort_unstable();
        vars.dedup();
        let globals = store.globals().map_err(Refusal::Cube)?;
        let globals: Vec<u32> = globals.iter().map(|&g| g as u32).collect();

        // Every aggregate meets the same groups in the same order.
        let mut groups: Vec<(Vec<usize>, Vec<u32>)> = Vec::new();
        for (nth, &(column, op)) in c.aggs.iter().enumerate() {
            let mut demand = vars.clone();
            let value = match op {
                AggOp::Count => None,
                _ => {
                    let v = var(column)?;
                    Some(demand.iter().position(|&x| x == v).unwrap_or_else(|| {
                        demand.push(v);
                        demand.len() - 1
                    }))
                }
            };
            let mut found: Vec<(Vec<usize>, Terms)> = Vec::new();
            Self::each(store, r, &demand, &mut Vec::new(), &mut |at, n| {
                let term = (value.map_or(0, |v| globals[at[v]]), n);
                let key = &at[..vars.len()];
                match found.last_mut().filter(|g| g.0 == key) {
                    Some((_, terms)) => terms.push(term),
                    None => found.push((key.to_vec(), vec![term])),
                }
            })?;
            for (at, (key, terms)) in found.into_iter().enumerate() {
                let folded = fold(store, op, &terms)?;
                if nth == 0 {
                    groups.push((key, vec![folded]));
                } else {
                    groups[at].1.push(folded);
                }
            }
        }
        let key_at = |k: usize| vars.iter().position(|&v| v == keys[k]).expect("a key");
        let row = |(key, folded): &(Vec<usize>, Vec<u32>)| {
            let cell = |c: &Out| match *c {
                Out::Key(k) => globals[key[key_at(k)]],
                Out::Agg(a) => folded[a],
            };
            c.head.iter().map(cell).collect()
        };
        Ok(groups.iter().map(row).collect())
    }

    /// The positions `vars` hold together in a binding of `r`, in order, each
    /// with how many bindings hold them; `at` precedes them. The cube answers
    /// two variables at once, so those before the last two are bound to one
    /// position at a time.
    fn each(
        store: &mut Store,
        r: &Recipe,
        vars: &[u8],
        at: &mut Vec<usize>,
        found: &mut dyn FnMut(&[usize], u64),
    ) -> Result<(), Refusal> {
        let mut one = |at: &mut Vec<usize>, p: usize, n: u64| {
            at.push(p);
            found(at, n);
            at.pop();
        };
        if let Some(set) = r.only_set() {
            let mask = store.cube.set_mask(&store.table, &set);
            let mask = mask.map_err(Refusal::Cube)?;
            let held = (0..mask.len() * 64).filter(|p| mask[p / 64] >> (p % 64) & 1 == 1);
            if vars.is_empty() {
                let total = held.count() as u64;
                if total > 0 {
                    found(at, total);
                }
            } else {
                held.for_each(|p| one(at, p, 1));
            }
            return Ok(());
        }
        match *vars {
            [] => {
                let any = r.atoms.first().ok_or(Refusal::Body("GroupBy"))?.vars[0];
                let total = Self::groups(store, r, any)?
                    .iter()
                    .try_fold(0u64, |a, &g| a.checked_add(g))
                    .ok_or(Refusal::CountRange(u64::MAX))?;
                if total > 0 {
                    found(at, total);
                }
            }
            [v] => {
                let groups = Self::groups(store, r, v)?;
                let held = groups.iter().enumerate().filter(|&(_, &n)| n > 0);
                held.for_each(|(p, &n)| one(at, p, n));
            }
            [u, v] => {
                let guards = Self::guards(store, r, &r.without)?;
                let mut scratch = Self::scratch(store, r, guards.len());
                store
                    .cube
                    .body_group_pair_counts(
                        &store.table,
                        &r.atoms,
                        &negation::operands(&guards),
                        r.k,
                        &r.distinct,
                        &r.restrict,
                        [u, v],
                        &mut scratch,
                        |x, y, n| {
                            at.push(x);
                            one(at, y, n);
                            at.pop();
                        },
                    )
                    .map_err(Refusal::CubeBody)?;
            }
            [first, ref rest @ ..] => {
                let groups = Self::groups(store, r, first)?;
                let mut bound = r.clone();
                for (p, _) in groups.iter().enumerate().filter(|&(_, &n)| n > 0) {
                    let id = store.globals().map_err(Refusal::Cube)?[p] as u32;
                    let set = store.only(id).map_err(Refusal::Cube)?;
                    bound.restrict.truncate(r.restrict.len());
                    bound.restrict.push(Restrict {
                        var: first,
                        set: SetExpr::Set(set),
                    });
                    at.push(p);
                    Self::each(store, &bound, rest, at, found)?;
                    at.pop();
                }
            }
        }
        Ok(())
    }

    fn scratch(store: &Store, r: &Recipe, guards: usize) -> lance_graph_xlog::cube::BodyScratch {
        store
            .cube
            .body_scratch(r.k, r.atoms.len(), guards, &r.restrict)
    }

    /// How many bindings of `r` have variable `v` at each position.
    fn groups(store: &Store, r: &Recipe, v: u8) -> Result<Vec<u64>, Refusal> {
        let guards = Self::guards(store, r, &r.without)?;
        let mut scratch = Self::scratch(store, r, guards.len());
        let map = store
            .table
            .map(&store.table.seal(), TILE)
            .map_err(|e| Refusal::Cube(CubeRefusal::Map(e)))?;
        let mut out = vec![0u64; map.globals().len()];
        store
            .cube
            .body_group_counts_into(
                &store.table,
                &r.atoms,
                &negation::operands(&guards),
                r.k,
                &r.distinct,
                &r.restrict,
                v,
                &mut scratch,
                &mut out,
            )
            .map_err(Refusal::CubeBody)?;
        Ok(out)
    }
}
