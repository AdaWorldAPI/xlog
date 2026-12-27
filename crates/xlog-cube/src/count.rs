//! `count` in a rule head, and rules that hand such a head on.
//!
//! XLOG's `count(V)` is the number of rows its group has before anything is
//! projected away: one per binding of all the body's variables, whether the
//! head or the count names them or not. The cube counts exactly that
//! (`Cube::body_group_counts_into`, `Cube::body_group_pair_counts`), without
//! visiting the bindings.
//!
//! So a derived relation in a counted body is always read by its rows: put in
//! as its rules' bodies, their variables would be counted too.
//!
//! A count is a number, not an id of the cube. A relation holding one keeps
//! it at the result ([`Store::values`]); a rule may copy or select its rows,
//! and any other rule reading it is refused by name.

use xlog_core::AggOp;
use xlog_ir::{ProjectExpr, RirNode};

use crate::lanes::Lane;
use crate::{ground, negation, Conjuncts, CubeExecutor, Label, Recipe, Refusal, Rows, Store, TILE};
use lance_graph_xlog::cube::CubeRefusal;

/// A counting rule body, read.
pub(crate) struct Counted {
    /// The body to count, its constant group column (XLOG's spelling of no
    /// key) removed.
    pub(crate) body: RirNode,
    /// The body's columns that are the group's keys.
    keys: Vec<usize>,
    /// Per head column, the key it is; `None` for a count.
    head: Vec<Option<usize>>,
}

/// `n` as a counting body. `None` when it has no aggregate at all.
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
    if let Some((_, op)) = aggs.iter().find(|(_, op)| *op != AggOp::Count) {
        return Err(Refusal::Aggregate(*op));
    }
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
    let (body, keys, made_up) = match marked {
        Some(body) => (body, Vec::new(), true),
        None => (input.clone(), key_cols.to_vec(), false),
    };
    let body = plain(body);
    let head = columns
        .iter()
        .map(|c| match c {
            ProjectExpr::Column(i) if *i >= key_cols.len() && *i < key_cols.len() + aggs.len() => {
                Ok(None)
            }
            ProjectExpr::Column(i) if *i < key_cols.len() && !made_up => Ok(Some(*i)),
            _ => Err(Refusal::OutputColumn),
        })
        .collect::<Result<_, _>>()?;
    Ok(Counted { body, keys, head })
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
    /// Which head columns hold a count.
    pub(crate) fn values(&self) -> Vec<bool> {
        self.head.iter().map(Option::is_none).collect()
    }

    /// The head row of one group.
    fn row(&self, keys: &[u32], count: u64) -> Result<Vec<u32>, Refusal> {
        let count = u32::try_from(count).map_err(|_| Refusal::CountRange(count))?;
        let at = |c: &Option<usize>| c.map_or(count, |k| keys[k]);
        Ok(self.head.iter().map(at).collect())
    }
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
    /// The heads of an SCC some rule of which counts, or reads the value
    /// relation `read`. The head's value columns are recorded when every rule
    /// ran.
    pub(crate) fn value_scc(
        &self,
        store: &mut Store,
        current: &Lane<Label, u32>,
        rules: &[(Label, &RirNode)],
        produced: &Lane<Label, Rows>,
        read: Option<Label>,
    ) -> Result<Lane<Label, Rows>, Refusal> {
        let resolve = |l: Label, _: usize| crate::lookup(current, l);
        let mut heads: Lane<Label, Rows> = Lane::default();
        let mut values: Lane<Label, Vec<bool>> = Lane::default();
        for &(head, body) in rules {
            let (rows, columns) = if let Some(l) = read {
                self.copy_values(store, produced, body, Refusal::ReadsValue(l))?
            } else if let Some(c) = counted(body) {
                let c = c?;
                (self.count_rule(store, &resolve, &c)?, c.values())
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
        produced: &Lane<Label, Rows>,
        body: &RirNode,
        refused: Refusal,
    ) -> Result<(Rows, Vec<bool>), Refusal> {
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

    /// The rows of a counting rule: one per group with a binding.
    pub(crate) fn count_rule(
        &self,
        store: &Store,
        resolve: &crate::Resolve<'_>,
        c: &Counted,
    ) -> Result<Rows, Refusal> {
        let mut kept = None;
        c.body.visit_referenced_relations(&mut |rel| {
            let l = self.label(rel).ok();
            kept = kept.or(l.filter(|&l| store.deferred.has(l)));
        });
        if let Some(l) = kept {
            return Err(Refusal::Deferred(l, "read by a count".to_string()));
        }
        // No substitution, so one recipe.
        let rs = self.recipes(store, resolve, &c.body)?;
        let [r] = &rs[..] else {
            return Err(Refusal::Body("GroupBy"));
        };
        let keys = c
            .keys
            .iter()
            .map(|&k| r.head.get(k).copied().ok_or(Refusal::OutputColumn))
            .collect::<Result<Vec<u8>, _>>()?;
        let mut vars = keys.clone();
        vars.sort_unstable();
        vars.dedup();
        let map = store
            .table
            .map(&store.table.seal(), TILE)
            .map_err(|e| Refusal::Cube(CubeRefusal::Map(e)))?;
        let id = |p: usize| map.globals()[p] as u32;
        // A group's ids by key, from its positions by variable.
        let row = |at: &[usize], count: u64| {
            let ids: Vec<u32> = keys
                .iter()
                .map(|v| id(at[vars.iter().position(|x| x == v).expect("a key")]))
                .collect();
            c.row(&ids, count)
        };
        if let Some(set) = r.only_set() {
            let mask = store.cube.set_mask(&store.table, &set);
            let mask = mask.map_err(Refusal::Cube)?;
            let total: u64 = mask.iter().map(|w| u64::from(w.count_ones())).sum();
            if vars.is_empty() {
                return (total > 0).then(|| row(&[], total)).into_iter().collect();
            }
            return (0..map.globals().len())
                .filter(|p| mask[p / 64] >> (p % 64) & 1 == 1)
                .map(|p| row(&[p], 1))
                .collect();
        }
        match vars[..] {
            [] => {
                let any = r.atoms.first().ok_or(Refusal::Body("GroupBy"))?.vars[0];
                let groups = Self::groups(store, r, any)?;
                let total = groups
                    .iter()
                    .try_fold(0u64, |a, &g| a.checked_add(g))
                    .ok_or(Refusal::CountRange(u64::MAX))?;
                (total > 0).then(|| row(&[], total)).into_iter().collect()
            }
            [v] => Self::groups(store, r, v)?
                .into_iter()
                .enumerate()
                .filter(|&(_, n)| n > 0)
                .map(|(p, n)| row(&[p], n))
                .collect(),
            [u, v] => {
                let mut out = Ok(Rows::new());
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
                            if let Ok(rows) = &mut out {
                                match row(&[x, y], n) {
                                    Ok(r) => _ = rows.insert(r),
                                    Err(e) => out = Err(e),
                                }
                            }
                        },
                    )
                    .map_err(Refusal::CubeBody)?;
                out
            }
            _ => Err(Refusal::GroupKeys(vars.len())),
        }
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
