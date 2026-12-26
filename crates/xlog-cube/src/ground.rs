//! Atoms with no free variable, and heads with no column.
//!
//! A zero-column relation is one truth bit: it holds or it does not. XLOG
//! compiles it to a scan of width 0. A positive one joins on no keys. A
//! negated ground atom (`not rain()`, `not e(1, 2)`) becomes an anti-join of
//! the body with the atom, both carrying one made-up constant column. Two
//! atoms that share no variable may be joined on such a column too.
//!
//! Every relation such an atom reads belongs to an earlier component, so its
//! truth is known before the rule runs. This module evaluates it there and
//! rewrites the body without it: the atom either changes nothing or the body
//! derives nothing. The paths after this one see an ordinary body, and no
//! made-up column ever reaches the cube.
//!
//! A zero-column head is the existence of its bodies' answers
//! ([`CubeExecutor::holds`]), read from presence, not from rows.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap};

use xlog_core::RelId;
use xlog_ir::{CompareOp, ConstValue, Expr, JoinType, ProjectExpr, RirNode};

use crate::{eq_const, CubeExecutor, Label, Refusal, Scc, Store};

/// What is left of an SCC once its ground atoms are evaluated.
pub(crate) enum Grounded<'p> {
    /// The rules still to run. A rule whose body derives nothing is gone.
    Rules(Vec<(Label, Cow<'p, RirNode>)>),
    /// The one head has no column: whether some rule derives it.
    Truth(Label, bool),
}

/// The width of a body's result, where it is known without running it.
pub(crate) fn width(n: &RirNode, arity: &dyn Fn(RelId) -> Option<usize>) -> Option<usize> {
    match n {
        RirNode::Unit => Some(0),
        RirNode::Scan { rel } => arity(*rel),
        RirNode::Filter { input, .. } => width(input, arity),
        RirNode::Project { columns, .. } => Some(columns.len()),
        RirNode::Join {
            left,
            right,
            join_type: JoinType::Inner,
            ..
        } => Some(width(left, arity)? + width(right, arity)?),
        RirNode::Join {
            left,
            join_type: JoinType::Semi | JoinType::Anti,
            ..
        }
        | RirNode::Diff { left, .. } => width(left, arity),
        RirNode::ChainJoin { output_columns, .. }
        | RirNode::MultiWayJoin { output_columns, .. } => Some(output_columns.len()),
        _ => None,
    }
}

/// `input` under `columns` where the last column is a constant and the ones
/// before it are plain columns: `(input, plain columns, constant)`.
fn marked(n: &RirNode) -> Option<(&RirNode, &[ProjectExpr], &ConstValue)> {
    let RirNode::Project { input, columns } = n else {
        return None;
    };
    let (last, plain) = columns.split_last()?;
    let ProjectExpr::Computed(Expr::Const(c), _) = last else {
        return None;
    };
    plain
        .iter()
        .all(|c| matches!(c, ProjectExpr::Column(_)))
        .then_some((input.as_ref(), plain, c))
}

/// The anti-join a negated ground atom compiles to: the body, the plain
/// columns it keeps, and the atom.
fn negated_ground(n: &RirNode) -> Option<(&RirNode, &[ProjectExpr], &RirNode)> {
    let RirNode::Join {
        left,
        right,
        left_keys,
        right_keys,
        join_type: JoinType::Anti,
    } = n
    else {
        return None;
    };
    let (body, plain, a) = marked(left)?;
    let (atom, none, b) = marked(right)?;
    (none.is_empty()
        && a == b
        && left_keys.as_slice() == [plain.len()]
        && right_keys.as_slice() == [0])
    .then_some((body, plain, atom))
}

/// The two sides of a join that share no variable. XLOG writes it with no
/// keys, or with one made-up constant column on each side as the key.
fn product(n: &RirNode) -> Option<(&RirNode, &RirNode)> {
    let RirNode::Join {
        left,
        right,
        left_keys,
        right_keys,
        join_type: JoinType::Inner,
    } = n
    else {
        return None;
    };
    if left_keys.is_empty() {
        return Some((left, right));
    }
    let (l, lp, a) = marked(left)?;
    let (r, rp, b) = marked(right)?;
    (a == b && left_keys.as_slice() == [lp.len()] && right_keys.as_slice() == [rp.len()])
        .then_some((l, r))
}

/// Whether a body has an atom this module evaluates.
fn has_ground_atom(n: &RirNode, arity: &dyn Fn(RelId) -> Option<usize>) -> bool {
    let mut nullary = false;
    n.visit_referenced_relations(&mut |rel| nullary |= arity(rel) == Some(0));
    fn negated(n: &RirNode) -> bool {
        negated_ground(n).is_some()
            || match n {
                RirNode::Filter { input, .. }
                | RirNode::Project { input, .. }
                | RirNode::GroupBy { input, .. } => negated(input),
                RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
                    negated(left) || negated(right)
                }
                _ => false,
            }
    }
    nullary || negated(n)
}

/// `columns` of a projection that keeps `inner` of its own input, as columns
/// of that input.
fn compose(columns: &[ProjectExpr], inner: &[ProjectExpr]) -> Option<Vec<ProjectExpr>> {
    columns
        .iter()
        .map(|c| match c {
            ProjectExpr::Column(i) => inner.get(*i).cloned(),
            _ => None,
        })
        .collect()
}

/// `node` under `columns`, with a projection of a projection made one.
pub(crate) fn project(node: RirNode, columns: Vec<ProjectExpr>) -> RirNode {
    if let RirNode::Project {
        input,
        columns: inner,
    } = &node
    {
        if let Some(columns) = compose(&columns, inner) {
            return RirNode::Project {
                input: input.clone(),
                columns,
            };
        }
    }
    RirNode::Project {
        input: Box::new(node),
        columns,
    }
}

/// The conjuncts of a `col == const ∧ …` filter.
fn constants(p: &Expr) -> Result<Vec<(usize, u32)>, Refusal> {
    match p {
        Expr::And(items) => Ok(items
            .iter()
            .map(constants)
            .collect::<Result<Vec<_>, _>>()?
            .concat()),
        Expr::Compare {
            op: CompareOp::Eq, ..
        } => Ok(vec![eq_const(p)?]),
        _ => Err(Refusal::Filter),
    }
}

impl CubeExecutor {
    /// Evaluate the ground atoms of `scc`'s rules. Its rules read only
    /// complete relations here; a recursive SCC with a zero-column member is
    /// refused, since that member's truth is what the SCC derives.
    pub(crate) fn ground_scc<'p>(
        &self,
        store: &mut Store,
        current: &HashMap<Label, u32>,
        scc: &Scc<'p>,
    ) -> Result<Grounded<'p>, Refusal> {
        let arities = store.arity.clone();
        let arity = |rel: RelId| arities.get(&rel).copied();
        let nullary = scc.members.iter().find(|m| store.width_of(**m) == Some(0));
        if let Some(&head) = nullary {
            if scc.recursive {
                return Err(Refusal::RecursiveTruth(head));
            }
            let mut truth = store.truths.get(&head).copied().unwrap_or(false);
            for (_, body) in &scc.rules {
                // Every rule is evaluated: a rule that is refused refuses the
                // head, whatever the others say.
                truth |= self.holds(store, current, body)?;
            }
            return Ok(Grounded::Truth(head, truth));
        }
        let mut rules = Vec::with_capacity(scc.rules.len());
        for &(head, body) in &scc.rules {
            if !has_ground_atom(body, &arity) {
                rules.push((head, Cow::Borrowed(body)));
            } else if let Some(body) = self.ground(store, current, body, &arity)? {
                rules.push((head, Cow::Owned(body)));
            }
        }
        Ok(Grounded::Rules(rules))
    }

    /// `node` without its ground atoms, or `None` when one of them is false
    /// and `node` derives nothing.
    fn ground(
        &self,
        store: &mut Store,
        current: &HashMap<Label, u32>,
        node: &RirNode,
        arity: &dyn Fn(RelId) -> Option<usize>,
    ) -> Result<Option<RirNode>, Refusal> {
        if !has_ground_atom(node, arity) {
            return Ok(Some(node.clone()));
        }
        let settled = matches!(
            node,
            RirNode::Scan { .. }
                | RirNode::Project { .. }
                | RirNode::ChainJoin { .. }
                | RirNode::MultiWayJoin { .. }
        );
        if settled && width(node, arity) == Some(0) {
            return Ok(self.holds(store, current, node)?.then_some(RirNode::Unit));
        }
        if let Some((body, plain, atom)) = negated_ground(node) {
            if self.holds(store, current, atom)? {
                return Ok(None);
            }
            return Ok(self
                .ground(store, current, body, arity)?
                .map(|b| project(b, plain.to_vec())));
        }
        Ok(match node {
            RirNode::Project { input, columns } => self
                .ground(store, current, input, arity)?
                .map(|n| project(n, columns.clone())),
            RirNode::Filter { input, predicate } => {
                self.ground(store, current, input, arity)?
                    .map(|n| RirNode::Filter {
                        input: Box::new(n),
                        predicate: predicate.clone(),
                    })
            }
            RirNode::GroupBy {
                input,
                key_cols,
                aggs,
            } => self
                .ground(store, current, input, arity)?
                .map(|n| RirNode::GroupBy {
                    input: Box::new(n),
                    key_cols: key_cols.clone(),
                    aggs: aggs.clone(),
                }),
            // The fallback is the same join as a tree, where an atom of width
            // 0 has a place of its own.
            RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
                self.ground(store, current, fallback, arity)?
            }
            RirNode::Join {
                left,
                right,
                left_keys,
                right_keys,
                join_type,
            } => {
                let l = self.ground(store, current, left, arity)?;
                let r = self.ground(store, current, right, arity)?;
                match (l, r, join_type) {
                    (None, _, _) => None,
                    (Some(l), None, JoinType::Anti) => Some(l),
                    (_, None, JoinType::Inner | JoinType::Semi) => None,
                    (Some(l), Some(r), JoinType::Inner) if left_keys.is_empty() => {
                        // An atom of width 0 adds no column, so the other side's
                        // columns keep their places.
                        match (&l, &r) {
                            (RirNode::Unit, _) => Some(r),
                            (_, RirNode::Unit) => Some(l),
                            _ => Some(RirNode::Join {
                                left: Box::new(l),
                                right: Box::new(r),
                                left_keys: Vec::new(),
                                right_keys: Vec::new(),
                                join_type: JoinType::Inner,
                            }),
                        }
                    }
                    (Some(_), None, JoinType::LeftOuter) => {
                        return Err(Refusal::Body("outer Join"))
                    }
                    (Some(l), Some(r), t) => Some(RirNode::Join {
                        left: Box::new(l),
                        right: Box::new(r),
                        left_keys: left_keys.clone(),
                        right_keys: right_keys.clone(),
                        join_type: *t,
                    }),
                }
            }
            RirNode::Diff { left, right } => {
                let Some(l) = self.ground(store, current, left, arity)? else {
                    return Ok(None);
                };
                match self.ground(store, current, right, arity)? {
                    None => Some(l),
                    Some(r) => Some(RirNode::Diff {
                        left: Box::new(l),
                        right: Box::new(r),
                    }),
                }
            }
            other => return Err(Refusal::Body(crate::kind(other))),
        })
    }

    /// Whether a body has an answer. The relations it reads are complete.
    fn holds(
        &self,
        store: &mut Store,
        current: &HashMap<Label, u32>,
        node: &RirNode,
    ) -> Result<bool, Refusal> {
        let arities = store.arity.clone();
        let arity = |rel: RelId| arities.get(&rel).copied();
        match node {
            RirNode::Unit => return Ok(true),
            RirNode::Scan { rel } if arity(*rel) == Some(0) => {
                let l = self.label(*rel)?;
                return store.truths.get(&l).copied().ok_or(Refusal::NoTruth(l));
            }
            // Dropping or computing columns keeps the number of rows zero or
            // not zero.
            RirNode::Project { input, .. } => return self.holds(store, current, input),
            RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
                return self.holds(store, current, fallback)
            }
            _ => {}
        }
        if let Some((left, right)) = product(node) {
            // Both must have an answer, and both are asked: a refused side
            // refuses the body.
            return Ok(self.holds(store, current, left)? & self.holds(store, current, right)?);
        }
        if has_ground_atom(node, &arity) {
            return match self.ground(store, current, node, &arity)? {
                None => Ok(false),
                Some(n) => self.holds(store, current, &n),
            };
        }
        if let Some(e) = self.rule_set(store, current, &BTreeSet::new(), node) {
            let mask = store
                .cube
                .set_mask(&store.table, &e)
                .map_err(Refusal::Cube)?;
            return Ok(mask.iter().any(|&w| w != 0));
        }
        if let RirNode::Filter { input, predicate } = node {
            if let (RirNode::Scan { rel }, Ok(cs)) = (input.as_ref(), constants(predicate)) {
                return self.has_row(store, current, *rel, &cs);
            }
        }
        self.prepare_negated(store, current, &BTreeSet::new(), node)?;
        // A conjunctive body: its projection to the two variables of one atom
        // has a pair exactly when the body has a witness.
        let resolve = |l: Label, _: usize| crate::lookup(current, l);
        let body = RirNode::Project {
            input: Box::new(node.clone()),
            columns: Vec::new(),
        };
        for r in self.recipes(store, &resolve, &body)? {
            if Self::has_witness(store, &r)? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Whether relation `rel` has a row with these constants.
    fn has_row(
        &self,
        store: &mut Store,
        current: &HashMap<Label, u32>,
        rel: RelId,
        constants: &[(usize, u32)],
    ) -> Result<bool, Refusal> {
        let l = self.label(rel)?;
        if store.deferred.contains_key(&l) {
            return Err(Refusal::Deferred(l, "read by a ground atom".to_string()));
        }
        let Some(&(col, v)) = constants.first() else {
            return Err(Refusal::Filter);
        };
        let resolve = |l: Label, _: usize| crate::lookup(current, l);
        let first = RirNode::Filter {
            input: Box::new(RirNode::Scan { rel }),
            predicate: Expr::Compare {
                left: Box::new(Expr::Column(col)),
                op: CompareOp::Eq,
                right: Box::new(Expr::Const(ConstValue::U32(v))),
            },
        };
        let rows = self.single(store, &resolve, &first)?;
        if let Some(row) = rows.first() {
            if constants.iter().any(|&(c, _)| c >= row.len()) {
                return Err(Refusal::FilterColumn);
            }
        }
        Ok(rows
            .iter()
            .any(|row| constants.iter().all(|&(c, v)| row[c] == v)))
    }
}
