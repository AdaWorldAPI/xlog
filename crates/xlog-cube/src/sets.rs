//! One-column heads on the cube.
//!
//! A one-column relation is a stored set in the cube
//! (`lance_graph_xlog::cube::Cube::add_set`), and a one-column head is a
//! `SetExpr` over stored sets, never stored itself. Two shapes are routed
//! here; every other SCC takes the existing paths unchanged.
//!
//! - **Set**: a non-recursive SCC whose rules all have a one-column head and
//!   a body of one-column set atoms on the head's variable:
//!   `h(X) :- a(X), b(X).` → `a ∧ b`, rules or'ed.
//! - **Reach**: a recursive SCC with one one-column member `h`, base rules
//!   of the Set shape, and exactly one step rule along a binary relation `e`
//!   in the cube, with set filters `f` on the head's variable:
//!   - forward, `h(Y) :- h(X), e(X, Y), f1(Y), …`;
//!   - backward, `h(X) :- e(X, Y), h(Y), f1(X), …`, read from the
//!     backward rows of the same relation.
//!
//!   The answer is `Reach { e, dir, seed: or(base), target: and(f) }`. With
//!   no filter the target is the column a step lands in (column 1 forwards,
//!   column 0 backwards), which every step lands in anyway.
//!
//! A non-recursive SCC whose rules do not have the Set shape is also routed
//! when every rule body is a **one-column set term**: a one-column
//! scan, a column of a binary relation in the cube (`h(X) :- r(_, X).` is
//! `Project(Scan r, [1])`, a `SetExpr::Column`), a `Diff` of two terms (XLOG's
//! lowering of `not`), or a semi-join of two terms on column 0. So
//! `no_in(X) :- node(X), not has_in(X).` is `node ∧ ¬col(edge, 1)` in one
//! terminal. Binary differences (`keep(X, Y) :- pair(X, Y), not
//! blocked(X, Y).`) are not one-column terms and keep the existing paths. A
//! head with one rule outside these shapes takes them too; each of its rules
//! that is a set term is still read as one, and the finished head is stored
//! as a cube set for later rules.
//!
//! A head read later is composed from its expression, so `rollback(X) :-
//! replay(X), blocked(X).` evaluates `Reach(..) ∧ blocked` inside one
//! terminal. The rows a head reports are downloaded from
//! `Cube::set_mask`, which is an answer, never an input.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use lance_graph_xlog::cube::{ReachDir, SetExpr};
use xlog_core::RelId;
use xlog_ir::{JoinType, ProjectExpr, RirNode};

use super::{CubeExecutor, Label, Scc, Store};

/// Which routed path an SCC took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Set,
    Reach,
}

impl Route {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Route::Set => "set",
            Route::Reach => "reach",
        }
    }
}

/// A conjunctive body: each atom's relation and the variable class of each
/// of its columns, and the head's classes.
struct Conj {
    atoms: Vec<(RelId, Vec<usize>)>,
    head: Vec<usize>,
}

/// The conjunctive form of a body, read from its fallback where it has one.
/// `None` for anything that is not scans joined by inner equi-joins under a
/// column projection (filters, constants, negation, aggregates).
fn conj(body: &RirNode, arity: &dyn Fn(RelId) -> Option<usize>) -> Option<Conj> {
    let node = match body {
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            fallback.as_ref()
        }
        other => other,
    };
    let (input, columns): (&RirNode, Option<&[ProjectExpr]>) = match node {
        RirNode::Project { input, columns } => (input.as_ref(), Some(columns.as_slice())),
        RirNode::Scan { .. } => (node, None),
        _ => return None,
    };
    fn walk(
        n: &RirNode,
        arity: &dyn Fn(RelId) -> Option<usize>,
        atoms: &mut Vec<(RelId, usize, usize)>,
        eqs: &mut Vec<(usize, usize)>,
        offset: usize,
    ) -> Option<usize> {
        match n {
            RirNode::Scan { rel } => {
                let a = arity(*rel)?;
                atoms.push((*rel, offset, a));
                Some(a)
            }
            RirNode::Join {
                left,
                right,
                left_keys,
                right_keys,
                join_type: JoinType::Inner,
            } => {
                let wl = walk(left, arity, atoms, eqs, offset)?;
                let wr = walk(right, arity, atoms, eqs, offset + wl)?;
                for (&l, &r) in left_keys.iter().zip(right_keys) {
                    if l >= wl || r >= wr {
                        return None;
                    }
                    eqs.push((offset + l, offset + wl + r));
                }
                Some(wl + wr)
            }
            _ => None,
        }
    }
    let mut raw = Vec::new();
    let mut eqs = Vec::new();
    let width = walk(input, arity, &mut raw, &mut eqs, 0)?;
    let mut parent: Vec<usize> = (0..width).collect();
    fn root(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for (a, b) in eqs {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra] = rb;
    }
    let class: Vec<usize> = (0..width).map(|c| root(&mut parent, c)).collect();
    let head = match columns {
        Some(cols) => cols
            .iter()
            .map(|c| match c {
                ProjectExpr::Column(i) if *i < width => Some(class[*i]),
                _ => None,
            })
            .collect::<Option<Vec<_>>>()?,
        None => class.clone(),
    };
    Some(Conj {
        atoms: raw
            .into_iter()
            .map(|(rel, off, a)| (rel, class[off..off + a].to_vec()))
            .collect(),
        head,
    })
}

/// The set expression of a body whose result has exactly one column, or
/// `None`. Leaves: a one-column relation with an expression (a stored set or
/// a routed head), or column `c` of a binary relation the cube holds.
/// Members of the SCC are never read: their expressions are not built yet.
fn set_term(
    node: &RirNode,
    labels: &HashMap<RelId, Label>,
    exprs: &HashMap<Label, SetExpr>,
    current: &HashMap<Label, u32>,
    members: &[Label],
    arity: &dyn Fn(RelId) -> Option<usize>,
) -> Option<SetExpr> {
    let leaf = |rel: &RelId| -> Option<Label> {
        let l = *labels.get(rel)?;
        (!members.contains(&l)).then_some(l)
    };
    let go = |n: &RirNode| set_term(n, labels, exprs, current, members, arity);
    match node {
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            go(fallback.as_ref())
        }
        RirNode::Scan { rel } if arity(*rel)? == 1 => exprs.get(&leaf(rel)?).cloned(),
        RirNode::Project { input, columns } => {
            let [ProjectExpr::Column(c)] = columns.as_slice() else {
                return None;
            };
            match input.as_ref() {
                RirNode::Scan { rel } if arity(*rel)? == 2 && *c < 2 => {
                    let id = *current.get(&leaf(rel)?)?;
                    Some(SetExpr::column(id, *c as u8))
                }
                other if *c == 0 => go(other),
                _ => None,
            }
        }
        RirNode::Diff { left, right } => Some(SetExpr::and_not(go(left)?, go(right)?)),
        RirNode::Join {
            left,
            right,
            left_keys,
            right_keys,
            join_type: JoinType::Semi,
        } if left_keys.as_slice() == [0] && right_keys.as_slice() == [0] => {
            Some(SetExpr::and(go(left)?, go(right)?))
        }
        _ => None,
    }
}

fn or_all(mut es: Vec<SetExpr>) -> Option<SetExpr> {
    let first = es.pop()?;
    Some(es.into_iter().fold(first, |acc, e| SetExpr::or(e, acc)))
}

fn and_all(mut es: Vec<SetExpr>) -> Option<SetExpr> {
    let first = es.pop()?;
    Some(es.into_iter().fold(first, |acc, e| SetExpr::and(e, acc)))
}

impl CubeExecutor {
    /// A Set-shape body: every atom a one-column set on the head's variable,
    /// none of them a member of the SCC. Its expression is their `and`.
    fn set_body(
        &self,
        c: &Conj,
        exprs: &HashMap<Label, SetExpr>,
        members: &[Label],
        arity: &dyn Fn(RelId) -> Option<usize>,
    ) -> Option<SetExpr> {
        let [v] = c.head.as_slice() else {
            return None;
        };
        let mut parts = Vec::with_capacity(c.atoms.len());
        for (rel, cols) in &c.atoms {
            let l = *self.labels.get(rel)?;
            if arity(*rel)? != 1 || cols[0] != *v || members.contains(&l) {
                return None;
            }
            parts.push(exprs.get(&l)?.clone());
        }
        and_all(parts)
    }

    /// The set expression of one non-recursive body: the Set shape or a
    /// one-column set term.
    fn body_set(
        &self,
        body: &RirNode,
        exprs: &HashMap<Label, SetExpr>,
        current: &HashMap<Label, u32>,
        members: &[Label],
        arity: &dyn Fn(RelId) -> Option<usize>,
    ) -> Option<SetExpr> {
        conj(body, arity)
            .and_then(|c| self.set_body(&c, exprs, members, arity))
            .or_else(|| set_term(body, &self.labels, exprs, current, members, arity))
    }

    /// [`Self::body_set`] for a body met outside the routed shapes: one rule
    /// of a head whose other rules are no set terms, or a body asked only
    /// for existence.
    pub(crate) fn rule_set(
        &self,
        store: &Store,
        current: &HashMap<Label, u32>,
        members: &BTreeSet<Label>,
        body: &RirNode,
    ) -> Option<SetExpr> {
        let members: Vec<Label> = members.iter().copied().collect();
        let arity = |rel: RelId| store.arity.get(&rel).copied();
        let live = store.live(current);
        self.body_set(body, &store.exprs, &live, &members, &arity)
    }

    /// The route and the head expressions for `scc`, or `None` when the SCC
    /// is not one of the two shapes and takes the existing paths.
    pub(crate) fn route(
        &self,
        scc: &Scc<'_>,
        exprs: &HashMap<Label, SetExpr>,
        current: &HashMap<Label, u32>,
        arity: &dyn Fn(RelId) -> Option<usize>,
    ) -> Option<(Route, BTreeMap<Label, SetExpr>)> {
        let members: Vec<Label> = scc.members.iter().copied().collect();
        // Facts a host stored for a head are part of its answer.
        let put = |h: Label| exprs.get(&h).cloned();
        if !scc.recursive {
            let mut per_head: BTreeMap<Label, Vec<SetExpr>> = BTreeMap::new();
            for (head, body) in &scc.rules {
                let e = self.body_set(body, exprs, current, &members, arity)?;
                per_head.entry(*head).or_default().push(e);
            }
            let out = per_head
                .into_iter()
                .map(|(h, mut es)| {
                    es.extend(put(h));
                    Some((h, or_all(es)?))
                })
                .collect::<Option<BTreeMap<_, _>>>()?;
            return Some((Route::Set, out));
        }
        let [h] = members.as_slice() else {
            return None;
        };
        let mut base = Vec::new();
        let mut step: Option<(u32, ReachDir, Vec<SetExpr>)> = None;
        for (head, body) in &scc.rules {
            if head != h {
                return None;
            }
            let c = conj(body, arity)?;
            let reads_h = c
                .atoms
                .iter()
                .any(|(rel, _)| self.labels.get(rel) == Some(h));
            if !reads_h {
                base.push(self.set_body(&c, exprs, &members, arity)?);
                continue;
            }
            if step.is_some() {
                return None;
            }
            let [y] = c.head.as_slice() else {
                return None;
            };
            let (mut x, mut edge, mut filters) = (None, None, Vec::new());
            for (rel, cols) in &c.atoms {
                let l = *self.labels.get(rel)?;
                match (l == *h, cols.as_slice()) {
                    (true, [v]) if x.is_none() => x = Some(*v),
                    (false, [a, b]) if edge.is_none() && !exprs.contains_key(&l) => {
                        edge = Some((l, *a, *b));
                    }
                    (false, [v]) if v == y => filters.push(exprs.get(&l)?.clone()),
                    _ => return None,
                }
            }
            let (x, (e, a, b)) = (x?, edge?);
            if x == *y {
                return None;
            }
            let dir = if a == x && b == *y {
                ReachDir::Forward
            } else if a == *y && b == x {
                ReachDir::Backward
            } else {
                return None;
            };
            step = Some((*current.get(&e)?, dir, filters));
        }
        let (rel, dir, filters) = step?;
        let landing = match dir {
            ReachDir::Forward => 1,
            ReachDir::Backward => 0,
        };
        let target = and_all(filters).unwrap_or_else(|| SetExpr::column(rel, landing));
        base.extend(put(*h));
        let seed = or_all(base)?;
        let mut out = BTreeMap::new();
        out.insert(*h, SetExpr::reach_dir(rel, dir, seed, target));
        Some((Route::Reach, out))
    }
}
