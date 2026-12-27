//! Rules that compute (`Z is X + Y`).
//!
//! XLOG puts a computed column on top of the body that binds its operands, so
//! such a rule is a body as any other under a chain of projections and
//! filters. The body runs on the cube and keeps the columns the chain reads;
//! the chain then runs once per distinct row of those columns, on the values
//! the ids stand for (`xlog_logic::evaluate_plan_expression`, which defines
//! overflow, division by zero and casts).
//!
//! A negated atom stands above the computed columns too. One over the body's
//! own columns is moved into the body; one over a computed column is a step,
//! which drops the rows whose value is in the negated set.
//!
//! A computed value is a value like any other. One the map does not hold is
//! appended to it, which renumbers nothing, and the cube adopts the longer
//! map (`Cube::rebase`). So a later rule joins, compares and negates it, and
//! a recursion that computes ends when a round computes nothing new. A plan
//! whose values outgrow the map is refused.

use std::borrow::Cow;

use xlog_core::{ScalarType, XlogError};
use xlog_ir::{Expr, JoinType, ProjectExpr, RirNode};
use xlog_logic::{evaluate_plan_expression, ArithmeticValue};

use crate::{negation, CubeExecutor, Refusal, Resolve, Store};

/// One step above the body.
#[derive(Clone, Copy)]
enum Layer<'p> {
    Project(&'p [ProjectExpr]),
    Filter(&'p Expr),
    /// The column is no value of this one-column body.
    Absent(&'p RirNode, usize),
}

/// A body under the steps that compute on its rows, the lowest first.
pub(crate) struct Computed<'p> {
    pub(crate) body: Cow<'p, RirNode>,
    layers: Vec<Layer<'p>>,
}

/// One column of a row while the steps run.
#[derive(Clone)]
enum Cell {
    Id(u32, Option<ScalarType>),
    Value(ArithmeticValue),
}

/// A rule that computes, taken apart; `None` for one that does not. A negated
/// atom over two columns, one of them computed, is refused.
pub(crate) fn computed(rule: &RirNode) -> Option<Result<Computed<'_>, Refusal>> {
    let computes = |c: &ProjectExpr| matches!(c, ProjectExpr::Computed(..));
    let mut chain: Vec<(Layer<'_>, &[usize], &RirNode)> = Vec::new();
    let mut lowest = 0;
    let mut node = rule;
    loop {
        // A promoted join that computes: the projection it was made from.
        if let RirNode::ChainJoin {
            fallback,
            output_columns,
            ..
        }
        | RirNode::MultiWayJoin {
            fallback,
            output_columns,
            ..
        } = node
        {
            if output_columns.iter().any(computes) {
                node = fallback;
                continue;
            }
        }
        let (layer, keys, below): (_, &[usize], _) = match node {
            RirNode::Project { input, columns } => (Layer::Project(columns), &[], input.as_ref()),
            RirNode::Filter { input, predicate } => (Layer::Filter(predicate), &[], input.as_ref()),
            _ => match negation::negation(node) {
                Some((body, negated, keys)) => (Layer::Absent(negated, 0), keys, body),
                None => break,
            },
        };
        chain.push((layer, keys, below));
        if matches!(layer, Layer::Project(columns) if columns.iter().any(computes)) {
            lowest = chain.len();
        }
        node = below;
    }
    chain.truncate(lowest);
    let mut body = Cow::Borrowed(chain.last()?.2);
    let mut layers = Vec::new();
    for (layer, keys, _) in chain.into_iter().rev() {
        let Layer::Absent(negated, _) = layer else {
            layers.push(layer);
            continue;
        };
        let own = keys
            .iter()
            .map(|&k| below(&layers, k))
            .collect::<Option<_>>();
        match (own, keys) {
            (Some(own), _) => body = Cow::Owned(without(body.into_owned(), negated, own)),
            (None, &[k]) => layers.push(Layer::Absent(negated, k)),
            (None, _) => return Some(Err(Refusal::NegatedComputed)),
        }
    }
    Some(Ok(Computed { body, layers }))
}

/// The body's column that `column` is after `layers`, unless it is computed.
fn below(layers: &[Layer<'_>], column: usize) -> Option<usize> {
    layers
        .iter()
        .rev()
        .try_fold(column, |c, layer| match layer {
            Layer::Project(columns) => match columns.get(c)? {
                ProjectExpr::Column(c) => Some(*c),
                ProjectExpr::Computed(..) => None,
            },
            Layer::Filter(_) | Layer::Absent(..) => Some(c),
        })
}

/// `body, not negated(columns)`, in the shape [`negation::negation`] reads.
fn without(body: RirNode, negated: &RirNode, columns: Vec<usize>) -> RirNode {
    let own = columns.iter().map(|&c| ProjectExpr::Column(c)).collect();
    RirNode::Join {
        right: Box::new(RirNode::Diff {
            left: Box::new(RirNode::Project {
                input: Box::new(body.clone()),
                columns: own,
            }),
            right: Box::new(negated.clone()),
        }),
        left: Box::new(body),
        right_keys: (0..columns.len()).collect(),
        left_keys: columns,
        join_type: JoinType::Semi,
    }
}

/// The body a rule runs on the cube: the rule itself, unless it computes.
pub(crate) fn body(rule: &RirNode) -> Cow<'_, RirNode> {
    match computed(rule) {
        Some(Ok(c)) => c.body,
        _ => Cow::Borrowed(rule),
    }
}

/// Mark the columns `e` reads.
fn reads(e: &Expr, read: &mut [bool]) -> Result<(), Refusal> {
    let mut pending = vec![e];
    while let Some(e) = pending.pop() {
        match e {
            Expr::Column(c) => *read.get_mut(*c).ok_or(Refusal::OutputColumn)? = true,
            Expr::Const(_) => {}
            Expr::Compare { left, right, .. }
            | Expr::Add(left, right)
            | Expr::Sub(left, right)
            | Expr::Mul(left, right)
            | Expr::Div(left, right)
            | Expr::Mod(left, right)
            | Expr::Min(left, right)
            | Expr::Max(left, right)
            | Expr::Pow(left, right) => pending.extend([left.as_ref(), right.as_ref()]),
            Expr::And(items) | Expr::Or(items) => pending.extend(items),
            Expr::Not(inner) | Expr::Abs(inner) | Expr::Cast(inner, _) => pending.push(inner),
            Expr::Conditional {
                condition,
                then_expr,
                else_expr,
            } => pending.extend([condition.as_ref(), then_expr.as_ref(), else_expr.as_ref()]),
        }
    }
    Ok(())
}

impl Computed<'_> {
    /// Which columns of the body, `width` wide, the steps read.
    fn reads(&self, width: usize) -> Result<Vec<bool>, Refusal> {
        // From the top: a column is read when a step above reads it.
        let mut widths = vec![width];
        for layer in &self.layers {
            let below = widths[widths.len() - 1];
            widths.push(match layer {
                Layer::Project(columns) => columns.len(),
                Layer::Filter(_) | Layer::Absent(..) => below,
            });
        }
        let mut read = vec![true; widths[widths.len() - 1]];
        for (layer, &below) in self.layers.iter().zip(&widths).rev() {
            match layer {
                Layer::Filter(p) => reads(p, &mut read)?,
                Layer::Absent(_, c) => *read.get_mut(*c).ok_or(Refusal::OutputColumn)? = true,
                Layer::Project(columns) => {
                    let mut under = vec![false; below];
                    // A computed column runs whether it is read or not.
                    for (c, &read) in columns.iter().zip(&read) {
                        match c {
                            ProjectExpr::Column(_) if !read => {}
                            ProjectExpr::Column(c) => {
                                *under.get_mut(*c).ok_or(Refusal::OutputColumn)? = true;
                            }
                            ProjectExpr::Computed(e, _) => reads(e, &mut under)?,
                        }
                    }
                    read = under;
                }
            }
        }
        Ok(read)
    }
}

impl CubeExecutor {
    /// The type of each column of a body, where its relations are declared.
    pub(crate) fn column_types(&self, store: &Store, n: &RirNode) -> Vec<Option<ScalarType>> {
        let project = |types: Vec<Option<ScalarType>>, columns: &[ProjectExpr]| {
            let of = |c: &ProjectExpr| match c {
                ProjectExpr::Column(c) => types.get(*c).copied().flatten(),
                ProjectExpr::Computed(_, t) => Some(*t),
            };
            columns.iter().map(of).collect()
        };
        if let Some((body, ..)) = negation::negation(n) {
            return self.column_types(store, body);
        }
        match n {
            RirNode::Scan { rel } => {
                let width = store.arity.get(*rel).copied().unwrap_or(0);
                let declared = self.registered.get(*rel).and_then(|n| self.types_of(n));
                let of = |c| declared.and_then(|t| t.get(c)).copied();
                (0..width).map(of).collect()
            }
            RirNode::Filter { input, .. } => self.column_types(store, input),
            RirNode::Project { input, columns } => {
                project(self.column_types(store, input), columns)
            }
            RirNode::Join {
                left,
                join_type: JoinType::Semi | JoinType::Anti,
                ..
            } => self.column_types(store, left),
            RirNode::Join { left, right, .. } => {
                let mut types = self.column_types(store, left);
                types.extend(self.column_types(store, right));
                types
            }
            RirNode::ChainJoin {
                left,
                right,
                output_columns,
                ..
            } => {
                let mut types = self.column_types(store, left);
                types.extend(self.column_types(store, right));
                project(types, output_columns)
            }
            RirNode::MultiWayJoin { fallback, .. } => self.column_types(store, fallback),
            _ => Vec::new(),
        }
    }

    /// The rows of a rule that computes. Every id in them is in the map.
    pub(crate) fn compute(
        &self,
        store: &mut Store,
        resolve: &Resolve<'_>,
        c: &Computed<'_>,
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        // A body that keeps no column asks whether its input has a row.
        let body = match c.body.as_ref() {
            RirNode::Project { input, columns } if columns.is_empty() => input.as_ref(),
            other => other,
        };
        let types = self.column_types(store, body);
        // `Unit` (and a projection to no columns of one) has no columns and
        // one row of them: a known width of zero, not an unknown body.
        let nullary = crate::ground::width(body, &|rel| store.arity.get(rel).copied()) == Some(0);
        if types.is_empty() && !nullary {
            return Err(Refusal::ProjectOver(crate::kind(body)));
        }
        let kept = if std::ptr::eq(body, c.body.as_ref()) {
            types.len()
        } else {
            0
        };
        let read = c.reads(kept)?;
        let mut columns: Vec<usize> = (0..kept).filter(|&i| read[i]).collect();
        if columns.is_empty() && kept > 0 {
            columns.push(0);
        }
        let rows = if columns.is_empty() {
            self.rule(store, resolve, body)?
        } else {
            self.rule(store, resolve, &keep(body, &columns))?
        };
        // Per negated atom, the positions whose ids are its rows. It reads
        // complete relations: no position of the body is its own.
        let complete = |l, _| resolve(l, usize::MAX);
        let mut sets = Vec::new();
        for layer in &c.layers {
            if let Layer::Absent(negated, _) = layer {
                let mut set = [false; 256];
                for row in self.rule(store, &complete, negated)? {
                    if let Some(at) = store.position(row[0]).map_err(Refusal::Cube)? {
                        set[usize::from(at)] = true;
                    }
                }
                sets.push(set);
            }
        }
        let mut out = Vec::new();
        for row in rows {
            let mut cells = vec![Cell::Id(0, None); kept];
            for (&at, &id) in columns.iter().zip(&row).filter(|(&at, _)| at < kept) {
                cells[at] = Cell::Id(id, types[at]);
            }
            if let Some(cells) = self.run_layers(store, &c.layers, &sets, cells)? {
                let ids = cells.into_iter().map(|cell| match cell {
                    Cell::Id(id, _) => Ok(id),
                    Cell::Value(v) => store.read.id_of(&v).ok_or(Refusal::ValueRange),
                });
                out.push(ids.collect::<Result<Vec<u32>, _>>()?);
            }
        }
        store.hold(out.iter().flatten().copied())?;
        Ok(crate::distinct(out.into_iter()))
    }

    /// One row through the steps; `None` when a filter drops it.
    fn run_layers(
        &self,
        store: &mut Store,
        layers: &[Layer<'_>],
        sets: &[[bool; 256]],
        mut cells: Vec<Cell>,
    ) -> Result<Option<Vec<Cell>>, Refusal> {
        let mut sets = sets.iter();
        for layer in layers {
            if let (Layer::Absent(_, c), Some(set)) = (layer, sets.clone().next()) {
                sets.next();
                let id = match &cells[*c] {
                    Cell::Id(id, _) => *id,
                    Cell::Value(v) => store.read.id_of(v).ok_or(Refusal::ValueRange)?,
                };
                // A value the map does not hold is in no relation.
                let at = store.position(id).map_err(Refusal::Cube)?;
                if at.is_some_and(|at| set[usize::from(at)]) {
                    return Ok(None);
                }
                continue;
            }
            let mut refused = None;
            // The value of a column; a refusal is kept beside the
            // evaluator's own error.
            let mut value = |c: usize| {
                let v = match &cells[c] {
                    Cell::Value(v) => Ok(v.clone()),
                    Cell::Id(_, None) => Err(Refusal::ColumnTypes),
                    Cell::Id(id, Some(t)) => self
                        .typed(*t)
                        .and_then(|()| store.read.read(*id, *t).ok_or(Refusal::ValueRange)),
                };
                v.map_err(|e| {
                    refused = Some(e);
                    XlogError::Compilation("a column has no value".to_string())
                })
            };
            let mut kept = true;
            let mut next = None;
            let done = match layer {
                Layer::Filter(p) => evaluate_plan_expression(p, &mut value)
                    .map(|v| kept = v == ArithmeticValue::Bool(true)),
                Layer::Project(columns) => columns
                    .iter()
                    .map(|c| match c {
                        ProjectExpr::Column(c) => Ok(cells[*c].clone()),
                        ProjectExpr::Computed(e, t) => {
                            let v = evaluate_plan_expression(e, &mut value)?;
                            if v.scalar_type() != Some(*t) {
                                let why = format!("the expression is no {t:?}");
                                return Err(XlogError::Compilation(why));
                            }
                            Ok(Cell::Value(v))
                        }
                    })
                    .collect::<Result<_, _>>()
                    .map(|row| next = Some(row)),
                // Taken above.
                Layer::Absent(..) => Ok(()),
            };
            if let Some(refused) = refused {
                return Err(refused);
            }
            done.map_err(|e| Refusal::Evaluation(e.to_string()))?;
            if !kept {
                return Ok(None);
            }
            cells = next.unwrap_or(cells);
        }
        Ok(Some(cells))
    }
}

/// `body` keeping `columns`.
fn keep(body: &RirNode, columns: &[usize]) -> RirNode {
    // One projection, not two: a body that is one already keeps fewer.
    if let RirNode::Project {
        input,
        columns: own,
    } = body
    {
        return RirNode::Project {
            input: input.clone(),
            columns: columns.iter().map(|&c| own[c].clone()).collect(),
        };
    }
    RirNode::Project {
        input: Box::new(body.clone()),
        columns: columns.iter().map(|&c| ProjectExpr::Column(c)).collect(),
    }
}
