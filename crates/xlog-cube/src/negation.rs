//! Negated atoms inside a body.
//!
//! XLOG compiles `body, not n(X, Y)` to the body semijoined with a
//! difference: the body's own `(X, Y)` columns minus the rows of `n`. The
//! positive body is written twice; [`negation`] reads the shape back as one
//! body and one negated atom.
//!
//! The negated relation belongs to an earlier component, so it is complete,
//! and it is prepared once ([`CubeExecutor::prepare_negated`]), its wildcards
//! projected away and its constants applied:
//!
//! - one variable: a set. The body's variable is restricted to the positions
//!   outside it.
//! - two variables: a pair relation. The body's own projection to those two
//!   variables, minus the relation, is one more operand of the body; when the
//!   head asks for exactly those two variables, it is the answer.
//!
//! XLOG refuses a cycle through negation when it compiles the program; a plan
//! that holds one anyway is refused here by name.
//!
//! No complement of a pair relation is ever built, so nothing outside the
//! body's own pairs, the tile's unused positions least of all, can enter an
//! answer.

use lance_graph_xlog::cube::{Atom, PairAnswer, PresenceAtom, SetExpr};
use xlog_ir::{JoinType, ProjectExpr, RirNode};

use crate::lanes::{Labels, Lane};
use crate::{computed, flatten_body, ground, CubeExecutor, Label, Recipe, Refusal, Store};

/// A prepared negated atom, over its variables.
#[derive(Clone)]
pub(crate) enum Negated {
    /// One variable: the set it must not be in.
    Set(SetExpr),
    /// Two variables: the cube relation that must not hold them.
    Pair(u32),
}

/// Prepared negated atoms kept in preparation order.
///
/// [`key`] is a whole AST's Debug text plus its diagonal flag, not a relation
/// label: two expressions over one relation with different constants (e.g.
/// `not n(X, 5)` and `not n(X, 7)`) name different prepared sets, so a
/// relation-label `Lane` would conflate them, and interning AST strings into
/// synthetic ordinals would add a parallel indexing substrate. Entries are
/// matched by exact `(text, diagonal)` equality in a linear scan — never a
/// sorted-list key search — and allocation grows with the number of entries,
/// never with a key-derived value. Lookup returns `None` when unprepared,
/// exactly as a map miss; `insert` replaces an existing equal key.
#[derive(Default)]
pub(crate) struct NegatedCache {
    entries: Vec<(String, bool, Negated)>,
}

impl NegatedCache {
    pub(crate) fn get(&self, name: &(String, bool)) -> Option<&Negated> {
        self.entries
            .iter()
            .find(|(k, d, _)| k == &name.0 && *d == name.1)
            .map(|(_, _, v)| v)
    }

    pub(crate) fn contains_key(&self, name: &(String, bool)) -> bool {
        self.get(name).is_some()
    }

    pub(crate) fn insert(&mut self, name: (String, bool), value: Negated) {
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(k, d, _)| *k == name.0 && *d == name.1)
        {
            *entry = (name.0, name.1, value);
        } else {
            self.entries.push((name.0, name.1, value));
        }
    }
}

/// `vars` of a body must not be a row of the pair relation `rel`.
#[derive(Clone, Copy)]
pub(crate) struct Without {
    pub(crate) rel: u32,
    pub(crate) vars: [u8; 2],
}

/// The negated atom `n` adds to a body: the body, the negated relation, and
/// the body's columns that are the relation's, in order.
pub(crate) fn negation(n: &RirNode) -> Option<(&RirNode, &RirNode, &[usize])> {
    let RirNode::Join {
        left,
        right,
        left_keys,
        right_keys,
        join_type: JoinType::Semi,
    } = n
    else {
        return None;
    };
    let RirNode::Diff { left: own, right } = right.as_ref() else {
        return None;
    };
    if left_keys.is_empty() || !right_keys.iter().copied().eq(0..left_keys.len()) {
        return None;
    }
    // The difference must start from this body's own columns. `RirNode` has
    // no equality; its debug form names every field.
    let same = |n: &RirNode| format!("{n:?}") == format!("{own:?}");
    let columns: Vec<_> = left_keys.iter().map(|&c| ProjectExpr::Column(c)).collect();
    let nested = RirNode::Project {
        input: left.clone(),
        columns: columns.clone(),
    };
    (same(&nested) || same(&ground::project(left.as_ref().clone(), columns))).then_some((
        left.as_ref(),
        right.as_ref(),
        left_keys.as_slice(),
    ))
}

/// What names a prepared negated atom: its relation, and whether both of its
/// columns are one variable.
pub(crate) fn key(n: &RirNode, diagonal: bool) -> (String, bool) {
    (format!("{n:?}"), diagonal)
}

impl CubeExecutor {
    /// Prepare every negated atom of `body`. Its relations are complete
    /// unless they are `members` of the rule's own component, which is
    /// refused.
    pub(crate) fn prepare_negated(
        &self,
        store: &mut Store,
        current: &Lane<Label, u32>,
        members: &Labels,
        body: &RirNode,
    ) -> Result<(), Refusal> {
        let arities = store.arity.clone();
        // A body of another shape is refused, by name, where it is run.
        let body = &*computed::body(body);
        let Ok(flat) = flatten_body(body, &|rel| arities.get(rel).copied().unwrap_or(2)) else {
            return Ok(());
        };
        if flat.negated.is_empty() || self.rule_set(store, current, members, body).is_some() {
            return Ok(());
        }
        store.add_universe().map_err(Refusal::Cube)?;
        for (n, columns) in &flat.negated {
            let vars: Vec<usize> = columns.iter().map(|&c| flat.class[c]).collect();
            let diagonal = matches!(vars[..], [a, b] if a == b);
            let name = key(n, diagonal);
            if store.negated.contains_key(&name) {
                continue;
            }
            let mut own = None;
            n.visit_referenced_relations(&mut |rel| {
                own = own.or_else(|| self.label(rel).ok().filter(|&l| members.has(l)));
            });
            if let Some(l) = own {
                return Err(Refusal::NegatedMember(l));
            }
            let set = match vars.len() {
                1 => self.rule_set(store, current, &Labels::default(), n),
                2 => None,
                k => return Err(Refusal::NegatedWidth(k)),
            };
            let stored = match n {
                RirNode::Scan { rel } if !diagonal => {
                    store.live(current).get(self.label(*rel)?).copied()
                }
                _ => None,
            };
            let negated = match (set, stored) {
                (Some(set), _) => Negated::Set(set),
                (None, Some(id)) => Negated::Pair(id),
                // Constants, a repeated variable, wildcards of a wide
                // relation, a head kept as its recipes: from the rows.
                (None, None) => {
                    let resolve = |l: Label, _: usize| crate::lookup(current, l);
                    let rows = self.rule(store, &resolve, n)?;
                    if vars.len() == 1 || diagonal {
                        let ids: Vec<u32> = rows
                            .iter()
                            .filter(|r| r.iter().all(|&v| v == r[0]))
                            .map(|r| r[0])
                            .collect();
                        let id = store.cube.add_set(&store.table, &ids);
                        Negated::Set(SetExpr::Set(id.map_err(Refusal::Cube)?))
                    } else {
                        let id = store.add(&crate::refs(&rows));
                        let id = id.map_err(Refusal::Cube)?;
                        Negated::Pair(id.ok_or(Refusal::NegatedWidth(vars.len()))?)
                    }
                }
            };
            store.negated.insert(name, negated);
        }
        Ok(())
    }

    /// The positive body's projection to `demand`, with `guards` as further
    /// operands.
    fn positive(
        store: &Store,
        r: &Recipe,
        guards: &[Guard],
        demand: [u8; 2],
    ) -> Result<PairAnswer, Refusal> {
        match crate::resident_split(store, &r.atoms)? {
            None => store
                .cube
                .body_pair_over(
                    &store.table,
                    &r.atoms,
                    &operands(guards),
                    r.k,
                    &r.distinct,
                    &r.restrict,
                    demand,
                )
                .map_err(Refusal::CubeBody),
            Some((atoms, mut member_planes)) => {
                member_planes.extend(operands(guards));
                store
                    .cube
                    .body_pair_over(
                        &store.table,
                        &atoms,
                        &member_planes,
                        r.k,
                        &r.distinct,
                        &r.restrict,
                        demand,
                    )
                    .map_err(Refusal::CubeBody)
            }
        }
    }

    /// Per negated pair of `r`, the pairs the positive body has and the
    /// negated relation does not.
    pub(crate) fn guards(
        store: &Store,
        r: &Recipe,
        without: &[Without],
    ) -> Result<Vec<Guard>, Refusal> {
        without
            .iter()
            .map(|w| {
                let mut plane = Self::positive(store, r, &[], w.vars)?;
                subtract(store, &mut plane, w)?;
                Ok(Guard {
                    plane,
                    vars: w.vars,
                })
            })
            .collect()
    }

    /// The demanded projection of a recipe, its negated atoms applied. One
    /// over the demanded pair itself is taken off the answer; any other is
    /// an operand, since the head cannot see its variables.
    pub(crate) fn answer_without(
        store: &Store,
        r: &Recipe,
        demand: [u8; 2],
    ) -> Result<PairAnswer, Refusal> {
        let [u, v] = demand;
        let (seen, hidden): (Vec<Without>, Vec<Without>) = r
            .without
            .iter()
            .partition(|w| w.vars == [u, v] || w.vars == [v, u]);
        let guards = Self::guards(store, r, &hidden)?;
        let mut out = Self::positive(store, r, &guards, demand)?;
        for w in seen {
            let flipped = w.vars != demand;
            out.andnot_assign(&relation(store, w.rel, flipped)?)
                .map_err(Refusal::CubeBody)?;
        }
        Ok(out)
    }
}

/// A negated pair's operand.
pub(crate) struct Guard {
    plane: PairAnswer,
    vars: [u8; 2],
}

pub(crate) fn operands(guards: &[Guard]) -> Vec<PresenceAtom<'_>> {
    guards
        .iter()
        .map(|g| PresenceAtom {
            plane: (&g.plane).into(),
            vars: g.vars,
        })
        .collect()
}

fn subtract(store: &Store, plane: &mut PairAnswer, w: &Without) -> Result<(), Refusal> {
    plane
        .andnot_assign(&relation(store, w.rel, false)?)
        .map_err(Refusal::CubeBody)
}

/// A pair relation as presence, its columns swapped when `flipped`.
fn relation(store: &Store, rel: u32, flipped: bool) -> Result<PairAnswer, Refusal> {
    let vars = if flipped { [1, 0] } else { [0, 1] };
    store
        .cube
        .body_pair(&store.table, &[Atom { rel, vars }], 2, &[], [0, 1])
        .map_err(Refusal::CubeBody)
}

#[cfg(test)]
mod negated_cache_tests {
    use super::{Negated, NegatedCache};

    fn pair_id(n: Option<&Negated>) -> Option<u32> {
        match n {
            Some(Negated::Pair(id)) => Some(*id),
            _ => None,
        }
    }

    #[test]
    fn negated_cache_miss_replace_growth_and_diagonal_sentinels() {
        let mut cache = NegatedCache::default();
        let k = ("Scan rel=1 cols=[0,1]".to_string(), false);
        assert!(cache.get(&k).is_none() && !cache.contains_key(&k));
        cache.insert(k.clone(), Negated::Pair(11));
        assert_eq!(pair_id(cache.get(&k)), Some(11));
        let diagonal = ("Scan rel=1 cols=[0,1]".to_string(), true);
        assert!(
            cache.get(&diagonal).is_none(),
            "diagonal bool is part of identity"
        );
        cache.insert(diagonal.clone(), Negated::Pair(22));
        assert_eq!(pair_id(cache.get(&k)), Some(11));
        assert_eq!(pair_id(cache.get(&diagonal)), Some(22));
        cache.insert(k.clone(), Negated::Pair(33));
        assert_eq!(
            pair_id(cache.get(&k)),
            Some(33),
            "insert overwrites like a map"
        );

        // Long shared prefixes, similar keys and wide value spread: exact match, dynamic growth.
        for i in 0..4096u32 {
            cache.insert(
                (format!("AST_{i:05}_{}", "x".repeat(64)), i % 2 == 0),
                Negated::Pair(i + 1000),
            );
        }
        for i in 0..4096u32 {
            let key = (format!("AST_{i:05}_{}", "x".repeat(64)), i % 2 == 0);
            assert_eq!(pair_id(cache.get(&key)), Some(i + 1000));
        }
        assert!(cache
            .get(&(format!("AST_{}", "x".repeat(64)), false))
            .is_none());
    }
}
