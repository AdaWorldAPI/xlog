//! A recursive SCC whose state stays presence between rounds.
//!
//! The semi-naive loop in `recursive_scc` decodes each round's new rows,
//! keeps the delta and the full relation as host row sets, and adds both to
//! the cube again so the next round's atoms can read them. This path does
//! none of that for the SCCs it admits: the one binary member's delta and
//! full relation are `PairAnswer` planes over the cube's positions, and the
//! recursive rule reads them as body operands (`Cube::body_pair_over`), so a
//! round neither decodes a row nor adds a relation.
//!
//! Admitted: a recursive SCC with exactly one binary member `b` and any
//! number of wide members, no rows put for any member, where
//!
//! - every wide member's rules flatten to conjunctive bodies over cube
//!   relations and `b`, each with a head that names every body variable
//!   (the contract `run_recipe` holds for wide heads);
//! - every rule for `b` either reads no member (a seed rule), reads two
//!   columns of one wide member (`Project { Scan(w), [i, j] }`), or flattens
//!   to a conjunctive body over cube relations and `b`.
//!
//! Every other recursive SCC takes `recursive_scc`. The binary member's rows
//! are decoded once, after the fixpoint; a wide member's rows are its
//! recipes' witnesses over the final plane, projected to its columns.

use std::collections::{BTreeMap, HashMap};

use lance_graph_xlog::cube::{Atom, PairAnswer, PresenceAtom};
use xlog_ir::{ProjectExpr, RirNode};

use crate::{lookup, CubeExecutor, Label, Recipe, Refusal, Rows, Scc, Store};

/// The relation id a recipe atom carries where it reads the binary member:
/// never a cube relation, so an atom carrying it never reaches the cube.
const OPERAND: u32 = u32::MAX;

/// One way a round derives pairs of the binary member: a recipe whose atoms
/// may read the member (`OPERAND`), and the projection it demands.
struct Step {
    recipe: Recipe,
    demand: [u8; 2],
}

/// An admitted SCC: the binary member, the rules seeding it, the steps
/// deriving it, and each wide member's recipes.
pub(crate) struct Continuation<'p> {
    member: Label,
    seeds: Vec<&'p RirNode>,
    steps: Vec<Step>,
    wide: BTreeMap<Label, Vec<Recipe>>,
}

impl Continuation<'_> {
    /// The SCC's binary member.
    pub(crate) fn member(&self) -> Label {
        self.member
    }
}

impl CubeExecutor {
    /// The SCC's continuation, when it has the admitted shape; `None` sends
    /// it to `recursive_scc`.
    pub(crate) fn continuation<'p>(
        &self,
        store: &Store,
        outer: &HashMap<Label, u32>,
        scc: &Scc<'p>,
        put: &BTreeMap<Label, Rows>,
    ) -> Option<Continuation<'p>> {
        if !scc.recursive || !put.is_empty() {
            return None;
        }
        let binary: Vec<Label> = scc
            .members
            .iter()
            .copied()
            .filter(|m| !store.wide.contains_key(m))
            .collect();
        let [member] = binary[..] else {
            return None;
        };
        // Atoms reading the binary member carry `OPERAND`; a wide member is
        // never an atom here, and any other relation resolves as usual.
        let resolve = |l: Label, _: usize| {
            if l == member {
                Ok(OPERAND)
            } else if scc.members.contains(&l) {
                Err(Refusal::WideAtom)
            } else {
                lookup(outer, l)
            }
        };
        let reads_member = |body: &RirNode| {
            let mut hit = false;
            body.visit_referenced_relations(&mut |rel| {
                hit |= self.label(rel).is_ok_and(|l| scc.members.contains(&l));
            });
            hit
        };
        let mut wide: BTreeMap<Label, Vec<Recipe>> = BTreeMap::new();
        for (head, body) in &scc.rules {
            if *head == member {
                continue;
            }
            let rs = self.recipes(store, &resolve, body).ok()?;
            // A wide member's rows are its recipes' witnesses projected to its
            // columns, which is lawful only when the head keeps every body
            // variable. `run_recipe` refuses any other wide head; so the
            // SCC is not admitted here, and the row loop refuses it there.
            // Declining is decided before anything runs or is added.
            // The rounds run no negated pair either.
            if !rs
                .iter()
                .all(|r| r.keeps_every_variable() && r.without.is_empty())
            {
                return None;
            }
            wide.entry(*head).or_default().extend(rs);
        }
        let mut seeds = Vec::new();
        let mut steps = Vec::new();
        for (head, body) in &scc.rules {
            if *head != member {
                continue;
            }
            if !reads_member(body) {
                seeds.push(*body);
                continue;
            }
            match body {
                RirNode::Project { input, columns } if columns.len() == 2 => {
                    if let (
                        RirNode::Scan { rel },
                        [ProjectExpr::Column(a), ProjectExpr::Column(b)],
                    ) = (input.as_ref(), &columns[..])
                    {
                        let w = self.label(*rel).ok()?;
                        let recipes = wide.get(&w)?;
                        for r in recipes {
                            let demand = [*r.head.get(*a)?, *r.head.get(*b)?];
                            if demand[0] == demand[1] {
                                return None;
                            }
                            steps.push(Step {
                                recipe: r.clone(),
                                demand,
                            });
                        }
                        continue;
                    }
                    steps.extend(self.binary_steps(store, &resolve, body)?);
                }
                _ => steps.extend(self.binary_steps(store, &resolve, body)?),
            }
        }
        if steps.is_empty() {
            return None;
        }
        Some(Continuation {
            member,
            seeds,
            steps,
            wide,
        })
    }

    fn binary_steps(
        &self,
        store: &Store,
        resolve: &crate::Resolve<'_>,
        body: &RirNode,
    ) -> Option<Vec<Step>> {
        self.recipes(store, resolve, body)
            .ok()?
            .into_iter()
            .map(|r| {
                let [u, v] = r.head[..] else { return None };
                if !r.without.is_empty() {
                    return None;
                }
                Some(Step {
                    recipe: r,
                    demand: [u, v],
                })
            })
            .collect()
    }

    /// Run an admitted SCC to its fixpoint. The seed rules run once and are
    /// added to the cube as one relation, whose plane starts the loop; every
    /// round after that is presence only. Returns the members' rows.
    pub(crate) fn run_continuation(
        &self,
        store: &mut Store,
        outer: &HashMap<Label, u32>,
        c: &Continuation<'_>,
        rounds: &mut usize,
    ) -> Result<BTreeMap<Label, Rows>, Refusal> {
        let resolve = |l: Label, _: usize| lookup(outer, l);
        let mut seed = Rows::new();
        for body in &c.seeds {
            seed.extend(self.rule(store, &resolve, body)?);
        }
        let id = store
            .add(&seed)
            .map_err(Refusal::Cube)?
            .ok_or(Refusal::NotBinary(c.member))?;
        let mut full = store
            .cube
            .body_pair(
                &store.table,
                &[Atom {
                    rel: id,
                    vars: [0, 1],
                }],
                2,
                &[],
                [0, 1],
            )
            .map_err(Refusal::CubeBody)?;
        // A step reading no member contributes the same pairs every round:
        // it is part of the seed.
        for s in c.steps.iter().filter(|s| operands(&s.recipe) == 0) {
            let ans = step(store, s, &[])?;
            full.or_assign(&ans).map_err(Refusal::CubeBody)?;
        }
        let mut delta = full.clone();
        while !delta.is_empty() {
            *rounds += 1;
            let mut next = delta.clone();
            next.andnot_assign(&delta).map_err(Refusal::CubeBody)?;
            for s in &c.steps {
                let n = operands(&s.recipe);
                for at in 0..n {
                    // Semi-naive: the member atom at `at` reads the delta,
                    // the others the full plane.
                    let planes: Vec<&PairAnswer> = (0..n)
                        .map(|j| if j == at { &delta } else { &full })
                        .collect();
                    let ans = step(store, s, &planes)?;
                    next.or_assign(&ans).map_err(Refusal::CubeBody)?;
                }
            }
            next.andnot_assign(&full).map_err(Refusal::CubeBody)?;
            full.or_assign(&next).map_err(Refusal::CubeBody)?;
            delta = next;
        }
        // Egress: the member's rows, and each wide member's witnesses over
        // the final plane projected to its columns.
        let mut out: BTreeMap<Label, Rows> = BTreeMap::new();
        out.insert(c.member, Self::decode(store, &full)?.into_iter().collect());
        for (w, recipes) in &c.wide {
            let rows = out.entry(*w).or_default();
            for r in recipes {
                let planes = vec![&full; operands(r)];
                let (atoms, presence) = split(r, &planes);
                let flat = store
                    .cube
                    .materialize_witnesses_over(
                        &store.table,
                        &atoms,
                        &presence,
                        r.k,
                        &r.distinct,
                        &r.restrict,
                    )
                    .map_err(Refusal::CubeBody)?;
                rows.extend(
                    flat.chunks(r.k)
                        .map(|w| r.head.iter().map(|&x| w[usize::from(x)] as u32).collect()),
                );
            }
        }
        Ok(out)
    }
}

/// How many of a recipe's atoms read the binary member.
fn operands(r: &Recipe) -> usize {
    r.atoms.iter().filter(|a| a.rel == OPERAND).count()
}

/// A recipe's cube atoms, and its member atoms as presence operands over
/// `planes` (one per member atom, in order).
fn split<'a>(r: &Recipe, planes: &[&'a PairAnswer]) -> (Vec<Atom>, Vec<PresenceAtom<'a>>) {
    let mut atoms = Vec::new();
    let mut presence = Vec::new();
    let mut i = 0;
    for a in &r.atoms {
        if a.rel == OPERAND {
            presence.push(PresenceAtom {
                plane: planes[i].into(),
                vars: a.vars,
            });
            i += 1;
        } else {
            atoms.push(*a);
        }
    }
    (atoms, presence)
}

/// A step's demanded projection with its member atoms reading `planes`.
fn step(store: &Store, s: &Step, planes: &[&PairAnswer]) -> Result<PairAnswer, Refusal> {
    let (atoms, presence) = split(&s.recipe, planes);
    store
        .cube
        .body_pair_over(
            &store.table,
            &atoms,
            &presence,
            s.recipe.k,
            &s.recipe.distinct,
            &s.recipe.restrict,
            s.demand,
        )
        .map_err(Refusal::CubeBody)
}
