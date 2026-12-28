//! A recursive SCC whose state stays presence between rounds.
//!
//! The semi-naive loop in `recursive_scc` decodes each round's new rows,
//! keeps the delta and the full relation as host row sets, and adds both to
//! the cube again so the next round's atoms can read them. This path does
//! none of that for the SCCs it admits. Every binary member has three
//! `PairAnswer` planes over the cube's positions: all its pairs, the last
//! round's new ones, and the ones being derived. The recursive rules read the
//! first two as body operands (`Cube::body_pair_into`), so a round neither
//! decodes a row, nor adds a relation, nor allocates.
//!
//! Admitted: a recursive SCC of binary and wide members, where
//!
//! - every wide member's rules flatten to conjunctive bodies over cube
//!   relations and the binary members, without a negated pair, and the host
//!   put no rows for it;
//! - every rule for a binary member either reads no member (a seed rule),
//!   reads two columns of one wide member (`Project { Scan(w), [i, j] }`), or
//!   flattens to a conjunctive body over cube relations and the binary
//!   members, without a negated pair;
//! - no body reads the members more than `MAX_OPERANDS` times.
//!
//! Rows a host put for a binary member seed it. Every other recursive SCC
//! takes `recursive_scc`. A binary member's rows are decoded once after the
//! fixpoint, unless it is outside the caller's demand and the executor
//! leaves it as a borrowed presence plane or undecoded; a wide member's rows are its recipes' head rows over the final
//! planes.

use lance_graph_xlog::cube::{Atom, BodyScratch, PairAnswer, PresenceAtom};
use xlog_ir::{ProjectExpr, RirNode};

use crate::lanes::{Labels, Lane};
use crate::{computed, lookup, CubeExecutor, Label, Recipe, Refusal, Scc, Store};

/// The relation ids a recipe atom carries where it reads a binary member: the
/// member's label past this. Never a cube relation, so an atom carrying one
/// never reaches the cube.
pub(crate) const OPERAND: u32 = u32::MAX - Label::MAX as u32;

/// How many atoms of one body may read a member.
const MAX_OPERANDS: usize = 16;

/// The member an atom's relation id stands for.
pub(crate) fn member_of(rel: u32) -> Option<Label> {
    (rel >= OPERAND).then(|| (rel - OPERAND) as Label)
}

/// The recipe atom relation id naming a borrowed continued member `l`.
pub(crate) fn member_operand(l: Label) -> u32 {
    OPERAND + u32::from(l)
}

/// One way a round derives pairs of a binary member: a recipe, its atoms over
/// the cube, its atoms over members, and the projection it demands.
struct Step {
    head: Label,
    recipe: Recipe,
    atoms: Vec<Atom>,
    operands: Vec<(Label, [u8; 2])>,
    demand: [u8; 2],
}

/// An admitted SCC: the binary members, the rules and rows seeding them, the
/// steps deriving them, and each wide member's recipes.
pub(crate) struct Continuation<'p> {
    members: Labels,
    seeds: Vec<(Label, &'p RirNode)>,
    steps: Vec<Step>,
    wide: Lane<Label, Vec<Recipe>>,
}

/// How an admitted continuation's binary members leave the fixpoint: decoded
/// into rows, left fully undecoded, or lent as presence planes to downstream
/// recipe consumers while remaining downloadable on explicit request.
pub(crate) struct ContinuationDelivery {
    pub(crate) skip: Labels,
    pub(crate) resident: Labels,
}

/// A binary member's planes. `spare` holds only pairs of `full` between rounds.
struct Planes {
    full: PairAnswer,
    delta: PairAnswer,
    spare: PairAnswer,
}

impl Continuation<'_> {
    /// The SCC's binary members.
    pub(crate) fn members(&self) -> impl Iterator<Item = Label> {
        self.members.iter()
    }
}

impl CubeExecutor {
    /// The SCC's continuation, when it has the admitted shape; `None` sends
    /// it to `recursive_scc`.
    pub(crate) fn continuation<'p>(
        &self,
        store: &Store,
        outer: &Lane<Label, u32>,
        scc: &Scc<'p>,
        put: &Lane<Label, Vec<Vec<u32>>>,
    ) -> Option<Continuation<'p>> {
        let members: Labels = scc.members.iter().filter(|&m| !store.wide.has(m)).collect();
        // The planes of a continuation are as long as the map, so no rule beside
        // it may append to that.
        let computes = |b: &RirNode| computed::computed(b).is_some();
        if !scc.recursive
            || members.is_empty()
            || put.keys().any(|m| !members.has(m))
            || scc.rules.iter().any(|(_, b)| computes(b))
        {
            return None;
        }
        // A wide member is never an atom here, and a relation of another
        // component resolves as usual.
        let resolve = |l: Label, _: usize| {
            if members.has(l) {
                Ok(OPERAND + u32::from(l))
            } else if scc.members.has(l) {
                Err(Refusal::WideAtom)
            } else {
                lookup(outer, l)
            }
        };
        let reads_member = |body: &RirNode| {
            let mut hit = false;
            body.visit_referenced_relations(&mut |rel| {
                hit |= self.label(rel).is_ok_and(|l| scc.members.has(l));
            });
            hit
        };
        // Some member's rule reads each wide member, or it would be in no cycle.
        // So `Step::new` sees every recipe here and declines what no round runs.
        let mut wide: Lane<Label, Vec<Recipe>> = Lane::default();
        for (head, body) in scc.rules.iter().filter(|(h, _)| !members.has(*h)) {
            let rs = self.recipes(store, &resolve, body).ok()?;
            wide.at(*head).extend(rs);
        }
        let mut seeds = Vec::new();
        let mut steps = Vec::new();
        for (head, body) in scc.rules.iter().filter(|(h, _)| members.has(*h)) {
            if !reads_member(body) {
                seeds.push((*head, *body));
                continue;
            }
            // Two columns of a wide member: its own recipes, projected.
            if let RirNode::Project { input, columns } = body {
                if let (RirNode::Scan { rel }, [ProjectExpr::Column(a), ProjectExpr::Column(b)]) =
                    (input.as_ref(), &columns[..])
                {
                    let l = self.label(*rel).ok()?;
                    if let Some(recipes) = wide.get(l) {
                        for r in recipes {
                            let demand = [*r.head.get(*a)?, *r.head.get(*b)?];
                            steps.push(Step::new(*head, r.clone(), demand)?);
                        }
                        continue;
                    }
                }
            }
            for r in self.recipes(store, &resolve, body).ok()? {
                let [u, v] = r.head[..] else { return None };
                steps.push(Step::new(*head, r, [u, v])?);
            }
        }
        (!steps.is_empty()).then_some(Continuation {
            members,
            seeds,
            steps,
            wide,
        })
    }

    /// Run an admitted SCC to its fixpoint. The rows put for a member and its
    /// seed rules' rows are added to the cube as one relation, whose plane
    /// starts the loop; every round after that is presence only. Returns the
    /// members' rows except those `delivery` skips or borrows. Borrowed
    /// members hand their final `full` plane to `store.resident` without
    /// decoding, so downstream recipe consumers can read it as presence.
    pub(crate) fn run_continuation(
        &self,
        store: &mut Store,
        outer: &Lane<Label, u32>,
        c: &Continuation<'_>,
        put: &Lane<Label, Vec<Vec<u32>>>,
        delivery: &ContinuationDelivery,
        rounds: &mut usize,
    ) -> Result<Lane<Label, Vec<Vec<u32>>>, Refusal> {
        let resolve = |l: Label, _: usize| lookup(outer, l);
        let mut seeds = put.clone();
        for (head, body) in &c.seeds {
            let rows = self.rule(store, &resolve, body)?;
            seeds.at(*head).extend(rows);
        }
        let mut planes: Lane<Label, Planes> = Lane::default();
        for m in c.members.iter() {
            let empty = store.cube.pair_buffer().map_err(Refusal::CubeBody)?;
            let mut full = empty.clone();
            if let Some(rows) = seeds.get(m).filter(|rows| !rows.is_empty()) {
                let id = store
                    .add(&crate::refs(rows))
                    .map_err(Refusal::Cube)?
                    .ok_or(Refusal::NotBinary(m))?;
                let atom = Atom {
                    rel: id,
                    vars: [0, 1],
                };
                full = store
                    .cube
                    .body_pair(&store.table, &[atom], 2, &[], [0, 1])
                    .map_err(Refusal::CubeBody)?;
            }
            planes.put(
                m,
                Planes {
                    delta: empty.clone(),
                    spare: empty,
                    full,
                },
            );
        }
        fixpoint(store, c, &mut planes, rounds)?;
        // Egress: the binary members' rows, and each wide member's witnesses
        // over the final planes projected to its columns.
        let mut out: Lane<Label, Vec<Vec<u32>>> = Lane::default();
        for (w, recipes) in c.wide.iter() {
            let rows = out.at(w);
            for r in recipes {
                let mut presence = Vec::new();
                for (m, vars) in operands(r) {
                    let plane = (&plane_of(&planes, m)?.full).into();
                    presence.push(PresenceAtom { plane, vars });
                }
                rows.extend(Self::head_rows(store, r, &cube_atoms(r), &presence)?);
            }
        }
        for (m, p) in planes.into_iter() {
            if delivery.skip.has(m) {
                continue;
            }
            if delivery.resident.has(m) {
                store.resident.put(m, p.full);
            } else {
                out.put(m, Self::decode(store, &p.full)?);
            }
        }
        Ok(out)
    }
}

/// Derive until no member gets a new pair. `full` holds the seeds at entry.
/// Nothing is allocated after the buffers made here.
fn fixpoint(
    store: &Store,
    c: &Continuation<'_>,
    planes: &mut Lane<Label, Planes>,
    rounds: &mut usize,
) -> Result<(), Refusal> {
    let most = |of: &dyn Fn(&Step) -> usize| c.steps.iter().map(of).max().unwrap_or(0);
    let restrict: Vec<_> = c
        .steps
        .iter()
        .flat_map(|s| s.recipe.restrict.clone())
        .collect();
    let mut scratch = store.cube.body_scratch(
        most(&|s| s.recipe.k),
        most(&|s| s.atoms.len()),
        most(&|s| s.operands.len()),
        &restrict,
    );
    let mut found = store.cube.pair_buffer().map_err(Refusal::CubeBody)?;
    // A step reading no member contributes the same pairs every round: it is
    // part of the seed.
    for s in c.steps.iter().filter(|s| s.operands.is_empty()) {
        s.run(store, &[], &mut scratch, &mut found)?;
        let p = planes.get_mut(s.head).ok_or(Refusal::NotBinary(s.head))?;
        p.full.or_assign(&found).map_err(Refusal::CubeBody)?;
    }
    for m in c.members.iter() {
        let p = planes.get_mut(m).ok_or(Refusal::NotBinary(m))?;
        p.delta.or_assign(&p.full).map_err(Refusal::CubeBody)?;
    }
    while planes.iter().any(|(_, p)| !p.delta.is_empty()) {
        *rounds += 1;
        #[cfg(test)]
        allocations::round();
        for s in &c.steps {
            for at in 0..s.operands.len() {
                // Semi-naive: the member atom at `at` reads the delta, the
                // others the full plane. Without a delta there is no new pair.
                if plane_of(planes, s.operands[at].0)?.delta.is_empty() {
                    continue;
                }
                let mut presence = [PresenceAtom {
                    plane: (&plane_of(planes, s.head)?.full).into(),
                    vars: [0, 1],
                }; MAX_OPERANDS];
                for (j, &(m, vars)) in s.operands.iter().enumerate() {
                    let p = plane_of(planes, m)?;
                    let plane = if j == at { &p.delta } else { &p.full }.into();
                    presence[j] = PresenceAtom { plane, vars };
                }
                let presence = &presence[..s.operands.len()];
                s.run(store, presence, &mut scratch, &mut found)?;
                let p = planes.get_mut(s.head).ok_or(Refusal::NotBinary(s.head))?;
                p.spare.or_assign(&found).map_err(Refusal::CubeBody)?;
            }
        }
        for m in c.members.iter() {
            let p = planes.get_mut(m).ok_or(Refusal::NotBinary(m))?;
            p.spare.andnot_assign(&p.full).map_err(Refusal::CubeBody)?;
            p.full.or_assign(&p.spare).map_err(Refusal::CubeBody)?;
            // `spare` now holds the last delta. Those pairs are in `full`, so
            // the next round takes them out again.
            std::mem::swap(&mut p.delta, &mut p.spare);
        }
    }
    Ok(())
}

fn plane_of(planes: &Lane<Label, Planes>, m: Label) -> Result<&Planes, Refusal> {
    planes.get(m).ok_or(Refusal::NotBinary(m))
}

/// A recipe's atoms over the cube.
fn cube_atoms(r: &Recipe) -> Vec<Atom> {
    let over_cube = r.atoms.iter().filter(|a| member_of(a.rel).is_none());
    over_cube.copied().collect()
}

/// A recipe's atoms over binary members.
fn operands(r: &Recipe) -> impl Iterator<Item = (Label, [u8; 2])> + '_ {
    r.atoms
        .iter()
        .filter_map(|a| Some((member_of(a.rel)?, a.vars)))
}

impl Step {
    /// `None` for a body the rounds do not run: a negated pair, too many
    /// member atoms, or a head naming one variable twice.
    fn new(head: Label, recipe: Recipe, demand: [u8; 2]) -> Option<Self> {
        let operands: Vec<_> = operands(&recipe).collect();
        let runs =
            recipe.without.is_empty() && operands.len() <= MAX_OPERANDS && demand[0] != demand[1];
        runs.then(|| Step {
            head,
            atoms: cube_atoms(&recipe),
            operands,
            recipe,
            demand,
        })
    }

    /// The demanded pairs into `out`, the member atoms reading `presence`.
    fn run(
        &self,
        store: &Store,
        presence: &[PresenceAtom<'_>],
        scratch: &mut BodyScratch,
        out: &mut PairAnswer,
    ) -> Result<(), Refusal> {
        store
            .cube
            .body_pair_into(
                &store.table,
                &self.atoms,
                presence,
                self.recipe.k,
                &self.recipe.distinct,
                &self.recipe.restrict,
                self.demand,
                scratch,
                out,
            )
            .map_err(Refusal::CubeBody)
    }
}

/// Counts what a thread allocates, and what the count was at each round.
#[cfg(test)]
mod allocations {
    use std::alloc::{GlobalAlloc, Layout, System};
    use std::cell::Cell;

    struct Counting;

    thread_local! {
        static MADE: Cell<usize> = const { Cell::new(0) };
        static AT: Cell<([usize; 32], usize)> = const { Cell::new(([0; 32], 0)) };
    }

    // SAFETY: every call is passed on to `System` unchanged.
    unsafe impl GlobalAlloc for Counting {
        unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
            // Not counted while the thread tears its locals down.
            let _ = MADE.try_with(|n| n.set(n.get() + 1));
            // SAFETY: the caller upholds `alloc`'s contract.
            unsafe { System.alloc(layout) }
        }
        unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
            // SAFETY: `at` came from `System.alloc` with `layout`.
            unsafe { System.dealloc(at, layout) }
        }
    }

    #[global_allocator]
    static COUNTING: Counting = Counting;

    pub(super) fn round() {
        AT.with(|at| {
            let (mut counts, n) = at.get();
            if let Some(slot) = counts.get_mut(n) {
                *slot = MADE.with(Cell::get);
            }
            at.set((counts, n + 1));
        });
    }

    /// FAILS IF: a round after the first allocates.
    #[test]
    fn later_rounds_allocate_nothing() {
        let src = r#"
            pred e(u32, u32). pred odd(u32, u32). pred even(u32, u32).
            odd(X, Y) :- e(X, Y).
            odd(X, Z) :- even(X, Y), e(Y, Z).
            even(X, Z) :- odd(X, Y), e(Y, Z), X != Z.
        "#;
        let mut c = xlog_logic::Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = crate::CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        let e: Vec<(u32, u32)> = (0..20).map(|i| (i, i + 1)).collect();
        ex.put_relation("e", &e);
        let report = ex.execute_plan(&plan).expect("plan");
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert_eq!(report.rounds, 20);
        let (counts, n) = AT.with(Cell::get);
        assert_eq!(n, 20);
        // The planes of `e` are built where they are first read.
        assert!(counts[1] >= counts[0] && counts[0] > 0);
        assert!(counts[1..n].iter().all(|&c| c == counts[1]), "{counts:?}");
    }
}
