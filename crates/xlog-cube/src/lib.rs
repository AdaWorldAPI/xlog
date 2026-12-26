//! XLOG's compiled plans on lance-graph's resident hypercube.
//!
//! [`CubeExecutor`] takes the same inputs as `xlog_runtime::Executor` (a
//! compiled `ExecutionPlan`, relation ids, base relations by name) and the
//! same output (relations by name), but executes on one
//! `lance_graph_xlog::cube::Cube` instead of CUDA. No device, no kernels,
//! no `xlog-cuda` dependency.
//!
//! Names are codebook labels. At intake every relation is interned once
//! into the program's `lance_graph_contract::codebook::Codebook`: the
//! relations given rows (`put_relation`), the relations XLOG registers, and
//! the heads the plan derives. Execution is keyed by the 1-byte codebook
//! index; names come back out only through `Codebook::label` (`relation`,
//! the [`Report`]).
//!
//! Behaviour is not data. XLOG's term built-ins (`functor/3`, `arg/3`,
//! `=../2`) are XLOG-exclusive behaviour, addressed in lance-graph's
//! `0xFFFF :: 0xF100` lens (`lance_graph_xlog::lens`). XLOG's compiler
//! rewrites each into an atom over a helper relation; a registered name the
//! lens lists resolves to that word's address, is never interned, and a rule
//! reading it is refused with [`Refusal::Behaviour`] (no word executes yet).
//! Every other relation is data. A registered binary data relation nobody
//! supplied rows for is empty, as in Datalog; that includes XLOG's
//! `__xlog_meta_fail`, whose meaning is exactly a relation with no rows.
//! Symbol values are already ids from XLOG's own symbol table, so no string
//! reaches execution.
//!
//! One cube is built per [`CubeExecutor::execute_plan`] over every base
//! relation: each id is looked up once. A rule body becomes cube views
//! (`scan`, `bind`, `join`); rows are built where a rule's head relation is
//! produced. Each SCC's binary heads are added to the cube when the SCC is
//! complete, so later rules read derived relations like base ones.
//!
//! Recursive SCCs run semi-naively: a round evaluates each recursive rule
//! once per SCC atom in its body, with that atom reading the previous
//! round's new rows (the delta) and every other atom the full relation. The
//! SCC stops when a round derives nothing new.
//!
//! A recursive SCC with one binary member, whose rules flatten to
//! conjunctive bodies over cube relations, that member, and its wide
//! members, keeps that member's delta and full relation as presence planes
//! instead (the `continuation` module; [`Report::continued`] names it): the
//! recursive rule reads the planes as body operands, so no round decodes a
//! row or adds a relation, and the members' rows are built once, after the
//! fixpoint.
//!
//! Admitted rule bodies over binary `u32` relations (other widths below):
//!
//! - `Scan(r)`, `Filter { Scan(r), col == const }`, and `Project` over
//!   either (single-relation bodies: read from the rows recorded for that
//!   relation, no cube program);
//! - `MultiWayJoin`, read through its `fallback` (scan leaves joined by
//!   inner joins): generic join over adjacency masks on the cube's domain;
//! - `ChainJoin { l, r, left_key, right_key, output_columns }` and
//!   `Project { Join { l, r, [k], [k], Inner }, columns }`, where each side is
//!   `Scan(rel)` or `Filter { Scan(rel), col == const }` on the side's free
//!   column.
//!
//! - `Project { Filter { join tree, col != col ∧ … }, columns }`: one
//!   conjunctive body, each `!=` a distinctness pair the cube clears inside
//!   its walk. A two-column head is the demanded projection
//!   (`Cube::body_pair`); a head keeping every body variable is the
//!   witnesses (`Cube::materialize_distinct_witnesses`). A wide head that
//!   drops a variable is refused.
//!
//! A relation of more than two columns, given with [`CubeExecutor::put_rows`]
//! or derived, may be joined and filtered. In a body its row is a variable of
//! its own, and each column a pair relation `(row, value)`, so the columns of
//! one row stay together. The rows are distinct, so the columns determine the
//! row: it adds no answers and a head need not name it. The row takes one of
//! the body's eight variables, and a joined relation may have at most as many
//! rows as the tile has positions (256); past either limit the rule is
//! refused. A filter may be any conjunction of `col == col`, `col != col` and
//! `col == const`; a constant restricts its variable to a one-element set.
//!
//! A body may hold negated atoms over relations of earlier components, with
//! at most two free variables each (the `negation` module). A negated member
//! of the rule's own recursive SCC is refused.
//!
//! A head may count (`q(X, count(Y))`, the `count` module) over any of these
//! bodies, by no key, one or two. A rule may copy or select the rows of a
//! relation holding counts; any other rule reading it is refused.
//!
//! A wide head (arity > 2) is kept as recipes, one per rule, when every rule
//! flattens to a conjunctive body over cube relations. A rule reading two
//! columns of it (`Project { Scan(wide), [a, b] }`) runs those recipes and
//! ORs their demanded projections on the planes, decoding once; the wide
//! head's rows are never read back.
//!
//! A wide head that is not kept as recipes (a member of a recursive SCC, or a
//! head with a rule that did not flatten) is held as a cube n-ary relation:
//! one coordinate lane per column at one row ordinal (`Cube::add_nary_relation`).
//! Each round of a recursive SCC adds its delta and full relations that way,
//! as it adds binary ones, and a single-relation body over it reads the rows
//! back by `Cube::materialize_nary`, its filter applied at the edge.
//!
//! What is still built as rows, and why. [`CubeExecutor::execute_plan`] has
//! no demand set: every head is produced into the executor and any of them
//! can be read afterwards with [`CubeExecutor::relation`]. So a wide head's
//! own rows are built even when only a reader of it is wanted (its body runs
//! through `multiway`, which builds its own adjacency masks rather than
//! reading the cube's pair planes). A derived binary head is decoded to rows
//! and re-added to the cube with `add_relation` for later rules. Both are
//! this API's boundary, not demand-sensitive execution.
//!
//! One-column relations given with [`CubeExecutor::put_set`] are cube sets.
//! Two SCC shapes over them are routed to cube set expressions before the
//! paths above (the `sets` module; [`Report::routed`] names the path): a
//! non-recursive SCC of one-column set bodies, and a recursive SCC with one
//! one-column member whose single step is `h(Y) :- h(X), e(X, Y), f(Y)`.
//!
//! A one-column head no expression covers (`h(X) :- r(X, Y), s(Y).`) is the
//! nonempty rows of a demanded projection. Its rows are stored as a cube set,
//! so later rules read it like any one-column relation.
//!
//! A zero-column relation is one truth bit, given with
//! [`CubeExecutor::put_truth`] or derived. An atom with no free variable
//! (`rain()`, `not rain()`, `not e(1, 2)`) is evaluated before the rule
//! reading it runs (the `ground` module), so it never becomes a relation with
//! a made-up column. A recursive SCC with a zero-column member is refused.
//!
//! Every other body is refused and recorded in [`Report::refused`] with its
//! reason. A refused rule refuses its whole SCC: a head is never handed back
//! with only some of its rules applied.

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;

use lance_graph_contract::codebook::Codebook;
use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_dt64::AlgebraRef;
use lance_graph_xlog::cube::{
    Atom, BodyRefusal, Cube, CubeRefusal, CubeStats, PairAnswer, Restrict, SetExpr, View,
    MAX_BODY_VARS,
};
use lance_graph_xlog::lens::word_of;
use xlog_core::{AggOp, RelId};
use xlog_ir::{
    CompareOp, CompiledRule, ConstValue, ExecutionPlan, Expr, JoinType, ProjectExpr, RirNode,
};
use xlog_logic::{MagicSetReport, MagicSetRewrite, MagicSetStatus};

use ground::Grounded;
use negation::{Negated, Without};

mod continuation;
mod count;
mod ground;
mod negation;
mod sets;

/// The most recipes one substitution may expand a body into.
const MAX_EXPANSION: usize = 16;

/// The one tile the probe uses.
const TILE: u32 = 0;

/// What one `execute_plan` did, by name: written once, after execution.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// Rules run on the cube, by head.
    pub ran: Vec<String>,
    /// Rules refused: `(head, reason)`.
    pub refused: Vec<(String, String)>,
    /// Semi-naive rounds that derived new rows, over all recursive SCCs.
    pub rounds: usize,
    /// The cube's counters after the plan.
    pub stats: CubeStats,
    /// Heads evaluated as set expressions on the cube instead of rows:
    /// `(head, "set" | "reach")`. Every routed head is also in
    /// `ran`.
    pub routed: Vec<(String, String)>,
    /// Derived binary heads that were added to the cube as relations, with
    /// why: `(head, reason)`. A non-recursive derived binary head whose rules
    /// all flatten to recipes is not added; its readers substitute the
    /// recipes. It is added only when a reader cannot.
    pub reingested: Vec<(String, String)>,
    /// Derived binary heads that stayed recipes for the whole plan: never
    /// added to the cube as relations. Their rows are downloaded unless the
    /// caller set a demand that excludes them; see `undecoded`.
    pub recipes: Vec<String>,
    /// Recipe heads outside the caller's demand ([`CubeExecutor::demand`])
    /// whose rows were never built: their rules ran only as recipes inside
    /// their readers. [`CubeExecutor::relation`] answers `None` for them.
    pub undecoded: Vec<String>,
    /// Recursive SCCs whose state stayed presence between rounds (the
    /// `continuation` module), by their binary member: no round decoded a
    /// row or added a relation to the cube.
    pub continued: Vec<String>,
}

/// Why a rule was not run on the cube.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// A body node kind the executor does not admit.
    Body(&'static str),
    /// `Project` over a node kind other than a scan, a filter or a join.
    ProjectOver(&'static str),
    /// A filter over something other than a scan.
    FilterOver(&'static str),
    /// A join side other than a scan or a filtered scan.
    JoinSide(&'static str),
    /// A multi-way fallback node other than `Project`, inner `Join`, `Scan`.
    Fallback(&'static str),
    /// A filter other than `col == const`.
    Filter,
    /// A filter column outside a binary relation.
    FilterColumn,
    /// A constant outside `u32`.
    Constant,
    /// A bound on the join column.
    BoundOnJoinColumn,
    /// A computed or out-of-range output column.
    OutputColumn,
    /// A join key outside its input or outside a binary relation.
    JoinKey,
    /// A relation the plan reads that is not a binary relation in the cube.
    NotBinary(Label),
    /// A join or filter reads a wide member of its own recursive SCC. A wide
    /// atom is read through pair relations built once its rows are complete.
    WideAtom,
    /// A join or filter reads a wide relation with more rows than the tile
    /// has positions.
    WideRows(usize),
    /// A one-column atom joined into a body whose relation is no cube set:
    /// a recursive member, or a head that was not routed.
    NotASet(Label),
    /// A relation id with no name: never registered, and not a head.
    Unregistered(RelId),
    /// A zero-column relation is a member of a recursive SCC.
    RecursiveTruth(Label),
    /// A zero-column relation whose truth is not known.
    NoTruth(Label),
    /// The relation is an XLOG behaviour word (`0xFFFF :: 0xF100`), not
    /// data; no word executes on the cube yet.
    Behaviour(AlgebraRef),
    /// The cube refused.
    Cube(CubeRefusal),
    /// The rule reads a relation whose own rules were refused: it would read
    /// an empty stand-in, not that relation.
    ReadsRefused(Label),
    /// A rule reads a deferred derived head it cannot substitute: the head
    /// must be added to the cube first. Never reported; the rule reruns.
    Deferred(Label, String),
    /// A substitution was refused before any body was built.
    Unfold(&'static str),
    /// A filter other than `col != col` over a join.
    JoinFilter,
    /// A wide head keeping only some of its body's variables: its answer
    /// would be a projection of witnesses, which is not built.
    Existential,
    /// A wide relation read without a recipe: one of its rules did not
    /// flatten to a conjunctive body.
    NoRecipe(Label),
    /// A negated atom reads a member of the rule's own recursive SCC.
    NegatedMember(Label),
    /// A negated atom with more than two free variables.
    NegatedWidth(usize),
    /// An aggregate other than `count`.
    Aggregate(AggOp),
    /// A count with more than two group keys.
    GroupKeys(usize),
    /// A count that does not fit the result's `u32`.
    CountRange(u64),
    /// The rule joins or computes on a relation holding counts, which are
    /// numbers and not ids of the cube.
    ReadsValue(Label),
    /// The cube refused the body.
    CubeBody(BodyRefusal),
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refusal::Body(k) => write!(f, "{k} body"),
            Refusal::ProjectOver(k) => write!(f, "Project over {k}"),
            Refusal::FilterOver(k) => write!(f, "Filter over {k}"),
            Refusal::JoinSide(k) => write!(f, "join side {k}"),
            Refusal::Fallback(k) => write!(f, "multi-way fallback {k}"),
            Refusal::Filter => write!(f, "filter other than `col == const`"),
            Refusal::FilterColumn => write!(f, "filter column outside a binary relation"),
            Refusal::Constant => write!(f, "constant outside u32"),
            Refusal::BoundOnJoinColumn => write!(f, "bound on the join column"),
            Refusal::OutputColumn => write!(f, "computed or out-of-range output column"),
            Refusal::JoinKey => write!(f, "join key outside its input"),
            Refusal::NotBinary(l) => write!(f, "label {l} is not a binary relation in the cube"),
            Refusal::WideAtom => {
                write!(f, "a join reads a wide member of its own recursive SCC")
            }
            Refusal::WideRows(n) => {
                write!(f, "a joined wide relation has {n} rows; one tile holds 256")
            }
            Refusal::NotASet(l) => write!(f, "label {l} is a one-column atom with no cube set"),
            Refusal::RecursiveTruth(l) => {
                write!(f, "label {l} is a zero-column member of a recursive SCC")
            }
            Refusal::NoTruth(l) => write!(f, "label {l} is a zero-column atom with no truth"),
            Refusal::Unregistered(r) => write!(f, "unregistered {r:?}"),
            Refusal::Behaviour(w) => write!(f, "XLOG word {:#010x}/{}", w.lens, w.word),
            Refusal::Cube(e) => write!(f, "cube: {e:?}"),
            Refusal::ReadsRefused(l) => write!(f, "reads refused relation (label {l})"),
            Refusal::Deferred(l, why) => write!(f, "label {l} must be a relation: {why}"),
            Refusal::Unfold(why) => write!(f, "substitution refused: {why}"),
            Refusal::JoinFilter => write!(f, "filter over a join other than `col != col`"),
            Refusal::Existential => write!(f, "wide head keeping only some body variables"),
            Refusal::NoRecipe(l) => write!(f, "wide relation (label {l}) has no recipe"),
            Refusal::NegatedMember(l) => {
                write!(f, "negates label {l}, a member of its own recursive SCC")
            }
            Refusal::NegatedWidth(n) => write!(f, "a negated atom with {n} free variables"),
            Refusal::Aggregate(op) => write!(f, "aggregate {op:?}"),
            Refusal::GroupKeys(n) => write!(f, "a count with {n} group keys"),
            Refusal::CountRange(n) => write!(f, "a count of {n} does not fit u32"),
            Refusal::ReadsValue(l) => {
                write!(f, "label {l} holds counts, read other than as rows")
            }
            Refusal::CubeBody(e) => write!(f, "cube body: {e:?}"),
        }
    }
}

/// Why the plan could not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlanRefusal {
    /// The base relations hold more distinct ids than one tile (256).
    Domain,
    /// The cube refused its intake or a completed head.
    Cube(CubeRefusal),
    /// More than 255 data relations: the program's codebook is full and the
    /// vocabulary would have to split.
    Vocabulary,
    /// [`CubeExecutor::demand_magic`] named a predicate that is not a head of
    /// the plan: the magic-set report describes another program.
    DemandMismatch(String),
    /// The plan names a magic relation (`ExecutionPlan::magic`) that has no
    /// seed, no host rows and no rule deriving it. Running would answer from
    /// an empty demand, which is not the same as a seed established empty.
    MagicSeedMissing(String),
    /// The host supplied rows for a magic relation that differ from the seed
    /// the plan carries: they are the demand of another query or program.
    MagicSeedConflict(String),
    /// The host gave a relation rows of another width than the plan's:
    /// `put_truth` is for no column, `put_set` for one, `put_relation` for
    /// two and `put_rows` for more.
    RowWidth(String),
    /// A seed the plan carries cannot be held by the cube: a value that is
    /// not a `u32` id, or more than two bound arguments.
    MagicSeedUnrepresentable(String),
}

/// The executor. See the module docs.
#[derive(Default)]
pub struct CubeExecutor {
    /// XLOG's `RelId` -> name pairing, as registered. Read only at intake.
    registered: HashMap<RelId, String>,
    base: BTreeMap<String, Vec<(u32, u32)>>,
    /// One-column relations given ids ([`Self::put_set`]).
    sets: BTreeMap<String, Vec<u32>>,
    /// Relations of more than two columns given rows ([`Self::put_rows`]):
    /// their width and their distinct rows.
    wide: BTreeMap<String, (usize, Rows)>,
    /// Registered wide relations nobody supplied: empty, at intake.
    empty_wide: BTreeMap<String, usize>,
    /// Zero-column relations a host stated ([`Self::put_truth`]).
    truths: BTreeMap<String, bool>,
    /// Registered one-column relations nobody supplied: empty, at intake.
    empty_sets: BTreeSet<String>,
    /// The program's data relations, interned at intake.
    vocab: Codebook,
    /// `RelId` -> codebook label, for the relations that are data.
    labels: HashMap<RelId, Label>,
    /// `RelId` -> XLOG behaviour word, for the relations that are behaviour.
    words: HashMap<RelId, AlgebraRef>,
    /// Registered binary relations nobody supplied: empty, at intake.
    empty: BTreeSet<String>,
    out: BTreeMap<Label, Rows>,
    /// Which heads to decode ([`Self::demand`], [`Self::demand_queries`]).
    demand: Demand,
}

/// Which heads [`CubeExecutor::execute_plan`] decodes.
#[derive(Clone, Debug, Default)]
enum Demand {
    /// Every head.
    #[default]
    All,
    /// The heads the caller named.
    Named(BTreeSet<String>),
    /// The heads of the plan's generated query rules
    /// (`ExecutionPlan::generated_query_rules`).
    Queries,
    /// [`Demand::Queries`] plus the predicates a magic-set rewrite adorned,
    /// checked against the plan with the magic predicates it generated.
    Magic {
        adorned: BTreeSet<String>,
        generated: BTreeSet<String>,
    },
}

/// A data relation's identity: its 1-byte index in the program's codebook.
type Label = u8;

type Rows = BTreeSet<Vec<u32>>;

/// Which cube relation an atom reads, given the relation and the atom's
/// position in the body.
type Resolve<'a> = dyn Fn(Label, usize) -> Result<u32, Refusal> + 'a;

/// A conjunctive body flattened: its scans in order, joined into one row.
#[derive(Default)]
struct Flat {
    /// The scanned relations, left to right.
    leaves: Vec<RelId>,
    /// Each leaf's number of columns.
    widths: Vec<usize>,
    /// The variable of every column of the joined row, numbered by first
    /// appearance.
    class: Vec<usize>,
    /// Pairs of columns that must differ.
    distinct: Vec<(usize, usize)>,
    /// Columns that must hold a constant.
    constants: Vec<(usize, u32)>,
    /// The joined-row columns the body keeps.
    columns: Vec<usize>,
    /// The negated atoms: the relation, and the joined-row columns that are
    /// its columns.
    negated: Vec<(RirNode, Vec<usize>)>,
}

/// A relation's width in a flattened body. Unknown relations are binary,
/// which is what every caller that only reads the leaves assumed before.
type Arity<'a> = dyn Fn(RelId) -> usize + 'a;

/// One side of a join: a cube relation, and an optional bound
/// `(column, value)`.
#[derive(Clone, Copy)]
struct Side {
    rel: u32,
    bound: Option<(usize, u32)>,
}

/// The cube and its map table: the one population every body reads. A
/// single-relation body reads it through `Cube::materialize_view`.
struct Store {
    cube: Cube,
    table: MapTable,
    /// Wide heads kept as recipes: one per rule. A reader projecting two
    /// columns of a wide head runs the recipes, never its rows. A head with
    /// a rule that did not flatten maps to `None`.
    recipes: HashMap<Label, Option<Vec<Recipe>>>,
    /// The recipes of every binary head a non-recursive SCC produced, one
    /// per rule; `None` when a rule did not flatten.
    binary: HashMap<Label, Option<Vec<Recipe>>>,
    /// Derived binary heads kept as recipes and not added to the cube.
    deferred: HashMap<Label, Vec<Recipe>>,
    /// One-column relations: stored sets, and the expressions of the heads
    /// routed so far. A one-column atom in a join body is a semijoin with
    /// its expression ([`Restrict`]).
    exprs: HashMap<Label, SetExpr>,
    /// Every relation's arity, as the plan's lowering assigned it.
    arity: HashMap<RelId, usize>,
    /// Every zero-column relation whose truth is known: stated, unsupplied
    /// (false), or derived by a component that ran.
    truths: HashMap<Label, bool>,
    /// Every relation's arity, by label.
    columns: HashMap<Label, usize>,
    /// The arity of every head wider than two, by label: such a head is held
    /// as a cube n-ary relation (`Store::add_head`).
    wide: HashMap<Label, usize>,
    /// The wide relations some body joins or filters.
    joined: BTreeSet<Label>,
    /// Per joined wide relation (its id, tagged [`WIDE`]), one pair relation
    /// per column: `(row, value)`. A row is named by the id at its position in
    /// the map, so a relation with more rows than positions has none; its row
    /// count is kept for the refusal.
    by_row: HashMap<u32, Result<Vec<u32>, usize>>,
    /// Every constant a filter compares with, as a one-element set: empty when
    /// the constant is no id of the map.
    singletons: HashMap<u32, u32>,
    /// The negated atoms prepared so far, by [`negation::key`].
    negated: HashMap<(String, bool), Negated>,
    /// The relations holding counts, and which of their columns do. Their
    /// rows never enter the cube.
    values: HashMap<Label, Vec<bool>>,
    /// Every id of the map as a set, once a negated atom needs it.
    universe: Option<u32>,
}

/// The tag on a cube id that names an n-ary relation (`Cube::add_nary_relation`)
/// rather than a binary one: the two id spaces are separate in the cube, and
/// one map of labels to ids holds both.
const WIDE: u32 = 1 << 31;

/// A conjunctive body over cube relations: atoms, the variable count, the
/// distinctness pairs, and the variable each head column reads.
#[derive(Clone)]
struct Recipe {
    atoms: Vec<Atom>,
    /// The body's one-column atoms, as semijoins on their variable.
    restrict: Vec<Restrict>,
    k: usize,
    distinct: Vec<[u8; 2]>,
    /// The body's negated atoms over two variables. One over a single
    /// variable is a restriction.
    without: Vec<Without>,
    head: Vec<u8>,
    /// Variables the others determine: the row of a wide atom (its rows are
    /// distinct, so its columns name it) and a variable held to a constant. A
    /// head may leave them out and still have one row per witness.
    implied: Vec<u8>,
}

impl Recipe {
    /// The answer of a body of one variable that only one-column atoms name.
    fn only_set(&self) -> Option<SetExpr> {
        if self.k != 1 || !self.atoms.is_empty() {
            return None;
        }
        let sets = self.restrict.iter().map(|r| r.set.clone());
        let set = sets.reduce(SetExpr::and)?;
        // The one variable can only be asked to differ from itself.
        Some(if self.distinct.is_empty() {
            set
        } else {
            SetExpr::and_not(set.clone(), set)
        })
    }

    /// Whether the head names every body variable the others do not imply:
    /// the only wide head whose rows are the body's witnesses. A head that
    /// drops another variable would be a projection of witnesses, which is
    /// not built (`Refusal::Existential`).
    fn keeps_every_variable(&self) -> bool {
        (0..self.k).all(|v| {
            let is = |x: &u8| usize::from(*x) == v;
            self.head.iter().any(is) || self.implied.iter().any(is)
        })
    }
}

impl Store {
    /// Add binary rows as a cube relation; `None` for rows of another arity.
    fn add(&mut self, rows: &Rows) -> Result<Option<u32>, CubeRefusal> {
        let Some(pairs) = binary(rows) else {
            return Ok(None);
        };
        Ok(Some(self.cube.add_relation(&self.table, &pairs)?))
    }

    /// Add a head's rows: a head wider than two as an n-ary relation (its id
    /// tagged [`WIDE`]), any other as [`Store::add`].
    fn add_head(&mut self, l: Label, rows: &Rows) -> Result<Option<u32>, CubeRefusal> {
        match self.wide.get(&l) {
            Some(&k) => {
                let refs: Vec<&[u32]> = rows.iter().map(Vec::as_slice).collect();
                let id = self.cube.add_nary_relation(&self.table, k, &refs)?;
                Ok(Some(WIDE | id))
            }
            None => self.add(rows),
        }
    }

    /// Give a joined wide relation its pair relations.
    fn index_rows(&mut self, l: Label, id: u32, rows: &Rows) -> Result<(), CubeRefusal> {
        if id & WIDE == 0 || !self.joined.contains(&l) || self.by_row.contains_key(&id) {
            return Ok(());
        }
        let map = self
            .table
            .map(&self.table.seal(), TILE)
            .map_err(CubeRefusal::Map)?;
        let ids = map.globals();
        if rows.len() > ids.len() {
            self.by_row.insert(id, Err(rows.len()));
            return Ok(());
        }
        let width = self.width(id)?;
        let columns: Vec<Vec<(u32, u32)>> = (0..width)
            .map(|c| {
                rows.iter()
                    .zip(ids)
                    .map(|(row, &i)| (i as u32, row[c]))
                    .collect()
            })
            .collect();
        let rels = columns
            .iter()
            .map(|pairs| self.cube.add_relation(&self.table, pairs))
            .collect::<Result<Vec<_>, _>>()?;
        self.by_row.insert(id, Ok(rels));
        Ok(())
    }

    /// The pair relations of a wide relation. One inside a recursive SCC has
    /// none: its rows change every round.
    fn columns_of(&self, id: u32) -> Result<&[u32], Refusal> {
        match self.by_row.get(&id) {
            Some(Ok(rels)) => Ok(rels),
            Some(Err(rows)) => Err(Refusal::WideRows(*rows)),
            None => Err(Refusal::WideAtom),
        }
    }

    /// The arity the plan gives a relation.
    fn width_of(&self, l: Label) -> Option<usize> {
        self.columns.get(&l).copied()
    }

    /// The relations of `current` that hold their rows. A recipe head's id
    /// is still the empty stand-in from intake, so nothing may read it.
    fn live(&self, current: &HashMap<Label, u32>) -> HashMap<Label, u32> {
        current
            .iter()
            .filter(|(l, _)| !self.deferred.contains_key(l))
            .map(|(l, id)| (*l, *id))
            .collect()
    }

    /// The width of the relation an id names.
    fn width(&self, id: u32) -> Result<usize, CubeRefusal> {
        if id & WIDE == 0 {
            Ok(2)
        } else {
            self.cube.nary_arity(id & !WIDE)
        }
    }
}

/// One SCC, resolved to ids before it runs.
struct Scc<'p> {
    members: BTreeSet<Label>,
    rules: Vec<(Label, &'p RirNode)>,
    recursive: bool,
}

impl CubeExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    /// As `Executor::register_relation`.
    pub fn register_relation(&mut self, rel: RelId, name: &str) {
        self.registered.insert(rel, name.to_string());
    }

    /// As `Executor::put_relation`, for a binary `u32` relation given as
    /// rows.
    pub fn put_relation(&mut self, name: &str, rows: &[(u32, u32)]) {
        self.base.insert(name.to_string(), rows.to_vec());
    }

    /// A one-column `u32` relation, given as its ids. It is stored in the
    /// cube as a set, and the rules reading it are routed as set expressions
    /// when their shape allows (see the `sets` module).
    pub fn put_set(&mut self, name: &str, ids: &[u32]) {
        self.sets.insert(name.to_string(), ids.to_vec());
    }

    /// A relation of `width` columns, more than two, given as rows. A repeated
    /// row counts once, as in XLOG. [`Self::execute_plan`] refuses rows of
    /// another width than the plan's ([`PlanRefusal::RowWidth`]).
    pub fn put_rows(&mut self, name: &str, width: usize, rows: &[&[u32]]) {
        let rows = rows.iter().map(|r| r.to_vec()).collect();
        self.wide.insert(name.to_string(), (width, rows));
    }

    /// A zero-column relation: whether it holds. One nobody states and no
    /// rule derives does not hold, as any relation with no rows is empty.
    pub fn put_truth(&mut self, name: &str, holds: bool) {
        self.truths.insert(name.to_string(), holds);
    }

    /// The codebook label of a data relation, after [`Self::execute_plan`]
    /// interned it. `None` for a name that is not data, which includes the
    /// behaviour words of the XLOG lens.
    pub fn label_of(&self, name: &str) -> Option<u8> {
        self.vocab.index_of(name)
    }

    /// A relation's rows: a derived relation the plan produced, or a base
    /// relation. The download boundary.
    /// Decode only these heads at the end of [`Self::execute_plan`]. A
    /// non-recursive derived binary head outside the demand, with no facts
    /// put for it, whose every rule is a recipe, is never built as rows: its
    /// readers substitute the recipes, and it is decoded only if a reader has
    /// to add it to the cube. Without a demand every head is decoded, as
    /// before. The demand changes which rows are built, never an answer.
    pub fn demand(&mut self, heads: &[&str]) {
        self.demand = Demand::Named(heads.iter().map(|h| h.to_string()).collect());
    }

    /// [`Self::demand`] with the heads of the plan's generated query rules
    /// (one `__xlog_query_<i>` per authored `?-` query), read from
    /// `ExecutionPlan::generated_query_rules` at [`Self::execute_plan`]. A
    /// plan with no query rules demands every head: a program that asks
    /// nothing is read by its caller through [`Self::relation`].
    pub fn demand_queries(&mut self) {
        self.demand = Demand::Queries;
    }

    /// [`Self::demand_queries`] plus the predicates `report`'s magic-set
    /// rewrite adorned (`reach/bf` demands `reach`): the predicates the
    /// queries reach through a binding. The generated magic predicates
    /// (`__xlog_magic_*`) are not demanded; they are the rewrite's seeds.
    ///
    /// The report must describe the program the plan was compiled from:
    /// [`Self::execute_plan`] refuses with [`PlanRefusal::DemandMismatch`]
    /// when an adorned or generated predicate is not a head of the plan. A
    /// report that did not apply (disabled or declined) is
    /// [`Self::demand_queries`].
    pub fn demand_magic(&mut self, report: &MagicSetReport) {
        self.demand = if report.status == MagicSetStatus::Applied {
            Demand::Magic {
                adorned: report
                    .adorned_predicates
                    .iter()
                    .map(|a| a.split_once('/').map_or(a.as_str(), |(p, _)| p).to_string())
                    .collect(),
                generated: report.generated_predicates.iter().cloned().collect(),
            }
        } else {
            Demand::Queries
        };
    }

    /// [`Self::demand_magic`] with the rewrite's report, and its seeds put
    /// as sets (one bound argument) or relations (two): every body-less rule
    /// of the rewritten program whose head is a generated magic predicate
    /// (`__xlog_magic_reach_bf(1).`).
    ///
    /// Not needed for a compiled plan: the plan carries the same seeds in
    /// `ExecutionPlan::magic`, and [`Self::execute_plan`] puts them, so
    /// [`Self::demand_queries`] is enough. Seeds put here must equal the
    /// plan's, or the plan refuses with [`PlanRefusal::MagicSeedConflict`].
    pub fn demand_magic_rewrite(&mut self, rewrite: &MagicSetRewrite) {
        self.demand_magic(&rewrite.report);
        if rewrite.report.status != MagicSetStatus::Applied {
            return;
        }
        let generated: BTreeSet<&str> = rewrite
            .report
            .generated_predicates
            .iter()
            .map(String::as_str)
            .collect();
        // One bound argument is a set; two are a relation, so the bound pair
        // stays correlated (`magic(1, 3)`, `magic(4, 5)` never admits (1, 5)).
        let mut sets: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut pairs: BTreeMap<String, Vec<(u32, u32)>> = BTreeMap::new();
        let id = |t: &xlog_logic::Term| match t {
            xlog_logic::Term::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        };
        for rule in &rewrite.program.rules {
            let head = &rule.head;
            if !rule.body.is_empty() || !generated.contains(head.predicate.as_str()) {
                continue;
            }
            match &head.terms[..] {
                [a] => {
                    if let Some(a) = id(a) {
                        sets.entry(head.predicate.clone()).or_default().push(a);
                    }
                }
                [a, b] => {
                    if let (Some(a), Some(b)) = (id(a), id(b)) {
                        pairs
                            .entry(head.predicate.clone())
                            .or_default()
                            .push((a, b));
                    }
                }
                _ => {}
            }
        }
        for (name, ids) in sets {
            self.put_set(&name, &ids);
        }
        for (name, rows) in pairs {
            self.put_relation(&name, &rows);
        }
    }

    /// Puts the seed rows `plan` carries (`ExecutionPlan::magic`): a set for
    /// one bound argument, a relation for two, so a bound pair stays
    /// correlated. Rows the host already put for the same relation must be
    /// the same rows; otherwise they are another demand and are refused.
    fn put_plan_seeds(&mut self, plan: &ExecutionPlan) -> Result<(), PlanRefusal> {
        let id = |v: &ConstValue| match v {
            ConstValue::U32(i) => Some(*i),
            ConstValue::U64(i) => u32::try_from(*i).ok(),
            ConstValue::I32(i) => u32::try_from(*i).ok(),
            ConstValue::I64(i) => u32::try_from(*i).ok(),
            _ => None,
        };
        for seed in &plan.magic.seeds {
            let name = &seed.relation;
            let unrepresentable = || PlanRefusal::MagicSeedUnrepresentable(name.clone());
            let arity = plan
                .magic
                .relation(name)
                .map(|r| r.arity())
                .ok_or_else(unrepresentable)?;
            match arity {
                1 => {
                    let mut ids = seed
                        .rows
                        .iter()
                        .map(|row| match &row[..] {
                            [a] => id(a),
                            _ => None,
                        })
                        .collect::<Option<Vec<u32>>>()
                        .ok_or_else(unrepresentable)?;
                    ids.sort_unstable();
                    ids.dedup();
                    if let Some(host) = self.sets.get(name) {
                        let mut host = host.clone();
                        host.sort_unstable();
                        host.dedup();
                        if host != ids {
                            return Err(PlanRefusal::MagicSeedConflict(name.clone()));
                        }
                    }
                    self.sets.insert(name.clone(), ids);
                }
                2 => {
                    let mut rows = seed
                        .rows
                        .iter()
                        .map(|row| match &row[..] {
                            [a, b] => Some((id(a)?, id(b)?)),
                            _ => None,
                        })
                        .collect::<Option<Vec<(u32, u32)>>>()
                        .ok_or_else(unrepresentable)?;
                    rows.sort_unstable();
                    rows.dedup();
                    if let Some(host) = self.base.get(name) {
                        let mut host = host.clone();
                        host.sort_unstable();
                        host.dedup();
                        if host != rows {
                            return Err(PlanRefusal::MagicSeedConflict(name.clone()));
                        }
                    }
                    self.base.insert(name.clone(), rows);
                }
                _ => return Err(unrepresentable()),
            }
        }
        Ok(())
    }

    /// The head names the demand names for `plan`, or `None` for every head.
    fn demanded(&self, plan: &ExecutionPlan) -> Result<Option<BTreeSet<String>>, PlanRefusal> {
        let queries = || -> BTreeSet<String> {
            plan.generated_query_rules
                .iter()
                .filter_map(|q| plan.rules_by_scc.get(q.scc_index)?.get(q.rule_index))
                .map(|r| r.head.clone())
                .collect()
        };
        Ok(match &self.demand {
            Demand::All => None,
            Demand::Named(d) => Some(d.clone()),
            Demand::Queries => Some(queries()).filter(|h| !h.is_empty()),
            Demand::Magic { adorned, generated } => {
                let heads: BTreeSet<&str> = plan
                    .rules_by_scc
                    .iter()
                    .flatten()
                    .map(|r| r.head.as_str())
                    .collect();
                // An adorned predicate keeps its rules; a generated magic
                // predicate may be only a seed fact, so it is checked against
                // the relations the compiler registered.
                let known = |p: &String| self.registered.values().any(|n| n == p);
                if let Some(p) = adorned
                    .iter()
                    .find(|p| !heads.contains(p.as_str()))
                    .or_else(|| generated.iter().find(|p| !known(p)))
                {
                    return Err(PlanRefusal::DemandMismatch(p.clone()));
                }
                let mut d = queries();
                d.extend(adorned.iter().cloned());
                Some(d).filter(|h| !h.is_empty())
            }
        })
    }

    pub fn relation(&self, name: &str) -> Option<Vec<Vec<u32>>> {
        if let Some(rows) = self.vocab.index_of(name).and_then(|l| self.out.get(&l)) {
            return Some(rows.iter().cloned().collect());
        }
        if let Some(ids) = self.sets.get(name) {
            let rows: BTreeSet<Vec<u32>> = ids.iter().map(|&i| vec![i]).collect();
            return Some(rows.into_iter().collect());
        }
        if let Some((_, rows)) = self.wide.get(name) {
            return Some(rows.iter().cloned().collect());
        }
        if let Some(&holds) = self.truths.get(name) {
            return Some(truth_rows(holds).into_iter().collect());
        }
        self.base
            .get(name)
            .map(|r| pairs_to_rows(r).into_iter().collect())
    }

    /// Run every SCC of every stratum, in order, on one cube.
    pub fn execute_plan(&mut self, plan: &ExecutionPlan) -> Result<Report, PlanRefusal> {
        // The plan's own seeds first, so intake sees them as supplied.
        self.put_plan_seeds(plan)?;
        // Boundary: intern the data relations, once.
        self.intern(plan)?;
        // A report from another program is named as such before its seed.
        self.demanded(plan)?;
        let derived: BTreeSet<&str> = plan
            .rules_by_scc
            .iter()
            .flatten()
            .map(|r| r.head.as_str())
            .collect();
        if let Some(r) = plan.magic.relations.iter().find(|r| {
            !derived.contains(r.name.as_str())
                && !self.sets.contains_key(&r.name)
                && !self.base.contains_key(&r.name)
        }) {
            return Err(PlanRefusal::MagicSeedMissing(r.name.clone()));
        }
        // Rows of another width than the plan's would leave the relation empty
        // under another name.
        for (rel, name) in &self.registered {
            let Some(&k) = plan.rel_arities.get(rel) else {
                continue;
            };
            let wrong = self.truths.contains_key(name) && k != 0
                || self.sets.contains_key(name) && k != 1
                || self.base.contains_key(name) && k != 2
                || self.wide.get(name).is_some_and(|(width, rows)| {
                    *width != k || k <= 2 || rows.iter().any(|r| r.len() != k)
                });
            if wrong {
                return Err(PlanRefusal::RowWidth(name.clone()));
            }
        }
        // The wide relations read by a body that does more than project them.
        let joined: BTreeSet<Label> = {
            let mut read = BTreeSet::new();
            for rule in plan.rules_by_scc.iter().flatten() {
                let plain = match &rule.body {
                    RirNode::Project { input, .. } => input.as_ref(),
                    other => other,
                };
                if !matches!(plain, RirNode::Scan { .. }) {
                    rule.body.visit_referenced_relations(&mut |rel| {
                        read.insert(rel);
                    });
                }
            }
            read.iter()
                .filter(|rel| plan.rel_arities.get(*rel).is_some_and(|&k| k > 2))
                .filter_map(|rel| self.labels.get(rel).copied())
                .collect()
        };
        let none: &[(u32, u32)] = &[];
        let base: Vec<(Label, &[(u32, u32)])> = self
            .base
            .iter()
            .map(|(n, r)| (n, r.as_slice()))
            .chain(self.empty.iter().map(|n| (n, none)))
            .filter_map(|(n, r)| self.vocab.index_of(n).map(|l| (l, r)))
            .collect();
        let rels: Vec<&[(u32, u32)]> = base.iter().map(|(_, r)| *r).collect();
        let mut ids: Vec<u64> =
            rels.iter()
                .flat_map(|r| r.iter().flat_map(|&(a, b)| [u64::from(a), u64::from(b)]))
                .chain(self.sets.values().flatten().map(|&i| u64::from(i)))
                .chain(self.wide.values().flat_map(|(_, rows)| {
                    rows.iter().flat_map(|r| r.iter().map(|&i| u64::from(i)))
                }))
                .collect();
        ids.sort_unstable();
        ids.dedup();
        if !joined.is_empty() {
            // A row of a joined wide relation is named by a position, so the
            // tile is filled with ids nothing else uses. They occur in row
            // columns only, which no head reads.
            let used: BTreeSet<u64> = ids.iter().copied().collect();
            let free = (0..=u64::from(u32::MAX))
                .rev()
                .filter(|i| !used.contains(i));
            ids.extend(free.take(Width::W256.positions().saturating_sub(ids.len())));
        }
        let map = LocalMap::prepare(Width::W256, &ids).map_err(|_| PlanRefusal::Domain)?;
        let mut table = MapTable::new(1, 1);
        table.advance(1, 1, vec![(TILE, Some(map))]);
        let cube = Cube::new(&table, &table.seal(), TILE, &rels).map_err(PlanRefusal::Cube)?;
        let mut store = Store {
            cube,
            table,
            recipes: HashMap::new(),
            binary: HashMap::new(),
            deferred: HashMap::new(),
            exprs: HashMap::new(),
            arity: plan.rel_arities.clone(),
            truths: HashMap::new(),
            columns: plan
                .rel_arities
                .iter()
                .filter_map(|(rel, &k)| self.labels.get(rel).map(|l| (*l, k)))
                .collect(),
            wide: plan
                .rel_arities
                .iter()
                .filter(|&(_, &k)| k > 2)
                .filter_map(|(rel, &k)| self.labels.get(rel).map(|l| (*l, k)))
                .collect(),
            joined,
            by_row: HashMap::new(),
            singletons: HashMap::new(),
            negated: HashMap::new(),
            values: HashMap::new(),
            universe: None,
        };
        let mut constants = BTreeSet::new();
        for rule in plan.rules_by_scc.iter().flatten() {
            filter_constants(&rule.body, &mut constants);
        }
        for v in constants {
            let known = [v];
            let member = ids.contains(&u64::from(v));
            let set = store
                .cube
                .add_set(&store.table, if member { &known } else { &[] })
                .map_err(PlanRefusal::Cube)?;
            store.singletons.insert(v, set);
        }
        let mut reingested: Vec<(Label, String)> = Vec::new();
        // One-column relations: stored sets, and the expressions of the
        // heads routed so far (`store.exprs`).
        let no_ids: Vec<u32> = Vec::new();
        for (name, ids) in self
            .sets
            .iter()
            .chain(self.empty_sets.iter().map(|n| (n, &no_ids)))
        {
            if let Some(l) = self.vocab.index_of(name) {
                let id = store
                    .cube
                    .add_set(&store.table, ids)
                    .map_err(PlanRefusal::Cube)?;
                store.exprs.insert(l, SetExpr::Set(id));
            }
        }
        // The plan records no arity for a head nobody declares or reads; its
        // rules' bodies have it.
        for rule in plan.rules_by_scc.iter().flatten() {
            let Some(l) = self.vocab.index_of(&rule.head) else {
                continue;
            };
            if let Entry::Vacant(unknown) = store.columns.entry(l) {
                let known = |rel: RelId| plan.rel_arities.get(&rel).copied();
                if let Some(k) = ground::width(&rule.body, &known) {
                    unknown.insert(k);
                }
            }
        }
        // Zero-column relations: stated, or false when no rule derives them.
        // A derived one gets its truth when its component ran.
        for (l, _) in store.columns.iter().filter(|(_, &k)| k == 0) {
            let name = self.vocab.label(*l).unwrap_or_default();
            match self.truths.get(name) {
                Some(&holds) => store.truths.insert(*l, holds),
                None if !derived.contains(name) => store.truths.insert(*l, false),
                None => None,
            };
        }
        let arity = |rel: RelId| plan.rel_arities.get(&rel).copied();
        let mut routed: Vec<(Label, sets::Route)> = Vec::new();
        let mut continued: Vec<Label> = Vec::new();
        let mut current: HashMap<Label, u32> = base
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i as u32))
            .collect();
        // Wide base relations: the rows given, or none.
        let no_rows = Rows::new();
        let given = self.wide.iter().map(|(n, (k, rows))| (n, *k, rows));
        let unsupplied = self.empty_wide.iter().map(|(n, &k)| (n, k, &no_rows));
        for (name, k, rows) in given.chain(unsupplied) {
            let Some(l) = self
                .vocab
                .index_of(name)
                .filter(|_| !derived.contains(name.as_str()))
            else {
                continue;
            };
            store.wide.insert(l, k);
            if let Some(id) = store.add_head(l, rows).map_err(PlanRefusal::Cube)? {
                store.index_rows(l, id, rows).map_err(PlanRefusal::Cube)?;
                current.insert(l, id);
            }
        }
        let sccs = self.resolve_sccs(plan);
        // Heads outside the caller's demand, minus heads a host put facts for.
        let undemanded: BTreeSet<Label> = match &self.demanded(plan)? {
            None => BTreeSet::new(),
            Some(d) => sccs
                .iter()
                .filter(|scc| !scc.recursive)
                .flat_map(|scc| scc.rules.iter().map(|(h, _)| *h))
                .filter(|h| {
                    let name = self.vocab.label(*h).unwrap_or_default();
                    !d.contains(name) && !self.base.contains_key(name)
                })
                .collect(),
        };
        let mut undecoded: BTreeSet<Label> = BTreeSet::new();

        // Execution: codebook labels and cube ids only.
        let mut ran: Vec<Label> = Vec::new();
        let mut refused: Vec<(Label, Refusal)> = Vec::new();
        let mut rounds = 0;
        let mut produced: BTreeMap<Label, Rows> = BTreeMap::new();
        // Heads whose SCC was refused. Every arity-2 relation has an empty
        // stand-in in the cube, so a reader of a refused head would run over
        // that stand-in and report a wrong answer as ran: refuse it instead.
        let mut refused_heads: BTreeSet<Label> = BTreeSet::new();
        for scc in &sccs {
            // A recursive SCC reads its inputs as relations: recursion is not
            // composed with recipes.
            if scc.recursive {
                let reads: Vec<Label> = store
                    .deferred
                    .keys()
                    .copied()
                    .filter(|l| self.reads_any(scc, &BTreeSet::from([*l])).is_some())
                    .collect();
                for l in reads {
                    let id = Self::reingest(&mut store, &mut produced, &mut undecoded, l)?;
                    current.insert(l, id);
                    reingested.push((l, "read by a recursive SCC".to_string()));
                }
            }
            // Rows a host put for a member of this SCC (facts of a derived
            // predicate) are part of its answer.
            let put: BTreeMap<Label, Rows> = scc
                .members
                .iter()
                .filter_map(|m| {
                    let name = self.vocab.label(*m)?;
                    let rows = match (self.sets.get(name), self.wide.get(name)) {
                        (Some(ids), _) => ids.iter().map(|&i| vec![i]).collect(),
                        (None, Some((_, rows))) => rows.clone(),
                        (None, None) => pairs_to_rows(self.base.get(name)?),
                    };
                    Some((*m, rows))
                })
                .collect();
            let outcome = loop {
                let holding: BTreeSet<Label> = store.values.keys().copied().collect();
                let valued = self.reads_any(scc, &holding);
                // The atoms with no free variable go first: what is left is
                // an ordinary SCC, or the truth of a zero-column head.
                let grounded = match self.reads_any(scc, &refused_heads) {
                    Some(l) => Err(Refusal::ReadsRefused(l)),
                    None if valued.is_some() => Ok(Grounded::Rules(
                        scc.rules
                            .iter()
                            .map(|&(h, b)| (h, Cow::Borrowed(b)))
                            .collect(),
                    )),
                    None => self.ground_scc(&mut store, &current, scc),
                };
                let grounded = grounded.and_then(|g| {
                    if let (Grounded::Rules(rules), None) = (&g, valued) {
                        for (_, body) in rules {
                            let counted = count::counted(body).and_then(Result::ok);
                            let body = counted.as_ref().map_or(body.as_ref(), |c| &c.body);
                            self.prepare_negated(&mut store, &current, &scc.members, body)?;
                        }
                    }
                    Ok(g)
                });
                let rules: Vec<(Label, &RirNode)> = match &grounded {
                    Ok(Grounded::Rules(rules)) => {
                        rules.iter().map(|(h, b)| (*h, b.as_ref())).collect()
                    }
                    _ => Vec::new(),
                };
                let scc = &Scc {
                    members: scc.members.clone(),
                    rules,
                    recursive: scc.recursive,
                };
                let outcome = if let Err(e) = grounded {
                    Err(e)
                } else if let Ok(Grounded::Truth(h, holds)) = grounded {
                    Ok(BTreeMap::from([(h, truth_rows(holds))]))
                } else if scc.rules.is_empty() {
                    // A false atom in every rule: only stored facts are left.
                    Ok(scc
                        .members
                        .iter()
                        .map(|m| (*m, put.get(m).cloned().unwrap_or_default()))
                        .collect())
                } else if let (Some(l), true) = (valued, scc.recursive) {
                    Err(Refusal::ReadsValue(l))
                } else if valued.is_some()
                    || !scc.recursive && scc.rules.iter().any(|(_, b)| count::counted(b).is_some())
                {
                    self.value_scc(&mut store, &current, &scc.rules, &produced, valued)
                        .map(|mut heads| {
                            for (m, rows) in &put {
                                heads.entry(*m).or_default().extend(rows.iter().cloned());
                            }
                            heads
                        })
                } else if let Some((route, heads)) =
                    // The set route reads relations by id, so it must not see
                    // a recipe head; a rule reading one takes the paths
                    // below, which substitute the recipes or add the head.
                    self.route(scc, &store.exprs, &store.live(&current), &arity)
                {
                    // Download each head's answer; keep its expression, not the
                    // mask, for later readers.
                    let mut out = BTreeMap::new();
                    let mut failed = None;
                    for (h, e) in heads {
                        match store.cube.set_mask(&store.table, &e) {
                            Ok(mask) => {
                                out.insert(h, mask_rows(&store, &mask));
                                store.exprs.insert(h, e);
                                routed.push((h, route));
                            }
                            Err(e) => failed = Some(Refusal::Cube(e)),
                        }
                    }
                    match failed {
                        Some(r) => Err(r),
                        None => Ok(out),
                    }
                } else if scc.recursive {
                    // Not routed: a member's stored facts are not its whole
                    // answer, so no later rule may read them as the head.
                    for m in &scc.members {
                        store.exprs.remove(m);
                    }
                    match self.continuation(&store, &current, scc, &put) {
                        Some(c) => {
                            continued.push(c.member());
                            self.run_continuation(&mut store, &current, &c, &mut rounds)
                        }
                        None => self.recursive_scc(&mut store, &current, scc, &put, &mut rounds),
                    }
                } else {
                    self.plain_scc(&mut store, &current, scc, &undemanded, &mut undecoded)
                        .map(|mut heads| {
                            for (m, rows) in &put {
                                heads.entry(*m).or_default().extend(rows.iter().cloned());
                            }
                            heads
                        })
                };
                // A rule that cannot substitute a deferred head reads it as a
                // relation: add it, and run the SCC again.
                let (l, why) = match &outcome {
                    Err(Refusal::Deferred(l, why)) => (*l, why.clone()),
                    Err(Refusal::NotBinary(l)) if store.deferred.contains_key(l) => (
                        *l,
                        "read by a rule the cube's walk does not take".to_string(),
                    ),
                    _ => break outcome,
                };
                let id = Self::reingest(&mut store, &mut produced, &mut undecoded, l)?;
                current.insert(l, id);
                reingested.push((l, why));
            };
            match outcome {
                Ok(heads) => {
                    ran.extend(scc.rules.iter().map(|(h, _)| *h));
                    for (head, rows) in heads {
                        if store.values.contains_key(&head) {
                            produced.insert(head, rows);
                            continue;
                        }
                        match store.width_of(head) {
                            Some(0) => {
                                store.truths.insert(head, !rows.is_empty());
                                produced.insert(head, rows);
                                continue;
                            }
                            // A one-column head that no expression names is
                            // stored, facts included, for later rules.
                            Some(1) if !routed.iter().any(|(h, _)| *h == head) => {
                                let ids: Vec<u32> = rows.iter().map(|r| r[0]).collect();
                                let id = store
                                    .cube
                                    .add_set(&store.table, &ids)
                                    .map_err(PlanRefusal::Cube)?;
                                store.exprs.insert(head, SetExpr::Set(id));
                                produced.insert(head, rows);
                                continue;
                            }
                            _ => {}
                        }
                        // Recipes hold the rules alone: a head with stated facts
                        // is read by its rows.
                        if put.contains_key(&head) {
                            store.recipes.remove(&head);
                        }
                        // A non-recursive derived binary head whose every rule
                        // is a recipe, with no facts put for it, stays a recipe.
                        let recipes = if scc.recursive || put.contains_key(&head) {
                            None
                        } else {
                            store.binary.get(&head).cloned().flatten()
                        };
                        if let Some(list) = recipes {
                            store.deferred.insert(head, list);
                        } else if let Some(id) =
                            store.add_head(head, &rows).map_err(PlanRefusal::Cube)?
                        {
                            store
                                .index_rows(head, id, &rows)
                                .map_err(PlanRefusal::Cube)?;
                            current.insert(head, id);
                        }
                        if !undecoded.contains(&head) {
                            produced.insert(head, rows);
                        }
                    }
                }
                Err(reason) => {
                    refused_heads.extend(scc.rules.iter().map(|(h, _)| *h));
                    refused.extend(scc.rules.iter().map(|(h, _)| (*h, reason.clone())));
                }
            }
        }
        self.out = produced;

        // Boundary: labels to names, through the codebook.
        let name = |l: &Label| self.vocab.label(*l).unwrap_or_default().to_string();
        Ok(Report {
            ran: ran.iter().map(name).collect(),
            refused: refused
                .iter()
                .map(|(h, r)| (name(h), self.describe(r)))
                .collect(),
            rounds,
            stats: store.cube.stats(),
            routed: routed
                .iter()
                .map(|(h, r)| (name(h), r.name().to_string()))
                .collect(),
            reingested: reingested
                .iter()
                .map(|(h, why)| (name(h), why.clone()))
                .collect(),
            recipes: {
                let mut kept: Vec<String> = store.deferred.keys().map(name).collect();
                kept.sort();
                kept
            },
            undecoded: {
                let mut v: Vec<String> = undecoded.iter().map(name).collect();
                v.sort();
                v
            },
            continued: continued.iter().map(name).collect(),
        })
    }

    /// A refusal's text, with labels written as names.
    fn describe(&self, r: &Refusal) -> String {
        match r {
            Refusal::NotBinary(l) => match self.vocab.label(*l) {
                Some(n) => format!("`{n}` is not a binary relation in the cube"),
                None => r.to_string(),
            },
            Refusal::NotASet(l) => match self.vocab.label(*l) {
                Some(n) => format!("`{n}` is a one-column atom with no cube set"),
                None => r.to_string(),
            },
            Refusal::ReadsValue(l) => match self.vocab.label(*l) {
                Some(n) => format!("`{n}` holds counts, read other than as rows"),
                None => r.to_string(),
            },
            Refusal::NegatedMember(l) => match self.vocab.label(*l) {
                Some(n) => format!("negates `{n}`, a member of its own recursive SCC"),
                None => r.to_string(),
            },
            Refusal::RecursiveTruth(l) => match self.vocab.label(*l) {
                Some(n) => format!("`{n}` is a zero-column member of a recursive SCC"),
                None => r.to_string(),
            },
            Refusal::NoTruth(l) => match self.vocab.label(*l) {
                Some(n) => format!("`{n}` is a zero-column atom with no truth"),
                None => r.to_string(),
            },
            Refusal::ReadsRefused(l) => match self.vocab.label(*l) {
                Some(n) => format!("reads refused relation `{n}`"),
                None => r.to_string(),
            },
            other => other.to_string(),
        }
    }

    /// Intern every relation into a fresh codebook: the relations given
    /// rows, the registered ones, then the heads the plan derives. Registered
    /// binary relations nobody supplied are given no rows: they are empty.
    fn intern(&mut self, plan: &ExecutionPlan) -> Result<(), PlanRefusal> {
        let mut vocab = Codebook::new();
        // Names the XLOG lens lists are behaviour: addressed, not interned.
        self.words = self
            .registered
            .iter()
            .filter_map(|(rel, name)| word_of(name).map(|w| (*rel, w)))
            .collect();
        let mut registered: Vec<(&RelId, &String)> = self
            .registered
            .iter()
            .filter(|(rel, _)| !self.words.contains_key(*rel))
            .collect();
        registered.sort();
        let heads = plan
            .rules_by_scc
            .iter()
            .flatten()
            .map(|r| &r.head)
            .filter(|h| word_of(h).is_none());
        let names = self
            .base
            .keys()
            .chain(self.sets.keys())
            .chain(self.truths.keys())
            .chain(self.wide.keys())
            .chain(registered.iter().map(|(_, n)| *n))
            .chain(heads);
        for name in names {
            vocab.intern(name).ok_or(PlanRefusal::Vocabulary)?;
        }
        // A derived head never gets an empty stand-in: a reader would read
        // it instead of the head's rows.
        let derived: BTreeSet<&String> = plan
            .rules_by_scc
            .iter()
            .flatten()
            .map(|r| &r.head)
            .collect();
        self.empty_sets = registered
            .iter()
            .filter(|(rel, name)| {
                plan.rel_arities.get(*rel) == Some(&1)
                    && !derived.contains(name)
                    && !self.sets.contains_key(*name)
                    && !self.base.contains_key(*name)
            })
            .map(|(_, name)| (*name).clone())
            .collect();
        self.empty_wide = registered
            .iter()
            .filter_map(|(rel, name)| Some((*name, *plan.rel_arities.get(*rel)?)))
            .filter(|(name, k)| {
                *k > 2 && !derived.contains(*name) && !self.wide.contains_key(*name)
            })
            .map(|(name, k)| (name.clone(), k))
            .collect();
        self.empty = registered
            .iter()
            .filter(|(rel, name)| {
                plan.rel_arities.get(*rel) == Some(&2) && !self.base.contains_key(*name)
            })
            .map(|(_, name)| (*name).clone())
            .collect();
        self.labels = self
            .registered
            .iter()
            .filter_map(|(rel, name)| vocab.index_of(name).map(|l| (*rel, l)))
            .collect();
        self.vocab = vocab;
        Ok(())
    }

    /// The label of a relation a body reads.
    fn label(&self, rel: RelId) -> Result<Label, Refusal> {
        self.labels
            .get(&rel)
            .copied()
            .ok_or_else(|| match self.words.get(&rel) {
                Some(w) => Refusal::Behaviour(*w),
                None => Refusal::Unregistered(rel),
            })
    }

    /// The plan's SCCs in stratum order, with heads and members as ids.
    fn resolve_sccs<'p>(&self, plan: &'p ExecutionPlan) -> Vec<Scc<'p>> {
        let id = |n: &String| self.vocab.index_of(n);
        plan.strata
            .iter()
            .flat_map(|s| s.sccs.iter())
            .filter_map(|&scc| {
                let rules = plan.rules_by_scc.get(scc as usize)?;
                if rules.is_empty() {
                    return None;
                }
                let info = plan.sccs.get(scc as usize);
                Some(Scc {
                    members: info
                        .map(|s| s.predicates.iter().filter_map(id).collect())
                        .unwrap_or_default(),
                    rules: rules
                        .iter()
                        .filter_map(|r: &CompiledRule| id(&r.head).map(|h| (h, &r.body)))
                        .collect(),
                    recursive: info.is_some_and(|s| s.is_recursive),
                })
            })
            .collect()
    }

    /// The first relation in `labels` that a rule of `scc` reads.
    fn reads_any(&self, scc: &Scc<'_>, labels: &BTreeSet<Label>) -> Option<Label> {
        let mut hit = None;
        for (_, body) in &scc.rules {
            body.visit_referenced_relations(&mut |rel| {
                if hit.is_none() {
                    hit = self
                        .labels
                        .get(&rel)
                        .copied()
                        .filter(|l| labels.contains(l));
                }
            });
        }
        hit
    }

    /// Every rule of a non-recursive SCC, once.
    fn plain_scc(
        &self,
        store: &mut Store,
        current: &HashMap<Label, u32>,
        scc: &Scc<'_>,
        undemanded: &BTreeSet<Label>,
        undecoded: &mut BTreeSet<Label>,
    ) -> Result<BTreeMap<Label, Rows>, Refusal> {
        let resolve = |l: Label, _: usize| lookup(current, l);
        let mut heads: BTreeMap<Label, Rows> = BTreeMap::new();
        let mut recipes: HashMap<Label, Option<Vec<Recipe>>> = HashMap::new();
        // An undemanded head whose every rule is a binary recipe is never
        // built as rows: it is kept as its recipes.
        let mut lazy: BTreeMap<Label, Vec<Recipe>> = BTreeMap::new();
        for head in scc
            .rules
            .iter()
            .map(|(h, _)| *h)
            .filter(|h| undemanded.contains(h))
        {
            if lazy.contains_key(&head) {
                continue;
            }
            let mut list = Vec::new();
            let all = scc
                .rules
                .iter()
                .filter(|(h, _)| *h == head)
                .all(|(_, body)| match self.recipes(store, &resolve, body) {
                    Ok(rs) if !rs.is_empty() && rs.iter().all(|r| r.head.len() == 2) => {
                        list.extend(rs);
                        true
                    }
                    _ => false,
                });
            if all {
                lazy.insert(head, list);
            }
        }
        for (head, list) in lazy {
            heads.entry(head).or_default();
            store.binary.insert(head, Some(list));
            undecoded.insert(head);
        }
        for (head, body) in &scc.rules {
            if undecoded.contains(head) {
                continue;
            }
            if let Some(e) = self.rule_set(store, current, &scc.members, body) {
                let mask = store
                    .cube
                    .set_mask(&store.table, &e)
                    .map_err(Refusal::Cube)?;
                heads
                    .entry(*head)
                    .or_default()
                    .extend(mask_rows(store, &mask));
                continue;
            }
            let rows = self.rule(store, &resolve, body)?;
            let width = rows.first().map(Vec::len).or_else(|| self.body_width(body));
            if width.is_some_and(|w| w >= 2) {
                let found = self.recipes(store, &resolve, body).ok();
                let slot = recipes.entry(*head).or_insert_with(|| Some(Vec::new()));
                match (slot.as_mut(), found) {
                    (Some(list), Some(rs)) => list.extend(rs),
                    _ => *slot = None,
                }
            }
            heads.entry(*head).or_default().extend(rows);
        }
        for (head, list) in recipes {
            let wide = list
                .as_ref()
                .and_then(|l| l.first())
                .map_or_else(
                    || heads.get(&head).and_then(|r| r.first()).map(Vec::len),
                    |r| Some(r.head.len()),
                )
                .is_some_and(|w| w > 2);
            if wide {
                store.recipes.insert(head, list);
            } else {
                store.binary.insert(head, list);
            }
        }
        Ok(heads)
    }

    /// Semi-naive evaluation of a recursive SCC (see the module docs).
    /// Terminates: every row is a pair over the map's ids, and a round that
    /// adds no row ends the loop.
    fn recursive_scc(
        &self,
        store: &mut Store,
        outer: &HashMap<Label, u32>,
        scc: &Scc<'_>,
        put: &BTreeMap<Label, Rows>,
        rounds: &mut usize,
    ) -> Result<BTreeMap<Label, Rows>, Refusal> {
        // Rows put for a member, and rules reading no SCC member, seed the
        // first delta; the others are recursive, with the positions of their
        // SCC atoms.
        let mut delta: BTreeMap<Label, Rows> = put.clone();
        let mut recursive: Vec<(Label, &RirNode, Vec<usize>)> = Vec::new();
        for (head, body) in &scc.rules {
            let atoms = atoms(body)?
                .into_iter()
                .map(|rel| self.label(rel))
                .collect::<Result<Vec<_>, _>>()?;
            let inside: Vec<usize> = (0..atoms.len())
                .filter(|&i| scc.members.contains(&atoms[i]))
                .collect();
            if inside.is_empty() {
                let resolve = |l: Label, _: usize| lookup(outer, l);
                let rows = self.rule(store, &resolve, body)?;
                delta.entry(*head).or_default().extend(rows);
            } else {
                recursive.push((*head, *body, inside));
            }
        }

        let mut full: BTreeMap<Label, Rows> =
            scc.members.iter().map(|m| (*m, Rows::new())).collect();
        let mut current = outer.clone();
        loop {
            // Keep only rows the full relation lacks; fold them in.
            let mut delta_ids: HashMap<Label, u32> = HashMap::new();
            let mut grew = false;
            for m in &scc.members {
                let new: Rows = delta
                    .remove(m)
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|r| !full[m].contains(r))
                    .collect();
                grew |= !new.is_empty();
                full.get_mut(m)
                    .expect("every member has a full relation")
                    .extend(new.iter().cloned());
                let add = |store: &mut Store, rows: &Rows| {
                    store
                        .add_head(*m, rows)
                        .map_err(Refusal::Cube)?
                        .ok_or(Refusal::NotBinary(*m))
                };
                delta_ids.insert(*m, add(store, &new)?);
                current.insert(*m, add(store, &full[m])?);
            }
            if !grew {
                return Ok(full);
            }
            *rounds += 1;
            for (head, body, inside) in &recursive {
                for &at in inside {
                    let resolve = |l: Label, pos: usize| {
                        if pos == at {
                            lookup(&delta_ids, l)
                        } else {
                            lookup(&current, l)
                        }
                    };
                    let rows = self.rule(store, &resolve, body)?;
                    delta.entry(*head).or_default().extend(rows);
                }
            }
        }
    }

    fn rule(
        &self,
        store: &mut Store,
        resolve: &Resolve<'_>,
        body: &RirNode,
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        // A body reading behaviour is refused as such, whatever its shape:
        // the reason must not depend on which shape check runs first.
        let mut word = None;
        body.visit_referenced_relations(&mut |rel| {
            word = word.or_else(|| self.words.get(&rel).copied());
        });
        if let Some(w) = word {
            return Err(Refusal::Behaviour(w));
        }
        // A body naming a deferred head runs as recipes, substituting it.
        let leaves = atoms(body).unwrap_or_default();
        if let Some(&first) = leaves
            .iter()
            .filter_map(|r| self.label(*r).ok())
            .find(|l| store.deferred.contains_key(l))
            .as_ref()
        {
            return self
                .recipes(store, resolve, body)
                .and_then(|rs| Self::run_recipes(store, &rs))
                .map_err(|e| Refusal::Deferred(first, self.describe(&e)));
        }
        // So does a body with a negated atom.
        let arity = |rel: RelId| store.arity.get(&rel).copied().unwrap_or(2);
        if flatten_body(body, &arity).is_ok_and(|f| !f.negated.is_empty()) {
            let rs = self.recipes(store, resolve, body)?;
            return Self::run_recipes(store, &rs);
        }
        // A join with a one-column atom is a semijoin: the body runs as a
        // recipe, the atom restricting its variable (a magic-set seed
        // is such an atom).
        // So does a join with a wide atom, whose row is a variable of its own.
        let unary = |r: &RelId| store.arity.get(r) == Some(&1);
        let wide = |r: &RelId| store.arity.get(r).is_some_and(|&k| k > 2);
        if (leaves.iter().any(unary) && !leaves.iter().all(unary)
            || leaves.len() > 1 && leaves.iter().any(wide))
            && matches!(
                body,
                RirNode::ChainJoin { .. } | RirNode::MultiWayJoin { .. } | RirNode::Project { .. }
            )
        {
            let rs = self.recipes(store, resolve, body)?;
            return Self::run_recipes(store, &rs);
        }
        // A filter `single` does not read (`!=`, several conditions) is a
        // recipe too.
        let filter = match body {
            RirNode::Project { input, .. } => input.as_ref(),
            other => other,
        };
        if let RirNode::Filter { input, predicate } = filter {
            if matches!(input.as_ref(), RirNode::Scan { .. })
                && eq_cols(predicate).is_none()
                && eq_const(predicate).is_err()
                && Conjuncts::of(predicate).is_ok()
            {
                let rs = self.recipes(store, resolve, body)?;
                return Self::run_recipes(store, &rs);
            }
        }
        match body {
            RirNode::Scan { .. } | RirNode::Filter { .. } => self.single(store, resolve, body),
            // Two columns of a wide relation kept as recipes: run them. A
            // wide head with no recipes, or a projection keeping another
            // number of columns, reads the head's n-ary relation below.
            RirNode::Project { input, columns }
                if columns.len() == 2
                    && matches!(input.as_ref(), RirNode::Scan { rel }
                    if self.label(*rel).is_ok_and(|l| {
                        store.recipes.get(&l).and_then(Option::as_ref).is_some_and(|rs| {
                            // Two columns of one variable are read as rows.
                            let at = |r: &Recipe, i: usize| match &columns[i] {
                                ProjectExpr::Column(c) => r.head.get(*c).copied(),
                                _ => None,
                            };
                            rs.iter().all(|r| at(r, 0) != at(r, 1))
                        })
                    })) =>
            {
                let RirNode::Scan { rel } = input.as_ref() else {
                    unreachable!("matched above")
                };
                self.unfold(store, self.label(*rel)?, columns)
            }
            // A join under `col != col`: one recipe, run where it stands.
            RirNode::Project { input, .. }
                if matches!(input.as_ref(), RirNode::Filter { input, .. }
                    if matches!(input.as_ref(), RirNode::Join { .. })) =>
            {
                let rs = self.recipes(store, resolve, body)?;
                Self::run_recipes(store, &rs)
            }
            RirNode::Project { input, columns }
                if matches!(
                    input.as_ref(),
                    RirNode::Scan { .. } | RirNode::Filter { .. }
                ) =>
            {
                // The projected relation's width: two, or an n-ary head's.
                let scanned = match input.as_ref() {
                    RirNode::Filter { input, .. } => input.as_ref(),
                    other => other,
                };
                let width = match scanned {
                    RirNode::Scan { rel } => {
                        let id = resolve(self.label(*rel)?, 0)?;
                        store.width(id).map_err(Refusal::Cube)?
                    }
                    _ => 2,
                };
                let cols = columns
                    .iter()
                    .map(|c| match c {
                        ProjectExpr::Column(i) if *i < width => Ok(*i),
                        _ => Err(Refusal::OutputColumn),
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(self
                    .single(store, resolve, input)?
                    .into_iter()
                    .map(|row| cols.iter().map(|&i| row[i]).collect())
                    .collect())
            }
            // A multi-way join is one conjunctive body: its recipe runs on the
            // cube's own walk over the lent pair planes.
            RirNode::MultiWayJoin { .. } => {
                let rs = self.recipes(store, resolve, body)?;
                Self::run_recipes(store, &rs)
            }
            RirNode::ChainJoin {
                left,
                right,
                left_key,
                right_key,
                output_columns,
                ..
            } => self.join(
                store,
                resolve,
                (left, *left_key),
                (right, *right_key),
                output_columns,
            ),
            RirNode::Project { input, columns } => match input.as_ref() {
                RirNode::Join {
                    left,
                    right,
                    left_keys,
                    right_keys,
                    join_type: JoinType::Inner,
                } if left_keys.len() == 1 && right_keys.len() == 1 => self.join(
                    store,
                    resolve,
                    (left, left_keys[0]),
                    (right, right_keys[0]),
                    columns,
                ),
                // A join on several keys (a correlated demand, `edge(X, Y),
                // magic(X, Y)`) or a join tree: one conjunctive body, run by
                // the same flattening as a multi-way fallback.
                RirNode::Join { .. } => {
                    let rs = self.recipes(store, resolve, body)?;
                    Self::run_recipes(store, &rs)
                }
                other => Err(Refusal::ProjectOver(kind(other))),
            },
            other => Err(Refusal::Body(kind(other))),
        }
    }

    /// A single relation's rows, optionally restricted by `col == const`:
    /// a cube scan (bound for a constant), read in place by
    /// `Cube::materialize_view`. No second copy of the relation exists.
    /// `col == col` keeps the decoded cells whose columns agree: the cube
    /// has no diagonal view yet.
    fn single(
        &self,
        store: &mut Store,
        resolve: &Resolve<'_>,
        node: &RirNode,
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        let (rel, keep) = match node {
            RirNode::Scan { rel } => (*rel, Keep::All),
            RirNode::Filter { input, predicate } => match input.as_ref() {
                // `r(V,V)`: a repeated variable compiles to `col0 == col1`.
                RirNode::Scan { rel } => match eq_cols(predicate) {
                    Some((a, b)) => (*rel, Keep::Diagonal(a, b)),
                    None => {
                        let (col, v) = eq_const(predicate)?;
                        (*rel, Keep::Const(col, v))
                    }
                },
                other => return Err(Refusal::FilterOver(kind(other))),
            },
            other => return Err(Refusal::Body(kind(other))),
        };
        if store.arity.get(&rel) == Some(&1) {
            // A one-column relation: its set.
            let l = self.label(rel)?;
            if !keep.in_width(1) {
                return Err(Refusal::FilterColumn);
            }
            let set = store.exprs.get(&l).ok_or(Refusal::NotASet(l))?;
            let mask = store
                .cube
                .set_mask(&store.table, set)
                .map_err(Refusal::Cube)?;
            return Ok(mask_rows(store, &mask)
                .into_iter()
                .filter(|row| keep.holds(row))
                .collect());
        }
        let id = resolve(self.label(rel)?, 0)?;
        if id & WIDE != 0 {
            // An n-ary relation: its rows, filtered at the edge.
            let width = store.width(id).map_err(Refusal::Cube)?;
            if !keep.in_width(width) {
                return Err(Refusal::FilterColumn);
            }
            return Ok(store
                .cube
                .materialize_nary(&store.table, id & !WIDE)
                .map_err(Refusal::Cube)?
                .into_iter()
                .map(|row| row.into_iter().map(|g| g as u32).collect::<Vec<u32>>())
                .filter(|row| keep.holds(row))
                .collect());
        }
        if !keep.in_width(2) {
            return Err(Refusal::FilterColumn);
        }
        let scan = store.cube.scan(id).map_err(Refusal::Cube)?;
        let view = match keep {
            Keep::Const(col, v) => store
                .cube
                .bind(&store.table, scan, col as u8, v)
                .map_err(Refusal::Cube)?,
            Keep::All | Keep::Diagonal(..) => scan,
        };
        Ok(store
            .cube
            .materialize_view(&store.table, view)
            .map_err(Refusal::Cube)?
            .into_iter()
            .map(|(a, b)| vec![a as u32, b as u32])
            .filter(|row| keep.holds(row))
            .collect())
    }

    fn side(
        &self,
        resolve: &Resolve<'_>,
        pos: usize,
        node: &RirNode,
        key: usize,
    ) -> Result<Side, Refusal> {
        match node {
            RirNode::Scan { rel } => Ok(Side {
                rel: resolve(self.label(*rel)?, pos)?,
                bound: None,
            }),
            RirNode::Filter { input, predicate } => {
                let RirNode::Scan { rel } = input.as_ref() else {
                    return Err(Refusal::FilterOver(kind(input)));
                };
                let (col, v) = eq_const(predicate)?;
                if col == key || col > 1 {
                    return Err(Refusal::BoundOnJoinColumn);
                }
                Ok(Side {
                    rel: resolve(self.label(*rel)?, pos)?,
                    bound: Some((col, v)),
                })
            }
            other => Err(Refusal::JoinSide(kind(other))),
        }
    }

    fn view(store: &mut Store, side: Side) -> Result<View, Refusal> {
        let scan = store.cube.scan(side.rel).map_err(Refusal::Cube)?;
        match side.bound {
            None => Ok(scan),
            Some((col, v)) => store
                .cube
                .bind(&store.table, scan, col as u8, v)
                .map_err(Refusal::Cube),
        }
    }

    fn join(
        &self,
        store: &mut Store,
        resolve: &Resolve<'_>,
        (left, lk): (&RirNode, usize),
        (right, rk): (&RirNode, usize),
        columns: &[ProjectExpr],
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        if lk > 1 || rk > 1 {
            return Err(Refusal::JoinKey);
        }
        let cols = columns
            .iter()
            .map(|c| match c {
                ProjectExpr::Column(i) if *i < 4 => Ok(*i),
                _ => Err(Refusal::OutputColumn),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let l = self.side(resolve, 0, left, lk)?;
        let r = self.side(resolve, 1, right, rk)?;
        let (lv, rv) = (Self::view(store, l)?, Self::view(store, r)?);
        let j = store
            .cube
            .join(lv, lk as u8, rv, rk as u8)
            .map_err(Refusal::Cube)?;
        let rows = store
            .cube
            .materialize_rows(&store.table, j)
            .map_err(Refusal::Cube)?;
        // The join's columns are left ++ right; the cube hands back
        // (left free, key, right free).
        let at = |(lf, key, rf): (u64, u64, u64), i: usize| -> u32 {
            let v = match i {
                i if i == lk => key,
                i if i < 2 => lf,
                i if i - 2 == rk => key,
                _ => rf,
            };
            v as u32
        };
        Ok(rows
            .into_iter()
            .map(|t| cols.iter().map(|&i| at(t, i)).collect())
            .collect())
    }
}

impl CubeExecutor {
    /// A conjunctive body as recipes over cube relations: atoms in leaf
    /// order (so `resolve` sees the same positions as [`atoms`]), the
    /// variables, the distinctness pairs, and the head's variables.
    ///
    /// An atom over a deferred head is replaced by that head's recipes: the
    /// head's two variables become the atom's, its other variables fresh
    /// ones, its pairs renamed. A head with several rules is a disjunction, so
    /// the result is one recipe per choice of rule; the caller ORs them. The
    /// number of recipes and each one's variable count are checked before
    /// any is built.
    fn recipes(
        &self,
        store: &Store,
        resolve: &Resolve<'_>,
        body: &RirNode,
    ) -> Result<Vec<Recipe>, Refusal> {
        let arity = |rel: RelId| store.arity.get(&rel).copied().unwrap_or(2);
        let Flat {
            leaves,
            widths,
            class,
            distinct,
            constants,
            columns,
            negated,
        } = flatten_body(body, &arity)?;
        // Each leaf's first column in the flattened row.
        let offsets: Vec<usize> = widths
            .iter()
            .scan(0, |at, &w| {
                let o = *at;
                *at += w;
                Some(o)
            })
            .collect();
        let var = |c: usize| u8::try_from(c).map_err(|_| Refusal::Unfold("variable limit"));
        let labels = leaves
            .iter()
            .map(|r| self.label(*r))
            .collect::<Result<Vec<_>, _>>()?;
        let choices: Vec<Option<&Vec<Recipe>>> =
            labels.iter().map(|l| store.deferred.get(l)).collect();
        // Preflight: the expansion and the widest substituted body.
        let mut count = 1usize;
        let mut widest = class.iter().copied().max().map_or(0, |m| m + 1);
        for list in choices.iter().flatten() {
            count = count.saturating_mul(list.len());
            widest += list
                .iter()
                .map(|r| r.k.saturating_sub(2))
                .max()
                .unwrap_or(0);
        }
        // A wide atom binds its row too.
        widest += widths.iter().filter(|&&w| w > 2).count();
        if count > MAX_EXPANSION {
            return Err(Refusal::Unfold("expansion budget"));
        }
        if widest > MAX_BODY_VARS {
            return Err(Refusal::Unfold("variable limit"));
        }
        let k0 = class.iter().copied().max().map_or(0, |m| m + 1);
        let mut out = Vec::with_capacity(count);
        // One index per leaf into its recipes; an odometer over the choices.
        let mut pick = vec![0usize; leaves.len()];
        'combos: loop {
            let mut k = k0;
            let mut atoms = Vec::new();
            let mut restrict = Vec::new();
            let mut implied = Vec::new();
            for &(c, v) in &constants {
                let var = var(class[c])?;
                let set = *store.singletons.get(&v).ok_or(Refusal::Constant)?;
                restrict.push(Restrict {
                    var,
                    set: SetExpr::Set(set),
                });
                implied.push(var);
            }
            let mut without = Vec::new();
            for (n, columns) in &negated {
                let vars = columns
                    .iter()
                    .map(|&c| var(class[c]))
                    .collect::<Result<Vec<_>, _>>()?;
                let diagonal = matches!(vars[..], [a, b] if a == b);
                let ready = store.negated.get(&negation::key(n, diagonal));
                match (ready, &vars[..], store.universe) {
                    (Some(Negated::Set(set)), &[v, ..], Some(all)) => restrict.push(Restrict {
                        var: v,
                        set: SetExpr::and_not(SetExpr::Set(all), set.clone()),
                    }),
                    (Some(&Negated::Pair(rel)), &[a, b], _) => {
                        without.push(Without { rel, vars: [a, b] });
                    }
                    _ => return Err(Refusal::Body("negated Join")),
                }
            }
            let mut pairs = distinct
                .iter()
                .map(|&(a, b)| Ok([var(class[a])?, var(class[b])?]))
                .collect::<Result<Vec<_>, Refusal>>()?;
            for (i, label) in labels.iter().enumerate() {
                if widths[i] == 1 {
                    // A one-column atom: the semijoin of its variable with
                    // the relation's set, evaluated inside the terminal.
                    let set = store
                        .exprs
                        .get(label)
                        .cloned()
                        .ok_or(Refusal::NotASet(*label))?;
                    restrict.push(Restrict {
                        var: var(class[offsets[i]])?,
                        set,
                    });
                    continue;
                }
                if widths[i] == 0 {
                    return Err(Refusal::NoTruth(*label));
                }
                if widths[i] > 2 {
                    // A wide atom: its row is a variable, and each column a
                    // pair relation of that row and the column's value.
                    let row = var(k)?;
                    k += 1;
                    implied.push(row);
                    for (c, &rel) in store.columns_of(resolve(*label, i)?)?.iter().enumerate() {
                        atoms.push(Atom {
                            rel,
                            vars: [row, var(class[offsets[i] + c])?],
                        });
                    }
                    continue;
                }
                let (a, b) = (class[offsets[i]], class[offsets[i] + 1]);
                match choices[i] {
                    None => atoms.push(Atom {
                        rel: resolve(*label, i)?,
                        vars: [var(a)?, var(b)?],
                    }),
                    Some(list) => {
                        let r = &list[pick[i]];
                        let [h0, h1] = r.head[..] else {
                            return Err(Refusal::Unfold("a deferred head is not binary"));
                        };
                        if h0 == h1 {
                            return Err(Refusal::Unfold("repeated head variable"));
                        }
                        let mut map = vec![usize::MAX; r.k];
                        map[usize::from(h0)] = a;
                        map[usize::from(h1)] = b;
                        for m in map.iter_mut().filter(|m| **m == usize::MAX) {
                            *m = k;
                            k += 1;
                        }
                        for at in &r.atoms {
                            atoms.push(Atom {
                                rel: at.rel,
                                vars: [
                                    var(map[usize::from(at.vars[0])])?,
                                    var(map[usize::from(at.vars[1])])?,
                                ],
                            });
                        }
                        for &[x, y] in &r.distinct {
                            pairs.push([var(map[usize::from(x)])?, var(map[usize::from(y)])?]);
                        }
                        for w in &r.without {
                            let [x, y] = w.vars;
                            without.push(Without {
                                rel: w.rel,
                                vars: [var(map[usize::from(x)])?, var(map[usize::from(y)])?],
                            });
                        }
                        for &x in &r.implied {
                            implied.push(var(map[usize::from(x)])?);
                        }
                        for rs in &r.restrict {
                            restrict.push(Restrict {
                                var: var(map[usize::from(rs.var)])?,
                                set: rs.set.clone(),
                            });
                        }
                    }
                }
            }
            out.push(Recipe {
                atoms,
                restrict,
                k,
                distinct: pairs,
                without,
                head: columns
                    .iter()
                    .map(|&c| var(class[c]))
                    .collect::<Result<_, _>>()?,
                implied,
            });
            // Next choice; an empty list means the atom has no rule, so the
            // body has no answer and no recipe.
            for (i, list) in choices.iter().enumerate() {
                let Some(list) = list else { continue };
                if list.is_empty() {
                    return Ok(Vec::new());
                }
                pick[i] += 1;
                if pick[i] < list.len() {
                    continue 'combos;
                }
                pick[i] = 0;
            }
            return Ok(out);
        }
    }

    /// The rows of a disjunction of recipes: two-column heads ORed on the
    /// planes and decoded once; heads keeping every variable, the union of
    /// their witnesses.
    fn run_recipes(store: &Store, rs: &[Recipe]) -> Result<Vec<Vec<u32>>, Refusal> {
        if rs.iter().all(|r| r.head.len() == 2) {
            let mut acc: Option<PairAnswer> = None;
            for r in rs {
                let ans = Self::answer(store, r, [r.head[0], r.head[1]])?;
                match acc.as_mut() {
                    None => acc = Some(ans),
                    Some(acc) => acc.or_assign(&ans).map_err(Refusal::CubeBody)?,
                }
            }
            return match acc {
                Some(ans) => Self::decode(store, &ans),
                None => Ok(Vec::new()),
            };
        }
        let mut rows = Rows::new();
        for r in rs {
            rows.extend(Self::run_recipe(store, r)?);
        }
        Ok(rows.into_iter().collect())
    }

    /// Add a deferred head to the cube as a relation, from its rows.
    fn reingest(
        store: &mut Store,
        produced: &mut BTreeMap<Label, Rows>,
        undecoded: &mut BTreeSet<Label>,
        l: Label,
    ) -> Result<u32, PlanRefusal> {
        let list = store.deferred.remove(&l);
        if undecoded.remove(&l) {
            // Never built: decode it now, from the recipes it was kept as.
            let rows = Self::run_recipes(store, list.as_deref().unwrap_or_default())
                .map_err(|_| PlanRefusal::Cube(CubeRefusal::UnknownRel(u32::from(l))))?;
            produced.insert(l, rows.into_iter().collect());
        }
        let rows = produced.get(&l).cloned().unwrap_or_default();
        store
            .add(&rows)
            .map_err(PlanRefusal::Cube)?
            .ok_or(PlanRefusal::Cube(CubeRefusal::UnknownRel(u32::from(l))))
    }

    /// A recipe's head rows, built here because the head is downloaded: a
    /// two-column head is the demanded projection ([`Cube::body_pair`]); a
    /// head keeping every variable is the witnesses. Anything else would
    /// project witnesses, and is refused.
    fn run_recipe(store: &Store, r: &Recipe) -> Result<Vec<Vec<u32>>, Refusal> {
        if let [u, v] = r.head[..] {
            return Self::decode(store, &Self::answer(store, r, [u, v])?);
        }
        if let ([_], Some(set)) = (&r.head[..], r.only_set()) {
            let mask = store.cube.set_mask(&store.table, &set);
            return Ok(mask_rows(store, &mask.map_err(Refusal::Cube)?)
                .into_iter()
                .collect());
        }
        if let [u] = r.head[..] {
            // One column: the positions of `u` with a partner in some atom.
            let v = r
                .atoms
                .iter()
                .find_map(|a| match a.vars {
                    [x, y] if x == u => Some(y),
                    [x, y] if y == u => Some(x),
                    _ => None,
                })
                .ok_or(Refusal::CubeBody(BodyRefusal::Unused(u)))?;
            let ans = Self::answer(store, r, [u, v])?;
            let mut mask = vec![0u64; ans.positions().div_ceil(64)];
            if ans.words() > 0 {
                for (x, row) in ans.rows().chunks(ans.words()).enumerate() {
                    mask[x / 64] |= u64::from(row.iter().any(|&w| w != 0)) << (x % 64);
                }
            }
            return Ok(mask_rows(store, &mask).into_iter().collect());
        }
        if !r.keeps_every_variable() {
            return Err(Refusal::Existential);
        }
        let guards = Self::guards(store, r, &r.without)?;
        let flat = store
            .cube
            .materialize_witnesses_over(
                &store.table,
                &r.atoms,
                &negation::operands(&guards),
                r.k,
                &r.distinct,
                &r.restrict,
            )
            .map_err(Refusal::CubeBody)?;
        let rows: Rows = flat
            .chunks(r.k)
            .map(|w| r.head.iter().map(|&x| w[usize::from(x)] as u32).collect())
            .collect();
        Ok(rows.into_iter().collect())
    }

    /// Whether a recipe has a witness: whether its projection to the two
    /// variables of one of its atoms has a pair.
    fn has_witness(store: &Store, r: &Recipe) -> Result<bool, Refusal> {
        if let Some(set) = r.only_set() {
            let mask = store.cube.set_mask(&store.table, &set);
            return Ok(mask.map_err(Refusal::Cube)?.iter().any(|&w| w != 0));
        }
        let a = r
            .atoms
            .first()
            .ok_or(Refusal::CubeBody(BodyRefusal::Unused(0)))?;
        Ok(!Self::answer(store, r, a.vars)?.is_empty())
    }

    /// The demanded projection `(u, v)` of a recipe, as presence over the
    /// cube's positions.
    fn answer(store: &Store, r: &Recipe, demand: [u8; 2]) -> Result<PairAnswer, Refusal> {
        Self::answer_without(store, r, demand)
    }

    /// A projection's pairs as rows: the head's download, decoded once.
    fn decode(store: &Store, ans: &PairAnswer) -> Result<Vec<Vec<u32>>, Refusal> {
        // An empty domain has no positions and zero words per row.
        if ans.words() == 0 {
            return Ok(Vec::new());
        }
        let map = store
            .table
            .map(&store.table.seal(), TILE)
            .map_err(|e| Refusal::Cube(CubeRefusal::Map(e)))?;
        let g = map.globals();
        let mut out = Vec::with_capacity(ans.pairs() as usize);
        for (x, row) in ans.rows().chunks(ans.words()).enumerate() {
            for (wi, &word) in row.iter().enumerate() {
                let mut bits = word;
                while bits != 0 {
                    let y = wi * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    out.push(vec![g[x] as u32, g[y] as u32]);
                }
            }
        }
        Ok(out)
    }

    /// Two columns of a wide relation: the OR of the demanded projection of
    /// each of its recipes, taken on the planes (`PairAnswer::or_assign`) and
    /// decoded once. The wide relation's rows are never read.
    fn unfold(
        &self,
        store: &Store,
        wide: Label,
        columns: &[ProjectExpr],
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        let Some(recipes) = store.recipes.get(&wide).and_then(Option::as_ref) else {
            return Err(Refusal::NoRecipe(wide));
        };
        let [ProjectExpr::Column(a), ProjectExpr::Column(b)] = columns else {
            return Err(Refusal::OutputColumn);
        };
        let mut acc: Option<PairAnswer> = None;
        for r in recipes {
            let (Some(&u), Some(&v)) = (r.head.get(*a), r.head.get(*b)) else {
                return Err(Refusal::OutputColumn);
            };
            let ans = Self::answer(store, r, [u, v])?;
            match acc.as_mut() {
                None => acc = Some(ans),
                Some(acc) => acc.or_assign(&ans).map_err(Refusal::CubeBody)?,
            }
        }
        match acc {
            Some(ans) => Self::decode(store, &ans),
            None => Ok(Vec::new()),
        }
    }

    /// The head arity a body projects, when the body says it.
    fn body_width(&self, body: &RirNode) -> Option<usize> {
        match body {
            RirNode::Project { columns, .. } => Some(columns.len()),
            RirNode::MultiWayJoin { output_columns, .. }
            | RirNode::ChainJoin { output_columns, .. } => Some(output_columns.len()),
            _ => None,
        }
    }
}

/// A conjunctive body: scans joined by inner joins, each join or scan under
/// any filter of `col == col`, `col != col` and `col == const`, and one
/// projection to columns at the top.
fn flatten_body(body: &RirNode, arity: &Arity<'_>) -> Result<Flat, Refusal> {
    match body {
        RirNode::Scan { .. } | RirNode::Filter { .. } | RirNode::Join { .. } => {
            flatten(body, None, arity)
        }
        RirNode::MultiWayJoin { fallback, .. } => {
            let RirNode::Project { input, columns } = fallback.as_ref() else {
                return Err(Refusal::Fallback(kind(fallback)));
            };
            flatten(input, Some(columns), arity)
        }
        RirNode::ChainJoin {
            left,
            right,
            left_key,
            right_key,
            output_columns,
            ..
        } => {
            let join = RirNode::Join {
                left: left.clone(),
                right: right.clone(),
                left_keys: vec![*left_key],
                right_keys: vec![*right_key],
                join_type: JoinType::Inner,
            };
            flatten(&join, Some(output_columns), arity)
        }
        RirNode::Project { input, columns } => match input.as_ref() {
            RirNode::Scan { .. } | RirNode::Join { .. } | RirNode::Filter { .. } => {
                flatten(input, Some(columns), arity)
            }
            other => Err(Refusal::ProjectOver(kind(other))),
        },
        other => Err(Refusal::Body(kind(other))),
    }
}

/// The conjuncts of a filter a conjunctive body can hold, by kind.
#[derive(Default)]
struct Conjuncts {
    equal: Vec<(usize, usize)>,
    distinct: Vec<(usize, usize)>,
    constants: Vec<(usize, u32)>,
}

impl Conjuncts {
    fn holds(&self, row: &[u32]) -> bool {
        self.equal.iter().all(|&(a, b)| row[a] == row[b])
            && self.distinct.iter().all(|&(a, b)| row[a] != row[b])
            && self.constants.iter().all(|&(c, v)| row[c] == v)
    }

    fn of(predicate: &Expr) -> Result<Self, Refusal> {
        let mut out = Self::default();
        out.read(predicate)?;
        Ok(out)
    }

    fn read(&mut self, predicate: &Expr) -> Result<(), Refusal> {
        if let Expr::And(items) = predicate {
            return items.iter().try_for_each(|e| self.read(e));
        }
        if let Some(pair) = eq_cols(predicate) {
            self.equal.push(pair);
            return Ok(());
        }
        if let Expr::Compare {
            left,
            op: CompareOp::Ne,
            right,
        } = predicate
        {
            if let (Expr::Column(a), Expr::Column(b)) = (left.as_ref(), right.as_ref()) {
                self.distinct.push((*a, *b));
                return Ok(());
            }
        }
        match eq_const(predicate) {
            Ok(c) => self.constants.push(c),
            Err(Refusal::Constant) => return Err(Refusal::Constant),
            Err(_) => return Err(Refusal::JoinFilter),
        }
        Ok(())
    }

    /// The largest column named.
    fn last(&self) -> Option<usize> {
        let pairs = self.equal.iter().chain(&self.distinct);
        pairs
            .map(|&(a, b)| a.max(b))
            .chain(self.constants.iter().map(|&(c, _)| c))
            .max()
    }
}

/// The relations a body reads, by atom position: the scans of its join tree,
/// left to right, as [`flatten`] numbers them.
fn atoms(body: &RirNode) -> Result<Vec<RelId>, Refusal> {
    fn walk(n: &RirNode, out: &mut Vec<RelId>) -> Result<(), Refusal> {
        // A negated atom has no position: it reads a complete relation.
        if let Some((body, ..)) = negation::negation(n) {
            return walk(body, out);
        }
        match n {
            RirNode::Scan { rel } => {
                out.push(*rel);
                Ok(())
            }
            RirNode::Filter { input, .. } | RirNode::Project { input, .. } => walk(input, out),
            RirNode::Join {
                left,
                right,
                join_type: JoinType::Inner,
                ..
            }
            | RirNode::ChainJoin { left, right, .. } => {
                walk(left, out)?;
                walk(right, out)
            }
            other => Err(Refusal::JoinSide(kind(other))),
        }
    }
    let tree = match body {
        RirNode::MultiWayJoin { fallback, .. } => fallback.as_ref(),
        other => other,
    };
    let tree = match tree {
        RirNode::Project { input, .. } => match input.as_ref() {
            RirNode::Scan { .. } | RirNode::Filter { .. } | RirNode::Join { .. } => input,
            other => return Err(Refusal::ProjectOver(kind(other))),
        },
        RirNode::Scan { .. }
        | RirNode::Filter { .. }
        | RirNode::Join { .. }
        | RirNode::ChainJoin { .. } => tree,
        other => return Err(Refusal::Body(kind(other))),
    };
    let mut out = Vec::new();
    walk(tree, &mut out)?;
    Ok(out)
}

/// A tree of inner joins over scans, filters anywhere in it, and a
/// projection of its columns (`None` keeps them all).
fn flatten(
    input: &RirNode,
    columns: Option<&[ProjectExpr]>,
    arity: &Arity<'_>,
) -> Result<Flat, Refusal> {
    /// Walk `n`; the joined-row column each of its own columns is.
    fn walk(
        n: &RirNode,
        arity: &Arity<'_>,
        flat: &mut Flat,
        eqs: &mut Vec<(usize, usize)>,
    ) -> Result<Vec<usize>, Refusal> {
        if let Some((body, negated, keys)) = negation::negation(n) {
            let own = walk(body, arity, flat, eqs)?;
            let keys = keys.iter().map(|&c| own.get(c).copied());
            let keys = keys.collect::<Option<_>>().ok_or(Refusal::JoinKey)?;
            flat.negated.push((negated.clone(), keys));
            return Ok(own);
        }
        match n {
            RirNode::Scan { rel } => {
                let off: usize = flat.widths.iter().sum();
                let w = arity(*rel);
                flat.leaves.push(*rel);
                flat.widths.push(w);
                Ok((off..off + w).collect())
            }
            RirNode::Filter { input, predicate } => {
                let own = walk(input, arity, flat, eqs)?;
                let c = Conjuncts::of(predicate)?;
                if c.last().is_some_and(|m| m >= own.len()) {
                    return Err(Refusal::FilterColumn);
                }
                eqs.extend(c.equal.iter().map(|&(a, b)| (own[a], own[b])));
                flat.distinct
                    .extend(c.distinct.iter().map(|&(a, b)| (own[a], own[b])));
                flat.constants
                    .extend(c.constants.iter().map(|&(c, v)| (own[c], v)));
                Ok(own)
            }
            // Plain columns inside the tree: what is left of a ground atom.
            RirNode::Project { input, columns }
                if columns.iter().all(|c| matches!(c, ProjectExpr::Column(_))) =>
            {
                let own = walk(input, arity, flat, eqs)?;
                columns
                    .iter()
                    .map(|c| match c {
                        ProjectExpr::Column(i) => own.get(*i).copied(),
                        _ => None,
                    })
                    .collect::<Option<_>>()
                    .ok_or(Refusal::OutputColumn)
            }
            RirNode::Join {
                left,
                right,
                left_keys,
                right_keys,
                join_type: JoinType::Inner,
            } => {
                let mut own = walk(left, arity, flat, eqs)?;
                let other = walk(right, arity, flat, eqs)?;
                for (&l, &r) in left_keys.iter().zip(right_keys) {
                    if l >= own.len() || r >= other.len() {
                        return Err(Refusal::JoinKey);
                    }
                    eqs.push((own[l], other[r]));
                }
                own.extend(other);
                Ok(own)
            }
            other => Err(Refusal::Fallback(kind(other))),
        }
    }
    let mut flat = Flat::default();
    let mut eqs = Vec::new();
    let own = walk(input, arity, &mut flat, &mut eqs)?;
    let width: usize = flat.widths.iter().sum();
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
    let mut ids: HashMap<usize, usize> = HashMap::new();
    flat.class = (0..width)
        .map(|c| {
            let r = root(&mut parent, c);
            let next = ids.len();
            *ids.entry(r).or_insert(next)
        })
        .collect();
    flat.columns = match columns {
        None => own,
        Some(columns) => columns
            .iter()
            .map(|c| match c {
                ProjectExpr::Column(i) => own.get(*i).copied().ok_or(Refusal::OutputColumn),
                _ => Err(Refusal::OutputColumn),
            })
            .collect::<Result<_, _>>()?,
    };
    Ok(flat)
}

/// `col == const`, the only filter admitted.
/// What a single-relation body keeps.
#[derive(Clone, Copy)]
enum Keep {
    All,
    /// `col == const`.
    Const(usize, u32),
    /// `col == col`.
    Diagonal(usize, usize),
}

impl Keep {
    /// Whether every column the filter reads is one of `width`.
    fn in_width(self, width: usize) -> bool {
        match self {
            Keep::All => true,
            Keep::Const(c, _) => c < width,
            Keep::Diagonal(a, b) => a < width && b < width,
        }
    }

    fn holds(self, row: &[u32]) -> bool {
        match self {
            Keep::All => true,
            Keep::Const(c, v) => row[c] == v,
            Keep::Diagonal(a, b) => row[a] == row[b],
        }
    }
}

/// `Column(a) == Column(b)`, the filter a repeated variable compiles to.
/// Both columns hold ids of the same relation, so equality needs no typing.
fn eq_cols(predicate: &Expr) -> Option<(usize, usize)> {
    match predicate {
        Expr::Compare {
            left,
            op: CompareOp::Eq,
            right,
        } => match (left.as_ref(), right.as_ref()) {
            (Expr::Column(a), Expr::Column(b)) => Some((*a, *b)),
            _ => None,
        },
        _ => None,
    }
}

fn eq_const(predicate: &Expr) -> Result<(usize, u32), Refusal> {
    let Expr::Compare {
        left,
        op: CompareOp::Eq,
        right,
    } = predicate
    else {
        return Err(Refusal::Filter);
    };
    // Without facts to type the column, XLOG types the constant `U64`.
    match (left.as_ref(), right.as_ref()) {
        (Expr::Column(c), Expr::Const(ConstValue::U32(v))) => Ok((*c, *v)),
        (Expr::Column(c), Expr::Const(ConstValue::U64(v))) => {
            Ok((*c, u32::try_from(*v).map_err(|_| Refusal::Constant)?))
        }
        _ => Err(Refusal::Filter),
    }
}

/// A set head's rows: one `[id]` per position of `mask`.
fn mask_rows(store: &Store, mask: &[u64]) -> Rows {
    let Ok(map) = store.table.map(&store.table.seal(), TILE) else {
        return Rows::new();
    };
    map.globals()
        .iter()
        .enumerate()
        .filter(|(p, _)| mask.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 == 1))
        .map(|(_, &g)| vec![g as u32])
        .collect()
}

/// Every constant an equality filter in `n` compares with.
fn filter_constants(n: &RirNode, out: &mut BTreeSet<u32>) {
    match n {
        RirNode::Filter { input, predicate } => {
            if let Ok(c) = Conjuncts::of(predicate) {
                out.extend(c.constants.iter().map(|&(_, v)| v));
            }
            filter_constants(input, out);
        }
        RirNode::Project { input, .. } | RirNode::GroupBy { input, .. } => {
            filter_constants(input, out);
        }
        RirNode::Join { left, right, .. } | RirNode::Diff { left, right } => {
            filter_constants(left, out);
            filter_constants(right, out);
        }
        RirNode::ChainJoin { fallback, .. } | RirNode::MultiWayJoin { fallback, .. } => {
            filter_constants(fallback, out);
        }
        _ => {}
    }
}

/// A zero-column relation's rows: the empty row, or none.
fn truth_rows(holds: bool) -> Rows {
    holds.then(Vec::new).into_iter().collect()
}

fn lookup(ids: &HashMap<Label, u32>, l: Label) -> Result<u32, Refusal> {
    ids.get(&l).copied().ok_or(Refusal::NotBinary(l))
}

/// Rows as pairs, when every row has two columns.
fn binary(rows: &Rows) -> Option<Vec<(u32, u32)>> {
    rows.iter()
        .map(|r| match r.as_slice() {
            [a, b] => Some((*a, *b)),
            _ => None,
        })
        .collect()
}

fn pairs_to_rows(pairs: &[(u32, u32)]) -> Rows {
    pairs.iter().map(|&(a, b)| vec![a, b]).collect()
}

fn kind(n: &RirNode) -> &'static str {
    match n {
        RirNode::Unit => "Unit",
        RirNode::Scan { .. } => "Scan",
        RirNode::Filter { .. } => "Filter",
        RirNode::Project { .. } => "Project",
        RirNode::Join { .. } => "Join",
        RirNode::ChainJoin { .. } => "ChainJoin",
        RirNode::GroupBy { .. } => "GroupBy",
        RirNode::Union { .. } => "Union",
        RirNode::Distinct { .. } => "Distinct",
        RirNode::Diff { .. } => "Diff",
        RirNode::Fixpoint { .. } => "Fixpoint",
        RirNode::MultiWayJoin { .. } => "MultiWayJoin",
        RirNode::TensorMaskedJoin { .. } => "TensorMaskedJoin",
    }
}
