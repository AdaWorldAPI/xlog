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
//! A recursive SCC whose rules flatten to conjunctive bodies over cube
//! relations and its binary members, or project two columns of a wide member,
//! keeps each binary member's delta and full relation as presence planes
//! instead (the `continuation` module; [`Report::continued`] names them): the
//! recursive rules read the planes as body operands, so no round decodes a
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
//!   column. A side with another filter makes the body one of the next kind.
//!
//! - `Project { Filter { join tree, col != col ∧ … }, columns }`: one
//!   conjunctive body, each `!=` a distinctness pair the cube clears inside
//!   its walk. A two-column head is the demanded projection
//!   (`Cube::body_pair`); a wider head is its distinct rows, the variables
//!   it leaves out asked for one witness (`Cube::materialize_kept_over`).
//!
//! A relation of more than two columns, given with [`CubeExecutor::put_rows`]
//! or derived, may be joined and filtered. In a body its row is a variable of
//! its own, and each column a pair relation `(row, value)`, so the columns of
//! one row stay together. The rows are distinct, so the columns determine the
//! row and it adds no answers. The row takes one of
//! the body's eight variables, and a joined relation may have at most as many
//! rows as the tile has positions (256); past either limit the rule is
//! refused. A filter may be any conjunction of `col == col`, `col != col` and
//! comparisons of a column with a constant or of two columns. A comparison is
//! made once per id of the map (or pair of ids) and becomes a set that
//! restricts the variable (or a pair relation the body joins); the joined
//! rows are never compared. What an id means to a comparison is its column's
//! type (the `values` module).
//!
//! A rule may compute columns (`Z is X + Y`, the `computed` module) and filter
//! on them. A computed value the map does not hold is appended to it, so it
//! joins and recurses like any other.
//!
//! A zero-column body is `Unit` (`{()}`, one row of no columns), so a ground
//! constraint's `__xlog_constraint_N(1)` derives its row when its body has a
//! row. An ILP `TensorMaskedJoin` derives an empty head ONLY under the
//! no-mask invariant: xlog-cube registers no ILP masks, and without one
//! XLOG's own executor is a no-op. If mask registration is introduced later,
//! this admission must be gated on the mask being absent, never assumed.
//!
//! A body may hold negated atoms over relations of earlier components, with
//! at most two free variables each (the `negation` module). A negated member
//! of the rule's own recursive SCC is refused.
//!
//! A head may aggregate (`q(X, sum(Y))`, the `count` module) over any of these
//! bodies. Its numbers are kept at the result, and join the map when a rule
//! reads them as more than rows.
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
//! Which sources an answer rests on is asked with
//! [`CubeExecutor::with_sources`] (the `sources` module).
//!
//! Every other body is refused and recorded in [`Report::refused`] with its
//! reason. A refused rule refuses its whole SCC: a head is never handed back
//! with only some of its rules applied.

use std::borrow::Cow;
use std::fmt;

use lance_graph_contract::codebook::Codebook;
use lance_graph_dt64::dr::{LocalMap, MapTable, Width};
use lance_graph_dt64::AlgebraRef;
use lance_graph_xlog::cube::{
    Atom, BodyRefusal, Cube, CubeRefusal, CubeStats, PairAnswer, PresenceAtom, Restrict, SetExpr,
    View, MAX_BODY_VARS,
};
use lance_graph_xlog::lens::word_of;
use xlog_core::{AggOp, RelId, ScalarType};
use xlog_ir::{
    CompareOp, CompiledRule, ConstValue, ExecutionPlan, Expr, JoinType, ProjectExpr, RirNode,
};
use xlog_logic::ast::CompOp;
use xlog_logic::{ArithmeticValue, MagicSetReport, MagicSetRewrite, MagicSetStatus};

use ground::Grounded;
use negation::{Negated, NegatedCache, Without};
pub use sources::{Ledger, SourceQuery, Sources, SourcesRefusal};
pub use values::ValueRefusal;
use values::{Order, Test, Typed, Values};

mod computed;
mod continuation;
mod count;
mod ground;
mod lanes;
mod negation;
mod sets;
mod sources;
mod values;

use lanes::{Labels, Lane, WideId};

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
    /// Heads outside the caller's demand ([`CubeExecutor::demand`]) whose
    /// rows were never built and whose presence planes are not retained for
    /// download: recipe heads ran only as recipes inside their readers, and
    /// continued binary members ran as planes unread outside their component.
    /// [`CubeExecutor::relation`] answers `None` for them.
    pub undecoded: Vec<String>,
    /// Recursive SCCs whose state stayed presence between rounds (the
    /// `continuation` module), by their binary members: no round decoded a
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
    /// A filter other than the comparisons a conjunctive body can hold.
    JoinFilter,
    /// A wide relation read without a recipe: one of its rules did not
    /// flatten to a conjunctive body.
    NoRecipe(Label),
    /// A negated atom reads a member of the rule's own recursive SCC.
    NegatedMember(Label),
    /// A negated atom with more than two free variables.
    NegatedWidth(usize),
    /// An aggregate XLOG does not define for values of this type.
    Aggregate(AggOp, ScalarType),
    /// A count that does not fit the result's `u32`.
    CountRange(u64),
    /// A sum that does not fit the result's `u32`.
    SumRange(u128),
    /// The rule joins or computes on a relation whose aggregates are not in
    /// the map yet. The run puts them there and tries again.
    ReadsValue(Label),
    /// A comparison of values of this type, while a relation that may hold
    /// some was put as plain ids.
    Untyped(ScalarType, String),
    /// An order between two columns whose types are not declared, or differ, or
    /// an expression over a column of no declared type.
    ColumnTypes,
    /// A negated atom over two columns, one of them computed.
    NegatedComputed,
    /// A computed value that no id stands for.
    ValueRange,
    /// An expression without a value.
    Evaluation(String),
    /// The values a plan computes, with those it was given, outgrow the map.
    MapFull,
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
            Refusal::JoinFilter => {
                write!(f, "filter that is no comparison of columns and constants")
            }
            Refusal::Untyped(t, name) => {
                write!(f, "compares {t:?} values, and {name} was put as plain ids")
            }
            Refusal::ColumnTypes => {
                write!(f, "orders two columns whose types are undeclared or differ")
            }
            Refusal::NegatedComputed => {
                write!(f, "a negated atom with two variables, one of them computed")
            }
            Refusal::ValueRange => write!(f, "computes a value outside the ids of its type"),
            Refusal::Evaluation(why) => write!(f, "expression without a value: {why}"),
            Refusal::MapFull => write!(f, "computes more values than the map's 256 ids"),
            Refusal::NoRecipe(l) => write!(f, "wide relation (label {l}) has no recipe"),
            Refusal::NegatedMember(l) => {
                write!(f, "negates label {l}, a member of its own recursive SCC")
            }
            Refusal::NegatedWidth(n) => write!(f, "a negated atom with {n} free variables"),
            Refusal::Aggregate(op, t) => write!(f, "aggregate {op:?} of {t:?} values"),
            Refusal::SumRange(n) => write!(f, "a sum of {n} does not fit u32"),
            Refusal::CountRange(n) => write!(f, "a count of {n} does not fit u32"),
            Refusal::ReadsValue(l) => {
                write!(f, "label {l} holds aggregates, read other than as rows")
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
    registered: Lane<RelId, String>,
    /// What the host put, in the order the names were first used. A name is
    /// resolved to its position when something is put, and to its label by
    /// [`Self::intern`]; running a plan reads [`Self::given`].
    host: Vec<(String, Given)>,
    /// Label -> position in `host`.
    host_at: Lane<Label, usize>,
    /// Registered wide relations nobody supplied: empty, at intake.
    empty_wide: Lane<Label, usize>,
    /// Registered one-column relations nobody supplied: empty, at intake.
    empty_sets: Labels,
    /// The program's data relations, interned at intake.
    vocab: Codebook,
    /// `RelId` -> codebook label, for the relations that are data.
    labels: Lane<RelId, Label>,
    /// `RelId` -> XLOG behaviour word, for the relations that are behaviour.
    words: Lane<RelId, AlgebraRef>,
    /// Registered binary relations nobody supplied: empty, at intake.
    empty: Labels,
    out: Lane<Label, Vec<Vec<u32>>>,
    /// Continued presence planes kept only for explicit external row
    /// downloads through [`Self::relation`]: never read by body walks and
    /// never valid outside `out_plane_globals` positions.
    out_planes: Lane<Label, PairAnswer>,
    /// Global ids indexed by position for `out_planes`, snapshotted under the
    /// issue that produced those planes so later map changes cannot rebase it.
    out_plane_globals: Vec<u64>,
    /// The column types of relations, by name ([`Self::declare`]).
    declared: Vec<(String, Vec<ScalarType>)>,
    /// The values the ids of the last plan stand for.
    read: Values,
    /// The plan's own seeds that hold unsigned numbers only.
    seeds: Vec<String>,
    /// Which heads to decode ([`Self::demand`], [`Self::demand_queries`]).
    demand: Demand,
}

/// What a host put for one relation. Each kind of `put` replaces its own.
#[derive(Debug, Default)]
struct Given {
    /// Two columns ([`CubeExecutor::put_relation`]).
    pairs: Option<Vec<(u32, u32)>>,
    /// One column ([`CubeExecutor::put_set`]).
    set: Option<Vec<u32>>,
    /// More than two columns ([`CubeExecutor::put_rows`]): the width and the
    /// distinct rows.
    wide: Option<(usize, Vec<Vec<u32>>)>,
    /// No column ([`CubeExecutor::put_truth`]).
    truth: Option<bool>,
    /// Typed rows ([`CubeExecutor::put_values`]), which fill one of the
    /// others when a plan runs.
    typed: Option<Typed>,
}

impl Given {
    /// The rows put, for a relation that has columns.
    fn rows(&self) -> Option<Vec<Vec<u32>>> {
        Some(match (&self.set, &self.wide) {
            (Some(ids), _) => ids.iter().map(|&i| vec![i]).collect(),
            (None, Some((_, rows))) => rows.to_vec(),
            (None, None) => pairs_to_rows(self.pairs.as_ref()?),
        })
    }
}

/// A relation the host put nothing for.
static NOT_GIVEN: Given = Given {
    pairs: None,
    set: None,
    wide: None,
    truth: None,
    typed: None,
};

/// Which heads [`CubeExecutor::execute_plan`] decodes.
#[derive(Clone, Debug, Default)]
enum Demand {
    /// Every head.
    #[default]
    All,
    /// The heads the caller named.
    Named(Vec<String>),
    /// The heads of the plan's generated query rules
    /// (`ExecutionPlan::generated_query_rules`).
    Queries,
    /// [`Demand::Queries`] plus the predicates a magic-set rewrite adorned,
    /// checked against the plan with the magic predicates it generated.
    Magic {
        adorned: Vec<String>,
        generated: Vec<String>,
    },
}

/// A data relation's identity: its 1-byte index in the program's codebook.
type Label = u8;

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
    /// Columns compared with a constant.
    tests: Vec<(usize, Test)>,
    /// Columns ordered against each other.
    orders: Vec<Order>,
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
    recipes: Lane<Label, Option<Vec<Recipe>>>,
    /// The recipes of every binary head a non-recursive SCC produced, one
    /// per rule; `None` when a rule did not flatten.
    binary: Lane<Label, Option<Vec<Recipe>>>,
    /// Derived binary heads kept as recipes and not added to the cube.
    deferred: Lane<Label, Vec<Recipe>>,
    /// Continued binary members handed to later components as borrowed
    /// presence planes, valid in the map issue they were derived under.
    resident: Lane<Label, PairAnswer>,
    /// Global-id rows converted from `resident` under the plane's own map
    /// issue just before a map append advanced the issue.
    resident_rows: Lane<Label, Vec<Vec<u32>>>,
    /// Cube relation ids holding `resident_rows` after a map advance, reused
    /// if a later consumer materializes that label into `current`.
    resident_cube_ids: Lane<Label, u32>,
    /// One-column relations: stored sets, and the expressions of the heads
    /// routed so far. A one-column atom in a join body is a semijoin with
    /// its expression ([`Restrict`]).
    exprs: Lane<Label, SetExpr>,
    /// Every relation's arity, as the plan's lowering assigned it.
    arity: Lane<RelId, usize>,
    /// Every zero-column relation whose truth is known: stated, unsupplied
    /// (false), or derived by a component that ran.
    truths: Lane<Label, bool>,
    /// Every relation's arity, by label.
    columns: Lane<Label, usize>,
    /// The arity of every head wider than two, by label: such a head is held
    /// as a cube n-ary relation (`Store::add_head`).
    wide: Lane<Label, usize>,
    /// The wide relations some body joins or filters.
    joined: Labels,
    /// Per joined wide relation (its id, tagged [`WIDE`]), one pair relation
    /// per column: `(row, value)`. A row is named by the id at its position in
    /// the map, so a relation with more rows than positions has none; its row
    /// count is kept for the refusal.
    by_row: Lane<WideId, Result<Vec<u32>, usize>>,
    /// Per position of the map whose id some filter compares with, that id as a
    /// one-element set.
    singletons: Lane<u8, u32>,
    /// The lowest ids of the map as a set, by how many they are: the ids below
    /// a bound some filter compares with, the ids up to one, and all of them.
    /// One lane per type.
    lowest: [Lane<u16, u32>; values::TYPES],
    /// Per type some rule orders two columns of: the pairs of ids whose
    /// values are in order, strictly and not.
    ordered: [Option<[u32; 2]>; values::TYPES],
    /// The values the ids stand for.
    read: Values,
    /// How many values [`Self::read`] named when those sets were made. A new
    /// value may get an id the map already holds for another type.
    compared: usize,
    /// The comparisons of the plan's rules, and the types they order: what
    /// the sets above are made for.
    filters: Conjuncts,
    order_types: Vec<ScalarType>,
    /// The empty set: what a constant that is no id of the map stands for, and
    /// the values that differ from themselves.
    nothing: Option<u32>,
    /// The negated atoms prepared so far, by [`negation::key`].
    negated: NegatedCache,
    /// The relations holding counts, and which of their columns do. Their
    /// rows never enter the cube.
    values: Lane<Label, Vec<bool>>,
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
}

/// The relations a [`Store`] holds, as the plan lowered them: the fields of
/// the same names there.
struct Shape {
    arity: Lane<RelId, usize>,
    columns: Lane<Label, usize>,
    wide: Lane<Label, usize>,
    joined: Labels,
}

impl Store {
    /// A cube over the map of `ids`, holding the pair relations `rels` in
    /// order.
    fn over(
        mut ids: Vec<u64>,
        rels: &[&[(u32, u32)]],
        shape: Shape,
        read: Values,
    ) -> Result<Self, PlanRefusal> {
        ids.sort_unstable();
        ids.dedup();
        let map = LocalMap::prepare(Width::W256, &ids).map_err(|_| PlanRefusal::Domain)?;
        let mut table = MapTable::new(1, 1);
        table.advance(1, 1, vec![(TILE, Some(map))]);
        let cube = Cube::new(&table, &table.seal(), TILE, rels).map_err(PlanRefusal::Cube)?;
        Ok(Self {
            cube,
            table,
            recipes: Lane::default(),
            binary: Lane::default(),
            deferred: Lane::default(),
            resident: Lane::default(),
            resident_rows: Lane::default(),
            resident_cube_ids: Lane::default(),
            exprs: Lane::default(),
            arity: shape.arity,
            truths: Lane::default(),
            columns: shape.columns,
            wide: shape.wide,
            joined: shape.joined,
            by_row: Lane::default(),
            singletons: Lane::default(),
            lowest: Default::default(),
            ordered: [None; values::TYPES],
            compared: read.named(),
            read,
            filters: Conjuncts::default(),
            order_types: Vec::new(),
            nothing: None,
            negated: NegatedCache::default(),
            values: Lane::default(),
            universe: None,
        })
    }

    /// Add binary rows as a cube relation; `None` for rows of another arity.
    fn add(&mut self, rows: &[&[u32]]) -> Result<Option<u32>, CubeRefusal> {
        let Some(pairs) = binary(rows) else {
            return Ok(None);
        };
        Ok(Some(self.cube.add_relation(&self.table, &pairs)?))
    }

    /// The position of the id `v` in the map.
    fn position(&self, v: u32) -> Result<Option<u8>, CubeRefusal> {
        let map = self
            .table
            .map(&self.table.seal(), TILE)
            .map_err(CubeRefusal::Map)?;
        Ok(map.local(u64::from(v)).ok())
    }

    /// Hold what the comparisons of the plan read, over the ids of the map.
    fn add_filters(&mut self) -> Result<(), CubeRefusal> {
        let filters = std::mem::take(&mut self.filters);
        for &(_, v) in &filters.constants {
            self.add_constant(v)?;
        }
        for (_, test) in &filters.tests {
            self.add_cuts(test)?;
        }
        if !filters.distinct.is_empty() || !filters.orders.is_empty() {
            self.add_nothing()?;
        }
        for t in self.order_types.clone() {
            self.add_order(t)?;
        }
        self.filters = filters;
        Ok(())
    }

    /// Append `ids` the map does not hold to it. No id moves, so the cube's
    /// relations stay as they are; the sets over all ids are made again, and
    /// those that compare values also when only a value is new.
    fn hold(&mut self, ids: impl Iterator<Item = u32>) -> Result<(), Refusal> {
        let mut globals = self.globals().map_err(Refusal::Cube)?.to_vec();
        let held = globals.len();
        for id in ids {
            let known = self.position(id).map_err(Refusal::Cube)?.is_some();
            if !known && !globals[held..].contains(&u64::from(id)) {
                if globals.len() == Width::W256.positions() {
                    return Err(Refusal::MapFull);
                }
                globals.push(u64::from(id));
            }
        }
        if globals.len() > held {
            self.extend(&globals).map_err(Refusal::Cube)?;
        } else if self.read.named() > self.compared {
            self.compare_again().map_err(Refusal::Cube)?;
        }
        Ok(())
    }

    /// Hold the rows of a derived relation for later rules.
    fn keep(
        &mut self,
        current: &mut Lane<Label, u32>,
        head: Label,
        rows: &[&[u32]],
    ) -> Result<(), PlanRefusal> {
        if self.width_of(head) == Some(1) {
            let ids: Vec<u32> = rows.iter().map(|r| r[0]).collect();
            let id = self.cube.add_set(&self.table, &ids);
            let id = id.map_err(PlanRefusal::Cube)?;
            self.exprs.put(head, SetExpr::Set(id));
            return Ok(());
        }
        if let Some(id) = self.add_head(head, rows).map_err(PlanRefusal::Cube)? {
            self.index_rows(head, id, rows).map_err(PlanRefusal::Cube)?;
            current.put(head, id);
        }
        Ok(())
    }

    /// Rewrite cached recipes' borrowed-operand atoms for `member` to its
    /// registered cube relation id, once that relation exists in the cube.
    fn rebind_member_recipes(&mut self, member: Label, cube_rel: u32) {
        fn fix(rs: &mut [Recipe], member: Label, cube_rel: u32) {
            for r in rs {
                for a in r.atoms.iter_mut() {
                    if continuation::member_of(a.rel) == Some(member) {
                        a.rel = cube_rel;
                    }
                }
            }
        }
        for lane in [&mut self.binary, &mut self.recipes] {
            let keys: Vec<Label> = lane.iter().map(|(k, _)| k).collect();
            for k in keys {
                if let Some(Some(rs)) = lane.get_mut(k) {
                    fix(rs, member, cube_rel);
                }
            }
        }
        let keys: Vec<Label> = self.deferred.iter().map(|(k, _)| k).collect();
        for k in keys {
            if let Some(rs) = self.deferred.get_mut(k) {
                fix(rs, member, cube_rel);
            }
        }
    }

    fn globals(&self) -> Result<&[u64], CubeRefusal> {
        let map = self.table.map(&self.table.seal(), TILE);
        Ok(map.map_err(CubeRefusal::Map)?.globals())
    }

    fn extend(&mut self, globals: &[u64]) -> Result<(), CubeRefusal> {
        let mut saved_planes: Vec<(Label, Vec<Vec<u32>>)> = Vec::new();
        if self.resident.iter().next().is_some() {
            // Decode every borrowed plane under the issue it belongs to before
            // advancing, so no consumer can read an expired coordinate frame.
            let g = self
                .table
                .map(&self.table.seal(), TILE)
                .map_err(CubeRefusal::Map)?
                .globals()
                .to_vec();
            for (l, ans) in self.resident.iter() {
                saved_planes.push((l, decode_rows(&g, ans)));
            }
            self.resident = Lane::default();
        }
        let map = LocalMap::prepare(Width::W256, globals).map_err(CubeRefusal::Domain)?;
        self.table.advance(1, 1, vec![(TILE, Some(map))]);
        self.cube.rebase(&self.table, &self.table.seal())?;
        if self.universe.take().is_some() {
            self.add_universe()?;
        }
        self.compare_again()?;
        for (l, rows) in saved_planes {
            // Add the global-id rows once in the new issue and point any
            // cached recipes at that relation before the borrowed plane drops.
            if let Some(id) = self.add(&refs(&rows))? {
                self.resident_cube_ids.put(l, id);
                self.rebind_member_recipes(l, id);
            }
            self.resident_rows.put(l, rows);
        }
        Ok(())
    }

    /// Make the comparison sets over the ids and values there are now.
    fn compare_again(&mut self) -> Result<(), CubeRefusal> {
        self.lowest = Default::default();
        self.ordered = [None; values::TYPES];
        self.compared = self.read.named();
        self.add_filters()
    }

    /// Hold every id of the map as a set.
    fn add_universe(&mut self) -> Result<(), CubeRefusal> {
        if self.universe.is_none() {
            let ids: Vec<u32> = self.globals()?.iter().map(|&g| g as u32).collect();
            self.universe = Some(self.cube.add_set(&self.table, &ids)?);
        }
        Ok(())
    }

    /// Hold the constant `v` as a set.
    fn add_constant(&mut self, v: u32) -> Result<(), CubeRefusal> {
        match self.position(v)? {
            Some(at) if self.singletons.has(at) => {}
            Some(at) => {
                let set = self.cube.add_set(&self.table, &[v])?;
                self.singletons.put(at, set);
            }
            None => self.add_nothing()?,
        }
        Ok(())
    }

    /// Hold the empty set.
    fn add_nothing(&mut self) -> Result<(), CubeRefusal> {
        if self.nothing.is_none() {
            self.nothing = Some(self.cube.add_set(&self.table, &[])?);
        }
        Ok(())
    }

    /// The set holding `v`, an id of the map, alone.
    fn only(&mut self, v: u32) -> Result<u32, CubeRefusal> {
        self.add_constant(v)?;
        self.constant(v).ok_or(CubeRefusal::UnknownRel(v))
    }

    /// The set holding `v` alone, or nothing when `v` is no id of the map.
    fn constant(&self, v: u32) -> Option<u32> {
        match self.position(v).ok()? {
            Some(at) => self.singletons.get(at).copied(),
            None => self.nothing,
        }
    }

    /// The ids of the map that stand for a value of type `t`, with it.
    fn readings(&self, t: ScalarType) -> Result<Vec<(u32, ArithmeticValue)>, CubeRefusal> {
        let map = self
            .table
            .map(&self.table.seal(), TILE)
            .map_err(CubeRefusal::Map)?;
        let ids = map.globals().iter().map(|&g| g as u32);
        Ok(ids
            .filter_map(|id| Some((id, self.read.read(id, t)?)))
            .collect())
    }

    /// The ids whose values are below the constant of `test`, up to it, and of
    /// its type at all: the three sets its comparisons read.
    fn cuts(&self, test: &Test) -> Result<[Vec<u32>; 3], CubeRefusal> {
        let mut cuts = <[Vec<u32>; 3]>::default();
        let [below, upto, all] = &mut cuts;
        for (id, value) in self.readings(test.t)? {
            let is = |op| values::compare(&value, op, &test.v) == Some(true);
            below.extend(is(CompOp::Lt).then_some(id));
            upto.extend(is(CompOp::Le).then_some(id));
            all.push(id);
        }
        Ok(cuts)
    }

    /// Hold the sets that `test` reads.
    fn add_cuts(&mut self, test: &Test) -> Result<(), CubeRefusal> {
        let at = values::slot(test.t);
        for ids in self.cuts(test)? {
            // The values of one type are in one order, so of its lowest ids
            // the number says which.
            let n = ids.len() as u16;
            if !self.lowest[at].has(n) {
                let set = self.cube.add_set(&self.table, &ids)?;
                self.lowest[at].put(n, set);
            }
        }
        Ok(())
    }

    /// The ids of the map that pass `test`.
    fn passing(&self, test: &Test) -> Option<SetExpr> {
        let lane = &self.lowest[values::slot(test.t)];
        let cuts = self.cuts(test).ok()?;
        let [below, upto, all] = cuts.map(|ids| lane.get(ids.len() as u16).copied());
        let but = SetExpr::and_not;
        let set = |s: Option<u32>| s.map(SetExpr::Set);
        Some(match test.op {
            CompareOp::Lt => set(below)?,
            CompareOp::Le => set(upto)?,
            CompareOp::Gt => but(set(all)?, set(upto)?),
            CompareOp::Ge => but(set(all)?, set(below)?),
            CompareOp::Eq => but(set(upto)?, set(below)?),
            CompareOp::Ne => but(set(all)?, but(set(upto)?, set(below)?)),
        })
    }

    /// Hold the order of the values of type `t`.
    fn add_order(&mut self, t: ScalarType) -> Result<(), CubeRefusal> {
        if self.ordered[values::slot(t)].is_some() {
            return Ok(());
        }
        let ids = self.readings(t)?;
        let mut rels = [0; 2];
        for (rel, op) in rels.iter_mut().zip([CompOp::Lt, CompOp::Le]) {
            let pairs = ids.iter().flat_map(|(a, x)| {
                let after = ids
                    .iter()
                    .filter(move |(_, y)| values::compare(x, op, y) == Some(true));
                after.map(move |(b, _)| (*a, *b))
            });
            let pairs: Vec<(u32, u32)> = pairs.collect();
            *rel = self.cube.add_relation(&self.table, &pairs)?;
        }
        self.ordered[values::slot(t)] = Some(rels);
        Ok(())
    }

    /// Add a head's rows: a head wider than two as an n-ary relation (its id
    /// tagged [`WIDE`]), any other as [`Store::add`].
    fn add_head(&mut self, l: Label, rows: &[&[u32]]) -> Result<Option<u32>, CubeRefusal> {
        match self.wide.get(l) {
            Some(&k) => {
                let id = self.cube.add_nary_relation(&self.table, k, rows)?;
                Ok(Some(WIDE | id))
            }
            None => self.add(rows),
        }
    }

    /// Give a joined wide relation its pair relations.
    fn index_rows(&mut self, l: Label, id: u32, rows: &[&[u32]]) -> Result<(), CubeRefusal> {
        if id & WIDE == 0 || !self.joined.has(l) || self.by_row.has(WideId(id)) {
            return Ok(());
        }
        if rows.len() > Width::W256.positions() {
            self.by_row.put(WideId(id), Err(rows.len()));
            return Ok(());
        }
        // A row is named by the id at its position. With more rows than ids,
        // ids that nothing uses yet are appended, the highest first.
        let mut globals = self.globals()?.to_vec();
        if globals.len() < rows.len() {
            let mut free = Vec::new();
            for id in (0..=u32::MAX).rev() {
                if globals.len() + free.len() == rows.len() {
                    break;
                }
                if self.position(id)?.is_none() {
                    free.push(u64::from(id));
                }
            }
            globals.extend(free);
            self.extend(&globals)?;
        }
        let ids = &globals;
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
        self.by_row.put(WideId(id), Ok(rels));
        Ok(())
    }

    /// The pair relations of a wide relation. One inside a recursive SCC has
    /// none: its rows change every round.
    fn columns_of(&self, id: u32) -> Result<&[u32], Refusal> {
        match self.by_row.get(WideId(id)) {
            Some(Ok(rels)) => Ok(rels),
            Some(Err(rows)) => Err(Refusal::WideRows(*rows)),
            None => Err(Refusal::WideAtom),
        }
    }

    /// The arity the plan gives a relation.
    fn width_of(&self, l: Label) -> Option<usize> {
        self.columns.get(l).copied()
    }

    /// The relations of `current` that hold their rows. A recipe head's id
    /// is still the empty stand-in from intake, so nothing may read it.
    fn live(&self, current: &Lane<Label, u32>) -> Lane<Label, u32> {
        current
            .iter()
            .filter(|&(l, _)| !self.deferred.has(l))
            .map(|(l, id)| (l, *id))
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
    members: Labels,
    rules: Vec<(Label, &'p RirNode)>,
    recursive: bool,
}

impl CubeExecutor {
    pub fn new() -> Self {
        Self::default()
    }

    /// As `Executor::register_relation`.
    pub fn register_relation(&mut self, rel: RelId, name: &str) {
        self.registered.put(rel, name.to_string());
    }

    /// The slot `name` puts into: the one place a host's name is resolved.
    fn put(&mut self, name: &str) -> &mut Given {
        let at = self.host.iter().position(|(n, _)| n == name);
        let at = at.unwrap_or_else(|| {
            self.host.push((name.to_string(), Given::default()));
            self.host.len() - 1
        });
        &mut self.host[at].1
    }

    /// [`Self::put`] for plain ids, which replace typed rows.
    fn put_ids(&mut self, name: &str) -> &mut Given {
        let given = self.put(name);
        if given.typed.is_some() {
            *given = Given::default();
        }
        given
    }

    /// What the host put for `l`.
    fn given(&self, l: Label) -> &Given {
        self.host_at
            .get(l)
            .map_or(&NOT_GIVEN, |&at| &self.host[at].1)
    }

    /// As `Executor::put_relation`, for a binary `u32` relation given as
    /// rows.
    pub fn put_relation(&mut self, name: &str, rows: &[(u32, u32)]) {
        self.put_ids(name).pairs = Some(rows.to_vec());
    }

    /// A one-column `u32` relation, given as its ids. It is stored in the
    /// cube as a set, and the rules reading it are routed as set expressions
    /// when their shape allows (see the `sets` module).
    pub fn put_set(&mut self, name: &str, ids: &[u32]) {
        self.put_ids(name).set = Some(ids.to_vec());
    }

    /// A relation of `width` columns, more than two, given as rows. A repeated
    /// row counts once, as in XLOG. [`Self::execute_plan`] refuses rows of
    /// another width than the plan's ([`PlanRefusal::RowWidth`]).
    pub fn put_rows(&mut self, name: &str, width: usize, rows: &[&[u32]]) {
        let rows = distinct(rows.iter().map(|r| r.to_vec()));
        self.put_ids(name).wide = Some((width, rows));
    }

    /// A zero-column relation: whether it holds. One nobody states and no
    /// rule derives does not hold, as any relation with no rows is empty.
    pub fn put_truth(&mut self, name: &str, holds: bool) {
        self.put_ids(name).truth = Some(holds);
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
                generated: report.generated_predicates.clone(),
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
        let generated = &rewrite.report.generated_predicates;
        // One bound argument is a set; two are a relation, so the bound pair
        // stays correlated (`magic(1, 3)`, `magic(4, 5)` never admits (1, 5)).
        // The seeds of one predicate are put together, replacing what was put
        // for it before.
        let mut sets: Vec<(&str, Vec<u32>)> = Vec::new();
        let mut pairs: Vec<(&str, Vec<(u32, u32)>)> = Vec::new();
        let id = |t: &xlog_logic::Term| match t {
            xlog_logic::Term::Integer(i) => u32::try_from(*i).ok(),
            _ => None,
        };
        for rule in &rewrite.program.rules {
            let head = &rule.head;
            if !rule.body.is_empty() || !generated.contains(&head.predicate) {
                continue;
            }
            match &head.terms[..] {
                [a] => {
                    if let Some(a) = id(a) {
                        together(&mut sets, &head.predicate, a);
                    }
                }
                [a, b] => {
                    if let (Some(a), Some(b)) = (id(a), id(b)) {
                        together(&mut pairs, &head.predicate, (a, b));
                    }
                }
                _ => {}
            }
        }
        for (name, ids) in sets {
            self.put_set(name, &ids);
        }
        for (name, rows) in pairs {
            self.put_relation(name, &rows);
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
        self.seeds.clear();
        // A signed seed is put as its number, a typed signed value is not.
        let signed = self.holds_typed(&[ScalarType::I32, ScalarType::I64]);
        for seed in &plan.magic.seeds {
            let name = &seed.relation;
            let unrepresentable = || PlanRefusal::MagicSeedUnrepresentable(name.clone());
            let mut values = seed.rows.iter().flatten();
            if values.all(|v| matches!(v, ConstValue::U32(_) | ConstValue::U64(_))) {
                self.seeds.push(name.clone());
            } else if signed {
                return Err(unrepresentable());
            }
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
                    let given = self.put(name);
                    if let Some(host) = &given.set {
                        let mut host = host.clone();
                        host.sort_unstable();
                        host.dedup();
                        if host != ids {
                            return Err(PlanRefusal::MagicSeedConflict(name.clone()));
                        }
                    }
                    given.set = Some(ids);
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
                    let given = self.put(name);
                    if let Some(host) = &given.pairs {
                        let mut host = host.clone();
                        host.sort_unstable();
                        host.dedup();
                        if host != rows {
                            return Err(PlanRefusal::MagicSeedConflict(name.clone()));
                        }
                    }
                    given.pairs = Some(rows);
                }
                _ => return Err(unrepresentable()),
            }
        }
        Ok(())
    }

    /// The head names the demand names for `plan`, or `None` for every head.
    fn demanded(&self, plan: &ExecutionPlan) -> Result<Option<Labels>, PlanRefusal> {
        let label = |name: &String| self.vocab.index_of(name);
        let queries = || -> Labels {
            plan.generated_query_rules
                .iter()
                .filter_map(|q| plan.rules_by_scc.get(q.scc_index)?.get(q.rule_index))
                .filter_map(|r| label(&r.head))
                .collect()
        };
        Ok(match &self.demand {
            Demand::All => None,
            Demand::Named(d) => Some(d.iter().filter_map(label).collect()),
            Demand::Queries => Some(queries()).filter(|h| !h.is_empty()),
            Demand::Magic { adorned, generated } => {
                let heads = self.heads(plan);
                // An adorned predicate keeps its rules; a generated magic
                // predicate may be only a seed fact, so it is checked against
                // the relations the compiler registered.
                let known = |p: &String| self.registered.iter().any(|(_, n)| n == p);
                if let Some(p) = adorned
                    .iter()
                    .find(|p| !label(p).is_some_and(|l| heads.has(l)))
                    .or_else(|| generated.iter().find(|p| !known(p)))
                {
                    return Err(PlanRefusal::DemandMismatch(p.clone()));
                }
                let d = queries().iter().chain(adorned.iter().filter_map(label));
                Some(d.collect::<Labels>()).filter(|h| !h.is_empty())
            }
        })
    }

    /// The heads some rule of `plan` derives.
    fn heads(&self, plan: &ExecutionPlan) -> Labels {
        let rules = plan.rules_by_scc.iter().flatten();
        rules.filter_map(|r| self.vocab.index_of(&r.head)).collect()
    }

    /// The plan records no arity for a head nobody declares or reads; its
    /// rules' bodies have it. Adds the ones `columns` does not have.
    fn head_widths(&self, plan: &ExecutionPlan, columns: &mut Lane<Label, usize>) {
        for rule in plan.rules_by_scc.iter().flatten() {
            let Some(l) = self.vocab.index_of(&rule.head) else {
                continue;
            };
            if !columns.has(l) {
                let known = |rel: RelId| plan.rel_arities.get(&rel).copied();
                if let Some(k) = ground::width(&rule.body, &known) {
                    columns.put(l, k);
                }
            }
        }
    }

    /// Hold in `store` what the comparisons of `plan`'s rules read.
    fn compare_as(&self, store: &mut Store, plan: &ExecutionPlan) -> Result<(), PlanRefusal> {
        let mut filters = Conjuncts::default();
        for rule in plan.rules_by_scc.iter().flatten() {
            filter_constants(&rule.body, &mut filters);
        }
        if !filters.orders.is_empty() {
            let known = plan.rel_arities.keys().filter_map(|&rel| {
                let name = self.registered.get(rel)?;
                self.types_of(name)
            });
            for &t in known.flatten() {
                if !store.order_types.contains(&t) {
                    store.order_types.push(t);
                }
            }
        }
        store.filters = filters;
        store.add_filters().map_err(PlanRefusal::Cube)
    }

    pub fn relation(&self, name: &str) -> Option<Vec<Vec<u32>>> {
        if let Some(rows) = self.vocab.index_of(name).and_then(|l| self.out.get(l)) {
            return Some(rows.to_vec());
        }
        if let Some(ans) = self
            .vocab
            .index_of(name)
            .and_then(|l| self.out_planes.get(l))
        {
            return Some(decode_rows(&self.out_plane_globals, ans));
        }
        let (_, given) = self.host.iter().find(|(n, _)| n == name)?;
        if let Some(ids) = &given.set {
            return Some(distinct(ids.iter().map(|&i| vec![i])));
        }
        if let Some((_, rows)) = &given.wide {
            return Some(rows.clone());
        }
        if let Some(holds) = given.truth {
            return Some(truth_rows(holds));
        }
        let pairs = given.pairs.as_ref()?;
        Some(pairs_to_rows(pairs))
    }

    /// Run every SCC of every stratum, in order, on one cube.
    pub fn execute_plan(&mut self, plan: &ExecutionPlan) -> Result<Report, PlanRefusal> {
        // The plan's own seeds first, so intake sees them as supplied.
        self.put_plan_seeds(plan)?;
        self.number_values();
        // Boundary: intern the data relations, once.
        self.intern(plan)?;
        // A report from another program is named as such before its seed.
        self.demanded(plan)?;
        let derived = self.heads(plan);
        let supplied = |l: Label| {
            let given = self.given(l);
            derived.has(l) || given.set.is_some() || given.pairs.is_some()
        };
        if let Some(r) = plan
            .magic
            .relations
            .iter()
            .find(|r| !self.vocab.index_of(&r.name).is_some_and(supplied))
        {
            return Err(PlanRefusal::MagicSeedMissing(r.name.clone()));
        }
        // Rows of another width than the plan's would leave the relation empty
        // under another name.
        for (rel, name) in self.registered.iter() {
            let (Some(&k), Some(&l)) = (plan.rel_arities.get(&rel), self.labels.get(rel)) else {
                continue;
            };
            let given = self.given(l);
            let wrong = given.truth.is_some() && k != 0
                || given.set.is_some() && k != 1
                || given.pairs.is_some() && k != 2
                || given.wide.as_ref().is_some_and(|(width, rows)| {
                    *width != k || k <= 2 || rows.iter().any(|r| r.len() != k)
                });
            if wrong {
                return Err(PlanRefusal::RowWidth(name.clone()));
            }
        }
        // The wide relations read by a body that does more than project them.
        let mut joined = Labels::default();
        for rule in plan.rules_by_scc.iter().flatten() {
            let plain = match &rule.body {
                RirNode::Project { input, .. } => input.as_ref(),
                other => other,
            };
            if !matches!(plain, RirNode::Scan { .. }) {
                rule.body.visit_referenced_relations(&mut |rel| {
                    if plan.rel_arities.get(&rel).is_some_and(|&k| k > 2) {
                        if let Some(&l) = self.labels.get(rel) {
                            joined.put(l);
                        }
                    }
                });
            }
        }
        let none: &[(u32, u32)] = &[];
        let host = || self.host_at.keys().map(|l| (l, self.given(l)));
        let base: Vec<(Label, &[(u32, u32)])> = host()
            .filter_map(|(l, given)| Some((l, given.pairs.as_deref()?)))
            .chain(self.empty.iter().map(|l| (l, none)))
            .collect();
        let rels: Vec<&[(u32, u32)]> = base.iter().map(|(_, r)| *r).collect();
        let ids: Vec<u64> = rels
            .iter()
            .flat_map(|r| r.iter().flat_map(|&(a, b)| [u64::from(a), u64::from(b)]))
            .chain(host().flat_map(|(_, g)| g.set.iter().flatten().map(|&i| u64::from(i))))
            .chain(
                host()
                    .filter_map(|(_, g)| g.wide.as_ref())
                    .flat_map(|(_, rows)| {
                        rows.iter().flat_map(|r| r.iter().map(|&i| u64::from(i)))
                    }),
            )
            .collect();
        let labelled = |least: usize| {
            let known = plan.rel_arities.iter().filter(move |&(_, &k)| k >= least);
            known.filter_map(|(rel, &k)| Some((*self.labels.get(*rel)?, k)))
        };
        let shape = Shape {
            arity: plan.rel_arities.iter().map(|(&rel, &k)| (rel, k)).collect(),
            columns: labelled(0).collect(),
            wide: labelled(3).collect(),
            joined,
        };
        let mut store = Store::over(ids, &rels, shape, self.read.clone())?;
        self.compare_as(&mut store, plan)?;
        let mut reingested: Vec<(Label, String)> = Vec::new();
        // One-column relations: stored sets, and the expressions of the
        // heads routed so far (`store.exprs`).
        let no_ids: Vec<u32> = Vec::new();
        let given = host().filter_map(|(l, given)| Some((l, given.set.as_ref()?)));
        for (l, ids) in given.chain(self.empty_sets.iter().map(|l| (l, &no_ids))) {
            let id = store
                .cube
                .add_set(&store.table, ids)
                .map_err(PlanRefusal::Cube)?;
            store.exprs.put(l, SetExpr::Set(id));
        }
        self.head_widths(plan, &mut store.columns);
        // Zero-column relations: stated, or false when no rule derives them.
        // A derived one gets its truth when its component ran.
        for (l, _) in store.columns.iter().filter(|(_, &k)| k == 0) {
            match self.given(l).truth {
                Some(holds) => store.truths.put(l, holds),
                None if !derived.has(l) => store.truths.put(l, false),
                None => {}
            }
        }
        let arity = |rel: RelId| plan.rel_arities.get(&rel).copied();
        let mut routed: Vec<(Label, sets::Route)> = Vec::new();
        let mut continued: Vec<Label> = Vec::new();
        let mut current: Lane<Label, u32> = base
            .iter()
            .enumerate()
            .map(|(i, (id, _))| (*id, i as u32))
            .collect();
        // Wide base relations: the rows given, or none.
        let no_rows = Vec::new();
        let given = host().filter_map(|(l, given)| {
            let (k, rows) = given.wide.as_ref()?;
            Some((l, *k, rows))
        });
        let unsupplied = self.empty_wide.iter().map(|(l, &k)| (l, k, &no_rows));
        for (l, k, rows) in given.chain(unsupplied).filter(|&(l, ..)| !derived.has(l)) {
            store.wide.put(l, k);
            let rows = refs(rows);
            if let Some(id) = store.add_head(l, &rows).map_err(PlanRefusal::Cube)? {
                store.index_rows(l, id, &rows).map_err(PlanRefusal::Cube)?;
                current.put(l, id);
            }
        }
        let sccs = self.resolve_sccs(plan);
        // Heads outside the caller's demand, minus heads a host put facts for.
        let undemanded: Labels = match &self.demanded(plan)? {
            None => Labels::default(),
            Some(d) => sccs
                .iter()
                .flat_map(|scc| scc.rules.iter().map(|(h, _)| *h))
                .filter(|&h| !d.has(h) && self.given(h).pairs.is_none())
                .collect(),
        };
        let mut undecoded = Labels::default();

        // Execution: codebook labels and cube ids only.
        let mut ran: Vec<Label> = Vec::new();
        let mut refused: Vec<(Label, Refusal)> = Vec::new();
        let mut rounds = 0;
        let mut produced: Lane<Label, Vec<Vec<u32>>> = Lane::default();
        // Heads whose SCC was refused. Every arity-2 relation has an empty
        // stand-in in the cube, so a reader of a refused head would run over
        // that stand-in and report a wrong answer as ran: refuse it instead.
        let mut refused_heads = Labels::default();
        for scc in &sccs {
            // A recursive SCC reads its inputs as relations: recursion is not
            // composed with recipes.
            if scc.recursive {
                let reads: Vec<Label> = store
                    .deferred
                    .keys()
                    .filter(|&l| self.reads_any(scc, &[l].into_iter().collect()).is_some())
                    .collect();
                for l in reads {
                    let id = Self::reingest(&mut store, &mut produced, &mut undecoded, l)?;
                    current.put(l, id);
                    reingested.push((l, "read by a recursive SCC".to_string()));
                }
            }
            // Rows a host put for a member of this SCC (facts of a derived
            // predicate) are part of its answer.
            let put: Lane<Label, Vec<Vec<u32>>> = scc
                .members
                .iter()
                .filter_map(|m| Some((m, self.given(m).rows()?)))
                .collect();
            let mut resident_tried = Labels::default();
            let outcome = loop {
                let holding: Labels = store.values.keys().collect();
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
                    members: scc.members,
                    rules,
                    recursive: scc.recursive,
                };
                let outcome = if let Err(e) = grounded {
                    Err(e)
                } else if let Ok(Grounded::Truth(h, holds)) = grounded {
                    Ok([(h, truth_rows(holds).into_iter().collect())]
                        .into_iter()
                        .collect())
                } else if scc.rules.is_empty() {
                    // A false atom in every rule: only stored facts are left.
                    Ok(scc
                        .members
                        .iter()
                        .map(|m| (m, put.get(m).cloned().unwrap_or_default()))
                        .collect())
                } else if let (Some(l), true) = (valued, scc.recursive) {
                    Err(Refusal::ReadsValue(l))
                } else if valued.is_some()
                    || !scc.recursive && scc.rules.iter().any(|(_, b)| count::counted(b).is_some())
                {
                    self.value_scc(&mut store, &current, &scc.rules, &produced, valued)
                        .map(|mut heads| {
                            for (m, rows) in put.iter() {
                                heads.at(m).extend(rows.iter().cloned());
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
                    let mut out = Lane::default();
                    let mut failed = None;
                    for (h, e) in heads.into_iter() {
                        match store.cube.set_mask(&store.table, &e) {
                            Ok(mask) => {
                                out.put(h, mask_rows(&store, &mask).into_iter().collect());
                                store.exprs.put(h, e);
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
                    for m in scc.members.iter() {
                        store.exprs.take(m);
                    }
                    match self.continuation(&store, &current, scc, &put) {
                        Some(c) => {
                            continued.extend(c.members());
                            // Outside the demand and without host put facts,
                            // a continued member never needs host rows for a
                            // recipe reader: unread outside its component it
                            // is skipped outright; read outside it lends its
                            // final presence plane to those readers. Any
                            // reader needing a cube relation decodes it lazily.
                            let mut read_outside = Labels::default();
                            if !undemanded.is_empty() {
                                for rule in plan.rules_by_scc.iter().flatten() {
                                    if !self
                                        .vocab
                                        .index_of(&rule.head)
                                        .is_some_and(|hl| scc.members.has(hl))
                                    {
                                        rule.body.visit_referenced_relations(&mut |rel| {
                                            if let Ok(l) = self.label(rel) {
                                                read_outside.put(l);
                                            }
                                        });
                                    }
                                }
                            }
                            let mut resident = Labels::default();
                            let skip: Labels = c
                                .members()
                                .filter(|&m| {
                                    let outside_demand = undemanded.has(m) && !put.has(m);
                                    if outside_demand && read_outside.has(m) {
                                        resident.put(m);
                                        false
                                    } else {
                                        outside_demand
                                    }
                                })
                                .collect();
                            let delivery = continuation::ContinuationDelivery { skip, resident };
                            let outcome = self.run_continuation(
                                &mut store,
                                &current,
                                &c,
                                &put,
                                &delivery,
                                &mut rounds,
                            );
                            if outcome.is_ok() {
                                for m in delivery.skip.iter() {
                                    undecoded.put(m);
                                }
                                for m in delivery.resident.iter() {
                                    // Never let a direct cube-relation reader
                                    // see the empty stand-in left for m.
                                    current.take(m);
                                }
                            }
                            outcome
                        }
                        None => self.recursive_scc(&mut store, &current, scc, &put, &mut rounds),
                    }
                } else {
                    self.plain_scc(&mut store, &current, scc, &undemanded, &mut undecoded)
                        .map(|mut heads| {
                            for (m, rows) in put.iter() {
                                heads.at(m).extend(rows.iter().cloned());
                            }
                            heads
                        })
                };
                // A rule that cannot substitute a deferred head reads it as a
                // relation: add it, and run the SCC again.
                let (l, why) = match &outcome {
                    Err(Refusal::Deferred(l, why)) => (*l, why.clone()),
                    Err(Refusal::NotBinary(l))
                        if store.resident.has(*l) || store.resident_rows.has(*l) =>
                    {
                        let l = *l;
                        if resident_tried.has(l) {
                            break outcome;
                        }
                        resident_tried.put(l);
                        let decoded = match store.resident.take(l) {
                            Some(ans) => {
                                let g = store.globals().map_err(PlanRefusal::Cube)?;
                                decode_rows(g, &ans)
                            }
                            None => store.resident_rows.take(l).unwrap_or_default(),
                        };
                        // This consumer cannot substitute a presence plane and
                        // asked for a cube relation: decode once, register, and
                        // answer the external download too (`undecoded` cleared).
                        if let Some(id) = store.resident_cube_ids.take(l) {
                            current.put(l, id);
                        } else {
                            store.keep(&mut current, l, &refs(&decoded))?;
                        }
                        if let Some(&id) = current.get(l) {
                            store.rebind_member_recipes(l, id);
                        }
                        produced.put(l, decoded);
                        undecoded.take(l);
                        reingested.push((
                            l,
                            "read by a consumer that needs a cube relation".to_string(),
                        ));
                        continue;
                    }
                    Err(Refusal::NotBinary(l)) if store.deferred.has(*l) => (
                        *l,
                        "read by a rule the cube's walk does not take".to_string(),
                    ),
                    // A reader that does not copy a relation's aggregates needs
                    // them as ids.
                    Err(Refusal::ReadsValue(l)) if store.values.has(*l) => {
                        let l = *l;
                        let rows = produced.get(l).cloned().unwrap_or_default();
                        if let Err(e) = store.hold(rows.iter().flatten().copied()) {
                            break Err(e);
                        }
                        store.values.take(l);
                        store.keep(&mut current, l, &refs(&rows))?;
                        reingested.push((l, "its aggregates are joined".to_string()));
                        continue;
                    }
                    _ => break outcome,
                };
                let id = Self::reingest(&mut store, &mut produced, &mut undecoded, l)?;
                current.put(l, id);
                reingested.push((l, why));
            };
            match outcome {
                Ok(heads) => {
                    ran.extend(scc.rules.iter().map(|(h, _)| *h));
                    for (head, rows) in heads.into_iter() {
                        let rows = distinct(rows.into_iter());
                        if store.values.has(head) {
                            produced.put(head, rows);
                            continue;
                        }
                        match store.width_of(head) {
                            Some(0) => {
                                store.truths.put(head, !rows.is_empty());
                                produced.put(head, rows);
                                continue;
                            }
                            // A one-column head that no expression names is
                            // stored, facts included, for later rules.
                            Some(1) if !routed.iter().any(|(h, _)| *h == head) => {
                                store.keep(&mut current, head, &refs(&rows))?;
                                produced.put(head, rows);
                                continue;
                            }
                            _ => {}
                        }
                        // Recipes hold the rules alone: a head with stated facts
                        // is read by its rows.
                        if put.has(head) {
                            store.recipes.take(head);
                        }
                        // A non-recursive derived binary head whose every rule
                        // is a recipe, with no facts put for it, stays a recipe.
                        let recipes = if scc.recursive || put.has(head) {
                            None
                        } else {
                            store.binary.get(head).cloned().flatten()
                        };
                        if let Some(list) = recipes {
                            store.deferred.put(head, list);
                        } else if store.width_of(head) != Some(1) {
                            // A routed one-column head is its expression.
                            store.keep(&mut current, head, &refs(&rows))?;
                        }
                        if !undecoded.has(head) {
                            produced.put(head, rows);
                        }
                    }
                }
                Err(reason) => {
                    for (h, _) in &scc.rules {
                        refused_heads.put(*h);
                    }
                    refused.extend(scc.rules.iter().map(|(h, _)| (*h, reason.clone())));
                }
            }
        }
        for (l, rows) in std::mem::take(&mut store.resident_rows).into_iter() {
            produced.put(l, rows);
            undecoded.take(l);
        }
        self.out_planes = std::mem::take(&mut store.resident);
        self.out_plane_globals = if self.out_planes.iter().next().is_some() {
            store.globals().map_err(PlanRefusal::Cube)?.to_vec()
        } else {
            Vec::new()
        };
        self.out = produced;
        self.read = store.read.clone();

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
                let mut kept: Vec<String> = store.deferred.keys().map(|l| name(&l)).collect();
                kept.sort();
                kept
            },
            undecoded: {
                let mut v: Vec<String> = undecoded.iter().map(|l| name(&l)).collect();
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
                Some(n) => format!("`{n}` holds aggregates, read other than as rows"),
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
            .filter_map(|(rel, name)| word_of(name).map(|w| (rel, w)))
            .collect();
        let registered: Vec<(RelId, &String)> = self
            .registered
            .iter()
            .filter(|(rel, _)| !self.words.has(*rel))
            .collect();
        let heads = plan
            .rules_by_scc
            .iter()
            .flatten()
            .map(|r| &r.head)
            .filter(|h| word_of(h).is_none());
        let host = self.host.iter().map(|(n, _)| n);
        let names = host.chain(registered.iter().map(|(_, n)| *n)).chain(heads);
        for name in names {
            vocab.intern(name).ok_or(PlanRefusal::Vocabulary)?;
        }
        // A derived head never gets an empty stand-in: a reader would read
        // it instead of the head's rows.
        let label = |name: &String| vocab.index_of(name);
        let derived: Labels = plan
            .rules_by_scc
            .iter()
            .flatten()
            .filter_map(|r| label(&r.head))
            .collect();
        let host = self.host.iter().enumerate();
        self.host_at = host
            .filter_map(|(at, (n, _))| Some((label(n)?, at)))
            .collect();
        self.empty = Labels::default();
        self.empty_sets = Labels::default();
        self.empty_wide = Lane::default();
        for (rel, name) in registered {
            let (Some(l), Some(&k)) = (label(name), plan.rel_arities.get(&rel)) else {
                continue;
            };
            let given = self.given(l);
            let (pairs, set) = (given.pairs.is_some(), given.set.is_some());
            let wide = given.wide.is_some();
            match k {
                0 => {}
                1 if !derived.has(l) && !set && !pairs => {
                    self.empty_sets.put(l);
                }
                2 if !pairs => self.empty.put(l),
                k if k > 2 && !derived.has(l) && !wide => {
                    self.empty_wide.put(l, k);
                }
                _ => {}
            }
        }
        self.labels = self
            .registered
            .iter()
            .filter_map(|(rel, name)| vocab.index_of(name).map(|l| (rel, l)))
            .collect();
        self.vocab = vocab;
        Ok(())
    }

    /// The label of a relation a body reads.
    fn label(&self, rel: RelId) -> Result<Label, Refusal> {
        self.labels
            .get(rel)
            .copied()
            .ok_or_else(|| match self.words.get(rel) {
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
    fn reads_any(&self, scc: &Scc<'_>, labels: &Labels) -> Option<Label> {
        let mut hit = None;
        for (_, body) in &scc.rules {
            body.visit_referenced_relations(&mut |rel| {
                if hit.is_none() {
                    hit = self.labels.get(rel).copied().filter(|&l| labels.has(l));
                }
            });
        }
        hit
    }

    /// Every rule of a non-recursive SCC, once.
    fn plain_scc(
        &self,
        store: &mut Store,
        current: &Lane<Label, u32>,
        scc: &Scc<'_>,
        undemanded: &Labels,
        undecoded: &mut Labels,
    ) -> Result<Lane<Label, Vec<Vec<u32>>>, Refusal> {
        let resolve = |l: Label, _: usize| lookup(current, l);
        let mut heads: Lane<Label, Vec<Vec<u32>>> = Lane::default();
        let mut recipes: Lane<Label, Option<Vec<Recipe>>> = Lane::default();
        // An undemanded head whose every rule is a binary recipe is never
        // built as rows: it is kept as its recipes.
        let mut lazy: Lane<Label, Vec<Recipe>> = Lane::default();
        for head in scc
            .rules
            .iter()
            .map(|(h, _)| *h)
            .filter(|&h| undemanded.has(h))
        {
            if lazy.has(head) {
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
                lazy.put(head, list);
            }
        }
        for (head, list) in lazy.into_iter() {
            heads.at(head);
            store.binary.put(head, Some(list));
            undecoded.put(head);
        }
        for (head, body) in &scc.rules {
            if undecoded.has(*head) {
                continue;
            }
            if let Some(e) = self.rule_set(store, current, &scc.members, body) {
                let mask = store
                    .cube
                    .set_mask(&store.table, &e)
                    .map_err(Refusal::Cube)?;
                heads.at(*head).extend(mask_rows(store, &mask));
                continue;
            }
            let rows = self.rule(store, &resolve, body)?;
            let width = rows.first().map(Vec::len).or_else(|| self.body_width(body));
            if width.is_some_and(|w| w >= 2) {
                let found = self.recipes(store, &resolve, body).ok();
                // `None` once a rule did not flatten.
                let all = recipes.take(*head).unwrap_or_else(|| Some(Vec::new()));
                let all = all.zip(found).map(|(mut list, rs)| {
                    list.extend(rs);
                    list
                });
                recipes.put(*head, all);
            }
            heads.at(*head).extend(rows);
        }
        for (head, list) in recipes.into_iter() {
            let wide = list
                .as_ref()
                .and_then(|l| l.first())
                .map_or_else(
                    || heads.get(head).and_then(|r| r.first()).map(Vec::len),
                    |r| Some(r.head.len()),
                )
                .is_some_and(|w| w > 2);
            if wide {
                store.recipes.put(head, list);
            } else {
                store.binary.put(head, list);
            }
        }
        Ok(heads)
    }

    /// Semi-naive evaluation of a recursive SCC (see the module docs).
    /// Membership of a derived pair is read on coordinate presence planes
    /// (`delta = new ∧¬ full` via `PairAnswer::andnot_assign`), a unary member
    /// on set expressions (`SetExpr::and_not` over `set_mask`), and a wide
    /// member by a linear merge of sorted rows: no key-searched set and no
    /// sorted list searched by key. `full` rows stay in the host boundary
    /// buffer only to re-add the round's relations and to download the head.
    /// Terminates: every row is over the map's ids, and a round that adds no
    /// row ends the loop. A change of coordinate domain mid-loop surfaces as
    /// the cube's typed `ForeignAnswer` refusal, never a stale comparison.
    fn recursive_scc(
        &self,
        store: &mut Store,
        outer: &Lane<Label, u32>,
        scc: &Scc<'_>,
        put: &Lane<Label, Vec<Vec<u32>>>,
        rounds: &mut usize,
    ) -> Result<Lane<Label, Vec<Vec<u32>>>, Refusal> {
        // Rows put for a member, and rules reading no SCC member, seed the
        // first delta; the others are recursive, with the positions of their
        // SCC atoms.
        let mut delta: Lane<Label, Vec<Vec<u32>>> = put.clone();
        let mut recursive: Vec<(Label, &RirNode, Vec<usize>)> = Vec::new();
        for (head, body) in &scc.rules {
            let atoms = atoms(&computed::body(body))?
                .into_iter()
                .map(|rel| self.label(rel))
                .collect::<Result<Vec<_>, _>>()?;
            let inside: Vec<usize> = (0..atoms.len())
                .filter(|&i| scc.members.has(atoms[i]))
                .collect();
            if inside.is_empty() {
                let resolve = |l: Label, _: usize| lookup(outer, l);
                let rows = self.rule(store, &resolve, body)?;
                delta.at(*head).extend(rows);
            } else {
                recursive.push((*head, *body, inside));
            }
        }

        let unary_members: Labels = scc
            .members
            .iter()
            .filter(|&m| store.columns.get(m) == Some(&1))
            .collect();
        let binary_members: Labels = scc
            .members
            .iter()
            .filter(|&m| !store.wide.has(m) && !unary_members.has(m))
            .collect();
        let mut full: Lane<Label, Vec<Vec<u32>>> =
            scc.members.iter().map(|m| (m, Vec::new())).collect();
        let mut set_exprs: Lane<Label, SetExpr> = Lane::default();
        for m in scc.members.iter() {
            if unary_members.has(m) {
                let empty = store
                    .cube
                    .add_set(&store.table, &[])
                    .map_err(Refusal::Cube)?;
                set_exprs.put(m, SetExpr::Set(empty));
            }
        }
        let mut current = outer.clone();
        loop {
            // Keep only what the member's plane/expression lacks; fold it in.
            let mut delta_ids: Lane<Label, u32> = Lane::default();
            let mut grew = false;
            for m in scc.members.iter() {
                if binary_members.has(m) {
                    let rows = delta.take(m).unwrap_or_default();
                    let mut cand = if rows.is_empty() {
                        store.cube.pair_buffer().map_err(Refusal::CubeBody)?
                    } else {
                        let id = store
                            .add(&refs(&rows))
                            .map_err(Refusal::Cube)?
                            .ok_or(Refusal::NotBinary(m))?;
                        let atom = Atom {
                            rel: id,
                            vars: [0, 1],
                        };
                        store
                            .cube
                            .body_pair(&store.table, &[atom], 2, &[], [0, 1])
                            .map_err(Refusal::CubeBody)?
                    };
                    // Project both planes under this round's frame: a computed
                    // rule may intern new values and advance the map's issue,
                    // and coordinates of an older issue are not mixed in.
                    let all_plane = if full.get(m).expect("full member put above").is_empty() {
                        store.cube.pair_buffer().map_err(Refusal::CubeBody)?
                    } else {
                        let rel = *current.get(m).expect("binary member relation");
                        let atom = Atom { rel, vars: [0, 1] };
                        store
                            .cube
                            .body_pair(&store.table, &[atom], 2, &[], [0, 1])
                            .map_err(Refusal::CubeBody)?
                    };
                    cand.andnot_assign(&all_plane).map_err(Refusal::CubeBody)?;
                    grew |= !cand.is_empty();
                    let new_rows = Self::decode(store, &cand)?;
                    let all = full.get_mut(m).expect("full member put above");
                    all.extend(new_rows.iter().cloned());
                    let add = |store: &mut Store, rows: Vec<&[u32]>| {
                        store
                            .add_head(m, &rows)
                            .map_err(Refusal::Cube)?
                            .ok_or(Refusal::NotBinary(m))
                    };
                    delta_ids.put(m, add(store, refs(&new_rows))?);
                    current.put(m, add(store, refs(&*all))?);
                    continue;
                }
                if unary_members.has(m) {
                    let rows = delta.take(m).unwrap_or_default();
                    let ids: Vec<u32> = rows.iter().map(|r| r[0]).collect();
                    let id = store
                        .cube
                        .add_set(&store.table, &ids)
                        .map_err(Refusal::Cube)?;
                    let known = set_exprs
                        .get(m)
                        .expect("unary expression put above")
                        .clone();
                    let new_expr = SetExpr::and_not(SetExpr::Set(id), known);
                    let mask = store
                        .cube
                        .set_mask(&store.table, &new_expr)
                        .map_err(Refusal::Cube)?;
                    let new_rows = mask_rows(store, &mask);
                    grew |= !new_rows.is_empty();
                    let next = SetExpr::or(
                        set_exprs
                            .get(m)
                            .expect("unary expression put above")
                            .clone(),
                        SetExpr::Set(id),
                    );
                    set_exprs.put(m, next.clone());
                    store.exprs.put(m, next);
                    full.get_mut(m)
                        .expect("full member put above")
                        .extend(new_rows);
                    continue;
                }
                // Wide member: candidate rows sorted once, then subtracted
                // from sorted `all` by one linear merge pass (no key index).
                let cand = distinct(delta.take(m).unwrap_or_default().into_iter());
                let all = full.get_mut(m).expect("full member put above");
                let new_rows = sorted_difference(&cand, all);
                grew |= !new_rows.is_empty();
                all.extend(new_rows.iter().cloned());
                all.sort_unstable();
                let add = |store: &mut Store, rows: Vec<&[u32]>| {
                    store
                        .add_head(m, &rows)
                        .map_err(Refusal::Cube)?
                        .ok_or(Refusal::NotBinary(m))
                };
                delta_ids.put(m, add(store, refs(&new_rows))?);
                current.put(m, add(store, refs(&*all))?);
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
                    delta.at(*head).extend(rows);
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
        // INVARIANT (no-mask admission): xlog-cube registers NO ILP masks
        // today, so under XLOG's executor semantics (node_dispatch: a missing
        // mask yields an empty buffer) an unmasked TensorMaskedJoin is a no-op
        // deriving an empty head with its declared schema. `rel_index` is the
        // tensor's dimension table, not body atoms, so the behaviour check
        // below does not apply to it.
        // BOUNDARY: if ILP mask registration is ever added to the cube, this
        // early return must be conditioned on mask lookup finding no mask for
        // the join's mask name; a registered mask must execute (or explicitly
        // refuse), never silently derive an empty head.
        if matches!(body, RirNode::TensorMaskedJoin { .. }) {
            return Ok(Vec::new());
        }
        // A body reading behaviour is refused as such, whatever its shape:
        // the reason must not depend on which shape check runs first.
        let mut word = None;
        body.visit_referenced_relations(&mut |rel| {
            word = word.or_else(|| self.words.get(rel).copied());
        });
        if let Some(w) = word {
            return Err(Refusal::Behaviour(w));
        }
        if let Some(c) = computed::computed(body) {
            return self.compute(store, resolve, &c?);
        }
        // A body naming a deferred head runs as recipes, substituting it.
        let leaves = atoms(body).unwrap_or_default();
        if let Some(&first) = leaves
            .iter()
            .filter_map(|r| self.label(*r).ok())
            .find(|&l| store.deferred.has(l))
            .as_ref()
        {
            return self
                .recipes(store, resolve, body)
                .and_then(|rs| Self::run_recipes(store, &rs))
                .map_err(|e| Refusal::Deferred(first, self.describe(&e)));
        }
        // So does a body with a negated atom.
        let arity = |rel: RelId| store.arity.get(rel).copied().unwrap_or(2);
        if flatten_body(body, &arity).is_ok_and(|f| !f.negated.is_empty()) {
            let rs = self.recipes(store, resolve, body)?;
            return Self::run_recipes(store, &rs);
        }
        // A join with a one-column atom is a semijoin: the body runs as a
        // recipe, the atom restricting its variable (a magic-set seed
        // is such an atom).
        // So does a join with a wide atom, whose row is a variable of its own.
        let unary = |r: &RelId| store.arity.get(*r) == Some(&1);
        let wide = |r: &RelId| store.arity.get(*r).is_some_and(|&k| k > 2);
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
        // A filter `single` does not read (another comparison, several
        // conditions) is a recipe too.
        let filter = match body {
            RirNode::Project { input, .. } => input.as_ref(),
            other => other,
        };
        if let RirNode::Filter { input, predicate } = filter {
            if matches!(input.as_ref(), RirNode::Scan { .. })
                && eq_cols(predicate).is_none()
                && eq_const(predicate).is_err()
            {
                let rs = self.recipes(store, resolve, body)?;
                return Self::run_recipes(store, &rs);
            }
        }
        match body {
            RirNode::Unit => Ok(truth_rows(true)),
            RirNode::Scan { .. } | RirNode::Filter { .. } => self.single(store, resolve, body),
            // Two columns of a wide relation kept as recipes: run them. A
            // wide head with no recipes, or a projection keeping another
            // number of columns, reads the head's n-ary relation below.
            RirNode::Project { input, columns }
                if columns.len() == 2
                    && matches!(input.as_ref(), RirNode::Scan { rel }
                    if self.label(*rel).is_ok_and(|l| {
                        store.recipes.get(l).and_then(Option::as_ref).is_some_and(|rs| {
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
                    RirNode::Scan { rel } if store.arity.get(*rel) == Some(&1) => 1,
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
            } if binds(left, *left_key)
                && binds(right, *right_key)
                && !matches!(left.as_ref(), RirNode::Scan { rel }
                    if self.label(*rel).is_ok_and(|l| store.resident.has(l)))
                && !matches!(right.as_ref(), RirNode::Scan { rel }
                    if self.label(*rel).is_ok_and(|l| store.resident.has(l))) =>
            {
                self.join(
                    store,
                    resolve,
                    (left, *left_key),
                    (right, *right_key),
                    output_columns,
                )
            }
            // A side filtered by more than a constant on its free column.
            RirNode::ChainJoin { .. } => {
                let rs = self.recipes(store, resolve, body)?;
                Self::run_recipes(store, &rs)
            }
            RirNode::Project { input, columns } => match input.as_ref() {
                RirNode::Join {
                    left,
                    right,
                    left_keys,
                    right_keys,
                    join_type: JoinType::Inner,
                } if left_keys.len() == 1
                    && right_keys.len() == 1
                    && binds(left, left_keys[0])
                    && binds(right, right_keys[0]) =>
                {
                    self.join(
                        store,
                        resolve,
                        (left, left_keys[0]),
                        (right, right_keys[0]),
                        columns,
                    )
                }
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
        if store.arity.get(rel) == Some(&1) {
            // A one-column relation: its set.
            let l = self.label(rel)?;
            if !keep.in_width(1) {
                return Err(Refusal::FilterColumn);
            }
            let set = store.exprs.get(l).ok_or(Refusal::NotASet(l))?;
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

    /// One side of a join that [`binds`].
    fn side(&self, resolve: &Resolve<'_>, pos: usize, node: &RirNode) -> Result<Side, Refusal> {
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
        let l = self.side(resolve, 0, left)?;
        let r = self.side(resolve, 1, right)?;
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
        let arity = |rel: RelId| store.arity.get(rel).copied().unwrap_or(2);
        let Flat {
            leaves,
            widths,
            class,
            distinct,
            constants,
            tests,
            orders,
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
        for t in tests.iter().map(|(_, test)| test.t) {
            self.typed(t)?;
        }
        let ordered = orders
            .iter()
            .map(|o| self.order(store, &leaves, &widths, *o))
            .collect::<Result<Vec<_>, _>>()?;
        let var = |c: usize| u8::try_from(c).map_err(|_| Refusal::Unfold("variable limit"));
        let labels = leaves
            .iter()
            .map(|r| self.label(*r))
            .collect::<Result<Vec<_>, _>>()?;
        let choices: Vec<Option<&Vec<Recipe>>> =
            labels.iter().map(|l| store.deferred.get(*l)).collect();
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
            for &(c, v) in &constants {
                let var = var(class[c])?;
                let set = store.constant(v).ok_or(Refusal::Constant)?;
                restrict.push(Restrict {
                    var,
                    set: SetExpr::Set(set),
                });
            }
            for (c, test) in &tests {
                restrict.push(Restrict {
                    var: var(class[*c])?,
                    set: store.passing(test).ok_or(Refusal::Constant)?,
                });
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
            let mut pairs = Vec::new();
            // A value neither differs from itself nor is below itself.
            let never = |var: u8| -> Result<Restrict, Refusal> {
                let set = store.nothing.ok_or(Refusal::Constant)?;
                Ok(Restrict {
                    var,
                    set: SetExpr::Set(set),
                })
            };
            for &(a, b) in &distinct {
                let vars = [var(class[a])?, var(class[b])?];
                if vars[0] == vars[1] {
                    restrict.push(never(vars[0])?);
                } else {
                    pairs.push(vars);
                }
            }
            for (order, &rel) in orders.iter().zip(&ordered) {
                let vars = [var(class[order.left])?, var(class[order.right])?];
                if vars[0] != vars[1] {
                    atoms.push(Atom { rel, vars });
                } else if order.strict {
                    restrict.push(never(vars[0])?);
                }
            }
            for (i, label) in labels.iter().enumerate() {
                if widths[i] == 1 {
                    // A one-column atom: the semijoin of its variable with
                    // the relation's set, evaluated inside the terminal.
                    let set = store
                        .exprs
                        .get(*label)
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
                    None => {
                        let rel = if negated.is_empty() && store.resident.has(*label) {
                            continuation::member_operand(*label)
                        } else {
                            resolve(*label, i)?
                        };
                        atoms.push(Atom {
                            rel,
                            vars: [var(a)?, var(b)?],
                        });
                    }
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

    /// Refused when ids that say nothing about their values may be compared as
    /// values of type `t`.
    fn typed(&self, t: ScalarType) -> Result<(), Refusal> {
        match self.untyped(t) {
            Some(name) => Err(Refusal::Untyped(t, name.to_string())),
            None => Ok(()),
        }
    }

    /// The pair relation of an order between two columns of a joined row.
    fn order(
        &self,
        store: &Store,
        leaves: &[RelId],
        widths: &[usize],
        order: Order,
    ) -> Result<u32, Refusal> {
        let type_of = |column: usize| {
            let mut first = 0;
            for (&rel, &width) in leaves.iter().zip(widths) {
                if column < first + width {
                    let types = self.types_of(self.registered.get(rel)?)?;
                    return types.get(column - first).copied();
                }
                first += width;
            }
            None
        };
        let t = type_of(order.left).ok_or(Refusal::ColumnTypes)?;
        if type_of(order.right) != Some(t) {
            return Err(Refusal::ColumnTypes);
        }
        self.typed(t)?;
        let rels = store.ordered[values::slot(t)].ok_or(Refusal::ColumnTypes)?;
        Ok(rels[usize::from(!order.strict)])
    }

    /// The rows of a disjunction of recipes: two-column heads ORed on the
    /// planes and decoded once; heads keeping every variable, the union of
    /// their witnesses.
    fn run_recipes(store: &Store, rs: &[Recipe]) -> Result<Vec<Vec<u32>>, Refusal> {
        if rs.iter().all(|r| matches!(r.head[..], [u, v] if u != v)) {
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
        let mut rows = Vec::new();
        for r in rs {
            rows.extend(Self::run_recipe(store, r)?);
        }
        Ok(distinct(rows.into_iter()))
    }

    /// Add a deferred head to the cube as a relation, from its rows.
    fn reingest(
        store: &mut Store,
        produced: &mut Lane<Label, Vec<Vec<u32>>>,
        undecoded: &mut Labels,
        l: Label,
    ) -> Result<u32, PlanRefusal> {
        let list = store.deferred.take(l);
        if undecoded.take(l) {
            // Never built: decode it now, from the recipes it was kept as.
            let rows = Self::run_recipes(store, list.as_deref().unwrap_or_default())
                .map_err(|_| PlanRefusal::Cube(CubeRefusal::UnknownRel(u32::from(l))))?;
            produced.put(l, rows);
        }
        store
            .add(&refs(produced.get(l).into_iter().flatten()))
            .map_err(PlanRefusal::Cube)?
            .ok_or(PlanRefusal::Cube(CubeRefusal::UnknownRel(u32::from(l))))
    }

    /// A recipe's head rows, built here because the head is downloaded: a
    /// head of two variables is the demanded projection
    /// ([`Cube::body_pair`]), any wider one [`CubeExecutor::head_rows`].
    fn run_recipe(store: &Store, r: &Recipe) -> Result<Vec<Vec<u32>>, Refusal> {
        if let ([u, v], true) = (&r.head[..], r.head.first() != r.head.last()) {
            let (u, v) = (*u, *v);
            return Self::decode(store, &Self::answer(store, r, [u, v])?);
        }
        if let ([_], Some(set)) = (&r.head[..], r.only_set()) {
            let mask = store.cube.set_mask(&store.table, &set);
            return Ok(mask_rows(store, &mask.map_err(Refusal::Cube)?));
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
            return Ok(mask_rows(store, &mask));
        }
        let guards = Self::guards(store, r, &r.without)?;
        Self::head_rows(store, r, &r.atoms, &negation::operands(&guards))
    }

    /// The distinct head rows of a body over `atoms` and `presence`. A
    /// variable the head leaves out is asked for one witness, so each row is
    /// built once.
    fn head_rows(
        store: &Store,
        r: &Recipe,
        atoms: &[Atom],
        presence: &[PresenceAtom<'_>],
    ) -> Result<Vec<Vec<u32>>, Refusal> {
        let mut keep: Vec<u8> = Vec::new();
        for &v in &r.head {
            if !keep.contains(&v) {
                keep.push(v);
            }
        }
        let built = match resident_split(store, atoms)? {
            None => store.cube.materialize_kept_over(
                &store.table,
                atoms,
                presence,
                r.k,
                &r.distinct,
                &r.restrict,
                &keep,
            ),
            Some((cube_atoms, mut member_planes)) => {
                member_planes.extend_from_slice(presence);
                store.cube.materialize_kept_over(
                    &store.table,
                    &cube_atoms,
                    &member_planes,
                    r.k,
                    &r.distinct,
                    &r.restrict,
                    &keep,
                )
            }
        };
        let flat = built.map_err(Refusal::CubeBody)?;
        let at: Vec<usize> = r
            .head
            .iter()
            .filter_map(|v| keep.iter().position(|x| x == v))
            .collect();
        Ok(flat
            .chunks(keep.len())
            .map(|w| at.iter().map(|&i| w[i] as u32).collect())
            .collect())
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
        Ok(decode_rows(map.globals(), ans))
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
        let Some(recipes) = store.recipes.get(wide).and_then(Option::as_ref) else {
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
    tests: Vec<(usize, Test)>,
    orders: Vec<Order>,
}

impl Conjuncts {
    /// Whether every comparison is one of numbers, which [`Self::holds`]
    /// decides on them alone.
    fn plain(&self) -> bool {
        self.orders.is_empty() && self.tests.iter().all(|(_, t)| values::plain(t.t))
    }

    fn holds(&self, row: &[u32]) -> bool {
        self.equal.iter().all(|&(a, b)| row[a] == row[b])
            && self.distinct.iter().all(|&(a, b)| row[a] != row[b])
            && self.constants.iter().all(|&(c, v)| row[c] == v)
            && self.tests.iter().all(|(c, t)| t.passes(row[*c]))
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
        if let Ok(c) = eq_const(predicate) {
            self.constants.push(c);
            return Ok(());
        }
        if let Some(order) = Order::of(predicate) {
            self.orders.push(order);
            return Ok(());
        }
        self.tests
            .push(Test::of(predicate).ok_or(Refusal::JoinFilter)?);
        Ok(())
    }

    /// The largest column named.
    fn last(&self) -> Option<usize> {
        let pairs = self.equal.iter().chain(&self.distinct);
        pairs
            .map(|&(a, b)| a.max(b))
            .chain(self.constants.iter().map(|&(c, _)| c))
            .chain(self.tests.iter().map(|(c, _)| *c))
            .chain(self.orders.iter().map(|o| o.left.max(o.right)))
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
                flat.tests
                    .extend(c.tests.into_iter().map(|(c, t)| (own[c], t)));
                flat.orders.extend(c.orders.iter().map(|o| Order {
                    left: own[o.left],
                    right: own[o.right],
                    ..*o
                }));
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
    // The class number of each root, read at the root's column.
    let mut numbers: Vec<Option<usize>> = vec![None; width];
    let mut classes = 0;
    flat.class = (0..width)
        .map(|c| {
            let r = root(&mut parent, c);
            *numbers[r].get_or_insert_with(|| {
                classes += 1;
                classes - 1
            })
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

/// Whether a join can bind this side as it stands: no filter, or `col ==
/// const` on the column beside the key.
fn binds(side: &RirNode, key: usize) -> bool {
    let RirNode::Filter { predicate, .. } = side else {
        return true;
    };
    eq_const(predicate).is_ok_and(|(c, _)| c <= 1 && c != key)
}

/// `col == const` for a constant an id can be.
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
fn mask_rows(store: &Store, mask: &[u64]) -> Vec<Vec<u32>> {
    let Ok(map) = store.table.map(&store.table.seal(), TILE) else {
        return Vec::new();
    };
    map.globals()
        .iter()
        .enumerate()
        .filter(|(p, _)| mask.get(p / 64).is_some_and(|w| w >> (p % 64) & 1 == 1))
        .map(|(_, &g)| vec![g as u32])
        .collect()
}

/// Every comparison in a filter of `n`, but the equalities of columns.
fn filter_constants(n: &RirNode, out: &mut Conjuncts) {
    match n {
        RirNode::Filter { input, predicate } => {
            if let Ok(c) = Conjuncts::of(predicate) {
                out.distinct.extend(c.distinct);
                out.constants.extend(c.constants);
                out.tests.extend(c.tests);
                out.orders.extend(c.orders);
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

/// Add `row` to what `seeds` holds for `name`.
fn together<'a, T>(seeds: &mut Vec<(&'a str, Vec<T>)>, name: &'a str, row: T) {
    match seeds.iter_mut().find(|(n, _)| *n == name) {
        Some((_, rows)) => rows.push(row),
        None => seeds.push((name, vec![row])),
    }
}

/// A zero-column relation's rows: the empty row, or none.
fn truth_rows(holds: bool) -> Vec<Vec<u32>> {
    holds.then(Vec::new).into_iter().collect()
}

fn lookup(ids: &Lane<Label, u32>, l: Label) -> Result<u32, Refusal> {
    ids.get(l).copied().ok_or(Refusal::NotBinary(l))
}

/// Rows read in place.
fn refs<'a>(rows: impl IntoIterator<Item = &'a Vec<u32>>) -> Vec<&'a [u32]> {
    rows.into_iter().map(Vec::as_slice).collect()
}

/// Rows as pairs, when every row has two columns.
fn binary(rows: &[&[u32]]) -> Option<Vec<(u32, u32)>> {
    rows.iter()
        .map(|r| match r {
            [a, b] => Some((*a, *b)),
            _ => None,
        })
        .collect()
}

/// Rows of sorted, deduplicated `a` that are absent from sorted, deduplicated
/// `b`, by one linear merge pass (no binary search, no key index).
fn sorted_difference(a: &[Vec<u32>], b: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let (mut i, mut j) = (0, 0);
    let mut out = Vec::new();
    while i < a.len() {
        while j < b.len() && b[j] < a[i] {
            j += 1;
        }
        if j == b.len() || b[j] != a[i] {
            out.push(a[i].clone());
        }
        i += 1;
    }
    out
}

/// Borrowed presence operands for recipe atoms that read a continued member
/// kept in `store.resident`, and the remaining cube relation atoms. `None`
/// leaves the recipe's own slices untouched on the common path.
type SplitRecipeAtoms<'a> = (Vec<Atom>, Vec<PresenceAtom<'a>>);

pub(crate) fn resident_split<'a>(
    store: &'a Store,
    atoms: &[Atom],
) -> Result<Option<SplitRecipeAtoms<'a>>, Refusal> {
    if !atoms
        .iter()
        .any(|a| continuation::member_of(a.rel).is_some())
    {
        return Ok(None);
    }
    let mut cube_atoms = Vec::with_capacity(atoms.len());
    let mut presence = Vec::new();
    for a in atoms {
        if let Some(m) = continuation::member_of(a.rel) {
            let plane = store.resident.get(m).ok_or(Refusal::NotBinary(m))?;
            presence.push(PresenceAtom {
                plane: plane.into(),
                vars: a.vars,
            });
        } else {
            cube_atoms.push(*a);
        }
    }
    Ok(Some((cube_atoms, presence)))
}

/// A presence projection's pairs as `[x, y]` global-id rows under `g`.
fn decode_rows(g: &[u64], ans: &PairAnswer) -> Vec<Vec<u32>> {
    if ans.words() == 0 {
        return Vec::new();
    }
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
    out
}

/// Rows in order, each once.
fn distinct(rows: impl Iterator<Item = Vec<u32>>) -> Vec<Vec<u32>> {
    let mut rows: Vec<Vec<u32>> = rows.collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn pairs_to_rows(pairs: &[(u32, u32)]) -> Vec<Vec<u32>> {
    distinct(pairs.iter().map(|&(a, b)| vec![a, b]))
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
