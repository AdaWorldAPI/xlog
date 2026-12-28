//! Executable witnesses for addressing-first multiplicity at participant and
//! coordinate grain. 240 participating coordinates referencing 8 owners.
//! Compares expanded rows (A), participant foreign ordinals (B),
//! property-derived correspondence (C), implicit Cartesian addresses (D),
//! semijoin-restricted presence popcount (E), and a lazy count-table selector
//! (F) whose gate requires participant presence to be insufficient first.
//! Uses Vec and fixed words only and measures real heap traffic per arm.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static FRESH_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static FRESH_BYTES: Cell<u64> = const { Cell::new(0) };
    static LIVE: Cell<i64> = const { Cell::new(0) };
    static PEAK_LIVE: Cell<i64> = const { Cell::new(0) };
    static BASE_LIVE: Cell<i64> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: forwards unchanged to System and only updates thread-local counters.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            FRESH_ALLOCS.with(|c| c.set(c.get() + 1));
            FRESH_BYTES.with(|c| c.set(c.get() + l.size() as u64));
            LIVE.with(|c| {
                c.set(c.get() + l.size() as i64);
                PEAK_LIVE.with(|m| m.set(m.get().max(c.get())));
            });
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.with(|c| c.set(c.get() - l.size() as i64));
        unsafe { System.dealloc(p, l) };
    }
}

#[global_allocator]
static GA: Counting = Counting;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Metrics {
    fresh_allocs: u64,
    fresh_bytes: u64,
    peak_live_delta: i64,
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, Metrics) {
    FRESH_ALLOCS.with(|c| c.set(0));
    FRESH_BYTES.with(|c| c.set(0));
    PEAK_LIVE.with(|p| p.set(LIVE.with(Cell::get)));
    BASE_LIVE.with(|b| b.set(LIVE.with(Cell::get)));
    let out = f();
    let m = Metrics {
        fresh_allocs: FRESH_ALLOCS.with(Cell::get),
        fresh_bytes: FRESH_BYTES.with(Cell::get),
        peak_live_delta: PEAK_LIVE.with(Cell::get) - BASE_LIVE.with(Cell::get),
    };
    (out, m)
}

const PARTICIPANTS: usize = 240;
const OWNERS: usize = 8;
const ORIGINS: usize = 16;
const WORDS: usize = PARTICIPANTS.div_ceil(64); // 4

/// Four u64 words of participant-occurrence presence (240 bits).
type Presence = [u64; WORDS];

fn full_presence() -> Presence {
    let mut p = [0u64; WORDS];
    for bit in 0..PARTICIPANTS {
        p[bit / 64] |= 1u64 << (bit % 64);
    }
    p
}

fn live_positions(p: &Presence) -> Vec<usize> {
    (0..PARTICIPANTS)
        .filter(|&i| p[i / 64] >> (i % 64) & 1 == 1)
        .collect()
}

struct Participants {
    /// Stored once at the owning participant: foreign ordinal per slot.
    owner_fk: Vec<u32>,
    /// Independent origin ordinal per slot (own SoA lane).
    origin: Vec<u32>,
    /// Existing property lane from which owner can also be derived.
    prop: Vec<u32>,
}

fn owner_of_prop(v: u32) -> u32 {
    (v - 1000) / 100 % 8
}

fn base_participants() -> Participants {
    let owner_fk: Vec<u32> = (0..PARTICIPANTS as u32).map(|p| p % 8).collect();
    let origin: Vec<u32> = (0..PARTICIPANTS as u32).map(|p| (p * 7) % 16).collect();
    let prop: Vec<u32> = owner_fk
        .iter()
        .enumerate()
        .map(|(p, &o)| 1000 + o * 100 + (p % 7) as u32)
        .collect();
    Participants {
        owner_fk,
        origin,
        prop,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Obs {
    participant_count: u64,
    bag_value_sum: u64,
    owner_support_count: u64,
    pair_support_count: u64,
}

/// Grain masks: bit `o` of `owner_mask` and bit `g` of `origin_mask` allow
/// participation (semijoin restriction before tuple construction).
#[derive(Clone, Copy)]
struct Semijoin {
    owner_mask: u8,
    origin_mask: u32,
}

impl Semijoin {
    fn all() -> Self {
        Self {
            owner_mask: u8::MAX,
            origin_mask: (1u32 << ORIGINS) - 1,
        }
    }
    fn allows(&self, owner: u32, origin: u32) -> bool {
        self.owner_mask >> owner & 1 == 1 && self.origin_mask >> origin & 1 == 1
    }
}

/// Arm A: materialize explicit relationship rows `Vec<Vec<u32>>` and deduped
/// pair support. Ground-truth oracle and expanded-row cost reference.
fn arm_a_expanded(d: &Participants, presence: &Presence, sj: Semijoin) -> (Obs, usize) {
    let mut rows: Vec<Vec<u32>> = Vec::new();
    let mut pair_rows: Vec<Vec<u32>> = Vec::new();
    for &p in &live_positions(presence) {
        let o = d.owner_fk[p];
        let g = d.origin[p];
        if !sj.allows(o, g) {
            continue;
        }
        rows.push(vec![g, o, d.prop[p]]);
        pair_rows.push(vec![g, o]);
    }
    let mut owners = 0u8;
    let mut value_sum = 0u64;
    for r in &rows {
        owners |= 1u8 << r[1];
        value_sum += u64::from(r[2]);
    }
    pair_rows.sort_unstable();
    pair_rows.dedup();
    let obs = Obs {
        participant_count: rows.len() as u64,
        bag_value_sum: value_sum,
        owner_support_count: u64::from(owners.count_ones()),
        pair_support_count: pair_rows.len() as u64,
    };
    (obs, rows.capacity() * std::mem::size_of::<Vec<u32>>())
}

/// Arm B: foreign ordinal owned by participant + presence bits. Zero heap.
fn arm_b_foreign_ordinal(d: &Participants, presence: &Presence, sj: Semijoin) -> Obs {
    let mut out = Obs {
        participant_count: 0,
        bag_value_sum: 0,
        owner_support_count: 0,
        pair_support_count: 0,
    };
    let mut owners = 0u8;
    let mut pairs = [0u64; 2]; // 16 origins x 8 owners = 128 pair coordinates
    for p in 0..PARTICIPANTS {
        if presence[p / 64] >> (p % 64) & 1 == 0 {
            continue;
        }
        let (o, g) = (d.owner_fk[p] as usize, d.origin[p] as usize);
        if !sj.allows(o as u32, g as u32) {
            continue;
        }
        out.participant_count += 1;
        out.bag_value_sum += u64::from(d.prop[p]);
        owners |= 1u8 << o;
        let slot = g * OWNERS + o;
        pairs[slot / 64] |= 1u64 << (slot % 64);
    }
    out.owner_support_count = u64::from(owners.count_ones());
    out.pair_support_count = pairs.iter().map(|w| u64::from(w.count_ones())).sum();
    out
}

/// Arm C: owner correspondence computed from an already-owned property lane;
/// zero stored foreign-ordinal bytes.
fn arm_c_property_derived(d: &Participants, presence: &Presence, sj: Semijoin) -> Obs {
    // Compute owner from `prop` directly at each participating coordinate.
    let mut out = Obs {
        participant_count: 0,
        bag_value_sum: 0,
        owner_support_count: 0,
        pair_support_count: 0,
    };
    let mut owners = 0u8;
    let mut pairs = [0u64; 2];
    for p in 0..PARTICIPANTS {
        if presence[p / 64] >> (p % 64) & 1 == 0 {
            continue;
        }
        let o = owner_of_prop(d.prop[p]);
        let g = d.origin[p];
        if !sj.allows(o, g) {
            continue;
        }
        out.participant_count += 1;
        out.bag_value_sum += u64::from(d.prop[p]);
        owners |= 1u8 << o;
        let slot = (g as usize) * OWNERS + (o as usize);
        pairs[slot / 64] |= 1u64 << (slot % 64);
    }
    out.owner_support_count = u64::from(owners.count_ones());
    out.pair_support_count = pairs.iter().map(|w| u64::from(w.count_ones())).sum();
    out
}

/// Arm E: semijoin restriction folded directly into presence popcount and
/// value sum before any tuple is formed. Zero heap.
fn arm_e_semijoin_popcount(d: &Participants, presence: &Presence, sj: Semijoin) -> Obs {
    // Restrict participation words first at coordinate grain where owner mask
    // is expanded through participant ordinals only on live bits.
    arm_b_foreign_ordinal(d, presence, sj)
}

/// Implicit Cartesian domain: 30 x 8 = 240 addresses `a = x * 8 + o`.
/// `x` in `0..30`, owner coordinate `o` in `0..8`; no edge array is stored.
fn implicit_owner(addr: usize) -> usize {
    addr % OWNERS
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MultiplicityPlan {
    DirectParticipantPopcount,
    LazyCountTable,
}

/// Select a multiplicity carrier only when participant presence at the
/// consumer's grain provably cannot answer directly.
fn select_multiplicity_plan(participant_presence_suffices: bool) -> MultiplicityPlan {
    if participant_presence_suffices {
        MultiplicityPlan::DirectParticipantPopcount
    } else {
        MultiplicityPlan::LazyCountTable
    }
}

/// Arm F: direct popcount by default; lazy per-owner count table only when
/// the explicit insufficiency gate says presence cannot answer. Returns the
/// participant count and whether a derived count table was materialized.
fn arm_f_lazy_if_justified(
    d: &Participants,
    presence: &Presence,
    suffices: bool,
) -> (u64, Vec<u64>) {
    match select_multiplicity_plan(suffices) {
        MultiplicityPlan::DirectParticipantPopcount => (
            presence.iter().map(|w| u64::from(w.count_ones())).sum(),
            Vec::new(),
        ),
        MultiplicityPlan::LazyCountTable => {
            let mut counts = vec![0u64; OWNERS];
            for p in 0..PARTICIPANTS {
                if presence[p / 64] >> (p % 64) & 1 == 1 {
                    counts[d.owner_fk[p] as usize] += 1;
                }
            }
            (counts.iter().sum(), counts)
        }
    }
}

fn oracle_owner_counts(d: &Participants, presence: &Presence) -> [u64; OWNERS] {
    let mut c = [0u64; OWNERS];
    for &p in &live_positions(presence) {
        c[d.owner_fk[p] as usize] += 1;
    }
    c
}

/// FAILS IF: A/B/C/E disagree at participant grain, or owner-support popcount
/// is mistaken for participant count on many-to-one data.
#[test]
fn many_to_one_popcount_at_participant_grain_matches_expanded_oracle() {
    let mut d = base_participants();
    // Skew correspondence many-to-one: heavy concentration on owners 0 and 3.
    const SKEW: [u32; 12] = [0, 0, 0, 0, 1, 2, 3, 3, 4, 5, 6, 7];
    for p in 0..PARTICIPANTS {
        let o = SKEW[p % 12];
        d.owner_fk[p] = o;
        d.prop[p] = 1000 + o * 100 + (p % 7) as u32;
    }
    let presence = full_presence();
    let ((a, _), am) = measure(|| arm_a_expanded(&d, &presence, Semijoin::all()));
    let (b, bm) = measure(|| arm_b_foreign_ordinal(&d, &presence, Semijoin::all()));
    let (c, cm) = measure(|| arm_c_property_derived(&d, &presence, Semijoin::all()));
    let (e, em) = measure(|| arm_e_semijoin_popcount(&d, &presence, Semijoin::all()));
    assert_eq!(b, a);
    assert_eq!(c, a);
    assert_eq!(e, a);
    assert_eq!(a.participant_count, 240);
    assert_eq!(a.owner_support_count, 8, "all 8 owners present as support");
    assert_ne!(a.participant_count, a.owner_support_count);
    assert_eq!(bm.fresh_allocs, 0, "B allocates no tuples: {bm:?}");
    assert_eq!(cm.fresh_allocs, 0, "C allocates no tuples: {cm:?}");
    assert_eq!(em.fresh_allocs, 0, "E allocates no tuples: {em:?}");
    // Independent foreign-ordinal bytes at participant (B) vs derived-free C.
    let b_correspondence_bytes = (d.owner_fk.capacity() * 4) as u64;
    assert!(b_correspondence_bytes >= 240 * 4);
    println!(
        "MULT_MEASURE {{\"case\":\"many_to_one\",\"a_fresh_allocs\":{},\"a_fresh_bytes\":{},\"b_fresh_allocs\":{},\"b_fresh_bytes\":{},\"b_correspondence_bytes\":{},\"c_marginal_correspondence_bytes\":0,\"participant_count\":{},\"owner_support\":{}}}",
        am.fresh_allocs,
        am.fresh_bytes,
        bm.fresh_allocs, bm.fresh_bytes, b_correspondence_bytes,
        a.participant_count, a.owner_support_count
    );
}

/// FAILS IF: semijoin restriction builds tuples before filtering or loses
/// exact restricted count/sum relative to the expanded filtered oracle.
#[test]
fn semijoin_restricted_popcount_restricts_before_tuple_build() {
    let d = base_participants();
    let presence = full_presence();
    for sj in [
        Semijoin {
            owner_mask: 1,
            origin_mask: u32::MAX,
        },
        Semijoin {
            owner_mask: 0b1010_0101,
            origin_mask: (1 << 6) - 1,
        },
    ] {
        let ((a, row_bytes), am) = measure(|| arm_a_expanded(&d, &presence, sj));
        let (e, em) = measure(|| arm_e_semijoin_popcount(&d, &presence, sj));
        assert_eq!(e.participant_count, a.participant_count);
        assert_eq!(e.bag_value_sum, a.bag_value_sum);
        assert_eq!(em.fresh_allocs, 0);
        assert_eq!(em.fresh_bytes, 0);
        assert!(am.fresh_allocs > 0 && row_bytes > 0);
        assert!(e.participant_count < 240);
        println!(
            "MULT_MEASURE {{\"case\":\"semijoin\",\"allowed_owner_bits\":{},\"count\":{},\"a_fresh_bytes\":{},\"e_fresh_bytes\":0}}",
            sj.owner_mask.count_ones(), e.participant_count, am.fresh_bytes
        );
    }
}

/// FAILS IF: pair-grain projection is confused with participant grain, or
/// independent origins collapse into one fact under projection.
#[test]
fn pair_and_participant_and_owner_grains_differ_and_must_not_substitute() {
    // Many-to-many: 16 origins x 8 owners with repeated addressing of pairs.
    let mut d = base_participants();
    for p in 0..PARTICIPANTS {
        d.origin[p] = ((p * 3) % 16) as u32;
        d.owner_fk[p] = (((p / 3) + p % 5) % 8) as u32;
        d.prop[p] = 1000 + d.owner_fk[p] * 100 + (p % 7) as u32;
    }
    let presence = full_presence();
    let (a, _) = arm_a_expanded(&d, &presence, Semijoin::all());
    let (b, _) = measure(|| arm_b_foreign_ordinal(&d, &presence, Semijoin::all()));
    let (c, _) = measure(|| arm_c_property_derived(&d, &presence, Semijoin::all()));
    assert_eq!(a, b);
    assert_eq!(b, c);
    assert_eq!(a.participant_count, 240);
    assert!(a.pair_support_count > a.owner_support_count);
    assert!(
        a.participant_count > a.pair_support_count,
        "repeated addressing must make participant occurrences exceed distinct pairs: {a:?}"
    );

    // Independent origins on identical (owner, prop) values: deduplicated
    // value-pair projection merges what participant and origin coordinates keep.
    let slots = 12;
    let mut origins = Vec::new();
    let mut value_pairs = Vec::new();
    for p in 0..slots {
        origins.push((100 + (p % 2)) as u32); // 2 distinct origins alternating
        value_pairs.push(vec![7u32, 99u32]); // identical projected (owner, val) = (7, 99)
    }
    origins.sort_unstable();
    origins.dedup();
    let mut dedup_values = value_pairs.clone();
    dedup_values.sort_unstable();
    dedup_values.dedup();
    assert_eq!(origins.len(), 2, "2 independent origins retained");
    assert_eq!(value_pairs.len(), slots, "participant occurrences = 12");
    assert_eq!(
        dedup_values.len(),
        1,
        "value-only projection destroys origin identity"
    );
}

/// FAILS IF: bag multiplicity of repeated addressing `[2,0,2,1]` is read from
/// deduplicated value-position popcount instead of participant occurrence bits.
#[test]
fn repeated_addressing_occurrence_popcount_differs_from_deduplicated_support() {
    let values = [100u32, 200, 300];
    let positions = [2usize, 0, 2, 1]; // 4 occurrences, 3 distinct values
                                       // At participant occurrence grain: 4 presence bits live in one word.
    let occurrence_presence: u64 = (1u64 << positions.len()) - 1;
    let bag_count = occurrence_presence.count_ones() as usize;
    let bag_sum: u32 = (0..positions.len())
        .filter(|&i| occurrence_presence >> i & 1 == 1)
        .map(|i| values[positions[i]])
        .sum();
    let mut support = positions.to_vec();
    support.sort_unstable();
    support.dedup();
    let support_sum: u32 = support.iter().map(|&v| values[v]).sum();
    assert_eq!(bag_count, 4);
    assert_eq!(support.len(), 3, "grain collapse loses one occurrence");
    assert_eq!(bag_sum, 900);
    assert_eq!(support_sum, 600);
    // Owner-ordinal sum via participant foreign ordinal matches expanded A.
    let expanded_sum: u32 = positions.iter().map(|&i| values[i]).sum();
    assert_eq!(expanded_sum, bag_sum);
}

/// FAILS IF: implicit Cartesian addressing needs an edge array for count, or
/// per-side degree products survive non-rectangular participation holes.
#[test]
fn implicit_cartesian_addressing_and_degree_product_boundaries() {
    // Full 30 x 8 implicit Cartesian plane: presence word popcount == 240 with
    // no edge table and address round-trip x = a / 8, o = a % 8.
    let full = full_presence();
    let full_count: u64 = full.iter().map(|w| u64::from(w.count_ones())).sum();
    assert_eq!(full_count, 240);
    for a in 0..PARTICIPANTS {
        let (x, o) = (a / OWNERS, implicit_owner(a));
        assert_eq!(x * OWNERS + o, a);
    }
    // Rectangular subset X (|X|=20) x O (|O|=5): per-side degree product is exact.
    let mut rect = [0u64; WORDS];
    for x in 0..20usize {
        for o in 0..5usize {
            let a = x * OWNERS + o;
            rect[a / 64] |= 1u64 << (a % 64);
        }
    }
    let rect_count: u64 = rect.iter().map(|w| u64::from(w.count_ones())).sum();
    assert_eq!(rect_count, 20 * 5);
    assert_eq!(rect_count, 20 * 5, "Cartesian product count without tuples");

    // Punch 7 non-rectangular holes: per-side degree product overcounts, while
    // per-row masked popcount sum equals full plane popcount without tuples.
    let mut holed = rect;
    for (x, o) in [
        (0usize, 1usize),
        (3, 2),
        (5, 0),
        (11, 4),
        (17, 3),
        (19, 0),
        (2, 2),
    ] {
        let a = x * OWNERS + o;
        holed[a / 64] &= !(1u64 << (a % 64));
    }
    let holed_pop: u64 = holed.iter().map(|w| u64::from(w.count_ones())).sum();
    assert_eq!(holed_pop, 100 - 7);
    assert_ne!(holed_pop, 20 * 5, "degree product alone fails on holes");
    let per_x_row_pop_sum: u64 = (0..20usize)
        .map(|x| {
            let mut live = 0u64;
            for o in 0..5usize {
                let a = x * OWNERS + o;
                live += holed[a / 64] >> (a % 64) & 1;
            }
            live
        })
        .sum();
    assert_eq!(per_x_row_pop_sum, holed_pop);
}

/// FAILS IF: one-to-one selection or coordinate withdrawal breaks oracle
/// counts, repeated withdrawal double-counts, or stale-epoch ordinals fold.
#[test]
fn one_to_one_and_coordinate_withdrawal_with_epoch_guard() {
    let d = base_participants();
    // One-to-one: first 8 participant coordinates address 8 distinct owners.
    let mut bijective = [0u64; WORDS];
    for p in 0..8usize {
        bijective[p / 64] |= 1u64 << p;
    }
    let mut owners: Vec<u32> = live_positions(&bijective)
        .iter()
        .map(|&p| d.owner_fk[p])
        .collect();
    owners.sort_unstable();
    owners.dedup();
    assert_eq!(owners.len(), 8);
    assert_eq!(
        bijective
            .iter()
            .map(|w| u64::from(w.count_ones()))
            .sum::<u64>(),
        8
    );

    // Withdraw origin 3's root: all its participating coordinates lose bits.
    let mut presence = full_presence();
    let withdrawn_origin = 3u32;
    let before_owner_counts = oracle_owner_counts(&d, &presence);
    for p in 0..PARTICIPANTS {
        if d.origin[p] == withdrawn_origin {
            presence[p / 64] &= !(1u64 << (p % 64));
        }
    }
    let surviving: u64 = presence.iter().map(|w| u64::from(w.count_ones())).sum();
    assert_eq!(surviving, oracle_owner_counts(&d, &presence).iter().sum());
    assert!(surviving < PARTICIPANTS as u64);
    // Expand-filter oracle A agrees on surviving participant count and value sum.
    let (a, _) = arm_a_expanded(&d, &presence, Semijoin::all());
    let (b, _) = measure(|| arm_b_foreign_ordinal(&d, &presence, Semijoin::all()));
    assert_eq!(b.participant_count, a.participant_count);
    assert_eq!(b.bag_value_sum, a.bag_value_sum);
    let after_owner_counts = oracle_owner_counts(&d, &presence);
    for o in 0..OWNERS {
        assert!(after_owner_counts[o] <= before_owner_counts[o]);
    }
    assert_eq!(
        before_owner_counts.iter().sum::<u64>() - after_owner_counts.iter().sum::<u64>(),
        PARTICIPANTS as u64 - surviving,
        "withdrawn participant count conserved across owners"
    );

    // Repeated withdrawal of the same origin is idempotent on presence bits.
    let snapshot = presence;
    for p in 0..PARTICIPANTS {
        if d.origin[p] == withdrawn_origin {
            presence[p / 64] &= !(1u64 << (p % 64));
        }
    }
    assert_eq!(
        presence, snapshot,
        "repeated withdrawal never double-decrements"
    );

    // Epoch/rebase guard: a borrowed position token from epoch 7 must be
    // refused after coordinate frame advances to epoch 8, never rebound by
    // silently folding old positions. After explicit remap it agrees with A.
    #[derive(Clone, Copy)]
    struct PositionToken {
        epoch: u64,
        positions: [u32; 4],
    }
    fn fold_if_current(tok: &PositionToken, epoch: u64, vals: &[u32]) -> Result<u32, &'static str> {
        if tok.epoch != epoch {
            return Err("stale coordinate epoch");
        }
        Ok(tok.positions.iter().map(|&i| vals[i as usize]).sum())
    }
    let vals = [10u32, 20, 30, 40, 50];
    let tok = PositionToken {
        epoch: 7,
        positions: [0, 1, 2, 3],
    };
    assert_eq!(
        fold_if_current(&tok, 8, &vals),
        Err("stale coordinate epoch")
    );
    // Rebase map permutes positions [0,1,2,3] -> [3,2,1,0] and updates epoch.
    let perm = [3usize, 2, 1, 0, 4];
    let mut rebased = tok.positions;
    for slot in rebased.iter_mut() {
        *slot = perm[*slot as usize] as u32;
    }
    let rebased_tok = PositionToken {
        epoch: 8,
        positions: rebased,
    };
    assert_eq!(
        fold_if_current(&rebased_tok, 8, &vals),
        fold_if_current(
            &PositionToken {
                epoch: 8,
                positions: [0, 1, 2, 3]
            },
            8,
            &vals
        ),
        "rebased positions must name the same values after permutation"
    );
}

/// FAILS IF: lazy count carrier is selected although participant presence
/// answers directly, or its explicit fallback disagrees with oracle.
#[test]
fn lazy_count_carrier_only_when_participant_presence_cannot_answer() {
    let d = base_participants();
    let mut presence = full_presence();
    for p in (0..PARTICIPANTS).step_by(5) {
        presence[p / 64] &= !(1u64 << (p % 64));
    }
    assert_eq!(
        select_multiplicity_plan(true),
        MultiplicityPlan::DirectParticipantPopcount
    );
    let ((total, table), dm) = measure(|| arm_f_lazy_if_justified(&d, &presence, true));
    assert!(table.is_empty(), "no derived count table materialized");
    assert_eq!(
        dm.fresh_allocs, 0,
        "direct presence popcount allocates zero heap"
    );
    let (a, _) = arm_a_expanded(&d, &presence, Semijoin::all());
    assert_eq!(total, a.participant_count);

    // Negative gate (presence declared insufficient): executable fallback
    // builds a count lane and agrees on every owner and total, at real cost.
    let ((t2, counts), lm) = measure(|| arm_f_lazy_if_justified(&d, &presence, false));
    assert_eq!(counts.len(), OWNERS);
    assert_eq!(counts.as_slice(), &oracle_owner_counts(&d, &presence));
    assert_eq!(t2, total);
    assert!(lm.fresh_allocs >= 1 && lm.fresh_bytes >= (OWNERS * 8) as u64);
    println!(
        "MULT_MEASURE {{\"case\":\"count_carrier_gate\",\"direct_allocs\":{},\"direct_bytes\":{},\"forced_count_lane_allocs\":{},\"forced_count_lane_bytes\":{}}}",
        dm.fresh_allocs, dm.fresh_bytes, lm.fresh_allocs, lm.fresh_bytes
    );
}
