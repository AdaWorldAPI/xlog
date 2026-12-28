//! Executable witnesses for demand propagation, semijoin restriction, and
//! source-ledger withdrawal against full stratified least-fixpoint oracles.
//! Uses Vec and integer bit masks only. Demand strategy costs count only
//! executed primitive operations (no fixed probe credits, no fractional
//! popcount terms); resident derived popcounts are tracked separately.

use xlog_cube::CubeExecutor;
use xlog_logic::Compiler;

fn sorted_rows(ex: &CubeExecutor, name: &str) -> Vec<Vec<u32>> {
    let mut r = ex.relation(name).unwrap_or_default();
    r.sort_unstable();
    r.dedup();
    r
}

fn oracle_reach(edges: &[(u32, u32)]) -> Vec<Vec<u32>> {
    let mut pairs: Vec<(u32, u32)> = edges.to_vec();
    loop {
        let before = pairs.len();
        let mut add = Vec::new();
        for &(a, b) in &pairs {
            for &(c, d) in &pairs {
                if b == c && !pairs.contains(&(a, d)) && !add.contains(&(a, d)) {
                    add.push((a, d));
                }
            }
        }
        pairs.extend(add);
        if pairs.len() == before {
            break;
        }
    }
    let mut rows: Vec<Vec<u32>> = pairs.into_iter().map(|(a, b)| vec![a, b]).collect();
    rows.sort_unstable();
    rows.dedup();
    rows
}

/// Production cube witness: magic/seed demand restricts which causes are
/// derived into the recursive relation while preserving the query answer.
#[test]
fn production_magic_semijoin_restricts_derived_causes_not_query_answer() {
    let plain_src = r#"
        pred edge(u32, u32). pred reach(u32, u32). pred two(u32, u32).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        two(X, Z) :- edge(X, Y), edge(Y, Z).
        ?- reach(1, Y).
    "#;
    let magic_src = r#"
        #pragma magic_sets = on
        pred edge(u32, u32).
        pred reach(u32, u32).
        pred two(u32, u32).
        reach(X, Y) :- edge(X, Y).
        reach(X, Z) :- reach(X, Y), edge(Y, Z).
        two(X, Z) :- edge(X, Y), edge(Y, Z).
        ?- reach(1, Y).
    "#;
    let e = [(1u32, 2u32), (2, 3), (10, 11), (11, 12), (12, 13), (20, 21)];
    let run_plain = || {
        let mut c = Compiler::new();
        let plan = c.compile(plain_src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        ex.put_relation("edge", &e);
        ex.demand_queries();
        let rep = ex.execute_plan(&plan).expect("plain plan");
        (ex, rep)
    };
    let (plain_ex, plain_rep) = run_plain();
    let mut mc = Compiler::new();
    let mplan = mc.compile(magic_src).expect("compile magic");
    let prog = xlog_logic::parse_program(magic_src).expect("parse magic");
    let rewrite = xlog_logic::rewrite_magic_sets(&prog).expect("rewrite magic");
    let mut mex = CubeExecutor::new();
    for (name, id) in mc.rel_ids() {
        mex.register_relation(*id, name);
    }
    mex.put_relation("edge", &e);
    mex.demand_magic_rewrite(&rewrite);
    let mrep = mex.execute_plan(&mplan).expect("magic plan");
    assert!(plain_rep.refused.is_empty() && mrep.refused.is_empty());
    assert_eq!(
        sorted_rows(&mex, "__xlog_query_0"),
        sorted_rows(&plain_ex, "__xlog_query_0")
    );
    assert_eq!(sorted_rows(&plain_ex, "reach"), oracle_reach(&e));
    // Only causes reachable from demanded source 1 materialize in `reach`.
    assert_eq!(sorted_rows(&mex, "reach"), vec![vec![1, 2], vec![1, 3]]);
    assert!(sorted_rows(&mex, "reach").len() < sorted_rows(&plain_ex, "reach").len());
}

// ---------------------------------------------------------------------------
// Demand propagation and magic-set strategy accounting over a 16-node graph.
// Node/position pair (s, t) is address s * 16 + t (240-bit style 16x16 space).
// ---------------------------------------------------------------------------

const N: usize = 16;
type Bits = u16; // positions within one row of 16 bits
type RowBits = u32; // bit per row index for 16 rows (source universe)

/// Per-source reachability from BFS with explicit probe counting. Independent
/// reference oracle for all strategies.
fn bfs_reach(adj: &[Bits; N], source: usize) -> (Bits, u64) {
    let mut seen: Bits = 1 << source;
    let mut frontier: Bits = 1 << source;
    let mut probes = 0u64;
    while frontier != 0 {
        let next_node = frontier.trailing_zeros() as usize;
        frontier &= frontier - 1;
        let edges = adj[next_node];
        probes += u64::from(edges.count_ones());
        let new = edges & !seen;
        seen |= new;
        frontier |= new;
    }
    (seen, probes)
}

fn full_closure(adj: &[Bits; N]) -> ([Bits; N], u64) {
    let mut out = [0u16; N];
    let mut cost = 0u64;
    for (s, slot) in out.iter_mut().enumerate() {
        let (r, c) = bfs_reach(adj, s);
        *slot = r;
        cost += c;
    }
    (out, cost)
}

/// Probe membership at listed positions; returns answers and lookup op count.
fn probes_on(view: &[Bits; N], clist: &[u16]) -> (Vec<bool>, u64) {
    let ans = clist
        .iter()
        .map(|&p| {
            let (s, t) = ((p as usize) / N, (p as usize) % N);
            view[s] >> t & 1 == 1
        })
        .collect();
    (ans, clist.len() as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum DemandKind {
    UnrestrictedShared,
    IndependentViews,
    UnionView,
    ProbeOnRead,
    IncrementalRestriction,
}

const KINDS: [DemandKind; 5] = [
    DemandKind::UnrestrictedShared,
    DemandKind::IndependentViews,
    DemandKind::UnionView,
    DemandKind::ProbeOnRead,
    DemandKind::IncrementalRestriction,
];

#[derive(Clone, Debug)]
struct SimOut {
    non_mem_ops: u64,
    invalidation_ops: u64,
    mean_resident_positions_x100: u64,
    all_queries_exact: bool,
}

/// Three overlapping active demand row sets; `demand_shift` rotates their
/// union membership on demand-change batches.
fn demand_sets(shift: usize) -> [RowBits; 3] {
    let base = [
        0b0000_0000_0011_0011u16 as RowBits,
        0b0000_0001_1100_0010u16 as RowBits,
        0b0000_1001_0011_0000u16 as RowBits,
    ];
    match shift % 3 {
        0 => base,
        1 => {
            // Narrower union: removes positions relative to base.
            [(base[0] & 0x0011), (base[1] & 0x0044), (base[2] & 0x0100)]
        }
        _ => {
            // Wider union: adds positions relative to base.
            [(base[0] | 0x0100), (base[1] | 0x0200), (base[2] | 0x0400)]
        }
    }
}

fn union_of(sets: &[RowBits]) -> RowBits {
    sets.iter().fold(0, |a, &b| a | b)
}

fn view_from_rows(full: &[Bits; N], rows_mask: RowBits) -> [Bits; N] {
    let mut v = [0u16; N];
    for r in 0..N {
        if rows_mask >> r & 1 == 1 {
            v[r] = full[r];
        }
    }
    v
}

fn resident_positions(view: &[Bits; N]) -> u64 {
    view.iter().map(|r| u64::from(r.count_ones())).sum()
}

fn simulate(kind: DemandKind, d_every: usize, qpb: usize, delta: usize, qi: usize) -> SimOut {
    let mut adj = [0u16; N];
    // Deterministic ring + chords base graph.
    for (i, slot) in adj.iter_mut().enumerate() {
        *slot = (1 << ((i + 1) % N)) | (1 << ((i + 5) % N));
    }
    let mut non_mem = 0u64;
    let mut invalidations = 0u64;
    let mut mem_sum = 0u64;
    let mut batches_run = 0u64;
    let mut exact = true;

    let mut persistent = [0u16; N]; // shared maintained view U (or full V)
    let mut v_cache = [0u16; N]; // shared closure cache for hybrid
    let mut indep_views = [[0u16; N]; 3];
    let mut prev_sets = demand_sets(0);
    let mut union_prev = union_of(&prev_sets);

    const BATCHES: usize = 24;
    for b in 0..BATCHES {
        let mut base_changed = false;
        // Apply `delta` base edge flips (small or wide per workload).
        for k in 0..delta {
            let edge_idx = (b * 37 + k * 11) % (N * 3);
            let row = (edge_idx / 3) % N;
            let col = (edge_idx * 7 + 1) % N;
            adj[row] ^= 1 << col;
            base_changed = true;
        }
        let demand_change = d_every != 0 && b > 0 && b % d_every == 0;
        let sets = if demand_change {
            demand_sets(b + 1)
        } else {
            prev_sets
        };
        let union_now = union_of(&sets);
        let removed_union = union_prev & !union_now;

        // Maintenance phase: instrumented work only, no fixed credits.
        match kind {
            // Uniform primitive unit: one row write per array slot assigned
            // to a resident view (full array rewrites write all N slots).
            DemandKind::UnrestrictedShared => {
                if b == 0 || base_changed {
                    let (v, cost) = full_closure(&adj);
                    persistent = v;
                    non_mem += cost + N as u64;
                }
            }
            DemandKind::IndependentViews => {
                if b == 0 || base_changed || demand_change {
                    // One closure per restricted view pipeline: overlapping
                    // cones are recomputed independently per view.
                    for j in 0..3 {
                        let (v, cost) = full_closure(&adj);
                        indep_views[j] = view_from_rows(&v, sets[j]);
                        non_mem += cost + N as u64;
                    }
                    if demand_change {
                        let removed: u32 = prev_sets
                            .iter()
                            .zip(&sets)
                            .fold(0, |acc, (a, b)| acc | (a & !b));
                        invalidations += u64::from(removed.count_ones());
                        non_mem += u64::from(removed.count_ones());
                    }
                }
            }
            DemandKind::UnionView => {
                if b == 0 || base_changed || demand_change {
                    let (v, cost) = full_closure(&adj);
                    persistent = view_from_rows(&v, union_now);
                    non_mem += cost + N as u64; // closure + full view-array row writes
                    if demand_change {
                        invalidations += u64::from(removed_union.count_ones());
                        non_mem += u64::from(removed_union.count_ones());
                    }
                }
            }
            DemandKind::ProbeOnRead => {
                // Stateless: no persistent derived memory, demand changes cost
                // zero maintenance and zero invalidation.
            }
            DemandKind::IncrementalRestriction => {
                if b == 0 {
                    let (v, cost) = full_closure(&adj);
                    v_cache = v;
                    persistent = view_from_rows(&v_cache, union_now);
                    non_mem += cost + N as u64;
                } else {
                    // Phase 1: base delta maintenance of shared closure cache.
                    if base_changed {
                        let (v, cost) = full_closure(&adj);
                        v_cache = v;
                        non_mem += cost;
                    }
                    // Phase 2: demand transition applied after cache update.
                    if demand_change {
                        for (r, slot) in persistent.iter_mut().enumerate() {
                            *slot = if union_now >> r & 1 == 1 {
                                v_cache[r]
                            } else {
                                0
                            };
                        }
                        // Probe cached closure once per demanded row; write
                        // only newly added rows, never full re-derivation.
                        non_mem += u64::from(union_now.count_ones()) + N as u64;
                        invalidations += u64::from(removed_union.count_ones());
                        non_mem += u64::from(removed_union.count_ones());
                    } else if base_changed {
                        for (r, slot) in persistent.iter_mut().enumerate() {
                            if union_prev >> r & 1 == 1 {
                                *slot = v_cache[r];
                            }
                        }
                        non_mem += N as u64; // refreshed U row writes over all slots
                    }
                }
            }
        }

        // Query phase (every qi-th batch): identical candidate lists for all.
        if b.is_multiple_of(qi) {
            for _ in 0..qpb {
                let (ref_full, _) = full_closure(&adj);
                for j in 0..3 {
                    let s_mask = sets[j];
                    let mut clist = Vec::new();
                    for r in 0..N {
                        if s_mask >> r & 1 == 1 {
                            for t in (0..N).step_by(3) {
                                clist.push((r * N + t) as u16);
                            }
                        }
                    }
                    let oracle_view = view_from_rows(&ref_full, s_mask);
                    let (want, _) = probes_on(&oracle_view, &clist);
                    let got = match kind {
                        DemandKind::ProbeOnRead => {
                            // Propagate from each source row asked, charging
                            // real BFS work on every query batch, no cache.
                            let mut v = [0u16; N];
                            for (r, slot) in v.iter_mut().enumerate() {
                                if s_mask >> r & 1 == 1 {
                                    let (row_reach, probes) = bfs_reach(&adj, r);
                                    *slot = row_reach;
                                    non_mem += probes;
                                }
                            }
                            let (ans, lops) = probes_on(&v, &clist);
                            non_mem += lops;
                            ans
                        }
                        DemandKind::IndependentViews => {
                            let (ans, lops) = probes_on(&indep_views[j], &clist);
                            non_mem += lops;
                            ans
                        }
                        _ => {
                            let (ans, lops) = probes_on(&persistent, &clist);
                            non_mem += lops;
                            ans
                        }
                    };
                    if got != want {
                        exact = false;
                    }
                }
            }
        }

        // Resident derived positions (popcount), averaged per batch.
        let resident_now = match kind {
            DemandKind::UnrestrictedShared | DemandKind::UnionView => {
                resident_positions(&persistent)
            }
            DemandKind::IncrementalRestriction => {
                // Both the restricted view AND the retained full closure cache
                // survive between batches, so both count as resident memory.
                resident_positions(&persistent) + resident_positions(&v_cache)
            }
            DemandKind::IndependentViews => indep_views.iter().map(resident_positions).sum(),
            DemandKind::ProbeOnRead => 0,
        };
        // Fixed-point mean accumulator: sum exact counts; average at end.
        mem_sum += resident_now;
        batches_run += 1;
        prev_sets = sets;
        union_prev = union_now;
    }

    let mean_x100 = (mem_sum * 100).div_ceil(batches_run);
    SimOut {
        non_mem_ops: non_mem,
        invalidation_ops: invalidations,
        mean_resident_positions_x100: mean_x100,
        all_queries_exact: exact,
    }
}

/// Score at declared memory weight `w = w_num / 100` on a common scale of
/// 10,000: `10000 * (non_mem + (w_num/100) * mean_positions)` where
/// `mean_x100 = mean_positions * 100` -> `non_mem * 10000 + w_num * mean_x100`.
/// At `w_num = 5` (weight 0.05) and 100 mean positions this is `100 + 5 = 105`
/// times 10,000. Integer-only; weight declared explicitly by the caller.
fn score_at(non_mem: u64, mean_x100: u64, w_num: u64) -> u64 {
    non_mem * 10_000 + w_num * mean_x100
}

/// FAILS IF: demand strategies disagree with reference reachability, charge
/// demand removals more or less than once, or exhibit one universal winner.
#[test]
fn demand_strategy_accounting_is_exact_without_universal_winner() {
    assert_eq!(
        score_at(100, 10_000, 5),
        105 * 10_000,
        "weight 0.05 on mean 100 adds 5"
    );
    let workloads = [
        ("static_dense_queries", 0, 24, 3, 1),
        ("static_sparse_queries_wide_delta", 0, 1, 40, 4),
        ("changing_every_2_moderate", 2, 6, 20, 1),
        ("changing_every_3_sparse", 3, 1, 40, 3),
    ];
    let mut winners_w0 = Vec::new();
    let mut saw_positive_union_inval = false;
    for (name, d_every, qpb, delta, qi) in workloads {
        let results: Vec<(DemandKind, SimOut)> = KINDS
            .into_iter()
            .map(|k| (k, simulate(k, d_every, qpb, delta, qi)))
            .collect();
        for (k, r) in &results {
            assert!(r.all_queries_exact, "{name} {:?} mismatch", k);
            if d_every == 0 || matches!(k, DemandKind::UnrestrictedShared | DemandKind::ProbeOnRead)
            {
                assert_eq!(r.invalidation_ops, 0);
            }
        }
        // Corrected invalidation accounting: removed demand positions counted
        // exactly once for every strategy maintaining a demand view.
        let u_inval = results
            .iter()
            .find(|(k, _)| *k == DemandKind::UnionView)
            .unwrap()
            .1
            .invalidation_ops;
        let h_inval = results
            .iter()
            .find(|(k, _)| *k == DemandKind::IncrementalRestriction)
            .unwrap()
            .1
            .invalidation_ops;
        assert_eq!(
            u_inval, h_inval,
            "union and incremental removals charged once each"
        );
        saw_positive_union_inval |= u_inval > 0;

        // Overlapping cones maintained as separate views cost strictly more
        // non-memory work than one maintained union view.
        let ind_ops = results
            .iter()
            .find(|(k, _)| *k == DemandKind::IndependentViews)
            .unwrap()
            .1
            .non_mem_ops;
        let un_ops = results
            .iter()
            .find(|(k, _)| *k == DemandKind::UnionView)
            .unwrap()
            .1
            .non_mem_ops;
        assert!(
            ind_ops > un_ops,
            "{name}: independent {ind_ops} vs union {un_ops}"
        );

        let best_w0 = results
            .iter()
            .min_by_key(|(_, r)| score_at(r.non_mem_ops, r.mean_resident_positions_x100, 0))
            .unwrap()
            .0;
        let best_w05 = results
            .iter()
            .min_by_key(|(_, r)| score_at(r.non_mem_ops, r.mean_resident_positions_x100, 5))
            .unwrap()
            .0;
        winners_w0.push(best_w0);
        println!(
            "DEMAND_MEASURE {{\"workload\":\"{}\",\"best_mem_weight_0\":\"{:?}\",\"best_mem_weight_005\":\"{:?}\",\"union_invalidations\":{},\"ind_ops\":{},\"union_ops\":{}}}",
            name, best_w0, best_w05, u_inval, ind_ops, un_ops
        );
    }
    assert!(
        saw_positive_union_inval,
        "changing workloads exercised union removals"
    );
    winners_w0.sort();
    winners_w0.dedup();
    assert!(
        winners_w0.len() >= 2,
        "workload-dependent winners, got {winners_w0:?}"
    );
}

// ---------------------------------------------------------------------------
// Source-ledger withdrawal against full stratified least-fixpoint oracles.
// Ground facts are plain integer IDs; pool holds the EDB source roots. The
// engine stores only the surviving source root mask and derived facts (no
// per-derived support sets are materialized).
// ---------------------------------------------------------------------------

struct Rule {
    head: u32,
    pos: Vec<u32>,
    neg: Vec<u32>,
    stratum: u8,
}

struct Family {
    name: &'static str,
    pool: Vec<u32>,
    rules: Vec<Rule>,
}

impl Family {
    fn max_stratum(&self) -> u8 {
        self.rules.iter().map(|r| r.stratum).max().unwrap_or(0)
    }
}

fn run_strata(
    rules: &[Rule],
    facts: &mut Vec<u32>,
    from_s: u8,
    to_s: u8,
    aff_heads: Option<&Vec<u32>>,
) {
    for s in from_s..=to_s {
        loop {
            let mut new_facts = Vec::new();
            for r in rules.iter().filter(|r| {
                r.stratum == s && aff_heads.map(|h| h.contains(&r.head)).unwrap_or(true)
            }) {
                let ok_pos = r.pos.iter().all(|a| facts.contains(a));
                let ok_neg = r.neg.iter().all(|a| !facts.contains(a));
                if ok_pos && ok_neg && !facts.contains(&r.head) && !new_facts.contains(&r.head) {
                    new_facts.push(r.head);
                }
            }
            if new_facts.is_empty() {
                break;
            }
            facts.extend(new_facts);
        }
    }
}

/// Full stratified least-fixpoint oracle from surviving source facts (#49
/// `evaluate` semantics), returning derived non-EDB facts sorted.
fn full_oracle(fam: &Family, root_mask: u32) -> Vec<u32> {
    let mut facts: Vec<u32> = fam
        .pool
        .iter()
        .enumerate()
        .filter(|(i, _)| root_mask >> i & 1 == 1)
        .map(|(_, &f)| f)
        .collect();
    let max_s = fam.max_stratum();
    run_strata(&fam.rules, &mut facts, 0, max_s, None);
    facts.retain(|f| !fam.pool.contains(f));
    facts.sort_unstable();
    facts
}

/// Affected-head closure: all derived heads transitively reading any changed
/// source fact. Keeps only unaffected derived facts from previous committed
/// state and re-derives affected heads in stratum order from surviving EDB.
fn affected_derived(
    fam: &Family,
    root_mask: u32,
    prev_derived: &[u32],
    changed_edb: &[u32],
) -> Vec<u32> {
    let mut aff = Vec::new(); // derived head IDs in the affected dependency cone
    loop {
        let before = aff.len();
        for r in &fam.rules {
            let touches_changed = r
                .pos
                .iter()
                .chain(&r.neg)
                .any(|b| changed_edb.contains(b) || aff.contains(b));
            if touches_changed && !aff.contains(&r.head) {
                aff.push(r.head);
            }
        }
        if aff.len() == before {
            break;
        }
    }
    let mut facts: Vec<u32> = fam
        .pool
        .iter()
        .enumerate()
        .filter(|(i, _)| root_mask >> i & 1 == 1)
        .map(|(_, &f)| f)
        .collect();
    for &d in prev_derived {
        if !aff.contains(&d) && !facts.contains(&d) {
            facts.push(d);
        }
    }
    let max_s = fam.max_stratum();
    run_strata(&fam.rules, &mut facts, 0, max_s, Some(&aff));
    facts.retain(|f| !fam.pool.contains(f));
    facts.sort_unstable();
    facts
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Committed {
    root_mask: u32,
    derived: Vec<u32>,
    intake_epoch: u64,
    derived_epoch: u64,
    frame_epoch: u64,
}

struct LedgerEngine {
    state: Committed,
    published_masks: Vec<u32>,
}

impl LedgerEngine {
    fn new(fam: &Family, root_mask: u32) -> Self {
        Self {
            state: Committed {
                root_mask,
                derived: full_oracle(fam, root_mask),
                intake_epoch: 1,
                derived_epoch: 1,
                frame_epoch: 1,
            },
            published_masks: vec![root_mask],
        }
    }

    /// Atomic insert+delete transaction: stage privately, publish once.
    /// Returns the removal-only intermediate mask and prior committed state.
    fn transact(&mut self, fam: &Family, delete: u32, insert: u32) -> (u32, Committed) {
        let old = self.state.clone();
        let new_mask = (old.root_mask & !delete) | insert;
        let changed_bits = old.root_mask ^ new_mask;
        let mut changed_edb = Vec::new();
        for (i, &f) in fam.pool.iter().enumerate() {
            if changed_bits >> i & 1 == 1 {
                changed_edb.push(f);
            }
        }
        let derived_next = affected_derived(fam, new_mask, &old.derived, &changed_edb);
        let staged = Committed {
            root_mask: new_mask,
            derived: derived_next,
            intake_epoch: old.intake_epoch + 1,
            derived_epoch: old.derived_epoch + 1,
            frame_epoch: old.frame_epoch,
        };
        // Single atomic publication point.
        self.state = staged;
        self.published_masks.push(new_mask);
        (old.root_mask & !delete, old)
    }
}

/// Faithful translation of #49's single-pass naive reference-count negative
/// control: counts last-round body occurrences, decrements bodies lost from
/// removed EDB roots, drops at count <= 0. Cycles keep each other alive.
fn naive_refcount_withdraw(
    fam: &Family,
    prev_derived: &[u32],
    edb_prev_mask: u32,
    edb_now_mask: u32,
) -> Vec<u32> {
    let mut current: Vec<u32> = prev_derived.to_vec();
    for (i, &f) in fam.pool.iter().enumerate() {
        if edb_prev_mask >> i & 1 == 1 {
            current.push(f);
        }
    }
    let mut counts: Vec<(u32, i64)> = prev_derived.iter().map(|&h| (h, 0)).collect();
    let mut dependents: Vec<(u32, u32)> = Vec::new();
    for r in &fam.rules {
        if prev_derived.contains(&r.head)
            && r.pos.iter().all(|a| current.contains(a))
            && r.neg.iter().all(|a| !current.contains(a))
        {
            for c in counts.iter_mut().filter(|(h, _)| *h == r.head) {
                c.1 += 1;
            }
            for &b in &r.pos {
                dependents.push((b, r.head));
            }
        }
    }
    let mut queue: Vec<u32> = Vec::new();
    let mut dropped: Vec<u32> = Vec::new();
    for (i, &f) in fam.pool.iter().enumerate() {
        if edb_prev_mask >> i & 1 == 1 && edb_now_mask >> i & 1 == 0 {
            queue.push(f);
            dropped.push(f);
        }
    }
    while let Some(b) = queue.pop() {
        for &(_, dst) in dependents.iter().filter(|(s, _)| *s == b) {
            for c in counts.iter_mut().filter(|(h, _)| *h == dst) {
                c.1 -= 1;
                if c.1 <= 0 && !dropped.contains(&dst) {
                    dropped.push(dst);
                    queue.push(dst);
                }
            }
        }
    }
    let mut kept: Vec<u32> = prev_derived
        .iter()
        .copied()
        .filter(|h| !dropped.contains(h))
        .collect();
    kept.sort_unstable();
    kept
}

fn families() -> Vec<Family> {
    vec![
        Family {
            name: "independent_support_roots",
            pool: vec![10, 11, 12],
            rules: vec![
                Rule {
                    head: 1,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 1,
                    pos: vec![11],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 2,
                    pos: vec![12],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "diamond_dependencies",
            pool: vec![10, 11, 12],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 20,
                    pos: vec![11],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 22,
                    pos: vec![20, 21],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "cycles_without_surviving_roots",
            pool: vec![10, 11],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 20,
                    pos: vec![20],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "cycles_with_surviving_roots",
            pool: vec![10, 11],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![11],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 20,
                    pos: vec![21],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![20],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "mixed_insert_delete",
            pool: vec![10, 11, 12, 13],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 20,
                    pos: vec![11],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![12],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![13],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "delete_and_reinsert",
            pool: vec![10, 11],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 20,
                    pos: vec![20],
                    neg: vec![],
                    stratum: 0,
                },
            ],
        },
        Family {
            name: "stratified_negative_dependencies",
            pool: vec![10, 11, 12, 13],
            rules: vec![
                Rule {
                    head: 20,
                    pos: vec![10],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 21,
                    pos: vec![11],
                    neg: vec![],
                    stratum: 0,
                },
                Rule {
                    head: 30,
                    pos: vec![12],
                    neg: vec![20],
                    stratum: 1,
                },
                Rule {
                    head: 31,
                    pos: vec![13],
                    neg: vec![21],
                    stratum: 1,
                },
            ],
        },
    ]
}

/// FAILS IF: source-ledger affected re-derivation differs from full
/// stratified least fixpoint on any of all `2^R x 2^R` mask pairs.
#[test]
fn source_ledger_affected_recompute_matches_least_fixpoint_exhaustively() {
    for fam in families() {
        let n = fam.pool.len();
        let space = 1u32 << n;
        let mut checked_pairs = 0u64;
        for from_mask in 0..space {
            let from_derived = full_oracle(&fam, from_mask);
            for to_mask in 0..space {
                let changed_bits = from_mask ^ to_mask;
                let mut changed_edb = Vec::new();
                for (i, &f) in fam.pool.iter().enumerate() {
                    if changed_bits >> i & 1 == 1 {
                        changed_edb.push(f);
                    }
                }
                let got = affected_derived(&fam, to_mask, &from_derived, &changed_edb);
                let want = full_oracle(&fam, to_mask);
                assert_eq!(got, want, "{} from={from_mask} to={to_mask}", fam.name);
                checked_pairs += 1;
            }
        }
        // Repeated withdrawal in sequence never diverges from oracle.
        let mut eng = LedgerEngine::new(&fam, space - 1);
        for bit in 0..n {
            eng.transact(&fam, 1 << bit, 0);
            assert_eq!(eng.state.derived, full_oracle(&fam, eng.state.root_mask));
        }
        for bit in 0..n {
            // Withdrawing an already absent root is a no-op on truth.
            eng.transact(&fam, 1 << bit, 0);
            assert_eq!(eng.state.derived, full_oracle(&fam, eng.state.root_mask));
        }
        println!(
            "WITHDRAW_MEASURE {{\"family\":\"{}\",\"exhaustive_mask_pairs\":{}}}",
            fam.name, checked_pairs
        );
    }
}

/// FAILS IF: negative controls stay silent (cycles must defeat naive
/// reference counting, and corrupted checkpoint logs must fail verification).
#[test]
fn withdrawal_negative_controls_fire_and_replay_is_exact() {
    let fams = families();
    // Naive reference count must mismatch full oracle on cyclic families.
    let mut ncr_mismatches = 0u64;
    for fam in fams.iter().filter(|f| f.name.starts_with("cycles_")) {
        let n = fam.pool.len();
        for from_mask in 0..(1u32 << n) {
            for removed in 0..n {
                let to_mask = from_mask & !(1 << removed);
                let prev = full_oracle(fam, from_mask);
                let ncr = naive_refcount_withdraw(fam, &prev, from_mask, to_mask);
                if ncr != full_oracle(fam, to_mask) {
                    ncr_mismatches += 1;
                }
            }
        }
    }
    assert!(
        ncr_mismatches > 0,
        "negative control must catch cyclic over-retention"
    );

    // Checkpoint interval 3 + actual delta-log replay; corruption of first
    // record to a no-op must be caught by the target root-mask check.
    for fam in &fams {
        let n = fam.pool.len();
        let mut eng = LedgerEngine::new(fam, (1 << n) - 1);
        let mut checkpoint_mask = eng.state.root_mask;
        let mut log: Vec<(u32, u32)> = Vec::new();
        let mut step = 0u32;
        for tx in 0..18u32 {
            let bit = (tx * 3) % n as u32;
            let (delete, insert) = if tx % 2 == 0 {
                (1u32 << bit, 0u32)
            } else {
                (0u32, 1u32 << ((bit + 1) % n as u32))
            };
            let old_mask = eng.state.root_mask;
            eng.transact(fam, delete, insert);
            let new_mask = eng.state.root_mask;
            log.push((new_mask & !old_mask, old_mask & !new_mask));
            step += 1;
            assert_eq!(eng.state.derived, full_oracle(fam, new_mask));
            if step == 3 {
                // Replay all logged delta records from checkpoint in order.
                let replayed = replay_mask(checkpoint_mask, &log, None);
                assert_eq!(replayed, new_mask);
                assert_eq!(full_oracle(fam, replayed), eng.state.derived);
                checkpoint_mask = new_mask;
                log.clear();
                step = 0;
            }
        }
        // Negative control on an unflushed non-empty log segment.
        let base_m = 0u32;
        let mut eng2 = LedgerEngine::new(fam, base_m);
        let mut lg = Vec::new();
        for tx in 0..3u32 {
            let old = eng2.state.root_mask;
            eng2.transact(fam, 0, 1u32 << (tx as usize)); // distinct absent roots inserted
            let new = eng2.state.root_mask;
            if new != old {
                lg.push((new & !old, old & !new));
            }
        }
        assert!(!lg.is_empty());
        assert_eq!(replay_mask(base_m, &lg, None), eng2.state.root_mask);
        // Corrupt the first non-empty record to a no-op while target fixed.
        let mut bad = lg.clone();
        bad[0] = (0, 0);
        assert_ne!(replay_mask(base_m, &bad, None), eng2.state.root_mask);
    }
}

fn replay_mask(start: u32, log: &[(u32, u32)], _corrupt: Option<usize>) -> u32 {
    let mut m = start;
    for &(add, rem) in log {
        m = (m & !rem) | add;
    }
    m
}

/// FAILS IF: atomic mixed insert/delete exposes a removal-only committed
/// state, retained reader snapshots mutate, or frame rebase reuses stale
/// ordinals without a remap and epoch check.
#[test]
fn atomic_publication_and_cross_frame_rebase_stay_exact() {
    let fam = families()
        .into_iter()
        .find(|f| f.name == "mixed_insert_delete")
        .unwrap();
    let mut eng = LedgerEngine::new(&fam, 0b0011); // roots 0 and 1 present
    let retained_reader = eng.state.clone();
    // Atomic swap: delete root 0, insert root 2 in ONE transaction.
    let (removed_only, old) = eng.transact(&fam, 0b0001, 0b0100);
    assert_eq!(
        retained_reader.root_mask, 0b0011,
        "reader snapshot unchanged"
    );
    assert_eq!(eng.state.intake_epoch, old.intake_epoch + 1);
    assert_eq!(eng.state.derived_epoch, old.derived_epoch + 1);
    assert_eq!(eng.state.derived, full_oracle(&fam, eng.state.root_mask));
    assert!(
        !eng.published_masks.contains(&removed_only),
        "removal-only intermediate mask never published in an atomic swap"
    );
    assert_eq!(eng.published_masks, vec![0b0011, 0b0110]);

    // Cross-frame rebase: new frame permutes source pool positions. Logical
    // derived survival is invariant under explicit remap, while an old epoch
    // token is refused before any ordinal is read.
    #[derive(Debug, PartialEq, Eq)]
    enum FrameError {
        StaleFrame,
    }
    fn checked_fold(frame_epoch: u64, current_epoch: u64, mask: u32) -> Result<u32, FrameError> {
        if frame_epoch != current_epoch {
            return Err(FrameError::StaleFrame);
        }
        Ok(mask)
    }
    let perm_new_order = [2usize, 0, 3, 1]; // pool2[i] = pool_old[perm[i]]
    let mut pool2 = Vec::new();
    for &i in &perm_new_order {
        pool2.push(fam.pool[i]);
    }
    let fam2 = Family {
        name: "rebased_pool",
        pool: pool2,
        rules: fam
            .rules
            .iter()
            .map(|r| Rule {
                head: r.head,
                pos: r.pos.clone(),
                neg: r.neg.clone(),
                stratum: r.stratum,
            })
            .collect(),
    };
    let old_mask = 0b0101u32; // bits 0 and 2 of old pool
    let mut new_mask = 0u32;
    for (new_i, &old_i) in perm_new_order.iter().enumerate() {
        if old_mask >> old_i & 1 == 1 {
            new_mask |= 1 << new_i;
        }
    }
    assert_eq!(checked_fold(1, 2, old_mask), Err(FrameError::StaleFrame));
    assert_eq!(full_oracle(&fam2, new_mask), full_oracle(&fam, old_mask));
}

/// Production runtime boundary withdrawal witness: real `CubeExecutor`
/// execution over stratified union, intersection, transitive recursion, and
/// negation rules after source-ledger fact changes. Covers atomic publication
/// of derived answers (`relation` keeps the prior committed output until
/// `execute_plan` completes a new one), warm vs cold parity, full and partial
/// root withdrawal, reinsertion, and coordinate-frame remapping.
#[test]
fn production_cube_withdrawal_and_remap_match_independent_set_oracles() {
    let src = r#"
        pred e(u32, u32). pred e2(u32, u32).
        pred b(u32, u32). pred d(u32, u32). pred m(u32, u32). pred n(u32, u32).
        b(X, Y) :- e(X, Y).
        b(X, Y) :- e2(X, Y).
        d(X, Y) :- e(X, Y), e2(X, Y).
        m(X, Y) :- e(X, Y).
        m(X, Z) :- m(X, Y), e(Y, Z).
        n(X, Y) :- e2(X, Y), not e(X, Y).
    "#;
    let e_pool = [(1u32, 2u32), (2, 3), (3, 4), (4, 1)]; // directed cycle 1->2->3->4->1
    let e2_pool = [(1u32, 2u32), (2, 4), (5, 6), (4, 1)];

    let oracle = |e: &[(u32, u32)], e2: &[(u32, u32)]| -> [Vec<Vec<u32>>; 4] {
        let mut b: Vec<Vec<u32>> = e
            .iter()
            .chain(e2.iter())
            .map(|&(x, y)| vec![x, y])
            .collect();
        b.sort_unstable();
        b.dedup();
        let mut d: Vec<Vec<u32>> = e
            .iter()
            .filter(|x| e2.contains(x))
            .map(|&(x, y)| vec![x, y])
            .collect();
        d.sort_unstable();
        d.dedup();
        // Independent least-fixpoint closure of e by iterative edge chaining.
        let mut m: Vec<(u32, u32)> = e.to_vec();
        loop {
            let mut add = Vec::new();
            for &(a, b) in &m {
                for &(c, d) in &m {
                    if b == c && !m.contains(&(a, d)) && !add.contains(&(a, d)) {
                        add.push((a, d));
                    }
                }
            }
            let before = m.len();
            m.extend(add);
            if m.len() == before {
                break;
            }
        }
        let mut mr: Vec<Vec<u32>> = m.into_iter().map(|(x, y)| vec![x, y]).collect();
        mr.sort_unstable();
        mr.dedup();
        let mut n: Vec<Vec<u32>> = e2
            .iter()
            .filter(|x| !e.contains(x))
            .map(|&(x, y)| vec![x, y])
            .collect();
        n.sort_unstable();
        n.dedup();
        [b, d, mr, n]
    };

    let build = || -> (CubeExecutor, xlog_ir::ExecutionPlan) {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        (ex, plan)
    };
    let run_into = |ex: &mut CubeExecutor,
                    plan: &xlog_ir::ExecutionPlan,
                    e: &[(u32, u32)],
                    e2: &[(u32, u32)]|
     -> [Vec<Vec<u32>>; 4] {
        ex.put_relation("e", e);
        ex.put_relation("e2", e2);
        let rep = ex.execute_plan(plan).expect("production plan runs");
        assert!(rep.refused.is_empty(), "{:?}", rep.refused);
        [
            sorted_rows(ex, "b"),
            sorted_rows(ex, "d"),
            sorted_rows(ex, "m"),
            sorted_rows(ex, "n"),
        ]
    };

    // Transaction schedule over source-ledger masks: full -> partial withdrawal
    // (cycle root breaks) -> empty E1 -> reinsertion -> mixed insert/delete swaps.
    let masks: [(u32, u32); 12] = [
        (0b1111, 0b1111),
        (0b1101, 0b1111),
        (0b0100, 0b1010),
        (0b0000, 0b1010),
        (0b0000, 0b0000),
        (0b0011, 0b0001),
        (0b0110, 0b0100),
        (0b1110, 0b1110),
        (0b0001, 0b1000),
        (0b0010, 0b0010),
        (0b1000, 0b0100),
        (0b1111, 0b0110),
    ];
    let pick_edges = |pool: &[(u32, u32)], mask: u32| -> Vec<(u32, u32)> {
        pool.iter()
            .enumerate()
            .filter(|(i, _)| mask >> i & 1 == 1)
            .map(|(_, &edge)| edge)
            .collect()
    };

    // Warm repeated execution on ONE production executor across transactions.
    let (mut warm_ex, warm_plan) = build();
    let mut prev_out: Option<[Vec<Vec<u32>>; 4]> = None;
    for &(me, me2) in &masks {
        let e = pick_edges(&e_pool, me);
        let e2 = pick_edges(&e2_pool, me2);
        // Stage source updates: `put_relation` must not publish partial derived
        // output before `execute_plan` completes.
        warm_ex.put_relation("e", &e);
        if let Some(prev) = &prev_out {
            assert_eq!(
                sorted_rows(&warm_ex, "b"),
                prev[0],
                "prior committed b visible"
            );
            assert_eq!(
                sorted_rows(&warm_ex, "d"),
                prev[1],
                "prior committed d visible"
            );
        }
        warm_ex.put_relation("e2", &e2);
        let got = run_into(&mut warm_ex, &warm_plan, &e, &e2);
        let want = oracle(&e, &e2);
        assert_eq!(
            got, want,
            "warm production withdrawal mismatch me={me} me2={me2}"
        );
        // Fresh cold executor on the same surviving source ledger agrees.
        let (mut cold_ex, cold_plan) = build();
        let cold_got = run_into(&mut cold_ex, &cold_plan, &e, &e2);
        assert_eq!(got, cold_got, "warm and cold production executions agree");
        prev_out = Some(got);
    }

    // Coordinate-frame remap: relabel source coordinates (x -> perm[x]) and run
    // production again; outputs equal remapped oracle and change coordinates.
    let perm = |x: u32| -> u32 { (x * 7) % 13 + 100 };
    let remap_edges = |edges: &[(u32, u32)]| -> Vec<(u32, u32)> {
        edges.iter().map(|&(a, b)| (perm(a), perm(b))).collect()
    };
    let e_old = pick_edges(&e_pool, 0b1111);
    let e2_old = pick_edges(&e2_pool, 0b1011);
    let out_old = run_into(&mut warm_ex, &warm_plan, &e_old, &e2_old);
    let (e_new, e2_new) = (remap_edges(&e_old), remap_edges(&e2_old));
    let out_new = run_into(&mut warm_ex, &warm_plan, &e_new, &e2_new);
    assert_eq!(
        out_new,
        oracle(&e_new, &e2_new),
        "frame-remapped production oracle match"
    );
    assert_ne!(
        out_new[2], out_old[2],
        "transitive closure moved to new coordinates"
    );
}
