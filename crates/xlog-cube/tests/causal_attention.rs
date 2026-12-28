//! Executable witnesses for attention as observer-specific causal participation
//! over shared participant lanes. No observer x participant matrix is stored:
//! authorization, visibility, causal relevance, observer selection, participant
//! acceptance, numerical weight, and observable effect are computed as separate
//! stages from independent SoA facts. A dense oracle matrix is built only inside
//! verification helpers and is never part of evaluation.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use xlog_cube::CubeExecutor;
use xlog_logic::{parse_program, rewrite_magic_sets, Compiler};

type Mask = u64;
const P: usize = 16; // participant positions
const O: usize = 8; // observers
const K: usize = 4; // context/key vector dimension
const ORIGIN_BITS: Mask = 0b1111; // positions 0..3 are causal origin roots

thread_local! {
    static FRESH_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static FRESH_BYTES: Cell<u64> = const { Cell::new(0) };
    static SCORE_CALLS: Cell<u64> = const { Cell::new(0) };
    static SCORED_MASK: Cell<Mask> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: forwards unchanged to System; only thread-local counters change.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            FRESH_ALLOCS.with(|c| c.set(c.get() + 1));
            FRESH_BYTES.with(|c| c.set(c.get() + l.size() as u64));
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) };
    }
}

#[global_allocator]
static GA: Counting = Counting;

fn reset_counters() {
    FRESH_ALLOCS.with(|c| c.set(0));
    FRESH_BYTES.with(|c| c.set(0));
    SCORE_CALLS.with(|c| c.set(0));
    SCORED_MASK.with(|c| c.set(0));
}

fn counters() -> (u64, u64, u64, Mask) {
    (
        FRESH_ALLOCS.with(Cell::get),
        FRESH_BYTES.with(Cell::get),
        SCORE_CALLS.with(Cell::get),
        SCORED_MASK.with(Cell::get),
    )
}

/// Participant-owned and substrate-owned facts, stored once. Contains no
/// observer index dimension anywhere.
#[derive(Clone, Debug, PartialEq)]
struct Substrate {
    keys: Vec<[i32; K]>,
    values: Vec<u32>,
    bias_prop: Vec<i32>,
    view_tag: Vec<u8>,
    vis_tag: Vec<u8>,
    accept_tag: Vec<u8>,
    required_scope: Vec<u8>,
    is_public_view: Mask,
    presence: Mask,
    is_origin: Mask,
    active_origins: Mask,
    causes: Vec<(u8, u8)>, // (cause, dependent) edges stored once
}

/// One observer's independent SoA facts (length O, one record per observer).
#[derive(Clone, Debug, PartialEq)]
struct ObserverPolicy {
    q_vec: [i32; K], // context vector
    context_epoch: u64,
    active_causes: Mask, // causal source roots relevant to its continuation
    vis_domain: u8,
    selected_tag: u8, // observer selection policy parameter
    credential_tag: u8,
    // Independent authorization grant token epoch it presents.
    grant_epoch: u64,
}

/// Independent security-membrane authorization facts (SoA per observer, plus
/// participant-required scope lane on Substrate). Never derived from context,
/// visibility, causal relevance, or attention scores.
struct Authz {
    scope_grants: [u8; O],
    grant_epochs: [u64; O],
    current_grant_epoch: u64,
}

#[derive(Debug, PartialEq, Eq)]
enum EvalError {
    StaleContextEpoch,
    StaleGrantEpoch,
}

#[derive(Debug, PartialEq, Eq)]
enum DenyReason {
    ScopeNotGranted,
    GrantEpochStale,
}

impl Authz {
    /// Standalone authorization decision for one observer-participant pair.
    fn authorize_participant(
        &self,
        obs_idx: usize,
        obs: &ObserverPolicy,
        req_scope: u8,
    ) -> Result<(), DenyReason> {
        if self.grant_epochs[obs_idx] != self.current_grant_epoch
            || obs.grant_epoch != self.current_grant_epoch
        {
            return Err(DenyReason::GrantEpochStale);
        }
        if self.scope_grants[obs_idx] >> req_scope & 1 == 1 {
            Ok(())
        } else {
            Err(DenyReason::ScopeNotGranted)
        }
    }
}

/// Independent causal origin set of participant `p`: origin roots that reach
/// `p` along the surviving `causes` edges. Stack BFS, zero heap allocation.
fn origin_set_of(sub: &Substrate, start: usize) -> Mask {
    let mut seen: Mask = 1u64 << start;
    let mut queue = [0usize; P];
    let (mut head, mut tail) = (0usize, 1usize);
    queue[0] = start;
    while head < tail {
        let cur = queue[head];
        head += 1;
        for &(cause, dep) in &sub.causes {
            if usize::from(dep) == cur {
                let nxt = usize::from(cause);
                if seen >> nxt & 1 == 0 {
                    seen |= 1u64 << nxt;
                    queue[tail] = nxt;
                    tail += 1;
                }
            }
        }
    }
    seen & sub.is_origin & sub.active_origins
}

fn raw_logit(sub: &Substrate, obs: &ObserverPolicy, p: usize) -> f64 {
    SCORE_CALLS.with(|c| c.set(c.get() + 1));
    SCORED_MASK.with(|c| c.set(c.get() | (1u64 << p)));
    let dot: i32 = obs
        .q_vec
        .iter()
        .zip(sub.keys[p].iter())
        .map(|(a, b)| a * b)
        .sum();
    f64::from(dot) * 0.125 + f64::from(sub.bias_prop[p])
}

/// Transient result for ONE observer call. Fixed tiny footprint independent of
/// how many observers exist; never persisted as a shared attention table.
#[derive(Clone, Debug, PartialEq)]
struct Outcome {
    authorized: Mask,
    visible: Mask,
    causal: Mask,
    selected: Mask,
    accepted: Mask,
    participating: Mask,
    count: u32,
    z: f64,
    weights: [f64; P], // local per-observer fold buffer (128 B, stack-sized)
    effect: Option<f64>,
}

fn evaluate(
    sub: &Substrate,
    obs: &ObserverPolicy,
    authz: &Authz,
    obs_idx: usize,
    borrowed_ctx_epoch: u64,
) -> Result<Outcome, EvalError> {
    evaluate_with_support(sub, obs, authz, obs_idx, borrowed_ctx_epoch, None)
}

/// Same evaluation entry point with an explicit external causal-support input.
/// When `causal_support` is `Some(mask)`, the causal stage consumes that mask
/// directly (e.g. derived from production Magic Sets rows) instead of running
/// local graph ancestry traversal.
fn evaluate_with_support(
    sub: &Substrate,
    obs: &ObserverPolicy,
    authz: &Authz,
    obs_idx: usize,
    borrowed_ctx_epoch: u64,
    causal_support: Option<Mask>,
) -> Result<Outcome, EvalError> {
    // Semantic epoch check before reading context meanings (a position-identical
    // context vector after a meaning epoch bump still invalidates old handles).
    if borrowed_ctx_epoch != obs.context_epoch {
        return Err(EvalError::StaleContextEpoch);
    }
    if authz.grant_epochs[obs_idx] != authz.current_grant_epoch
        || obs.grant_epoch != authz.current_grant_epoch
    {
        return Err(EvalError::StaleGrantEpoch);
    }
    let mut authorized = 0u64;
    for (p, &req_scope) in sub.required_scope.iter().enumerate() {
        if authz.authorize_participant(obs_idx, obs, req_scope).is_ok() {
            authorized |= 1u64 << p;
        }
    }
    let mut visible = 0u64;
    let mut causal = 0u64;
    let mut selected = 0u64;
    let mut accepted = 0u64;
    for p in 0..P {
        let bit = 1u64 << p;
        if sub.presence & bit != 0 {
            if sub.is_public_view & bit != 0 || sub.vis_tag[p] == obs.vis_domain {
                visible |= bit;
            }
            let causally_supported = match causal_support {
                Some(support_mask) => support_mask & bit != 0,
                None => origin_set_of(sub, p) & obs.active_causes != 0,
            };
            if causally_supported {
                causal |= bit;
            }
            if sub.view_tag[p] == obs.selected_tag {
                selected |= bit;
            }
            // Participant-owned acceptance: 0 accepts any credential class,
            // non-zero requires matching observer credential tag.
            if sub.accept_tag[p] == 0 || sub.accept_tag[p] == obs.credential_tag {
                accepted |= bit;
            }
        }
    }
    let participating = authorized & visible & causal & selected & accepted;
    let count = participating.count_ones();
    let mut weights = [0.0f64; P];
    if count == 0 {
        // Typed empty participation: no division by zero, no NaN, no uniform fake weights.
        return Ok(Outcome {
            authorized,
            visible,
            causal,
            selected,
            accepted,
            participating,
            count: 0,
            z: 0.0,
            weights,
            effect: None,
        });
    }
    // Bias computed ONLY on authorized + participating coordinates; stored on
    // the stack so each participating position is scored exactly once.
    let mut logits = [0.0f64; P];
    for (p, slot) in logits.iter_mut().enumerate() {
        if participating >> p & 1 == 1 {
            *slot = raw_logit(sub, obs, p);
        }
    }
    let z: f64 = (0..P)
        .filter(|p| participating >> p & 1 == 1)
        .map(|p| logits[p].exp())
        .sum();
    let mut effect = 0.0f64;
    for p in 0..P {
        if participating >> p & 1 == 1 {
            weights[p] = logits[p].exp() / z;
            effect += weights[p] * f64::from(sub.values[p]);
        }
    }
    Ok(Outcome {
        authorized,
        visible,
        causal,
        selected,
        accepted,
        participating,
        count,
        z,
        weights,
        effect: Some(effect),
    })
}

fn base_substrate() -> Substrate {
    let causes = vec![
        (0, 4),
        (4, 8),
        (0, 5),
        (5, 9), // origin 0 chain to 8, 9
        (1, 6),
        (6, 10),
        (1, 7),
        (7, 11), // origin 1 chain to 10, 11
        (2, 12),
        (12, 13), // origin 2 chain to 12, 13
        (3, 14),
        (14, 15), // origin 3 chain to 14, 15
    ];
    let mut keys = Vec::new();
    let mut bias_prop = Vec::new();
    for p in 0..P as i32 {
        keys.push([(p % 3) - 1, (p % 4) - 2, (p % 2), 1]);
        bias_prop.push((p % 5) - 2);
    }
    // Pair 9 and 11: identical participant value/key/bias lanes, different
    // causal origin sets ({0} via 5<-0 vs {1} via 7<-1).
    keys[11] = keys[9];
    bias_prop[11] = bias_prop[9];
    let mut values: Vec<u32> = (0..P).map(|p| (10 + (p * 13) % 50) as u32).collect();
    values[11] = values[9];
    let mut view_tag: Vec<u8> = (0..P).map(|p| (p % 4) as u8).collect();
    let mut vis_tag: Vec<u8> = (0..P).map(|p| (p % 3) as u8).collect();
    let mut accept_tag: Vec<u8> = (0..P).map(|p| (p % 3) as u8).collect();
    let mut required_scope: Vec<u8> = (0..P).map(|p| (p / 4) as u8).collect();
    // Align the non-causal lanes of 9 and 11 so any structural rule treats them alike.
    view_tag[11] = view_tag[9];
    vis_tag[11] = vis_tag[9];
    accept_tag[11] = accept_tag[9];
    required_scope[11] = required_scope[9];
    Substrate {
        keys,
        values,
        bias_prop,
        view_tag,
        vis_tag,
        accept_tag,
        required_scope,
        is_public_view: 0x5555, // even positions public, odd positions context-domain gated
        presence: (1u64 << P) - 1,
        is_origin: ORIGIN_BITS,
        active_origins: ORIGIN_BITS,
        causes,
    }
}

fn base_observers() -> [ObserverPolicy; O] {
    let specs: [([i32; K], u64, u8, u8, u8); O] = [
        ([2, 1, 0, -1], 0b0011, 1, 0, 1),
        ([-1, 3, 1, 2], 0b0110, 2, 1, 2),
        ([1, -2, 2, 1], 0b1100, 0, 2, 1),
        ([0, 2, -2, 3], 0b1001, 1, 1, 0),
        ([3, 0, 1, -2], 0b0101, 2, 0, 2),
        ([-2, 1, 3, 0], 0b1010, 0, 1, 1),
        ([1, 2, -1, 2], 0b1111, 1, 2, 2),
        ([2, -1, 2, -1], 0b0110, 2, 2, 0),
    ];
    specs
        .into_iter()
        .map(
            |(q_vec, active_causes, vis_domain, selected_tag, credential_tag)| ObserverPolicy {
                q_vec,
                context_epoch: 1,
                active_causes,
                vis_domain,
                selected_tag,
                credential_tag,
                grant_epoch: 5,
            },
        )
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

fn base_authz() -> Authz {
    Authz {
        // All observers can use scopes 0 and 1; subsets also 2/3 so authz varies.
        scope_grants: [
            0b0011, 0b0111, 0b0011, 0b1111, 0b0011, 0b0110, 0b1111, 0b0011,
        ],
        grant_epochs: [5; O],
        current_grant_epoch: 5,
    }
}

/// Independent brute-force oracle built with heap allocation, used ONLY for
/// verification. Returns (participation mask, full [P] weight array, count).
fn dense_oracle(
    sub: &Substrate,
    obs: &ObserverPolicy,
    authz: &Authz,
    obs_idx: usize,
) -> (Mask, Vec<f64>, u32) {
    // Independent BFS-free fixed-point ancestry for each participant.
    let mut anc: Vec<Mask> = (0..P).map(|p| 1u64 << p).collect();
    loop {
        let mut changed = false;
        for p in 0..P {
            let mut add = anc[p];
            for &(c, d) in &sub.causes {
                if usize::from(d) == p {
                    add |= anc[usize::from(c)];
                }
            }
            if add != anc[p] {
                anc[p] = add;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut part = 0u64;
    for p in 0..P {
        let bit = 1u64 << p;
        let origin_support = anc[p] & sub.is_origin & sub.active_origins;
        let ok_auth = authz
            .authorize_participant(obs_idx, obs, sub.required_scope[p])
            .is_ok();
        let ok_vis = sub.presence & bit != 0
            && (sub.is_public_view & bit != 0 || sub.vis_tag[p] == obs.vis_domain);
        let ok_causal = origin_support & obs.active_causes != 0;
        let ok_sel = sub.presence & bit != 0 && sub.view_tag[p] == obs.selected_tag;
        let ok_acc = sub.presence & bit != 0
            && (sub.accept_tag[p] == 0 || sub.accept_tag[p] == obs.credential_tag);
        if ok_auth && ok_vis && ok_causal && ok_sel && ok_acc {
            part |= bit;
        }
    }
    let count = part.count_ones();
    let mut w = vec![0.0f64; P];
    if count == 0 {
        return (part, w, count);
    }
    let z: f64 = (0..P)
        .filter(|p| part >> p & 1 == 1)
        .map(|p| {
            let dot: i32 = obs
                .q_vec
                .iter()
                .zip(sub.keys[p].iter())
                .map(|(a, b)| a * b)
                .sum();
            (f64::from(dot) * 0.125 + f64::from(sub.bias_prop[p])).exp()
        })
        .sum();
    for p in 0..P {
        if part >> p & 1 == 1 {
            let dot: i32 = obs
                .q_vec
                .iter()
                .zip(sub.keys[p].iter())
                .map(|(a, b)| a * b)
                .sum();
            w[p] = (f64::from(dot) * 0.125 + f64::from(sub.bias_prop[p])).exp() / z;
        }
    }
    (part, w, count)
}

fn assert_matches_oracle(
    sub: &Substrate,
    obs: &ObserverPolicy,
    authz: &Authz,
    obs_idx: usize,
    out: &Outcome,
) {
    let (part, w, count) = dense_oracle(sub, obs, authz, obs_idx);
    assert_eq!(
        out.participating, part,
        "participation mask matches explicit oracle"
    );
    assert_eq!(out.count, count);
    let mut want_effect = 0.0f64;
    for p in 0..P {
        assert!(
            (out.weights[p] - w[p]).abs() < 1e-12,
            "weight[{p}] {} vs {}",
            out.weights[p],
            w[p]
        );
        want_effect += w[p] * f64::from(sub.values[p]);
    }
    match out.effect {
        Some(e) => assert!((e - want_effect).abs() < 1e-12),
        None => assert_eq!(count, 0),
    }
}

/// FAILS IF: multiple observers mutate shared substrate, require an O x P
/// stored matrix, disagree with the dense oracle, or allocate heap while
/// evaluating participation and weights from borrowed lanes.
#[test]
fn one_substrate_multiple_observers_without_stored_matrix() {
    let sub = base_substrate();
    let snapshot = sub.clone();
    let obs = base_observers();
    let authz = base_authz();
    reset_counters();
    let mut outcomes = Vec::new(); // test-harness collection of per-call results
    let mut heap_during_eval = 0u64;
    for (i, o) in obs.iter().enumerate() {
        reset_counters();
        let out = evaluate(&sub, o, &authz, i, o.context_epoch).expect("valid epochs");
        let (fa, fb, _, _) = counters();
        heap_during_eval += fa;
        assert_eq!(fb, 0, "per-observer evaluation allocated {fb} heap bytes");
        assert_matches_oracle(&sub, o, &authz, i, &out);
        outcomes.push(out);
    }
    assert_eq!(heap_during_eval, 0, "all 8 evaluations heap-free");
    assert_eq!(
        sub, snapshot,
        "shared substrate never mutated by any observer"
    );
    let masks: Vec<Mask> = outcomes.iter().map(|o| o.participating).collect();
    let mut unique = masks.clone();
    unique.sort_unstable();
    unique.dedup();
    assert!(
        unique.len() >= 3,
        "distinct observers derive distinct participation sets: {masks:?}"
    );
    // Outcome struct is a fixed small per-observer record, independent of O.
    assert!(std::mem::size_of::<Outcome>() < 256);
    println!(
        "ATTN_MEASURE {{\"observers\":{},\"distinct_participation_masks\":{},\"fresh_allocs_per_observer_eval\":0,\"dense_oracle_weight_floats\":{}}}",
        O, unique.len(), O * P
    );
}

/// FAILS IF: equal eligible presence/cardinality forces equal attention weights.
#[test]
fn equal_presence_and_participation_different_attention() {
    let mut sub = base_substrate();
    sub.is_public_view = (1u64 << P) - 1; // remove visibility divergence inside fixture
    let mut authz = base_authz();
    authz.scope_grants[0] = 0b1111;
    let mut a = base_observers()[0].clone();
    a.active_causes = ORIGIN_BITS;
    // Search policy tags for a non-trivial eligibility bucket of >= 4 items.
    let mut best_count = 0;
    for tag in 0..4u8 {
        for cred in 0..3u8 {
            a.selected_tag = tag;
            a.credential_tag = cred;
            let n = evaluate(&sub, &a, &authz, 0, a.context_epoch)
                .unwrap()
                .count;
            if n > best_count {
                best_count = n;
            }
        }
    }
    'outer: for tag in 0..4u8 {
        for cred in 0..3u8 {
            a.selected_tag = tag;
            a.credential_tag = cred;
            if evaluate(&sub, &a, &authz, 0, a.context_epoch)
                .unwrap()
                .count
                == best_count
            {
                break 'outer;
            }
        }
    }
    let mut b = a.clone(); // identical policy/identity except q_vec (context)
    b.q_vec = [
        a.q_vec[0] + 5,
        a.q_vec[1] - 6,
        a.q_vec[2] + 4,
        a.q_vec[3] - 3,
    ];
    let oa = evaluate(&sub, &a, &authz, 0, a.context_epoch).unwrap();
    let ob = evaluate(&sub, &b, &authz, 0, b.context_epoch).unwrap();
    assert_eq!(oa.authorized, ob.authorized);
    assert_eq!(oa.visible, ob.visible);
    assert_eq!(oa.causal, ob.causal);
    assert_eq!(oa.selected, ob.selected);
    assert_eq!(oa.accepted, ob.accepted);
    assert_eq!(oa.participating, ob.participating);
    assert_eq!(oa.count, ob.count);
    assert!(oa.count >= 2, "non-trivial participation, got {}", oa.count);
    assert_matches_oracle(&sub, &a, &authz, 0, &oa);
    assert_matches_oracle(&sub, &b, &authz, 0, &ob);
    let max_weight_diff = (0..P)
        .map(|p| (oa.weights[p] - ob.weights[p]).abs())
        .fold(0.0, f64::max);
    assert!(
        max_weight_diff > 1e-3,
        "weights move under context change: {max_weight_diff}"
    );
    assert!((oa.effect.unwrap() - ob.effect.unwrap()).abs() > 1e-6);
}

/// FAILS IF: equal numerical weights erase different causal origin support.
#[test]
fn equal_attention_different_causal_origins_and_withdrawal_sensitivity() {
    let mut sub = base_substrate();
    // Custom observer whose context/causal/policy admits both 9 and 11.
    let obs = ObserverPolicy {
        q_vec: [2, 1, -1, 2],
        context_epoch: 1,
        active_causes: 0b0011, // roots 0 and 1 both causally relevant to observer
        vis_domain: sub.vis_tag[9],
        selected_tag: sub.view_tag[9],
        credential_tag: 0,
        grant_epoch: 5,
    };
    assert_eq!(sub.view_tag[9], sub.view_tag[11]);
    assert_eq!(sub.accept_tag[9], sub.accept_tag[11]);
    assert_eq!(sub.required_scope[9], sub.required_scope[11]);
    // Make 9 and 11 visible under same visibility condition.
    sub.is_public_view |= (1 << 9) | (1 << 11);
    let mut authz = base_authz();
    authz.scope_grants[0] = 0b1111;
    let out = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert!(out.participating >> 9 & 1 == 1 && out.participating >> 11 & 1 == 1);
    let origins_9 = origin_set_of(&sub, 9);
    let origins_11 = origin_set_of(&sub, 11);
    assert_ne!(origins_9, origins_11, "independent causal origins differ");
    assert_eq!(origins_9, 0b0001);
    assert_eq!(origins_11, 0b0010);
    assert!(
        (out.weights[9] - out.weights[11]).abs() < 1e-12,
        "equal numerical weight"
    );
    assert_matches_oracle(&sub, &obs, &authz, 0, &out);

    // Withdraw source origin root 0 (remove its causal contribution edges from
    // owning source ledger). Origin 1 is untouched. 9 loses all causal support
    // and leaves participation; 11 survives despite having equal old weight.
    sub.causes.retain(|&(cause, _)| cause != 0);
    let after = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert_eq!(
        after.participating >> 9 & 1,
        0,
        "9 lost surviving causal root"
    );
    assert_eq!(after.participating >> 11 & 1, 1, "11 keeps root 1 support");
    assert!(after.count < out.count);
    assert_matches_oracle(&sub, &obs, &authz, 0, &after);
}

/// FAILS IF: changing observer context mutates source facts, or a context
/// meaning epoch bump can be folded through a stale borrowed handle.
#[test]
fn changed_observer_context_without_source_mutation_and_epoch_guard() {
    let mut sub = base_substrate();
    sub.is_public_view = (1u64 << P) - 1;
    let snapshot = sub.clone();
    let mut obs = base_observers()[3].clone();
    obs.active_causes = ORIGIN_BITS;
    let mut authz = base_authz();
    authz.scope_grants[3] = 0b1111;
    obs.q_vec = [0, 8, 0, 0];
    // Pick widest tag bucket for a guaranteed non-singleton participation.
    let mut best_tags = (0u8, 0u8);
    let mut best_n = 0;
    for tag in 0..4u8 {
        for cred in 0..3u8 {
            obs.selected_tag = tag;
            obs.credential_tag = cred;
            let n = evaluate(&sub, &obs, &authz, 3, obs.context_epoch)
                .unwrap()
                .count;
            if n > best_n {
                best_n = n;
                best_tags = (tag, cred);
            }
        }
    }
    obs.selected_tag = best_tags.0;
    obs.credential_tag = best_tags.1;
    let before = evaluate(&sub, &obs, &authz, 3, obs.context_epoch).unwrap();
    assert!(
        before.count >= 2,
        "before context has >=2 participants, got {}",
        before.count
    );
    assert_matches_oracle(&sub, &obs, &authz, 3, &before);

    // Context vector update: source facts untouched. Deterministically pick a
    // vector that produces distinct logits on the participating set.
    let mut chosen_next = None;
    for seed in 1..64i32 {
        let cand = [
            seed % 7 - 3,
            (2 * seed) % 5 - 2,
            (3 * seed) % 9 - 4,
            seed % 3,
        ];
        obs.q_vec = cand;
        let cand_out = evaluate(&sub, &obs, &authz, 3, obs.context_epoch).unwrap();
        let d = (0..P)
            .map(|p| (before.weights[p] - cand_out.weights[p]).abs())
            .fold(0.0, f64::max);
        if d > 1e-3 {
            chosen_next = Some((cand, cand_out));
            break;
        }
    }
    let (next_q, expected_next) =
        chosen_next.expect("context direction separating participating keys exists");
    obs.q_vec = next_q;
    obs.context_epoch += 1; // new context issue epoch
                            // Stale borrowed handle with old epoch is refused BEFORE reading meanings.
    assert_eq!(
        evaluate(&sub, &obs, &authz, 3, obs.context_epoch - 1),
        Err(EvalError::StaleContextEpoch)
    );
    let after_vec = evaluate(&sub, &obs, &authz, 3, obs.context_epoch).unwrap();
    assert_matches_oracle(&sub, &obs, &authz, 3, &after_vec);
    let ctx_max_diff = (0..P)
        .map(|p| (before.weights[p] - after_vec.weights[p]).abs())
        .fold(0.0, f64::max);
    assert!(
        ctx_max_diff > 1e-3,
        "context vector change moves attention: {ctx_max_diff}"
    );
    assert_eq!(after_vec.weights, expected_next.weights);

    // Pure semantic re-encoding: numeric q_vec values unchanged, context
    // meaning epoch bumped (codebook meaning changed with identical numbers).
    let numeric_before = obs.q_vec;
    obs.context_epoch += 1;
    assert_eq!(obs.q_vec, numeric_before);
    assert_eq!(
        evaluate(&sub, &obs, &authz, 3, obs.context_epoch - 1),
        Err(EvalError::StaleContextEpoch)
    );
    let after_epoch = evaluate(&sub, &obs, &authz, 3, obs.context_epoch).unwrap();
    assert_matches_oracle(&sub, &obs, &authz, 3, &after_epoch);
    assert_eq!(
        sub, snapshot,
        "source substrate identical across context updates"
    );
}

/// FAILS IF: source mutation outside an observer's causal/structural
/// participation changes that observer's answer, or mutation fails to affect
/// a control observer that does depend on it (negative control).
#[test]
fn changed_source_without_affected_observer() {
    let mut sub = base_substrate();
    let obs_list = base_observers();
    let authz = base_authz();
    let outs: Vec<Outcome> = obs_list
        .iter()
        .enumerate()
        .map(|(i, o)| evaluate(&sub, o, &authz, i, o.context_epoch).unwrap())
        .collect();
    // Find participant s that observer 0 causally excludes, and a control
    // observer o2 that participates on s.
    let mut found = None;
    for s in 0..P {
        if outs[0].causal >> s & 1 == 0 {
            if let Some(o2) = (0..O).find(|&j| outs[j].participating >> s & 1 == 1) {
                found = Some((s, o2));
                break;
            }
        }
    }
    let (s, o2) =
        found.expect("fixture has causally excluded s for observer 0 and participating o2");
    // Mutate source values AND source presence of s.
    let before_0 = evaluate(&sub, &obs_list[0], &authz, 0, obs_list[0].context_epoch).unwrap();
    sub.values[s] = sub.values[s].saturating_add(50_000);
    sub.presence &= !(1u64 << s); // source coordinate withdrawn from presence
    let after_0 = evaluate(&sub, &obs_list[0], &authz, 0, obs_list[0].context_epoch).unwrap();
    assert_eq!(before_0.participating, after_0.participating);
    assert_eq!(before_0.count, after_0.count);
    assert_eq!(before_0.weights, after_0.weights);
    assert!((before_0.effect.unwrap() - after_0.effect.unwrap()).abs() < 1e-12);
    // Negative control: observer o2 depended on s; its participation count drops by 1.
    let after_o2 = evaluate(&sub, &obs_list[o2], &authz, o2, obs_list[o2].context_epoch).unwrap();
    assert_eq!(after_o2.count, outs[o2].count - 1);
    assert_ne!(after_o2.participating, outs[o2].participating);
}

/// FAILS IF: withdrawing a participating coordinate leaves stale normalization,
/// fails to redistribute mass to survivors, or drops non-withdrawn participants.
#[test]
fn withdrawal_and_attention_redistribution_with_live_normalizer() {
    let mut sub = base_substrate();
    let mut obs = base_observers()[0].clone();
    obs.active_causes = ORIGIN_BITS;
    let mut authz = base_authz();
    authz.scope_grants[0] = 0b1111;
    // Widen visibility/selection so at least 4 participants participate.
    let candidate = (0..P)
        .find(|&p| {
            sub.view_tag[p] == 0
                && (sub.accept_tag[p] == 0 || sub.accept_tag[p] == obs.credential_tag)
        })
        .unwrap();
    obs.selected_tag = sub.view_tag[candidate];
    obs.vis_domain = sub.vis_tag[candidate];
    let widen_public: Mask = (0..P)
        .filter(|p| sub.view_tag[*p] == 0)
        .fold(0u64, |acc, p| acc | (1u64 << p));
    sub.is_public_view |= widen_public;
    let before = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert!(
        before.count >= 3,
        "need at least 3 participants to test redistribution, got {}",
        before.count
    );
    let target = (0..P)
        .find(|&p| before.participating >> p & 1 == 1)
        .unwrap();
    // Withdraw target's participant presence bit only.
    sub.presence &= !(1u64 << target);
    let after = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert_eq!(
        after.participating,
        before.participating & !(1u64 << target)
    );
    assert_eq!(after.count, before.count - 1);
    assert_matches_oracle(&sub, &obs, &authz, 0, &after);
    let sum_w: f64 = (0..P).map(|p| after.weights[p]).sum();
    assert!((sum_w - 1.0).abs() < 1e-12);
    for p in 0..P {
        if after.participating >> p & 1 == 1 {
            assert!(
                after.weights[p] > before.weights[p],
                "survivor {p} weight increases"
            );
        }
    }
    // Stale denominator falsifier: reusing before.z leaves total mass < 1.
    let stale_mass: f64 = (0..P)
        .filter(|p| after.participating >> p & 1 == 1)
        .map(|p| after.weights[p] * after.z / before.z)
        .sum();
    assert!(
        stale_mass < 1.0 - 1e-6,
        "old normalizer leaves missing mass: {stale_mass}"
    );
}

/// FAILS IF: participation cardinality is read from global source presence
/// instead of observer eligibility grain, or empty participation yields NaN.
#[test]
fn observer_dependent_participation_cardinality_and_empty_boundary() {
    let sub = base_substrate();
    let obs = base_observers();
    let authz = base_authz();
    let global_presence_count = sub.presence.count_ones();
    assert_eq!(global_presence_count, 16);
    let mut counts = Vec::new();
    for (i, o) in obs.iter().enumerate() {
        let out = evaluate(&sub, o, &authz, i, o.context_epoch).unwrap();
        assert_eq!(
            out.count,
            out.participating.count_ones(),
            "popcount at eligibility grain"
        );
        assert_eq!(out.count, dense_oracle(&sub, o, &authz, i).2);
        counts.push(out.count);
    }
    let mut distinct = counts.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(
        distinct.len() >= 3,
        "observer-dependent cardinalities vary: {counts:?}"
    );
    assert!(counts.iter().any(|&c| c != global_presence_count));

    // Zero participation via observer causal context (active_causes = 0).
    let mut empty_obs = obs[0].clone();
    empty_obs.active_causes = 0;
    let empty = evaluate(&sub, &empty_obs, &authz, 0, empty_obs.context_epoch).unwrap();
    assert_eq!(empty.participating, 0);
    assert_eq!(empty.count, 0);
    assert_eq!(empty.z, 0.0);
    assert_eq!(empty.effect, None);
    assert!(empty.weights.iter().all(|&w| w == 0.0 && !w.is_nan()));

    // Zero participation via independent authorization denial (all scopes revoked).
    let mut no_scope_authz = base_authz();
    no_scope_authz.scope_grants[0] = 0;
    let unauth = evaluate(&sub, &obs[0], &no_scope_authz, 0, obs[0].context_epoch).unwrap();
    assert_eq!(unauth.authorized, 0);
    assert_eq!(unauth.count, 0);
    assert_eq!(unauth.effect, None);
}

/// FAILS IF: visibility or causal relevance authorizes access, unauthorized
/// high-score candidates are scored before masking, or stale grants pass.
#[test]
fn authorization_enforced_independently_before_scoring_work() {
    let sub = base_substrate();
    let mut obs = base_observers()[0].clone();
    obs.active_causes = ORIGIN_BITS;
    let mut authz = base_authz();
    // Pick a target participant with highest raw bias among all participants.
    let mut target = 0usize;
    let mut best = f64::NEG_INFINITY;
    for p in 0..P {
        let l = raw_logit(&sub, &obs, p);
        if l > best {
            best = l;
            target = p;
        }
    }
    // Tailor non-auth stages of observer so target passes visibility, causal,
    // selection, and participant acceptance cleanly.
    obs.vis_domain = sub.vis_tag[target];
    obs.selected_tag = sub.view_tag[target];
    obs.credential_tag = sub.accept_tag[target];
    obs.active_causes = origin_set_of(&sub, target);
    let target_scope = sub.required_scope[target];
    // Deny ONLY target's scope, grant all other scopes to observer 0.
    authz.scope_grants[0] = 0b1111 & !(1u8 << target_scope);
    reset_counters();
    let out = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    let (_, _, score_calls, scored_mask) = counters();
    assert!(out.visible >> target & 1 == 1, "target is visible");
    assert!(out.causal >> target & 1 == 1, "target is causally relevant");
    assert_eq!(out.authorized >> target & 1, 0, "target unauthorized");
    assert_eq!(
        out.participating >> target & 1,
        0,
        "unauthorized target excluded"
    );
    assert_eq!(
        scored_mask >> target & 1,
        0,
        "unauthorized target NEVER scored (no post-mask hiding)"
    );
    assert_eq!(
        score_calls,
        u64::from(out.count),
        "exactly one score per participating item"
    );
    assert_matches_oracle(&sub, &obs, &authz, 0, &out);

    // Independent grant epoch revocation: observer context and substrate unchanged.
    authz.current_grant_epoch += 1;
    assert_eq!(
        evaluate(&sub, &obs, &authz, 0, obs.context_epoch),
        Err(EvalError::StaleGrantEpoch)
    );
}

/// FAILS IF: the six attribute/policy lanes silently encode an arbitrary
/// non-factorizable pairwise exception without an explicit owner-side fact.
#[test]
fn sufficiency_boundary_and_owner_side_sparse_exception_fact() {
    let sub = base_substrate();
    let base = base_observers()[0].clone();
    // Two distinct participant IDs with identical non-identity attribute lanes.
    let p_a = 9usize;
    let p_b = 11usize;
    // Our participant model derives policy purely from attribute lanes, so an
    // arbitrary pairwise exception on (observer A, p_b) but NOT (observer A, p_a)
    // cannot come from attribute rules alone. Model an additional independent
    // SoA fact owned BY PARTICIPANT p_b: a sparse list of accepted observer IDs.
    // This adds k entries (here 1), never an O x P matrix.
    #[derive(Clone)]
    struct ParticipantOwnedException {
        participant: u8,
        observer_allow_list: Vec<u8>, // sparse SoA lane owned by participant
    }
    let obs_a_id = 0u8;
    let obs_b_id = 2u8;
    let mut obs_a = base.clone();
    obs_a.q_vec = [1, 2, 3, 0]; // policy lanes identical for o_a and o_b below
    let obs_b = obs_a.clone(); // identical policy/context lanes, distinct persistent identity

    // Baseline attribute rule (no pairwise matrix): view_tag match.
    let attr_rule = |o: &ObserverPolicy, p: usize| -> bool { sub.view_tag[p] == o.selected_tag };
    assert_eq!(attr_rule(&obs_a, p_a), attr_rule(&obs_b, p_a));
    assert!(
        !attr_rule(&obs_a, p_b),
        "p_b is NOT admitted by attribute rule alone (non-vacuous exception path)"
    );

    // Desired policy: allow (obs_a, p_a) and (obs_b, p_a) by attribute rule, and
    // additionally allow the pair (obs_a, p_b) ONLY via p_b's owned exception lane.
    let exceptions = [ParticipantOwnedException {
        participant: p_b as u8,
        observer_allow_list: vec![obs_a_id],
    }];
    let decide = |o_id: u8, o: &ObserverPolicy, p: usize, use_exceptions: bool| -> bool {
        if attr_rule(o, p) {
            return true;
        }
        if use_exceptions {
            return exceptions
                .iter()
                .any(|e| usize::from(e.participant) == p && e.observer_allow_list.contains(&o_id));
        }
        false
    };
    // Without the independent exception fact, both observers get identical answers.
    assert_eq!(
        decide(obs_a_id, &obs_a, p_b, false),
        decide(obs_b_id, &obs_b, p_b, false)
    );
    // With p_b's sparse owned list, only obs_a gets the exception; obs_b does not.
    assert_ne!(
        decide(obs_a_id, &obs_a, p_b, true),
        decide(obs_b_id, &obs_b, p_b, true)
    );
    assert!(decide(obs_a_id, &obs_a, p_b, true));
    assert!(!decide(obs_b_id, &obs_b, p_b, true));
    let stored_exception_entries: usize =
        exceptions.iter().map(|e| e.observer_allow_list.len()).sum();
    assert_eq!(
        stored_exception_entries, 1,
        "O(1) sparse facts, never {O}x{P} cells"
    );
}

/// FAILS IF: exact structural exclusion drops oracle-eligible coordinates, or
/// approximate numerical pruning is mistaken for exact exclusion or bypasses authz.
#[test]
fn exact_structural_exclusion_vs_approximate_numerical_pruning() {
    let mut sub = base_substrate();
    sub.is_public_view = (1u64 << P) - 1; // all public in this local copy so selection grain is isolated
    let mut obs = base_observers()[0].clone();
    obs.active_causes = ORIGIN_BITS;
    let mut authz = base_authz();
    authz.scope_grants[0] = 0b1111;

    // Pick the (selected_tag, credential_tag) pair yielding the largest exact
    // participation set so top-2 pruning has real mass to drop.
    let mut best_pair = (0u8, 0u8);
    let mut best_out = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    for tag in 0..4u8 {
        for cred in 0..3u8 {
            let mut cand_obs = obs.clone();
            cand_obs.selected_tag = tag;
            cand_obs.credential_tag = cred;
            let cand = evaluate(&sub, &cand_obs, &authz, 0, cand_obs.context_epoch).unwrap();
            if cand.count > best_out.count {
                best_out = cand;
                best_pair = (tag, cred);
            }
        }
    }
    obs.selected_tag = best_pair.0;
    obs.credential_tag = best_pair.1;
    let out = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert_eq!(out.participating, best_out.participating);
    assert!(
        out.count >= 4,
        "need >= 4 participants for pruning comparison: {}",
        out.count
    );
    assert_matches_oracle(&sub, &obs, &authz, 0, &out);

    // EXACT structural exclusion 1: narrow causal source roots to origin 0 only.
    // Exact exclusion = 0 weight/mask error against a fresh oracle and is a
    // subset of the prior participating set.
    let mut tighter_obs = obs.clone();
    tighter_obs.active_causes = 0b0001;
    let tight = evaluate(&sub, &tighter_obs, &authz, 0, tighter_obs.context_epoch).unwrap();
    assert_eq!(tight.participating, out.participating & tight.participating);
    assert!(
        tight.count < out.count,
        "causal narrowing strictly excludes some items"
    );
    assert_matches_oracle(&sub, &tighter_obs, &authz, 0, &tight);

    // EXACT structural exclusion 2: independent scope revocation removes every
    // position requiring that scope and never touches oracle eligibility.
    let mut tight_authz = base_authz();
    tight_authz.scope_grants[0] = 0b0001; // only scope 0 remains granted
    let tight_auth = evaluate(&sub, &obs, &tight_authz, 0, obs.context_epoch).unwrap();
    assert!(tight_auth.participating & !out.participating == 0);
    for (p, &req_scope) in sub.required_scope.iter().enumerate() {
        if req_scope != 0 {
            assert_eq!(tight_auth.participating >> p & 1, 0);
        }
    }
    assert_matches_oracle(&sub, &obs, &tight_authz, 0, &tight_auth);

    // APPROXIMATE numerical pruning: drop all but top-2 logits among policy-ELIGIBLE
    // participants (drops coordinates the policy itself admits). Uses exact f64
    // logits with no quantization so the L1 identity is exact to rounding.
    let mut ranked: Vec<(f64, usize)> = (0..P)
        .filter(|p| out.participating >> p & 1 == 1)
        .map(|p| {
            let l = raw_logit(&sub, &obs, p);
            (l, p)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    let keep_top2: Mask = (1u64 << ranked[0].1) | (1u64 << ranked[1].1);
    assert!(
        keep_top2 & !out.participating == 0,
        "approx pruning stays inside eligible set"
    );
    assert!(
        keep_top2 & !out.authorized == 0,
        "approx pruning never introduces unauthorized items"
    );
    let mut pruned_z = 0.0f64;
    for p in [ranked[0].1, ranked[1].1] {
        let l = raw_logit(&sub, &obs, p);
        pruned_z += l.exp();
    }
    let mut l1_err = 0.0f64;
    let mut dropped_mass = 0.0f64;
    for (p, &w_exact) in out.weights.iter().enumerate() {
        if out.participating >> p & 1 == 0 {
            continue;
        }
        let w_pruned = if keep_top2 >> p & 1 == 1 {
            w_exact * out.z / pruned_z
        } else {
            0.0
        };
        l1_err += (w_pruned - w_exact).abs();
        if keep_top2 >> p & 1 == 0 {
            dropped_mass += w_exact;
        }
    }
    assert!(
        dropped_mass > 0.02,
        "pruning drops real policy-eligible mass: {dropped_mass}"
    );
    // Exact mathematical identity: L1 error of renormalized subset = 2 * dropped mass.
    assert!(
        (l1_err - 2.0 * dropped_mass).abs() < 1e-12,
        "identity l1={l1_err} mass={dropped_mass}"
    );
    // Declared error budget check is explicit and separate from semantic eligibility.
    let loose_budget = 0.95;
    let strict_budget = 0.01;
    assert!(l1_err <= loose_budget);
    assert!(
        l1_err > strict_budget,
        "pruned result must NOT pass strict exact budget"
    );
    println!(
        r#"ATTN_PRUNE {{"eligible_count":{},"dropped_mass":{dropped_mass:.6},"l1_error":{l1_err:.6}}}"#,
        out.count
    );
}

/// FAILS IF: Magic Sets fails to restrict materialized causal support to the
/// queried root, changes the query answer, or leaves numerical scoring work
/// outside the production-derived causal support slice.
#[test]
fn magic_sets_restrict_causal_support_before_numerical_attention() {
    let mut sub = base_substrate();
    let plain_src = r#"
        pred cause_edge(u32, u32).
        pred support(u32, u32).
        support(X, Y) :- cause_edge(X, Y).
        support(X, Z) :- support(X, Y), cause_edge(Y, Z).
        ?- support(1, Y).
    "#;
    let magic_src = r#"
        #pragma magic_sets = on
        pred cause_edge(u32, u32).
        pred support(u32, u32).
        support(X, Y) :- cause_edge(X, Y).
        support(X, Z) :- support(X, Y), cause_edge(Y, Z).
        ?- support(1, Y).
    "#;
    // Graph node ids are participant index + 1; root participant 0 is node id 1.
    let edges: Vec<(u32, u32)> = sub
        .causes
        .iter()
        .map(|&(c, d)| (u32::from(c) + 1, u32::from(d) + 1))
        .collect();

    let run_typed = |src: &str, magic: bool| {
        let mut c = Compiler::new();
        let plan = c.compile(src).expect("compile");
        let mut ex = CubeExecutor::new();
        for (name, id) in c.rel_ids() {
            ex.register_relation(*id, name);
        }
        ex.put_relation("cause_edge", &edges);
        if magic {
            let program = parse_program(src).expect("parse");
            let rewrite = rewrite_magic_sets(&program).expect("rewrite");
            ex.demand_magic_rewrite(&rewrite);
        }
        let rep = ex.execute_plan(&plan).expect("plan");
        assert!(rep.refused.is_empty(), "refusals: {:?}", rep.refused);
        ex
    };

    let plain_ex = run_typed(plain_src, false);
    let magic_ex = run_typed(magic_src, true);

    let norm_rows = |ex: &CubeExecutor, name: &str| {
        let mut v: Vec<Vec<u32>> = ex.relation(name).unwrap_or_default();
        v.sort_unstable();
        v.dedup();
        v
    };
    let plain_support = norm_rows(&plain_ex, "support");
    let magic_support = norm_rows(&magic_ex, "support");
    assert!(!magic_support.is_empty(), "magic support slice non-empty");
    assert_eq!(
        norm_rows(&magic_ex, "__xlog_query_0"),
        norm_rows(&plain_ex, "__xlog_query_0"),
        "magic sets preserve exact query answer"
    );
    assert!(!norm_rows(&magic_ex, "__xlog_query_0").is_empty());

    // Every materialized magic row is bound to queried root 1, and equals the
    // exact slice of the full support closure filtered to root 1.
    let expected_slice: Vec<Vec<u32>> = plain_support
        .iter()
        .filter(|r| r[0] == 1)
        .cloned()
        .collect();
    assert_eq!(magic_support, expected_slice);
    assert!(
        magic_support.len() < plain_support.len(),
        "fewer materialized support rows"
    );
    assert!(magic_support.iter().all(|r| r[0] == 1));

    // Convert production Magic Sets rows (both bound root column and free
    // target column) into the causal support mask handed to scoring. The
    // independent traversal below is ONLY an oracle comparison.
    let magic_support_mask: Mask = magic_support.iter().fold(0u64, |acc, r| {
        acc | (1u64 << (r[1] - 1)) | (1u64 << (r[0] - 1))
    });
    let mut obs = base_observers()[0].clone();
    obs.active_causes = 0b0001; // only origin root 0
    let expected_causal: Mask = (0..P)
        .filter(|p| origin_set_of(&sub, *p) & 1 != 0)
        .fold(0u64, |acc, p| acc | (1u64 << p));
    assert_eq!(magic_support_mask, expected_causal);

    let mut authz = base_authz();
    authz.scope_grants[0] = 0b1111;
    sub.is_public_view = (1u64 << P) - 1;
    let mut best_tags = (obs.selected_tag, obs.credential_tag);
    let mut best_n = 0;
    for tag in 0..4u8 {
        for cred in 0..3u8 {
            obs.selected_tag = tag;
            obs.credential_tag = cred;
            let n = evaluate_with_support(
                &sub,
                &obs,
                &authz,
                0,
                obs.context_epoch,
                Some(magic_support_mask),
            )
            .unwrap()
            .count;
            if n > best_n {
                best_n = n;
                best_tags = (tag, cred);
            }
        }
    }
    obs.selected_tag = best_tags.0;
    obs.credential_tag = best_tags.1;

    reset_counters();
    let out = evaluate_with_support(
        &sub,
        &obs,
        &authz,
        0,
        obs.context_epoch,
        Some(magic_support_mask),
    )
    .unwrap();
    let (_, _, score_calls, scored_mask) = counters();
    assert!(
        out.count >= 2,
        "magic-fed scoring covers multiple items, got {}",
        out.count
    );
    assert_eq!(
        out.causal, magic_support_mask,
        "causal stage consumed supplied mask"
    );
    assert_eq!(
        scored_mask & !magic_support_mask,
        0,
        "no scoring outside supplied support"
    );
    assert_eq!(score_calls, u64::from(out.count));
    // Oracle parity of the production-Magic-Sets-fed result.
    assert_matches_oracle(&sub, &obs, &authz, 0, &out);
    // Cross-path parity: supplying Magic Sets support yields the exact answer
    // of full graph-traversal eligibility for the same policy.
    let graph_path = evaluate(&sub, &obs, &authz, 0, obs.context_epoch).unwrap();
    assert_eq!(out.participating, graph_path.participating);
    assert_eq!(out.weights, graph_path.weights);
    assert_eq!(out.effect, graph_path.effect);

    // Negative control (proves handoff is load-bearing, not ignored): drop the
    // first materialized Magic Sets row from the support input and re-evaluate.
    // Scoring MUST drop that coordinate and renormalize weights.
    let dropped_row = &magic_support[0];
    let dropped_pos = usize::try_from(dropped_row[1] - 1).unwrap();
    let narrowed_rows = &magic_support[1..];
    let narrowed_mask: Mask = narrowed_rows.iter().fold(0u64, |acc, r| {
        acc | (1u64 << (r[1] - 1)) | (1u64 << (r[0] - 1))
    });
    assert_ne!(
        narrowed_mask, magic_support_mask,
        "truncated support input differs"
    );
    reset_counters();
    let narrowed = evaluate_with_support(
        &sub,
        &obs,
        &authz,
        0,
        obs.context_epoch,
        Some(narrowed_mask),
    )
    .unwrap();
    let (_, _, narrowed_calls, narrowed_scored) = counters();
    assert_eq!(
        narrowed.causal,
        magic_support_mask & narrowed_mask,
        "causal stage tracks dropped row"
    );
    assert_eq!(narrowed_scored & !narrowed_mask, 0);
    assert_eq!(narrowed_calls, u64::from(narrowed.count));
    if out.participating >> dropped_pos & 1 == 1 {
        assert_eq!(
            narrowed.participating,
            out.participating & !(1u64 << dropped_pos)
        );
        assert!(narrowed.count < out.count);
        assert_ne!(
            narrowed.weights, out.weights,
            "weights renormalize over reduced support"
        );
    } else {
        assert_eq!(narrowed.participating, out.participating);
    }

    println!(
        r#"ATTN_MAGIC {{"plain_support_rows":{},"magic_support_rows":{},"query_answer_rows":{},"scored_positions":{},"narrowed_scored_positions":{}}}"#,
        plain_support.len(),
        magic_support.len(),
        norm_rows(&magic_ex, "__xlog_query_0").len(),
        score_calls,
        narrowed_calls
    );
}
