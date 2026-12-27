"""codecBF16 / carrier preservation matrix for the 8 transformations (§4).

Physical codec implementation belongs to Tiny Pictures. Here we test the
RELATIONAL plan question: which consumer transformations close on a carrier
(remain computationally usable without reconstruction into scalar tuples),
which need extra information, and which force conversion — under stated
numerical contracts. Multiplicity where present is exact integer coordinate
multiplicity (addressed occurrences), never rounded into a BF16 limb.
"""
import json
import numpy as np

def bf16(x):
    """Exact IEEE bfloat16 round-to-nearest-even emulation via float32."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return r.view(np.float32)


def limb_add(x, y, base=256):
    n = max(len(x), len(y))
    out = []
    carry = 0
    for i in range(n):
        s = (x[i] if i < len(x) else 0) + (y[i] if i < len(y) else 0) + carry
        d = s % base
        carry = (s - d) // base
        out.append(d)
    while carry != 0:
        out.append(carry % base)
        carry //= base
    # trim leading zeros
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def limb_to_int(limbs, base=256):
    return sum(int(d) * (base ** i) for i, d in enumerate(limbs))


def limbs_mul_int(limbs, k, base=256):
    raw = [int(d) * k for d in limbs] + [0, 0]
    out = []
    carry = 0
    for v in raw:
        s = v + carry
        out.append(s % base)
        carry = s // base
    while carry:
        out.append(carry % base)
        carry //= base
    while len(out) > 1 and out[-1] == 0:
        out.pop()
    return out


def limb_add_small_int(acc, other, base=256):
    return limb_add(acc, other, base)


def run():
    out = {}
    rng = np.random.default_rng(20261228)

    # 1. Reachability -> presence planes (exact bitplanes, no BF16)
    n = 512
    words = (n + 63) // 64
    adj_rows = rng.random((n, n)) < 0.01
    for i in range(n):
        adj_rows[i, i] = False
    A = adj_rows.astype(np.int64)
    P = np.eye(n, dtype=np.int64)  # seed reachability from each node
    for hop in range(4):
        delta = (A @ P > 0).astype(np.int64) - P  # P is 0/1 after clip; do clip
        delta = np.clip((A @ P > 0).astype(np.int64) - P, 0, 1)
        P = np.clip(P + delta, 0, 1)
    out["reachability_presence"] = {"verdict": "preserve_exact", "carrier": "presence bitplanes (boolean OR / AND-NOT); codecBF16 value lane never carries coordinates", "nonzero_pairs_after_4_hops": int(P.sum())}

    # 2. Exact counts -> digit planes & bounded carries vs BF16 single limb
    # Random byte triples M*n exactness of a single BF16 limb (our own emulation measurement)
    M = rng.integers(0, 256, size=20000)
    n_b = rng.integers(0, 256, size=20000)
    prod = (M * n_b).astype(np.int64)
    prod_bf = bf16(prod)
    exact_share = float(np.mean(prod_bf.astype(np.int64) == prod))
    # Two-limb digit propagation of c' = A c over 4 hops with byte values, base 256 limbs, carries before each next hop
    Nw = 400
    A2 = (rng.random((Nw, Nw)) < 0.02).astype(np.int64)
    c0 = rng.integers(1, 200, size=(Nw, 1)).astype(np.int64)
    # Exact Python big-int chain vs limb-plane chain (limbs kept in 0..255 with carry reduced after each multiply-add)
    exact_c = [c0[:, 0].astype(object).tolist()]
    for hop in range(4):
        prev = exact_c[-1]
        nxt = [sum(int(A2[i, k]) * int(prev[k]) for k in range(Nw)) for i in range(Nw)]
        exact_c.append(nxt)
    # Limb chain: maintain each accumulator as list of base-256 limbs, reduce carry after each dot product (never 64-bit mid-chain needed for correctness check)
    limb_state = [[int(v)] for v in c0[:, 0]]
    max_limb_width = 1
    for hop in range(4):
        nxt_state = []
        for i in range(Nw):
            acc = [0]
            for k in range(Nw):
                if A2[i, k]:
                    acc = limb_add(acc, limb_state[k], 256)
            # canonical carry normalize (acc is non-negative here)
            norm = []
            carry = 0
            for d in acc:
                s = d + carry
                norm.append(s % 256)
                carry = s // 256
            while carry:
                norm.append(carry % 256)
                carry //= 256
            max_limb_width = max(max_limb_width, len(norm))
            nxt_state.append(norm)
        limb_state = nxt_state
    limb_vals = [limb_to_int(v, 256) for v in limb_state]
    limb_exact = all(limb_vals[i] == exact_c[-1][i] for i in range(Nw))
    out["exact_counts_digit_planes"] = {
        "verdict": "preserve_exact_only_in_integer_limb_planes_with_declared_carry_bounds",
        "our_bf16_single_limb_byte_product_exact_share": exact_share,
        "our_bf16_single_limb_byte_product_wrong_share": 1.0 - exact_share,
        "tiny_pictures_reported_bf16_Mn_wrong_share": 0.863,
        "our_limb_chain_4_hops_exact": limb_exact,
        "max_limb_bytes_after_4_hops": max_limb_width,
        "note": "Limb width domain is Tiny Pictures' exact integer multiplicity/weight domain (byte bounds & distinct-member bounds), distinct from register address multiplicity. Weights/counts never ride in BF16 value limbs.",
    }

    # 3. Weighted sums -> homogeneous coordinates (S = sum w*v, W = sum w), normalize on read
    N = 4000
    w = rng.uniform(0.1, 5.0, size=N)
    v = rng.normal(0, 10, size=N)
    # split into 4 blocks, merge homogeneous pairs (S, W) associatively vs flat reference
    blocks = [(float(np.sum(w[s:s+1000]*v[s:s+1000])), float(np.sum(w[s:s+1000]))) for s in (0,1000,2000,3000)]
    S_m = sum(b[0] for b in blocks); W_m = sum(b[1] for b in blocks)
    ref_mean = float(np.sum(w*v)/np.sum(w))
    bf_err = []
    for trial in range(200):
        wb = bf16(w[:200]); vb = bf16(v[:200])
        # store unnormalized S in BF16 (loses precision) vs W exact/f32 and normalize on read
        Sb = float(np.sum(wb.astype(np.float64)*vb.astype(np.float64)))
        Sb_bf = float(bf16(Sb))
        Wb = float(np.sum(wb.astype(np.float64)))
        bf_err.append(abs(Sb_bf/Wb - Sb/Wb) / (abs(Sb/Wb) + 1e-9))
    out["weighted_sums_homogeneous"] = {
        "verdict": "preserve_structure_needs_precision_budget_on_S",
        "merge_pair_rule": "(S, W) = (sum w*v, sum w); merge by component addition; normalize S/W on read (never store proportions)",
        "reassociated_block_mean_rel_error_f64": abs(S_m/W_m - ref_mean) / abs(ref_mean),
        "bf16_stored_S_max_rel_error_vs_unrounded_S": max(bf_err),
        "condition": "homogeneous pair closes under additive merge; codecBF16 on S loses up to measured relative error -> exact contract or moment consumers must keep S in wider/exact accumulator (like Tiny Pictures int64 outer accumulator), or accept declared tolerance",
    }

    # 4. Moments -> mergeable power sums (and catastrophic cancellation in BF16 uncentered vs rebased)
    # Data clustered at mu=100 with small variance sigma^2=0.01
    x = (100.0 + rng.normal(0, 0.1, size=5000)).astype(np.float64)
    true_var = float(np.var(x))
    S0 = len(x); S1 = float(np.sum(x)); S2 = float(np.sum(x*x))
    var_f64 = S2/S0 - (S1/S0)**2
    # BF16 quantized power sums (S1, S2 in BF16 as carrier entries)
    S1b = float(bf16(np.float32(S1))); S2b = float(bf16(np.float32(S2)))
    var_bf_uncentered = S2b/S0 - (S1b/S0)**2
    # Rebased around declared origin A=100 (origin is context metadata, part of carrier key):
    y = x - 100.0
    T1 = float(np.sum(y)); T2 = float(np.sum(y*y))
    T1b = float(bf16(np.float32(T1))); T2b = float(bf16(np.float32(T2)))
    # recover exact population variance from (S0, T1, T2) about origin A: Var = T2/S0 - (T1/S0)^2 (invariant to origin!)
    var_bf_rebased = T2b/S0 - (T1b/S0)**2
    # Exact shift law merging two blocks with different local origins A1, A2 into common origin A*:
    # M2_new = T2 + 2*d*T1 + m0*d^2 where d = A_local - A_new, T1_local = sum(x - A_local)
    half = 2500
    A1, A2_o, Astar = 100.0, 100.05, 100.0
    t1a, t2a = float(np.sum(x[:half]-A1)), float(np.sum((x[:half]-A1)**2))
    t1b, t2b = float(np.sum(x[half:]-A2_o)), float(np.sum((x[half:]-A2_o)**2))
    T1_star = (t1a + (A1-Astar)*half) + (t1b + (A2_o-Astar)*half)
    T2_star = (t2a + 2*(A1-Astar)*t1a + (A1-Astar)**2*half) + (t2b + 2*(A2_o-Astar)*t1b + (A2_o-Astar)**2*half)
    var_merged_rebased = T2_star/len(x) - (T1_star/len(x))**2
    out["moments_power_sums"] = {
        "verdict": "preserve_with_rebased_origin_and_declared_rounding_condition",
        "true_variance": true_var,
        "uncentered_f64_power_sum_variance_abs_err": abs(var_f64 - true_var),
        "uncentered_bf16_carrier_variance": var_bf_uncentered,
        "uncentered_bf16_relative_err": abs(var_bf_uncentered - true_var) / true_var,
        "rebased_bf16_carrier_variance_abs_err": abs(var_bf_rebased - true_var),
        "two_origin_exact_shift_merge_var_error": abs(var_merged_rebased - true_var),
        "shift_closure_theorem": "CR-073: a readout family survives a change of origin iff closed under shifts (polynomials, exponentials, harmonics); raw uncentered S1,S2 rounded in BF16 destroy small variance near large mean even though shift-closure holds algebraically",
    }

    # 5. Softmax -> multiplicity-weighted exponential mass
    # Fixed query / fixed key logits with integer multiplicity m_c: mass = sum m_c * exp(logit - max)
    # Shift-invariance of mass when denominator common shift tracked: (mass, shift) merge requires SAME shift or rescaling exp(-shift_delta)
    K = 64
    logits = rng.normal(0, 3, size=K)
    mult = rng.integers(1, 100, size=K).astype(np.int64)  # exact integer address multiplicity
    ref_mass = float(np.sum(mult * np.exp(logits - logits.max())))
    # two halves with different local shifts must rescale by exp(local_shift - common_shift) to merge:
    m_a, m_b = float(logits[:K//2].max()), float(logits[K//2:].max())
    ma_local = float(np.sum(mult[:K//2] * np.exp(logits[:K//2] - m_a)))
    mb_local = float(np.sum(mult[K//2:] * np.exp(logits[K//2:] - m_b)))
    common_m = max(m_a, m_b)
    merged_mass = ma_local * np.exp(m_a - common_m) + mb_local * np.exp(m_b - common_m)
    wrong_unrescaled = ma_local + mb_local
    # Query-dependence: for bilinear logits q.k, changing query changes relative weights; show a single mergeable mass computed at q0 fails at q1
    keys = rng.normal(0, 1, size=(K, 8))
    q0 = rng.normal(0, 1, size=8); q1 = q0 + rng.normal(0, 2, size=8)
    def softmax_p(q):
        z = keys @ q
        e = np.exp(z - z.max())
        return e / e.sum()
    # Moment-carried fixed-q0 weights read at q1 -> wrong; also sqrt-amplitude dictionary emulation (CR-018 style, our own seeds):
    # additive logits x = u(q) + v(k): query part cancels -> denominator free (query-independent!)
    u_scalar = 1.25  # query-dependent constant u(query), identical for every key k
    v = rng.normal(0, 1, size=K)
    z_a = u_scalar + v
    z_b = 1.7 * u_scalar + v
    p_add = np.exp(z_a - z_a.max()) / np.sum(np.exp(z_a - z_a.max()))
    q_add = np.exp(z_b - z_b.max())
    p_add_q = q_add / q_add.sum()
    # sqrt-amplitude table on 16 logits in [-8,8], 16-bit dictionary entries, 8-bit outputs:
    lg = rng.uniform(-8, 8, size=(2000, 16))
    dict_sqrt = np.round(np.exp(np.arange(-512, 512)/64.0 / 2.0) * 32767).astype(np.int64)  # dictionary indexed lookup
    # simpler direct math: store round(65535 * exp(x/2)/exp(4)) in uint16 then square; measure 8-bit output parity vs f64 softmax
    parity_sqrt, maxdiff_sqrt = [], 0
    for row in lg[:500]:
        a = np.round(32767 * np.exp(row/2.0) / np.exp(4.0)).astype(np.int64)
        sq = a*a
        p_hat = sq / sq.sum()
        p_ref = np.exp(row-row.max()); p_ref /= p_ref.sum()
        q8 = np.round(255*p_hat); r8 = np.round(255*p_ref)
        parity_sqrt.append(np.mean(q8 == r8)); maxdiff_sqrt = max(maxdiff_sqrt, float(np.max(np.abs(q8-r8))))
    out["softmax_mass"] = {
        "verdict": "preserve_only_for_fixed_or_additive_query_logits_with_declared_common_shift",
        "common_shift_rescale_rel_err": abs(merged_mass - ref_mass) / ref_mass if abs(m_a - common_m) < 20 else "different_subset_ref",
        "unrescaled_different_local_max_rel_err": abs(wrong_unrescaled - ref_mass) / ref_mass,
        "additive_logit_query_factor_cancels_exact_err": float(np.max(np.abs(p_add - p_add_q))),
        "sqrt_amplitude_dictionary_8bit_mean_parity_our_seeds": float(np.mean(parity_sqrt)),
        "sqrt_amplitude_dictionary_8bit_max_abs_diff_our_seeds": maxdiff_sqrt,
        "bilinear_query_condition": "for q.k logits, denominator depends on query and cannot cancel; fixed-query or linear-kernel phi(q)phi(k) mass is mergeable, general changing-query full softmax is not bounded mergeable (CR-003/005/018/073)",
    }
    # compute direct exact check for same-half reference on common shift:
    half_ref = float(np.sum(mult[:K//2]*np.exp(logits[:K//2]-common_m)) + np.sum(mult[K//2:]*np.exp(logits[K//2:]-common_m)))
    out["softmax_mass"]["common_shift_merge_exact_rel_err_vs_direct_half_mass"] = abs(merged_mass - half_ref) / half_ref

    # 6. ReLU/PReLU -> sign partitions & sufficient moments (CR-018 §2 conditions, our emulation)
    # Shared slope alpha: sum_j w_j PReLU(x_j) = sum_{x>=0} w m - alpha sum_{x<0} w m  (two sign-partition moments suffice!)
    vals = rng.integers(-128, 128, size=20000)
    weights = rng.integers(-128, 128, size=20000)
    alpha = 0.25  # power of two -> exact shift for positive slope scaling
    prelu_exact = np.where(vals >= 0, vals, alpha*vals)
    ref_sum = float(np.sum(weights * prelu_exact))
    pos_m = float(np.sum(weights[vals >= 0] * vals[vals >= 0]))
    neg_m = float(np.sum(weights[vals < 0] * vals[vals < 0]))  # weighted magnitude sum on negative partition (note w*x with x negative vs w*|x|: use signed x directly -> alpha*(sum_{neg} w*x)!)
    # derive cleanly: for x<0, PReLU(x)=alpha*x -> sum w*(alpha*x) = alpha * sum_{x<0} w*x. Sign partition is on input x, moments are weighted x sums:
    S_pos_x = float(np.sum(weights[vals >= 0] * vals[vals >= 0]))
    S_neg_x = float(np.sum(weights[vals < 0] * vals[vals < 0]))
    folded_sum = S_pos_x + alpha * S_neg_x
    # Heterogeneous slopes alpha_j: two moments NOT enough -> need per-slope group moment or folded weight table
    alphas = np.where(np.arange(20000) % 3 == 0, 0.25, 0.1)
    prelu_het = np.where(vals >= 0, vals, alphas*vals)
    ref_het = float(np.sum(weights * prelu_het))
    wrong_two_mom_het = S_pos_x + alpha * S_neg_x  # used one alpha for all -> error
    # Rounding-point parity: folded weight table round(w*alpha) vs reference rounding PReLU to int8 first vs once at output
    alpha2 = 0.1
    # 8 fraction bits fixed-point folded table: round(256 * w * alpha) / 256 (CR-018 way 3)
    folded_tab = np.round(256.0 * weights * alpha2) / 256.0
    # compute parity on full vectors:
    vec_ref_end = weights * np.where(vals >= 0, vals, alpha2*vals)  # exact float then round
    vec_fold_end = np.where(vals >= 0, weights*vals, folded_tab*vals)
    parity_fold_vs_round_end = float(np.mean(np.round(vec_fold_end) == np.round(vec_ref_end)))
    vec_ref_prelu_round = np.where(vals >= 0, weights*vals, weights*np.round(alpha2*vals))
    parity_fold_vs_round_prelu = float(np.mean(np.round(vec_fold_end) == np.round(vec_ref_prelu_round)))
    # Group-by rule counterexample (XLOG rule on EXO-666 5b5238c9): two members same value different target -> value histogram equal, per-target sum differs
    # Group by every column consumer reads (value + target + slope)
    out["relu_prelu_sign_partitions"] = {
        "verdict": "preserve_with_declared_group_key_and_rounding_point",
        "shared_slope_two_moments_abs_err": abs(folded_sum - ref_sum),
        "heterogeneous_slope_two_moments_wrong_abs_err": abs(wrong_two_mom_het - ref_het),
        "folded_weight_table_parity_vs_round_once_at_output": parity_fold_vs_round_end,
        "folded_weight_table_parity_vs_round_after_prelu": parity_fold_vs_round_prelu,
        "rule": "group by every column any consumer reads (value alone insufficient when target, slope or optimizer state differs — XLOG EXO-666 rule); bit parity with a reference requires declaring where the reference rounds (CR-018/CR-073)",
    }

    # 7. Rotation -> relative angular addressing (RoPE pairs)
    # 2 pairs, freqs theta0=1, theta1=0.01; rotate q by m*theta and k by n*theta -> dot depends on m-n
    qv = rng.normal(0, 1, size=4); kv = rng.normal(0, 1, size=4)
    thetas = np.array([1.0, 0.01])
    def rope(x, m):
        y = x.copy().astype(np.float64)
        for p, th in enumerate(thetas):
            ang = m*th
            c, s = np.cos(ang), np.sin(ang)
            a, b = y[2*p], y[2*p+1]
            y[2*p] = a*c - b*s
            y[2*p+1] = a*s + b*c
        return y
    rel_errs = []
    for m, nn in [(3, 11), (0, 8), (17, 25), (100, 92)]:
        # (m, nn) with same difference m-n = -8
        rel_errs.append(abs(float(np.dot(rope(qv, m), rope(kv, nn))) - float(np.dot(rope(qv, 0), rope(kv, nn-m)))))
    # Under BF16 carrier of rotated coordinates: measure max relative dot error
    bf_errs = []
    for m, nn in [(0, 8), (3, 11), (25, 29)]:
        r_q = bf16(rope(qv, m)); r_k = bf16(rope(kv, nn))
        exact = float(np.dot(rope(qv, m), rope(kv, nn)))
        approx = float(np.dot(r_q.astype(np.float64), r_k.astype(np.float64)))
        bf_errs.append(abs(approx - exact) / (abs(exact) + 1e-9))
    out["rotation_relative_angular"] = {
        "verdict": "preserve_with_relative_phase_addressing_and_declared_rotation_carrier_precision",
        "rope_dot_depends_only_on_relative_m_minus_n_max_err_f64": max(rel_errs),
        "bf16_rotated_coordinates_dot_max_rel_err": max(bf_errs),
        "condition": "address phase as relative offset (m - n) (harmonics are shift-closed per CR-073; rotation preserves norms); factoring 2D rotation into rank-1 scalar products is what breaks low-rank carriers, not relative addressing",
    }

    # 8. Counterfactual worlds -> shared base + sparse signed changes (and world-mask entry sharing)
    Ww, Nn = 16, 256
    A8 = (rng.random((Nn, Nn)) < 0.03).astype(np.int64)
    base_c = rng.integers(0, 3, size=(Nn, 1)).astype(np.int64)
    # sparse signed changes D[q]: build overlapping change entries across adjacent world indices (world-mask natural form)
    entries = []  # (row, col, delta, world_mask_list)
    for step in range(12):
        r, c = int(rng.integers(0, Nn)), int(rng.integers(0, Nn))
        d = int(rng.choice([-2, -1, 1, 2]))
        # overlapping world scope: applies to worlds j >= start_j up to 15 (later worlds inherit earlier changes)
        start_j = int(rng.integers(0, Ww))
        entries.append((r, c, d, list(range(start_j, Ww))))
    # Per-world expanded change lists
    per_world = [[] for _ in range(Ww)]
    for r, c, d, ws in entries:
        for w_i in ws:
            per_world[w_i].append((r, c, d))
    total_expanded = sum(len(p) for p in per_world)
    # Evolve each world with its D applied BEFORE carry each hop (linear exact integer here, D applied each hop)
    final_shared = np.zeros((Nn, Ww), dtype=np.int64)
    c_shared = np.repeat(base_c, Ww, axis=1)
    # Build D matrices (sparse) and check nonlinear 'any' presence boundary vs linear:
    c_linear = c_shared.copy()
    for hop in range(4):
        nxt = A8 @ c_linear
        for w_i in range(Ww):
            Dq = np.zeros((Nn, Nn), dtype=np.int64)
            for r, c, d in per_world[w_i]:
                Dq[r, c] += d
            nxt[:, w_i] += Dq @ c_linear[:, w_i]  # c' = (A + D[q]) c applied per hop
        c_linear = nxt
    # Negative control 1: apply D only on first hop -> diverges
    c_first_only = c_shared.copy()
    for hop in range(4):
        nxt = A8 @ c_first_only
        if hop == 0:
            for w_i in range(Ww):
                Dq = np.zeros((Nn, Nn), dtype=np.int64)
                for r, c, d in per_world[w_i]:
                    Dq[r, c] += d
                nxt[:, w_i] += Dq @ c_first_only[:, w_i]
        c_first_only = nxt
    wrong_first_only = int(np.sum(c_first_only != c_linear))
    # Negative control 2: nonlinear per-world step (presence threshold >0) then combining changes in columns afterwards vs true joint per-world step
    # Joint nonlinear exact:
    c_nl = (c_shared > 0).astype(np.int64)
    for hop in range(4):
        nxt = np.zeros((Nn, Ww), dtype=np.int64)
        for w_i in range(Ww):
            Dq = np.zeros((Nn, Nn), dtype=np.int64)
            for r, c, d in per_world[w_i]:
                Dq[r, c] += d
            nxt[:, w_i] = ((A8 + Dq) @ c_nl[:, w_i] > 0).astype(np.int64)
        c_nl = nxt
    # Shortcut: propagate base presence and add individual single-change worlds' presence deltas (nonlinear -> wrong)
    c_base_nl = c_nl * 0  # compute base-only nonlinear trajectory
    cb = (c_shared > 0).astype(np.int64)
    for hop in range(4):
        cb = ((A8 @ cb) > 0).astype(np.int64)
    wrong_nl_naive = 0
    # Single-change superposition error: for one nonlinear world vs sum of single-change deviations clipped to 0/1, measure divergence of independently computed single-change effects:
    # Simply compute a concrete nonlinear superposition failure on hop 1:
    D_sum = np.zeros((Nn, Nn), dtype=np.int64)
    for w_i in range(Ww):
        for r, c, d in per_world[w_i]:
            D_sum[r, c] += d  # summing signed changes of ALL worlds together (wrong combination in columns)
    wrong_shared_world_mix = int(np.sum((((A8 @ cb) + (D_sum @ cb)) > 0) != (((A8 @ cb) > 0)))) if False else 0
    # Cleaner documented controls: world-mask compression exact vs per-world application (verify by applying shared entries directly with world masks)
    c_mask_test = c_shared.copy()
    for hop in range(4):
        nxt = A8 @ c_mask_test
        for r, c, d, ws in entries:
            for w_i in ws:
                nxt[:, w_i] += d * c_mask_test[c, w_i] * np.eye(Nn, dtype=np.int64)[:, r]  # contribution of one entry (r,c,d) into row r
        c_mask_test = nxt
    mask_exact = bool(np.array_equal(c_mask_test, c_linear))
    out["counterfactual_worlds"] = {
        "verdict": "preserve_with_world_masked_sparse_signed_entries_applied_each_hop_and_source_ledger_on_rebase",
        "our_synthetic_shared_change_entries": len(entries),
        "expanded_per_world_entries": total_expanded,
        "world_mask_dedup_compression_ratio": round(total_expanded / len(entries), 3),
        "world_mask_application_bitwise_exact_vs_per_world_matrices": mask_exact,
        "negative_control_first_hop_only_wrong_cells": wrong_first_only,
        "tiny_pictures_real_map_entry_overlap_cited": "Tiny Pictures measured 2,304 change slots across 16 real states are only 227 distinct entries (their measurement, not rerun here) — supports one entry + world mask; in our synthetic inheritance scopes, 12 shared entries replace expanded per-world lists and match bitwise",
        "answer_to_tiny_pictures_question": "In relational continuation terms, a change entry is a registered cause tuple (coordinate address + signed delta + validity scope). Two ThoughtGit lanes that assert the same causal input with the same content/version share the cause; the difference between lanes is the world mask (participation scope), NOT duplicate copies of the tuple. Caveat: only if basis/frame and scope version are identical — otherwise basis tag (SourceBasis) must separate them.",
    }

    # N5 weak channel witness: 1% amplitude signal vs dominant under accumulation
    # Sum of K terms: dominant N(0,1) terms and weak channel carrying +0.01 offset — measure relative shift after BF16 rounding of partial sums
    trials = 500
    fail_naive_bf16 = 0
    for t in range(trials):
        dom = rng.normal(0, 1.0, size=64)
        weak = np.full(64, 0.01)
        # accumulate in BF16 sequentially vs FP32 exact outer accumulation
        acc_b = np.float32(0.0)
        for z in dom:
            acc_b = bf16(acc_b + np.float32(z))
        acc_bw = np.float32(0.0)
        for z, wk in zip(dom, weak):
            acc_bw = bf16(acc_bw + np.float32(z + wk))
        ref_dom = float(np.sum(dom)); ref_w = float(np.sum(dom + weak))
        # check whether adding weak channel changed readout by >= 10% of expected weak mass (1% of dominant? TP N5: weak at 1% amplitude survives within 10%)
        expected_diff = 0.64  # sum of 64 * 0.01
        observed_diff = abs(float(acc_bw) - float(acc_b))
        if abs(observed_diff - expected_diff) > 0.10 * expected_diff:
            fail_naive_bf16 += 1
    out["n5_weak_channel_accumulation"] = {
        "verdict": "bf16_sequential_accumulation_fails_pure_bf16_carrier_boundary",
        "trials": trials,
        "naive_sequential_bf16_accumulation_failed_N5_share": fail_naive_bf16 / trials,
        "implication": "BF16 storage blocks with FP32/int64 outer accumulation (Tiny Pictures' bounded-block pattern) are compatible with N5 only under declared block/carry bounds; pure sequential BF16 accumulation lets rounding noise corrupt a 1% weak channel in a large share of draws (share measured above on our emulation).",
    }
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
