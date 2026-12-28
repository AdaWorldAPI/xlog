"""Gain-aware numerical admission and trusted re-anchoring witnesses (A2).

Homogeneous constant gain L >= 0 (use |gain| for signed linear maps) and local
step error eps(t), initial error E(0):
    E(n) <= L^n * E(0) + eps * sum_{i=0}^{n-1} L^i
General nonuniform recurrence:
    E(t+1) <= L(t) * E(t) + eps(t),  E(0) given.
Re-anchor rule: a re-anchor only restores the error budget if it resets the
state to an independent trusted reference (whose residual error is a stated
reference noise floor e_ref, not accumulated E(t)). Re-encoding an already
degraded state cannot remove its accumulated drift.
"""
import json
from fractions import Fraction


def envelope_constant(L, eps, n, e0=0.0):
    L = float(L)
    if n == 0:
        return float(e0)
    if L == 1.0:
        return float(e0) + n * float(eps)
    return (L ** n) * float(e0) + float(eps) * (L ** n - 1.0) / (L - 1.0)


def envelope_series(gains, epsilons, e0=0.0):
    """Exact worst-case envelope for E(t+1) <= L_t * E(t) + eps_t (lists)."""
    e = float(e0)
    trace = [e]
    for L, eps in zip(gains, epsilons):
        assert L >= 0 and eps >= 0
        e = L * e + eps
        trace.append(e)
    return e, trace


def _safe_envelope(L, eps, n, e0):
    try:
        return envelope_constant(L, eps, n, e0)
    except OverflowError:
        return float("inf")


def max_chain_for_budget(L, eps, eps_total, e0=0.0):
    """Largest integer n >= 0 with envelope_constant(L, eps, n, e0) <= eps_total.
    Returns 10**9 sentinel for non-growing envelopes (unbounded chain within budget),
    -1 if even initial error exceeds budget. Handles zero-error amplification
    (eps == 0, e0 == 0 with L > 1) without ever evaluating L ** n.
    """
    if e0 == 0 and eps == 0:
        return 10**9  # exact zero envelope stays zero for every gain L and every n
    if _safe_envelope(L, eps, 0, e0) > eps_total:
        return -1  # even initial anchor error exceeds budget -> refuse
    if eps == 0 and L <= 1.0:
        return 10**9  # non-growing envelope from an initial error already within budget
    lo, hi = 0, 1
    while hi < 10**7 and _safe_envelope(L, eps, hi, e0) <= eps_total:
        lo, hi = hi, min(hi * 2, 10**7)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _safe_envelope(L, eps, mid, e0) <= eps_total:
            lo = mid
        else:
            hi = mid - 1
    return lo


def anchor_spacing(gains_period, eps, eps_total, e_ref):
    """Max safe steps between trusted re-anchors repeating a periodic gain pattern.
    Uses exact nonuniform recurrence inside each interval, starting from e_ref
    at each anchor. Returns -1 if even one step from e_ref breaks budget.
    """
    e = float(e_ref)
    if e > eps_total:
        return -1
    best = 0
    period = list(gains_period)
    for t in range(100000):
        L = period[t % len(period)]
        e_next = L * e + eps
        if e_next > eps_total:
            break
        e = e_next
        best = t + 1
    return best


def simulate_iterative_map(L, eps_quant, steps, anchor_interval, e_ref, reanchor_mode, seed=11):
    """Deterministic scalar linear recurrence y_{t+1} = L*y_t + d_t with small
    true perturbations d_t; degraded state rounds each step to grid eps_quant.
    Tracks true reference (unrounded propagation of same perturbations) and
    carrier state. At anchor steps:
      - "trusted": reset carrier state to independent trusted reference y_ref(t)
        (residual anchor error = |e_ref_noise|, here 0.0 plus fixed e_ref floor).
      - "reencode_degraded": re-encode/requantize the degraded carrier state
        itself at higher precision (rounds off at new grid eps_quant/16, but
        keeps accumulated drift instead of restoring reference!).
    Returns max error against reference after burn-in of first interval.
    """
    # Deterministic perturbation sequence
    state_rng = seed * 2654435761 % (2**32)
    def perturb():
        nonlocal state_rng
        state_rng = (1664525 * state_rng + 1013904223) % (2**32)
        return ((state_rng / 2**32) - 0.5) * 0.2  # small bounded perturbations
    ys = [1.0]  # trusted reference trajectory
    x = ys[0]
    grid = eps_quant
    errs = []
    fake_anchor_times = []
    true_anchor_times = []
    for t in range(1, steps + 1):
        d = perturb()
        ref_next = L * ys[-1] + d
        ys.append(ref_next)
        x = L * x + d
        # carrier quantizes each step to grid (models narrow step carrier)
        x = round(x / grid) * grid
        if anchor_interval and t % anchor_interval == 0:
            if reanchor_mode == "trusted":
                x = ys[t] + e_ref  # independent trusted reference value, error = e_ref
                true_anchor_times.append(t)
            elif reanchor_mode == "reencode_degraded":
                x = round(x / (grid / 16)) * (grid / 16)  # re-encode degraded state at finer grid
                fake_anchor_times.append(t)
        errs.append(abs(x - ys[t]))
    post_first_interval = errs[anchor_interval:] if anchor_interval else errs
    out_d = {
        "_error_trace": errs,
        "max_abs_error_after_first_anchor": max(post_first_interval) if post_first_interval else max(errs),
        "max_abs_error_overall": max(errs),
        "true_anchor_count": len(true_anchor_times),
        "fake_reencode_count": len(fake_anchor_times),
        "final_abs_error": errs[-1],
    }
    return {**out_d}


def run():
    out = {}
    # Homogeneous cases: L=0, L=1, contraction 0.5, amplification 1.1
    hom = {}
    for label, L, eps, e0 in (
        ("L0_decay_to_zero_gain", 0.0, 0.25, 0.9),
        ("L1_unit_gain", 1.0, 0.25, 0.5),
        ("contraction_L0.5", 0.5, 0.1, 1.0),
        ("amplification_L1.1", 1.1, 0.4, 0.0),
    ):
        n = 10
        closed = envelope_constant(L, eps, n, e0)
        _, tr = envelope_series([L] * n, [eps] * n, e0)
        assert abs(closed - tr[-1]) < 1e-9, (label, closed, tr[-1])
        hom[label] = {"L": L, "eps": eps, "e0": e0, "n": n, "envelope": closed}
    out["homogeneous_cases"] = hom

    # CR-074 counterexample: L=1.1, eps=0.4, E(0)=0, budget 2.0
    # Exact rational arithmetic avoids binary float 2.0//0.4 == 4 trap
    Lr, er, br = Fraction(11, 10), Fraction(2, 5), Fraction(2, 1)
    naive_linear_bound = br // er  # exact Fraction floor = 5
    def env_frac(nn):
        return er * sum((Lr ** i for i in range(nn)), Fraction(0))
    e5_frac = env_frac(5)
    e4_frac = env_frac(4)
    assert naive_linear_bound == 5 and e5_frac > br and e4_frac <= br
    naive_floor = int(naive_linear_bound)
    exact_n = max_chain_for_budget(1.1, 0.4, 2.0, 0.0)
    zero_err_amp_chain = max_chain_for_budget(2.0, 0.0, 1.0, 0.0)
    assert zero_err_amp_chain == 10**9
    assert max_chain_for_budget(2.0, 0.0, 1.0, 0.5) == 1  # E(0)=0.5, E(1)=1.0, E(2)=2.0
    e_at_5 = float(e5_frac)
    e_at_exact = float(e4_frac)
    assert exact_n == 4 and e_at_5 > 2.0 and e_at_exact <= 2.0
    # Initial error reduces budget
    n_with_e0 = max_chain_for_budget(1.1, 0.4, 2.0, 1.2)
    assert n_with_e0 < exact_n
    out["cr074_gain_counterexample"] = {
        "naive_floor_steps": naive_floor, "naive_envelope_at_n5": e_at_5, "exact_rational_envelope_at_n5_numerator_denominator": [str(e5_frac.numerator), str(e5_frac.denominator)], "note_on_float_floor": "exact rational 2/0.4 floor = 5; binary float 2.0//0.4 evaluates to 4 due to rounding",
        "budget": 2.0, "exact_max_safe_steps_e0_0": exact_n, "zero_error_amplification_max_chain_sentinel": zero_err_amp_chain, "envelope_at_exact_n": e_at_exact,
        "e0_1.2_max_safe_steps": n_with_e0,
    }

    # Nonuniform gains: order of gains changes error envelope (amplification after error injection vs before)
    seq_a = ([0.5, 0.5] + [2.0, 2.0] + [0.8] * 3)  # contract first then amplify? local eps injected at each step
    seq_b = ([2.0, 2.0] + [0.5, 0.5] + [0.8] * 3)
    eps_seq = [0.1] * len(seq_a)
    end_a, tr_a = envelope_series(seq_a, eps_seq, 0.0)
    end_b, tr_b = envelope_series(seq_b, eps_seq, 0.0)
    # Stronger order witness: eps injected in step 0 only vs uniform: early eps is multiplied by all subsequent L_t
    # For same multiset of gains, order matters when eps_t nonuniform too:
    g1, e1 = [2.0, 0.25], [0.1, 0.4]  # big gain BEFORE big eps -> smaller final than big eps BEFORE big gain
    g2, e2 = [0.25, 2.0], [0.4, 0.1]
    # Explicit canonical order witness with same gains and same eps multiset:
    g_a, eps_a = [2.0, 1.0, 0.5], [0.0, 0.4, 0.0]
    g_b, eps_b = [0.5, 1.0, 2.0], [0.0, 0.4, 0.0]
    ea, _ = envelope_series(g_a, eps_a, 0.0)
    eb, _ = envelope_series(g_b, eps_b, 0.0)
    # Also gains nonuniform affecting initial error differently:
    g_c, eps_c = [2.0, 0.25], [0.05, 0.05]
    g_d, eps_d = [0.25, 2.0], [0.05, 0.05]
    ec, _ = envelope_series(g_c, eps_c, 0.5)
    ed, _ = envelope_series(g_d, eps_d, 0.5)
    assert ea != eb and ec != ed
    out["nonuniform_gain_order_witness"] = {
        "same_eps_multiset_different_order": {"trace_A_eps_after_gain2": ea, "trace_B_eps_after_gain0.5": eb},
        "same_eps_constant_different_gain_order_e0_0.5": {"gains_[2,0.25]_final_E": ec, "gains_[0.25,2]_final_E": ed},
        "lesson": "E(t+1) <= L(t)E(t) + eps(t) must be evaluated in chronological order; only sorted/geometric shortcuts assume constant L",
    }

    # Re-anchor witnesses: true reference reset vs re-encoding degraded state
    # L=1.05 amplifying drift; anchor every 8 steps with per-step quant error 0.05
    no_anchor = simulate_iterative_map(1.05, 0.05, 80, 0, 0.0, "none")
    fake = simulate_iterative_map(1.05, 0.05, 80, 8, 0.0, "reencode_degraded")
    true_a = simulate_iterative_map(1.05, 0.05, 80, 8, 0.0, "trusted")
    fake_traj = fake.pop("_error_trace")
    none_traj = no_anchor.pop("_error_trace")
    true_traj = true_a.pop("_error_trace")
    traj_identical = (fake_traj == none_traj)
    assert traj_identical, "re-encoding already grid-aligned degraded state should leave error trajectory unchanged"
    fake["error_trajectory_identical_to_no_reanchor"] = traj_identical
    true_a["final_error_zero_after_trusted_anchor"] = (true_traj[-1] == 0.0)
    assert fake["max_abs_error_after_first_anchor"] > 3.0 * true_a["max_abs_error_after_first_anchor"]
    # Verify analytical anchor spacing matches simulated envelope
    sp = anchor_spacing([1.05], eps=0.05, eps_total=0.6, e_ref=0.02)
    assert envelope_series([1.05]*sp, [0.05]*sp, 0.02)[0] <= 0.6
    if envelope_series([1.05]*(sp+1), [0.05]*(sp+1), 0.02)[0] > 0.6:
        tighter = True
    else:
        tighter = False
    out["reanchor_witnesses"] = {
        "no_reanchor": no_anchor,
        "fake_reencode_degraded_state": fake,
        "true_trusted_reference_reanchor": true_a,
        "analytical_anchor_spacing_eps_total_0.6": sp,
        "analytical_plus_one_exceeds_budget_verified": tighter,
        "conclusion": "re-encoding a degraded state at finer precision only reduces quantization grain; accumulated dynamical drift survives. Only restoring an independent trusted reference resets error toward the reference noise floor.",
    }
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
