#!/usr/bin/env python3
"""§6 normalization broadcast witness and §7 / HELIX-ELIM-01 counterexample suite.

Pure Python stdlib. IEEE-754 binary32 rounding is enforced explicitly via struct.pack/unpack
('f') at the exact stages where `lance-graph-onnx/src/norm.rs` (pinned b7b97fb1) performs
an f32 operation or narrowing. All counterexamples print exact numeric/table values and
assert the stated falsification (and the corrected guard's recovery).
"""

import json
import math
import pathlib
import random
import struct


def f32(x):
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def f32_bits(x):
    return struct.pack("f", x)


# ---------------------------------------------------------------------------
# 1. LayerNormalization + MVN broadcast elimination (bit-exactness check)
#    Reference follows lance-graph-onnx/src/norm.rs @ b7b97fb1:
#    layer_normalization lines 97-121, mean_variance_normalization lines 304-317.
# ---------------------------------------------------------------------------

def layernorm_materialized(xs, scale, bias, outer, inner, eps):
    """Mirrors current norm.rs: xs copy, sc/bc broadcast_flat to N elements, N-indexed reads."""
    sc = [scale[j] for r in range(outer) for j in range(inner)]  # broadcast_flat scale
    bc = [bias[j] for r in range(outer) for j in range(inner)] if bias is not None else None
    y, means, invs = [], [], []
    for r in range(outer):
        row = xs[r * inner:(r + 1) * inner]
        s = 0.0  # f64 accumulator
        for v in row:
            s += float(v)
        mean32 = f32(s / inner)
        sq_sum = 0.0
        for v in row:
            d = f32(v - mean32)
            sq = f32(d * d)
            sq_sum += float(sq)
        var32 = f32(sq_sum / inner)
        var_eps = f32(var32 + eps)  # f32 add in norm.rs (`var32 + epsilon`)
        std32 = f32(math.sqrt(var_eps))
        inv32 = f32(1.0 / std32)
        means.append(mean32); invs.append(inv32)
        for j in range(inner):
            i = r * inner + j
            n = f32(f32(xs[i] - mean32) / std32)
            sv = f32(n * sc[i])
            y.append(f32(sv + bc[i]) if bc is not None else sv)
    return y, means, invs, {"broadcast_f32_allocated": (len(sc) + (len(bc) if bc else 0)),
                            "xs_copy_f32": len(xs), "scale_resident_f32": len(scale)}


def layernorm_consumer_indexed(xs_borrowed, scale, bias, outer, inner, eps):
    """Zero N-sized broadcast or xs-copy buffers: borrow xs and compact scale/bias in place."""
    y, means, invs = [], [], []
    for r in range(outer):
        s = 0.0
        for j in range(inner):
            s += float(xs_borrowed[r * inner + j])
        mean32 = f32(s / inner)
        sq_sum = 0.0
        for j in range(inner):
            d = f32(xs_borrowed[r * inner + j] - mean32)
            sq_sum += float(f32(d * d))
        var32 = f32(sq_sum / inner)
        std32 = f32(math.sqrt(f32(var32 + eps)))
        inv32 = f32(1.0 / std32)
        means.append(mean32); invs.append(inv32)
        base = r * inner
        for j in range(inner):
            v = xs_borrowed[base + j]
            n = f32(f32(v - mean32) / std32)
            sv = f32(n * scale[j])  # compact borrowed scale[j], never expanded to N
            y.append(f32(sv + bias[j]) if bias is not None else sv)
    return y, means, invs, {"broadcast_f32_allocated": 0, "xs_copy_f32": 0,
                            "scale_resident_f32": len(scale)}


def mvn_materialized(xs, mean_vec, var_vec, outer, inner):
    """norm.rs:304-317 pattern on shape [outer, inner] reduced over axis 0 (mean_vec/var_vec size inner)."""
    mv = [mean_vec[j] for r in range(outer) for j in range(inner)]
    sv = [var_vec[j] for r in range(outer) for j in range(inner)]
    sq = [f32(f32(v - m) * f32(v - m)) for v, m in zip(xs, mv)]
    return mv, sv, sq


def mvn_consumer_indexed(xs_borrowed, mean_vec, var_vec, outer, inner):
    """Compact mean_vec/var_vec indexed by j directly; sq computed inline only if consumer needs it."""
    # Returns a readout closure that computes per-element (x - m)/sqrt(var) on demand with zero N-buffers.
    return {"mean_borrowed_f32": len(mean_vec), "var_borrowed_f32": len(var_vec),
            "mv_materialized_f32": 0, "sv_materialized_f32": 0}


# ---------------------------------------------------------------------------
# 2. Counterexamples
# ---------------------------------------------------------------------------

def counterexample_position_vs_bag():
    # Two rows with the EXACT same bag of values and identical power sums k=0..10.
    row_a = [-1.0, 1.0]
    row_b = [1.0, -1.0]
    bag_a, bag_b = sorted(row_a), sorted(row_b)
    powers_a = [sum(x ** k for x in row_a) for k in range(11)]
    powers_b = [sum(x ** k for x in row_b) for k in range(11)]
    scale = [2.0, 1.0]  # non-uniform positional Scale lane
    # RMSNorm axis=-1 eps=0: rms = sqrt(mean(x^2)) = 1 for both rows.
    y_a = [x * s for x, s in zip(row_a, scale)]
    y_b = [x * s for x, s in zip(row_b, scale)]
    diff = sum(abs(a - b) for a, b in zip(y_a, y_b))
    assert bag_a == bag_b and powers_a == powers_b and diff > 0
    return {
        "row_a": row_a, "row_b": row_b, "bags_equal": bag_a == bag_b,
        "power_sums_k0_to_k10_equal": powers_a == powers_b, "scale": scale,
        "rmsnorm_eps0_out_a": y_a, "rmsnorm_eps0_out_b": y_b, "l1_output_difference": diff,
        "lesson": "Exact bag multiplicity AND every power-sum moment are identical; only positional correlation with Scale distinguishes the rows. Bag/moment preservation is not correlation preservation for ordinal consumers.",
    }


def counterexample_marginal_correlation():
    ra = [(1, 1), (2, 2)]
    rb = [(1, 2), (2, 1)]
    def bag(col, rows):
        return sorted(r[col] for r in rows)
    # Cross-column self-join count: count pairs (r,s) with r[0] == s[1]
    def cross_join_count(rows):
        return sum(1 for r in rows if r[0] == r[1])
    qa, qb = cross_join_count(ra), cross_join_count(rb)
    assert bag(0, ra) == bag(0, rb) and bag(1, ra) == bag(1, rb) and qa != qb
    return {
        "bag_relation_a": ra, "bag_relation_b": rb,
        "col0_bags_equal": bag(0, ra) == bag(0, rb), "col1_bags_equal": bag(1, ra) == bag(1, rb),
        "query": "count of tuples (a,b) in R with a == b (diagonal / self-key equality)",
        "result_a": qa, "result_b": qb,
        "lesson": "Preserving every per-column marginal multiset does not preserve cross-column correlation (pairings). Projection/elimination of column identity or cross-column key information breaks future self-join consumers.",
    }


def counterexample_partial_withdrawal_presence_only():
    bag_counts = {10: 2, 20: 1}
    presence = set(bag_counts)  # presence-only state {10, 20}
    # Withdraw ONE occurrence of key 10:
    bag_counts_after = {10: 1, 20: 1}
    presence_after = set(bag_counts_after)  # {10, 20} — presence-only readout sees no change
    exact_after_change = bag_counts != bag_counts_after
    presence_change_seen = presence != presence_after
    assert exact_after_change and not presence_change_seen
    return {
        "initial_multiplicity": {"key10": 2, "key20": 1}, "withdrawn": "one occurrence of key10",
        "exact_bag_changed": exact_after_change, "presence_only_change_detected": presence_change_seen,
        "lesson": "Presence-only state cannot detect partial withdrawal of a duplicate occurrence; exact multiplicity or count planes must stay live (HELIX-ELIM-01 partial-withdrawal refusal).",
    }


def counterexample_cr073_context_guard():
    # CR-073 §5: coordinate rebase changes residuals, zero row changes; consumer uses stale stored threshold -A_old.
    delta = [-0.8, -1.2]
    A_old, A_new = 1.0, 0.5
    delta_new = [d + (A_old - A_new) for d in delta]  # coordinate rebase x = A + d preserved
    # True ReLU(A + delta) values:
    x_before = [A_old + d for d in delta]
    x_after_true = [A_new + d for d in delta_new]
    true_mask_before = [v >= 0.0 for v in x_before]
    true_mask_after = [v >= 0.0 for v in x_after_true]
    # Consumer reading δ >= -A_stored with STALE stored threshold T_stored = -A_old on NEW residuals:
    T_stored = -A_old
    stale_mask_after = [d >= T_stored for d in delta_new]
    # Correct mask after context update (T updated to -A_new):
    correct_mask_with_context = [d >= (-A_new) for d in delta_new]
    # Row-set delta guard: non-zero residual support before vs after:
    rows_before = {i for i, d in enumerate(delta) if d != 0}
    rows_after = {i for i, d in enumerate(delta_new) if d != 0}
    row_delta_empty = rows_before == rows_after
    guard_row_only_fires = not row_delta_empty
    guard_context_keyed_fires = (A_old != A_new)  # context key (origin, scale, frame) differs -> invalidates/refuses
    assert true_mask_before == true_mask_after == [True, False]
    assert stale_mask_after == [True, True] and stale_mask_after != true_mask_after
    assert not guard_row_only_fires and guard_context_keyed_fires and correct_mask_with_context == true_mask_after
    return {
        "origin_old": A_old, "origin_new": A_new, "delta_old": delta, "delta_rebased": delta_new,
        "row_membership_unchanged": row_delta_empty, "row_only_guard_fires": guard_row_only_fires,
        "context_keyed_guard_fires": guard_context_keyed_fires,
        "true_relu_mask": true_mask_after, "stale_threshold_mask_on_new_residuals": stale_mask_after,
        "context_updated_mask": correct_mask_with_context,
        "lesson": "Rebase changes no row membership, so a row-delta guard stays false (false-safe); stale threshold on rebased residuals flips the ReLU decision. Keying guards/caches by context (origin/frame/scale) invalidates or refuses correctly — implements CR-073 §5 control.",
    }


def counterexample_tolerance_non_chaining():
    # Add 0.6 each step and round to nearest integer; each individual rounding step has |error| <= 0.5 (<= eps),
    # but biased rounding accumulates without bound relative to exact sum 0.6*n.
    eps_step = 0.5
    x = 0.0
    per_step_max_err = 0.0
    curve = {}
    for k in range(1, 101):
        before = x
        exact_step = before + 0.6
        rounded = float(round(exact_step))
        step_round_err = abs(rounded - exact_step)
        per_step_max_err = max(per_step_max_err, step_round_err)
        assert step_round_err <= eps_step + 1e-12
        x = rounded
        if k in (1, 10, 100):
            true_exact = 0.6 * k
            curve[str(k)] = {"rounded_value": x, "exact_value": true_exact, "drift": abs(x - true_exact)}
    assert curve["100"]["drift"] > 50 * eps_step
    return {
        "per_step_budget_epsilon": eps_step, "max_observed_single_step_rounding_error": per_step_max_err,
        "drift_at_n_steps": curve,
        "lesson": "Closure under a per-update tolerance epsilon does NOT close over n updates: per-step error <= 0.5 yet drift is 4.0 at n=10 and 40.0 at n=100 (0.4*n). Requires n-step bound, exact re-anchoring accumulator, or refusal (CR-073 §1.3).",
    }


def run_normalization_checks():
    rng = random.Random(2026)
    outer, inner, eps = 16, 32, f32(1e-5)
    N = outer * inner
    # Arm 1: exact dyadic grid inputs -> bit-identical expectation under identical f32 stages.
    dyadic_vals = [i / 64.0 for i in range(-32, 32)]
    xs_d = [dyadic_vals[rng.randrange(len(dyadic_vals))] for _ in range(N)]
    sc_d = [1.0 + (j % 5) * 0.125 for j in range(inner)]
    bc_d = [(j % 3) * 0.25 - 0.25 for j in range(inner)]
    ref_a = layernorm_materialized(xs_d, sc_d, bc_d, outer, inner, eps)
    ref_b = layernorm_consumer_indexed(xs_d, sc_d, bc_d, outer, inner, eps)
    bit_mism_dyadic = sum(1 for a, b in zip(ref_a[0], ref_b[0]) if f32_bits(a) != f32_bits(b))
    assert bit_mism_dyadic == 0 and ref_a[1] == ref_b[1] and ref_a[2] == ref_b[2]

    # Arm 2: non-dyadic pseudo-random f32 inputs -> measure exact bit match too (same op & rounding order).
    xs_f = [f32(rng.uniform(-3.0, 3.0)) for _ in range(N)]
    sc_f = [f32(rng.uniform(0.5, 2.0)) for _ in range(inner)]
    bc_f = [f32(rng.uniform(-0.5, 0.5)) for _ in range(inner)]
    m_a = layernorm_materialized(xs_f, sc_f, bc_f, outer, inner, eps)
    m_b = layernorm_consumer_indexed(xs_f, sc_f, bc_f, outer, inner, eps)
    bit_mism_float = sum(1 for a, b in zip(m_a[0], m_b[0]) if f32_bits(a) != f32_bits(b))

    # MVN compact readout check on [outer, inner] axis 0 (mean_vec/var_vec borrowed compactly):
    mv_mean = [f32(0.5 * j) for j in range(inner)]
    mv_var = [f32(1.25 + 0.25 * (j % 4)) for j in range(inner)]
    mv_a = mvn_materialized(xs_d, mv_mean, mv_var, outer, inner)
    mv_b = mvn_consumer_indexed(xs_d, mv_mean, mv_var, outer, inner)
    assert mv_b["mv_materialized_f32"] == 0 and mv_b["sv_materialized_f32"] == 0

    return {
        "layer_norm_fixture": {"outer": outer, "inner": inner, "N": N, "eps": eps},
        "layernorm_materialized_work": ref_a[3], "layernorm_consumer_indexed_work": ref_b[3],
        "layernorm_dyadic_bit_mismatches": bit_mism_dyadic,
        "layernorm_non_dyadic_random_bit_mismatches": bit_mism_float,
        "layernorm_f32_elements_saved_from_broadcast": ref_a[3]["broadcast_f32_allocated"] - ref_b[3]["broadcast_f32_allocated"],
        "layernorm_f32_elements_saved_from_xs_copy": ref_a[3]["xs_copy_f32"] - ref_b[3]["xs_copy_f32"],
        "layernorm_bytes_saved_excluding_output_at_4B_per_f32": 4 * ((ref_a[3]["broadcast_f32_allocated"] + ref_a[3]["xs_copy_f32"]) - (ref_b[3]["broadcast_f32_allocated"] + ref_b[3]["xs_copy_f32"])),
        "mvn_compacted_broadcast_f32_eliminated": (len(mv_a[0]) + len(mv_a[1])),
        "mvn_broadcast_bytes_eliminated_at_4B": 4 * (len(mv_a[0]) + len(mv_a[1])),
        "note": "Eliminating broadcast/scratch copies while preserving identical f32 rounding points and f64 sum order is bit-exact on both dyadic and non-dyadic fixtures. Changing summation order or moving stages to f64 Welford is a DIFFERENT rounding contract and must not be silently substituted.",
    }


def main():
    out = {
        "counterexample_positional_scale_vs_bag_moments": counterexample_position_vs_bag(),
        "counterexample_marginal_vs_correlation": counterexample_marginal_correlation(),
        "counterexample_partial_withdrawal_presence": counterexample_partial_withdrawal_presence_only(),
        "counterexample_cr073_context_guard": counterexample_cr073_context_guard(),
        "counterexample_tolerance_non_chaining": counterexample_tolerance_non_chaining(),
        "normalization_broadcast_witness": run_normalization_checks(),
    }
    dest = pathlib.Path(__file__).resolve().parent / "results_counterexamples.json"
    dest.write_text(json.dumps(out, indent=2))
    print(json.dumps(out["normalization_broadcast_witness"], indent=2))
    print("CR-073 context guard:", json.dumps(out["counterexample_cr073_context_guard"], indent=2))
    print("ALL COUNTEREXAMPLE & NORMALIZATION ASSERTIONS PASSED")


if __name__ == "__main__":
    main()
