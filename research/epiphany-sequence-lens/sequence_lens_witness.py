#!/usr/bin/env python3
"""State-only sequence_lens continuation witness against LSTM reference semantics.

Findings grounded in primary sources (pins recorded in output JSON):
- lance-graph main f7ee3858 `crates/lance-graph-onnx/src/recurrent.rs`:
  `RecurrentDemand` (lines 127-140) has `sequence`, `final_hidden`, `final_cell` only;
  `lstm_f32_demand` (lines 746-761) and `lstm_exec` have NO `sequence_lens` parameter.
  Step loop lines 626-672: gate slots i=0, o=1, f=2, c=3; peephole rows Pi=0, Po=1, Pf=2;
  reverse traversal `t = s - 1 - si` (line 627); `f64` pre-activations narrowed to `f32`.
- ONNX Python reference `onnx/reference/ops/op_lstm.py` (`CommonLSTM._run`,
  parameter `sequence_lens=None,  # noqa: ARG002`, lines 156-216): IGNORES sequence_lens.
  We execute the upstream class (when /tmp/op_lstm.py present) and assert it returns
  bitwise-identical outputs for wildly different sequence_lens values.
- Tract `onnx/src/ops/rec/common.rs` @ 0ccc7125: type inference (lines 415-418) checks only
  rank 1 and shape[0]==batch_size; expansion (lines 85-97) bails with:
  `Non constant seq_len is not supported`, `Non uniform seq_len is not supported`,
  `seq_len only supported for trivial noop case` (scalar != batch seq_length dim).

Therefore non-trivial sequence_lens has NO single executable upstream reference today.
We model explicit candidate conventions, prove which ones diverge, verify where a
state-only per-batch activity-mask continuation matches a full-run reference bitwise,
and measure skipped arithmetic (row steps and MAC-equivalents).
"""
from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
import numpy as np

SIG = lambda x: (1.0 / (1.0 + np.exp(-x))).astype(np.float32)
TANH = np.tanh


class Refusal(Exception):
    def __init__(self, code, detail):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def validate_sequence_lens(sequence_lens, T, B):
    if sequence_lens is None:
        return [T] * B
    if not isinstance(sequence_lens, (list, tuple)):
        raise Refusal("SequenceLensShape", "expected rank-1 int32 tensor of length B")
    if len(sequence_lens) != B:
        raise Refusal("SequenceLensShape", f"len={len(sequence_lens)} != batch={B}")
    out = []
    for v in sequence_lens:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise Refusal("SequenceLensType", f"expected int32 lengths, got {type(v).__name__} {v!r}")
        v = int(v)
        if v < 0:
            raise Refusal("SequenceLensNegative", f"length {v} < 0")
        if v > T:
            raise Refusal("SequenceLensOutOfRange", f"length {v} > seq_length {T}")
        out.append(v)
    return out


def step_lstm(x, h, c, w, r, b, p):
    """One float32 LSTM step with gate order i,o,f,c, ONNX bias layout (Wb then Rb),
    peephole rows (Pi, Po, Pf). Uses float32 numpy dot like op_lstm.py."""
    K, H = w.shape[1], w.shape[0] // 4
    gates = (x @ w.T) + (h @ r.T) + (b[: 4 * H] + b[4 * H :])
    i, o, f, cc = np.split(gates, 4, -1)
    if p is not None:
        p_i, p_o, p_f = p[:H], p[H : 2 * H], p[2 * H :]
    else:
        p_i = p_o = p_f = np.zeros(H, dtype=np.float32)
    i = SIG(i + p_i * c)
    f = SIG(f + p_f * c)
    cc = TANH(cc)
    c_new = (f * c + i * cc).astype(np.float32)
    o = SIG(o + p_o * c_new)
    h_new = (o * TANH(c_new)).astype(np.float32)
    return h_new, c_new


def prep_params(X, W, R, Bias, P, h0, c0):
    S, Bs, K = X.shape
    nd = W.shape[0]
    H = W.shape[1] // 4
    if Bias is None:
        Bias = np.zeros((nd, 8 * H), dtype=np.float32)
    if P is None:
        P = np.zeros((nd, 3 * H), dtype=np.float32)
    if h0 is None:
        h0 = np.zeros((nd, Bs, H), dtype=np.float32)
    if c0 is None:
        c0 = np.zeros((nd, Bs, H), dtype=np.float32)
    return S, Bs, K, H, nd, Bias, P, h0, c0


class SlotAccessError(Exception):
    pass


class OmittedSlot:
    def __init__(self, name):
        self.name = name
    def _trap(self, *a, **k):
        raise SlotAccessError(f"omitted logical output slot touched: {self.name}")
    __setitem__ = _trap
    __getitem__ = _trap


def run_full(X, W, R, Bias, P, h0, c0, direction, demand=(True, True, True)):
    """Full reference: no sequence_lens, every batch row computed every timestep.
    demand = (need_sequence, need_final_hidden, need_final_cell)."""
    S, Bs, K, H, nd, Bias, P, h0, c0 = prep_params(X, W, R, Bias, P, h0, c0)
    dirs = []
    if direction == "forward":
        dirs = [(0, False, 0)]
    elif direction == "reverse":
        dirs = [(0, True, 0)]
    elif direction == "bidirectional":
        dirs = [(0, False, 0), (1, True, 1)]
    else:
        raise Refusal("Direction", direction)
    y = np.zeros((S, nd, Bs, H), dtype=np.float32) if demand[0] else None
    yh = np.zeros((nd, Bs, H), dtype=np.float32) if demand[1] else None
    yc = np.zeros((nd, Bs, H), dtype=np.float32) if demand[2] else None
    row_steps = 0
    for d_out, (d_in, back, d) in enumerate(dirs):
        h = h0[d].copy(); c = c0[d].copy()
        for si in range(S):
            t = S - 1 - si if back else si
            for bb in range(Bs):
                h[bb], c[bb] = step_lstm(X[t, bb], h[bb], c[bb], W[d], R[d], Bias[d], P[d])
                row_steps += 1
            if y is not None:
                y[t, d_out] = h
        if yh is not None:
            yh[d_out] = h
        if yc is not None:
            yc[d_out] = c
    return y, yh, yc, row_steps


def run_state_only(X, W, R, Bias, P, h0, c0, direction, sequence_lens, alignment="t_lt_L",
                   padded_y_policy="zero", demand=(True, True, True), slots=None):
    """State-only continuation with per-batch activity masks; omitted output slots are
    represented by OmittedSlot sentinels and must never be touched. Returns outputs and metrics."""
    S, Bs, K, H, nd, Bias, P, h0, c0 = prep_params(X, W, R, Bias, P, h0, c0)
    lens = validate_sequence_lens(sequence_lens, S, Bs)
    dirs = []
    if direction == "forward":
        dirs = [(0, False, 0)]
    elif direction == "reverse":
        dirs = [(0, True, 0)]
    elif direction == "bidirectional":
        dirs = [(0, False, 0), (1, True, 1)]
    else:
        raise Refusal("Direction", direction)

    # Map logical demand to slots. slots = {'Y': tensor_or_sentinel, 'Y_h': ..., 'Y_c': ...} if provided.
    y = np.zeros((S, nd, Bs, H), dtype=np.float32) if (demand[0] and slots is None) else (slots["Y"] if slots else None)
    yh = np.zeros((nd, Bs, H), dtype=np.float32) if (demand[1] and slots is None) else (slots["Y_h"] if slots else None)
    yc = np.zeros((nd, Bs, H), dtype=np.float32) if (demand[2] and slots is None) else (slots["Y_c"] if slots else None)
    # Local working final-state buffers are scalar state registers, never full T*nd*B*H trajectories:
    fh = np.zeros((nd, Bs, H), dtype=np.float32)
    fc = np.zeros((nd, Bs, H), dtype=np.float32)
    row_steps_total = S * Bs * len(dirs)
    row_steps_computed = 0
    retained_trajectory_rows = 0  # state-only never retains a T x nd x B x H internal trajectory

    for d_out, (d_in, back, d) in enumerate(dirs):
        h = h0[d].copy(); c = c0[d].copy()
        last_active_h = h0[d].copy()
        last_active_c = c0[d].copy()
        active_visits = [0] * Bs
        for si in range(S):
            t = S - 1 - si if back else si
            for bb in range(Bs):
                if alignment == "t_lt_L":
                    act = t < lens[bb]
                elif alignment == "visit_prefix":
                    act = si < lens[bb]
                else:
                    raise Refusal("Alignment", alignment)
                if not act:
                    # Inactive step: state held, no gate arithmetic executed.
                    continue
                h[bb], c[bb] = step_lstm(X[t, bb], h[bb], c[bb], W[d], R[d], Bias[d], P[d])
                last_active_h[bb] = h[bb]
                last_active_c[bb] = c[bb]
                active_visits[bb] += 1
                row_steps_computed += 1
            if y is not None and demand[0]:
                for bb in range(Bs):
                    if alignment == "t_lt_L":
                        act = t < lens[bb]
                    else:
                        act = si < lens[bb]
                    if act:
                        y[t, d_out, bb] = h[bb]
                    else:
                        y[t, d_out, bb] = np.zeros(H, dtype=np.float32) if padded_y_policy == "zero" else h[bb]
        # Direction-aware final state: state after last active visit (equals h after full visit loop).
        assert np.array_equal(h, last_active_h) and np.array_equal(c, last_active_c)
        if demand[1]:
            yh[d_out] = h
        if demand[2]:
            yc[d_out] = c
    return (y, yh, yc), {
        "row_steps_total": row_steps_total, "row_steps_computed": row_steps_computed,
        "row_steps_skipped": row_steps_total - row_steps_computed,
        "skipped_row_fraction": round(1.0 - row_steps_computed / row_steps_total, 6),
        "retained_internal_trajectory_rows": retained_trajectory_rows,
        "validated_lengths": lens,
    }


def admit_sequence_lens_continuation(X, W, R, Bias, P, h0, c0, direction, sequence_lens,
                                     demand=(True, True, True), slots=None):
    """Strict admission entrypoint for supported LSTM semantics.

    Admits only trivial `sequence_lens == T` (the Tract no-op case). Unsupported
    non-trivial lengths raise a typed `Refusal` instead of silently choosing an
    unverified padding or reverse-alignment convention. Exploratory convention
    comparisons must call `run_state_only` explicitly and never serve as admission.
    """
    S, Bs = int(X.shape[0]), int(X.shape[1])
    lens = validate_sequence_lens(sequence_lens, S, Bs)
    if any(v != S for v in lens):
        raise Refusal("NonTrivialSequenceLensUnsupported",
                      f"sequence_lens {lens} != seq_length {S}: no authoritative ONNX reference semantics admitted")
    return run_state_only(X, W, R, Bias, P, h0, c0, direction, sequence_lens,
                          demand=demand, slots=slots)


def bitwise_same(a, b):
    if a is None or b is None:
        return a is None and b is None
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()


def main():
    rng = np.random.default_rng(20261228)
    S, Bs, K, H = 6, 4, 3, 2
    X = rng.normal(size=(S, Bs, K)).astype(np.float32)
    results = {"citation_pins": {}, "cases": {}}

    # 1. Upstream ONNX reference ignores sequence_lens: execute actual /tmp/op_lstm.py class.
    W = rng.normal(scale=0.2, size=(1, 4 * H, K)).astype(np.float32)
    R = rng.normal(scale=0.2, size=(1, 4 * H, H)).astype(np.float32)
    Bmat = rng.normal(scale=0.1, size=(1, 8 * H)).astype(np.float32)
    W2 = rng.normal(scale=0.2, size=(2, 4 * H, K)).astype(np.float32)
    R2 = rng.normal(scale=0.2, size=(2, 4 * H, H)).astype(np.float32)
    B2 = rng.normal(scale=0.1, size=(2, 8 * H)).astype(np.float32)
    def pr(direction):
        return (W2, R2, B2) if direction == "bidirectional" else (W, R, Bmat)
    upstream_executed = False
    upstream_bitwise_ignores = None
    p = Path("/tmp/op_lstm.py")
    if p.exists():
        src = p.read_text().replace("from onnx.reference.op_run import OpRun\n", "").replace(
            "from onnx.reference.ops._op_common_rnn import get_rnn_activations\n", "")
        import functools
        gns = {"np": np, "functools": functools}
        exec(Path("/tmp/_op_common_rnn.py").read_text(), gns)
        class OpRunStub:
            def __init__(self, *a, **k): pass
        ns = {"np": np, "OpRun": OpRunStub, "get_rnn_activations": gns["get_rnn_activations"]}
        exec(compile(src, "/tmp/op_lstm.py", "exec"), ns)
        cls = ns["CommonLSTM"]
        def run_up(seq_lens):
            obj = object.__new__(cls)
            obj.direction = "forward"; obj.layout = 0; obj.n_outputs = 3; obj.n_gates = 4
            return obj._run(X, W, R, Bmat, sequence_lens=seq_lens, direction="forward", layout=0)
        y1, yh1, yc1 = run_up(None)
        y2, yh2, yc2 = run_up(np.array([0, 2, 1, 6], dtype=np.int32))
        upstream_bitwise_ignores = bitwise_same(y1, y2) and bitwise_same(yh1, yh2) and bitwise_same(yc1, yc2)
        assert upstream_bitwise_ignores, "expected upstream CommonLSTM to ignore sequence_lens"
        # Embedded step formula parity vs upstream _run_forward on full T:
        h_emb = np.zeros((Bs, H), dtype=np.float32); c_emb = np.zeros((Bs, H), dtype=np.float32)
        yy = np.zeros((S, 1, Bs, H), dtype=np.float32)
        for t in range(S):
            for bb in range(Bs):
                h_emb[bb], c_emb[bb] = step_lstm(X[t, bb], h_emb[bb], c_emb[bb], W[0], R[0], Bmat[0], None)
            yy[t, 0] = h_emb
        # Compare with run_up(None)[0]: per-row max abs difference (numpy 2D dot vs 1D dot kernels)
        max_abs_embedded_vs_upstream = float(np.max(np.abs(yy - y1)))
        UPSTREAM_TOLERANCE = 1e-5
        assert max_abs_embedded_vs_upstream <= UPSTREAM_TOLERANCE, (
            f"embedded step diverges from upstream ONNX LSTM: {max_abs_embedded_vs_upstream} > {UPSTREAM_TOLERANCE}"
        )
        upstream_executed = True
        upstream_tolerance = UPSTREAM_TOLERANCE
    else:
        max_abs_embedded_vs_upstream = None
        upstream_tolerance = 1e-5

    results["citation_pins"] = {
        "lance_graph_main": "f7ee3858deaaebf5d3469ed88ac62f830d009974",
        "lance_graph_recurrent_rs": "crates/lance-graph-onnx/src/recurrent.rs:127-140 (RecurrentDemand flags only), 746-761 (lstm_f32_demand lacks sequence_lens), 626-672 (i,o,f,c loop)",
        "tract_main": "0ccc71257a9f3765e87276f00f4a5a6355f7dc5e",
        "tract_common_rs": "onnx/src/ops/rec/common.rs:85-97 (Non constant seq_len / Non uniform seq_len / seq_len only supported for trivial noop case), 415-418 (rank and batch shape check)",
        "onnx_op_lstm_py": "onnx/reference/ops/op_lstm.py main (retrieved 2026-12-28): _run parameter sequence_lens=None # noqa: ARG002 unused",
        "lance_graph_scan_pr_2541": "merged at f7ee3858 (scan.rs, scan_continuation_witness.rs): state-only continuation cannot answer late unrequested past rows without replay from t=0",
    }
    results["upstream_onnx_common_lstm_executed"] = upstream_executed
    results["upstream_onnx_ignores_sequence_lens_bitwise"] = upstream_bitwise_ignores
    results["embedded_step_max_abs_diff_vs_upstream_full_T"] = max_abs_embedded_vs_upstream
    results["upstream_comparison_tolerance"] = upstream_tolerance
    results["upstream_comparison_within_tolerance"] = (max_abs_embedded_vs_upstream is not None and max_abs_embedded_vs_upstream <= upstream_tolerance)

    # 2. Trivial sequence_lens == T: state-only equals full reference bitwise across all directions and demands.
    trivial = []
    for direction in ("forward", "reverse", "bidirectional"):
        for demand in ((True, True, True), (True, False, False), (False, True, True), (False, False, True)):
            a = run_full(X, *pr(direction), None, None, None, direction, demand)
            (y, yh, yc), m = run_state_only(X, *pr(direction), None, None, None, direction, [S] * Bs, demand=demand)
            assert bitwise_same(a[0], y) and bitwise_same(a[1], yh) and bitwise_same(a[2], yc)
            assert m["row_steps_skipped"] == 0 and m["retained_internal_trajectory_rows"] == 0
            trivial.append({"direction": direction, "demand": list(demand), "bitwise_equal": True})
    results["trivial_sequence_lens_equals_T_bitwise_cases"] = trivial

    # 3. Non-trivial lengths [0, 3, 6, 2]: state-only vs full unmasked reference MUST differ (falsifier can fire),
    # but under each explicit candidate convention active rows/final state match that convention's masked-full run.
    lengths = [0, 3, S, 2]
    conv_checks = []
    for direction in ("forward", "reverse", "bidirectional"):
        full = run_full(X, *pr(direction), None, None, None, direction, (True, True, True))
        so, m = run_state_only(X, *pr(direction), None, None, None, direction, lengths, "t_lt_L", "zero")
        assert not bitwise_same(full[0], so[0]), "can-it-fire falsifier: non-trivial lengths must change outputs"
        # Masked full-run reference executing ALL rows then masking Y (different arithmetic path on padded rows,
        # same active arithmetic per row because step_lstm is row-independent):
        # verify active Y rows and final states against independent per-batch ONNX-style window runs.
        active_match = True
        nd = 2 if direction == "bidirectional" else 1
        max_window_ref_err = 0.0
        for d in range(nd):
            is_back = (direction == "reverse") or (direction == "bidirectional" and d == 1)
            sub_dir = "reverse" if is_back else "forward"
            for bb in range(Bs):
                L = lengths[bb]
                if L == 0:
                    assert np.array_equal(so[1][d, bb], np.zeros(H, dtype=np.float32))  # h0=0 here
                    assert np.all(so[0][:, d, bb] == 0)
                    continue
                # Independent window reference: run full reference on X[:L] for that batch alone.
                w_ref = W2[d:d+1] if direction == "bidirectional" else W
                r_ref = R2[d:d+1] if direction == "bidirectional" else R
                b_ref = B2[d:d+1] if direction == "bidirectional" else Bmat
                ref = run_full(X[:L, bb : bb + 1], w_ref, r_ref, b_ref, None, None, None, sub_dir, (True, True, True))
                # For t_lt_L alignment, reverse active visits are original t=L-1..0 which are EXACTLY window X[:L] reversed.
                expected_yh = ref[1][0, 0]
                max_window_ref_err = max(max_window_ref_err, float(np.max(np.abs(expected_yh - so[1][d, bb]))))
                if not bitwise_same(expected_yh, so[1][d, bb]):
                    active_match = False
                for t_act in range(L):
                    if not bitwise_same(ref[0][t_act, 0, 0], so[0][t_act, d, bb]):
                        active_match = False
        conv_checks.append({"direction": direction, "t_lt_L_active_Y_and_final_bitwise_vs_per_batch_window_reference": active_match,
                            "max_abs_err_vs_per_batch_window_reference": max_window_ref_err,
                            "row_steps_total": m["row_steps_total"], "row_steps_computed": m["row_steps_computed"],
                            "row_steps_skipped": m["row_steps_skipped"], "skipped_row_fraction": m["skipped_row_fraction"]})
    results["non_trivial_lengths_t_lt_L_cases"] = conv_checks
    results["non_trivial_convention_scope"] = "EXPLORATORY convention comparison via run_state_only only; strict admission admit_sequence_lens_continuation refuses non-trivial lengths"

    # Check all close (or bitwise) to window reference:
    results["non_trivial_window_reference_all_active_Y_and_final_bitwise_exact"] = all(
        c["t_lt_L_active_Y_and_final_bitwise_vs_per_batch_window_reference"] for c in conv_checks
    )

    # 4. Reverse alignment ambiguity: t_lt_L vs visit_prefix give different Y_h and Y.
    rf = run_state_only(X, *pr("reverse"), None, None, None, "reverse", lengths, alignment="t_lt_L")[0]
    rv = run_state_only(X, *pr("reverse"), None, None, None, "reverse", lengths, alignment="visit_prefix")[0]
    results["reverse_alignment_changes_final_hidden"] = not bitwise_same(rf[1], rv[1])
    assert results["reverse_alignment_changes_final_hidden"]

    # Padded Y policy ambiguity: zero vs carry hidden changes Y on inactive positions (not Y_h).
    yz = run_state_only(X, *pr("forward"), None, None, None, "forward", lengths, "t_lt_L", padded_y_policy="zero")[0]
    yc_carry = run_state_only(X, *pr("forward"), None, None, None, "forward", lengths, "t_lt_L", padded_y_policy="carry")[0]
    results["padded_y_policy_changes_Y_but_not_Y_h"] = (not bitwise_same(yz[0], yc_carry[0])) and bitwise_same(yz[1], yc_carry[1])
    assert results["padded_y_policy_changes_Y_but_not_Y_h"]

    # 5. Initial hidden/cell nonzero + zero length returns initial state unchanged.
    h0 = rng.normal(size=(2, Bs, H)).astype(np.float32)
    c0 = rng.normal(size=(2, Bs, H)).astype(np.float32)
    (y, yh, yc), m = run_state_only(X, *pr("bidirectional"), None, h0, c0, "bidirectional", lengths)
    assert bitwise_same(yh[0, 0], h0[0, 0]) and bitwise_same(yc[0, 0], c0[0, 0])
    results["zero_length_preserves_nonzero_initial_h_and_c"] = True

    # 6. Omitted output slots via logical-slot sentinels: only demanded slots materialized/touched.
    omitted_results = []
    for slots_mask in [(False, False, True), (False, True, False), (True, False, False), (False, False, False)]:
        slot_map = {
            "Y": np.zeros((S, 1, Bs, H), dtype=np.float32) if slots_mask[0] else OmittedSlot("Y"),
            "Y_h": np.zeros((1, Bs, H), dtype=np.float32) if slots_mask[1] else OmittedSlot("Y_h"),
            "Y_c": np.zeros((1, Bs, H), dtype=np.float32) if slots_mask[2] else OmittedSlot("Y_c"),
        }
        for direction in ("forward", "reverse", "bidirectional"):
            # Pass direction-consistent nd buffers for Y/Y_h/Y_c
            nd = 2 if direction == "bidirectional" else 1
            slot_map["Y"] = np.zeros((S, nd, Bs, H), dtype=np.float32) if slots_mask[0] else OmittedSlot("Y")
            slot_map["Y_h"] = np.zeros((nd, Bs, H), dtype=np.float32) if slots_mask[1] else OmittedSlot("Y_h")
            slot_map["Y_c"] = np.zeros((nd, Bs, H), dtype=np.float32) if slots_mask[2] else OmittedSlot("Y_c")
            out, _ = run_state_only(X, *pr(direction), None, None, None, direction, lengths, demand=slots_mask, slots=slot_map)
            # Cross-check demanded tensors against full reference where full convention has no masking:
            # compare demanded Y_h/Y_c against run with omitted slots NOT sentinels but freshly allocated (same runner):
            ref_same_runner = run_state_only(X, *pr(direction), None, None, None, direction, lengths, demand=slots_mask)[0]
            for idx, want in enumerate(slots_mask):
                if want:
                    assert bitwise_same(out[idx], ref_same_runner[idx])
            omitted_results.append({"direction": direction, "demand": list(slots_mask), "omitted_slots_untouched": True})
    results["omitted_slot_sentinel_cases"] = omitted_results

    # 7. Invalid lengths typed refusals (negative, >T, float dtype, bool, wrong batch length, non-list).
    refusals = []
    for bad in ([-1, 2, 3, 4], [0, 2, 3, 7], [0.0, 2, 3, 4], [True, 2, 3, 4], [1, 2, 3], "all"):
        try:
            run_state_only(X, *pr("forward"), None, None, None, "forward", bad)
            raise AssertionError(f"should have refused {bad}")
        except Refusal as e:
            refusals.append({"input_repr": repr(bad), "typed_refusal_code": e.code})
    results["invalid_sequence_lens_typed_refusals"] = refusals

    # 8. Executed memory-boundary comparison with IDENTICAL demand on both runners at T=60,600,6000.
    # Separate required returned output tensors from auxiliary non-returned peak storage.
    scaling = []
    Bs_small, H_small = 4, 2
    base_x = rng.normal(size=(S, Bs_small, K)).astype(np.float32)
    for demand_pair in ((True, True, True), (False, True, True)):
        for T in (60, 600, 6000):
            xt = np.tile(base_x, (T // S, 1, 1))
            row = {"T": T, "demand": list(demand_pair), "executed": True,
                   "boundary": "tracemalloc peak delta of one runner call minus nbytes of returned output tensors"}
            measurements = {}
            for label in ("full_reference", "state_only"):
                tracemalloc.start()
                tracemalloc.reset_peak()
                cur0, _ = tracemalloc.get_traced_memory()
                t0 = time.perf_counter()
                if label == "full_reference":
                    out_tuple = run_full(xt, W, R, Bmat, None, None, None, "forward", demand_pair)
                    tensors = out_tuple[:3]
                    extra_retained = 0
                else:
                    (y_t, yh_t, yc_t), mso = admit_sequence_lens_continuation(
                        xt, W, R, Bmat, None, None, None, "forward", [T] * Bs_small, demand=demand_pair
                    )
                    tensors = (y_t, yh_t, yc_t)
                    extra_retained = mso["retained_internal_trajectory_rows"]
                ms = (time.perf_counter() - t0) * 1e3
                _, peak1 = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                ret_bytes = sum(a.nbytes for a in tensors if a is not None)
                peak_delta = max(0, peak1 - cur0)
                measurements[label] = {
                    "peak_traced_bytes_delta": peak_delta,
                    "returned_required_output_bytes": ret_bytes,
                    "auxiliary_peak_bytes_above_returned_outputs": peak_delta - ret_bytes,
                    "retained_internal_trajectory_rows": extra_retained,
                    "wall_ms": round(ms, 3),
                }
            assert measurements["full_reference"]["returned_required_output_bytes"] == measurements["state_only"]["returned_required_output_bytes"]
            assert measurements["state_only"]["retained_internal_trajectory_rows"] == 0
            row["measurements"] = measurements
            scaling.append(row)
    results["trajectory_retention_scaling"] = scaling

    # 9. Strict admission refusal for unsupported non-trivial sequence lengths (while trivial admitted).
    strict_refusals = []
    for bad in ([0, 3, 6, 2], [5, 5, 5, 5], [0, 0, 0, 0]):
        try:
            admit_sequence_lens_continuation(X, W, R, Bmat, None, None, None, "forward", bad)
            raise AssertionError(f"strict admission should refuse non-trivial {bad}")
        except Refusal as e:
            assert e.code == "NonTrivialSequenceLensUnsupported"
            strict_refusals.append({"sequence_lens": bad, "typed_refusal_code": e.code})
    admitted_out, _ = admit_sequence_lens_continuation(X, W, R, Bmat, None, None, None, "forward", [S] * Bs)
    assert bitwise_same(admitted_out[0], run_full(X, W, R, Bmat, None, None, None, "forward")[0])
    results["strict_non_trivial_sequence_lens_typed_refusals"] = strict_refusals
    results["strict_trivial_sequence_lens_admitted_bitwise"] = True
    results["decision"] = {
        "admit_trivial_sequence_lens_equal_T": "YES (verified bitwise no-op across directions and all 4 output-demand combinations; matches Tract's admitted no-op condition)",
        "admit_non_trivial_sequence_lens_now": "REFUSE (typed refusal): upstream ONNX reference ignores sequence_lens, Tract expansion rejects non-trivial lengths, lance-graph recurrent API lacks parameter, and reverse alignment + padded-Y semantics diverge",
        "if_owner_adopts_explicit_convention": "state-only per-batch activity-mask continuation matched per-batch window reference (see max_abs_err_vs_per_batch_window_reference) while skipping inactive batch arithmetic and retaining 0 internal trajectory rows",
        "reporting_boundary": "step_lstm is an independent numpy float32 model of the published ONNX/lance-graph gate equations; Rust kernels were not recompiled in this Python witness",
    }
    dest = Path(__file__).parent / "results" / "sequence_lens.json"
    dest.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps({
        "upstream_ignores_sequence_lens_bitwise": upstream_bitwise_ignores,
        "embedded_max_abs_diff": max_abs_embedded_vs_upstream,
        "non_trivial_max_err": max(c["max_abs_err_vs_per_batch_window_reference"] for c in conv_checks),
        "skipped_fraction_example": conv_checks[0]["skipped_row_fraction"],
        "refusal_codes": sorted({r["typed_refusal_code"] for r in refusals}),
    }, indent=2))


if __name__ == "__main__":
    main()
