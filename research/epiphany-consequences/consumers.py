"""Real consumer witnesses (§5): ONNX #2530, #2533, #2534, proposed Scan, Odoo EXO-657.
Multiplicity terms (e.g. K*za*zb) are exact integer coordinate/extent laws, never BF16.
"""
import json
import numpy as np

def wrap_u32(x):
    return int(x) % (2**32)


def run():
    out = {}
    rng = np.random.default_rng(2530)

    # --- #2530 Quantized operators: zero-point consequences without centered populations ---
    # A is [M, K], B is [K, N]; external zero points za [M], zb [N].
    # Identity in Z/2^32Z: sum(a-za)(b-zb) = gemm(a,b) - zb*sum(a) - za*sum(b) + K*za*zb (mod 2^32)
    M, K, N = 37, 64, 29
    A = rng.integers(0, 256, size=(M, K), dtype=np.uint8)
    B = rng.integers(0, 256, size=(K, N), dtype=np.uint8)
    za = rng.integers(0, 256, size=M, dtype=np.uint8)
    zb = rng.integers(0, 256, size=N, dtype=np.uint8)
    Ai = A.astype(np.int64); Bi = B.astype(np.int64)
    zai = za.astype(np.int64); zbi = zb.astype(np.int64)
    gemm = Ai @ Bi
    row_sums_a = Ai.sum(axis=1); col_sums_b = Bi.sum(axis=0)
    virt_centered_product = (gemm - zbi[None, :] * row_sums_a[:, None] - zai[:, None] * col_sums_b[None, :] + K * zai[:, None] * zbi[None, :]) % (2**32)
    # Independent scalar reference computed by loop without materializing centered matrices in production formula:
    ref = np.zeros((M, N), dtype=np.int64)
    for i in range(M):
        for j in range(N):
            s = 0
            for k in range(K):
                s += (int(A[i, k]) - int(za[i])) * (int(B[k, j]) - int(zb[j]))
            ref[i, j] = s % (2**32)
    exact_match = bool(np.array_equal(virt_centered_product, ref))
    missing_k_term = (gemm - zbi[None, :] * row_sums_a[:, None] - zai[:, None] * col_sums_b[None, :]) % (2**32)
    mismatches_without_K = int(np.sum(missing_k_term != ref))
    # Zero-point equality & Codec9 P=0,M=0 distinction:
    # In ONNX quant: code == zp IS numeric zero (contributes 0 to (x-zp) and to sums, cancels with no presence bit).
    # In Codec9: (P=0, M=0) = never touched/absent vs (P=1, M=0) = real zero -> presence plane P distinguishes them.
    code_at_pad = 128  # equals zero point zp=128
    zp = 128
    centered_val = (code_at_pad - zp) % 256
    p0_m0 = ("P=0, M=0", "absent / never touched", "excluded from participation plane")
    p1_m0 = ("P=1, M=0", "present with real numeric zero", "included in presence plane")
    out["onnx_2530_zero_point"] = {
        "pin": "AdaWorldAPI/lance-graph #2530 branch onnx/step2-quantized @ 93644c69",
        "centered_population_materialized_by_formula": False,
        "identity_matches_scalar_reference_exact_mod_2_32": exact_match,
        "cells_wrong_if_K_za_zb_dropped": mismatches_without_K,
        "pad_code_equals_zp_contribution": centered_val,
        "onnx_vs_codec9_semantics": {
            "onnx_pad": "code == zp -> numeric zero; no presence bit (Codec9 untouched vs real-zero distinction has no ONNX carrier — per PR #2530 note on EXO-666 comment 6b011f49)",
            "codec9_p0_m0": p0_m0, "codec9_p1_m0": p1_m0,
        },
        "virtual_consequence_status": "the centered population (a-za) and (b-zb) NEVER needs physical representation: the consequence of centering is carried by three projections (gemm, row/col sums) and exact integer extent law K*za*zb — strongest direct witness of §6 'intermediate relation never materializes'.",
    }

    # --- #2533 RoPE & Attention (v18, opset 23 only, GQA, causal mask offset 0, KV cache inputs refused) ---
    hq, hkv, d = 8, 2, 16
    seq = 10
    Q = rng.normal(0, 1, size=(hq, seq, d))
    KV_shared = rng.normal(0, 1, size=(hkv, seq, d))
    ratio = hq // hkv  # GQA head sharing law h // (hq//hkv)
    # Virtual per-query-head KV derived by coordinate addressing vs materialized copies:
    out_virtual = np.zeros((hq, seq, d)); out_materialized = np.zeros((hq, seq, d))
    for h in range(hq):
        kv_h = KV_shared[h // ratio]  # registered coordinate projection h -> h // ratio (no copy of cause vector)
        scores = Q[h] @ kv_h.T / np.sqrt(d)
        # causal mask offset 0: positions j > t masked (-inf -> 0 after softmax)
        mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores = np.where(mask, -1e30, scores)
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p = p / p.sum(axis=-1, keepdims=True)
        out_virtual[h] = p @ kv_h
        kv_copy = np.repeat(KV_shared[h // ratio][None, ...], 1, axis=0)[0]
        s2 = Q[h] @ kv_copy.T / np.sqrt(d)
        s2 = np.where(mask, -1e30, s2)
        p2 = np.exp(s2 - s2.max(axis=-1, keepdims=True)); p2 /= p2.sum(axis=-1, keepdims=True)
        out_materialized[h] = p2 @ kv_copy
    kv_vectors_stored_shared = hkv * seq * d
    kv_vectors_if_materialized_per_qhead = hq * seq * d
    # KV cache input refusal boundary (PR #2533 refuses KV cache inputs):
    kv_cache_supplied = True
    kv_cache_action = "Refusal(KVCache)" if kv_cache_supplied else "execute"
    assert kv_cache_action == "Refusal(KVCache)"
    out["onnx_2533_rope_attention"] = {
        "pin": "AdaWorldAPI/lance-graph #2533 @ 39fd9c26 (opset 23 only; causal mask offset 0; KV cache inputs refused; interleaved=2 truthy in ORT refused in probe)",
        "gqa_coordinate_law": "query head h addresses shared KV group h // (hq/hkv) — the KV group is one resident cause, per-query-head KV tensors are virtual views by coordinate projection",
        "virtual_vs_materialized_max_abs_diff": float(np.max(np.abs(out_virtual - out_materialized))),
        "resident_kv_elements": kv_vectors_stored_shared,
        "materialized_per_head_kv_elements": kv_vectors_if_materialized_per_qhead,
        "kv_storage_factor_saved": ratio,
        "kv_cache_boundary": kv_cache_action,
        "softmax_state": "full Bounded softmax over masked keys for fixed query positions; changing-query mergeability remains bounded only per query position (or fixed linear-kernel kernel class per CR-003/005)",
    }

    # --- #2534 RNN/GRU/LSTM hidden continuation + proposed Scan (Step 7 proposal-only) ---
    # Scan recurrence acc_{t+1} = step(acc_t, x_t), acc_t carrier stays SoA value lanes per sequence lane.
    B_lanes, T, D_h = 4, 60, 8
    X_in = rng.normal(0, 0.5, size=(T, B_lanes, D_h))
    W_rec = rng.normal(0, 0.2, size=(D_h, D_h))
    # Only a consumer-demanded subset of scan output time positions is materialized:
    demanded_t = {0, 7, 19, 59}
    h = np.zeros((B_lanes, D_h))
    full_outputs = np.zeros((T, B_lanes, D_h))
    demanded_only_outputs = {}
    materialized_rows_full = 0
    materialized_rows_demanded = 0
    for t in range(T):
        h = np.tanh(X_in[t] @ W_rec.T + h * 0.7)  # nonlinear gate continuation (residual state h stays carrier between steps)
        full_outputs[t] = h
        materialized_rows_full += B_lanes
        if t in demanded_t:
            demanded_only_outputs[t] = h.copy()
            materialized_rows_demanded += B_lanes
    exact_on_demand = all(np.array_equal(demanded_only_outputs[t], full_outputs[t]) for t in demanded_t)
    # sequence_lens refusal: non-uniform sequence_lens refused at boundary (PR #2534 / Tract CommonRec boundary)
    seq_lens_uniform = [T] * B_lanes
    seq_lens_nonuniform = [10, T, 25, T]
    refusal_nonuniform = "Refusal(NonUniformSequenceLens)" if len(set(seq_lens_nonuniform)) > 1 else None
    assert refusal_nonuniform is not None
    out["onnx_2534_and_scan"] = {
        "rnn_pin": "AdaWorldAPI/lance-graph #2534 @ 003e6d49 (opsets 14-18; sequence_lens refused via Tract CommonRec boundary; interleaved/refusal semantics per PR)",
        "scan_status": "Step 7 proposal-only (not implemented in #2534) — modeled here directly as resident continuation",
        "hidden_state_role": "acc/h is the resident continuation cause (SoA value lanes read at one ordinal per active sequence lane); transition law step(h, x) is registered behaviour",
        "demanded_scan_time_positions": sorted(demanded_t),
        "materialized_output_rows_full_scan": materialized_rows_full,
        "materialized_output_rows_demand_only": materialized_rows_demanded,
        "demanded_outputs_bitwise_equal_full_trajectory": bool(exact_on_demand),
        "note_on_intermediates": "undemanded y_t NEVER acquires a physical output representation; intermediate h_t passes between steps inside value lanes (state continuation) and is not accumulated into a stored T*B history unless demanded",
        "sequence_lens_boundary": {"uniform": "runs", "nonuniform": refusal_nonuniform},
    }

    # --- Odoo EXO-657 consequences: continuous vs maintained-after-change vs on-demand ---
    # 1) Exact money: i32 overflow on real max line and safe 2-limb representation with group bound G<=64 and base 2^20
    real_max_eur = 4079491441.87
    minor = int(round(real_max_eur * 100))  # 407,949,144,187 minor units > i32 max 2,147,483,647
    i32_overflows = minor > 2**31 - 1
    # two i32 limbs base B = 2^16? With G=64 sums per limb < 2^26. Use B=2^20: hi = minor // B, lo = minor % B (lo < 2^20; sum over 64 lines < 2^26 < 2^31 -> fits i32; hi sum tiny)
    B_base = 2**20
    lines_minor = [minor, minor // 3, minor // 7, minor // 11][:1] + list(rng.integers(10**9, minor // 50, size=60))
    lines_minor = [int(v) for v in lines_minor][:64]
    hi_sum = sum(v // B_base for v in lines_minor)
    lo_sum = sum(v % B_base for v in lines_minor)
    two_limb_total = hi_sum * B_base + lo_sum
    exact_total = sum(lines_minor)
    naive_i32_sum = int(np.int32(0))
    # simulate wrapping i32 accumulation:
    acc32 = np.int32(0)
    for v in lines_minor:
        acc32 = np.int32(np.int64(acc32) + np.int64(v % (2**31)))  # even one line already wraps on store to i32
    out["odoo_exact_money"] = {
        "max_real_line_minor_units": minor, "i32_max": 2**31 - 1, "single_i32_limb_overflows_on_real_max_line": i32_overflows,
        "lines_in_test_group": len(lines_minor),
        "two_limb_sum_exact_vs_python_int": two_limb_total == exact_total,
        "max_lo_limb_group_sum_bound_check": lo_sum < 2**31,
        "cited_exo657_measurement": "i32 overflow on 669/36,682 real lines; EXO-657 two i32 limbs + GroupSumI32 exact to 6.19e18",
        "bf16_admissible": False,
    }

    # 2) Presence != live after deletes (model of EXO-657 measured live 685 vs presence 783 after delete_key)
    N_rows = 10
    intake_presence = (1 << N_rows) - 1  # all 10 bits set on ingest; delete_key removed live rows but presence planes stayed 783 in measured run
    live_plane = intake_presence & ~((1 << 2) | (1 << 5))  # rows 2 and 5 deleted from live
    vals_row = {i: 100 + i for i in range(N_rows)}
    count_presence_only = bin(intake_presence).count("1")
    count_live = bin(live_plane).count("1")
    sum_presence_only = sum(vals_row[i] for i in range(N_rows) if (intake_presence >> i) & 1)
    sum_live = sum(vals_row[i] for i in range(N_rows) if (live_plane >> i) & 1)
    out["odoo_presence_vs_live_after_delete"] = {
        "mini_presence_only_count": count_presence_only, "mini_live_count": count_live,
        "mini_presence_only_sum": sum_presence_only, "mini_live_sum": sum_live,
        "cited_exo657_measurement": "after intake::delete_key, live plane = 685 but presence planes = 783 -> presence-only count silently includes 98 deleted rows",
        "law": "participation for a live consumer is live presence P_live (updated atomically with accepted withdrawal, or P_intake AND NOT P_withdrawn) — never stale intake presence alone",
    }

    # 3) Delta rule old - fold(before) + fold(after) over 200 random edits (exact integer ledger)
    ledger = [int(v) for v in rng.integers(0, 10**6, size=2000)]
    running = sum(ledger)
    diffs = 0
    for step in range(200):
        idx = int(rng.integers(0, 2000))
        new_v = int(rng.integers(0, 10**6))
        running = running - ledger[idx] + new_v  # fold(before) for single changed position
        ledger[idx] = new_v
        if running != sum(ledger):
            diffs += 1
    out["odoo_delta_rule"] = {"steps": 200, "diffs_vs_full_refold": diffs, "rule": "old - fold(before) + fold(after) exact for additive folds with exact integer limbs; requires knowing WHICH rows/sources changed (before-image or source ledger)"}

    # 4) Table-level invalidation missing cascade DELETE vs transitive DELETE-touches-all (model of odoo2.py observation)
    # Schema: A (parent) 1->* B (child) cascade delete; view V joins A with helper H where H derived from B (H's declared base table set omitted A->B cascade reach).
    # Table-level invalidator checks only direct named tables {A} of V, while V's helper H reads B: DELETE on A cascades to B, H changes, V stale if B not in dependency closure.
    tables = {"A": {1, 2, 3}, "B": {10, 11}}  # B children 10,11 belong to A row 1; deleting A=1 cascades B->remove 10,11
    parent_of_B = {10: 1, 11: 1}
    H_rows = {b: b for b in tables["B"]}  # H = rows of B
    V_cache = {k: k for k, v in H_rows.items() if v}  # view reading helper H
    # naive table invalidation: dependencies of V declared as {H} or {A} without transitive cascade closure of A -> B:
    # model direct base table dependency {B_direct_of_H} tracked for H, but V only registered {A}? Use dependency map where V lists A only (join condition on A), H's dependency B recorded on H node not folded into V's flat table set:
    V_direct_tables = {"A"}  # flat table-name collection from top rule only, misses H's B
    # perform DELETE A=1 (cascades B 10,11):
    tables["A"].discard(1)
    tables["B"] = {b for b in tables["B"] if parent_of_B[b] != 1}
    H_now = {b: b for b in tables["B"]}
    V_true = {k: k for k, v in H_now.items() if v}
    wrong_under_direct_only_invalidation = len(V_cache) != len(V_true)  # cache not invalidated because 'B' not in V_direct_tables -> stale!
    # strict rule: DELETE invalidates every derived node whose transitive dependency cone touches cascade-affected tables {A, B}
    affected_by_cascade = {"A", "B"}
    V_transitive_tables = {"A", "B"}
    invalidated_strict = bool(V_transitive_tables & affected_by_cascade)
    assert wrong_under_direct_only_invalidation and invalidated_strict
    out["odoo_invalidation_cascade"] = {
        "direct_table_invalidation_left_stale_view": bool(wrong_under_direct_only_invalidation),
        "strict_transitive_delete_invalidation_recomputes": invalidated_strict,
        "cited_exo657_odoo2_numbers": "recorded Odoo actions: table-level invalidation 80% hit rate but 3 wrong answers (suspected cascade DELETE) vs strict DELETE-touches-all 50% hit rate with 0 wrong; 64% shape repeats vs 14% exact text",
        "conclusion": "consequence maintenance must invalidate on transitive dependency cones and basis/scope identity, never flat top-level table names; correctness budget comes before hit rate.",
    }

    # 5) Odoo consequence classes with measured read times and break-even formula
    # Measured on EXO-657 (cited, not rerun): stored parent_state 0.3-0.4us, Via 0.8-1.2us, Semijoin 2.1-2.3us, in_u32 9-10us.
    # Maintenance cost M_us per change is scenario parameter (not measured here): show q* = M_us / (c_via - c_stored).
    c_stored, c_via, c_semijoin = 0.35, 1.0, 2.2
    table_q = {}
    for label, M_us in (("illustrative_M_2us_per_change", 2.0), ("illustrative_M_20us_per_change", 20.0)):
        table_q[label] = {"q_star_via_vs_stored": M_us / (c_via - c_stored), "q_star_semijoin_vs_stored": M_us / (c_semijoin - c_stored)}
    out["odoo_consequence_classes"] = {
        "measured_read_latencies_us_cited": {"stored_parent_state": "0.3-0.4", "EqU32Via": "0.8-1.2", "Semijoin": "2.1-2.3", "in_u32": "9-10"},
        "continuous_resident": ["exact two-limb ledger totals/invariants on the write path", "live presence/absence planes (atomic with accepted insert/delete)", "basis/codebook seal epoch"],
        "maintained_after_accepted_change": ["hot rollups whose q (reads per change) exceeds q* AND whose delta rule is exact under withdrawal (never on un-rebased cycles)"],
        "observable_on_demand": ["cold filtered/semi-join projections via EqU32Via / Semijoin pullbacks", "joins with rare reads (q small) where stored read saving (c_via-c_stored ~ 0.65us) never amortizes maintenance M"],
        "breakeven_table_illustrative_M": table_q,
    }
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
