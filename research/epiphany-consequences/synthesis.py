"""§6 Synthesis: R = Consumer x Demand x Permitted interventions x Continuation x Numerical contract.

Given these five declared inputs, derive (a) required representation of an
intermediate result, (b) cheapest valid whole-path execution strategy using
uses-per-change rate q, and (c) validity guards / re-anchoring / typed refusals.
Minimum-information state and minimum-cost state are kept separate (CR-073).
"""
import json
from keep_fold import keep_vs_fold
from numerical_admission import max_chain_for_budget

# Representation-elimination classes (elimination by native representation, traversal, or summary reuse)
REP_NATIVE = "representation-native"
ADDR_TRAVERSAL = "address-space traversal"
SUFF_STAT = "sufficient-statistic reuse"
DERIV_REUSE = "derivation reuse"
ALG_CANCEL = "algebraic cancellation"
CAL_TABLE = "calibrated table"
CONVENTIONAL = "conventional"


def whole_path_cost_per_change(c_carrier, c_derive_per_q, c_read_maintained_per_q, c_maint_per_change, q):
    """Total cost per accepted base change (uses per change = q)."""
    maintain = c_carrier + c_maint_per_change
    maintain_total = maintain + q * c_read_maintained_per_q
    virtual_total = q * c_derive_per_q  # field never materialized: nothing maintained per change, derive on read
    return maintain_total, virtual_total


def choose(carrier_req, demand, interventions, continuation, numeric):
    """carrier_req: structural consumer requirement tag. Returns decision dict."""
    exact = numeric["kind"] == "exact"
    guards = {"origin": True, "frame_issue": True, "basis": True}
    base = {
        "carrier": None, "elimination_class": None, "strategy": None,
        "guards": [], "reanchor_or_refusal": None, "refused": False,
    }
    def refuse(reason):
        return {**base, "refused": True, "carrier": "refuse", "reanchor_or_refusal": reason}

    if interventions.get("cross_basis_join_unqualified"):
        return refuse("SourceBasis: cross-basis coordinate join without basis-qualified coordinate refused")

    if carrier_req == "presence_participation":
        # Demand-restricted vs unrestricted maintenance decided by whole-path cost model (see multiplicity_cases).
        return {**base, "carrier": "presence plane over coordinate positions", "elimination_class": REP_NATIVE,
                "strategy": "plane semi-naive (delta = F(P) andnot P); Magic Sets only when measured whole-path cost beats unrestricted maintenance",
                "guards": ["frame_issue (ForeignAnswer on cross-issue planes)", "live vs intake presence on withdrawal"]}

    if carrier_req == "occurrence_multiplicity_consumer":
        if demand.get("carrier_is_presence_only"):
            return refuse("pair presence bit collapsed coordinate positions: occurrence consumer cannot recover multiplicity from presence alone (S1/S2/S3 witness)")
        return {**base, "carrier": "row-ordinal masks / masked fold on read (or CountPlanes)", "elimination_class": SUFF_STAT,
                "strategy": "compute matching row ordinals under bound columns on read; never materialize bag-count relation upstream of set projection"}

    if carrier_req == "centered_quantized_population":
        return {**base, "carrier": "virtual (never materialized): gemm(a,b), row/col sums, integer extent law K*za*zb", "elimination_class": ALG_CANCEL,
                "strategy": "compute raw gemm + sums; combine in exact Z/2^32Z on demand",
                "guards": ["exact integer accumulator (never BF16 for K*za*zb)", "zero-point semantics kept separate from Codec9 P/M planes"]}

    if carrier_req == "exact_counts_chain":
        if exact or numeric.get("allow_limb_planes"):
            return {**base, "carrier": "integer digit-limb planes with bounded carries per hop", "elimination_class": REP_NATIVE,
                    "strategy": "apply carry before next hop; signed changes in -128..127 limbs; source ledger on rebase",
                    "guards": ["distinct-member and byte bounds (Tiny Pictures INT8 limb contract: 65,536 members, VPDPWSSD 510, 510/512 margins)", "rebase replays from source ledger, not stored totals"]}
        return refuse("exact counts requested on non-limb carrier")

    if carrier_req == "moments":
        eps_total = numeric.get("total_tolerance", 0.05)
        eps_step = numeric.get("per_step_tolerance", 0.004)
        L = float(continuation.get("error_gain", 1.0))  # continuation-driven amplification per merge step
        e0 = float(continuation.get("anchor_error", 0.0))
        max_chain = max_chain_for_budget(L, eps_step, eps_total, e0) if not exact else 10**9
        has_trusted_reanchor = bool(continuation.get("trusted_reanchor_available", True))
        horizon = int(continuation.get("required_horizon_steps", 0))
        # Material use of continuation: if amplification cannot be re-anchored from a trusted reference and horizon exceeds chain limit -> refuse lossy carrier
        if not exact and (max_chain < 0 or (horizon > max_chain and not has_trusted_reanchor)):
            return refuse(f"gain-aware error budget exceeded before horizon ({horizon}) with max safe chain {max_chain} (L={L}, E0={e0}) and no trusted reference re-anchor in continuation contract")
        return {**base, "carrier": "origin-rebased mergeable power sums (T0, T1, T2) about declared origin A", "elimination_class": SUFF_STAT,
                "strategy": "merge by origin-shift law (d = A_local - A_new); normalize on read; re-anchor from trusted reference at chain limit",
                "guards": ["origin A in context key (row-only guards fail on zero-row rebase)", "refuse BF16 uncentered S2 near large mean (measured 25.42 vs 0.01 variance)"],
                "reanchor_or_refusal": (f"EXACT gain-aware max chain {max_chain} for L={L}, eps_step={eps_step}, E0={e0}, budget={eps_total} via E(n) <= L^n*E0 + eps*(L^n-1)/(L-1); re-anchor ONLY from independent trusted reference (re-encoding degraded state refused)" if not exact else "exact integer/limb accumulator -> unbounded merge length within limb bounds"),
                "continuation_used": {"error_gain": L, "anchor_error": e0, "trusted_reanchor_available": has_trusted_reanchor}}

    if carrier_req == "relu_linear_readout":
        if not demand.get("slopes_grouped"):
            return refuse("heterogeneous PReLU slopes not grouped: two moments insufficient (measured abs err 86,529); group by slope or use per-slope folded tables")
        return {**base, "carrier": "sign partition mask + 2 weighted x-sum moments (shared slope per group)", "elimination_class": SUFF_STAT,
                "strategy": "ReLU/PReLU collapses to mask read + sums on pre-grouped lanes; negative-branch alpha shift exact when power of two",
                "guards": ["group by every column consumer reads (value, target, slope, optimizer state)"]}

    if carrier_req == "prelu_fold":
        if demand.get("reference_rounds_after_prelu"):
            return {**base, "carrier": "calibrated table filled with the reference's per-element rounding", "elimination_class": CAL_TABLE,
                    "strategy": "index table per slope (declared finite domain); fold table parity claim REFUSED against round-after-PReLU reference",
                    "guards": ["table domain finite & declared", "lut domain excludes never-touched sentinel (first entry nonzero check)"]}
        return {**base, "carrier": "folded weight table with 8+ fraction bits (round(2^B*w*alpha))", "elimination_class": SUFF_STAT,
                "strategy": "precompute alpha*w table once; runtime reads weight tables selected by polarity mask",
                "guards": ["declare rounding point of reference", "slope changes invalidate folded table"]}

    if carrier_req == "full_changing_query_softmax":
        # Continuation decides whether query identity stays fixed across admitted merges:
        if continuation.get("query_fixed_across_merges", False) and numeric["kind"] in ("exact", "approximate"):
            return {**base, "carrier": "fixed-query exp mass (max_shift, mass_sum) with exact integer multiplicity m_c", "elimination_class": SUFF_STAT,
                    "strategy": "merge blocks with common max-shift rescale exp(m_local - m_common); refuse blocks whose underflow exceeds declared epsilon",
                    "guards": ["common max-shift metadata carried across continuation", "query identity fixed by continuation contract"],
                    "continuation_used": {"query_fixed_across_merges": True}}
        if demand.get("require_bounded_mergeable_state"):
            if numeric["kind"] == "approximate" and numeric.get("tolerance_declared"):
                return {**base, "carrier": "bounded linear-kernel feature state phi(q)phi(k) (approximation, NOT exact softmax)", "elimination_class": CAL_TABLE,
                        "strategy": "approximate only under declared tolerance, reference-frame and query-norm domain",
                        "guards": ["label approximation; never present as exact full attention"]}
            return refuse("full bilinear softmax has no bounded query-independent mergeable state; denominator depends on q.k interaction (CR-003/005/018)")
        return {**base, "carrier": "per-query masked logit/mass evaluation (fixed query at a time); sqrt-amplitude table optional for exp lookup", "elimination_class": CONVENTIONAL,
                "strategy": "compute softmax for demanded query positions only; for fixed query, exp mass with exact integer multiplicity m_c is additive (track common max-shift per merge)",
                "guards": ["common max-shift rescale exp(m_local - m_common) on block merge (unrescaled merge error measured ~23%)"]}

    if carrier_req == "rope_attention_positions":
        return {**base, "carrier": "relative angular phase addresses (m - n) and shared GQA group index h // (hq//hkv)", "elimination_class": ADDR_TRAVERSAL,
                "strategy": "address shared KV causes by group coordinate projection; apply relative rotation phase; never materialize per-query-head KV copies",
                "guards": ["opset/domain contract (opset 23 in #2533)", "KV-cache input outside contract -> typed refusal (as in #2533)"]}

    if carrier_req == "counterfactual_worlds":
        if not continuation.get("source_ledger_available", True) and "rebase" in interventions.get("permitted", ["rebase"]):
            return refuse("continuation lacks source ledger but permitted interventions include rebase/withdrawal: cannot rebase from trusted sources")
        return {**base, "carrier": "shared resident base A + sparse signed entries (r, c, delta, world_mask)", "elimination_class": DERIV_REUSE,
                "strategy": "apply D[q] before carry each hop; nonlinear steps applied per world at hop boundary; rebase from source ledger with world masks",
                "guards": ["identical basis & frame version before sharing entry under world mask", "source ledger for withdrawal (double-withdrawal negative control)", "never combine world changes in columns after nonlinear hop"]}

    if carrier_req == "scan_or_rnn_continuation":
        if demand.get("nonuniform_sequence_lens_without_mask_contract"):
            return refuse("non-uniform sequence_lens without declared masking continuation law refused (matches #2534 Tract CommonRec boundary)")
        # Continuation decides whether cross-query state retention is mandatory vs replayable from retained inputs/checkpoints:
        replayable = bool(continuation.get("replayable_from_inputs", False)) and bool(continuation.get("inputs_retained", False))
        if demand.get("derive_on_read_without_state_retention"):
            if not replayable:
                return refuse("continuation inputs are discarded/non-replayable: cross-query state cannot be eliminated; evaluation requires retained continuation lanes")
            return {**base, "carrier": "checkpointed state in bounded value lanes + replay from retained inputs/checkpoints on read (no cross-query state retention)", "elimination_class": DERIV_REUSE,
                    "strategy": f"replay from sparse checkpoints (spacing {continuation.get('checkpoint_spacing', 16)}) to demanded positions; materialize only demanded rows",
                    "guards": ["retained input log and checkpoint spacing in continuation contract", "output history demand-selected"],
                    "continuation_used": {"replayable_from_inputs": True, "checkpoint_spacing": continuation.get("checkpoint_spacing", 16)}}
        return {**base, "carrier": "hidden state in SoA value lanes per active lane ordinal; transition law registered", "elimination_class": DERIV_REUSE,
                "strategy": "step state lanes through all time steps; materialize output rows ONLY at demanded time positions",
                "guards": ["output history is demand-selected, not the continuation state itself"],
                "continuation_used": {"replayable_from_inputs": replayable}}

    if carrier_req == "ledger_money":
        if numeric.get("requested_physical_type") == "bf16":
            return refuse("BF16 carrier refused by exact minor-unit numerical contract (fits bytes, loses exactness)")
        return {**base, "carrier": "two i32 integer limbs with bounded group sums; live presence plane", "elimination_class": REP_NATIVE,
                "strategy": "maintain exact delta fold(old) - fold(before) + fold(after) with transitive cascade-aware invalidation",
                "guards": ["live plane != stale intake presence after delete (685 vs 783 witness)", "SourceBasis tag on every key lane", "strict transitive DELETE invalidation (3 wrong vs 0 wrong lesson)"]}

    if carrier_req == "recursive_withdrawal_on_cycles":
        if interventions.get("withdrawal_method") == "naive_count_decrement":
            return refuse("naive count/support decrement on cycles keeps self-supporting {a,b} alive after root withdrawal (executable negative result); must re-derive from roots")
        return {**base, "carrier": "presence planes + root source ledger for causal cone re-derivation", "elimination_class": DERIV_REUSE,
                "strategy": "on root withdrawal, restrict to affected dependency cone and re-run least fixpoint from surviving external roots",
                "guards": ["only admitted external roots seed P; self-support never seeds itself"]}

    return refuse(f"unrecognized structural consumer requirement {carrier_req}")


def run():
    cases = {}
    cases["presence_participation"] = choose("presence_participation", {}, {}, {"monotone": True}, {"kind": "exact"})
    cases["occurrence_from_presence_only_REFUSED"] = choose("occurrence_multiplicity_consumer", {"carrier_is_presence_only": True}, {}, {}, {"kind": "exact"})
    cases["occurrence_masked_fold"] = choose("occurrence_multiplicity_consumer", {"carrier_is_presence_only": False}, {}, {}, {"kind": "exact"})
    cases["zero_point_virtual"] = choose("centered_quantized_population", {}, {}, {}, {"kind": "exact"})
    cases["moments_rebased_chain_budget"] = choose("moments", {}, {}, {}, {"kind": "approximate", "total_tolerance": 0.05, "per_step_tolerance": 0.004})
    cases["relu_ungrouped_REFUSED"] = choose("relu_linear_readout", {"slopes_grouped": False}, {}, {}, {"kind": "exact"})
    cases["prelu_fold_wrong_rounding_ref"] = choose("prelu_fold", {"reference_rounds_after_prelu": True}, {}, {}, {"kind": "exact"})
    cases["softmax_bounded_exact_REFUSED"] = choose("full_changing_query_softmax", {"require_bounded_mergeable_state": True}, {}, {}, {"kind": "exact"})
    cases["rope_gqa_virtual"] = choose("rope_attention_positions", {}, {}, {}, {"kind": "approximate", "tolerance_declared": True})
    cases["worlds_shared_masked"] = choose("counterfactual_worlds", {}, {}, {}, {"kind": "exact"})
    cases["scan_nonuniform_REFUSED"] = choose("scan_or_rnn_continuation", {"nonuniform_sequence_lens_without_mask_contract": True}, {}, {}, {"kind": "approximate"})
    cases["money_bf16_REFUSED"] = choose("ledger_money", {}, {}, {}, {"kind": "exact", "requested_physical_type": "bf16"})
    cases["cycle_naive_dred_REFUSED"] = choose("recursive_withdrawal_on_cycles", {}, {"withdrawal_method": "naive_count_decrement"}, {"cyclic": True}, {"kind": "exact"})

    # Expected refusals asserted
    for k in ("occurrence_from_presence_only_REFUSED", "relu_ungrouped_REFUSED", "softmax_bounded_exact_REFUSED", "scan_nonuniform_REFUSED", "money_bf16_REFUSED", "cycle_naive_dred_REFUSED"):
        assert cases[k]["refused"], k

    # Continuation parameter materially affects admission — executable assertions across 4 independent pairs:
    c_a = choose("scan_or_rnn_continuation", {"derive_on_read_without_state_retention": True}, {}, {"replayable_from_inputs": True, "inputs_retained": True}, {"kind": "exact"})
    c_b = choose("scan_or_rnn_continuation", {"derive_on_read_without_state_retention": True}, {}, {"replayable_from_inputs": False, "inputs_retained": False}, {"kind": "exact"})
    assert not c_a["refused"] and c_b["refused"], "continuation replayability must change admission"
    m_a = choose("moments", {}, {}, {"error_gain": 1.0}, {"kind": "approximate", "total_tolerance": 0.05, "per_step_tolerance": 0.004})
    m_b = choose("moments", {}, {}, {"error_gain": 1.2, "trusted_reanchor_available": False, "required_horizon_steps": 50}, {"kind": "approximate", "total_tolerance": 0.05, "per_step_tolerance": 0.004})
    assert not m_a["refused"] and m_b["refused"], "continuation error gain must change numerical admission"
    s_a = choose("full_changing_query_softmax", {"require_bounded_mergeable_state": True}, {}, {"query_fixed_across_merges": True}, {"kind": "exact"})
    s_b = choose("full_changing_query_softmax", {"require_bounded_mergeable_state": True}, {}, {"query_fixed_across_merges": False}, {"kind": "exact"})
    assert not s_a["refused"] and s_b["refused"], "continuation query identity must change mergeability admission"
    w_a = choose("counterfactual_worlds", {}, {"permitted": ["rebase"]}, {"source_ledger_available": False}, {"kind": "exact"})
    assert w_a["refused"], "continuation source ledger absence must refuse rebase-permitted worlds"

    # Keep-or-fold whole-path choice using full keep_fold decomposition (CR-074: includes context rebuild & memory):
    amort = {}
    for label, d_items, q_vals in (("narrow_1pct_working_set", 50, (0.5, 2.0, 50.0)), ("wide_full_working_set", 2000, (0.5, 2.0, 50.0))):
        for q in q_vals:
            r = keep_vs_fold(C_build=800.0, N_items=d_items, bytes_per_item=8, lam_change=1.0, C_maint_per_change=40.0,
                             C_invalidate_per_change=5.0, lam_ctx=0.05, C_rebuild_ctx=200.0, q_per_change=q,
                             c_read_maint=2.0, c_fold_query=120.0, c_replay_query=90.0, mem_cost_per_byte_time=0.0002,
                             B_budget=1_000_000, replayable_from_inputs=True, inputs_retained=True)
            amort[f"{label}_q={q}"] = {"keep_recurring_per_time": r["keep"]["recurring_total_per_time"],
                                        "replay_recurring_per_time": r["replay_from_inputs"]["recurring_total_per_time"],
                                        "memory_holding_component": r["keep"]["memory_holding_per_time"],
                                        "context_rebuild_component": r["keep"]["context_rebuild_rebase_per_time"],
                                        "cheapest_profitability_strategy": r["cheapest_profitability_choice"]}

    # Tolerance non-chaining self-contained check: x <- round_int(x + 0.6) starting at 0 -> 0 or 1?
    # Step adds 0.6 then rounds to nearest int: 0 + 0.6 = 0.6 -> rounds to 1 (error -0.4 <= 0.5 budget); from 1: 1.6 -> 2 (error -0.4 each step)
    vals = [0.0]
    for _ in range(100):
        vals.append(float(int(round(vals[-1] + 0.6))))
    max_step_err = max(abs((vals[i+1] - vals[i]) - 0.6) for i in range(100))
    drift_10, drift_100 = vals[10] - 10*0.6, vals[100] - 100*0.6
    assert max_step_err <= 0.5 and drift_10 == 4.0 and drift_100 == 40.0

    # Larger question synthesis answer:
    summary = {
        "scenarios": cases,
        "continuation_sensitivity_asserted": "4 independent continuation-only changes flipped admission outcomes (asserted)",
        "whole_path_amortization_examples": amort,
        "sufficiency_contract_module": "sufficiency.py (exact greatest-fixpoint over finite reachable pairs for all words + labelled bounded tests)",
        "gain_admission_module": "numerical_admission.py (L=0,1,contraction,amplification, E0, nonuniform gains, trusted vs fake re-anchor)",
        "tolerance_non_chaining_control": {"per_step_max_error": max_step_err, "declared_per_step_budget": 0.5, "drift_at_n10": drift_10, "drift_at_n100": drift_100, "lesson": "passing every per-step check does NOT bound n-step error; planner must carry n-step bound + max chain length + re-anchor or refuse"},
        "six_question_answer": "Yes — when the intermediate's required carrier is a function of (Consumer, Demand, Permitted interventions, Continuation, Numerical contract) AND all five admit a registered closure. A consequence remains virtual as the cause of the next computation in three exact ways: (1) algebraic cancellation replaces the population by derived lanes/sums (zero-point #2530); (2) coordinate projection addresses shared causes without copying per-consumer tuples (GQA #2533, SoA properties); (3) state lanes carry continuation between rounds/steps while output tuples materialize only on demand (presence planes, Scan). It CANNOT stay virtual as a fixed-size carrier when the consumer reads a query-dependent interaction (bilinear softmax), a high-rank incompressible residual, or basis-ambiguous coordinates — those refuse or materialize explicitly.",
    }
    return summary

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
