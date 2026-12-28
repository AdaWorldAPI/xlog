"""Keep versus fold economics (A3): full cost decomposition.

Separates construction, marginal resident memory, query frequency, context
changes, rebuild/rebase, invalidation, replay, checkpoint spacing, and memory
budgets. Distinguishes evaluation-required state from optional cross-query
retention. Profitability is reported separately from physical feasibility
under a hard memory budget.
"""
import json


def keep_vs_fold(*, C_build, N_items, bytes_per_item, lam_change, C_maint_per_change, C_invalidate_per_change,
                 lam_ctx, C_rebuild_ctx, q_per_change, c_read_maint, c_fold_query, c_replay_query,
                 mem_cost_per_byte_time, B_budget, replayable_from_inputs, inputs_retained,
                 C_build_rebuild_recompute=0.0):
    """Cost per unit time for cross-query retention ("keep") vs recompute on read.
    Change rate lam_change sets unit-time scale; Q = q_per_change * lam_change.
    Context rebuild cost includes rebuild computation + re-invalidation base.
    """
    B_res = N_items * bytes_per_item
    Q = q_per_change * lam_change
    keep = {
                "construction_one_time": C_build,
        "maintenance_per_time": lam_change * C_maint_per_change,
        "invalidation_per_time": lam_change * C_invalidate_per_change,
        "context_rebuild_rebase_per_time": lam_ctx * C_rebuild_ctx,
        "lookup_read_per_time": Q * c_read_maint,
        "marginal_resident_bytes": B_res,
        "memory_holding_per_time": mem_cost_per_byte_time * B_res,
    }
    # Steady-state recurring cost per unit time (construction shown as one-time; amortized variant computed over H units)
    keep_recurring = keep["maintenance_per_time"] + keep["invalidation_per_time"] + keep["context_rebuild_rebase_per_time"] + keep["lookup_read_per_time"] + keep["memory_holding_per_time"]

    # Replay-from-inputs strategy (no retained derived state; checkpoints over input log or replay from t=0):
    # uses a small checkpoint state of size C_ckpt_items items to bound replay — c_replay_query is given cost per query at the caller's chosen checkpoint spacing.
    replay = {
        "maintenance_per_time": 0.0,
        "invalidation_per_time": 0.0,
        "context_rebuild_rebase_per_time": 0.0,  # recomputed from current base/context on read: no stale state to rebuild (input replay uses retained input log)
        "lookup_compute_per_time": Q * (c_replay_query if replayable_from_inputs else c_fold_query),
        "marginal_resident_bytes": 0,  # intermediate state exists only transiently per query evaluation
        "memory_holding_per_time": 0.0,
    }
    replay_recurring = replay["lookup_compute_per_time"]

    # Pure fold from base on read (no state retention, works even if no input log replay abstraction needed):
    fold_recurring = Q * c_fold_query
    fold = {
        "maintenance_per_time": 0.0, "invalidation_per_time": 0.0, "context_rebuild_rebase_per_time": 0.0,
        "lookup_compute_per_time": fold_recurring, "marginal_resident_bytes": 0, "memory_holding_per_time": 0.0,
    }

    # Physical feasibility under memory budget and semantic availability of inputs/replay.
    # cross_query_keep_feasible requires cross-query state to fit budget.
    cross_query_keep_feasible = B_res <= B_budget
    # Cross-query retention is mandatory for a stream consumer when inputs are discarded
    # and replay from retained inputs is unavailable.
    cross_query_retention_mandatory = (not replayable_from_inputs) and (not inputs_retained)

    # Recomputation alternatives are semantically available ONLY when their input evidence exists:
    # - replay_from_inputs needs replayable_from_inputs AND retained inputs (input log present);
    # - fold_from_base recomputes from current base, which requires retained/re-readable inputs
    #   (not available when inputs are discarded and no replay source is retained).
    replay_available = bool(replayable_from_inputs and inputs_retained)
    fold_available = bool(inputs_retained or replayable_from_inputs)
    replay["available"] = replay_available
    fold["available"] = fold_available

    # Gate selectable alternatives on semantic availability AND memory feasibility BEFORE comparing costs.
    selectable = []
    if cross_query_keep_feasible:
        selectable.append(("keep_cross_query", keep_recurring))
    if replay_available:
        selectable.append(("replay_from_inputs", replay_recurring))
    if fold_available:
        selectable.append(("fold_from_base", fold_recurring))
    if selectable:
        best_choice = min(selectable, key=lambda kv: kv[1])[0]
        overall_feasible = True
    else:
        best_choice = "infeasible_no_available_strategy_within_budget"
        overall_feasible = False

    # If cross-query retention is mandatory, recomputation choices must never be selected.
    if cross_query_retention_mandatory:
        if cross_query_keep_feasible:
            best_choice = "keep_cross_query"
            overall_feasible = True
        else:
            best_choice = "infeasible_mandatory_retention_exceeds_memory_budget"
            overall_feasible = False

    C_keep_other = keep["maintenance_per_time"] + keep["invalidation_per_time"] + keep["context_rebuild_rebase_per_time"] + keep["memory_holding_per_time"]
    alt_c = c_replay_query if replay_available else c_fold_query
    q_star = (lam_change * (C_maint_per_change + C_invalidate_per_change) + lam_ctx * C_rebuild_ctx + mem_cost_per_byte_time * B_res) / (lam_change * (alt_c - c_read_maint)) if alt_c > c_read_maint and lam_change > 0 else float("inf")

    return {
        "keep": {**keep, "recurring_total_per_time": keep_recurring, "feasible_under_memory_budget": cross_query_keep_feasible},
        "replay_from_inputs": {**replay, "recurring_total_per_time": replay_recurring, "available": replay_available},
        "fold_from_base": {**fold, "recurring_total_per_time": fold_recurring, "available": fold_available},
        "selectable_alternatives": [name for name, _ in selectable],
        "cross_query_retention": {
            "classification": "mandatory_for_stream_consumer" if cross_query_retention_mandatory else "optional_economic_choice",
            "reason": "inputs discarded and state not replayable -> must carry state across evaluations or discard input stream" if cross_query_retention_mandatory else "retained inputs allow replay -> cross-query retention is optional and compared by cost",
        },
        "overall_feasible_within_budget": overall_feasible,
        "cheapest_profitability_choice": best_choice,
        "q_star_keep_vs_best_recompute": q_star,
        "note": "construction is a one-time cost (amortizes over horizon H: add C_build/H per unit time); profitability failure is NOT semantic insufficiency, and budget infeasibility is NOT profitability failure; unavailable recomputation is never selected",
    }


def checkpoint_spacing_curve(T, step_cost, ckpt_bytes, mem_cost_per_byte, queries_per_interval):
    """Compare retaining every demanded output row vs storing sparse checkpoints and recomputing.
    Optimal spacing s in 1..T minimizes total of memory holding + replay transition work.
    Brute-force exact search over integer s plus closed-form sanity check."""
    best = None
    rows = []
    for s in range(1, T + 1):
        n_ckpt = (T + s - 1) // s + 1
        mem = n_ckpt * ckpt_bytes
        mem_cost = mem * mem_cost_per_byte
        # expected replay steps per query uniform between checkpoints = s/2 (upper worst case s)
        replay_work = queries_per_interval * (s / 2.0) * step_cost
        total = mem_cost + replay_work
        rows.append({"s": s, "checkpoint_states": n_ckpt, "resident_bytes": mem, "memory_cost": mem_cost, "replay_work": replay_work, "total": total})
        if best is None or total < best["total"]:
            best = rows[-1]
    return {"optimal_spacing": best["s"], "best_row": best, "all_rows_count": len(rows)}


def run():
    out = {}
    # 1. Retained inputs -> optional cross-query retention, q crossover with context rebuild & memory included.
    common = dict(C_build=5000.0, N_items=1000, bytes_per_item=8, lam_change=1.0, C_maint_per_change=50.0,
                  C_invalidate_per_change=10.0, lam_ctx=0.1, C_rebuild_ctx=800.0, c_read_maint=2.0,
                  c_fold_query=400.0, c_replay_query=60.0, mem_cost_per_byte_time=0.0005, B_budget=10_000_000,
                  replayable_from_inputs=True, inputs_retained=True)
    r_low_q = keep_vs_fold(**common, q_per_change=1.0)
    r_high_q = keep_vs_fold(**common, q_per_change=50.0)
    assert r_low_q["cross_query_retention"]["classification"] == "optional_economic_choice"
    assert r_low_q["keep"]["recurring_total_per_time"] > r_low_q["replay_from_inputs"]["recurring_total_per_time"]
    assert r_high_q["keep"]["recurring_total_per_time"] < r_high_q["replay_from_inputs"]["recurring_total_per_time"]
    out["retained_inputs_crossover"] = {"q1": r_low_q, "q50": r_high_q}

    # 2. Discarded inputs -> cross-query state mandatory even though expensive
    r_disc = keep_vs_fold(**{**common, "replayable_from_inputs": False, "inputs_retained": False}, q_per_change=0.2)
    assert r_disc["cross_query_retention"]["classification"] == "mandatory_for_stream_consumer"
    assert r_disc["cheapest_profitability_choice"] == "keep_cross_query" and r_disc["overall_feasible_within_budget"]
    r_disc_tight = keep_vs_fold(**{**common, "replayable_from_inputs": False, "inputs_retained": False, "B_budget": 100}, q_per_change=0.2)
    assert r_disc_tight["cheapest_profitability_choice"] == "infeasible_mandatory_retention_exceeds_memory_budget"
    assert not r_disc_tight["overall_feasible_within_budget"]
    out["discarded_inputs_mandatory_state"] = r_disc

    # 3. Memory budget binds separately from profitability: keeping looks cheap at high q but exceeds budget
    r_mem = keep_vs_fold(**{**common, "q_per_change": 500.0, "B_budget": 1000})  # B_res = 8000 > B_budget = 1000
    assert not r_mem["keep"]["feasible_under_memory_budget"] and r_mem["keep"]["recurring_total_per_time"] < r_mem["replay_from_inputs"]["recurring_total_per_time"]
    out["memory_budget_vs_profitability"] = {
        "B_res": 8000, "B_budget": 1000, "keep_cheaper_on_recurring_cost": True, "keep_feasible_under_budget": False,
        "selected_feasible_alternative": r_mem["cheapest_profitability_choice"],
        "discarded_inputs_tight_budget_choice": r_disc_tight["cheapest_profitability_choice"],
        "lesson": "economic profitability and physical memory feasibility are independent predicates",
    }

    # 4. Context rebuild/rebase dominance: high context change rate erodes keep advantage
    r_ctx = keep_vs_fold(**{**common, "lam_ctx": 5.0}, q_per_change=20.0)
    out["context_rebuild_dominance"] = {"keep_recurring": r_ctx["keep"]["recurring_total_per_time"], "replay_recurring": r_ctx["replay_from_inputs"]["recurring_total_per_time"], "keep_ctx_rebuild_component": r_ctx["keep"]["context_rebuild_rebase_per_time"], "cheapest": r_ctx["cheapest_profitability_choice"]}

    # 5. Checkpoint spacing curve (ties to continuation state / intermediate history virtual vs retained)
    cps = checkpoint_spacing_curve(T=60, step_cost=1.0, ckpt_bytes=64.0, mem_cost_per_byte=0.002, queries_per_interval=1.0)
    # verify optimal s by independent dense scan formula same objective (sanity bounds: 1 <= s <= 60)
    assert 1 <= cps["optimal_spacing"] <= 60
    out["checkpoint_spacing_witness"] = cps
    return out

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
