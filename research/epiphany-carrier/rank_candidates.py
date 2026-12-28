#!/usr/bin/env python3
"""Companion candidate-set ranking over the unmodified carrier admission pass.

Ownership and contract boundary (agreed with the XLOG observation session):
  * This companion module ranks a candidate set by calling `carrier_pass.run_pass`
    as a black box per candidate. Neither `carrier_pass.py`, `run_pass`, nor its
    three pure admission gates are modified on disk.
  * A candidate wins only when `run_pass` admits it AND the physical consumer
    contract checks in this module pass. Admission precedence stays semantic,
    then physical executability, then economic cost: a semantic refusal is never
    overridden by lower cost.

Each physical path has its own carrier key and a 1:1 `physical_cap` capability
flag. Layout, coordinate grain, and participation source are separate fields
rather than overloaded into carrier names. Because `run_pass` reads the
`carrier_pass.CARRIERS` table for `physical_cap` and byte costs, new path keys
are inserted only inside a lock-guarded `try/finally` scope and `CARRIERS` is
restored exactly on exit, including exception exits.

Upstream display note (left unpatched to keep `carrier_pass.py` untouched):
`run_pass` sets its `presence_semantics_note` field to a default presence-native
string for any carrier key other than Codec9 or FPU9. Callers of this wrapper
should read the candidate entry's `presence_native` flag and
`companion_presence_note`, which reflect the validated physical path.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import threading

import carrier_pass as cp

SCHEMA = "helix-ir/companion-ranking-v1"
BASE_PINS = {
    "xlog_main": "9515c17f5c1c6e6a0b8de39df29ced7e0299257d",
    "lance_graph_main": "f7ee3858deaaebf5d3469ed88ac62f830d009974",
    "ndarray_locked": "a25a1744c6da2e43e3da5b521d8a5c2e56e5031c",
}

# mask-risc/src/sel.rs: `SEL_SUM_I32_MAX_POSITIONS = MASKED_SUM_I32_MAX_ROWS` = 2^32.
# Pre-fold list bound on SelFold::SumI32 (checked on declared list length here so
# the model can falsify overflow admission without allocating 16 GiB of u32).
SEL_SUM_I32_MAX_POSITIONS = 1 << 32

REQUIRED_MEASURED_METADATA = ("cpu_tier", "occupancy", "n", "batch_mode", "pinned_commit")
REQUIRED_FRAME_REVISIONS = ("source", "relation_map", "coordinates")

# Distinct carrier key per physical path -> clean 1:1 physical_cap capability flag.
# presence_native=True ONLY for pure presence popcount / set membership (CountSet
# under true set semantics or 1D presence popcount), NEVER for SumI32/CountGt.
PHYSICAL_PATHS = {
    "ndarray.sel_fold_i32": {
        "approximate": False, "exact_domain": True, "presence_native": False,
        "physical_cap": "ndarray.sel_fold_i32",
        "error_per_step": Fraction(0), "error_gain": Fraction(1), "unit_cost": Fraction(1, 2),
        "default_layout": "positions_bag",
        "companion_presence_note": "SumI32/CountGt exact integer ordinal arithmetic (SumI32 BagFold restriction is run_bag admission, not numeric error); positions list encodes participation, value lane itself is not a presence bitplane.",
    },
    "ndarray.reduce_fn": {
        "approximate": True, "exact_domain": False, "presence_native": False,
        "physical_cap": "ndarray.reduce_fn",
        "error_per_step": Fraction(1, 1000), "error_gain": Fraction(51, 50),
        "unit_cost": Fraction(1, 5), "default_layout": "positions_bag",
        "companion_presence_note": "ReduceFn BF16/F16 fold in f32 lanes with f64 flush; approximate residual fold, never exact money/ordinal arithmetic.",
    },
    "ndarray.gather_rows_f32": {
        "approximate": False, "exact_domain": True, "presence_native": False,
        "physical_cap": "ndarray.gather_rows_f32",
        "error_per_step": Fraction(0), "error_gain": Fraction(1),
        "unit_cost": Fraction(3, 5), "default_layout": "positions_bag",
        "companion_presence_note": "Materializes gathered f32 rows into caller scratch (temporary execution traffic, never claimed allocation-free); downstream ReduceFn fold still 0-value-copy after materialization.",
    },
    "mask_risc.count_set": {
        "approximate": False, "exact_domain": True, "presence_native": True,
        "physical_cap": "mask_risc.count_set",
        "error_per_step": Fraction(0), "error_gain": Fraction(1),
        "unit_cost": Fraction(1, 4), "default_layout": "positions_bag",
        "companion_presence_note": "CountSet with true SET semantics only (presence_native=True here is revoked to False if positions_have_repeats or bag occurrence demand is set).",
    },
    "presence.popcount_1d": {
        "approximate": False, "exact_domain": True, "presence_native": True,
        "physical_cap": "presence.popcount_1d",
        "error_per_step": Fraction(0), "error_gain": Fraction(1),
        "unit_cost": Fraction(1, 10), "default_layout": "flat_1d_presence",
        "companion_presence_note": "Pure 1D presence popcount at declared grain (participant_occurrence or value_position_set — grain tag required to disambiguate count meaning).",
    },
    "pair_plane.popcount_2d": {
        "approximate": False, "exact_domain": True, "presence_native": True,
        "physical_cap": "pair_plane.popcount_2d",
        "error_per_step": Fraction(0), "error_gain": Fraction(1),
        "unit_cost": Fraction(1, 8), "default_layout": "pair_bitplane_2d",
        "companion_presence_note": "Pair-count popcount of 2D row-stride bitplane (PairAnswer::rows()) at pair grain, or BodyScratch transpose charged as temporary execution traffic — never a 1D population mask.",
    },
}

# Marginal resident bytes per retained coordinate by participation source.
# resident_presence = view/reuse of an existing resident plane -> 0 extra physical
# carrier bytes. Derived masks and gathered copies are charged explicitly (and
# CountPlanes-like derived accelerators remain optional, never truth).
PARTICIPATION_BYTES_PER_CELL = {
    "resident_presence": 0,
    "derived_mask": 1,
    "gathered_rows": 4,
}

# Explicit supported coordinate grains per physical path. A count/sum only has
# the requested meaning at a matching grain, so missing or mismatched grain
# evidence refuses admission rather than silently defaulting.
SUPPORTED_GRAINS = {
    "ndarray.sel_fold_i32": ("participant_occurrence", "value_position_set"),
    "ndarray.reduce_fn": ("participant_occurrence", "value_position_set"),
    "ndarray.gather_rows_f32": ("participant_occurrence", "value_position_set"),
    "mask_risc.count_set": ("value_position_set",),
    "presence.popcount_1d": ("participant_occurrence", "value_position_set"),
    "pair_plane.popcount_2d": ("pair_xy",),
}

_LOCK = threading.Lock()


@contextlib.contextmanager
def _carrier_scope(entries):
    with _LOCK:
        snapshot = copy.deepcopy(cp.CARRIERS)
        try:
            for key, entry in entries.items():
                cp.CARRIERS[key] = entry
            yield
        finally:
            cp.CARRIERS.clear()
            cp.CARRIERS.update(snapshot)


def _carrier_entry(path_key, participation_source, presence_native):
    spec = PHYSICAL_PATHS[path_key]
    return {
        "approximate": spec["approximate"],
        "exact_domain": spec["exact_domain"],
        "presence_native": presence_native,
        "physical_cap": spec["physical_cap"],
        "bytes_per_cell": PARTICIPATION_BYTES_PER_CELL[participation_source],
        "error_per_step": spec["error_per_step"],
        "error_gain": spec["error_gain"],
        "unit_cost": spec["unit_cost"],
    }


def _companion_checks(inp, path_key):
    """Physical seam contract checks. Return (refusals, meta, overlay_entry)."""
    spec = PHYSICAL_PATHS[path_key]
    pc = copy.deepcopy(inp.get("physical_consumer", {}))
    participation_source = pc.get("participation_source", "resident_presence")
    refusals = []
    if participation_source not in PARTICIPATION_BYTES_PER_CELL:
        refusals.append("PARTICIPATION_SOURCE_UNKNOWN")
        participation_source = "derived_mask"  # conservative non-zero charge on refusal

    layout = pc.get("layout", spec["default_layout"])
    grain = pc.get("grain")
    if not isinstance(grain, str) or not grain:
        refusals.append("GRAIN_EVIDENCE_MISSING")
        grain = SUPPORTED_GRAINS[path_key][0]
    elif grain not in SUPPORTED_GRAINS[path_key]:
        refusals.append("GRAIN_INCOMPATIBLE_WITH_PHYSICAL_PATH")
    consumer_demand = pc.get("consumer_demand") or (
        "FoldBagOccurrences" if layout == "positions_bag" else "CountPresence"
    )
    position_count = int(pc.get("position_count", inp["demand"].get("retained_coordinates", 1000)))
    needs_presence = bool(inp["demand"].get("needs_epistemic_presence", False))
    positions_have_repeats = bool(pc.get("positions_have_repeats", False))

    # Coordinate grain and buffer layout compatibility rules.
    bag_or_order_demand = consumer_demand in ("FoldBagOccurrences", "OrderedOccurrence")
    if bag_or_order_demand and layout != "positions_bag":
        code = ("GRAIN_SUBSTITUTION_BAG_FROM_DEDUP_MASK"
                if layout == "flat_1d_presence" else "BAG_DEMAND_REQUIRES_POSITIONS_LIST")
        refusals.append(code)
    if path_key == "ndarray.sel_fold_i32" and layout != "positions_bag":
        refusals.append("LAYOUT_NOT_POSITIONS_BAG")
    if path_key == "presence.popcount_1d" and layout != "flat_1d_presence":
        refusals.append("LAYOUT_NOT_FLAT_1D_PRESENCE")
    if path_key == "pair_plane.popcount_2d" and layout != "pair_bitplane_2d":
        refusals.append("LAYOUT_NOT_PAIR_BITPLANE_2D")

    execution_traffic = {
        "materializes_rows": path_key == "ndarray.gather_rows_f32",
        "temporary_scratch_bytes": 0,
        "body_scratch_transpose_bytes": 0,
        "is_resident_carrier_bytes": False,
        "note": "Execution scratch/transpose traffic is charged separately from resident carrier bytes; presence.popcount_1d over pair_bitplane_2d is rejected (2D row-stride plane is not a 1D population mask).",
    }
    if layout == "pair_bitplane_2d":
        words_per_row = int(pc.get("words_per_row", 0))
        n_rows_2d = int(pc.get("n_rows_2d", 0))
        if words_per_row <= 0 or n_rows_2d <= 0:
            refusals.append("PAIR_BITPLANE_GEOMETRY_MISSING")
        if path_key in ("ndarray.sel_fold_i32", "mask_risc.count_set", "ndarray.reduce_fn"):
            refusals.append("LAYOUT_2D_PLANE_NEEDS_EXTRACTED_POSITIONS_FOR_SEL_FOLD")
        if path_key == "presence.popcount_1d":
            refusals.append("LAYOUT_2D_ROW_STRIDE_NOT_FLAT_1D_POPULATION_MASK")
        if path_key == "pair_plane.popcount_2d" and consumer_demand != "CountPresence":
            refusals.append("PAIR_PLANE_POPCOUNT_REQUIRES_COUNT_PRESENCE_DEMAND")
        # Borrowed 2D PairAnswer plane -> BodyScratch transpose traffic (only when
        # body_pair_over transpose is requested; direct pair popcount is 0 scratch).
        if path_key == "pair_plane.popcount_2d" and pc.get("body_pair_transpose", False):
            execution_traffic["body_scratch_transpose_bytes"] = max(0, n_rows_2d) * max(0, words_per_row) * 8
    if execution_traffic["materializes_rows"]:
        row_width = int(pc.get("row_width", 1))
        execution_traffic["temporary_scratch_bytes"] = max(0, position_count) * max(1, row_width) * 4
        execution_traffic["scratch_reused_by_caller"] = bool(pc.get("scratch_reused_by_caller", False))

    # Presence-native flag is true only for pure set/presence counting: never for SumI32/CountGt, and CountSet
    # only under true set semantics (no bag repeat folding).
    presence_native = bool(spec["presence_native"])
    if path_key == "mask_risc.count_set" and (positions_have_repeats or bag_or_order_demand):
        presence_native = False
        refusals.append("PRESENCE_NATIVE_CLAIM_REQUIRES_SET_SEMANTICS")

    # Pre-fold SumI32 position-list overflow bound (SEL_SUM_I32_MAX_POSITIONS).
    fold_kind = pc.get("fold_kind", "SumI32")
    if path_key == "ndarray.sel_fold_i32" and fold_kind == "SumI32":
        if position_count > SEL_SUM_I32_MAX_POSITIONS:
            refusals.append("SEL_SUM_I32_POSITIONS_BOUND")

    # Frame / map_generation / code-epoch validation on EVERY fold (fail closed
    # when evidence missing; catches MapTable::advance_codes source bump while
    # coordinates and structural positions are unchanged).
    epoch_check = pc.get("epoch_check")
    epoch_mismatch_fields = []
    if not isinstance(epoch_check, dict):
        refusals.append("EPOCH_CHECK_EVIDENCE_MISSING")
    else:
        borrowed, live = epoch_check.get("borrowed"), epoch_check.get("live")
        if not isinstance(borrowed, dict) or not isinstance(live, dict):
            refusals.append("EPOCH_CHECK_EVIDENCE_MISSING")
        else:
            keys = set(borrowed) | set(live) | set(REQUIRED_FRAME_REVISIONS)
            for k in sorted(keys):
                if k in borrowed and k in live and borrowed[k] == live[k]:
                    continue
                epoch_mismatch_fields.append(k)
            if epoch_mismatch_fields:
                refusals.append("STALE_FRAME_EPOCH")
        expected_map_gen = epoch_check.get("map_generation")
        if expected_map_gen is None:
            refusals.append("MAP_GENERATION_EVIDENCE_MISSING")
        elif expected_map_gen != inp.get("context_identity", {}).get("map_generation"):
            refusals.append("STALE_MAP_GENERATION_TOKEN")

    # Cost evidence: default model_estimate_not_measured_runtime. measured_runtime
    # requires complete pinned hardware/occupancy/N/batch metadata AND measured cost.
    ce_in = pc.get("cost_evidence") or {}
    ce_kind = ce_in.get("kind", "model_estimate_not_measured_runtime")
    cost_evidence = {"kind": ce_kind}
    measured_ok = False
    if ce_kind == "measured_runtime":
        md = ce_in.get("metadata") or {}
        missing_md = [k for k in REQUIRED_MEASURED_METADATA if k not in md]
        wcost = ce_in.get("window_cost_measured")
        if missing_md or not isinstance(wcost, (int, float)):
            refusals.append("MEASURED_COST_METADATA_INCOMPLETE")
        else:
            measured_ok = True
            cost_evidence.update({
                "window_cost_measured": wcost,
                "metadata": {k: md[k] for k in REQUIRED_MEASURED_METADATA},
            })
    elif ce_kind != "model_estimate_not_measured_runtime":
        refusals.append("COST_EVIDENCE_KIND_UNKNOWN")
        cost_evidence["kind"] = "model_estimate_not_measured_runtime"

    meta = {
        "carrier_key": path_key,
        "physical_cap": spec["physical_cap"],
        "presence_native": presence_native,
        "companion_presence_note": spec["companion_presence_note"],
        "participation_source": participation_source,
        "grain": grain,
        "layout": layout,
        "consumer_demand": consumer_demand,
        "position_count": position_count,
        "semantic_worlds": int(pc.get("semantic_worlds", 1)),
        "physical_tile_width": int(pc.get("physical_tile_width", 16)),
        "sel_sum_i32_max_positions": SEL_SUM_I32_MAX_POSITIONS,
        "epoch_mismatch_fields": epoch_mismatch_fields,
        "execution_traffic": execution_traffic,
        "cost_evidence": cost_evidence,
        "_measured_cost": (cost_evidence.get("window_cost_measured") if measured_ok else None),
        "_expected_map_gen_note": "semantic_worlds are logical consumer contexts and are never multiplied by padded physical_tile_width for shared resident operands.",
    }
    overlay = _carrier_entry(path_key, participation_source, presence_native)
    return refusals, meta, overlay


def _run_one_candidate(inp):
    candidate_carrier = inp["demand"]["candidate_carrier"]
    clean_inp = copy.deepcopy(inp)
    clean_inp.pop("physical_consumer", None)

    if candidate_carrier in cp.CARRIERS and candidate_carrier not in PHYSICAL_PATHS:
        # Legacy carrier_pass key: pure black-box pass-through, untouched model.
        report = cp.run_pass(clean_inp)
        cm = report["cost_evidence"]
        entry = {
            "carrier_key": candidate_carrier,
            "run_pass_report": report,
            "run_pass_admitted": bool(report["admitted"]),
            "companion_contract_ok": True,
            "companion_refusals": [],
            "admitted": bool(report["admitted"]),
            "presence_native": cp.CARRIERS[candidate_carrier]["presence_native"],
            "participation_source": "legacy_model",
            "grain": None,
            "layout": None,
            "semantic_worlds": None,
            "physical_tile_width": None,
            "execution_traffic": None,
            "cost_evidence": {"kind": "model_estimate_not_measured_runtime"},
            "ranking_cost": cm["total_window_cost_model"],
            "cost_basis": "model",
            "marginal_resident_bytes": cm["marginal_resident_bytes"],
        }
        return entry

    if candidate_carrier not in PHYSICAL_PATHS:
        # Unknown key: cannot pass through run_pass without fabricating a spec.
        # Represent as companion refusal with run_pass never called on invalid key.
        entry = {
            "carrier_key": candidate_carrier,
            "run_pass_report": None,
            "run_pass_admitted": False,
            "companion_contract_ok": False,
            "companion_refusals": ["UNKNOWN_PHYSICAL_CARRIER_KEY"],
            "admitted": False,
            "presence_native": False,
            "cost_evidence": {"kind": "model_estimate_not_measured_runtime"},
            "ranking_cost": None,
            "cost_basis": "none",
            "marginal_resident_bytes": None,
        }
        return entry

    refusals, meta, overlay = _companion_checks(inp, candidate_carrier)
    clean_inp["demand"]["candidate_carrier"] = candidate_carrier
    with _carrier_scope({candidate_carrier: overlay}):
        report = cp.run_pass(clean_inp)

    companion_ok = len(refusals) == 0
    admitted = bool(report["admitted"]) and companion_ok
    cm = report["cost_evidence"]
    measured_cost = meta.pop("_measured_cost")
    meta.pop("_expected_map_gen_note")
    cost_basis = "measured" if measured_cost is not None else "model"
    ranking_cost = measured_cost if measured_cost is not None else cm["total_window_cost_model"]

    entry = {
        **meta,
        "run_pass_report": report,  # exact unmodified run_pass output
        "run_pass_admitted": bool(report["admitted"]),
        "companion_contract_ok": companion_ok,
        "companion_refusals": refusals,
        "admitted": admitted,
        "ranking_cost": ranking_cost,
        "cost_basis": cost_basis,
        "marginal_resident_bytes": cm["marginal_resident_bytes"],
    }
    return entry


def rank_candidates(candidates):
    """Rank a list of candidate inputs; return pure JSON-serializable dict.

    Winner selection: only candidates with run_pass admitted AND companion
    contract ok are eligible. Ordering is (ranking_cost, marginal_resident_bytes,
    presence-native-first tie-break when epistemic presence requested, input index).
    Cost basis per candidate is explicit (`cost_basis`); when both measured and
    model candidates compete, `mixed_cost_evidence` is flagged so callers never
    mistake cross-basis comparison for like-for-like measured runtime.
    """
    entries = [_run_one_candidate(c) for c in candidates]
    eligible_indices = [i for i, e in enumerate(entries) if e["admitted"]]

    def sort_key(i):
        e = entries[i]
        needs_p = bool(candidates[i]["demand"].get("needs_epistemic_presence", False))
        p_tie = (0 if e.get("presence_native") else 1) if needs_p else 0
        return (e["ranking_cost"], e["marginal_resident_bytes"], p_tie, i)

    ranked = sorted(eligible_indices, key=sort_key)
    winner_index = ranked[0] if ranked else None
    bases = {entries[i]["cost_basis"] for i in ranked}
    return {
        "schema": SCHEMA,
        "base_pins": dict(BASE_PINS),
        "cost_evidence_default": "model_estimate_not_measured_runtime",
        "sem_phys_econ_precedence_preserved": True,
        "semantic_refusals_never_ranked_back_in": True,
        "winner_index": winner_index,
        "winner_carrier_key": entries[winner_index]["carrier_key"] if winner_index is not None else None,
        "admitted_indices_in_rank_order": ranked,
        "mixed_cost_evidence": len(bases) > 1,
        "candidates": entries,
    }


def base_physical_candidate(path_key="presence.popcount_1d", **pc_overrides):
    """Convenience builder on top of carrier_pass.base_inputs for physical paths."""
    needs_p = path_key in ("presence.popcount_1d", "mask_risc.count_set", "pair_plane.popcount_2d")
    inp = cp.base_inputs(demand={
        "candidate_carrier": path_key,
        "needs_epistemic_presence": needs_p,
    })
    inp["numerical_contract"]["exact_ordinal_arithmetic"] = True
    rev = {"source": 11, "relation_map": 3, "coordinates": 7}
    count_only = path_key in ("presence.popcount_1d", "pair_plane.popcount_2d", "mask_risc.count_set")
    pc = {
        "participation_source": "resident_presence",
        "consumer_demand": ("CountPresence" if count_only else "FoldBagOccurrences"),
        "epoch_check": {"borrowed": dict(rev), "live": dict(rev), "map_generation": 17},
    }
    if path_key == "pair_plane.popcount_2d":
        pc.update({"grain": "pair_xy", "words_per_row": 4, "n_rows_2d": 256})
    elif path_key == "mask_risc.count_set":
        pc["grain"] = "value_position_set"
    else:
        pc["grain"] = "participant_occurrence"
    pc.update(pc_overrides)
    inp["physical_consumer"] = pc
    inp["physical_capabilities"][PHYSICAL_PATHS[path_key]["physical_cap"]] = True
    return inp


def build_default_scenarios():
    a = base_physical_candidate("ndarray.sel_fold_i32")
    b = base_physical_candidate("presence.popcount_1d")
    c = base_physical_candidate("ndarray.gather_rows_f32")
    c["physical_consumer"]["participation_source"] = "gathered_rows"

    # Legacy bf16 candidate on exact money: prove economics cannot rescue it.
    sem_refuse = cp.base_inputs(
        demand={"candidate_carrier": "bf16_limb", "needs_epistemic_presence": False},
        numerical_contract={"exact_money": True, "exact_ordinal_arithmetic": False},
        resource_budget={"max_window_cost": 100000.0},
    )

    stale = base_physical_candidate("presence.popcount_1d")
    stale["physical_consumer"]["epoch_check"]["live"]["source"] += 1  # advance_codes bump

    return {
        "physical_paths_ranked": [a, b, c],
        "semantic_refusal_never_rescued_by_cost": [
            sem_refuse,
            base_physical_candidate("presence.popcount_1d"),
        ],
        "advance_codes_stale_source_refused_while_positions_unchanged": [stale, b],
    }


def main():
    parser = argparse.ArgumentParser(description="Companion carrier candidate ranking (run_pass unmodified)")
    parser.add_argument("--input", help="JSON file: list of candidates OR list of scenario objects {name, candidates}")
    parser.add_argument("--output", help="Output JSON path (default: results/carrier_ranking.json)")
    args = parser.parse_args()
    here = Path(__file__).parent
    out_path = Path(args.output) if args.output else here / "results" / "carrier_ranking.json"

    if args.input:
        payload = json.loads(Path(args.input).read_text())
        if isinstance(payload, dict) and "candidates" in payload:
            result = rank_candidates(payload["candidates"])
        elif isinstance(payload, list) and payload and isinstance(payload[0], dict) and "candidates" in payload[0]:
            result = {
                "schema": SCHEMA,
                "base_pins": dict(BASE_PINS),
                "scenarios": {
                    s["name"]: rank_candidates(s["candidates"]) for s in payload
                },
            }
        elif isinstance(payload, list):
            result = rank_candidates(payload)
        else:
            raise ValueError("unsupported --input JSON shape")
    else:
        scenarios = build_default_scenarios()
        results = {}
        for name, cands in scenarios.items():
            r = rank_candidates(cands)
            results[name] = {
                "winner_carrier_key": r["winner_carrier_key"],
                "admitted_indices_in_rank_order": r["admitted_indices_in_rank_order"],
                "mixed_cost_evidence": r["mixed_cost_evidence"],
                "per_candidate": [
                    {
                        "carrier_key": e["carrier_key"],
                        "admitted": e["admitted"],
                        "run_pass_admitted": e["run_pass_admitted"],
                        "typed_refusal_reason": (e["run_pass_report"] or {}).get("typed_refusal_reason"),
                        "companion_refusals": e["companion_refusals"],
                        "marginal_resident_bytes": e.get("marginal_resident_bytes"),
                        "ranking_cost": e["ranking_cost"],
                        "cost_basis": e["cost_basis"],
                        "cost_kind": e["cost_evidence"]["kind"],
                        "presence_native": e["presence_native"],
                    }
                    for e in r["candidates"]
                ],
            }
        result = {
            "schema": SCHEMA,
            "base_pins": dict(BASE_PINS),
            "carrier_pass_py_sha256": hashlib.sha256((here / "carrier_pass.py").read_bytes()).hexdigest(),
            "invariants": [
                "run_pass and carrier_pass.py unmodified (black-box call only).",
                "run_pass CARRIERS restored exactly after scoped overlay (lock-guarded try/finally).",
                "sem -> phys -> econ precedence intact; semantic refusals never rescued by economics.",
                "presence_native=True only for pure presence popcount / CountSet under true set semantics, never SumI32/CountGt.",
                "resident_presence participation charges 0 extra physical carrier bytes; BodyScratch transpose and gathered rows charged as temporary execution traffic, not resident carrier bytes.",
                "map/frame epoch validated per candidate before fold admission; advance_codes source revision bump refuses stale frame even when coordinates and positions are unchanged.",
                "Default cost evidence kind is model_estimate_not_measured_runtime; measured_runtime requires pinned CPU/occupancy/N/batch/commit metadata.",
            ],
            "scenarios": results,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"wrote": str(out_path), "schema": result["schema"]}, indent=2))


if __name__ == "__main__":
    main()
