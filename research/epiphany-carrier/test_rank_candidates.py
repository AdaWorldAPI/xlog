#!/usr/bin/env python3
"""Executable falsifiers for companion rank_candidates (run_pass unmodified)."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import unittest

import carrier_pass as cp
import rank_candidates as rc

HERE = Path(__file__).parent
# Pinned SHA-256 of unmodified carrier_pass.py at xlog main 9515c17f.
CARRIER_PASS_SHA256 = "f2d84fc0212c22d2d333b02a9e76c2b32a6ab9c59f6cf2fa90134812dd567bc1"


class RankCandidatesContractTests(unittest.TestCase):
    def test_01_carrier_pass_file_and_carriers_dict_never_mutated(self):
        digest = hashlib.sha256((HERE / "carrier_pass.py").read_bytes()).hexdigest()
        self.assertEqual(digest, CARRIER_PASS_SHA256)
        snapshot = copy.deepcopy(cp.CARRIERS)
        # Normal run + a run where run_pass raises mid-overlay.
        rc.rank_candidates(rc.build_default_scenarios()["physical_paths_ranked"])
        orig_run_pass = cp.run_pass

        def boom(_inp):
            raise RuntimeError("injected failure inside run_pass")

        cp.run_pass = boom
        try:
            with self.assertRaises(RuntimeError):
                rc.rank_candidates([rc.base_physical_candidate("presence.popcount_1d")])
        finally:
            cp.run_pass = orig_run_pass
        self.assertEqual(cp.CARRIERS, snapshot)
        self.assertEqual(set(cp.CARRIERS), set(snapshot))
        # Original 4 keys untouched and no physical path key leaked.
        self.assertEqual(set(snapshot), {"exact_ordinal_plane", "bf16_limb", "codec9_lane", "fpu9_lane"})

    def test_02_semantic_refusal_never_rescued_by_cost(self):
        sem_bad = cp.base_inputs(
            demand={"candidate_carrier": "bf16_limb", "needs_epistemic_presence": False},
            numerical_contract={"exact_money": True},
            resource_budget={"max_window_cost": 10**9},
        )
        good = rc.base_physical_candidate("presence.popcount_1d")
        # Force good to be expensive so naive cheapest-wins would pick sem_bad.
        good["continuation"]["state_bytes"] = 50000
        out = rc.rank_candidates([sem_bad, good])
        self.assertIsNone(out["candidates"][0]["run_pass_report"]["selected_representation"])
        self.assertTrue(out["candidates"][0]["run_pass_report"]["typed_refusal_reason"].startswith("SEMANTIC_REFUSAL:"))
        self.assertFalse(out["candidates"][0]["admitted"])
        self.assertEqual(out["winner_index"], 1)
        self.assertEqual(out["admitted_indices_in_rank_order"], [1])

    def test_03_physical_and_economic_refusals_and_all_refuse_none_winner(self):
        phys_bad = rc.base_physical_candidate("presence.popcount_1d")
        phys_bad["physical_capabilities"]["presence.popcount_1d"] = False
        econ_bad = rc.base_physical_candidate("presence.popcount_1d")
        econ_bad["resource_budget"]["max_window_cost"] = 0.000001
        out = rc.rank_candidates([phys_bad, econ_bad])
        p, e = out["candidates"]
        self.assertTrue(p["run_pass_report"]["decisions"]["semantic_sufficiency"]["ok"])
        self.assertTrue(p["run_pass_report"]["decisions"]["economic_profitability"]["ok"])
        self.assertTrue(p["run_pass_report"]["typed_refusal_reason"].startswith("PHYSICAL_CAPABILITY_UNAVAILABLE:"))
        self.assertTrue(e["run_pass_report"]["decisions"]["semantic_sufficiency"]["ok"])
        self.assertTrue(e["run_pass_report"]["typed_refusal_reason"].startswith("ECONOMIC_PROFITABILITY_REFUSAL"))
        self.assertIsNone(out["winner_index"])
        self.assertIsNone(out["winner_carrier_key"])
        self.assertEqual(out["admitted_indices_in_rank_order"], [])

    def test_04_presence_native_only_pure_set_popcount(self):
        self.assertFalse(rc.PHYSICAL_PATHS["ndarray.sel_fold_i32"]["presence_native"])
        self.assertFalse(rc.PHYSICAL_PATHS["ndarray.reduce_fn"]["presence_native"])
        self.assertTrue(rc.PHYSICAL_PATHS["presence.popcount_1d"]["presence_native"])

        sel = rc.base_physical_candidate("ndarray.sel_fold_i32")
        out = rc.rank_candidates([sel])
        self.assertTrue(out["candidates"][0]["admitted"])
        self.assertFalse(out["candidates"][0]["presence_native"])
        # If a caller demands epistemic presence from the value lane of SumI32,
        # run_pass itself refuses (no fake bridge invented by wrapper).
        sel_p = rc.base_physical_candidate("ndarray.sel_fold_i32", needs_epistemic_presence=True)
        sel_p["demand"]["needs_epistemic_presence"] = True
        out_p = rc.rank_candidates([sel_p])
        self.assertFalse(out_p["candidates"][0]["run_pass_report"]["decisions"]["semantic_sufficiency"]["ok"])
        self.assertIn("EPISTEMIC_PRESENCE_SEMANTICS_UNDEFINED",
                      out_p["candidates"][0]["run_pass_report"]["decisions"]["semantic_sufficiency"]["reasons"])

        # CountSet over repeating bag positions is NOT presence-native set count.
        cs = rc.base_physical_candidate("mask_risc.count_set",
                                        positions_have_repeats=True, position_count=4)
        out_cs = rc.rank_candidates([cs])
        e_cs = out_cs["candidates"][0]
        self.assertFalse(e_cs["presence_native"])
        self.assertIn("PRESENCE_NATIVE_CLAIM_REQUIRES_SET_SEMANTICS", e_cs["companion_refusals"])
        self.assertFalse(e_cs["admitted"])

    def test_05_grain_and_layout_law_2d_plane_and_bag_dedup(self):
        # [2,0,2,1] bag demand folds 4 times via borrowed positions: admitted.
        bag = rc.base_physical_candidate("ndarray.sel_fold_i32",
                                         position_count=4, grain="participant_occurrence")
        out_bag = rc.rank_candidates([bag])
        self.assertTrue(out_bag["candidates"][0]["admitted"])
        self.assertEqual(out_bag["candidates"][0]["position_count"], 4)

        # Dedup value-position 1D mask cannot substitute bag occurrences.
        dedup = rc.base_physical_candidate(
            "presence.popcount_1d",
            consumer_demand="FoldBagOccurrences", grain="value_position_set")
        e_dedup = rc.rank_candidates([dedup])["candidates"][0]
        self.assertIn("GRAIN_SUBSTITUTION_BAG_FROM_DEDUP_MASK", e_dedup["companion_refusals"])
        self.assertFalse(e_dedup["admitted"])

        # 2D row-stride PairAnswer plane is not a 1D flat mask nor a position list.
        plane_as_1d = rc.base_physical_candidate("presence.popcount_1d", layout="pair_bitplane_2d")
        e1 = rc.rank_candidates([plane_as_1d])["candidates"][0]
        self.assertIn("LAYOUT_2D_ROW_STRIDE_NOT_FLAT_1D_POPULATION_MASK", e1["companion_refusals"])
        self.assertFalse(e1["admitted"])

        plane_sel = rc.base_physical_candidate("ndarray.sel_fold_i32", layout="pair_bitplane_2d")
        e2 = rc.rank_candidates([plane_sel])["candidates"][0]
        self.assertIn("LAYOUT_2D_PLANE_NEEDS_EXTRACTED_POSITIONS_FOR_SEL_FOLD", e2["companion_refusals"])
        self.assertFalse(e2["admitted"])

        # Positive 2D pair-grain popcount: admitted, 0 extra resident bytes, and
        # BodyScratch transpose charged under execution traffic (not resident bytes).
        plane2d = rc.base_physical_candidate("pair_plane.popcount_2d", body_pair_transpose=True)
        e3 = rc.rank_candidates([plane2d])["candidates"][0]
        self.assertTrue(e3["admitted"])
        self.assertEqual(e3["layout"], "pair_bitplane_2d")
        self.assertEqual(e3["marginal_resident_bytes"], 0)
        self.assertEqual(e3["execution_traffic"]["body_scratch_transpose_bytes"], 256 * 4 * 8)
        self.assertFalse(e3["execution_traffic"]["is_resident_carrier_bytes"])

    def test_06_sel_sum_i32_position_bound_pre_fold(self):
        at_bound = rc.base_physical_candidate("ndarray.sel_fold_i32", position_count=rc.SEL_SUM_I32_MAX_POSITIONS)
        e_ok = rc.rank_candidates([at_bound])["candidates"][0]
        self.assertNotIn("SEL_SUM_I32_POSITIONS_BOUND", e_ok["companion_refusals"])
        over = rc.base_physical_candidate("ndarray.sel_fold_i32", position_count=(1 << 32) + 1)
        e_over = rc.rank_candidates([over])["candidates"][0]
        self.assertIn("SEL_SUM_I32_POSITIONS_BOUND", e_over["companion_refusals"])
        self.assertFalse(e_over["admitted"])

    def test_07_advance_codes_source_bump_stale_even_when_coordinates_positions_same(self):
        stale = rc.base_physical_candidate("presence.popcount_1d")
        live = stale["physical_consumer"]["epoch_check"]["live"]
        live["source"] += 1  # MapTable::advance_codes bumps source by exactly 1
        # Keep coordinates, relation_map and position_count identical; make stale cheaper.
        stale["demand"]["retained_coordinates"] = 1
        stale["physical_consumer"]["position_count"] = 1
        fresh = rc.base_physical_candidate("presence.popcount_1d")
        out = rc.rank_candidates([stale, fresh])
        e_stale = out["candidates"][0]
        self.assertEqual(e_stale["companion_refusals"], ["STALE_FRAME_EPOCH"])
        self.assertEqual(e_stale["epoch_mismatch_fields"], ["source"])
        self.assertTrue(e_stale["run_pass_admitted"])  # run_pass alone cannot see the frame
        self.assertFalse(e_stale["admitted"])
        self.assertEqual(out["winner_index"], 1)

        # Missing epoch proof fails closed; map_generation mismatch also fails.
        no_proof = rc.base_physical_candidate("presence.popcount_1d")
        del no_proof["physical_consumer"]["epoch_check"]
        self.assertIn("EPOCH_CHECK_EVIDENCE_MISSING",
                      rc.rank_candidates([no_proof])["candidates"][0]["companion_refusals"])
        bad_gen = rc.base_physical_candidate("presence.popcount_1d", epoch_check={
            "borrowed": {"source": 11, "relation_map": 3, "coordinates": 7},
            "live": {"source": 11, "relation_map": 3, "coordinates": 7},
            "map_generation": 99,
        })
        self.assertIn("STALE_MAP_GENERATION_TOKEN",
                      rc.rank_candidates([bad_gen])["candidates"][0]["companion_refusals"])
        # Missing map_generation evidence refuses even when revisions match and context differs.
        no_gen = rc.base_physical_candidate("presence.popcount_1d")
        del no_gen["physical_consumer"]["epoch_check"]["map_generation"]
        no_gen["context_identity"]["map_generation"] = 999
        e_no_gen = rc.rank_candidates([no_gen])["candidates"][0]
        self.assertIn("MAP_GENERATION_EVIDENCE_MISSING", e_no_gen["companion_refusals"])
        self.assertFalse(e_no_gen["admitted"])

    def test_08_participation_bytes_and_semantic_worlds_vs_tile_width(self):
        res = rc.base_physical_candidate("presence.popcount_1d")
        der = rc.base_physical_candidate("presence.popcount_1d", participation_source="derived_mask")
        out = rc.rank_candidates([res, der])
        self.assertEqual(out["candidates"][0]["marginal_resident_bytes"], 0)
        self.assertGreater(out["candidates"][1]["marginal_resident_bytes"], 0)

        w16_t16 = rc.base_physical_candidate("presence.popcount_1d", semantic_worlds=16, physical_tile_width=16)
        w16_t64 = rc.base_physical_candidate("presence.popcount_1d", semantic_worlds=16, physical_tile_width=64)
        o = rc.rank_candidates([w16_t16, w16_t64])["candidates"]
        self.assertEqual(o[0]["marginal_resident_bytes"], o[1]["marginal_resident_bytes"])
        self.assertEqual(o[0]["run_pass_report"]["cost_evidence"]["total_window_cost_model"],
                         o[1]["run_pass_report"]["cost_evidence"]["total_window_cost_model"])
        self.assertEqual(o[1]["semantic_worlds"], 16)
        self.assertEqual(o[1]["physical_tile_width"], 64)

        # Gather path materializes rows into temporary scratch (0 claimed resident bytes does NOT hide it).
        g = rc.base_physical_candidate("ndarray.gather_rows_f32", position_count=64, row_width=8)
        eg = rc.rank_candidates([g])["candidates"][0]
        self.assertTrue(eg["execution_traffic"]["materializes_rows"])
        self.assertEqual(eg["execution_traffic"]["temporary_scratch_bytes"], 64 * 8 * 4)

    def test_09_measured_cost_evidence_metadata_gate_and_mixed_flag(self):
        default_c = rc.base_physical_candidate("presence.popcount_1d")
        e_def = rc.rank_candidates([default_c])["candidates"][0]
        self.assertEqual(e_def["cost_evidence"]["kind"], "model_estimate_not_measured_runtime")
        self.assertEqual(e_def["cost_basis"], "model")
        self.assertEqual(e_def["run_pass_report"]["cost_evidence"]["kind"], "model_estimate_not_measured_runtime")

        bad_md = rc.base_physical_candidate("presence.popcount_1d", cost_evidence={
            "kind": "measured_runtime", "window_cost_measured": 0.001,
            "metadata": {"cpu_tier": "AMD EPYC AVX-512", "n": 65536},  # missing occupancy, batch_mode, pinned_commit
        })
        e_bad = rc.rank_candidates([bad_md])["candidates"][0]
        self.assertIn("MEASURED_COST_METADATA_INCOMPLETE", e_bad["companion_refusals"])
        self.assertFalse(e_bad["admitted"])

        good_meas = rc.base_physical_candidate("presence.popcount_1d", cost_evidence={
            "kind": "measured_runtime", "window_cost_measured": 0.001,
            "metadata": {
                "cpu_tier": "SYNTHETIC_UNIT_TEST_FIXTURE_NOT_MEASURED", "occupancy": 1.0, "n": 65536,
                "batch_mode": "batch_1", "pinned_commit": "463b01e26f624d4d6a70935cd52388ee6f0a2ad3",
            },
        })
        model_slower = rc.base_physical_candidate("presence.popcount_1d")
        out = rc.rank_candidates([model_slower, good_meas])
        self.assertEqual(out["winner_index"], 1)
        self.assertEqual(out["candidates"][1]["cost_basis"], "measured")
        self.assertTrue(out["mixed_cost_evidence"])

    def test_10_legacy_carrier_passthrough_and_unknown_key_and_json(self):
        legacy = cp.base_inputs()  # exact_ordinal_plane
        unknown = copy.deepcopy(legacy)
        unknown["demand"]["candidate_carrier"] = "not_a_real_carrier"
        out = rc.rank_candidates([legacy, unknown])
        self.assertTrue(out["candidates"][0]["admitted"])
        self.assertEqual(out["candidates"][0]["participation_source"], "legacy_model")
        self.assertFalse(out["candidates"][1]["admitted"])
        self.assertIsNone(out["candidates"][1]["run_pass_report"])
        self.assertEqual(out["candidates"][1]["companion_refusals"], ["UNKNOWN_PHYSICAL_CARRIER_KEY"])
        # Whole result JSON round-trips and is deterministic.
        s1 = json.dumps(out, sort_keys=True)
        out2 = rc.rank_candidates([legacy, unknown])
        self.assertEqual(s1, json.dumps(out2, sort_keys=True))

    def test_11_tie_break_prefers_presence_native_for_epistemic_demand(self):
        # Two presence-native paths with identical costs -> deterministic input order.
        a = rc.base_physical_candidate("mask_risc.count_set")
        b = rc.base_physical_candidate("presence.popcount_1d")
        for c in (a, b):
            c["demand"]["queries_per_window"] = 0
            c["demand"]["retained_coordinates"] = 0
        out = rc.rank_candidates([b, a])
        self.assertEqual(out["candidates"][0]["presence_native"], True)
        self.assertEqual(out["admitted_indices_in_rank_order"], [0, 1])

    def test_12_explicit_grain_validation_and_no_fabricated_measured_json(self):
        wrong_g = rc.base_physical_candidate("pair_plane.popcount_2d", grain="participant_occurrence")
        e_wrong = rc.rank_candidates([wrong_g])["candidates"][0]
        self.assertIn("GRAIN_INCOMPATIBLE_WITH_PHYSICAL_PATH", e_wrong["companion_refusals"])
        self.assertFalse(e_wrong["admitted"])

        missing_g = rc.base_physical_candidate("presence.popcount_1d")
        del missing_g["physical_consumer"]["grain"]
        e_missing = rc.rank_candidates([missing_g])["candidates"][0]
        self.assertIn("GRAIN_EVIDENCE_MISSING", e_missing["companion_refusals"])
        self.assertFalse(e_missing["admitted"])

        ok_support = rc.base_physical_candidate("presence.popcount_1d", grain="value_position_set")
        self.assertTrue(rc.rank_candidates([ok_support])["candidates"][0]["admitted"])

        # Published default results JSON must contain only model cost evidence,
        # never a synthetic measured_runtime record. (File is regenerated by
        # `python3 rank_candidates.py`; checked here after default build too.)
        rc.build_default_scenarios()
        text = (HERE / "results" / "carrier_ranking.json").read_text()
        self.assertNotIn('"kind": "measured_runtime"', text)
        self.assertNotIn('"cost_kind": "measured_runtime"', text)
        for scen in rc.build_default_scenarios().values():
            for c in scen:
                kind = c.get("physical_consumer", {}).get("cost_evidence", {}).get("kind")
                self.assertNotEqual(kind, "measured_runtime")


if __name__ == "__main__":
    unittest.main(verbosity=2)
