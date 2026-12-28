"""Amendment: Absolute causal properties as the resident basis — quantitative model & counterexamples.

Budget: 512-byte SoA record, 32 lanes -> 16 nominal bytes per lane.
A lane holding BF16 (2B) payload may still need origin/presence/limb sidecars;
we parametrize bytes_per_lane explicitly and check both budget and numerical contract.
Multiplicity is coordinate addressing; nothing here uses bag counts as authority.
"""
import json
import math
import numpy as np

def H2(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


def r2_score(y, pred):
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / ss_tot


def run():
    out = {}
    # --- SoA byte budget ---
    # 512 B, 32 lanes -> 16 B/lane. If property lane = BF16 value (2B) + 2B precision/origin tag = 4B -> up to 128 such packed properties by raw bytes,
    # but the stated SoA shape is 32 lanes -> k_max_lanes = 32. Report both constraints explicitly.
    out["soa_byte_budget"] = {
        "bytes": 512, "lanes": 32, "nominal_bytes_per_lane": 512 // 32,
        "lane_count_cap": 32,
        "rule": "k must satisfy k <= 32 lane slots AND sum(property lane bytes) <= 512; fitting bytes says nothing about whether BF16 precision satisfies the numerical contract",
    }

    # --- Factorizable field vs independent residual field ---
    rng = np.random.default_rng(777)
    M_owners, N_rel = 200, 20000
    owner_prop = rng.uniform(0.5, 2.0, size=(M_owners, 3))  # k=3 intrinsic properties per owner
    rel_geom = rng.uniform(0.5, 2.0, size=(N_rel, 3))       # edge tenant geometry (3 coords)
    owner_idx = rng.integers(0, M_owners, size=N_rel)
    # storm-like field: observation is inner product of owner intrinsic params and relationship geometry (dot of k=3) + tiny noise
    geom_for_rel = rel_geom[:, :]  # registered behaviour: dot(k owner props, edge geometry) via relative angular/frame law
    noise = rng.normal(0, 0.02, size=N_rel)
    field_factor = np.sum(owner_prop[owner_idx] * geom_for_rel, axis=1) + noise
    pred_from_soa = np.sum(owner_prop[owner_idx] * geom_for_rel, axis=1)
    r2_factor = r2_score(field_factor, pred_from_soa)
    resid_density_factor = float(np.mean(np.abs(field_factor - pred_from_soa) > 0.05))
    # independent residual field: observations independent of owner properties
    field_indep = rng.normal(0, 1, size=N_rel)
    r2_indep = r2_score(field_indep, np.broadcast_to(np.mean(field_indep), field_indep.shape))

    # Byte comparison (declared sizes: edge materialized b_edge=8B value + 4B addr? Keep value bytes + coordinate lanes explicit)
    b_mat_per_edge = 8  # materialized value per participating relationship (coordinates addressed by lanes already resident)
    # Virtual storage: SoA properties stored ONCE per owner: k * 16B per owner (32-lane row padded to 512B if fixed record size!):
    soa_fixed_record_bytes = 512 * M_owners
    soa_packed_k_bytes = M_owners * 3 * 8  # 3 f64 intrinsic properties packed = 4,800 B (note fixed 512B row reserves whole block)
    resid_factor_entries = int(np.sum(np.abs(field_factor - pred_from_soa) > 0.05))
    resid_factor_bytes = resid_factor_entries * (4 + 8)  # coordinate index u32 + f64 residual per exception
    mat_total_bytes = N_rel * b_mat_per_edge
    virt_total_bytes_fixed_soa = soa_fixed_record_bytes + resid_factor_bytes
    virt_total_bytes_packed = soa_packed_k_bytes + resid_factor_bytes
    # In independent case: residual list holds ~all N positions (residual density -> 1)
    resid_indep_entries = N_rel  # uncompressible without owner causes
    indep_virt_bytes = soa_packed_k_bytes + resid_indep_entries * 12
    out["factor_vs_residual_storage"] = {
        "k_owner_properties": 3, "M_owners": M_owners, "N_relationships": N_rel,
        "r2_factorizable_field": r2_factor,
        "residual_density_factorizable": resid_density_factor,
        "r2_independent_field": r2_indep,
        "materialized_field_bytes": mat_total_bytes,
        "soa_virtual_fixed_512B_records_bytes": virt_total_bytes_fixed_soa,
        "soa_virtual_packed_k_properties_bytes": virt_total_bytes_packed,
        "independent_field_virtual_storage_bytes": indep_virt_bytes,
        "marginal_byte_only_fanout_thresholds": {"fixed_512B_row_over_8B_value": 64, "packed_24B_3x_f64_over_8B_value": 3, "scope": "before residual bytes and ignoring metadata; charge only marginal bytes a consumer actually causes to be resident (CR-074)"},
        "lesson": "fixed 512B SoA rows amortize only above marginal byte fan-out N/M > 64 vs 8B values (at 24 packed B the marginal ratio is N/M > 3). This is a marginal-byte threshold before residual bytes, NOT a universal SoA rule. Storing packed k properties once per owner (4.8KB) is the causal-core size; residual bytes are charged separately. Sufficiency itself is governed by intervention distinguishability (sufficiency.py), never R² alone (CR-074).",
    }

    # --- Cost crossover with uses-per-change q and change rate lambda ---
    # Costs in units: C_der per addressed read derivation = 3.0, C_read maintained = 0.2; C_maint_mat per change touching fraction rho_m = 0.2 -> N*rho*0.5 units; C_maint_virt ~ 0 (causes stored once, invalidation by coordinate mask only, small fixed check)
    lam = 1.0
    c_der, c_read = 3.0, 0.2
    rho_change = 0.05
    c_maint_mat = N_rel * rho_change * 0.5
    # Clean breakeven: total cost per change for maintained materialized field is
    # C_maint_mat + q*C_read_per_query vs pure on-demand q*C_der_per_query.
    table = {}
    for regime, m_touch in (("local_delta_touch_5pct", 0.05), ("cascade_wide_touch_60pct", 0.6)):
        cm = N_rel * m_touch * 0.5
        table[regime] = {}
        for d_frac in (0.01, 0.1, 1.0):
            q_star = cm / (N_rel * d_frac * (c_der - c_read))
            table[regime][f"demand_frac_{d_frac}"] = {
                "maintain_cost_per_change": cm,
                "cost_per_query_derive": N_rel * d_frac * c_der,
                "cost_per_query_read_materialized": N_rel * d_frac * c_read,
                "breakeven_uses_per_change_q_star": q_star,
            }
    out["cost_crossover"] = { "table": table, "interpretation": "q < q* (few reads per invalidating change) -> derive virtually from SoA causes on demand (field never materializes); q > q* -> materialize/maintain once for many reads. q* is independent of lambda when q is measured as uses-per-change."}

    # --- Counterexample 2: sparse high-rank residual (identity key-join permutation matrix) ---
    n_id = 64
    perm = np.eye(n_id)[rng.permutation(n_id)]  # permutation matrix: rank 64, sparse with 64 nonzeros out of 4096
    rank_perm = int(np.linalg.matrix_rank(perm))
    # low-rank r=8 best approximation (SVD) error vs sparse list of 64 exceptions
    U, s, Vt = np.linalg.svd(perm)
    approx8 = (U[:, :8] * s[:8]) @ Vt[:8, :]
    rel_err_rank8 = float(np.linalg.norm(perm - approx8) / np.linalg.norm(perm))
    nonzero_resid = int(np.count_nonzero(perm))
    out["counterexample_sparse_high_rank_residual"] = {
        "residual_matrix_rank": rank_perm, "nonzeros": nonzero_resid, "matrix_cells": n_id * n_id,
        "rank8_factor_approx_relative_error": rel_err_rank8,
        "sparse_edge_tenant_list_entries": nonzero_resid,
        "conclusion": "a sparse but high-rank residual (identity/permutation join) cannot be absorbed into k small SoA factor lanes (rank-8 SVD relative error measured in this run: 0.9354), yet its sparse edge-tenant list is tiny (64 entries). SoA absolute properties and edge-tenant sparse residuals are complementary, never substitutes for each other.",
    }

    # --- Counterexample 3: context/frame rebase with zero row changes ---
    # physical positions x = [0.5, 1.3]; origin A=10, residuals delta = x - A = [-9.5, -8.7]
    x_true = np.array([0.5, 1.3])
    A_old = 10.0
    A_new = 5.0
    delta_new = x_true - A_new  # [-4.5, -3.7]
    threshold = 1.0
    truth_guard = [bool(v) for v in (x_true > threshold)]  # [False, True]
    # stale guard: cached shift (x_est = delta_new + A_old) because origin tag ignored
    stale_guard = [bool(v) for v in ((delta_new + A_old) > threshold)]  # [True, True]
    # context-keyed guard: origin A_new is part of consumer context key, invalidates cached shift -> x_est = delta_new + A_new
    context_guard = [bool(v) for v in ((delta_new + A_new) > threshold)]
    assert stale_guard != truth_guard and context_guard == truth_guard
    out["counterexample_context_rebase_zero_row_changes"] = {
        "truth_guard": truth_guard, "row_only_stale_guard": stale_guard, "context_keyed_guard": context_guard,
        "conclusion": "owner intrinsic properties can stay identical while reference frame/origin changes; row-only guards miss zero-row context changes (CR-073 Stage V). Presence/plane validity and registered behaviour must key on (origin, frame, scale, basis) context, not only on row delta.",
    }

    # --- Counterexample 4: BF16 SoA lane fits bytes but breaks exact ledger money ---
    money_max = 4079491441.87
    money_bf16 = float(bf16_scalar(money_max))
    out["counterexample_bf16_precision_on_exact_money"] = {
        "exact_minor_units_float": money_max, "bf16_lane_value": money_bf16, "abs_error": abs(money_bf16 - money_max),
        "conclusion": "fits a 2B BF16 SoA lane, fails exact minor-unit accounting by millions; EXO-657 measured 669/36,682 real lines overflow i32 and solved exact money with two i32 limbs + GroupSumI32 (never BF16). Lane byte-fit never overrides numerical contract.",
    }

    # --- Counterexample 5: basis mismatch (Odoo SourceBasis lesson) ---
    # Two bases use overlapping integer local coordinates with different meaning: odoo:3 = account 17, intake:3 = currency 5
    # Coordinate-only join ignoring basis tag creates false participation; basis-qualified coordinate (basis_id, local_pos) separates them.
    odoo_coord = (0, 3)   # basis 0 = odoo:
    intake_coord = (1, 3) # basis 1 = intake:
    unqualified_join_matches = odoo_coord[1] == intake_coord[1]
    qualified_join_matches = odoo_coord == intake_coord
    assert unqualified_join_matches and not qualified_join_matches
    out["counterexample_basis_mismatch"] = {
        "unqualified_numeric_coordinate_matches_falsely": unqualified_join_matches,
        "basis_qualified_coordinate_matches": qualified_join_matches,
        "conclusion": "SoA coordinates must live under a declared basis/codebook epoch; joining raw position numbers across bases creates false participation (mirrors EXO-657 SourceBasis refusal).",
    }

    # --- CR-005 change-naming entropy bound check ---
    ent = {}
    for rho in (0.001, 0.05, 0.2, 0.5):
        ent[f"{rho}"] = {"H_bits_per_entry": H2(rho), "dense_bitmap_bits_per_entry": 1.0, "ratio_entropy_to_bitmap": H2(rho)}
    assert abs(H2(0.001) - 0.0113) < 1e-3 and abs(H2(0.05) - 0.286) < 1e-3
    out["change_naming_entropy_bound"] = {"table": ent, "interpretation": "Minimum bits per entry to name a changed subset of density rho is binary entropy H(rho) — reproduces CR-005's 0.011 / 0.29 / 0.72 figures. At rho near 0.5 naming changes costs ~1 bit/entry, so a sparse change stream stops beating a bitmap/refresh on location naming alone; deltas pay only when rho is small OR values are cheaper to re-derive than to read."}
    return out


def bf16_scalar(x):
    a = np.float32(x)
    u = a.view(np.uint32)
    r = (u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return float(r.view(np.float32))

if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
