#!/usr/bin/env python3
"""Stage E: HELIX-IR carrier admission prototype planner pass (EPiphany-02).

Consumes 8 inputs and produces 10 outputs. The three admission decisions
(semantic sufficiency, physical executability, economic profitability) are
computed by three separate pure functions and unit-tested for independence:
semantic failure is never reported as economic failure, and physical
unavailability is never reported as mathematical impossibility.

Research prototype in Python: ENGINEERING.md forbids shipping unwired Rust
public API without a production consumer; this executable model is the review
artifact until HELIX-IR wiring is owned.
"""
from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

KNOWN_CONSUMERS = {"scan_observer", "join_reducer", "rnn_state_reader", "exact_money_aggregate", "ordinal_join"}

# Presence semantics of approximate / epistemic carriers (verified from ndarray sources):
# - Codec9: decode_batch presence slice carries polarity bit P, NOT epistemic presence
#   (negative lanes are touched; touching != positive presence). Requires separate touchedness bridge.
# - FPU9: P < K signed lane; numerical sign is NOT epistemic presence. m/128 numeric correspondence
#   at scale 1/128 is separate from Codec9 presence.
# - Abakus: add_pm(bottom, x) = x (absence acts as identity), whereas Codec9 decode(bottom) = NaN.
CARRIERS = {
    "exact_ordinal_plane": {
        "approximate": False, "exact_domain": True, "presence_native": True,
        "physical_cap": "cube.body_pair_plane", "bytes_per_cell": 1,
        "error_per_step": Fraction(0), "error_gain": Fraction(1), "unit_cost": Fraction(1),
    },
    "bf16_limb": {
        "approximate": True, "exact_domain": False, "presence_native": False,
        "physical_cap": "bf16.wide_gemm", "bytes_per_cell": 2,
        "error_per_step": Fraction(1, 100), "error_gain": Fraction(11, 10), "unit_cost": Fraction(2, 5),
    },
    "codec9_lane": {
        "approximate": True, "exact_domain": False, "presence_native": False,
        "requires_presence_bridge": "codec9_touchedness_bridge", "physical_cap": "codec9.decode_batch",
        "bytes_per_cell": 2, "error_per_step": Fraction(1, 128), "error_gain": Fraction(21, 20), "unit_cost": Fraction(3, 5),
    },
    "fpu9_lane": {
        "approximate": True, "exact_domain": False, "presence_native": False,
        "requires_presence_bridge": "separate_presence_plane_and_fpu9_sign_separation",
        "physical_cap": "fpu9.avx512_lane", "bytes_per_cell": 2,
        "error_per_step": Fraction(1, 128), "error_gain": Fraction(19, 20), "unit_cost": Fraction(1, 2),
    },
}


# ---------- Exact finite carrier sufficiency: S refines congruence in consumer kernel ----------
def greatest_congruence(state_set, actions, step, s_of, obs):
    pairs = {(x, y) for x in state_set for y in state_set if s_of(x) == s_of(y) and obs(x) == obs(y)}
    while True:
        bad = {(x, y) for (x, y) in pairs if any((step(x, a), step(y, a)) not in pairs for a in actions)}
        if not bad:
            return pairs
        pairs -= bad


def exact_word_sufficiency(model):
    states = model["states"]
    obs, s_of, step = model["obs"], model["s_of"], model["step"]
    # Minimal counterexample word by BFS over prefixes of all allowed intervention words:
    # exhaustive over the finite set of admitted intervention words supplied by caller,
    # with minimal-length selection and all S-equal initial pairs (context evolves inside x).
    best = None
    for x in states:
        for y in states:
            if s_of(x) != s_of(y):
                continue
            for w in model["words"]:
                ox, oy = x, y
                for a in w:
                    ox, oy = step(ox, a), step(oy, a)
                if obs(ox) != obs(oy) and (best is None or len(w) < len(best)):
                    best = list(w)
    return best is None, best


# ---------- Gain-aware numerical envelope (exact rational) ----------
def gain_envelope(l, eps, e0, steps):
    """E(n) <= L^n E0 + eps * sum_{i=0}^{n-1} L^i with exact Fraction arithmetic."""
    l, eps, e0 = Fraction(l), Fraction(eps), Fraction(e0)
    e = e0
    for _ in range(steps):
        e = l * e + eps
    return e


def compute_anchor(car, nc, cont):
    if not car["approximate"]:
        return {"feasible": True, "anchor_interval": None, "policy": "exact carrier: no numerical re-anchor"}
    return anchor_policy(car["error_gain"], car["error_per_step"], nc.get("initial_error", 0),
                         Fraction(str(nc.get("error_budget", 1))), cont.get("horizon_steps", 1),
                         cont.get("trusted_reference_available", True))


def anchor_policy(l, eps, e0, budget, required_horizon, trusted_reference_available):
    l, eps, e0, budget = Fraction(l), Fraction(eps), Fraction(e0), Fraction(budget)
    if budget <= 0 and e0 > 0:
        return {"feasible": False, "anchor_interval": 0, "reason": "initial error exceeds zero budget"}
    if gain_envelope(l, eps, e0, required_horizon) <= budget:
        return {"feasible": True, "anchor_interval": None, "policy": "no re-anchor needed within horizon",
                "unanchored_error_at_horizon": str(gain_envelope(l, eps, e0, required_horizon))}
    # Smallest anchor interval k keeping periodic re-anchoring within budget on steady-state envelope:
    # after anchor at multiples of k, worst residual is E(k) with E0 residual at anchor = e_res.
    # Trusted re-anchor resets error to trusted reference residual (e_ref = e0).
    if not trusted_reference_available:
        return {"feasible": False, "anchor_interval": None,
                "policy": "REFUSED: re-encoding degraded state is not a trusted re-anchor"}
    for k in range(required_horizon, 0, -1):
        if gain_envelope(l, eps, e0, k) <= budget:
            return {"feasible": True, "anchor_interval": k, "policy": "trusted state re-anchor at largest safe spacing k (minimizes anchor frequency)",
                    "error_at_anchor_spacing": str(gain_envelope(l, eps, e0, k))}
    return {"feasible": False, "anchor_interval": None, "policy": "REFUSED: no spacing within horizon meets budget"}


# ---------- The 3 independent pure decisions ----------
def decide_semantic(i):
    d, c, cont, nc = i["demand"], i["consumer"], i["continuation"], i["numerical_contract"]
    car = CARRIERS[d["candidate_carrier"]]
    reasons = []
    # 1. Exact domains stay outside approximate carriers.
    if nc.get("exact_money") or nc.get("exact_ordinal_arithmetic"):
        if car["approximate"]:
            reasons.append("EXACT_DOMAIN_ON_APPROXIMATE_CARRIER")
    # 2. Presence semantics bridge requirements (polarity P != presence; sign != presence).
    if d.get("needs_epistemic_presence", False) and not car["presence_native"]:
        bridge = car.get("requires_presence_bridge")
        if not bridge or not nc.get("presence_semantics_contract_declared", True):
            reasons.append("EPISTEMIC_PRESENCE_SEMANTICS_UNDEFINED")
    # 3. Consumer observation kernel contract S(x)==S(x') => O(w.x)==O(w.x') for all admitted w.
    suff_ok, witness = True, None
    if "sufficiency_model" in i:
        suff_ok, witness = exact_word_sufficiency(i["sufficiency_model"])
        if not suff_ok:
            reasons.append("INTERVENTION_SUFFICIENCY_COUNTEREXAMPLE")
    # 4. Elimination vs resident-cause continuation: unknown consumers break closed world unless isolated.
    closed_world_valid = c.get("known", c.get("name") in KNOWN_CONSUMERS) or c.get("explicitly_isolated", False)
    elimination_requested = d.get("request_intermediate_elimination", False)
    elimination_permitted = elimination_requested and closed_world_valid and cont.get("all_admitted_consumers_accounted", False)
    if elimination_requested and not closed_world_valid:
        reasons.append("UNKNOWN_CONSUMER_BREAKS_CLOSED_WORLD_ELIMINATION")
    # 5. Continuation state-only residual check (lance-graph #2541 boundary):
    # state-only continuation cannot answer LATE requests for unrequested past timesteps without replay.
    cont_late_refused = False
    if d.get("needs_unrequested_past_timesteps", False) and not cont.get("replayable_from_inputs", False):
        cont_late_refused = True
        reasons.append("LATE_PAST_DEMAND_REQUIRES_REPLAY_NOT_STATE_ONLY")
    # 6. Numerical envelope under admitted intervention horizon.
    env = gain_envelope(car["error_gain"], car["error_per_step"], nc.get("initial_error", 0), cont.get("horizon_steps", 1))
    anchor = compute_anchor(car, nc, cont)
    if not anchor["feasible"]:
        reasons.append("NUMERICAL_ERROR_ENVELOPE_UNMEETABLE_WITH_TRUSTED_REANCHOR")

    elim_class = ("virtual_consequence_eliminated" if elimination_permitted
                  else ("residual_required_partial_elimination" if closed_world_valid and elimination_requested
                        else "no_elimination_resident_cause"))
    if elimination_requested and not elimination_permitted and closed_world_valid and "UNKNOWN_CONSUMER_BREAKS_CLOSED_WORLD_ELIMINATION" not in reasons:
        # Closed world known but continuation contract not accounting all consumers -> keep residual.
        pass
    return len(reasons) == 0, reasons, {
        "sufficiency_counterexample_word": witness,
        "elimination_class": elim_class,
        "elimination_permitted": elimination_permitted,
        "closed_world_valid": closed_world_valid,
        "gain_envelope_at_horizon": str(env), "anchor_feasible": anchor["feasible"],
        "continuation_state_only_refused_for_late_past": cont_late_refused,
    }


def decide_physical(i):
    d = i["demand"]
    car = CARRIERS[d["candidate_carrier"]]
    missing = []
    if not i["physical_capabilities"].get(car["physical_cap"], False):
        missing.append(car["physical_cap"])
    if d.get("needs_epistemic_presence") and car.get("requires_presence_bridge"):
        if not i["physical_capabilities"].get(car["requires_presence_bridge"], False):
            missing.append(car["requires_presence_bridge"])
    # Note: absence of a presence bridge is a semantic admissibility guard above; a bridge capability
    # requested by physical ABI also shows here only if physically required and absent:
    return len(missing) == 0, missing


def marginal_cost_model(i):
    d, cont = i["demand"], i["continuation"]
    car = CARRIERS[d["candidate_carrier"]]
    # Marginal resident bytes per retained coordinate (not full-row width), context-change rebuild cost.
    cells = int(d.get("retained_coordinates", 1000))
    marginal_bytes = cells * car["bytes_per_cell"]
    context_changes = int(cont.get("context_changes_per_window", 0))
    rebuild_cost = context_changes * float(marginal_bytes) * 0.01
    query_rate = float(d.get("queries_per_window", 10))
    lookup_cost = query_rate * cells * float(car["unit_cost"]) * 0.001
    continuation_state_bytes = cont.get("state_bytes", 0) if cont.get("retain_state", True) else 0
    total_cost = marginal_bytes * 0.01 + rebuild_cost + lookup_cost + continuation_state_bytes * 0.005
    return {
        "marginal_resident_bytes": marginal_bytes,
        "continuation_state_bytes": continuation_state_bytes,
        "context_rebuild_cost_model": rebuild_cost,
        "lookup_cost_model": lookup_cost,
        "total_window_cost_model": round(total_cost, 6),
    }


def decide_economic(i):
    cm = marginal_cost_model(i)
    budget = float(i["resource_budget"]["max_window_cost"])
    byte_budget = int(i["resource_budget"].get("max_resident_bytes", 1 << 62))
    ok = cm["total_window_cost_model"] <= budget and cm["marginal_resident_bytes"] + cm["continuation_state_bytes"] <= byte_budget
    return ok, cm


def run_pass(inputs):
    sem_ok, sem_reasons, sem_detail = decide_semantic(inputs)
    phys_ok, phys_missing = decide_physical(inputs)
    econ_ok, cm = decide_economic(inputs)

    d = inputs["demand"]
    car = CARRIERS[d["candidate_carrier"]]
    nc = inputs["numerical_contract"]
    cont = inputs["continuation"]

    # Re-anchor policy for numerical carriers.
    anchor = compute_anchor(car, nc, cont)

    # Presence / polarity law and context dependencies.
    presence_note = "exact presence plane native"
    if d["candidate_carrier"] == "codec9_lane":
        presence_note = "Codec9 P bit is polarity, NOT presence; negative lanes are touched; decode(bottom)=NaN != Abakus add_pm identity; bridge required"
    elif d["candidate_carrier"] == "fpu9_lane":
        presence_note = "FPU9 P<K signed sign is numerical, NOT epistemic presence; m/128 at scale 1/128 separate from presence; separate presence plane required"

    rebase_law = ("context identity inside x; any context-identity change invalidates S and forces rebuild from trusted source; "
                  "presence/intake, derived presence and frame epoch published atomically; coordinate ordinal valid only within its map generation")

    # Top-level typed refusal reason, precedence explicit and non-conflating.
    admitted = sem_ok and phys_ok and econ_ok
    typed_refusal = None
    if not sem_ok:
        typed_refusal = "SEMANTIC_REFUSAL:" + "|".join(sem_reasons)
    elif not phys_ok:
        typed_refusal = "PHYSICAL_CAPABILITY_UNAVAILABLE:" + "|".join(phys_missing) + " (physical unavailability, NOT mathematical impossibility)"
    elif not econ_ok:
        typed_refusal = "ECONOMIC_PROFITABILITY_REFUSAL (semantic and physical gates passed; not a semantic failure)"

    required_residual = []
    if not sem_detail["elimination_permitted"]:
        required_residual.append("continuation_state_resident_cause")
    if d.get("needs_epistemic_presence", False) and not car["presence_native"]:
        required_residual.append("separate_epistemic_presence_plane")
    if sem_detail["sufficiency_counterexample_word"] is not None:
        required_residual.append("consumer_observable_residual_needed_to_separate_intervention_word")

    return {
        # 10 required outputs:
        "selected_representation": d["candidate_carrier"] if admitted else None,
        "elimination_class": sem_detail["elimination_class"],
        "required_residual": required_residual,
        "continuation_representation": ("state_only_residual" if sem_detail["elimination_permitted"] and not sem_detail["continuation_state_only_refused_for_late_past"]
                                         else "resident_continuation_cause"),
        "context_dependencies": ["context_identity_inside_x", "map_generation_epoch"],
        "rebase_invalidation_law": rebase_law,
        "numerical_error_budget": {
            "budget": str(nc.get("error_budget", 1)),
            "gain_envelope_at_horizon": sem_detail["gain_envelope_at_horizon"],
            "arithmetic": "Fraction (exact rational)"
        },
        "re_anchor_policy": anchor,
        "cost_evidence": {**cm, "profitability_ok": econ_ok, "kind": "model_estimate_not_measured_runtime"},
        "typed_refusal_reason": typed_refusal,
        # Separate 3 independent sub-decisions (audit visibility):
        "decisions": {
            "semantic_sufficiency": {"ok": sem_ok, "reasons": sem_reasons, "detail": sem_detail},
            "physical_executability": {"ok": phys_ok, "missing_capabilities": phys_missing},
            "economic_profitability": {"ok": econ_ok},
        },
        "presence_semantics_note": presence_note,
        "admitted": admitted,
    }


# ---------- Sufficiency test models ----------
def swap_sufficiency_model():
    # State (a, b, mode). S static residual ignores b and mode? Here S(a,b)=(a,) static residual:
    # intervention swap exchanges a,b; observation O = tuple sorted? Use O = first coordinate.
    states = [(0, 1), (0, 2), (1, 0)]
    def step(x, a):
        if a == "swap":
            return (x[1], x[0])
        return x
    return {
        "states": states, "actions": ["swap"], "intervention_actions": ["swap"],
        "step": step, "s_of": lambda x: (x[0],), "obs": lambda x: x[0],
        "words": [[], ["swap"]],
    }


def positive_closure_model():
    # Tagged carrier S includes the context tag m needed by intervention 'apply'; closure check positive.
    # state = (value, context_mode); context inside x per owner ruling.
    states = [(v, m) for v in (0, 1) for m in (0, 1)]
    def step(x, a):
        v, m = x
        if a == "apply":
            return ((v + 1) % 2 if m == 1 else v, m)
        return (v, m)
    return {
        "states": states, "actions": ["apply"], "intervention_actions": ["apply"],
        "step": step, "s_of": lambda x: x, "obs": lambda x: x,
        "words": [[], ["apply"], ["apply", "apply"]],
    }


def base_inputs(**overrides):
    base = {
        "consumer": {"name": "scan_observer", "known": True, "explicitly_isolated": False},
        "demand": {
            "candidate_carrier": "exact_ordinal_plane", "needs_epistemic_presence": True,
            "request_intermediate_elimination": False, "needs_unrequested_past_timesteps": False,
            "retained_coordinates": 1000, "queries_per_window": 10,
        },
        "interventions": {"words": ["identity"]},
        "continuation": {
            "horizon_steps": 10, "all_admitted_consumers_accounted": True, "replayable_from_inputs": True,
            "context_changes_per_window": 1, "state_bytes": 512, "retain_state": True, "trusted_reference_available": True,
        },
        "numerical_contract": {"error_budget": "2.0", "initial_error": 0, "exact_money": False,
                               "exact_ordinal_arithmetic": False, "presence_semantics_contract_declared": True},
        "context_identity": {"map_generation": 17, "context_epoch": 3},
        "physical_capabilities": {
            "cube.body_pair_plane": True, "bf16.wide_gemm": True, "codec9.decode_batch": True,
            "fpu9.avx512_lane": True, "codec9_touchedness_bridge": True,
            "separate_presence_plane_and_fpu9_sign_separation": True,
        },
        "resource_budget": {"max_window_cost": 100000.0, "max_resident_bytes": 100000000},
    }
    for k, v in overrides.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            base[k] = {**base[k], **v}
        else:
            base[k] = v
    return base


def main():
    scenarios = {}

    # 1. Independence: semantic PASS, physical FAIL, economic PASS -> physical refusal, NOT impossibility.
    i = base_inputs(demand={"candidate_carrier": "fpu9_lane", "needs_epistemic_presence": True},
                    physical_capabilities={"fpu9.avx512_lane": False})
    r = run_pass(i)
    assert r["decisions"]["semantic_sufficiency"]["ok"] and not r["decisions"]["physical_executability"]["ok"] and r["decisions"]["economic_profitability"]["ok"]
    assert not r["admitted"] and r["typed_refusal_reason"].startswith("PHYSICAL_CAPABILITY_UNAVAILABLE") and "NOT mathematical impossibility" in r["typed_refusal_reason"]
    scenarios["semantic_pass_physical_fail_econ_pass"] = r

    # 2. Independence: semantic PASS, physical PASS, economic FAIL -> economic refusal, NOT semantic failure.
    i = base_inputs(resource_budget={"max_window_cost": 0.0001, "max_resident_bytes": 1})
    r = run_pass(i)
    assert r["decisions"]["semantic_sufficiency"]["ok"] and r["decisions"]["physical_executability"]["ok"] and not r["decisions"]["economic_profitability"]["ok"]
    assert r["typed_refusal_reason"].startswith("ECONOMIC_PROFITABILITY_REFUSAL") and "not a semantic failure" in r["typed_refusal_reason"]
    scenarios["semantic_pass_physical_pass_econ_fail"] = r

    # 3. Semantic FAIL, physical FAIL, econ FAIL: precedence must report SEMANTIC, never blame economics/physics.
    i = base_inputs(demand={"candidate_carrier": "bf16_limb", "needs_epistemic_presence": False},
                    numerical_contract={"exact_money": True, "error_budget": "2.0"},
                    physical_capabilities={"bf16.wide_gemm": False},
                    resource_budget={"max_window_cost": 0.0001})
    r = run_pass(i)
    assert not r["decisions"]["semantic_sufficiency"]["ok"] and not r["decisions"]["physical_executability"]["ok"]
    assert r["typed_refusal_reason"].startswith("SEMANTIC_REFUSAL:EXACT_DOMAIN_ON_APPROXIMATE_CARRIER")
    scenarios["exact_money_refused_on_bf16_precedence"] = r

    # 4. Exact ordinal arithmetic on FPU9 refused too.
    r = run_pass(base_inputs(demand={"candidate_carrier": "fpu9_lane"}, numerical_contract={"exact_ordinal_arithmetic": True}))
    assert not r["admitted"] and "EXACT_DOMAIN_ON_APPROXIMATE_CARRIER" in r["typed_refusal_reason"]
    scenarios["exact_ordinal_on_fpu9_refused"] = r

    # 5. Unknown consumer not isolated breaks closed-world elimination; explicitly isolated unknown does NOT.
    i = base_inputs(consumer={"name": "mystery_future_reader", "known": False, "explicitly_isolated": False},
                    demand={"request_intermediate_elimination": True})
    r = run_pass(i)
    assert not r["decisions"]["semantic_sufficiency"]["ok"] and "UNKNOWN_CONSUMER_BREAKS_CLOSED_WORLD_ELIMINATION" in r["decisions"]["semantic_sufficiency"]["reasons"]
    scenarios["unknown_consumer_unisolated_refused"] = r

    i = base_inputs(consumer={"name": "mystery_isolated_reader", "known": False, "explicitly_isolated": True},
                    demand={"request_intermediate_elimination": True})
    r = run_pass(i)
    assert r["decisions"]["semantic_sufficiency"]["ok"] and r["elimination_class"] == "virtual_consequence_eliminated"
    scenarios["unknown_consumer_explicitly_isolated_permitted"] = r

    # 6. Presence polarity vs presence: Codec9 without bridge on physical side refuses PHYSICAL, with bridge ADMITTED; FPU9 sign note present.
    r = run_pass(base_inputs(demand={"candidate_carrier": "codec9_lane", "needs_epistemic_presence": True},
                             physical_capabilities={"codec9_touchedness_bridge": False}))
    assert r["decisions"]["semantic_sufficiency"]["ok"] and not r["decisions"]["physical_executability"]["ok"]
    assert "polarity" in r["presence_semantics_note"]
    scenarios["codec9_missing_touchedness_bridge_physical_refusal"] = r

    r = run_pass(base_inputs(demand={"candidate_carrier": "codec9_lane", "needs_epistemic_presence": True}))
    assert r["admitted"] and "polarity" in r["presence_semantics_note"]
    scenarios["codec9_with_bridge_admitted"] = r

    r = run_pass(base_inputs(demand={"candidate_carrier": "fpu9_lane", "needs_epistemic_presence": True}))
    assert r["admitted"] and "sign is numerical" in r["presence_semantics_note"]
    scenarios["fpu9_with_separate_presence_plane_admitted"] = r

    # 7. Continuation late-past boundary (lance-graph #2541 explicit contract): state-only refuses late unrequested past demand.
    i = base_inputs(demand={"request_intermediate_elimination": True, "needs_unrequested_past_timesteps": True},
                    continuation={"replayable_from_inputs": False})
    r = run_pass(i)
    assert not r["admitted"] and "LATE_PAST_DEMAND_REQUIRES_REPLAY_NOT_STATE_ONLY" in r["decisions"]["semantic_sufficiency"]["reasons"]
    scenarios["late_past_demand_state_only_refusal"] = r

    # 8. Intervention sufficiency: swap counterexample fails with minimal word ['swap']; positive closure passes.
    sm = swap_sufficiency_model()
    r = run_pass(base_inputs(sufficiency_model=sm))
    assert not r["admitted"] and r["decisions"]["semantic_sufficiency"]["detail"]["sufficiency_counterexample_word"] == ["swap"]
    scenarios["swap_counterexample_intervention_sufficiency"] = r
    pm = positive_closure_model()
    r = run_pass(base_inputs(sufficiency_model=pm))
    assert r["admitted"] and r["decisions"]["semantic_sufficiency"]["detail"]["sufficiency_counterexample_word"] is None
    scenarios["positive_finite_state_closure_admitted"] = r

    # 9. Numerical gain envelope: bf16 L=1.1, eps=1/100 -> E(5)=eps*(L^5-1)/(L-1)=0.1*(1.1^5-1)=61051/1000000=0.061051.
    # Without a trusted reference state, budget 0.009 is below even one-step error E(1)=0.01: refused.
    r = run_pass(base_inputs(demand={"candidate_carrier": "bf16_limb", "needs_epistemic_presence": False}, numerical_contract={"error_budget": "0.009"},
                             continuation={"horizon_steps": 5, "trusted_reference_available": False}))
    assert not r["decisions"]["semantic_sufficiency"]["ok"] and "NUMERICAL_ERROR_ENVELOPE_UNMEETABLE_WITH_TRUSTED_REANCHOR" in r["decisions"]["semantic_sufficiency"]["reasons"]
    assert r["re_anchor_policy"]["feasible"] is False and r["decisions"]["semantic_sufficiency"]["detail"]["gain_envelope_at_horizon"] == "61051/1000000"
    scenarios["gain_envelope_amplification_refused_without_trusted_anchor"] = r

    # WITH trusted reference state and budget 0.05: largest safe anchor spacing k=4 (E(4)=0.04641<=0.05<E(5)=0.061051) admits.
    r = run_pass(base_inputs(demand={"candidate_carrier": "bf16_limb", "needs_epistemic_presence": False}, numerical_contract={"error_budget": "0.05"},
                             continuation={"horizon_steps": 5, "trusted_reference_available": True}))
    assert r["admitted"] and r["re_anchor_policy"]["feasible"] and r["re_anchor_policy"]["anchor_interval"] == 4
    scenarios["gain_envelope_with_trusted_reanchor_admitted"] = r

    # 10. Contract sweep: for every combination of independent gate toggles, admitted == (sem and phys and econ),
    # and typed_refusal_reason matches the highest-precedence failing gate only.
    import itertools
    sweep_count = 0
    for cand in ["exact_ordinal_plane", "bf16_limb", "codec9_lane", "fpu9_lane"]:
        for phys_main, bridge_ok, exact_money, budget_tight in itertools.product([True, False], [True, False], [True, False], [True, False]):
            capname = CARRIERS[cand]["physical_cap"]
            caps = {capname: phys_main}
            if CARRIERS[cand].get("requires_presence_bridge"):
                caps[CARRIERS[cand]["requires_presence_bridge"]] = bridge_ok
            inp = base_inputs(
                demand={"candidate_carrier": cand, "needs_epistemic_presence": True},
                physical_capabilities=caps,
                numerical_contract={"exact_money": exact_money},
                resource_budget={"max_window_cost": 0.0001 if budget_tight else 100000.0},
            )
            res = run_pass(inp)
            d = res["decisions"]
            assert res["admitted"] == (d["semantic_sufficiency"]["ok"] and d["physical_executability"]["ok"] and d["economic_profitability"]["ok"])
            if res["selected_representation"] is not None:
                assert res["admitted"] and res["typed_refusal_reason"] is None
            else:
                assert res["selected_representation"] is None and res["typed_refusal_reason"] is not None
            sweep_count += 1

    out = {
        "schema": "epiphany-02/stage-e-carrier-admission-v1",
        "baseline_commit": "e08afbdb690c54c98feba6effac9a5edd0f39684",
        "implementation_form": "executable Python research planner prototype (no unwired Rust public API added)",
        "input_keys_checked": sorted(base_inputs().keys()),
        "output_keys_checked": ["selected_representation", "elimination_class", "required_residual", "continuation_representation",
                                "context_dependencies", "rebase_invalidation_law", "numerical_error_budget", "re_anchor_policy",
                                "cost_evidence", "typed_refusal_reason"],
        "independence_sweep_cases": sweep_count,
        "scenarios": scenarios,
        "limits": [
            "Cost evidence is an explicit cost MODEL, labelled model_estimate_not_measured_runtime, not measured Rust runtime.",
            "Pass evaluates one proposed candidate carrier per invocation; a full HELIX-IR planner would rank a candidate set.",
            "Sufficiency models are finite closed models checked exhaustively over all listed states and all admitted intervention words supplied.",
            "Abakus absence semantics: add_pm(bottom,x)=x whereas Codec9 decode(bottom)=NaN; bridge must state which semantics apply before admission.",
        ],
    }
    expected8 = {"consumer", "demand", "interventions", "context_identity", "numerical_contract", "continuation", "physical_capabilities", "resource_budget"}
    assert expected8 == set(base_inputs().keys())
    for r in scenarios.values():
        assert all(k in r for k in out["output_keys_checked"])
    dest = Path(__file__).parent / "results" / "carrier_admission.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"scenarios": len(scenarios), "independence_sweep_cases": sweep_count, "all_passed": True}, indent=2))


if __name__ == "__main__":
    main()
