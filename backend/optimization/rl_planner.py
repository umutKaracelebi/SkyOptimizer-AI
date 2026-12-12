"""
SkyOptimizer AI — Eşit Koşullar Ortak Koridor Çözücüleri (2B Statik Fizik & 4B RL).

Bilimsel eşitlik ilkesi:
  1. Standart Rota (en kısa koridor yolu),
  2. Statik 2B Fizik (sabit irtifa + sabit Cost Index global 2B A*/DP),
  3. 4B RL (Action-Masked PPO + Value-Guided Beam Search, step-climb + dinamik CI)

üçü de BİREBİR AYNI 7 şeritli koridor kafesi, AYNI 3B GFS rüzgâr alanı (IDW),
AYNI kısıtlı hava sahası maskesi, AYNI ağırlıklı USD amaç fonksiyonu ve AYNI
OpenAP 4B fizik değerlendiricisi (`evaluate_route_4d`) üzerinde birbirinden
tamamen BAĞIMSIZ çalışır.
"""

from __future__ import annotations

import math
import time
from typing import Optional

from ml.flight_env import (
    ACTIONS_PER_LANE,
    CENTER_LANE,
    DLANE_VALUES,
    NUM_ACTIONS,
    NUM_LANES,
    CorridorScenario,
    Flight4DEnv,
    build_real_scenario,
)
from optimization.performance import (
    CI_DEFAULT,
    FUEL_PRICE_USD_PER_KG,
    AircraftPerformance,
    get_performance,
)
from optimization.rl_policy import get_rl_policy
from services.airspace_service import relevant_features

TIME_COST_USD_PER_MIN = 25.0
CARBON_PRICE_USD_PER_KG = 0.08


def _weighted_score_usd(
    profile: dict,
    weights: dict,
    time_cost_per_min: float = TIME_COST_USD_PER_MIN,
) -> float:
    wf = float(weights.get("fuel", 0.4))
    wt = float(weights.get("time", 0.35))
    wc = float(weights.get("co2", 0.25))
    s = wf + wt + wc
    if s > 0:
        wf, wt, wc = wf / s, wt / s, wc / s
    fuel_usd = float(profile.get("fuel_kg", 0.0)) * FUEL_PRICE_USD_PER_KG
    time_usd = float(profile.get("time_min", 0.0)) * float(time_cost_per_min)
    co2_usd = float(profile.get("co2_kg", 0.0)) * CARBON_PRICE_USD_PER_KG
    return round(wf * fuel_usd + wt * time_usd + wc * co2_usd, 2)


def _clone_env(env: Flight4DEnv) -> Flight4DEnv:
    """Value-Guided Beam Search için ortam durumunu hafifçe kopyala."""
    c = Flight4DEnv(scenario=env.scenario)
    c.perf = env.perf
    c.step_idx = env.step_idx
    c.lane = env.lane
    c.alt_idx = env.alt_idx
    c.mass_kg = env.mass_kg
    c.initial_mass_kg = env.initial_mass_kg
    c.step_climbs = env.step_climbs
    c.total_fuel_kg = env.total_fuel_kg
    c.total_time_min = env.total_time_min
    c.total_dist_nm = env.total_dist_nm
    c.total_cost_usd = env.total_cost_usd
    c.baseline_step_cost_usd = env.baseline_step_cost_usd
    c.time_cost_usd_per_min = env.time_cost_usd_per_min
    c._ref_alt_idx = env._ref_alt_idx
    c.climb_extra_cost_by_alt = env.climb_extra_cost_by_alt
    c.descent_extra_cost_by_alt = env.descent_extra_cost_by_alt
    c._rem_hw_mean = env._rem_hw_mean
    c.trajectory = list(env.trajectory)
    return c


def _build_lane_path_eval(
    *,
    env: Flight4DEnv,
    lanes: list[int],
    alt_idx: int,
    cost_index: float,
    origin: dict,
    destination: dict,
    perf: AircraftPerformance,
    weights: dict,
    wp_prefix: str = "WP",
    wp_type: str = "waypoint",
) -> tuple[list[dict], dict, float]:
    """Sabit irtifa + sabit CI şerit dizisini ortak `evaluate_route_4d` ile ölç."""
    sc = env.scenario
    lv_mb, alt_ft = sc.levels[alt_idx]
    waypoints = [
        {
            "id": origin["icao"],
            "name": origin.get("name", origin["icao"]),
            "latitude": round(float(origin["latitude"]), 5),
            "longitude": round(float(origin["longitude"]), 5),
            "type": "airport",
            "altitude_ft": round(float(origin.get("elevation_ft") or 0.0)),
        }
    ]
    segments = []
    prev_lane = CENTER_LANE
    for step_i, to_lane in enumerate(lanes):
        is_last = step_i == sc.num_steps - 1
        eff_lane = CENTER_LANE if is_last else to_lane
        d_nm = env._segment_distance_nm(step_i, prev_lane, eff_lane)
        hw = env._segment_headwind_kts(step_i, prev_lane, eff_lane, alt_idx)
        if not is_last:
            lat, lon = sc.grid_coords[step_i][eff_lane]
            waypoints.append({
                "id": f"{wp_prefix}_{step_i + 1:02d}_L{eff_lane}",
                "name": f"{wp_prefix}-{step_i + 1} (FL{int(round(alt_ft / 100)):03d})",
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "type": wp_type,
                "altitude_ft": round(alt_ft),
                "level_mb": int(lv_mb),
                "cost_index": int(round(cost_index)),
                "lane_offset_nm": round(sc.offsets_nm[eff_lane], 1),
            })
        segments.append({
            "distance_nm": d_nm,
            "headwind_kts": hw,
            "altitude_ft": alt_ft,
            "level_mb": int(lv_mb),
            "cost_index": float(cost_index),
        })
        prev_lane = eff_lane

    waypoints.append({
        "id": destination["icao"],
        "name": destination.get("name", destination["icao"]),
        "latitude": round(float(destination["latitude"]), 5),
        "longitude": round(float(destination["longitude"]), 5),
        "type": "airport",
        "altitude_ft": round(float(destination.get("elevation_ft") or 0.0)),
    })

    profile = perf.evaluate_route_4d(
        segments,
        takeoff_elev_ft=float(origin.get("elevation_ft") or 0.0),
        landing_elev_ft=float(destination.get("elevation_ft") or 0.0),
    )
    score_usd = _weighted_score_usd(profile, weights, perf.time_cost_usd_per_min())
    return waypoints, profile, score_usd


def _route_dict(
    waypoints: list[dict],
    profile: dict,
    route_type: str,
    level_mb: int,
    extra: Optional[dict] = None,
) -> dict:
    """API ve arayüzün beklediği standart rota sözlüğü."""
    data = {
        "type": route_type,
        "waypoints": waypoints,
        "waypoint_count": len(waypoints),
        "level_mb": int(level_mb),
        "cruise_altitude_ft": profile["cruise_altitude_ft"],
        "initial_altitude_ft": profile.get("initial_altitude_ft", profile["cruise_altitude_ft"]),
        "final_altitude_ft": profile.get("final_altitude_ft", profile["cruise_altitude_ft"]),
        "step_changes": int(profile.get("step_changes", 0)),
        "altitude_profile": profile.get("altitude_profile", []),
        "total_distance_nm": profile["total_distance_nm"],
        "cruise_distance_nm": profile["cruise_distance_nm"],
        "estimated_fuel_kg": profile["fuel_kg"],
        "estimated_time_min": profile["time_min"],
        "co2_emission_kg": profile["co2_kg"],
        "fuel_cost_usd": profile["fuel_cost_usd"],
        "takeoff_mass_kg": profile["takeoff_mass_kg"],
        "landing_mass_kg": profile["landing_mass_kg"],
        "tas_kts": profile["tas_kts"],
        "mach": profile["mach"],
        "avg_ground_speed_kts": profile["avg_ground_speed_kts"],
        "avg_headwind_kts": profile["avg_headwind_kts"],
        "cost_index": profile["cost_index"],
        "feasible": profile.get("feasible", True),
        "fuel_capacity_kg": profile.get("fuel_capacity_kg"),
        "fuel_margin_kg": profile.get("fuel_margin_kg"),
        "phases": profile["phases"],
        "mass_samples_kg": profile.get("mass_samples_kg", []),
    }
    if extra:
        data.update(extra)
    return data


def _shortest_corridor_lanes(env: Flight4DEnv) -> list[int]:
    """Kısıtlı hava sahasını aşmadan ortak koridordaki en kısa mesafeli şerit dizisi."""
    sc = env.scenario
    n = sc.num_steps
    # Merkez şerit tamamen açıksa en kısa yol doğrudan great-circle merkez hattıdır
    if all(not sc.blocked[st, CENTER_LANE] for st in range(n - 1)):
        return [CENTER_LANE] * n

    inf = float("inf")
    dp = [{CENTER_LANE: (0.0, -1)}]
    for step_i in range(n):
        is_last = step_i == n - 1
        rem_after = max(0, (n - 1) - step_i)
        nxt: dict[int, tuple[float, int]] = {}
        for allow_blocked in (False, True):
            for lane, (dist_so_far, _) in dp[step_i].items():
                for dl in DLANE_VALUES:
                    nl = lane + dl
                    if not (0 <= nl < NUM_LANES):
                        continue
                    if abs(nl - CENTER_LANE) > rem_after:
                        continue
                    if not allow_blocked and not is_last and sc.blocked[step_i, nl]:
                        continue
                    d = dist_so_far + env._segment_distance_nm(step_i, lane, nl)
                    prev = nxt.get(nl)
                    if prev is None or d < prev[0]:
                        nxt[nl] = (d, lane)
            if nxt:
                break
        dp.append(nxt)

    lanes = [CENTER_LANE] * n
    cur = CENTER_LANE if CENTER_LANE in dp[n] else min(dp[n], key=lambda k: dp[n][k][0])
    for step_i in range(n - 1, -1, -1):
        lanes[step_i] = cur
        cur = dp[step_i + 1][cur][1]
    return lanes


def _exact_2d_lanes_for_level(env: Flight4DEnv, alt_idx: int) -> list[int]:
    """
    Ortak 7 şeritli koridorda sabit irtifa `alt_idx` ve sabit `base_ci` için
    ağırlıklı USD maliyetini minimize eden global optimal 2B yol (Exact 2D A*/DP).
    """
    sc = env.scenario
    perf = env.perf
    n = sc.num_steps
    alt_ft = sc.levels[alt_idx][1]
    init_cost = env.climb_extra_cost_by_alt.get(alt_idx, 0.0)
    desc_cost = env.descent_extra_cost_by_alt.get(alt_idx, 0.0)

    # dp[step][lane] = (cost_usd, mass_kg, prev_lane)
    dp: list[dict[int, tuple[float, float, int]]] = [
        {CENTER_LANE: (init_cost, env.initial_mass_kg, -1)}
    ]
    for step_i in range(n):
        is_last = step_i == n - 1
        rem_after = max(0, (n - 1) - step_i)
        nxt: dict[int, tuple[float, float, int]] = {}
        for allow_blocked in (False, True):
            for lane, (cost_so_far, mass_kg, _) in dp[step_i].items():
                for dl in DLANE_VALUES:
                    nl = lane + dl
                    if not (0 <= nl < NUM_LANES):
                        continue
                    if abs(nl - CENTER_LANE) > rem_after:
                        continue
                    if not allow_blocked and not is_last and sc.blocked[step_i, nl]:
                        continue
                    dist = env._segment_distance_nm(step_i, lane, nl)
                    hw = env._segment_headwind_kts(step_i, lane, nl, alt_idx)
                    fpn, mpn, _, _, _ = perf.cruise_flow_per_nm(
                        mass_kg, sc.base_ci, alt_ft, hw
                    )
                    f = fpn * dist
                    t = mpn * dist
                    c = cost_so_far + env._usd(f, t) + (desc_cost if is_last else 0.0)
                    nm = max(perf.oew, mass_kg - f)
                    prev = nxt.get(nl)
                    if prev is None or c < prev[0]:
                        nxt[nl] = (c, nm, lane)
            if nxt:
                break
        dp.append(nxt)

    lanes = [CENTER_LANE] * n
    cur = CENTER_LANE if CENTER_LANE in dp[n] else min(dp[n], key=lambda k: dp[n][k][0])
    for step_i in range(n - 1, -1, -1):
        lanes[step_i] = cur
        cur = dp[step_i + 1][cur][2]
    return lanes


def solve_static_2d_corridor(
    *,
    scenario: CorridorScenario,
    origin: dict,
    destination: dict,
    perf: AircraftPerformance,
    weights: dict,
) -> dict:
    """
    Ortak 7 şeritli koridor üzerinde Standart (en kısa) ve Statik 2B Fizik
    (global optimal sabit irtifa + sabit CI) çözümlerini üret.
    """
    t0 = time.perf_counter()
    env = Flight4DEnv(scenario=scenario)
    env.reset(scenario)

    shortest_lanes = _shortest_corridor_lanes(env)
    max_takeoff_alt = perf.max_cruise_alt_ft(env.initial_mass_kg)

    level_entries = []
    best_std = None
    best_2d = None

    for li, (lv_mb, alt_ft) in enumerate(scenario.levels):
        weight_restricted = (li > 0) and (float(alt_ft) > max_takeoff_alt)
        std_wps, std_prof, std_score = _build_lane_path_eval(
            env=env,
            lanes=shortest_lanes,
            alt_idx=li,
            cost_index=scenario.base_ci,
            origin=origin,
            destination=destination,
            perf=perf,
            weights=weights,
            wp_prefix="STD",
            wp_type="waypoint",
        )
        opt_lanes = _exact_2d_lanes_for_level(env, li)
        opt_wps, opt_prof, opt_score = _build_lane_path_eval(
            env=env,
            lanes=opt_lanes,
            alt_idx=li,
            cost_index=scenario.base_ci,
            origin=origin,
            destination=destination,
            perf=perf,
            weights=weights,
            wp_prefix="PHYS",
            wp_type="corridor",
        )
        # Kütle yakınsama farkında statik 2B asla standarttan kötü olmasın
        if opt_score > std_score + 1e-6:
            opt_lanes = list(shortest_lanes)
            opt_wps, opt_prof, opt_score = std_wps, std_prof, std_score

        entry = {
            "level_mb": int(lv_mb),
            "altitude_ft": float(alt_ft),
            "label": f"FL{int(round(alt_ft / 100)):03d}",
            "std_wps": std_wps,
            "std_prof": std_prof,
            "std_score": std_score,
            "opt_wps": opt_wps,
            "opt_prof": opt_prof,
            "opt_score": opt_score,
            "opt_lanes": opt_lanes,
            "weight_restricted": weight_restricted,
        }
        level_entries.append(entry)

        # Sabit irtifa uçan Standart ve Statik 2B Fizik, kalkış kütlesi FCOM tavanına uyar
        if not weight_restricted:
            if best_std is None or std_score < best_std["std_score"]:
                best_std = entry
            if best_2d is None or opt_score < best_2d["opt_score"]:
                best_2d = entry

    if best_std is None:
        best_std = level_entries[0]
    if best_2d is None:
        best_2d = level_entries[0]

    standard_route = _route_dict(
        best_std["std_wps"],
        best_std["std_prof"],
        "standard",
        best_std["level_mb"],
        extra={
            "selection": {
                "candidate": "shortest",
                "method": "shortest_corridor_physics_baseline",
            }
        },
    )
    static_physics_route = _route_dict(
        best_2d["opt_wps"],
        best_2d["opt_prof"],
        "static_physics",
        best_2d["level_mb"],
        extra={
            "score_usd": best_2d["opt_score"],
            "method": "static_2d_corridor_physics",
        },
    )

    levels_table = [
        {
            "level_mb": e["level_mb"],
            "label": e["label"],
            "altitude_ft": e["altitude_ft"],
            "wind_samples": scenario.num_steps * NUM_LANES,
            "standard_fuel_kg": e["std_prof"]["fuel_kg"],
            "optimized_fuel_kg": e["opt_prof"]["fuel_kg"],
            "standard_time_min": e["std_prof"]["time_min"],
            "optimized_time_min": e["opt_prof"]["time_min"],
            "score_usd": e["opt_score"],
            "calibrated_score_usd": e["opt_score"],
            "standard_calibrated_score_usd": e["std_score"],
            "optimized_candidate": "static-2d-corridor",
            "ml_available": False,
            "weight_restricted_at_takeoff": e["weight_restricted"],
            "selected_standard": e is best_std,
            "selected_optimized": e is best_2d,
        }
        for e in level_entries
    ]

    total_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    n_nodes = 2 + max(0, scenario.num_steps - 1) * NUM_LANES
    n_edges = NUM_LANES + max(0, scenario.num_steps - 2) * (NUM_LANES * 3 - 2) + NUM_LANES
    avoidance_status = (
        "disabled" if scenario.airspace_fallback
        else ("active" if scenario.avoid_airspace else "off")
    )
    airspace_note = (
        "Kısıtlı hava sahası koridorun tüm şeritlerini tıkadı; kısıtsız koridor kullanıldı."
        if scenario.airspace_fallback else None
    )
    graph_stats = {
        "nodes": n_nodes,
        "edges": n_edges,
        "great_circle_nm": round(scenario.total_dist_nm, 1),
        "effective_max_edge_nm": round(scenario.total_dist_nm / max(scenario.num_steps, 1) * 1.4, 1),
        "airspace_avoidance": avoidance_status,
        "airspace_blocked_edges": int(scenario.blocked_count),
        "airspace_note": airspace_note,
        "topology_ms": total_ms,
        "total_ms": total_ms,
    }
    airspace = {
        "avoidance": avoidance_status,
        "blocked_edges": int(scenario.blocked_count),
        "note": airspace_note,
        "areas_on_route": relevant_features(
            (float(origin["latitude"]), float(origin["longitude"])),
            (float(destination["latitude"]), float(destination["longitude"])),
        ),
    }

    return {
        "standard_route": standard_route,
        "standard_score_usd": best_std["std_score"],
        "static_physics_route": static_physics_route,
        "static_physics_score_usd": best_2d["opt_score"],
        "levels": levels_table,
        "graph_stats": graph_stats,
        "airspace": airspace,
    }


def _build_route_eval(
    *,
    scenario: CorridorScenario,
    trajectory: list[dict],
    confidences: list[float],
    origin: dict,
    destination: dict,
    perf: AircraftPerformance,
    weights: dict,
):
    """Tek bir 4B RL yörüngesini OpenAP 4B fiziğiyle (`evaluate_route_4d`) değerlendir."""
    waypoints = [
        {
            "id": origin["icao"],
            "name": origin.get("name", origin["icao"]),
            "latitude": round(float(origin["latitude"]), 5),
            "longitude": round(float(origin["longitude"]), 5),
            "type": "airport",
            "altitude_ft": round(float(origin.get("elevation_ft") or 0.0)),
        }
    ]
    segments = []
    decisions = []

    for i, seg in enumerate(trajectory):
        to_lane = seg["to_lane"]
        lat, lon = scenario.grid_coords[i][to_lane]
        is_last = i == len(trajectory) - 1
        eff_ci = float(seg["cost_index"])
        if not is_last:
            waypoints.append({
                "id": f"RL_{i + 1:02d}_L{to_lane}",
                "name": f"RL-{i + 1} (FL{int(round(seg['altitude_ft'] / 100)):03d})",
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "type": "rl_waypoint",
                "altitude_ft": round(seg["altitude_ft"]),
                "level_mb": int(seg["level_mb"]),
                "cost_index": int(round(eff_ci)),
                "lane_offset_nm": round(scenario.offsets_nm[to_lane], 1),
            })
        segments.append({
            "distance_nm": seg["distance_nm"],
            "headwind_kts": seg["headwind_kts"],
            "altitude_ft": seg["altitude_ft"],
            "level_mb": int(seg["level_mb"]),
            "cost_index": eff_ci,
        })
        decisions.append({
            "step": i + 1,
            "lane": to_lane - CENTER_LANE,
            "lane_offset_nm": round(0.0 if is_last else scenario.offsets_nm[to_lane], 1),
            "level_mb": int(seg["level_mb"]),
            "altitude_ft": round(seg["altitude_ft"]),
            "level_label": f"FL{int(round(seg['altitude_ft'] / 100)):03d}",
            "cost_index": int(round(eff_ci)),
            "headwind_kts": round(seg["headwind_kts"], 1),
            "is_step_change": bool(seg["is_step_change"]),
            "confidence": round(confidences[i], 3),
        })

    waypoints.append({
        "id": destination["icao"],
        "name": destination.get("name", destination["icao"]),
        "latitude": round(float(destination["latitude"]), 5),
        "longitude": round(float(destination["longitude"]), 5),
        "type": "airport",
        "altitude_ft": round(float(destination.get("elevation_ft") or 0.0)),
    })

    profile = perf.evaluate_route_4d(
        segments,
        takeoff_elev_ft=float(origin.get("elevation_ft") or 0.0),
        landing_elev_ft=float(destination.get("elevation_ft") or 0.0),
    )
    score_usd = _weighted_score_usd(profile, weights, perf.time_cost_usd_per_min())
    return waypoints, profile, score_usd, decisions, confidences


def plan_route_rl(
    *,
    origin: dict,
    destination: dict,
    aircraft_type: str,
    wind_levels: dict,
    weights: dict,
    cost_index: float = CI_DEFAULT,
    avoid_airspace: bool = True,
    centerline_waypoints: list[dict] | None = None,
    scenario: Optional[CorridorScenario] = None,
    beam_width: int = 12,
    top_k: int = 9,
) -> dict:
    """
    4B RL (BC+PPO) ajanıyla A*'dan tamamen bağımsız 4B rota + step-climb + dinamik CI üret.

    1) Aday 0: Saf greedy PPO (sıfır arama — politika ağının ham kararı, şeffaf raporlanır).
    2) Value-Guided Beam Search: Politikanın en olası `top_k` aksiyonu + Critic V(s)
       tahmini ile ileri görüşlü 4B arama (`g(s) - V(s) * scale - phi(s)`).
    """
    _ = centerline_waypoints  # Eşit koşullar: RL asla A* yolunu merkez hat olarak kullanmaz.
    runner = get_rl_policy()
    runner._load()
    if not runner.available:
        return {"available": False, "reason": runner.reason}

    t0 = time.perf_counter()
    if scenario is None:
        scenario = build_real_scenario(
            origin=origin,
            destination=destination,
            aircraft_type=aircraft_type,
            wind_levels=wind_levels,
            weights=weights,
            cost_index=cost_index,
            avoid_airspace=avoid_airspace,
            centerline_waypoints=None,
        )

    perf = get_performance(aircraft_type)

    # ── Aday 0: Saf Greedy PPO rollout (şeffaf ML baz çizgisi) ──────
    greedy_env = Flight4DEnv(scenario=scenario)
    g_obs, g_mask = greedy_env.reset(scenario)
    g_confs: list[float] = []
    g_done = False
    while not g_done:
        g_act, g_prob = runner.select_action(g_obs, g_mask, deterministic=True)
        g_confs.append(g_prob)
        g_obs, _, g_done, _ = greedy_env.step(g_act)
        if not g_done:
            g_mask = greedy_env.action_mask()

    greedy_eval = _build_route_eval(
        scenario=scenario,
        trajectory=greedy_env.trajectory,
        confidences=g_confs,
        origin=origin,
        destination=destination,
        perf=perf,
        weights=weights,
    )
    greedy_score_usd = greedy_eval[2]

    # ── Value-Guided Beam Search (Tek Batch PyTorch Çıkarımı — ~8x Hızlı) ──
    root_env = Flight4DEnv(scenario=scenario)
    root_obs, root_mask = root_env.reset(scenario)
    val_scale = root_env.baseline_step_cost_usd / 10.0

    # beam elemanları: (env, obs, mask, confs, priority)
    beams = [(root_env, root_obs, root_mask, [], 0.0)]
    for step_i in range(scenario.num_steps):
        k_now = min(NUM_ACTIONS, max(top_k, 25)) if step_i == 0 else top_k

        # 1) Tüm aktif beam'lerin aksiyon olasılıklarını TEK batch geçişte al
        beam_probs, _ = runner.predict_batch(
            [b[1] for b in beams],
            [b[2] for b in beams],
        )

        raw_children = []
        child_obs_list = []
        child_mask_list = []
        child_need_val_idx = []

        for b_idx, (env_b, _, mask_b, confs_b, _) in enumerate(beams):
            probs = beam_probs[b_idx]
            valid = [i for i, ok in enumerate(mask_b) if ok]
            if not valid:
                continue
            ordered = sorted(((i, float(probs[i])) for i in valid), key=lambda x: x[1], reverse=True)
            picked: list[tuple[int, float]] = []
            picked_set: set[int] = set()
            direct_n = max(1, k_now - 2)
            for act, prob in ordered[:direct_n]:
                picked.append((act, prob))
                picked_set.add(act)
            lane_seen = {a // ACTIONS_PER_LANE for a in picked_set}
            for act, prob in ordered:
                lb = act // ACTIONS_PER_LANE
                if lb not in lane_seen and len(picked) < k_now:
                    picked.append((act, prob))
                    picked_set.add(act)
                    lane_seen.add(lb)
            for act, prob in ordered:
                if len(picked) >= k_now:
                    break
                if act not in picked_set:
                    picked.append((act, prob))
                    picked_set.add(act)

            for act, prob in picked:
                child = _clone_env(env_b)
                n_obs, _, done, _ = child.step(act)
                n_mask = mask_b if done else child.action_mask()
                c_pos = len(raw_children)
                raw_children.append((child, n_obs, n_mask, confs_b + [prob], done))
                if not done:
                    child_need_val_idx.append(c_pos)
                    child_obs_list.append(n_obs)
                    child_mask_list.append(n_mask)

        # 2) Tüm çocuk düğümlerin Critic V(s) değerlerini TEK batch geçişte al
        child_vals = [0.0] * len(raw_children)
        if child_obs_list:
            _, vals_arr = runner.predict_batch(child_obs_list, child_mask_list)
            for pos, v in zip(child_need_val_idx, vals_arr):
                child_vals[pos] = float(v)

        next_candidates = []
        seen_states: dict[tuple[int, int, int], tuple[float, int]] = {}
        for c_pos, (child, n_obs, n_mask, new_confs, _) in enumerate(raw_children):
            shaped_cost_so_far = child.total_cost_usd - child.potential_usd(
                child.step_idx, child.alt_idx
            )
            priority = shaped_cost_so_far - child_vals[c_pos] * val_scale
            state_key = (child.lane, child.alt_idx, child.step_climbs)
            prev = seen_states.get(state_key)
            if prev is not None and priority >= prev[0]:
                continue
            idx = len(next_candidates)
            seen_states[state_key] = (priority, idx)
            next_candidates.append((child, n_obs, n_mask, new_confs, priority))

        best_indices = {idx for _, idx in seen_states.values()}
        filtered = [next_candidates[i] for i in best_indices]
        if not filtered:
            break
        filtered.sort(key=lambda item: item[4])

        # Her (irtifa, step_climbs) grubundan en az 2 aday koru
        kept = []
        per_group: dict[tuple[int, int], int] = {}
        for item in filtered:
            grp = (item[0].alt_idx, item[0].step_climbs)
            if per_group.get(grp, 0) < 2:
                kept.append(item)
                per_group[grp] = per_group.get(grp, 0) + 1
            if len(kept) >= beam_width:
                break
        for item in filtered:
            if len(kept) >= beam_width:
                break
            if item not in kept:
                kept.append(item)
        beams = kept[:beam_width]

    evaluated = [greedy_eval]
    for env_b, _, _, confs_b, _ in beams:
        evaluated.append(
            _build_route_eval(
                scenario=scenario,
                trajectory=env_b.trajectory,
                confidences=confs_b,
                origin=origin,
                destination=destination,
                perf=perf,
                weights=weights,
            )
        )

    waypoints, profile, score_usd, decisions, confidences = min(
        evaluated, key=lambda item: item[2]
    )
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    level_counts: dict[int, int] = {}
    for d in decisions:
        level_counts[d["level_mb"]] = level_counts.get(d["level_mb"], 0) + 1
    dominant_level_mb = max(level_counts, key=level_counts.get) if level_counts else 300

    route = _route_dict(waypoints, profile, "optimized", dominant_level_mb)

    avg_conf = round(sum(confidences) / max(len(confidences), 1), 3)
    unique_levels = sorted({d["level_label"] for d in decisions})
    unique_cis = sorted({d["cost_index"] for d in decisions})

    return {
        "available": True,
        "route": route,
        "profile": profile,
        "score_usd": score_usd,
        "greedy_score_usd": greedy_score_usd,
        "rl_meta": {
            "available": True,
            "algorithm": "Action-Masked PPO (BC+PPO) + Value-Guided Search (4D RL)",
            "inference_ms": inference_ms,
            "steps": len(decisions),
            "step_changes": int(profile["step_changes"]),
            "levels_used": unique_levels,
            "cost_indices_used": unique_cis,
            "avg_confidence": avg_conf,
            "greedy_score_usd": greedy_score_usd,
            "decisions": decisions,
            "model_metrics": (runner.metrics or {}).get("best_validation"),
        },
    }
