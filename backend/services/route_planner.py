"""
SkyOptimizer AI — Rota Planlayıcı (Eşit Koşullar Ortak Koridor).

Rüzgâr örnekleme + ortak koridor kurulumu + bağımsız Statik 2B Fizik ve 4B RL
çözücüleri + hava durumu + kayıt işlemlerini tek boru hattında toplar.
`/api/optimize` ve `/api/validate` aynı boru hattını kullanır.
"""

from __future__ import annotations

import asyncio
import math
from datetime import datetime, timezone
from typing import Optional

from ml.flight_env import NUM_LANES, build_real_scenario
from optimization.astar import (
    DEFAULT_WEIGHTS,
    _calculate_savings,
    _waypoint_ids,
)
from optimization.performance import (
    CI_DEFAULT,
    FUEL_PRICE_USD_PER_KG,
    METHOD_NOTES,
    get_performance,
)
from optimization.rl_planner import (
    CARBON_PRICE_USD_PER_KG,
    TIME_COST_USD_PER_MIN,
    plan_route_rl,
    solve_static_2d_corridor,
)
from services.airport_service import get_airport
from services.stats_store import record_optimization
from services.weather_service import get_metar, get_taf
from services.wind_service import (
    build_sample_points,
    build_wind_map,
    get_winds_multi_level,
    sampling_plan,
)
from utils.geo import haversine_nm


def resolve_departure_time(
    departure_time: Optional[str], allow_past: bool = False,
) -> dict:
    """
    Kullanıcının seçtiği kalkış zamanını normalize et.

    Geçmiş zamanlar "şimdi"ye, 7 günden uzak zamanlar pencere sonuna
    kırpılır; kırpma arayüzde açıkça gösterilir.

    `allow_past=True` yalnızca gerçek uçuş doğrulamasında kullanılır:
    o uçuşun kendi zamanındaki GFS rüzgârıyla karşılaştırma yapılır.
    """
    now = datetime.now(timezone.utc)
    raw = departure_time
    dt = now
    note = None
    if departure_time:
        try:
            text = str(departure_time).strip().replace("Z", "+00:00")
            parsed = datetime.fromisoformat(text)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            dt = parsed.astimezone(timezone.utc)
        except (TypeError, ValueError):
            dt = now
            note = "Kalkış zamanı okunamadı; şimdiki zaman kullanıldı."

    if not allow_past and dt < now.replace(minute=0, second=0, microsecond=0):
        dt = now
        note = "Geçmiş zaman istendi; tahmin için şimdiki GFS saatine dönüldü."
    elif (dt - now).days > 7:
        dt = now
        note = "7 günden uzak zaman istendi; GFS forecast penceresi aşıldı."

    return {
        "requested": raw,
        "resolved_utc": dt.replace(minute=0, second=0, microsecond=0)
        .isoformat().replace("+00:00", "Z"),
        "hours_ahead": round((dt - now).total_seconds() / 3600.0, 1),
        "note": note,
    }


async def _weather_card(icao: str) -> dict:
    metar, taf = await asyncio.gather(
        get_metar(icao), get_taf(icao), return_exceptions=True
    )
    return {
        "icao": icao,
        "metar": metar if isinstance(metar, dict) else {"error": str(metar)},
        "taf": taf if isinstance(taf, dict) else {"error": str(taf)},
    }


def _normalize_weights(weights: Optional[dict]) -> dict:
    raw = weights or DEFAULT_WEIGHTS
    clean = {
        k: max(0.0, float(raw.get(k, DEFAULT_WEIGHTS[k]) or 0.0))
        for k in ("fuel", "time", "co2")
    }
    total = sum(clean.values())
    if total <= 0:
        return dict(DEFAULT_WEIGHTS)
    return {k: v / total for k, v in clean.items()}


async def plan_route(
    origin_icao: str,
    destination_icao: str,
    aircraft_type: str = "B738",
    weights: Optional[dict] = None,
    cost_index: float = CI_DEFAULT,
    departure_time: Optional[str] = None,
    avoid_airspace: bool = True,
    wind_levels: Optional[dict] = None,
    with_weather: bool = True,
    record: bool = False,
    allow_past: bool = False,
) -> dict:
    """
    Tam bir rota planı üret (eşit koşullar ortak koridor protokolü).

    Standart, Statik 2B Fizik ve 4B RL aynı koridor, aynı 3B rüzgâr (IDW),
    aynı hava sahası maskesi ve aynı OpenAP 4B değerlendirici üzerinde
    birbirinden tamamen bağımsız hesaplanır.
    """
    origin = get_airport(origin_icao)
    dest = get_airport(destination_icao)
    if not origin or not dest:
        return {"error": f"Havalimanı bulunamadı: {origin_icao if not origin else destination_icao}"}

    perf = get_performance(aircraft_type)
    distance = haversine_nm(
        origin["latitude"], origin["longitude"],
        dest["latitude"], dest["longitude"],
    )
    levels = [lv for lv, _ in perf.candidate_levels(distance)]
    timing = resolve_departure_time(departure_time, allow_past=allow_past)

    wind_source = "provided"
    if wind_levels is None:
        points = build_sample_points(
            origin["latitude"], origin["longitude"],
            dest["latitude"], dest["longitude"],
            distance,
        )
        fetched = await get_winds_multi_level(
            points, levels, timing["resolved_utc"]
        )
        wind_levels = {}
        for level_mb, winds in fetched.items():
            wind_levels[level_mb] = build_wind_map(points, winds)
        wind_source = "open-meteo-gfs"

    eff_weights = _normalize_weights(weights)
    ci = float(max(0.0, min(200.0, cost_index)))

    # ── 1) Ortak 7 şeritli koridor senaryosu (saf great-circle, A* bağımsız) ──
    scenario = build_real_scenario(
        origin=origin,
        destination=dest,
        aircraft_type=aircraft_type,
        wind_levels=wind_levels,
        weights=eff_weights,
        cost_index=ci,
        avoid_airspace=avoid_airspace,
        centerline_waypoints=None,
    )

    # ── 2) Standart (en kısa) & Statik 2B Fizik (sabit irtifa/CI global 2B) ──
    # CPU işleri event loop'u dondurmasın diye iş parçacığına alınır.
    static_res = await asyncio.to_thread(
        solve_static_2d_corridor,
        scenario=scenario,
        origin=origin,
        destination=dest,
        perf=perf,
        weights=eff_weights,
    )
    standard = static_res["standard_route"]
    std_score = static_res["standard_score_usd"]
    static_physics_route = static_res["static_physics_route"]
    static_score = static_res["static_physics_score_usd"]

    # ── 3) Bağımsız 4B ML (RL) Ajanı (aynı ortak senaryo) ───────────
    rl_out = await asyncio.to_thread(
        plan_route_rl,
        origin=origin,
        destination=dest,
        aircraft_type=aircraft_type,
        wind_levels=wind_levels,
        weights=eff_weights,
        cost_index=ci,
        avoid_airspace=avoid_airspace,
        scenario=scenario,
    )

    rl_agent_info: dict = {"available": False, "reason": rl_out.get("reason")}
    if rl_out.get("available"):
        rl_route = rl_out["route"]
        rl_score = rl_out["score_usd"]
        greedy_score = rl_out.get("greedy_score_usd", rl_score)

        # Güvenlik ağı: RL standart rotadan pahalıysa standart rotaya dön
        reverted = rl_score > std_score + 1e-6
        chosen_route = standard if reverted else rl_route
        chosen_score = std_score if reverted else rl_score

        rl_meta = rl_out["rl_meta"]
        route_selection = {
            "method": "rl_4d_ppo",
            "label": "4B Pekiştirmeli Öğrenme (BC+PPO)",
            "selection_basis": "standard_fallback" if reverted else "rl_4d_policy",
            "candidate_count": rl_meta["steps"],
            "selected_candidate": "standard-fallback" if reverted else "rl-4d-ppo",
            "selected_level_mb": chosen_route["level_mb"],
            "selected_level_label": f"FL{int(round(chosen_route['cruise_altitude_ft'] / 100)):03d}",
            "ml_available": True,
            "time_factor": None,
            "calibrated_score_usd": round(chosen_score, 2),
            "physics_score_usd": round(static_score, 2),
            "physics_only_candidate": "static-2d-corridor",
            "physics_only_level_mb": static_physics_route["level_mb"],
            "changed_vs_physics_only": not reverted,
            "reverted": reverted,
            "step_changes": rl_meta["step_changes"],
            "levels_used": rl_meta["levels_used"],
            "cost_indices_used": rl_meta["cost_indices_used"],
            "inference_ms": rl_meta["inference_ms"],
            "note": (
                "Ortak 7 şeritli koridorda Statik 2B Fizik'ten tamamen bağımsız "
                "olarak yatay şerit, step-climb irtifa ve dinamik Cost Index "
                "kararları 4B RL (BC+PPO) ajanıyla üretildi ve aynı OpenAP 4B "
                "fiziğiyle ölçüldü."
            ),
        }
        rl_agent_info = {
            **rl_meta,
            "reverted": reverted,
            "score_usd": round(rl_score, 2),
            "greedy_score_usd": round(greedy_score, 2),
            "greedy_beats_static": greedy_score <= static_score + 1e-6,
            "static_physics_score_usd": round(static_score, 2),
            "savings_vs_static_physics_pct": round(
                (static_score - chosen_score) / static_score * 100.0 if static_score else 0.0, 2
            ),
        }
    else:
        # PyTorch/model yoksa güvenli 2B koridor fiziği
        reverted = static_score > std_score + 1e-6
        chosen_route = standard if reverted else {**static_physics_route, "type": "optimized"}
        chosen_score = std_score if reverted else static_score
        route_selection = {
            "method": "static_2d_corridor_physics",
            "label": "Statik 2B Fizik (Yedek)",
            "selection_basis": "standard_fallback" if reverted else "physics_cost",
            "candidate_count": len(scenario.levels),
            "selected_candidate": "standard-fallback" if reverted else "static-2d-corridor",
            "selected_level_mb": chosen_route["level_mb"],
            "selected_level_label": f"FL{int(round(chosen_route['cruise_altitude_ft'] / 100)):03d}",
            "ml_available": False,
            "time_factor": None,
            "calibrated_score_usd": round(chosen_score, 2),
            "physics_score_usd": round(static_score, 2),
            "physics_only_candidate": "static-2d-corridor",
            "physics_only_level_mb": static_physics_route["level_mb"],
            "changed_vs_physics_only": False,
            "reverted": reverted,
            "note": "4B RL modeli yüklü değil; ortak koridorda Statik 2B Fizik kullanıldı.",
        }

    chosen_route["selection"] = route_selection

    # ── 4) Tasarruf ve karşılaştırma metrikleri ─────────────────────
    time_cost_per_min = perf.time_cost_usd_per_min()
    savings = _calculate_savings(standard, chosen_route, time_cost_usd_per_min=time_cost_per_min)
    savings["score_standard_usd"] = round(std_score, 2)
    savings["score_optimized_usd"] = round(chosen_score, 2)
    savings["score_saved_usd"] = round(std_score - chosen_score, 2)
    savings["score_saved_percent"] = round(
        (std_score - chosen_score) / std_score * 100.0 if std_score else 0.0, 2
    )
    savings["ml_selected"] = bool(rl_out.get("available") and not reverted)
    savings["vs_static_physics_fuel_kg"] = round(
        static_physics_route["estimated_fuel_kg"] - chosen_route["estimated_fuel_kg"], 1
    )
    savings["vs_static_physics_time_min"] = round(
        static_physics_route["estimated_time_min"] - chosen_route["estimated_time_min"], 1
    )
    savings["vs_static_physics_score_usd"] = round(static_score - chosen_score, 2)
    savings["vs_static_physics_score_percent"] = round(
        (static_score - chosen_score) / static_score * 100.0 if static_score else 0.0, 2
    )

    has_savings = (
        abs(savings["fuel_saved_percent"]) >= 0.1
        or abs(savings["time_saved_percent"]) >= 0.1
        or abs(savings["score_saved_percent"]) >= 0.1
    )
    routes_identical = (
        _waypoint_ids(standard["waypoints"]) == _waypoint_ids(chosen_route["waypoints"])
        and standard["level_mb"] == chosen_route["level_mb"]
        and int(standard.get("cost_index", ci)) == int(chosen_route.get("cost_index", ci))
        and int(chosen_route.get("step_changes", 0)) == 0
    )

    feasibility = {
        "feasible": bool(chosen_route.get("feasible", True)),
        "fuel_capacity_kg": chosen_route.get("fuel_capacity_kg"),
        "fuel_margin_kg": chosen_route.get("fuel_margin_kg"),
        "note": (
            None if chosen_route.get("feasible", True) else
            "Tahmini yakıt, uçağın yakıt kapasitesini aşıyor; bu rota "
            "tek yakıt ikmaliyle uçulamaz. Daha uzun menzilli bir uçak "
            "tipi seçin veya ara iniş ekleyin."
        ),
    }

    if not perf.known_type:
        warning = (
            f"{aircraft_type} OpenAP veritabanında bulunamadı; B738 "
            "performansıyla yaklaşık hesaplandı."
        )
    elif perf.is_proxy:
        warning = (
            f"{aircraft_type} için OpenAP'ta doğrudan model yok; "
            f"{perf.performance_type} vekil performansı kullanıldı (±%5)."
        )
    else:
        warning = None

    # ── 5) Rüzgâr özeti ─────────────────────────────────────────────
    all_speeds = []
    all_dirs = []
    for wind_map in wind_levels.values():
        for data in wind_map.values():
            speed = float(data.get("speed", 0) or 0)
            all_speeds.append(speed)
            if data.get("dir") is not None:
                all_dirs.append(float(data["dir"]))

    avg_speed = round(sum(all_speeds) / len(all_speeds), 1) if all_speeds else 0.0
    if all_dirs:
        sin_sum = sum(math.sin(math.radians(d)) for d in all_dirs)
        cos_sum = sum(math.cos(math.radians(d)) for d in all_dirs)
        avg_dir = round(math.degrees(math.atan2(sin_sum, cos_sum)) % 360, 0)
    else:
        avg_dir = 0.0

    plan = sampling_plan(distance)
    level_wind_counts = {lv: len(wind_levels.get(lv) or {}) for lv in levels}
    calibration = {
        "available": False,
        "retired": True,
        "reason": "Eski ADS-B süre kalibrasyonu kaldırıldı; aktif ML modeli 4B RL (BC+PPO) ajanımızdır.",
    }

    payload = {
        "origin": origin,
        "destination": dest,
        "aircraft_type": aircraft_type,
        "departure_time": timing,
        "wind_info": {
            "sample_points": sum(len(m) for m in wind_levels.values()),
            "positions_per_level": len(next(iter(wind_levels.values()), {})),
            "levels": sorted(wind_levels.keys()),
            "spacing_nm": plan["spacing_nm"],
            "corridor_offsets_nm": plan["offsets_nm"],
            "avg_speed_kts": avg_speed,
            "avg_direction_deg": avg_dir,
            "source": wind_source,
            "level_mb": 300,
        },
        "weather": {
            "origin": await _weather_card(origin_icao) if with_weather else None,
            "destination": await _weather_card(destination_icao) if with_weather else None,
        },
        "optimized_route": chosen_route,
        "standard_route": standard,
        "static_physics_route": static_physics_route,
        "savings": savings,
        "routes_identical": routes_identical,
        "has_measurable_savings": has_savings,
        "comparison_basis": {
            "description": (
                "Eşit koşullar protokolü: Standart rota, Statik 2B Fizik ve 4B RL "
                "birebir aynı 7 şeritli koridor, aynı 3B GFS rüzgâr alanı (IDW), "
                "aynı hava sahası maskesi ve aynı OpenAP 4B değerlendirici "
                "(evaluate_route_4d) üzerinde birbirinden bağımsız çalışır. "
                "Statik 2B Fizik sabit irtifa + sabit Cost Index kullanırken "
                "4B RL ajanı yatay şerit + step-climb + dinamik Cost Index üretir."
            ),
            "equal_conditions": True,
            "shared_corridor_lanes": NUM_LANES,
            "shared_corridor_steps": scenario.num_steps,
            "evaluator": "OpenAP 4D (evaluate_route_4d)",
            "weights": {k: round(v, 3) for k, v in eff_weights.items()},
            "wind_samples": sum(level_wind_counts.values()),
            "wind_levels": level_wind_counts,
            "cost_index": int(ci),
            "time_cost_usd_per_min": time_cost_per_min,
            "fuel_price_usd_per_kg": FUEL_PRICE_USD_PER_KG,
            "carbon_price_usd_per_kg": CARBON_PRICE_USD_PER_KG,
        },
        "levels": static_res["levels"],
        "airspace": static_res["airspace"],
        "feasibility": feasibility,
        "optimization_reverted": reverted,
        "route_selection": route_selection,
        "graph_stats": static_res["graph_stats"],
        "aircraft_performance": {
            "aircraft_type": aircraft_type,
            "known_type": perf.known_type,
            "performance_type": perf.performance_type,
            "is_proxy": perf.is_proxy,
            "cost_index": chosen_route.get("cost_index", int(ci)),
            "mach": chosen_route.get("mach", round(perf.mach_for_ci(ci), 3)),
            "cruise_altitude_ft": chosen_route["cruise_altitude_ft"],
            "takeoff_mass_kg": chosen_route["takeoff_mass_kg"],
            "landing_mass_kg": chosen_route["landing_mass_kg"],
            "method_notes": METHOD_NOTES,
        },
        "method_notes": METHOD_NOTES,
        "warnings": [] if not warning else [warning],
        "real_world_calibration": calibration,
        "rl_agent": rl_agent_info,
    }

    if record:
        record_optimization(
            {
                "origin": origin,
                "destination": dest,
                "aircraft_type": aircraft_type,
                "savings": payload.get("savings"),
                "standard_route": payload.get("standard_route"),
                "optimized_route": payload.get("optimized_route"),
                "aircraft_performance": payload.get("aircraft_performance"),
            },
            departure_time=timing["resolved_utc"],
        )

    return payload
