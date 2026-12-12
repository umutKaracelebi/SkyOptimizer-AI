"""
SkyOptimizer AI — Tekrarlanabilir rota benchmark'ı ve duyarlılık analizi.

Sabit 10 rota, sabit sentetik rüzgâr alanı ve aynı ağırlıklarla standart
(en kısa) ile optimize rotayı karşılaştırır. Amaç meteorolojiyi değil,
optimizasyon motorunun tasarruf büyüklüğünü ve kararlılığını ölçmektir.

Kullanım:
    python ml/benchmark_optimizer.py

Çıktı:
    ml/benchmark_report.json
"""

from __future__ import annotations

import asyncio
import json
import math
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import ml.flight_env as flight_env
import optimization.performance as performance
from optimization.performance import get_performance
from services.airport_service import get_airport
from services.route_planner import plan_route
from services.wind_service import build_sample_points, build_wind_map
from utils.geo import haversine_nm

ML_DIR = Path(__file__).resolve().parent
REPORT_FILE = ML_DIR / "benchmark_report.json"

# 10 rota: kıta içi, transatlantik ve uzun menzil karışımı.
ROUTES = [
    ("LTFM", "LTFJ", "B738"),
    ("LTFM", "EGLL", "A321"),
    ("LFPG", "KJFK", "B77W"),
    ("EDDF", "OMDB", "A359"),
    ("EHAM", "KLAX", "B789"),
    ("LEMD", "WSSS", "A359"),
    ("KJFK", "EGLL", "B77W"),
    ("VHHH", "RJTT", "A320"),
    ("WSSS", "VHHH", "B738"),
    ("KORD", "KLAX", "B738"),
]

LEVEL_FACTOR = {200: 0.9, 250: 1.15, 300: 1.05, 400: 0.7}


def synthetic_wind(lat: float, lon: float, level_mb: int) -> dict:
    """Deterministik, en-boylamda değişen üst seviye rüzgâr alanı."""
    speed = 28.0 + 46.0 * abs(math.sin(math.radians(lat * 2.1)))
    speed += 12.0 * math.cos(math.radians(lon * 1.7))
    speed *= LEVEL_FACTOR.get(level_mb, 0.9)
    speed = max(3.0, min(135.0, speed))
    direction = (248.0 + 38.0 * math.sin(math.radians(lat * 3.0 + lon))) % 360.0
    return {"wind_speed_kts": speed, "wind_direction": direction}


def wind_maps(origin: dict, dest: dict, scale: float = 1.0) -> dict:
    distance = haversine_nm(
        origin["latitude"], origin["longitude"],
        dest["latitude"], dest["longitude"],
    )
    points = build_sample_points(
        origin["latitude"], origin["longitude"],
        dest["latitude"], dest["longitude"], distance,
    )
    perf = get_performance("B738")
    maps = {}
    for level_mb, _ in perf.candidate_levels(distance):
        winds = []
        for lat, lon in points:
            w = synthetic_wind(lat, lon, level_mb)
            winds.append({
                "wind_speed_kts": w["wind_speed_kts"] * scale,
                "wind_direction": w["wind_direction"],
            })
        maps[level_mb] = build_wind_map(points, winds)
    return maps


async def run_route(origin_icao: str, dest_icao: str, aircraft: str, scale: float = 1.0) -> dict:
    origin = get_airport(origin_icao)
    dest = get_airport(dest_icao)
    if not origin or not dest:
        return {"origin": origin_icao, "destination": dest_icao, "error": "airport not found"}
    maps = wind_maps(origin, dest, scale=scale)
    result = await plan_route(
        origin_icao, dest_icao,
        aircraft_type=aircraft,
        wind_levels=maps,
        with_weather=False,
        record=False,
    )
    if "error" in result:
        return {"origin": origin_icao, "destination": dest_icao, "error": result["error"]}
    std = result["standard_route"]
    opt = result["optimized_route"]
    savings = result["savings"]
    static_phys = result.get("static_physics_route") or {}
    rl_info = result.get("rl_agent") or {}
    static_score = static_phys.get("score_usd")
    greedy_score = rl_info.get("greedy_score_usd")
    greedy_vs_static_pct = (
        round((static_score - greedy_score) / static_score * 100.0, 3)
        if static_score and greedy_score is not None else 0.0
    )
    return {
        "origin": origin_icao,
        "destination": dest_icao,
        "aircraft": aircraft,
        "distance_nm": round(std["total_distance_nm"], 1),
        "standard_fuel_kg": round(std["estimated_fuel_kg"], 1),
        "static_physics_fuel_kg": round(static_phys.get("estimated_fuel_kg", opt["estimated_fuel_kg"]), 1),
        "optimized_fuel_kg": round(opt["estimated_fuel_kg"], 1),
        "standard_time_min": round(std["estimated_time_min"], 1),
        "static_physics_time_min": round(static_phys.get("estimated_time_min", opt["estimated_time_min"]), 1),
        "optimized_time_min": round(opt["estimated_time_min"], 1),
        "vs_static_physics_time_min": round(savings.get("vs_static_physics_time_min", 0.0), 1),
        "standard_score_usd": round(savings.get("score_standard_usd", 0.0), 2),
        "static_physics_score_usd": round(static_score or 0.0, 2),
        "optimized_score_usd": round(savings.get("score_optimized_usd", 0.0), 2),
        "fuel_savings_pct": round(savings["fuel_saved_percent"], 3),
        "time_savings_pct": round(savings["time_saved_percent"], 3),
        "co2_savings_pct": round(
            100.0 * savings["co2_saved_kg"] / max(std["co2_emission_kg"], 1e-6), 3
        ),
        "score_savings_pct": round(savings.get("score_saved_percent", 0.0), 3),
        "vs_static_physics_score_pct": round(savings.get("vs_static_physics_score_percent", 0.0), 3),
        "greedy_vs_static_physics_score_pct": greedy_vs_static_pct,
        "standard_level_mb": std["level_mb"],
        "optimized_level_mb": opt["level_mb"],
        "rl_active": bool(rl_info.get("available") and not rl_info.get("reverted")),
        "step_changes": int(rl_info.get("step_changes", 0)),
        "levels_used": rl_info.get("levels_used", []),
        "cost_indices_used": rl_info.get("cost_indices_used", []),
        "routes_identical": result["routes_identical"],
        "has_measurable_savings": result["has_measurable_savings"],
    }


def summarize(values: list[float]) -> dict:
    clean = [v for v in values if v is not None]
    if not clean:
        return {"n": 0, "mean": None, "median": None, "ci95": None}
    mean = statistics.fmean(clean)
    rng = random.Random(42)
    boots = []
    for _ in range(2000):
        sample = [rng.choice(clean) for _ in range(len(clean))]
        boots.append(statistics.fmean(sample))
    boots.sort()
    lo = boots[int(0.025 * len(boots))]
    hi = boots[int(0.975 * len(boots))]
    return {
        "n": len(clean),
        "mean": round(mean, 3),
        "median": round(statistics.median(clean), 3),
        "ci95": [round(lo, 3), round(hi, 3)],
    }


def aggregate(rows: list[dict]) -> dict:
    fuels = [r["fuel_savings_pct"] for r in rows if "fuel_savings_pct" in r]
    times = [r["time_savings_pct"] for r in rows if "time_savings_pct" in r]
    co2s = [r["co2_savings_pct"] for r in rows if "co2_savings_pct" in r]
    return {
        "routes": len(rows),
        "fuel": summarize(fuels),
        "time": summarize(times),
        "co2": summarize(co2s),
    }


async def main() -> None:
    started = time.time()
    print("[BENCHMARK] 10 rota, sabit rüzgâr alanı")
    base_rows = []
    for origin, dest, aircraft in ROUTES:
        row = await run_route(origin, dest, aircraft)
        base_rows.append(row)
        status = "OK" if "error" not in row else row["error"]
        saving = row.get("fuel_savings_pct", "—")
        print(f"  {origin}-{dest} {aircraft}: {saving}%  {status}")

    base = aggregate(base_rows)
    base_exp = performance.SPEED_FUEL_EXPONENT

    def _clear_physics_caches() -> None:
        for _, _, ac in ROUTES:
            get_performance(ac)._ff_cache.clear()
        get_performance("B738")._ff_cache.clear()
        flight_env._STEP_PHASE_CACHE.clear()

    speed_sensitivity = {}
    for label, factor in (("-20pct", 0.8), ("+20pct", 1.2)):
        performance.SPEED_FUEL_EXPONENT = base_exp * factor
        _clear_physics_caches()
        rows = []
        for origin, dest, aircraft in ROUTES:
            row = await run_route(origin, dest, aircraft)
            if "error" not in row:
                rows.append(row)
        speed_sensitivity[label] = aggregate(rows)
        print(f"[DUYARLILIK] Hız-yakıt üssü {label}: ortalama "
              f"{speed_sensitivity[label]['fuel']['mean']}%")
    performance.SPEED_FUEL_EXPONENT = base_exp
    _clear_physics_caches()

    wind_sensitivity = {}
    for label, scale in (("-20pct", 0.8), ("+20pct", 1.2)):
        rows = []
        for origin, dest, aircraft in ROUTES:
            row = await run_route(origin, dest, aircraft, scale=scale)
            if "error" not in row:
                rows.append(row)
        wind_sensitivity[label] = aggregate(rows)
        print(f"[DUYARLILIK] Rüzgâr {label}: ortalama "
              f"{wind_sensitivity[label]['fuel']['mean']}%")

    vs_static_vals = [r["vs_static_physics_score_pct"] for r in base_rows if "vs_static_physics_score_pct" in r]
    vs_static_time_vals = [r["vs_static_physics_time_min"] for r in base_rows if "vs_static_physics_time_min" in r]
    greedy_vs_static_vals = [
        r["greedy_vs_static_physics_score_pct"]
        for r in base_rows if "greedy_vs_static_physics_score_pct" in r
    ]
    step_vals = [r.get("step_changes", 0) for r in base_rows if "error" not in r]
    valid_n = max(len(vs_static_vals), 1)
    summary = {
        "mean_fuel_savings_pct": base["fuel"]["mean"],
        "median_fuel_savings_pct": base["fuel"]["median"],
        "ci95_fuel_savings_pct": base["fuel"]["ci95"],
        "mean_time_savings_pct": base["time"]["mean"],
        "median_time_savings_pct": base["time"]["median"],
        "mean_co2_savings_pct": base["co2"]["mean"],
        "median_co2_savings_pct": base["co2"]["median"],
        "mean_vs_static_physics_score_pct": round(statistics.fmean(vs_static_vals), 3) if vs_static_vals else 0.0,
        "median_vs_static_physics_score_pct": round(statistics.median(vs_static_vals), 3) if vs_static_vals else 0.0,
        "mean_vs_static_physics_time_min": round(statistics.fmean(vs_static_time_vals), 2) if vs_static_time_vals else 0.0,
        "median_vs_static_physics_time_min": round(statistics.median(vs_static_time_vals), 2) if vs_static_time_vals else 0.0,
        "time_win_rate_vs_static_physics_pct": round(
            sum(1 for v in vs_static_time_vals if v >= -1e-6) / max(len(vs_static_time_vals), 1) * 100.0, 1
        ),
        "win_rate_vs_static_physics_pct": round(
            sum(1 for v in vs_static_vals if v >= -1e-6) / valid_n * 100.0, 1
        ),
        "strict_win_rate_vs_static_physics_pct": round(
            sum(1 for v in vs_static_vals if v > 0.0) / valid_n * 100.0, 1
        ),
        "mean_greedy_vs_static_physics_score_pct": round(statistics.fmean(greedy_vs_static_vals), 3) if greedy_vs_static_vals else 0.0,
        "mean_step_climbs": round(statistics.fmean(step_vals), 2) if step_vals else 0.0,
        "identical_routes": sum(1 for r in base_rows if r.get("routes_identical")),
        "measurable_savings_routes": sum(
            1 for r in base_rows if r.get("has_measurable_savings")
        ),
    }

    report = {
        "available": True,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "routes": len(ROUTES),
            "aircraft": sorted({r[2] for r in ROUTES}),
            "weights": {"fuel": 0.4, "time": 0.35, "co2": 0.25},
            "wind": "sabit sentetik alan; 200/250/300/400 hPa",
            "wind_is_synthetic": True,
            "speed_fuel_exponent_base": base_exp,
            "bootstrap_resamples": 2000,
        },
        "routes": base_rows,
        "summary": summary,
        "sensitivity": {
            "speed_fuel_exponent": speed_sensitivity,
            "wind_speed": wind_sensitivity,
        },
        "elapsed_sec": round(time.time() - started, 1),
    }
    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[BENCHMARK] Ortalama {summary['mean_fuel_savings_pct']}% | "
          f"medyan {summary['median_fuel_savings_pct']}% | "
          f"%95 GA {summary['ci95_fuel_savings_pct']}")
    print(f"[BENCHMARK] Rapor: {REPORT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
