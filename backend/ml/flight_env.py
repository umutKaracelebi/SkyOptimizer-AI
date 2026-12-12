"""
SkyOptimizer AI — 4B Pekiştirmeli Öğrenme (RL) Uçuş Ortamı (v3 — Eşit Koşullar).

Özellikler:
  1. Eşit aralıklı 7 yatay koridor şeridi × 3 irtifa katmanı (step-climb dâhil)
     × 5 dinamik Cost Index ofseti (−25 / 0 / +30 / +80 / +150).
  2. Gerçek rota modunda tüm şeritler aynı şerit kerteriziyle (sıfır 60° sapma)
     ve IDW yumuşak 3B rüzgâr enterpolasyonuyla hesaplanır; Statik 2B Fizik ve
     4B RL birebir aynı koridor, rüzgâr ve hava sahasında bağımsız yarışır.
  3. 101 boyutlu küresel farkındalıklı gözlem vektörü: uçak yakıt/zaman ekonomik
     ölçeği, 5 CI ve 3 irtifa maliyet gradyanları, FCOM ağırlık-irtifa tavan
     marjı, kalan uçuş net irtifa avantajı ve 7 şerit × 3 katman rüzgâr haritası.
  4. Potential-based reward shaping (γ=1.0'da toplam maliyeti sıfır sapmayla
     korur) ve son adımda ışınlanmayı engelleyen yumuşak dönüş maskesi.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from optimization.performance import (
    CI_DEFAULT,
    FUEL_PRICE_USD_PER_KG,
    AircraftPerformance,
    get_performance,
)
from services.wind_service import interpolate_wind_uv, wind_map_to_vectors
from utils.geo import fuel_to_co2, great_circle_waypoints, haversine_nm, initial_bearing

# ─── Ortam Sabitleri ────────────────────────────────────────────────
NUM_LANES = 7                              # yatay şeritler: 0..6 (3 = merkez)
CENTER_LANE = 3
MAX_LEVELS = 3                             # her rota için en fazla 3 irtifa katmanı
CI_OFFSETS = (-25.0, 0.0, 30.0, 80.0, 150.0)  # ekonomi / dengeli / orta-hızlı / hızlı / yüksek hızlı
CI_CHOICES = (5.0, 30.0, 60.0, 110.0, 180.0)  # varsayılan CI=30 için karşılıklar
MAX_STEP_CLIMBS = 2                        # gerçekçi ticari uçuş üst sınırı

# 45 ayrık aksiyon: Δlane ∈ {-1,0,+1} × Δalt ∈ {-1,0,+1} × ci_idx ∈ {0..4}
DLANE_VALUES = (-1, 0, 1)
DALT_VALUES = (-1, 0, 1)
NUM_CI = len(CI_OFFSETS)
ACTIONS_PER_LANE = len(DALT_VALUES) * NUM_CI          # 15
NUM_ACTIONS = len(DLANE_VALUES) * ACTIONS_PER_LANE    # 45

# USD birim maliyetleri (astar.py ve rl_planner.py ile birebir aynı)
TIME_COST_USD_PER_MIN = 25.0
CARBON_PRICE_USD_PER_KG = 0.08

# Küresel farkındalıklı gözlem vektörü boyutu
OBS_DIM = 101

TRAIN_AIRCRAFT_TYPES = (
    "B738", "A320", "A321", "B737", "A319",
    "B77W", "B789", "A359", "A333", "E190",
)

# Fizik ve gerçek GFS rüzgâr önbellekleri
_INIT_MASS_CACHE: dict[tuple[str, int], float] = {}
_STEP_PHASE_CACHE: dict[tuple[str, int, int, int, int, int], tuple[float, float, float]] = {}
_GFS_PROFILES: Optional[list[dict]] = None


def effective_ci(ci_idx: int, base_ci: float = CI_DEFAULT) -> float:
    """Kullanıcı taban CI'sı etrafında RL hız ofsetini uygula."""
    return max(0.0, min(200.0, float(base_ci) + CI_OFFSETS[int(ci_idx)]))


def _load_gfs_profiles() -> list[dict]:
    """Eğitimde kullanılmak üzere önbellekteki gerçek GFS rüzgâr profillerini yükle."""
    global _GFS_PROFILES
    if _GFS_PROFILES is not None:
        return _GFS_PROFILES
    path = Path(__file__).resolve().parent / ".cache" / "winds.json"
    profiles: list[dict] = []
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            for val in raw.values():
                if isinstance(val, dict) and "300" in val and "250" in val and "200" in val:
                    profiles.append(val)
        except Exception:
            profiles = []
    _GFS_PROFILES = profiles
    return profiles


def _cached_initial_mass(perf: AircraftPerformance, dist_nm: float) -> float:
    key = (perf.aircraft_type, int(round(dist_nm / 50.0)) * 50)
    val = _INIT_MASS_CACHE.get(key)
    if val is None:
        val = perf.initial_mass(dist_nm)
        _INIT_MASS_CACHE[key] = val
    return val


def _cached_step_phase(
    perf: AircraftPerformance,
    from_ft: float,
    to_ft: float,
    mass_kg: float,
    headwind_kts: float = 0.0,
    cost_index: float = CI_DEFAULT,
) -> tuple[float, float, float]:
    """(fuel_kg, time_min, distance_nm) — rüzgâr ve CI duyarlı önbellekli tırmanma/alçalma."""
    key = (
        perf.aircraft_type,
        int(round(from_ft / 500.0)) * 500,
        int(round(to_ft / 500.0)) * 500,
        int(round(mass_kg / 2000.0)) * 2000,
        int(round(headwind_kts / 10.0)) * 10,
        int(round(cost_index / 10.0)) * 10,
    )
    val = _STEP_PHASE_CACHE.get(key)
    if val is None:
        ph = (
            perf.climb_profile(
                from_ft, to_ft, mass_kg,
                headwind_kts=headwind_kts, cost_index=cost_index,
            )
            if to_ft > from_ft
            else perf.descent_profile(
                from_ft, to_ft, mass_kg,
                headwind_kts=headwind_kts, cost_index=cost_index,
            )
        )
        val = (ph.fuel_kg, ph.time_min, ph.distance_nm)
        _STEP_PHASE_CACHE[key] = val
    return val


def decode_action(action: int) -> tuple[int, int, int]:
    """Aksiyon indeksini (d_lane, d_alt, ci_idx) üçlüsüne çevir."""
    ci_idx = action % NUM_CI
    rem = action // NUM_CI
    d_alt = DALT_VALUES[rem % len(DALT_VALUES)]
    d_lane = DLANE_VALUES[rem // len(DALT_VALUES)]
    return d_lane, d_alt, ci_idx


def encode_action(d_lane: int, d_alt: int, ci_idx: int) -> int:
    """(d_lane, d_alt, ci_idx) üçlüsünü 0..44 aksiyon indeksine çevir."""
    li = DLANE_VALUES.index(d_lane)
    ai = DALT_VALUES.index(d_alt)
    return (li * len(DALT_VALUES) + ai) * NUM_CI + ci_idx


def corridor_offsets_nm(total_dist_nm: float) -> tuple[float, ...]:
    """7 yatay şerit için eşit aralıklı, yumuşak dönüş açılı dik ofsetler (NM)."""
    if total_dist_nm > 2500.0:
        return (-240.0, -160.0, -80.0, 0.0, 80.0, 160.0, 240.0)
    if total_dist_nm > 1200.0:
        return (-135.0, -90.0, -45.0, 0.0, 45.0, 90.0, 135.0)
    if total_dist_nm > 500.0:
        return (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
    if total_dist_nm > 180.0:
        return (-54.0, -36.0, -18.0, 0.0, 18.0, 36.0, 54.0)
    return (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)


def step_count_for_distance(total_dist_nm: float) -> int:
    """Rota mesafesine göre koridor adım sayısı (6..22 arası)."""
    if total_dist_nm > 3000.0:
        return 22
    if total_dist_nm > 1800.0:
        return 18
    if total_dist_nm > 900.0:
        return 14
    if total_dist_nm > 400.0:
        return 10
    if total_dist_nm > 150.0:
        return 8
    return 6


@dataclass
class CorridorScenario:
    """Tek bir uçuş epizodu (gerçek ortak koridor veya eğitim senaryosu)."""
    aircraft_type: str
    total_dist_nm: float
    num_steps: int
    offsets_nm: tuple[float, ...]
    levels: list[tuple[int, float]]        # [(level_mb, alt_ft), ...] (1..3 eleman)
    weights: tuple[float, float, float]    # (w_fuel, w_time, w_co2) toplam=1
    headwind: np.ndarray                   # shape (num_steps, NUM_LANES, MAX_LEVELS)
    crosswind: np.ndarray                  # shape (num_steps, NUM_LANES, MAX_LEVELS)
    blocked: np.ndarray                    # shape (num_steps, NUM_LANES)
    base_ci: float = CI_DEFAULT
    # Gerçek rota modunda düğüm koordinatları ve (u,v) rüzgâr vektörleri
    grid_coords: Optional[list[list[tuple[float, float]]]] = None
    origin_coord: Optional[tuple[float, float]] = None
    dest_coord: Optional[tuple[float, float]] = None
    origin_uv: Optional[np.ndarray] = None  # shape (MAX_LEVELS, 2)
    grid_uv: Optional[np.ndarray] = None    # shape (num_steps, NUM_LANES, MAX_LEVELS, 2)
    origin_elev_ft: float = 0.0
    dest_elev_ft: float = 0.0
    avoid_airspace: bool = True
    blocked_count: int = 0
    airspace_fallback: bool = False


def _slerp_latlon(lat1: float, lon1: float, lat2: float, lon2: float, frac: float) -> tuple[float, float]:
    """İki koordinat arasında tam küresel (great-circle) interpolasyon."""
    if frac <= 0.0:
        return lat1, lon1
    if frac >= 1.0:
        return lat2, lon2
    p1, l1 = math.radians(lat1), math.radians(lon1)
    p2, l2 = math.radians(lat2), math.radians(lon2)
    x1, y1, z1 = math.cos(p1) * math.cos(l1), math.cos(p1) * math.sin(l1), math.sin(p1)
    x2, y2, z2 = math.cos(p2) * math.cos(l2), math.cos(p2) * math.sin(l2), math.sin(p2)
    dot = max(-1.0, min(1.0, x1 * x2 + y1 * y2 + z1 * z2))
    omega = math.acos(dot)
    if omega < 1e-6:
        return lat1, lon1
    s = math.sin(omega)
    a = math.sin((1.0 - frac) * omega) / s
    b = math.sin(frac * omega) / s
    x, y, z = a * x1 + b * x2, a * y1 + b * y2, a * z1 + b * z2
    lat = math.degrees(math.atan2(z, math.hypot(x, y)))
    lon = math.degrees(math.atan2(y, x))
    return lat, lon


def _resample_polyline(pts: list[tuple[float, float]], num_steps: int) -> list[tuple[float, float]]:
    """Verilen (lat, lon) yolunu küresel mesafe bazında `num_steps + 1` eşit noktaya böl."""
    if len(pts) < 2:
        return pts
    cum = [0.0]
    for i in range(1, len(pts)):
        cum.append(cum[-1] + haversine_nm(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]))
    total = cum[-1]
    if total <= 1e-6:
        return [pts[0]] * (num_steps + 1)
    out = [pts[0]]
    for k in range(1, num_steps):
        target = total * (k / num_steps)
        idx = 1
        while idx < len(cum) - 1 and cum[idx] < target:
            idx += 1
        seg_len = max(cum[idx] - cum[idx - 1], 1e-6)
        frac = max(0.0, min(1.0, (target - cum[idx - 1]) / seg_len))
        lat1, lon1 = pts[idx - 1]
        lat2, lon2 = pts[idx]
        out.append(_slerp_latlon(lat1, lon1, lat2, lon2, frac))
    out.append(pts[-1])
    return out


def build_real_scenario(
    *,
    origin: dict,
    destination: dict,
    aircraft_type: str,
    wind_levels: dict,
    weights: dict,
    cost_index: float = CI_DEFAULT,
    avoid_airspace: bool = True,
    centerline_waypoints: Optional[list[dict]] = None,
) -> CorridorScenario:
    """
    Gerçek havalimanları, 3B GFS rüzgârı (IDW enterpolasyonlu) ve kısıtlı hava
    sahalarından ortak 7 şeritli 4B koridor senaryosu kur.

    Eşit koşullar gereği varsayılan olarak saf great-circle ekseni kullanılır;
    Statik 2B Fizik ve 4B RL bu senaryo üzerinde tamamen bağımsız yarışır.
    """
    from services.airspace_service import point_blocked, segment_blocked

    olat, olon = float(origin["latitude"]), float(origin["longitude"])
    dlat, dlon = float(destination["latitude"]), float(destination["longitude"])
    total_dist = haversine_nm(olat, olon, dlat, dlon)
    num_steps = step_count_for_distance(total_dist)
    offsets = corridor_offsets_nm(total_dist)

    perf = get_performance(aircraft_type)
    levels = list(perf.candidate_levels(total_dist))[:MAX_LEVELS]
    if not levels:
        levels = [(300, 30000.0)]

    wf = float(weights.get("fuel", 0.4))
    wt = float(weights.get("time", 0.35))
    wc = float(weights.get("co2", 0.25))
    s = wf + wt + wc
    if s <= 0:
        wf, wt, wc = 0.4, 0.35, 0.25
    else:
        wf, wt, wc = wf / s, wt / s, wc / s

    if centerline_waypoints and len(centerline_waypoints) >= 2:
        raw_pts = [
            (float(wp["latitude"]), float(wp["longitude"]))
            for wp in centerline_waypoints
        ]
        gc_pts = _resample_polyline(raw_pts, num_steps)
    else:
        gc_pts = great_circle_waypoints(olat, olon, dlat, dlon, num_steps)

    grid_coords: list[list[tuple[float, float]]] = []
    for i in range(1, num_steps):
        lat, lon = gc_pts[i]
        seg_brg = initial_bearing(gc_pts[i - 1][0], gc_pts[i - 1][1], lat, lon)
        perp = (seg_brg + 90.0) % 360.0
        cos_lat = max(math.cos(math.radians(lat)), 0.05)
        row = []
        for off in offsets:
            off_deg = off / 60.0
            dlat_off = off_deg * math.cos(math.radians(perp))
            dlon_off = off_deg * math.sin(math.radians(perp)) / cos_lat
            nlat = max(-89.0, min(89.0, lat + dlat_off))
            nlon = ((lon + dlon_off + 180.0) % 360.0) - 180.0
            row.append((nlat, nlon))
        grid_coords.append(row)
    grid_coords.append([(dlat, dlon)] * NUM_LANES)

    wind_vecs: dict[int, list[tuple[float, float, float, float]]] = {
        lv_mb: wind_map_to_vectors(wind_levels.get(lv_mb) or {})
        for lv_mb, _ in levels
    }

    origin_uv = np.zeros((MAX_LEVELS, 2), dtype=np.float32)
    for li, (lv_mb, _) in enumerate(levels):
        u0, v0 = interpolate_wind_uv(wind_vecs.get(lv_mb, []), olat, olon)
        origin_uv[li, 0] = u0
        origin_uv[li, 1] = v0

    grid_uv = np.zeros((num_steps, NUM_LANES, MAX_LEVELS, 2), dtype=np.float32)
    headwind = np.zeros((num_steps, NUM_LANES, MAX_LEVELS), dtype=np.float32)
    crosswind = np.zeros((num_steps, NUM_LANES, MAX_LEVELS), dtype=np.float32)
    blocked = np.zeros((num_steps, NUM_LANES), dtype=bool)
    blocked_count = 0
    airspace_fallback = False

    for step in range(num_steps):
        for lane in range(NUM_LANES):
            tlat, tlon = grid_coords[step][lane]
            # Aynı şerit boyunca gerçek yönelim (eski prev_center 60° sapması giderildi)
            if step == 0:
                p1_lat, p1_lon = olat, olon
            else:
                p1_lat, p1_lon = grid_coords[step - 1][lane]

            brg = initial_bearing(p1_lat, p1_lon, tlat, tlon)
            rad_b = math.radians(brg)
            sb, cb = math.sin(rad_b), math.cos(rad_b)

            if avoid_airspace and step < num_steps - 1:
                is_blk = bool(
                    point_blocked(tlat, tlon)
                    or segment_blocked(p1_lat, p1_lon, tlat, tlon)
                )
                blocked[step, lane] = is_blk
                if is_blk:
                    blocked_count += 1

            for li, (lv_mb, _) in enumerate(levels):
                u2, v2 = interpolate_wind_uv(wind_vecs.get(lv_mb, []), tlat, tlon)
                grid_uv[step, lane, li, 0] = u2
                grid_uv[step, lane, li, 1] = v2
                if step == 0:
                    u1, v1 = float(origin_uv[li, 0]), float(origin_uv[li, 1])
                else:
                    u1 = float(grid_uv[step - 1, lane, li, 0])
                    v1 = float(grid_uv[step - 1, lane, li, 1])
                um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
                headwind[step, lane, li] = -(um * sb + vm * cb)
                crosswind[step, lane, li] = um * cb - vm * sb

        if blocked[step].all():
            blocked[step, :] = False
            airspace_fallback = True

    return CorridorScenario(
        aircraft_type=aircraft_type.upper(),
        total_dist_nm=total_dist,
        num_steps=num_steps,
        offsets_nm=offsets,
        levels=levels,
        weights=(wf, wt, wc),
        headwind=headwind,
        crosswind=crosswind,
        blocked=blocked,
        base_ci=float(cost_index),
        grid_coords=grid_coords,
        origin_coord=(olat, olon),
        dest_coord=(dlat, dlon),
        origin_uv=origin_uv,
        grid_uv=grid_uv,
        origin_elev_ft=float(origin.get("elevation_ft") or 0.0),
        dest_elev_ft=float(destination.get("elevation_ft") or 0.0),
        avoid_airspace=avoid_airspace,
        blocked_count=blocked_count,
        airspace_fallback=airspace_fallback,
    )


def sample_training_scenario(rng: random.Random) -> CorridorScenario:
    """
    RL eğitimi için %45 gerçek GFS dikey rüzgâr profilli, %55 sentetik
    jet-stream ve dikey makas çeşitlendirmeli 7 şeritli 4B uçuş senaryosu üret.
    """
    ac = rng.choice(TRAIN_AIRCRAFT_TYPES)
    if ac in ("B77W", "B789", "A359", "A333"):
        total_dist = math.exp(rng.uniform(math.log(600.0), math.log(5500.0)))
    elif ac == "E190":
        total_dist = math.exp(rng.uniform(math.log(140.0), math.log(1400.0)))
    else:
        total_dist = math.exp(rng.uniform(math.log(160.0), math.log(2600.0)))

    num_steps = step_count_for_distance(total_dist)
    offsets = corridor_offsets_nm(total_dist)
    perf = get_performance(ac)
    levels = list(perf.candidate_levels(total_dist))[:MAX_LEVELS]
    if not levels:
        levels = [(300, 30000.0)]

    mode = rng.random()
    if mode < 0.35:
        wf, wt, wc = 0.40, 0.35, 0.25
    elif mode < 0.55:
        wf, wt, wc = 0.75, 0.15, 0.10
    elif mode < 0.75:
        wf, wt, wc = 0.15, 0.75, 0.10
    else:
        a, b, c = rng.gammavariate(1.2, 1.0), rng.gammavariate(1.2, 1.0), rng.gammavariate(0.8, 1.0)
        s = a + b + c
        wf, wt, wc = a / s, b / s, c / s

    base_ci = rng.choice((0.0, 15.0, 30.0, 30.0, 30.0, 50.0, 80.0, 120.0))

    headwind = np.zeros((num_steps, NUM_LANES, MAX_LEVELS), dtype=np.float32)
    crosswind = np.zeros((num_steps, NUM_LANES, MAX_LEVELS), dtype=np.float32)

    gfs_profiles = _load_gfs_profiles()
    use_gfs = bool(gfs_profiles) and (rng.random() < 0.45)

    if use_gfs:
        # Gerçek GFS dikey rüzgâr profili + koridor boyunca yatay/boylamsal jet çekirdeği
        prof_start = rng.choice(gfs_profiles)
        prof_mid = rng.choice(gfs_profiles)
        prof_end = rng.choice(gfs_profiles)
        route_brg = rng.uniform(0.0, 360.0)
        rad_b = math.radians(route_brg)
        sb, cb = math.sin(rad_b), math.cos(rad_b)
        lat_grad = rng.uniform(-28.0, 28.0)
        jet_amp = rng.uniform(-35.0, 35.0)
        jet_lane = rng.uniform(0.0, float(NUM_LANES - 1))

        for step in range(num_steps):
            frac = step / max(num_steps - 1, 1)
            for li, (lv_mb, _) in enumerate(levels):
                key = str(lv_mb)
                if frac <= 0.5:
                    f2 = frac * 2.0
                    wa = prof_start.get(key) or prof_start.get("300") or {"speed": 30.0, "dir": 270.0}
                    wb = prof_mid.get(key) or prof_mid.get("300") or {"speed": 30.0, "dir": 270.0}
                else:
                    f2 = (frac - 0.5) * 2.0
                    wa = prof_mid.get(key) or prof_mid.get("300") or {"speed": 30.0, "dir": 270.0}
                    wb = prof_end.get(key) or prof_end.get("300") or {"speed": 30.0, "dir": 270.0}
                r1, r2 = math.radians(float(wa["dir"])), math.radians(float(wb["dir"]))
                u = (1.0 - f2) * (-float(wa["speed"]) * math.sin(r1)) + f2 * (-float(wb["speed"]) * math.sin(r2))
                v = (1.0 - f2) * (-float(wa["speed"]) * math.cos(r1)) + f2 * (-float(wb["speed"]) * math.cos(r2))
                base_h = -(u * sb + v * cb)
                base_c = u * cb - v * sb
                for lane in range(NUM_LANES):
                    lane_norm = (lane - CENTER_LANE) / 3.0
                    jet_f = math.exp(-0.5 * ((lane - jet_lane) / 1.4) ** 2)
                    hw = base_h + lat_grad * lane_norm + jet_amp * jet_f + rng.gauss(0.0, 2.5)
                    headwind[step, lane, li] = max(-140.0, min(140.0, hw))
                    crosswind[step, lane, li] = max(-90.0, min(90.0, base_c + rng.gauss(0.0, 4.0)))
    else:
        base_hw = rng.uniform(-55.0, 55.0)
        jet_strength = rng.uniform(15.0, 95.0) * rng.choice([-1.0, 1.0])
        jet_lane_start = rng.uniform(0.0, float(NUM_LANES - 1))
        jet_lane_end = rng.uniform(0.0, float(NUM_LANES - 1))
        jet_level = rng.choice([0, 1, 2]) if len(levels) == 3 else len(levels) - 1
        # Uçuş ortasında değişen dikey makas (step-climb ve step-descent öğrenimi için)
        shear_start = rng.uniform(-35.0, 35.0)
        shear_end = rng.uniform(-35.0, 35.0)
        phase_shift = rng.uniform(0.0, math.pi)
        wave_amp = rng.uniform(5.0, 30.0)
        base_cw = rng.uniform(-35.0, 35.0)

        for step in range(num_steps):
            frac = step / max(num_steps - 1, 1)
            jet_lane = jet_lane_start + (jet_lane_end - jet_lane_start) * frac
            wave = wave_amp * math.sin(math.pi * frac + phase_shift)
            cur_shear = shear_start + (shear_end - shear_start) * frac
            for lane in range(NUM_LANES):
                lane_factor = math.exp(-0.5 * ((lane - jet_lane) / 1.5) ** 2)
                for li in range(len(levels)):
                    lvl_factor = math.exp(-0.7 * (li - jet_level) ** 2)
                    shear = cur_shear * (li - 1)
                    noise = rng.gauss(0.0, 3.0)
                    hw = base_hw + shear + wave + jet_strength * lane_factor * lvl_factor + noise
                    headwind[step, lane, li] = max(-140.0, min(140.0, hw))
                    crosswind[step, lane, li] = max(-90.0, min(90.0, base_cw + rng.gauss(0.0, 6.0)))

    blocked = np.zeros((num_steps, NUM_LANES), dtype=bool)
    if rng.random() < 0.25 and num_steps >= 6:
        for _ in range(rng.randint(1, 2)):
            b_step = rng.randint(1, num_steps - 2)
            b_lane = rng.randint(0, NUM_LANES - 1)
            blocked[b_step, b_lane] = True
            if rng.random() < 0.4 and b_lane + 1 < NUM_LANES:
                blocked[b_step, b_lane + 1] = True

    return CorridorScenario(
        aircraft_type=ac,
        total_dist_nm=total_dist,
        num_steps=num_steps,
        offsets_nm=offsets,
        levels=levels,
        weights=(wf, wt, wc),
        headwind=headwind,
        crosswind=crosswind,
        blocked=blocked,
        base_ci=base_ci,
    )


class Flight4DEnv:
    """
    7 şerit × 3 irtifa × 3 CI ofseti 4B Uçuş Optimizasyonu RL Ortamı.
    """

    def __init__(self, scenario: Optional[CorridorScenario] = None, seed: int = 42):
        self.rng = random.Random(seed)
        self.scenario: Optional[CorridorScenario] = scenario
        self.perf: Optional[AircraftPerformance] = None
        self.step_idx: int = 0
        self.lane: int = CENTER_LANE
        self.alt_idx: int = 0
        self.mass_kg: float = 0.0
        self.initial_mass_kg: float = 0.0
        self.step_climbs: int = 0
        self.total_fuel_kg: float = 0.0
        self.total_time_min: float = 0.0
        self.total_dist_nm: float = 0.0
        self.total_cost_usd: float = 0.0
        self.baseline_step_cost_usd: float = 1.0
        self.time_cost_usd_per_min: float = TIME_COST_USD_PER_MIN
        self._ref_alt_idx: int = 0
        self.climb_extra_cost_by_alt: dict[int, float] = {}
        self.descent_extra_cost_by_alt: dict[int, float] = {}
        self._rem_hw_mean: Optional[np.ndarray] = None
        self.trajectory: list[dict] = []

    def _usd(self, fuel_kg: float, time_min: float) -> float:
        wf, wt, wc = self.scenario.weights
        return (
            wf * fuel_kg * FUEL_PRICE_USD_PER_KG
            + wt * time_min * self.time_cost_usd_per_min
            + wc * fuel_to_co2(fuel_kg) * CARBON_PRICE_USD_PER_KG
        )

    def potential_usd(self, step_idx: int, alt_idx: int) -> float:
        """
        Teleskoplayan dikey potansiyel Φ(t, alt) [USD].

        t=0 ve t>=N'de sıfırdır; ara adımlarda başlangıç tırmanma ve son alçalma
        maliyet farkını 1/N paylarla tüm uçuşa dağıtır. γ=1.0 iken bölüm toplam
        ödülünü sıfır sapmayla korur ve adım 0'daki FL300 mode-collapse'ını önler.
        """
        n = self.scenario.num_steps
        if step_idx <= 0 or step_idx >= n:
            return 0.0
        rem_frac = (n - step_idx) / float(n)
        done_frac = step_idx / float(n)
        return (
            rem_frac * self.climb_extra_cost_by_alt.get(alt_idx, 0.0)
            - done_frac * self.descent_extra_cost_by_alt.get(alt_idx, 0.0)
        )

    def reset(self, scenario: Optional[CorridorScenario] = None) -> tuple[np.ndarray, np.ndarray]:
        """Yeni uçuş başlat; (obs, action_mask) döndür."""
        if scenario is not None:
            self.scenario = scenario
        elif self.scenario is None:
            self.scenario = sample_training_scenario(self.rng)

        sc = self.scenario
        self.perf = get_performance(sc.aircraft_type)
        self.time_cost_usd_per_min = self.perf.time_cost_usd_per_min()
        self.step_idx = 0
        self.lane = CENTER_LANE
        self.initial_mass_kg = _cached_initial_mass(self.perf, sc.total_dist_nm + 150.0)
        self.mass_kg = self.initial_mass_kg
        max_init_alt = self.perf.max_cruise_alt_ft(self.initial_mass_kg)
        legal_init = [i for i, (_, af) in enumerate(sc.levels) if i == 0 or af <= max_init_alt]
        max_legal_idx = legal_init[-1] if legal_init else 0
        # Adım 0'da d_alt ∈ {-1, 0, +1} ile tüm legal başlangıç irtifalarına tek hamlede erişim
        self.alt_idx = min(len(sc.levels) // 2, max_legal_idx)
        self._ref_alt_idx = max_legal_idx
        self.step_climbs = 0
        self.total_fuel_kg = 0.0
        self.total_time_min = 0.0
        self.total_dist_nm = 0.0
        self.total_cost_usd = 0.0
        self.trajectory = []

        # Kalan uçuş ortalama rüzgâr haritası (suffix mean): O(N * 7 * 3)
        n = sc.num_steps
        rem_hw = np.zeros_like(sc.headwind, dtype=np.float32)
        running = np.zeros((NUM_LANES, MAX_LEVELS), dtype=np.float32)
        for t in range(n - 1, -1, -1):
            running += sc.headwind[t]
            rem_hw[t] = running / float(n - t)
        self._rem_hw_mean = rem_hw

        # Enerji korunumu: adım 0 tırmanma ve son adım alçalma farkı (gerçek rüzgâr/CI ile)
        self.climb_extra_cost_by_alt = {}
        self.descent_extra_cost_by_alt = {}
        est_land_mass = max(self.perf.oew, self.initial_mass_kg * 0.85)
        for li, (_, alt_ft) in enumerate(sc.levels):
            hw0 = float(sc.headwind[0, CENTER_LANE, li])
            hw_end = float(sc.headwind[n - 1, CENTER_LANE, li])
            cf, ct, cd = _cached_step_phase(
                self.perf, sc.origin_elev_ft, alt_ft, self.initial_mass_kg,
                headwind_kts=hw0, cost_index=sc.base_ci,
            )
            df, dt, dd = _cached_step_phase(
                self.perf, alt_ft, sc.dest_elev_ft, est_land_mass,
                headwind_kts=hw_end, cost_index=sc.base_ci,
            )
            fpn0, mpn0, _, _, _ = self.perf.cruise_flow_per_nm(
                self.initial_mass_kg, sc.base_ci, alt_ft, hw0
            )
            fpn_e, mpn_e, _, _, _ = self.perf.cruise_flow_per_nm(
                est_land_mass, sc.base_ci, alt_ft, hw_end
            )
            c_ex_f, c_ex_t = cf - fpn0 * cd, ct - mpn0 * cd
            d_ex_f, d_ex_t = df - fpn_e * dd, dt - mpn_e * dd
            self.climb_extra_cost_by_alt[li] = self._usd(c_ex_f, c_ex_t)
            self.descent_extra_cost_by_alt[li] = self._usd(d_ex_f, d_ex_t)

        nom_dist = sc.total_dist_nm / max(n, 1)
        nom_alt = sc.levels[self.alt_idx][1]
        fpn, mpn, _, _, _ = self.perf.cruise_flow_per_nm(
            self.mass_kg, sc.base_ci, nom_alt, 0.0
        )
        self.baseline_step_cost_usd = max(10.0, self._usd(fpn * nom_dist, mpn * nom_dist))

        return self._get_obs(), self.action_mask()

    def _segment_distance_nm(self, step: int, from_lane: int, to_lane: int) -> float:
        sc = self.scenario
        if sc.grid_coords is not None and sc.origin_coord is not None:
            p1 = sc.origin_coord if step == 0 else sc.grid_coords[step - 1][from_lane]
            p2 = sc.grid_coords[step][to_lane]
            return max(1.0, haversine_nm(p1[0], p1[1], p2[0], p2[1]))
        dx = sc.total_dist_nm / sc.num_steps
        y1 = 0.0 if step == 0 else sc.offsets_nm[from_lane]
        y2 = 0.0 if step == sc.num_steps - 1 else sc.offsets_nm[to_lane]
        return math.hypot(dx, y2 - y1)

    def _segment_headwind_kts(
        self, step: int, from_lane: int, to_lane: int, alt_idx: int
    ) -> float:
        """Gerçek (from_coord → to_coord) yönüne göre tam orta nokta headwind."""
        sc = self.scenario
        if (
            sc.grid_coords is not None
            and sc.origin_coord is not None
            and sc.grid_uv is not None
            and sc.origin_uv is not None
        ):
            p1 = sc.origin_coord if step == 0 else sc.grid_coords[step - 1][from_lane]
            p2 = sc.grid_coords[step][to_lane]
            brg = initial_bearing(p1[0], p1[1], p2[0], p2[1])
            rad_b = math.radians(brg)
            if step == 0:
                u1, v1 = float(sc.origin_uv[alt_idx, 0]), float(sc.origin_uv[alt_idx, 1])
            else:
                u1 = float(sc.grid_uv[step - 1, from_lane, alt_idx, 0])
                v1 = float(sc.grid_uv[step - 1, from_lane, alt_idx, 1])
            u2 = float(sc.grid_uv[step, to_lane, alt_idx, 0])
            v2 = float(sc.grid_uv[step, to_lane, alt_idx, 1])
            um, vm = 0.5 * (u1 + u2), 0.5 * (v1 + v2)
            return -(um * math.sin(rad_b) + vm * math.cos(rad_b))
        return float(sc.headwind[step, to_lane, alt_idx])

    def action_mask(self) -> np.ndarray:
        """
        Geçerli aksiyon maskesi (shape=(27,), dtype=bool).

        Yumuşak dönüş kısıtı: `abs(next_lane - CENTER_LANE) <= rem_after`
        ile uçak son adımda ani ışınlanma yapmadan hedefe pürüzsüz yaklaşır.
        """
        sc = self.scenario
        n_levels = len(sc.levels)
        mask = np.zeros(NUM_ACTIONS, dtype=bool)
        is_last = self.step_idx == sc.num_steps - 1
        rem_after = max(0, (sc.num_steps - 1) - self.step_idx)
        allow_alt_change = (self.step_idx == 0) or (
            not is_last and self.step_climbs < MAX_STEP_CLIMBS
        )
        max_alt_now = self.perf.max_cruise_alt_ft(self.mass_kg)

        for a in range(NUM_ACTIONS):
            d_lane, d_alt, _ = decode_action(a)
            next_lane = self.lane + d_lane
            if not (0 <= next_lane < NUM_LANES):
                continue
            if abs(next_lane - CENTER_LANE) > rem_after:
                continue
            if not is_last and sc.blocked[self.step_idx, next_lane]:
                continue
            if not allow_alt_change and d_alt != 0:
                continue
            next_alt = self.alt_idx + d_alt
            if not (0 <= next_alt < n_levels):
                continue
            # FCOM ağırlık-irtifa zarfı: ağır kütlede tavan üstü FL maskelenir
            if next_alt > 0 and sc.levels[next_alt][1] > max_alt_now:
                continue
            mask[a] = True

        # Kısıtlı hava sahası geçerli dönüş koridorunu tamamen tıkarsa yumuşak düşüş
        if not mask.any():
            for a in range(NUM_ACTIONS):
                d_lane, d_alt, _ = decode_action(a)
                next_lane = self.lane + d_lane
                next_alt = self.alt_idx + d_alt
                if not (0 <= next_lane < NUM_LANES and 0 <= next_alt < n_levels):
                    continue
                if abs(next_lane - CENTER_LANE) > rem_after:
                    continue
                if not allow_alt_change and d_alt != 0:
                    continue
                if next_alt > 0 and sc.levels[next_alt][1] > max_alt_now:
                    continue
                mask[a] = True

        if not mask.any():
            for a in range(NUM_ACTIONS):
                d_lane, d_alt, _ = decode_action(a)
                next_lane = self.lane + d_lane
                next_alt = self.alt_idx + d_alt
                if (0 <= next_lane < NUM_LANES) and (0 <= next_alt < n_levels):
                    if not (is_last and d_alt != 0):
                        mask[a] = True
        return mask

    def _initial_climb_extra_usd(self, alt_ft: float, hw: float, ci: float) -> float:
        """Adım 0 gerçek (CI, rüzgâr, irtifa) değerleriyle tırmanma ek maliyeti."""
        sc = self.scenario
        cf, ct, cd = _cached_step_phase(
            self.perf, sc.origin_elev_ft, alt_ft, self.initial_mass_kg,
            headwind_kts=hw, cost_index=ci,
        )
        fpn0, mpn0, _, _, _ = self.perf.cruise_flow_per_nm(
            self.initial_mass_kg, ci, alt_ft, hw
        )
        return self._usd(cf - fpn0 * cd, ct - mpn0 * cd)

    def _final_descent_extra_usd(
        self, alt_ft: float, hw: float, ci: float, mass_kg: float
    ) -> float:
        """Son adım gerçek (CI, rüzgâr, irtifa, kütle) değerleriyle alçalma ek maliyeti."""
        sc = self.scenario
        df, dt, dd = _cached_step_phase(
            self.perf, alt_ft, sc.dest_elev_ft, mass_kg,
            headwind_kts=hw, cost_index=ci,
        )
        fpn_e, mpn_e, _, _, _ = self.perf.cruise_flow_per_nm(
            mass_kg, ci, alt_ft, hw
        )
        return self._usd(df - fpn_e * dd, dt - mpn_e * dd)

    def _get_obs(self) -> np.ndarray:
        """101 boyutlu küresel farkındalıklı gözlem vektörü."""
        sc = self.scenario
        perf = self.perf
        n_levels = len(sc.levels)
        n = sc.num_steps
        step = min(self.step_idx, n - 1)
        next_step = min(self.step_idx + 1, n - 1)
        wf, wt, wc = sc.weights

        obs = np.zeros(OBS_DIM, dtype=np.float32)

        # ── 0..15: Uçuş ve uçak durumu ──────────────────────────────
        obs[0] = self.step_idx / max(n, 1)
        obs[1] = (n - 1 - self.step_idx) / max(n, 1)
        obs[2] = math.log1p(sc.total_dist_nm) / 9.0
        dx = sc.total_dist_nm / max(n, 1)
        obs[3] = dx / 300.0
        obs[4] = (self.lane - CENTER_LANE) / float(CENTER_LANE)
        obs[5] = self.alt_idx / max(n_levels - 1, 1)
        cur_alt = sc.levels[self.alt_idx][1]
        obs[6] = cur_alt / 40000.0
        obs[7] = (self.mass_kg - perf.oew) / max(perf.mtow - perf.oew, 1.0)
        obs[8] = perf.nominal_mach
        obs[9] = n_levels / float(MAX_LEVELS)
        obs[10], obs[11], obs[12] = wf, wt, wc
        obs[13] = sc.base_ci / 200.0
        obs[14] = min(self.step_climbs / float(MAX_STEP_CLIMBS), 1.0)
        obs[15] = 1.0 if self.step_idx == 0 else 0.0

        # ── 16..30: Uçak ekonomik ölçeği, 5 CI / 3 irtifa gradyanı & FCOM tavan marjı ──
        cur_hw = float(sc.headwind[step, self.lane, self.alt_idx])
        cur_fpn, cur_mpn, _, _, _ = perf.cruise_flow_per_nm(
            self.mass_kg, sc.base_ci, cur_alt, cur_hw
        )
        cur_fuel_usd = wf * cur_fpn * FUEL_PRICE_USD_PER_KG + wc * fuel_to_co2(cur_fpn) * CARBON_PRICE_USD_PER_KG
        cur_time_usd = wt * cur_mpn * self.time_cost_usd_per_min
        cur_usd_nm = max(cur_fuel_usd + cur_time_usd, 1e-4)

        # 16: Log yakıt/zaman maliyet oranı (E190 vs B77W ölçek farkını doğrudan verir)
        obs[16] = math.log((cur_fuel_usd + 1e-4) / (cur_time_usd + 1e-4))

        # 17..21: 5 CI seçeneğinin anlık USD/NM göreli farkı
        for ci_i in range(NUM_CI):
            ci_val = effective_ci(ci_i, sc.base_ci)
            fpn_c, mpn_c, _, _, _ = perf.cruise_flow_per_nm(
                self.mass_kg, ci_val, cur_alt, cur_hw
            )
            usd_c = self._usd(fpn_c, mpn_c)
            obs[17 + ci_i] = max(-5.0, min(5.0, ((usd_c / cur_usd_nm) - 1.0) * 20.0))

        # 22..24: 3 irtifa katmanının anlık USD/NM farkı (rüzgâr + TAS + yakıt dâhil)
        for li in range(MAX_LEVELS):
            if li < n_levels:
                hw_l = float(sc.headwind[step, self.lane, li])
                fpn_l, mpn_l, _, _, _ = perf.cruise_flow_per_nm(
                    self.mass_kg, sc.base_ci, sc.levels[li][1], hw_l
                )
                usd_l = self._usd(fpn_l, mpn_l)
                obs[22 + li] = max(-5.0, min(5.0, ((usd_l / cur_usd_nm) - 1.0) * 10.0))
            else:
                obs[22 + li] = 2.0

        # 25..27: Net kalan uçuş irtifa avantajı (tırmanma + kalan ortalama rüzgâr + iniş)
        rem_steps = max(n - self.step_idx, 1)
        rem_dist = dx * rem_steps
        est_mid_mass = max(perf.oew, self.mass_kg - 0.5 * cur_fpn * rem_dist)
        est_costs = []
        for li in range(n_levels):
            alt_l = sc.levels[li][1]
            rem_hw_l = float(self._rem_hw_mean[step, self.lane, li])
            fpn_r, mpn_r, _, _, _ = perf.cruise_flow_per_nm(
                est_mid_mass, sc.base_ci, alt_l, rem_hw_l
            )
            rem_cruise_usd = self._usd(fpn_r * rem_dist, mpn_r * rem_dist)
            trans_usd = 0.0
            if self.step_idx == 0:
                trans_usd += self.climb_extra_cost_by_alt.get(li, 0.0)
            elif li != self.alt_idx:
                ph_f, ph_t, ph_d = _cached_step_phase(
                    perf, cur_alt, alt_l, self.mass_kg,
                    headwind_kts=float(sc.headwind[step, self.lane, li]),
                    cost_index=sc.base_ci,
                )
                trans_usd += self._usd(ph_f - fpn_r * ph_d, ph_t - mpn_r * ph_d)
            trans_usd += self.descent_extra_cost_by_alt.get(li, 0.0)
            est_costs.append(rem_cruise_usd + trans_usd)

        base_rem_cost = max(cur_usd_nm * rem_dist, 10.0)
        cur_est_cost = est_costs[self.alt_idx]
        for li in range(MAX_LEVELS):
            if li < n_levels:
                obs[25 + li] = max(-5.0, min(5.0, ((est_costs[li] - cur_est_cost) / base_rem_cost) * 10.0))
            else:
                obs[25 + li] = 2.0

        # 28..30: FCOM ağırlık-irtifa tavan marjı (pozitif = tavan açık, negatif = henüz kilitli)
        max_alt_now = perf.max_cruise_alt_ft(self.mass_kg)
        for li in range(MAX_LEVELS):
            if li < n_levels:
                alt_l = sc.levels[li][1]
                obs[28 + li] = max(-2.0, min(2.0, (max_alt_now - alt_l) / 10000.0))
            else:
                obs[28 + li] = -2.0

        # ── 31..35: Hava sahası engelleri (mevcut + sonraki adım) ───
        for i, dl in enumerate(DLANE_VALUES):
            nl = self.lane + dl
            if 0 <= nl < NUM_LANES:
                obs[31 + i] = 1.0 if sc.blocked[step, nl] else 0.0
            else:
                obs[31 + i] = 1.0
        for i, dl in enumerate((-1, 1)):
            nl = self.lane + dl
            if 0 <= nl < NUM_LANES:
                obs[34 + i] = 1.0 if sc.blocked[next_step, nl] else 0.0
            else:
                obs[34 + i] = 1.0

        # ── 36..38: Yerel mesafe sapması ────────────────────────────
        for i, dl in enumerate(DLANE_VALUES):
            nl = max(0, min(NUM_LANES - 1, self.lane + dl))
            d_seg = self._segment_distance_nm(step, self.lane, nl)
            obs[36 + i] = (d_seg - dx) / max(dx, 1.0)

        # ── 39..47: Mevcut adım yerel rüzgâr (lane±1 × 3 irtifa) ────
        idx = 39
        for dl in DLANE_VALUES:
            nl = max(0, min(NUM_LANES - 1, self.lane + dl))
            for li in range(MAX_LEVELS):
                li_eff = min(li, n_levels - 1)
                obs[idx] = float(sc.headwind[step, nl, li_eff]) / 100.0
                idx += 1

        # ── 48..56: Sonraki adım yerel rüzgâr (lane±1 × 3 irtifa) ───
        for dl in DLANE_VALUES:
            nl = max(0, min(NUM_LANES - 1, self.lane + dl))
            for li in range(MAX_LEVELS):
                li_eff = min(li, n_levels - 1)
                obs[idx] = float(sc.headwind[next_step, nl, li_eff]) / 100.0
                idx += 1

        # ── 57..77: Küresel koridor rüzgârı (tüm 7 şerit × 3 irtifa, mevcut adım göreli)
        for l_i in range(NUM_LANES):
            for li in range(MAX_LEVELS):
                li_eff = min(li, n_levels - 1)
                obs[idx] = (float(sc.headwind[step, l_i, li_eff]) - cur_hw) / 100.0
                idx += 1

        # ── 78..98: Küresel kalan ortalama rüzgâr (tüm 7 şerit × 3 irtifa, göreli)
        cur_rem_hw = float(self._rem_hw_mean[step, self.lane, self.alt_idx])
        for l_i in range(NUM_LANES):
            for li in range(MAX_LEVELS):
                li_eff = min(li, n_levels - 1)
                obs[idx] = (float(self._rem_hw_mean[step, l_i, li_eff]) - cur_rem_hw) / 100.0
                idx += 1

        # ── 99..100: Dönüş aciliyeti ve yan rüzgâr ──────────────────
        rem_after = max(n - 1 - self.step_idx, 1)
        obs[99] = abs(self.lane - CENTER_LANE) / float(rem_after)
        obs[100] = float(sc.crosswind[step, self.lane, self.alt_idx]) / 100.0

        return obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """Bir koridor adımı ilerle; (next_obs, reward, done, info) döndür."""
        sc = self.scenario
        perf = self.perf
        d_lane, d_alt, ci_idx = decode_action(int(action))
        is_last = self.step_idx == sc.num_steps - 1

        next_lane = max(0, min(NUM_LANES - 1, self.lane + d_lane))
        if is_last:
            next_lane = CENTER_LANE
        next_alt_idx = max(0, min(len(sc.levels) - 1, self.alt_idx + d_alt))
        ci = effective_ci(ci_idx, sc.base_ci)

        seg_dist = self._segment_distance_nm(self.step_idx, self.lane, next_lane)
        prev_alt_ft = sc.levels[self.alt_idx][1]
        next_level_mb, next_alt_ft = sc.levels[next_alt_idx]
        hw = self._segment_headwind_kts(self.step_idx, self.lane, next_lane, next_alt_idx)

        step_fuel = 0.0
        step_time = 0.0
        cruise_dist = seg_dist
        is_step_change = (self.step_idx > 0) and (next_alt_idx != self.alt_idx)

        if is_step_change:
            self.step_climbs += 1
            ph_fuel, ph_time, ph_dist = _cached_step_phase(
                perf, prev_alt_ft, next_alt_ft, self.mass_kg,
                headwind_kts=hw, cost_index=ci,
            )
            if ph_dist < cruise_dist:
                step_fuel += ph_fuel
                step_time += ph_time
                cruise_dist -= ph_dist
            else:
                frac = cruise_dist / max(ph_dist, 1e-6)
                step_fuel += ph_fuel * frac
                step_time += ph_time * frac
                cruise_dist = 0.0

        if cruise_dist > 0:
            fpn, mpn, _, _, _ = perf.cruise_flow_per_nm(
                max(perf.oew, self.mass_kg - step_fuel), ci, next_alt_ft, hw
            )
            step_fuel += fpn * cruise_dist
            step_time += mpn * cruise_dist

        step_cost_usd = self._usd(step_fuel, step_time)

        # Enerji korunumu: adım 0'da gerçek (CI, rüzgâr) başlangıç tırmanışı,
        # son adımda gerçek (CI, rüzgâr, iniş kütlesi) son alçalma ek maliyeti
        # (`evaluate_route_4d` ile birebir hizalı).
        phase_extra = 0.0
        if self.step_idx == 0:
            phase_extra += self._initial_climb_extra_usd(next_alt_ft, hw, ci)
        if is_last:
            end_mass = max(perf.oew, self.mass_kg - step_fuel)
            phase_extra += self._final_descent_extra_usd(next_alt_ft, hw, ci, end_mass)
        step_cost_usd += phase_extra

        # Potential-based shaping (toplam bölüm ödülü = tam maliyet tasarrufu)
        phi_prev = self.potential_usd(self.step_idx, self.alt_idx)
        phi_next = self.potential_usd(self.step_idx + 1, next_alt_idx)
        shaped_step_cost = step_cost_usd - (phi_next - phi_prev)

        # Merkez şerit / legal başlangıç irtifası / taban CI referans adım maliyeti
        ref_alt_idx = self._ref_alt_idx
        ref_alt_ft = sc.levels[ref_alt_idx][1]
        ref_dist = self._segment_distance_nm(self.step_idx, CENTER_LANE, CENTER_LANE)
        ref_hw = self._segment_headwind_kts(self.step_idx, CENTER_LANE, CENTER_LANE, ref_alt_idx)
        rfpn, rmpn, _, _, _ = perf.cruise_flow_per_nm(
            self.mass_kg, sc.base_ci, ref_alt_ft, ref_hw
        )
        ref_cost_usd = self._usd(rfpn * ref_dist, rmpn * ref_dist)
        if self.step_idx == 0:
            ref_cost_usd += self.climb_extra_cost_by_alt.get(ref_alt_idx, 0.0)
        if is_last:
            ref_cost_usd += self.descent_extra_cost_by_alt.get(ref_alt_idx, 0.0)
        ref_phi_prev = self.potential_usd(self.step_idx, ref_alt_idx)
        ref_phi_next = self.potential_usd(self.step_idx + 1, ref_alt_idx)
        ref_shaped_cost = ref_cost_usd - (ref_phi_next - ref_phi_prev)

        smooth_penalty = 0.002 if is_step_change else 0.0
        reward = ((ref_shaped_cost - shaped_step_cost) / self.baseline_step_cost_usd) * 10.0 - smooth_penalty
        reward = max(-20.0, min(20.0, reward))

        self.mass_kg = max(perf.oew, self.mass_kg - step_fuel)
        self.total_fuel_kg += step_fuel
        self.total_time_min += step_time
        self.total_dist_nm += seg_dist
        self.total_cost_usd += step_cost_usd

        self.trajectory.append({
            "step": self.step_idx,
            "from_lane": self.lane,
            "to_lane": next_lane,
            "level_mb": next_level_mb,
            "altitude_ft": next_alt_ft,
            "cost_index": ci,
            "distance_nm": seg_dist,
            "headwind_kts": hw,
            "fuel_kg": step_fuel,
            "time_min": step_time,
            "is_step_change": is_step_change,
        })

        self.lane = next_lane
        self.alt_idx = next_alt_idx
        self.step_idx += 1
        done = self.step_idx >= sc.num_steps

        info = {
            "total_fuel_kg": self.total_fuel_kg,
            "total_time_min": self.total_time_min,
            "total_dist_nm": self.total_dist_nm,
            "total_cost_usd": self.total_cost_usd,
            "step_climbs": self.step_climbs,
        }
        next_obs = np.zeros(OBS_DIM, dtype=np.float32) if done else self._get_obs()
        return next_obs, float(reward), done, info

    def evaluate_baseline_center(self) -> float:
        """Sabit merkez şerit + kalkışta legal en yüksek irtifa + taban CI toplam maliyeti."""
        sc = self.scenario
        perf = self.perf
        alt_idx = self._ref_alt_idx
        alt_ft = sc.levels[alt_idx][1]
        mass = self.initial_mass_kg
        total_cost = (
            self.climb_extra_cost_by_alt.get(alt_idx, 0.0)
            + self.descent_extra_cost_by_alt.get(alt_idx, 0.0)
        )
        for step in range(sc.num_steps):
            dist = self._segment_distance_nm(step, CENTER_LANE, CENTER_LANE)
            hw = self._segment_headwind_kts(step, CENTER_LANE, CENTER_LANE, alt_idx)
            fpn, mpn, _, _, _ = perf.cruise_flow_per_nm(mass, sc.base_ci, alt_ft, hw)
            f = fpn * dist
            t = mpn * dist
            mass = max(perf.oew, mass - f)
            total_cost += self._usd(f, t)
        return total_cost
