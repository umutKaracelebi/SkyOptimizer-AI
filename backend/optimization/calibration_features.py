"""
Gerçek uçuş kalibrasyon modelinin özellik tanımı.

Eğitim (ml/train_calibration.py) ve çıkarım (optimization/flight_calibration.py)
aynı fonksiyonu kullanır; böylece feature skew oluşmaz.
"""

from __future__ import annotations

import math
from typing import Optional

FEATURE_NAMES = [
    "log_distance",
    "headwind_kts",
    "crosswind_kts",
    "wind_speed_kts",
    "cruise_alt_ft_10k",
    "oew_10t",
    "mtow_10t",
    "nominal_mach",
    "mid_lat_norm",
    "mid_lon_sin",
    "mid_lon_cos",
    "bearing_sin",
    "bearing_cos",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "aircraft_class_code",
]

CLASS_CODES = {
    "turboprop": 0,
    "regional": 1,
    "narrow": 2,
    "wide": 3,
    "heavy": 3,
    "unknown": 1,
}


def build_feature_vector(
    *,
    distance_nm: float,
    headwind_kts: float,
    crosswind_kts: float,
    wind_speed_kts: float,
    cruise_alt_ft: float,
    oew_kg: float,
    mtow_kg: float,
    nominal_mach: float,
    mid_lat: float,
    mid_lon: float,
    bearing_deg: float,
    month: int,
    hour: int,
    aircraft_class: Optional[str],
) -> list[float]:
    """Tek bir uçuş için model girdisini üret (FEATURE_NAMES sırasıyla)."""
    brg = math.radians(bearing_deg)
    lon = math.radians(mid_lon)
    hour_ang = 2.0 * math.pi * (hour % 24) / 24.0
    month_ang = 2.0 * math.pi * ((month - 1) % 12) / 12.0
    return [
        math.log1p(max(distance_nm, 0.0)),
        float(headwind_kts),
        float(crosswind_kts),
        float(wind_speed_kts),
        float(cruise_alt_ft) / 10000.0,
        float(oew_kg) / 10000.0,
        float(mtow_kg) / 10000.0,
        float(nominal_mach),
        float(mid_lat) / 90.0,
        math.sin(lon),
        math.cos(lon),
        math.sin(brg),
        math.cos(brg),
        math.sin(hour_ang),
        math.cos(hour_ang),
        math.sin(month_ang),
        math.cos(month_ang),
        float(CLASS_CODES.get((aircraft_class or "unknown").lower(), 1)),
    ]


def wind_components(speed_kts: float, direction_deg: float, bearing_deg: float):
    """Rüzgârı along-track (headwind) ve cross-track bileşenlerine ayır."""
    if speed_kts is None or direction_deg is None:
        return 0.0, 0.0
    rad = math.radians(float(direction_deg))
    u = -float(speed_kts) * math.sin(rad)
    v = -float(speed_kts) * math.cos(rad)
    brg = math.radians(float(bearing_deg))
    headwind = -(u * math.sin(brg) + v * math.cos(brg))
    crosswind = u * math.cos(brg) - v * math.sin(brg)
    return headwind, crosswind
