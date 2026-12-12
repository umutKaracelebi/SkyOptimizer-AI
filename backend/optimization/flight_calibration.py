"""
Gerçek ADS-B verisiyle eğitilmiş uçuş süresi kalibrasyonu.

Fizik motoru rota/irtifa/yakıt hesabını yapar; bu modül gerçek uçuşlardan
öğrenilen operasyonel süre sapmasını ve belirsizliğini ekler. Model veya
PyTorch yoksa **sessizce devre dışı** kalır; API fizik sonuçlarını döndürmeye
devam eder.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

from optimization.calibration_features import (
    FEATURE_NAMES,
    build_feature_vector,
    wind_components,
)

MODEL_FILE = Path(__file__).resolve().parent.parent / "ml" / "calibration_model.pt"
METRICS_FILE = Path(__file__).resolve().parent.parent / "ml" / "calibration_metrics.json"
Z80 = 1.2815515655446004
Z90 = 1.6448536269514722


class _CalibrationNet:
    """Eğitimdeki mimarinin torch'suz tanımı; yalnızca state_dict yükler."""

    @staticmethod
    def build(torch, input_dim: int, hidden: int):
        nn = torch.nn

        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.body = nn.Sequential(
                    nn.Linear(input_dim, hidden),
                    nn.SiLU(),
                    nn.Dropout(0.15),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Dropout(0.10),
                    nn.Linear(hidden, hidden // 2),
                    nn.SiLU(),
                )
                self.mu = nn.Linear(hidden // 2, 1)
                self.log_sigma = nn.Linear(hidden // 2, 1)

            def forward(self, x):
                h = self.body(x)
                return self.mu(h).squeeze(-1), self.log_sigma(h).squeeze(-1)

        return Net()


class FlightTimeCalibration:
    """Lazy-load edilen tek örnek (singleton) kalibrasyon modeli."""

    def __init__(self) -> None:
        self._loaded = False
        self.available = False
        self.reason: Optional[str] = None
        self._torch = None
        self._model = None
        self._mean = None
        self._scale = None
        self.metrics: dict = {}

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not MODEL_FILE.exists():
            self.reason = "Kalibrasyon modeli henüz eğitilmedi."
            return
        try:
            import torch
        except Exception:
            self.reason = "PyTorch kurulu değil; kalibrasyon devre dışı."
            return
        try:
            ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
            if ckpt.get("feature_names") != FEATURE_NAMES:
                self.reason = "Model özellik şeması kodla uyuşmuyor."
                return
            net = _CalibrationNet.build(
                torch, int(ckpt["input_dim"]), int(ckpt.get("hidden", 128))
            )
            net.load_state_dict(ckpt["model_state"])
            net.eval()
            self._torch = torch
            self._model = net
            self._mean = ckpt["scaler_mean"]
            self._scale = ckpt["scaler_scale"]
            if METRICS_FILE.exists():
                self.metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            self.available = True
        except Exception as exc:
            self.reason = f"Kalibrasyon modeli yüklenemedi: {exc}"

    def predict(
        self,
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
    ) -> dict:
        self._load()
        if not self.available:
            return {"available": False, "reason": self.reason}

        dataset = self.metrics.get("dataset") or {}
        d_min = dataset.get("distance_min_nm")
        d_max = dataset.get("distance_max_nm")
        alt_min = dataset.get("cruise_alt_min_ft")
        alt_max = dataset.get("cruise_alt_max_ft")
        if d_min is not None and d_max is not None and not (
            float(d_min) <= float(distance_nm) <= float(d_max)
        ):
            return {
                "available": False,
                "reason": (
                    "Rota mesafesi kalibrasyon veri aralığının dışında "
                    f"({d_min:.0f}-{d_max:.0f} nm); fizik sonucu kullanılmalı."
                ),
                "out_of_distribution": True,
            }
        if alt_min is not None and alt_max is not None and not (
            float(alt_min) <= float(cruise_alt_ft) <= float(alt_max)
        ):
            return {
                "available": False,
                "reason": (
                    "Cruise irtifası kalibrasyon veri aralığının dışında "
                    f"({alt_min:.0f}-{alt_max:.0f} ft); fizik sonucu kullanılmalı."
                ),
                "out_of_distribution": True,
            }

        torch = self._torch
        row = build_feature_vector(
            distance_nm=distance_nm,
            headwind_kts=headwind_kts,
            crosswind_kts=crosswind_kts,
            wind_speed_kts=wind_speed_kts,
            cruise_alt_ft=cruise_alt_ft,
            oew_kg=oew_kg,
            mtow_kg=mtow_kg,
            nominal_mach=nominal_mach,
            mid_lat=mid_lat,
            mid_lon=mid_lon,
            bearing_deg=bearing_deg,
            month=month,
            hour=hour,
            aircraft_class=aircraft_class,
        )
        x = torch.tensor(
            [(row[i] - self._mean[i]) / self._scale[i] for i in range(len(row))],
            dtype=torch.float32,
        ).unsqueeze(0)
        with torch.no_grad():
            mu, log_sigma = self._model(x)
        mu_f = float(mu.item())
        sigma_f = float(log_sigma.exp().clamp(0.01, 0.60).item())
        factor = math.exp(mu_f)
        if not 0.70 <= factor <= 1.60:
            return {
                "available": False,
                "reason": (
                    f"Kalibrasyon faktörü ({factor:.2f}) eğitim aralığı dışında; "
                    "güvenilir kabul edilmedi."
                ),
                "out_of_distribution": True,
            }

        test_metrics = (self.metrics.get("metrics") or {}).get("ml_calibrated", {})
        physics_metrics = (self.metrics.get("metrics") or {}).get("physics", {})
        return {
            "available": True,
            "time_factor": round(factor, 4),
            "log_sigma": round(sigma_f, 4),
            "interval_80_time_factor": [
                round(math.exp(mu_f - Z80 * sigma_f), 4),
                round(math.exp(mu_f + Z80 * sigma_f), 4),
            ],
            "interval_90_time_factor": [
                round(math.exp(mu_f - Z90 * sigma_f), 4),
                round(math.exp(mu_f + Z90 * sigma_f), 4),
            ],
            "model": "ADS-B residual time calibration (PyTorch, Gaussian NLL)",
            "sample_size": (self.metrics.get("dataset") or {}).get("rows"),
            "test_mape_pct": test_metrics.get("mape_pct"),
            "physics_mape_pct": physics_metrics.get("mape_pct"),
            "mape_improvement_pct": test_metrics.get(
                "mape_improvement_vs_physics_pct"
            ),
            "note": (
                "Süre faktörü gerçek ADS-B uçuşlarından öğrenildi; yakıt "
                "tahminine oransal uygulanır (doğrudan yakıt ölçümü yoktur)."
            ),
        }


_CALIBRATION: Optional[FlightTimeCalibration] = None


def get_flight_calibration() -> FlightTimeCalibration:
    global _CALIBRATION
    if _CALIBRATION is None:
        _CALIBRATION = FlightTimeCalibration()
    return _CALIBRATION


def nearest_wind(wind_map: dict, lat: float, lon: float) -> Optional[dict]:
    """Rota rüzgâr haritasında orta noktaya en yakın örneği bul."""
    if not wind_map:
        return None
    best = None
    best_d = float("inf")
    for (plat, plon), data in wind_map.items():
        d = (float(plat) - lat) ** 2 + (float(plon) - lon) ** 2
        if d < best_d:
            best_d = d
            best = data
    return best


def _profile_values(profile: dict) -> tuple[float, float, float]:
    """Fizik profilindeki süre/yakıt/CO₂ değerlerini tek biçime getir."""
    return (
        float(profile.get("time_min", profile.get("estimated_time_min", 0.0)) or 0.0),
        float(profile.get("fuel_kg", profile.get("estimated_fuel_kg", 0.0)) or 0.0),
        float(profile.get("co2_kg", profile.get("co2_emission_kg", 0.0)) or 0.0),
    )


def _scaled_profile(profile: dict, factor: float) -> dict:
    """Süre faktörünü yakıt ve CO₂'ye oransal uygula (eğitimdeki hedef gibi)."""
    time_min, fuel_kg, co2_kg = _profile_values(profile)
    return {
        "time_min": round(time_min * factor, 1),
        "fuel_kg": round(fuel_kg * factor, 1),
        "co2_kg": round(co2_kg * factor, 1),
    }


def _month_hour(departure_iso: str) -> tuple[int, int]:
    try:
        from datetime import datetime
        parsed = datetime.fromisoformat(str(departure_iso).replace("Z", "+00:00"))
        return parsed.month, parsed.hour
    except Exception:
        from datetime import datetime, timezone
        now = datetime.now(timezone.utc)
        return now.month, now.hour


def calibrate_profile(
    *,
    route: dict,
    profile: dict,
    origin: dict,
    destination: dict,
    perf,
    distance_nm: float,
    bearing_deg: float,
    wind_levels: dict,
    departure_iso: str,
    aircraft_class: Optional[str],
    fallback_wind: Optional[dict] = None,
) -> dict:
    """
    Tek bir rota adayı için ML süre faktörünü hesapla.

    route yalnızca seviye/irtifa bağlamını taşır; profile adayın fizik
    çıktısıdır. Aynı fonksiyon hem ML kontrollü aday seçiminde hem de
    nihai panel kalibrasyonunda kullanılır; iki yerde farklı varsayım
    oluşmasını engeller.
    """
    level_mb = int(route.get("level_mb") or 300)
    cruise_alt = float(route.get("cruise_altitude_ft") or 0.0)
    mid_lat = (float(origin["latitude"]) + float(destination["latitude"])) / 2.0
    mid_lon = (float(origin["longitude"]) + float(destination["longitude"])) / 2.0

    wind = nearest_wind(wind_levels.get(level_mb, {}), mid_lat, mid_lon) or {}
    speed = float(wind.get("speed", 0.0) or 0.0)
    direction = float(wind.get("dir", 0.0) or 0.0)
    if not wind and fallback_wind:
        speed = float(fallback_wind.get("avg_speed_kts", 0.0) or 0.0)
        direction = float(fallback_wind.get("avg_direction_deg", 0.0) or 0.0)
    headwind, crosswind = wind_components(speed, direction, bearing_deg)
    month, hour = _month_hour(departure_iso)

    calibration = get_flight_calibration().predict(
        distance_nm=distance_nm,
        headwind_kts=headwind,
        crosswind_kts=crosswind,
        wind_speed_kts=speed,
        cruise_alt_ft=cruise_alt,
        oew_kg=perf.oew,
        mtow_kg=perf.mtow,
        nominal_mach=perf.nominal_mach,
        mid_lat=mid_lat,
        mid_lon=mid_lon,
        bearing_deg=bearing_deg,
        month=month,
        hour=hour,
        aircraft_class=aircraft_class,
    )
    if not calibration.get("available"):
        return calibration

    factor = float(calibration["time_factor"])
    calibration["inputs"] = {
        "headwind_kts": round(headwind, 1),
        "crosswind_kts": round(crosswind, 1),
        "wind_speed_kts": round(speed, 1),
        "level_mb": level_mb,
        "cruise_alt_ft": round(cruise_alt),
        "aircraft_class": aircraft_class,
    }
    calibration["calibrated"] = _scaled_profile(profile, factor)
    return calibration


def calibrate_route(
    *,
    result: dict,
    origin: dict,
    destination: dict,
    perf,
    distance_nm: float,
    bearing_deg: float,
    wind_levels: dict,
    departure_iso: str,
    aircraft_class: Optional[str],
) -> dict:
    """
    Planlanmış standart ve optimize rotayı ayrı ayrı kalibre et.

    Eski sürüm tek bir faktörü iki rotaya uyguluyordu; iki rota farklı
    irtifa/mesafe seçtiğinde bu bilimsel olarak yanlıştı. Artık her rota
    kendi seviyesindeki rüzgâr ve kendi fizik profilinden faktör alır.
    """
    optimized = result.get("optimized_route") or {}
    standard = result.get("standard_route") or {}
    fallback = result.get("wind_info") or {}

    opt = calibrate_profile(
        route=optimized,
        profile=optimized,
        origin=origin,
        destination=destination,
        perf=perf,
        distance_nm=distance_nm,
        bearing_deg=bearing_deg,
        wind_levels=wind_levels,
        departure_iso=departure_iso,
        aircraft_class=aircraft_class,
        fallback_wind=fallback,
    )
    if not opt.get("available"):
        return opt

    calibration = dict(opt)
    calibration["time_factor"] = opt["time_factor"]
    calibration["optimized_time_factor"] = opt["time_factor"]
    calibration["calibrated_optimized"] = {
        **opt["calibrated"],
        "time_interval_80_min": [
            round(
                float(optimized.get("estimated_time_min", 0.0))
                * calibration["interval_80_time_factor"][0], 1
            ),
            round(
                float(optimized.get("estimated_time_min", 0.0))
                * calibration["interval_80_time_factor"][1], 1
            ),
        ],
    }

    std = calibrate_profile(
        route=standard,
        profile=standard,
        origin=origin,
        destination=destination,
        perf=perf,
        distance_nm=distance_nm,
        bearing_deg=bearing_deg,
        wind_levels=wind_levels,
        departure_iso=departure_iso,
        aircraft_class=aircraft_class,
        fallback_wind=fallback,
    )
    if std.get("available"):
        calibration["calibrated_standard"] = std["calibrated"]
        calibration["standard_time_factor"] = std["time_factor"]
        calibration["standard_available"] = True
        calibration["factor_delta_pct"] = round(
            (opt["time_factor"] - std["time_factor"]) / std["time_factor"] * 100, 2
        )
    else:
        # Geriye dönük güvenli görünüm: standart rota OOD ise optimize
        # faktörüyle ölçekle, ancak bunu açıkça işaretle.
        calibration["calibrated_standard"] = _scaled_profile(
            standard, opt["time_factor"]
        )
        calibration["standard_time_factor"] = opt["time_factor"]
        calibration["standard_available"] = False
        calibration["standard_note"] = std.get("reason")
        calibration["factor_delta_pct"] = 0.0
    calibration["optimized_available"] = True
    return calibration
