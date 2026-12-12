"""Kalibrasyon özellik şeması ve güvenli geri dönüş testleri."""

import math

from optimization import flight_calibration as fc
from optimization.calibration_features import (
    FEATURE_NAMES,
    build_feature_vector,
    wind_components,
)


def _vector():
    return build_feature_vector(
        distance_nm=1200.0,
        headwind_kts=-25.0,
        crosswind_kts=8.0,
        wind_speed_kts=60.0,
        cruise_alt_ft=34000.0,
        oew_kg=41000.0,
        mtow_kg=79000.0,
        nominal_mach=0.78,
        mid_lat=45.0,
        mid_lon=30.0,
        bearing_deg=270.0,
        month=11,
        hour=14,
        aircraft_class="narrow",
    )


def test_feature_vector_matches_declared_schema():
    vector = _vector()
    assert len(vector) == len(FEATURE_NAMES)
    assert all(math.isfinite(value) for value in vector)


def test_wind_components_are_orthogonal():
    headwind, crosswind = wind_components(100.0, 270.0, 90.0)
    assert headwind == -100.0
    assert abs(crosswind) < 1e-6


def test_calibration_handles_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(fc, "MODEL_FILE", tmp_path / "missing.pt")
    model = fc.FlightTimeCalibration()
    result = model.predict(
        distance_nm=1200.0,
        headwind_kts=-25.0,
        crosswind_kts=8.0,
        wind_speed_kts=60.0,
        cruise_alt_ft=34000.0,
        oew_kg=41000.0,
        mtow_kg=79000.0,
        nominal_mach=0.78,
        mid_lat=45.0,
        mid_lon=30.0,
        bearing_deg=270.0,
        month=11,
        hour=14,
        aircraft_class="narrow",
    )
    assert result["available"] is False
    assert "eğitilmedi" in result["reason"]


def test_nearest_wind_picks_closest_sample():
    wind_map = {
        (40.0, 30.0): {"speed": 30.0, "dir": 270.0},
        (45.0, 35.0): {"speed": 60.0, "dir": 250.0},
    }
    nearest = fc.nearest_wind(wind_map, 44.8, 34.8)
    assert nearest["speed"] == 60.0
    assert fc.nearest_wind({}, 40.0, 30.0) is None
