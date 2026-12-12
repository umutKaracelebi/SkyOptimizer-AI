"""OpenSky 48 saat sorgusunun 24 saatlik pencerelere bölünmesini doğrular."""

import asyncio

from services import adsb_service as adsb


def test_query_flight_windows_splits_48h(monkeypatch):
    calls = []

    async def fake_opensky_get(path, params):
        calls.append((path, dict(params)))
        first = params["begin"] + 60
        return 200, [{
            "icao24": f"abc{len(calls)}",
            "firstSeen": first,
            "lastSeen": first + 3600,
            "estDepartureAirport": "LTFM",
            "estArrivalAirport": "EGLL",
        }]

    monkeypatch.setattr(adsb, "_opensky_get", fake_opensky_get)

    flights, errors = asyncio.run(
        adsb._query_flight_windows("/flights/arrival", "EGLL", 48)
    )

    assert errors == []
    assert len(calls) == 2
    assert len(flights) == 2
    for _, params in calls:
        span = params["end"] - params["begin"]
        assert 0 < span <= 24 * 3600


def test_query_flight_windows_keeps_partial_results(monkeypatch):
    calls = []

    async def fake_opensky_get(path, params):
        calls.append(params)
        if len(calls) == 1:
            return 200, [{
                "icao24": "abc1",
                "firstSeen": params["begin"] + 60,
                "lastSeen": params["begin"] + 3600,
            }]
        return 429, {"error": "kota doldu"}

    monkeypatch.setattr(adsb, "_opensky_get", fake_opensky_get)

    flights, errors = asyncio.run(
        adsb._query_flight_windows("/flights/arrival", "EGLL", 48)
    )

    assert len(flights) == 1
    assert errors == ["kota doldu"]


def test_find_recent_flight_expands_one_day_at_a_time_without_overlap(monkeypatch):
    """Bulamadıkça çakışmasız +1 gün genişler ve ilk bulduğu günde durur."""
    from services.cache_manager import cache

    calls = []

    async def fake_token():
        return "fake-token"

    async def fake_opensky_get(path, params):
        calls.append((path, dict(params)))
        if len(calls) < 3:
            # 1. ve 2. günde eşleşen uçuş yok (farklı kalkışlı uçuşlar)
            return 200, [{
                "icao24": f"other{len(calls)}",
                "firstSeen": params["begin"] + 60,
                "lastSeen": params["begin"] + 3600,
                "estDepartureAirport": "EDDF",
                "estArrivalAirport": "ZZZ2",
            }]
        # 3. günde aranan rota bulundu
        return 200, [{
            "icao24": "match3",
            "callsign": "THY3",
            "firstSeen": params["begin"] + 100,
            "lastSeen": params["begin"] + 7200,
            "estDepartureAirport": "ZZZ1",
            "estArrivalAirport": "ZZZ2",
        }]

    monkeypatch.setattr(adsb, "_get_access_token", fake_token)
    monkeypatch.setattr(adsb, "_opensky_get", fake_opensky_get)
    cache.clear()

    res = asyncio.run(adsb.find_recent_flight("ZZZ1", "ZZZ2", hours=168))

    assert res["available"] is True
    assert res["flight"]["icao24"] == "match3"
    assert res["searched_days"] == 3
    assert res["searched_hours"] == 72
    assert res["max_days"] == 7
    # Tam 3 istek atılmış olmalı (4.-7. günlere hiç gidilmedi) ve dilimler çakışmamalı
    assert len(calls) == 3
    for i in range(len(calls) - 1):
        assert calls[i][1]["begin"] == calls[i + 1][1]["end"]
        assert calls[i][1]["end"] - calls[i][1]["begin"] == 24 * 3600


def test_validate_route_expands_to_next_day_when_day1_track_missing(monkeypatch):
    """1. günde bulunan uçuşun izi boşsa otomatik olarak 2. güne genişleyip tam izi almalı."""
    from services import validation_service as validation

    validation._VALIDATION_CACHE.clear()

    async def fake_find_recent(origin, destination, hours=168):
        return {
            "available": True,
            "flight": {
                "icao24": "day1_notrack",
                "callsign": "THY1",
                "departure": "LTFM",
                "destination": "LTBJ",
                "first_seen": 1_700_080_000,
                "last_seen": 1_700_083_600,
            },
            "alternatives": [],
            "hours": 24,
            "searched_days": 1,
            "searched_hours": 24,
            "max_days": 3,
            "max_hours": 72,
            "now_ts": 1_700_090_000,
        }

    day_calls = []

    async def fake_find_in_day(origin, destination, day_index, now_ts=None, slice_hours=24):
        day_calls.append(day_index)
        return {
            "matches": [{
                "icao24": "day2_good",
                "callsign": "THY2",
                "departure": "LTFM",
                "destination": "LTBJ",
                "first_seen": 1_700_000_000,
                "last_seen": 1_700_002_700,
            }],
            "error": None,
            "status": 200,
            "day": day_index + 1,
            "slice_hours": slice_hours,
        }

    async def fake_track(icao24, time_s=None):
        if icao24 == "day1_notrack":
            return {"track": []}
        # LTFM (41.27, 28.75) → LTBJ (38.29, 27.16) tam rota (~195 NM, %100 kapsama)
        return {"track": [
            [1_700_000_000, 41.27, 28.75, 0, 200, False],
            [1_700_000_450, 40.78, 28.48, 8000, 200, False],
            [1_700_000_900, 40.28, 28.22, 10000, 200, False],
            [1_700_001_350, 39.78, 27.95, 10000, 200, False],
            [1_700_001_800, 39.29, 27.69, 8000, 200, False],
            [1_700_002_250, 38.79, 27.42, 3000, 200, False],
            [1_700_002_700, 38.29, 27.16, 500, 200, False],
        ]}

    async def fake_meta(icao24, callsign=None, include_route=True):
        return {
            "available": True,
            "type_code": "B738",
            "registration": "TC-JZF",
            "operator": "Turkish Airlines",
            "model": "737-800",
            "category": "narrow",
        }

    async def fake_plan_route(*args, **kwargs):
        base = {
            "total_distance_nm": 180.0,
            "estimated_fuel_kg": 1500.0,
            "estimated_time_min": 42.0,
            "co2_emission_kg": 4740.0,
            "cruise_altitude_ft": 30000.0,
        }
        return {
            "optimized_route": base,
            "standard_route": base,
            "static_physics_route": base,
            "rl_agent": {"available": True},
            "wind_info": {"source": "test"},
        }

    monkeypatch.setattr(validation, "find_recent_flight", fake_find_recent)
    monkeypatch.setattr(validation, "find_flights_in_day", fake_find_in_day)
    monkeypatch.setattr(validation, "get_flight_track", fake_track)
    monkeypatch.setattr(validation, "get_aircraft", fake_meta)
    monkeypatch.setattr(validation, "plan_route", fake_plan_route)

    res = asyncio.run(validation.validate_route("LTFM", "LTBJ", cost_index=30, hours=72))

    assert res["available"] is True
    assert res["flight"]["icao24"] == "day2_good"
    assert day_calls == [1]
    assert res["search_window"]["searched_days"] == 2
    assert res["search_window"]["searched_hours"] == 48
    assert res["search_window"]["expanded"] is True


def test_validate_route_expands_days_to_find_exact_aircraft_type(monkeypatch):
    """Seçilen model 1. günde yoksa +1 gün genişleyip birebir modeli bulmalı; hiç yoksa 1. gün yedeğine dönmeli."""
    from services import validation_service as validation

    validation._VALIDATION_CACHE.clear()
    track_calls = []

    async def fake_find_recent(origin, destination, hours=72):
        return {
            "available": True,
            "flight": {
                "icao24": "d1_a320",
                "callsign": "THY101",
                "departure": "LTFM",
                "destination": "LTBJ",
                "first_seen": 1_700_080_000,
                "last_seen": 1_700_082_700,
            },
            "alternatives": [],
            "hours": 24,
            "searched_days": 1,
            "searched_hours": 24,
            "max_days": 3,
            "max_hours": 72,
            "now_ts": 1_700_090_000,
        }

    async def fake_find_in_day(origin, destination, day_index, now_ts=None, slice_hours=24):
        if day_index == 1:
            return {
                "matches": [{
                    "icao24": "d2_b738",
                    "callsign": "THY102",
                    "departure": "LTFM",
                    "destination": "LTBJ",
                    "first_seen": 1_700_000_000,
                    "last_seen": 1_700_002_700,
                }],
                "error": None,
                "status": 200,
                "day": 2,
                "slice_hours": slice_hours,
            }
        return {"matches": [], "error": None, "status": 200, "day": day_index + 1, "slice_hours": slice_hours}

    async def fake_track(icao24, time_s=None):
        track_calls.append(icao24)
        base_t = 1_700_080_000 if icao24 == "d1_a320" else 1_700_000_000
        return {"track": [
            [base_t, 41.27, 28.75, 0, 200, False],
            [base_t + 450, 40.78, 28.48, 8000, 200, False],
            [base_t + 900, 40.28, 28.22, 10000, 200, False],
            [base_t + 1350, 39.78, 27.95, 10000, 200, False],
            [base_t + 1800, 39.29, 27.69, 8000, 200, False],
            [base_t + 2250, 38.79, 27.42, 3000, 200, False],
            [base_t + 2700, 38.29, 27.16, 500, 200, False],
        ]}

    async def fake_meta(icao24, callsign=None, include_route=True):
        tc = "A320" if icao24 == "d1_a320" else "B738"
        return {
            "available": True,
            "type_code": tc,
            "registration": "PH-TEST",
            "operator": "KLM",
            "model": tc,
            "category": "heavy",
        }

    async def fake_plan_route(*args, **kwargs):
        base = {
            "total_distance_nm": 190.0,
            "estimated_fuel_kg": 1800.0,
            "estimated_time_min": 44.0,
            "co2_emission_kg": 5688.0,
            "cruise_altitude_ft": 30000.0,
        }
        return {
            "optimized_route": base,
            "standard_route": base,
            "static_physics_route": base,
            "rl_agent": {"available": True},
            "wind_info": {"source": "test"},
        }

    monkeypatch.setattr(validation, "find_recent_flight", fake_find_recent)
    monkeypatch.setattr(validation, "find_flights_in_day", fake_find_in_day)
    monkeypatch.setattr(validation, "get_flight_track", fake_track)
    monkeypatch.setattr(validation, "get_aircraft", fake_meta)
    monkeypatch.setattr(validation, "plan_route", fake_plan_route)

    # Durum 1: B738 seçildi → 1. gün A320'de durmamalı, 2. güne genişleyip birebir B738 bulmalı
    res1 = asyncio.run(
        validation.validate_route("LTFM", "LTBJ", aircraft_type="B738", cost_index=30, hours=72)
    )
    assert res1["available"] is True
    assert res1["flight"]["aircraft_type"] == "B738"
    assert res1["search_window"]["exact_type_match"] is True
    assert res1["search_window"]["searched_days"] == 2

    # Durum 2: A388 seçildi (3 günde hiç yok) → 2.-3. günde iz kotası harcamadan 1. gün yedeğine düşmeli
    validation._VALIDATION_CACHE.clear()
    track_calls.clear()
    res2 = asyncio.run(
        validation.validate_route("LTFM", "LTBJ", aircraft_type="A388", cost_index=30, hours=72)
    )
    assert res2["available"] is True
    assert res2["flight"]["aircraft_type"] == "A320"
    assert res2["search_window"]["exact_type_match"] is False
    assert res2["search_window"]["searched_days"] == 3
    # 2. gündeki B738 için boşa /tracks/all çağrılmamış olmalı
    assert track_calls == ["d1_a320"]


