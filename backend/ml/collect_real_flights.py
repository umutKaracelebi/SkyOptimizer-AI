"""
SkyOptimizer AI — Gerçek ADS-B uçuş verisi toplayıcı.

Amaç
----
Fizik motorunu gerçek uçuşlarla kalibre eden bir ML modeli eğitmek için
OpenSky'den son günlerin gerçek varış uçuşlarını, hexdb.io'dan uçak tiplerini
ve Open-Meteo'dan uçuş saatindeki gerçek üst seviye rüzgârları çeker.

Üretilen her satır:
  • gerçek hava süresi (ADS-B firstSeen → lastSeen),
  • aynı rota/uçak/rüzgâr için fizik motorunun tahmini,
  • ML kalibrasyon modelinin özellikleri.

Kullanım:
    python ml/collect_real_flights.py --days 2 --max-flights 5000

Notlar:
  • OpenSky kimlik bilgileri repo kökündeki credentials.json'dan okunur.
  • Ham yanıtlar ml/.cache altında tutulur; yeniden çalıştırma hızlıdır.
  • Bu betik yalnızca eğitim verisi üretir; API çalışma zamanında ağa çıkmaz.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable, Optional

import httpx

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
REPO_DIR = BACKEND_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from optimization.performance import CI_DEFAULT, get_performance  # noqa: E402
from services.aircraft_service import classify_by_type  # noqa: E402
from services.airport_service import get_airport  # noqa: E402
from utils.geo import haversine_nm, initial_bearing  # noqa: E402

CACHE_DIR = ML_DIR / ".cache"
OPENSKY_CACHE = CACHE_DIR / "opensky"
TYPE_CACHE = CACHE_DIR / "aircraft_types.json"
WIND_CACHE = CACHE_DIR / "winds.json"
OUTPUT_FILE = ML_DIR / "real_flights.csv"

OPENSKY_TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/"
    "protocol/openid-connect/token"
)
OPENSKY_API = "https://opensky-network.org/api"
HEXDB_API = "https://hexdb.io/api/v1"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Türkiye + Avrupa + Orta Doğu + ABD + Asya hub'ları. Varış listeleri
# farklı kalkış noktalarını doğal olarak çeşitlendirir.
AIRPORTS = [
    "LTFM", "LTFJ", "LTAC", "LTBJ", "LTAI", "LTFE",
    "EGLL", "LFPG", "EDDF", "EHAM", "LEMD", "LIRF", "LSZH", "LOWW",
    "EBBR", "EKCH", "ENGM", "ESSA", "EPWA", "LKPR", "LHBP", "LROP",
    "LGAV", "LMML", "OMDB", "OTHH", "LLBG", "OEJN",
    "KJFK", "KLAX", "KORD", "KATL", "VHHH", "WSSS", "RJTT",
]

# Basınç seviyesi → yaklaşık cruise irtifası (feet)
LEVEL_ALT_FT = {850: 5000, 700: 10000, 500: 18000, 400: 24000,
                300: 30000, 250: 34000, 200: 39000}
WIND_LEVELS = (200, 250, 300, 400)


def _read_credentials() -> tuple[str, str]:
    path = REPO_DIR / "credentials.json"
    if not path.exists():
        raise SystemExit(
            "credentials.json bulunamadı. OpenSky clientId/clientSecret gerekli."
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    client_id = data.get("clientId") or os.environ.get("OPENSKY_CLIENT_ID", "")
    client_secret = data.get("clientSecret") or os.environ.get(
        "OPENSKY_CLIENT_SECRET", ""
    )
    if not client_id or not client_secret:
        raise SystemExit("credentials.json içinde clientId/clientSecret yok.")
    return str(client_id), str(client_secret)


async def _opensky_token(client: httpx.AsyncClient) -> str:
    client_id, client_secret = _read_credentials()
    r = await client.post(
        OPENSKY_TOKEN_URL,
        data={
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        },
        timeout=30,
    )
    r.raise_for_status()
    return r.json()["access_token"]


async def _fetch_day_flights(
    client: httpx.AsyncClient, token: str, airport: str, day: datetime
) -> list:
    """Bir havalimanının bir günlük varış listesini cache'li çek."""
    OPENSKY_CACHE.mkdir(parents=True, exist_ok=True)
    day_key = day.strftime("%Y-%m-%d")
    cache_file = OPENSKY_CACHE / f"{airport}_{day_key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    begin = int(day.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    end = begin + 86399
    now = int(time.time())
    end = min(end, now)
    if end <= begin:
        return []

    for attempt in range(4):
        r = await client.get(
            f"{OPENSKY_API}/flights/arrival",
            params={"airport": airport, "begin": begin, "end": end},
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
        )
        if r.status_code == 200:
            data = r.json() or []
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data
        if r.status_code in (429, 503):
            await asyncio.sleep(4 * (attempt + 1))
            continue
        print(f"[UYARI] OpenSky {airport} {day_key}: HTTP {r.status_code} {r.text[:120]}")
        return []
    return []


async def _load_aircraft_types(icao24s: Iterable[str]) -> dict:
    """hexdb.io üzerinden uçak tipi çöz; sonucu diske cache'le."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = {}
    if TYPE_CACHE.exists():
        try:
            cache = json.loads(TYPE_CACHE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            cache = {}

    pending = sorted({x for x in icao24s if x and x not in cache})
    print(f"[TİP] {len(cache):,} cache kaydı, {len(pending):,} yeni uçak sorgusu")
    sem = asyncio.Semaphore(16)
    lock = asyncio.Lock()

    async with httpx.AsyncClient(timeout=20) as client:
        async def one(hex_id: str) -> None:
            async with sem:
                for attempt in range(3):
                    try:
                        r = await client.get(f"{HEXDB_API}/aircraft/{hex_id}")
                        if r.status_code == 200:
                            d = r.json()
                            async with lock:
                                cache[hex_id] = {
                                    "type": d.get("ICAOTypeCode") or "",
                                    "registration": d.get("Registration") or "",
                                    "operator": d.get("RegisteredOwners") or "",
                                }
                            return
                        if r.status_code in (429, 503):
                            await asyncio.sleep(1.5 * (attempt + 1))
                            continue
                        break
                    except Exception:
                        await asyncio.sleep(0.4 * (attempt + 1))
                async with lock:
                    cache[hex_id] = {"type": "", "registration": "", "operator": ""}

        await asyncio.gather(*(one(h) for h in pending))

    TYPE_CACHE.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def _wind_components(speed_kts: float, direction_deg: float, bearing_deg: float):
    """Rüzgârı along-track (headwind) ve cross-track bileşenlerine ayır."""
    if speed_kts is None or direction_deg is None:
        return 0.0, 0.0
    rad = math.radians(float(direction_deg))
    # Meteorolojik yön "geldiği" yöndür; vektör "gittiği" yöne bakar.
    u = -float(speed_kts) * math.sin(rad)
    v = -float(speed_kts) * math.cos(rad)
    brg = math.radians(float(bearing_deg))
    headwind = -(u * math.sin(brg) + v * math.cos(brg))
    crosswind = u * math.cos(brg) - v * math.sin(brg)
    return headwind, crosswind


async def _fetch_winds(
    points: list, targets: list
) -> list:
    """
    Her uçuşun rota orta noktası ve zamanı için gerçek üst seviye rüzgârı.

    Open-Meteo tek istekte 40 koordinat ve 4 basınç seviyesini döndürür;
    her nokta için hedef saate en yakın saat seçilir.
    """
    cache: dict = {}
    if WIND_CACHE.exists():
        try:
            cache = json.loads(WIND_CACHE.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            cache = {}

    def key_for(lat: float, lon: float, target: datetime) -> str:
        return f"{lat:.2f},{lon:.2f},{target:%Y%m%d%H}"

    keys = [key_for(lat, lon, t) for (lat, lon), t in zip(points, targets)]
    results: list = [cache.get(k) for k in keys]
    missing = [i for i, r in enumerate(results) if r is None]
    print(f"[RÜZGÂR] Önbellek: {len(points) - len(missing):,}/{len(points):,} hazır")

    batch = 40
    # Ücretsiz katman: dakikada ~600 ve saatte ~5.000 konum çağrısı.
    min_interval = 60.0 * batch / 420.0
    last_request = 0.0
    quota_exhausted = False
    async with httpx.AsyncClient(timeout=90) as client:
        for offset in range(0, len(missing), batch):
            if quota_exhausted:
                break
            idxs = missing[offset:offset + batch]
            chunk = [points[i] for i in idxs]
            chunk_targets = [targets[i] for i in idxs]
            hourly = []
            for lv in WIND_LEVELS:
                hourly.extend([f"wind_speed_{lv}hPa", f"wind_direction_{lv}hPa"])
            params = {
                "latitude": ",".join(f"{lat:.3f}" for lat, _ in chunk),
                "longitude": ",".join(f"{lon:.3f}" for _, lon in chunk),
                "hourly": ",".join(hourly),
                "models": "gfs_global",
                "wind_speed_unit": "kn",
                "past_days": 3,
                "forecast_days": 1,
                "timezone": "UTC",
            }
            wait = min_interval - (time.monotonic() - last_request)
            if wait > 0:
                await asyncio.sleep(wait)
            for attempt in range(4):
                try:
                    r = await client.get(OPEN_METEO_URL, params=params)
                    last_request = time.monotonic()
                    if r.status_code == 200:
                        break
                    body = r.text[:200].replace("\n", " ")
                    print(f"[RÜZGÂR] HTTP {r.status_code} ({offset}-{offset+len(chunk)}): {body}")
                    if "Hourly" in body or "hourly" in body:
                        quota_exhausted = True
                        break
                    if r.status_code == 429:
                        await asyncio.sleep(60)
                    else:
                        await asyncio.sleep(3 * (attempt + 1))
                except Exception as exc:
                    print(f"[RÜZGÂR] istek hatası: {exc}")
                    last_request = time.monotonic()
                    await asyncio.sleep(3 * (attempt + 1))
            else:
                print(f"[UYARI] Rüzgâr isteği başarısız: {offset}-{offset+len(chunk)}")
                continue
            if quota_exhausted:
                break

            data = r.json()
            items = data if isinstance(data, list) else [data]
            if len(items) != len(chunk):
                print(f"[UYARI] Rüzgâr nokta sayısı uyuşmuyor: {len(items)}/{len(chunk)}")
            for j, item in enumerate(items):
                if j >= len(idxs):
                    break
                hourly_data = item.get("hourly") or {}
                times = hourly_data.get("time") or []
                if not times:
                    continue
                target = chunk_targets[j]
                idx = min(
                    range(len(times)),
                    key=lambda k: abs(datetime.fromisoformat(times[k]) - target),
                )
                closest = datetime.fromisoformat(times[idx])
                if abs((closest - target).total_seconds()) > 3 * 3600:
                    continue
                levels = {}
                for lv in WIND_LEVELS:
                    speed = hourly_data.get(f"wind_speed_{lv}hPa") or []
                    direction = hourly_data.get(f"wind_direction_{lv}hPa") or []
                    if idx < len(speed) and speed[idx] is not None:
                        levels[lv] = {
                            "speed": float(speed[idx]),
                            "dir": float(direction[idx]) if idx < len(direction)
                            and direction[idx] is not None else 0.0,
                        }
                if levels:
                    results[idxs[j]] = levels
                    cache[keys[idxs[j]]] = levels

            WIND_CACHE.parent.mkdir(parents=True, exist_ok=True)
            WIND_CACHE.write_text(
                json.dumps(cache, ensure_ascii=False), encoding="utf-8"
            )

    if quota_exhausted:
        print("[RÜZGÂR] Saatlik kota doldu; mevcut önbellekle devam ediliyor.")
    return results


def _level_for_alt(alt_ft: float, available: dict) -> Optional[int]:
    if not available:
        return None
    return min(available, key=lambda lv: abs(LEVEL_ALT_FT.get(lv, 30000) - alt_ft))


def _write_csv(rows: list, path: Path) -> None:
    if not rows:
        print("[HATA] Yazılacak satır yok.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"[CSV] {len(rows):,} satır -> {path}")


async def collect(days: int, max_flights: int, max_per_route: int, seed: int) -> None:
    random.seed(seed)
    start = time.time()
    now = datetime.now(timezone.utc)
    day_list = [
        (now - timedelta(days=i)).replace(hour=0, minute=0, second=0, microsecond=0)
        for i in range(days)
    ]

    async with httpx.AsyncClient(timeout=60) as client:
        token = await _opensky_token(client)
        print("[OPENSKY] Token alındı")
        all_flights = []
        for day in day_list:
            for airport in AIRPORTS:
                flights = await _fetch_day_flights(client, token, airport, day)
                for fl in flights:
                    fl["_query_airport"] = airport
                all_flights.extend(flights)
                print(f"  {airport} {day:%Y-%m-%d}: {len(flights):,} varış")

    # ── temel filtre + tekilleştirme ──────────────────────────────
    seen = set()
    candidates = []
    for fl in all_flights:
        icao = (fl.get("icao24") or "").strip().lower()
        first = fl.get("firstSeen")
        last = fl.get("lastSeen")
        origin = (fl.get("estDepartureAirport") or "").upper()
        dest = (fl.get("estArrivalAirport") or "").upper()
        if not icao or not first or not last or not origin or not dest:
            continue
        if origin == dest:
            continue
        duration = (float(last) - float(first)) / 60.0
        if duration < 20 or duration > 720:
            continue
        key = (icao, int(first))
        if key in seen:
            continue
        seen.add(key)
        candidates.append({
            "icao24": icao,
            "callsign": (fl.get("callsign") or "").strip(),
            "origin": origin,
            "destination": dest,
            "first_seen": int(first),
            "last_seen": int(last),
            "actual_time_min": duration,
        })
    print(f"[VERİ] {len(candidates):,} uçuş temel filtreyi geçti")

    # ── havalimanı + mesafe filtresi ──────────────────────────────
    geo_cache: dict = {}
    def airport(code: str):
        if code not in geo_cache:
            geo_cache[code] = get_airport(code)
        return geo_cache[code]

    geo_rows = []
    for fl in candidates:
        o = airport(fl["origin"])
        d = airport(fl["destination"])
        if not o or not d:
            continue
        dist = haversine_nm(o["latitude"], o["longitude"], d["latitude"], d["longitude"])
        if dist < 80 or dist > 5500:
            continue
        fl["origin_lat"] = float(o["latitude"])
        fl["origin_lon"] = float(o["longitude"])
        fl["dest_lat"] = float(d["latitude"])
        fl["dest_lon"] = float(d["longitude"])
        fl["origin_elev_ft"] = float(o.get("elevation_ft") or 0.0)
        fl["dest_elev_ft"] = float(d.get("elevation_ft") or 0.0)
        fl["distance_nm"] = dist
        fl["bearing_deg"] = initial_bearing(
            o["latitude"], o["longitude"], d["latitude"], d["longitude"]
        )
        fl["mid_lat"] = (fl["origin_lat"] + fl["dest_lat"]) / 2.0
        fl["mid_lon"] = (fl["origin_lon"] + fl["dest_lon"]) / 2.0
        fl["route_key"] = "-".join(sorted((fl["origin"], fl["destination"])))
        geo_rows.append(fl)
    print(f"[VERİ] {len(geo_rows):,} uçuş havalimanı/mesafe filtresini geçti")

    # ── uçak tipleri ──────────────────────────────────────────────
    types = await _load_aircraft_types(fl["icao24"] for fl in geo_rows)
    typed = []
    for fl in geo_rows:
        t = types.get(fl["icao24"], {})
        code = (t.get("type") or "").upper().strip()
        if not code:
            continue
        perf = get_performance(code)
        if not perf.known_type:
            continue
        fl["aircraft_type"] = code
        fl["performance_type"] = perf.performance_type or code
        fl["is_proxy"] = bool(perf.is_proxy)
        fl["registration"] = t.get("registration", "")
        fl["operator"] = t.get("operator", "")
        fl["aircraft_class"] = classify_by_type(code) or "unknown"
        fl["oew_kg"] = perf.oew
        fl["mtow_kg"] = perf.mtow
        fl["nominal_mach"] = perf.nominal_mach
        typed.append(fl)
    print(f"[VERİ] {len(typed):,} uçuş desteklenen uçak tipiyle eşleşti")

    # ── rota başına örnekleme + genel sınır ──────────────────────
    by_route: dict = {}
    for fl in typed:
        by_route.setdefault(fl["route_key"], []).append(fl)
    sampled = []
    for route, flights in by_route.items():
        flights.sort(key=lambda x: x["first_seen"])
        sampled.extend(flights[:max_per_route])
    random.shuffle(sampled)
    sampled = sampled[:max_flights]
    sampled.sort(key=lambda x: x["first_seen"])
    print(f"[VERİ] {len(sampled):,} uçuş örneklendi ({len(by_route):,} rota)")

    # ── rüzgârlar ─────────────────────────────────────────────────
    # Aynı rota için tek temsili rüzgâr kullan: 5.000 uçuş yerine ~2.500
    # rota noktası sorgulanır. Bu, Open-Meteo saatlik kotasını korur ve
    # rota düzeyindeki kalibrasyon için yeterlidir.
    groups: dict = {}
    for idx, fl in enumerate(sampled):
        groups.setdefault(fl["route_key"], []).append(idx)
    unique_points, unique_targets = [], []
    group_of = [0] * len(sampled)
    for pos, (route_key, idxs) in enumerate(groups.items()):
        rep = sampled[idxs[0]]
        stamps = sorted(sampled[i]["first_seen"] for i in idxs)
        middle = stamps[len(stamps) // 2]
        unique_points.append((rep["mid_lat"], rep["mid_lon"]))
        unique_targets.append(
            datetime.fromtimestamp(middle, tz=timezone.utc).replace(tzinfo=None)
        )
        for i in idxs:
            group_of[i] = pos
    winds_unique = await _fetch_winds(unique_points, unique_targets)
    winds = [winds_unique[group_of[i]] for i in range(len(sampled))]
    print(f"[RÜZGÂR] {sum(1 for w in winds if w):,}/{len(sampled):,} uçuş için veri")

    # ── fizik baseline + kalibrasyon satırları ────────────────────
    perf_cache: dict = {}
    rows = []
    skipped = {"no_wind": 0, "infeasible": 0, "ratio": 0}
    for fl, wind in zip(sampled, winds):
        if not wind:
            skipped["no_wind"] += 1
            continue
        code = fl["aircraft_type"]
        if code not in perf_cache:
            perf_cache[code] = get_performance(code)
        perf = perf_cache[code]

        best = None
        for level_mb, alt_ft in perf.candidate_levels(fl["distance_nm"]):
            lv_available = wind if wind else {}
            lv = _level_for_alt(alt_ft, lv_available) or level_mb
            w = lv_available.get(lv) or lv_available.get(level_mb) or {}
            headwind, crosswind = _wind_components(
                w.get("speed", 0.0), w.get("dir", 0.0), fl["bearing_deg"]
            )
            try:
                prof = perf.evaluate_route(
                    [{
                        "distance_nm": fl["distance_nm"],
                        "headwind_kts": headwind,
                        "bearing": fl["bearing_deg"],
                    }],
                    cruise_alt_ft=alt_ft,
                    cost_index=CI_DEFAULT,
                    takeoff_elev_ft=fl["origin_elev_ft"],
                    landing_elev_ft=fl["dest_elev_ft"],
                )
            except Exception:
                continue
            if not prof.get("feasible", True):
                continue
            if best is None or prof["fuel_kg"] < best[0]["fuel_kg"]:
                best = (prof, level_mb, alt_ft, w, headwind, crosswind)
        if best is None:
            skipped["infeasible"] += 1
            continue

        prof, level_mb, alt_ft, w, headwind, crosswind = best
        ratio = fl["actual_time_min"] / max(prof["time_min"], 1e-6)
        if ratio < 0.72 or ratio > 1.55:
            skipped["ratio"] += 1
            continue

        ts = datetime.fromtimestamp(fl["first_seen"], tz=timezone.utc)
        rows.append({
            "icao24": fl["icao24"],
            "callsign": fl["callsign"],
            "origin": fl["origin"],
            "destination": fl["destination"],
            "aircraft_type": code,
            "performance_type": fl["performance_type"],
            "is_proxy": int(fl["is_proxy"]),
            "operator": fl["operator"],
            "registration": fl["registration"],
            "aircraft_class": fl["aircraft_class"],
            "departure_ts": ts.isoformat().replace("+00:00", "Z"),
            "actual_time_min": round(fl["actual_time_min"], 2),
            "distance_nm": round(fl["distance_nm"], 2),
            "bearing_deg": round(fl["bearing_deg"], 2),
            "mid_lat": round(fl["mid_lat"], 4),
            "mid_lon": round(fl["mid_lon"], 4),
            "origin_lat": round(fl["origin_lat"], 4),
            "origin_lon": round(fl["origin_lon"], 4),
            "dest_lat": round(fl["dest_lat"], 4),
            "dest_lon": round(fl["dest_lon"], 4),
            "cruise_alt_ft": round(alt_ft, 0),
            "level_mb": level_mb,
            "wind_speed_kts": round(w.get("speed", 0.0), 1),
            "wind_dir_deg": round(w.get("dir", 0.0), 1),
            "headwind_kts": round(headwind, 1),
            "crosswind_kts": round(crosswind, 1),
            "physics_time_min": round(prof["time_min"], 2),
            "physics_fuel_kg": round(prof["fuel_kg"], 1),
            "physics_co2_kg": round(prof["co2_kg"], 1),
            "takeoff_mass_kg": round(prof["takeoff_mass_kg"], 1),
            "oew_kg": round(fl["oew_kg"], 1),
            "mtow_kg": round(fl["mtow_kg"], 1),
            "nominal_mach": round(fl["nominal_mach"], 4),
            "month": ts.month,
            "hour": ts.hour,
            "route_key": fl["route_key"],
        })

    _write_csv(rows, OUTPUT_FILE)
    meta = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "days": days,
        "airports": len(AIRPORTS),
        "candidates": len(candidates),
        "sampled": len(sampled),
        "rows": len(rows),
        "routes": len({r["route_key"] for r in rows}),
        "aircraft_types": len({r["aircraft_type"] for r in rows}),
        "skipped": skipped,
        "elapsed_sec": round(time.time() - start, 1),
    }
    (ML_DIR / "real_flights_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Gerçek ADS-B uçuş verisi topla")
    parser.add_argument("--days", type=int, default=2)
    parser.add_argument("--max-flights", type=int, default=5000)
    parser.add_argument("--max-per-route", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    asyncio.run(collect(args.days, args.max_flights, args.max_per_route, args.seed))


if __name__ == "__main__":
    main()
