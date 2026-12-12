"""
SkyOptimizer AI — ADS-B Veri Servisi (OpenSky Network)

Canlı uçuş verileri, geçmiş uçuş izleri ve son 24 saatteki gerçek
uçuşlar. Günlük 4000 istek limitine dikkat eder.

Not: OpenSky'nin `/metadata/aircraft` uç noktası kaldırıldığı için
uçak tipi bilgisi `services.aircraft_service` (hexdb.io) üzerinden gelir.
"""

import math
import time
from datetime import datetime, timezone
from typing import Optional

import httpx

from config import (
    OPENSKY_BASE_URL,
    OPENSKY_CLIENT_ID,
    OPENSKY_CLIENT_SECRET,
    OPENSKY_TOKEN_URL,
)
from services.aircraft_service import classify_flight
from services.cache_manager import cache, opensky_limiter


# OAuth2 token cache
_access_token: Optional[str] = None
_token_expiry: float = 0
# Geçersiz kimlik bilgisiyle her istekte token POST'u yapıp OpenSky'yi
# kilitlememek için başarısızlığı 10 dakika hatırla.
_token_failure_until: float = 0
# 429 sonrası kısa süre istek atma (OpenSky anonim limiti).
_rate_limited_until: float = 0


async def _get_access_token() -> Optional[str]:
    """OpenSky OAuth2 access token al."""
    global _access_token, _token_expiry, _token_failure_until

    if _access_token and time.time() < _token_expiry:
        return _access_token

    if not OPENSKY_CLIENT_ID or not OPENSKY_CLIENT_SECRET:
        return None

    if time.time() < _token_failure_until:
        return None

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            response = await client.post(
                OPENSKY_TOKEN_URL,
                data={
                    "grant_type": "client_credentials",
                    "client_id": OPENSKY_CLIENT_ID,
                    "client_secret": OPENSKY_CLIENT_SECRET,
                },
            )
            if response.status_code == 200:
                data = response.json()
                _access_token = data.get("access_token")
                # Token'ı 5 dakika erken yenile
                _token_expiry = time.time() + data.get("expires_in", 3600) - 300
                return _access_token
            _token_failure_until = time.time() + 600
            print(
                "[OpenSky] Token alınamadı "
                f"(HTTP {response.status_code}) — 10 dk anonim erişim."
            )
    except Exception as e:
        _token_failure_until = time.time() + 120
        print(f"[OpenSky] Token alınamadı: {e}")

    return None


async def _opensky_get(path: str, params: dict) -> tuple:
    """
    OpenSky REST çağrısı — kimlik doğrulama + kota + 429 yönetimi.

    Returns:
        (status_code, payload) — payload hata durumunda {"error": ...}
    """
    global _rate_limited_until
    if time.time() < _rate_limited_until:
        return 429, {"error": "OpenSky rate limit aşıldı (429) — kısa süre bekleniyor"}

    if opensky_limiter.remaining_requests <= 0:
        return 0, {"error": "Günlük OpenSky API limiti aşıldı"}

    token = await _get_access_token()
    # Event loop'u asla bloklamadan (time.sleep yerine asyncio.sleep) hız sınırı uygula
    await opensky_limiter.async_wait_if_needed(1.2 if token else 2.5)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        async with httpx.AsyncClient(timeout=25) as client:
            response = await client.get(
                f"{OPENSKY_BASE_URL}{path}", params=params, headers=headers
            )
    except Exception as exc:
        return 0, {"error": f"Bağlantı hatası: {exc}"}

    opensky_limiter.record_request()

    if response.status_code == 200:
        try:
            return 200, response.json()
        except ValueError:
            return 200, None
    if response.status_code == 429:
        _rate_limited_until = time.time() + 45
        retry_s = response.headers.get("X-Rate-Limit-Retry-After-Seconds")
        try:
            secs = float(retry_s)
            if 0 < secs <= 86400:
                retry_min = max(1, int(secs) // 60)
                detail = f" — yaklaşık {retry_min} dk sonra yenilenir"
            else:
                detail = ""
        except (TypeError, ValueError):
            detail = ""
        return 429, {"error": f"OpenSky uçuş listesi kotası doldu (429){detail}"}
    if response.status_code == 403:
        return 403, {
            "error": (
                "OpenSky geçmiş veri erişimi reddedildi (403). "
                "credentials.json içine geçerli clientId/clientSecret ekleyin."
            )
        }
    return response.status_code, {
        "error": f"OpenSky API hatası: {response.status_code}"
    }


async def get_live_flights(
    lamin: float = None,
    lamax: float = None,
    lomin: float = None,
    lomax: float = None,
) -> dict:
    """
    Belirli bölgedeki canlı uçuşları döndürür.
    15 dakika cache'lenir, günlük limit takip edilir.
    """
    lamin = lamin if lamin is not None else 10.0
    lamax = lamax if lamax is not None else 65.0
    lomin = lomin if lomin is not None else -30.0
    lomax = lomax if lomax is not None else 60.0

    cache_key = f"flights:{lamin:.1f},{lamax:.1f},{lomin:.1f},{lomax:.1f}"
    cached = cache.get("opensky", cache_key)
    if cached is not None:
        return {**cached, "from_cache": True}

    status, data = await _opensky_get(
        "/states/all",
        {
            "lamin": lamin, "lamax": lamax,
            "lomin": lomin, "lomax": lomax,
            "extended": 1,  # ADS-B emitter category (uçak sınıfı için)
        },
    )

    if status != 200 or data is None:
        return {
            "flights": [],
            "error": data.get("error") if isinstance(data, dict) else "OpenSky hatası",
            "remaining": opensky_limiter.remaining_requests,
            "from_cache": False,
        }

    states = data.get("states", []) or []
    flights = []
    for state in states:
        if len(state) < 17:
            continue
        altitude_m = state[7]
        velocity_ms = state[9]
        category = state[17] if len(state) > 17 else None
        flight = {
            "icao24": state[0],
            "callsign": (state[1] or "").strip(),
            "origin_country": state[2],
            "longitude": state[5],
            "latitude": state[6],
            "altitude_m": altitude_m,  # barometrik
            "on_ground": state[8],
            "velocity_ms": velocity_ms,
            "true_track": state[10],
            "vertical_rate": state[11],
            "geo_altitude_m": state[13],
            "squawk": state[14],
            "emitter_category": category,
            "aircraft_class": classify_flight(
                velocity_ms, altitude_m, category
            ),
        }
        if not flight["on_ground"] and flight["latitude"] and flight["longitude"]:
            flights.append(flight)

    result = {
        "flights": flights,
        "count": len(flights),
        "timestamp": data.get("time"),
        "remaining": opensky_limiter.remaining_requests,
        "from_cache": False,
        "region": {
            "lamin": lamin, "lamax": lamax,
            "lomin": lomin, "lomax": lomax,
        },
    }

    cache.set("opensky", cache_key, result)
    return result


async def get_flight_track(icao24: str, time_s: Optional[int] = None) -> dict:
    """
    Belirli uçağın iz bilgisi.

    time_s verilmezse (0) uçağın mevcut uçuşunun izi döner. Geçmiş bir
    uçuş için `lastSeen` zaman damgası verilir.
    """
    cache_key = f"track:{icao24}:{time_s or 0}"
    cached = cache.get("opensky", cache_key)
    if cached is not None:
        return {**cached, "from_cache": True}

    status, data = await _opensky_get(
        "/tracks/all", {"icao24": icao24, "time": int(time_s or 0)}
    )
    if status != 200 or data is None:
        return {
            "error": data.get("error") if isinstance(data, dict) else "İz alınamadı",
            "track": [],
        }

    result = {
        "icao24": data.get("icao24"),
        "callsign": (data.get("callsign") or "").strip(),
        "start_time": data.get("startTime"),
        "end_time": data.get("endTime"),
        "track": data.get("path", []),
        "from_cache": False,
    }
    cache.set("opensky", cache_key, result)
    return result


# ═══════════════════════════════════════════════════════════════════
#  Son 24 saatteki gerçek uçuşlar (doğrulama için)
# ═══════════════════════════════════════════════════════════════════

def _flight_summary(raw: dict) -> dict:
    return {
        "icao24": raw.get("icao24"),
        "callsign": (raw.get("callsign") or "").strip(),
        "departure": raw.get("estDepartureAirport"),
        "destination": raw.get("estArrivalAirport"),
        "first_seen": raw.get("firstSeen"),
        "last_seen": raw.get("lastSeen"),
        "departure_distance_m": raw.get("estDepartureAirportHorizDistance"),
        "arrival_distance_m": raw.get("estArrivalAirportHorizDistance"),
    }


# OpenSky anonim erişimi geçmiş uçuşlarda yalnızca son 12 saati kapsar.
# Kimlikli erişimde 7 güne (168 saat, Open-Meteo GFS geçmiş penceresiyle uyumlu)
# kadar gün gün (+24s) genişleyen sorgu yapılır.
ANONYMOUS_HISTORY_HOURS = 12
AUTHENTICATED_HISTORY_HOURS = 168


def get_history_status() -> dict:
    """Kimlik bilgisi yapılandırmasına göre arayüzün kullanacağı pencere."""
    configured = bool(OPENSKY_CLIENT_ID and OPENSKY_CLIENT_SECRET)
    return {
        "credentials_configured": configured,
        "history_hours": (
            AUTHENTICATED_HISTORY_HOURS if configured else ANONYMOUS_HISTORY_HOURS
        ),
        "anonymous_history_hours": ANONYMOUS_HISTORY_HOURS,
        "authenticated_history_hours": AUTHENTICATED_HISTORY_HOURS,
    }


async def _history_window(hours: int) -> tuple:
    """
    İstenen zaman penceresini kimlik durumuna göre sınırla.

    Geçerli OAuth token varsa 48 saat; yoksa OpenSky anonim erişimi
    12 saatten eski uçuşlara 403 döndürür.
    """
    hours = max(1, int(hours))
    token = await _get_access_token()
    limit = AUTHENTICATED_HISTORY_HOURS if token else ANONYMOUS_HISTORY_HOURS
    return min(hours, limit), limit, token is not None


async def _query_flight_windows(path: str, airport: str, hours: int) -> tuple:
    """
    OpenSky uçuş listesini en fazla 24 saatlik parçalara bölerek çek.

    OpenSky aynı sorguda en fazla 2 takvim gününe (partition) izin verir;
    48 saati tek istekte istemek "3. güne taşıyor" hatası verir. 24 saatlik
    parçalar bu sınırın altında kalır ve 48 saate kadar güvenle çalışır.
    """
    cursor = int(datetime.now(timezone.utc).timestamp())
    remaining = max(1, int(hours)) * 3600
    raw_flights: list = []
    errors: list = []

    while remaining > 0:
        span = min(24 * 3600, remaining)
        begin = cursor - span
        status, data = await _opensky_get(
            path, {"airport": airport, "begin": begin, "end": cursor}
        )
        if status == 200 and isinstance(data, list):
            raw_flights.extend(data)
        elif status not in (404,):
            message = (data or {}).get("error") if isinstance(data, dict) else None
            errors.append(message or f"OpenSky API hatası: {status}")
            if status in (0, 403, 429):
                break
        cursor = begin
        remaining -= span

    # Parça sınırlarında aynı uçuş iki kez gelebilir; kimlik + kalkış zamanı
    # ile tekilleştir.
    seen = set()
    flights = []
    for flight in raw_flights:
        key = (flight.get("icao24"), flight.get("firstSeen"))
        if key in seen:
            continue
        seen.add(key)
        flights.append(flight)

    return flights, errors


async def get_recent_arrivals(airport: str, hours: int = 48) -> dict:
    """Bir havalimanına son N saatte inen uçuşlar (OpenSky)."""
    airport = (airport or "").strip().upper()
    hours, limit, authenticated = await _history_window(hours)
    cache_key = f"arrivals:{airport}:{hours}"
    cached = cache.get("opensky", cache_key)
    if cached is not None:
        return {**cached, "from_cache": True}

    flights, errors = await _query_flight_windows(
        "/flights/arrival", airport, hours
    )
    if not flights:
        return {
            "airport": airport,
            "hours": hours,
            "history_limit_hours": limit,
            "authenticated": authenticated,
            "flights": [],
            "count": 0,
            "error": errors[0] if errors else None,
        }

    result = {
        "airport": airport,
        "hours": hours,
        "history_limit_hours": limit,
        "authenticated": authenticated,
        "flights": [_flight_summary(f) for f in flights],
        "count": len(flights),
    }
    if errors:
        result["warning"] = errors[0]
    cache.set("opensky", cache_key, result)
    return result


async def get_recent_departures(airport: str, hours: int = 48) -> dict:
    """Bir havalimanından son N saatte kalkan uçuşlar."""
    airport = (airport or "").strip().upper()
    hours, limit, authenticated = await _history_window(hours)
    cache_key = f"departures:{airport}:{hours}"
    cached = cache.get("opensky", cache_key)
    if cached is not None:
        return {**cached, "from_cache": True}

    flights, errors = await _query_flight_windows(
        "/flights/departure", airport, hours
    )
    if not flights:
        return {
            "airport": airport,
            "hours": hours,
            "history_limit_hours": limit,
            "authenticated": authenticated,
            "flights": [],
            "count": 0,
            "error": errors[0] if errors else None,
        }

    result = {
        "airport": airport,
        "hours": hours,
        "history_limit_hours": limit,
        "authenticated": authenticated,
        "flights": [_flight_summary(f) for f in flights],
        "count": len(flights),
    }
    if errors:
        result["warning"] = errors[0]
    cache.set("opensky", cache_key, result)
    return result


async def _fetch_flight_slice(
    path: str, airport: str, begin: int, end: int,
) -> tuple[list[dict], Optional[str], int]:
    """
    Tek bir (<=24s) OpenSky uçuş dilimini saat-hizalı cache ile çek.

    Böylece gün gün (+24s) genişleyen aramalarda daha önce taranan günler
    asla tekrar sorgulanmaz.
    """
    airport = (airport or "").strip().upper()
    cache_key = f"slice:{path}:{airport}:{int(begin) // 3600}:{int(end) // 3600}"
    cached = cache.get("opensky", cache_key)
    if cached is not None:
        return cached, None, 200

    status, data = await _opensky_get(
        path, {"airport": airport, "begin": int(begin), "end": int(end)}
    )
    if status == 200 and isinstance(data, list):
        seen = set()
        summaries: list[dict] = []
        for raw in data:
            key = (raw.get("icao24"), raw.get("firstSeen"))
            if key in seen:
                continue
            seen.add(key)
            summaries.append(_flight_summary(raw))
        cache.set("opensky", cache_key, summaries)
        return summaries, None, 200

    if status == 404:
        cache.set("opensky", cache_key, [])
        return [], None, 404

    message = (data or {}).get("error") if isinstance(data, dict) else None
    return [], (message or f"OpenSky API hatası: {status}"), status


async def find_flights_in_day(
    origin: str,
    destination: str,
    day_index: int,
    now_ts: Optional[int] = None,
    slice_hours: int = 24,
) -> dict:
    """
    Yalnızca belirtilen tek bir gün diliminde (`day_index=0` → son 24s,
    `day_index=1` → 24-48s öncesi, ...) `origin → destination` uçuşlarını ara.
    """
    origin = (origin or "").strip().upper()
    destination = (destination or "").strip().upper()
    anchor = int(now_ts if now_ts is not None else datetime.now(timezone.utc).timestamp())
    span_h = max(1, min(24, int(slice_hours)))
    end = anchor - int(day_index) * 24 * 3600
    begin = end - span_h * 3600

    arrivals, err, status = await _fetch_flight_slice(
        "/flights/arrival", destination, begin, end
    )
    if err and not arrivals:
        return {
            "matches": [],
            "error": err,
            "status": status,
            "day": int(day_index) + 1,
            "slice_hours": span_h,
        }

    matches = [
        f for f in arrivals
        if (f.get("departure") or "").upper() == origin
    ]

    # Kalkış havalimanı OpenSky'da bazen null döner; yalnızca null kayıt varsa
    # aynı gün diliminin kalkış listesiyle çapraz kontrol yap.
    if not matches and any(not f.get("departure") for f in arrivals):
        departures, _, _ = await _fetch_flight_slice(
            "/flights/departure", origin, begin, end
        )
        dep_by_icao = {}
        for d in departures:
            ic = d.get("icao24")
            if not ic:
                continue
            dest_match = (d.get("destination") or "").upper() == destination
            if dest_match or ic not in dep_by_icao:
                dep_by_icao[ic] = d
        matches = [
            f for f in arrivals
            if f.get("icao24") in dep_by_icao
        ]

    seen = set()
    unique_matches: list[dict] = []
    for f in matches:
        key = (f.get("icao24"), f.get("first_seen"))
        if key in seen:
            continue
        seen.add(key)
        unique_matches.append(f)

    unique_matches.sort(key=lambda f: f.get("last_seen") or 0, reverse=True)
    return {
        "matches": unique_matches,
        "error": None,
        "status": status,
        "day": int(day_index) + 1,
        "slice_hours": span_h,
    }


async def find_recent_flight(
    origin: str, destination: str, hours: int = AUTHENTICATED_HISTORY_HOURS,
) -> dict:
    """
    `origin → destination` uçmuş gerçek uçuşları çakışmasız +1 gün genişleyen
    dilimlerle (1. gün → 2. gün → … → maks. 7 gün) bul.

    İlk eşleşme bulunan günde hemen durur; daha önce taranan günleri tekrar
    sorgulamaz. Anonim erişimde OpenSky 12 saat sınırı korunur.
    """
    origin = (origin or "").strip().upper()
    destination = (destination or "").strip().upper()
    max_hours, _, _ = await _history_window(hours)
    max_days = max(1, math.ceil(max_hours / 24.0))
    now_ts = int(datetime.now(timezone.utc).timestamp())

    searched_days = 0
    searched_hours = 0
    last_error: Optional[str] = None

    for day_idx in range(max_days):
        rem_h = max_hours - day_idx * 24
        if rem_h <= 0:
            break
        span_h = min(24, rem_h)
        res = await find_flights_in_day(
            origin, destination, day_idx, now_ts=now_ts, slice_hours=span_h
        )
        searched_days = day_idx + 1
        searched_hours += span_h

        if res.get("error"):
            last_error = res["error"]
            break

        day_matches = res.get("matches") or []
        if day_matches:
            return {
                "available": True,
                "flight": day_matches[0],
                "alternatives": day_matches[1:11],
                "hours": searched_hours,
                "searched_days": searched_days,
                "searched_hours": searched_hours,
                "max_days": max_days,
                "max_hours": max_hours,
                "now_ts": now_ts,
            }

    if last_error:
        return {
            "available": False,
            "reason": last_error,
            "searched_days": searched_days,
            "searched_hours": searched_hours,
            "max_days": max_days,
            "max_hours": max_hours,
        }

    return {
        "available": False,
        "reason": (
            f"Son {searched_days} gün ({searched_hours} saat) gün gün tarandı "
            f"ancak {origin} → {destination} uçuşu bulunamadı."
        ),
        "searched_days": searched_days,
        "searched_hours": searched_hours,
        "max_days": max_days,
        "max_hours": max_hours,
    }
