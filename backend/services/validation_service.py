"""
SkyOptimizer AI — Gerçek Uçuşla Doğrulama

Modelin kendi içinde tutarlı olması yetmez; gerçek bir uçuşun ADS-B iziyle
karşılaştırılması gerekir. Bu modül:

  1. OpenSky'den son 24 saatte `origin → destination` uçmuş gerçek bir
     uçuşu bulur (varış listesi üzerinden, anonim erişime açık).
  2. O uçuşun izini (`/tracks/all`) çeker ve uçağın gerçek tipini
     hexdb.io'dan alır.
  3. İzi aynı fizik motoruyla değerlendirir: gerçek mesafe, irtifa
     profili, süre ve model tabanlı yakıt tahmini.
  4. Aynı rota için optimizasyonu çalıştırır ve "bu uçak gerçekten böyle
     uçtu; optimizasyon ne kazandırırdı" karşılaştırmasını üretir.

Dürüstlük notları:
  • Yakıt akışı, cost index nominal TAS'ıyla hesaplanır; gözlenen yer hızı
    rüzgâr bilinmediği için TAS yerine kullanılmaz → yakıt tahmini ±%5.
  • Gerçek uçuş, kısıtlı hava sahası / ATC yönlendirmesi / yakıt ikmali
    gibi nedenlerle optimumdan sapabilir; bu bir model hatası değildir.
"""

from __future__ import annotations

import asyncio
import math
import time
from datetime import datetime, timezone
from typing import Optional

from optimization.performance import CI_DEFAULT, get_performance
from services.adsb_service import (
    AUTHENTICATED_HISTORY_HOURS,
    find_flights_in_day,
    find_recent_flight,
    get_flight_track,
)
from services.aircraft_service import get_aircraft
from services.route_planner import plan_route
from utils.geo import haversine_nm


# Aynı rota için tekrarlanan doğrulamalar OpenSky uçuş listesi kotasını
# tüketmesin: başarılı sonuç 10 dakika cache'lenir.
_VALIDATION_CACHE: dict = {}
_CACHE_TTL_S = 600


def _iso(ts: Optional[float]) -> Optional[str]:
    if not ts:
        return None
    try:
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(
            timespec="seconds"
        )
    except (ValueError, OSError, OverflowError):
        return None


def _build_search_window(
    searched_days: Optional[int],
    searched_hours: Optional[int],
    max_days: Optional[int],
    max_hours: Optional[int],
    fallback_hours: int,
    wanted_aircraft_type: Optional[str] = None,
    exact_type_match: Optional[bool] = None,
) -> dict:
    eff_hours = int(searched_hours) if searched_hours else int(fallback_hours)
    eff_days = int(searched_days) if searched_days else max(1, math.ceil(eff_hours / 24.0))
    eff_max_hours = int(max_hours) if max_hours else int(fallback_hours)
    eff_max_days = int(max_days) if max_days else max(1, math.ceil(eff_max_hours / 24.0))
    return {
        "searched_days": eff_days,
        "searched_hours": eff_hours,
        "max_days": eff_max_days,
        "max_hours": eff_max_hours,
        "step_hours": 24,
        "expanded": eff_days > 1,
        "wanted_aircraft_type": wanted_aircraft_type or None,
        "exact_type_match": exact_type_match,
    }


def _aircraft_type_tier(
    cand_type: str, wanted_type: str, wanted_perf_type: str
) -> int:
    """0 = birebir aynı ICAO modeli, 1 = aynı OpenAP performans ailesi, 2 = farklı tip."""
    if not wanted_type:
        return 0
    ct = (cand_type or "").strip().upper()
    if not ct:
        return 2
    if ct == wanted_type:
        return 0
    if wanted_perf_type:
        try:
            if (get_performance(ct).performance_type or "").upper() == wanted_perf_type:
                return 1
        except Exception:
            pass
    return 2


async def _evaluate_candidates(
    raw_candidates: list[dict],
    wanted_type: str,
    aircraft_type: Optional[str],
    cost_index: float,
    gc_nm: Optional[float],
    origin_coord: Optional[tuple[float, float]] = None,
    dest_coord: Optional[tuple[float, float]] = None,
    max_probes: int = 5,
    exact_only: bool = False,
) -> tuple:
    """
    Aday uçuşları sırala (önce birebir model → aynı performans ailesi → inişi
    tamamlanmış → en güncel), en fazla `max_probes` adayda iz çek.

    `exact_only=True` iken (daha önceki günden güvenilir yedek zaten varsa)
    yalnızca `wanted_type` ile birebir eşleşen adaylar için `/tracks/all` çağrılır;
    böylece gün genişletirken OpenSky iz kotası boşa harcanmaz.

    Returns:
        (exact_entry, best_reliable_entry, best_reliable_tier,
         fallback_unreliable, last_unknown_type, probes)
    """
    if not raw_candidates or max_probes <= 0:
        return None, None, 99, None, None, 0

    now_ts = time.time()
    wanted_perf_type = ""
    if wanted_type:
        try:
            wanted_perf_type = (get_performance(wanted_type).performance_type or "").upper()
        except Exception:
            wanted_perf_type = ""

    metas_by_icao: dict[str, dict] = {}
    uniq_cands = []
    seen_ic = set()
    for c in raw_candidates[:10]:
        ic = c.get("icao24")
        if ic and ic not in seen_ic:
            seen_ic.add(ic)
            uniq_cands.append(c)

    if uniq_cands:
        metas = await asyncio.gather(
            *(
                get_aircraft(c.get("icao24"), callsign=c.get("callsign"), include_route=False)
                for c in uniq_cands
            ),
            return_exceptions=True,
        )
        for c, m in zip(uniq_cands, metas):
            if isinstance(m, dict):
                metas_by_icao[c["icao24"]] = m

    def _cand_tier(c: dict) -> int:
        meta_c = metas_by_icao.get(c.get("icao24") or "") or {}
        return _aircraft_type_tier(meta_c.get("type_code") or "", wanted_type, wanted_perf_type)

    def _cand_rank(c: dict) -> tuple[int, int, float]:
        last_seen = float(c.get("last_seen") or 0)
        settled = 0 if (last_seen > 0 and (now_ts - last_seen) >= 1200) else 1
        return (_cand_tier(c), settled, -last_seen)

    pool = raw_candidates[:10]
    if exact_only and wanted_type:
        pool = [c for c in pool if _cand_tier(c) == 0]
        if not pool:
            return None, None, 99, None, None, 0

    candidates = sorted(pool, key=_cand_rank)

    exact_entry = None
    best_reliable = None
    best_reliable_tier = 99
    fallback_unreliable = None
    last_unknown_type = None
    probes = 0

    for cand in candidates[:max_probes]:
        tier = _cand_tier(cand)
        # Zaten güvenilir bir yedek varsa gün içinde kalan farklı tipleri boşuna sorgulama
        if best_reliable is not None and wanted_type and tier > 0:
            break

        probes += 1
        icao24 = cand.get("icao24")
        callsign = cand.get("callsign")
        first_seen = cand.get("first_seen")
        last_seen = cand.get("last_seen")
        midpoint = (
            int((float(first_seen) + float(last_seen)) // 2)
            if first_seen and last_seen and float(last_seen) > float(first_seen)
            else last_seen
        )

        track_result, meta = await _track_and_meta(
            icao24, callsign, midpoint, fallback_time=last_seen,
            cached_meta=metas_by_icao.get(icao24 or ""),
        )
        track = track_result.get("track") or []
        if len(track) < 5:
            continue

        actual_type = (meta or {}).get("type_code") or aircraft_type or "B738"
        perf = get_performance(actual_type)
        if not perf.available or not perf.known_type:
            last_unknown_type = actual_type
            continue

        actual = perf.evaluate_track(
            track,
            cost_index=cost_index,
            origin_coord=origin_coord,
            dest_coord=dest_coord,
            first_seen=first_seen,
            last_seen=last_seen,
            gc_nm=gc_nm,
        )
        if actual is None:
            continue

        pre_reliable, pre_note = _assess_reliability(actual, {}, gc_nm)
        entry = (cand, track, meta, actual_type, perf, actual, pre_reliable, pre_note)
        eff_tier = _aircraft_type_tier(actual_type, wanted_type, wanted_perf_type)
        if pre_reliable:
            if wanted_type and eff_tier == 0:
                exact_entry = entry
                best_reliable = entry
                best_reliable_tier = 0
                break
            if best_reliable is None or eff_tier < best_reliable_tier:
                best_reliable = entry
                best_reliable_tier = eff_tier
            if not wanted_type:
                break
        elif fallback_unreliable is None:
            fallback_unreliable = entry

    return (
        exact_entry,
        best_reliable,
        best_reliable_tier,
        fallback_unreliable,
        last_unknown_type,
        probes,
    )


async def validate_route(
    origin: str,
    destination: str,
    aircraft_type: Optional[str] = None,
    cost_index: float = CI_DEFAULT,
    weights: Optional[dict] = None,
    hours: int = AUTHENTICATED_HISTORY_HOURS,
) -> dict:
    """
    1. günden başlayıp bulamadıkça +1 gün genişleyen gerçek uçuşla modeli karşılaştır.

    Returns:
        {
          "available": bool, "reason": str|None,
          "search_window": {...},
          "flight": {...}, "actual": {...}, "planned": {...},
          "comparison": {...}
        }
    """
    w = weights or {}
    cache_key = (
        origin.upper(),
        destination.upper(),
        (aircraft_type or "").upper(),
        int(round(float(cost_index))),
        int(hours),
        round(float(w.get("fuel", 0.0)), 3),
        round(float(w.get("time", 0.0)), 3),
        round(float(w.get("co2", 0.0)), 3),
    )
    cached = _VALIDATION_CACHE.get(cache_key)
    if cached and time.time() - cached[0] < _CACHE_TTL_S:
        return cached[1]

    found = await find_recent_flight(origin, destination, hours)
    searched_days = found.get("searched_days")
    searched_hours = found.get("searched_hours")
    max_days = found.get("max_days")
    max_hours = found.get("max_hours")
    anchor_now = found.get("now_ts")

    if not found.get("available"):
        reason = found.get("reason", "Uygun uçuş bulunamadı")
        if "403" in str(reason):
            reason = (
                "OpenSky geçmiş uçuş erişimini reddetti (403). "
                "credentials.json içindeki clientId/clientSecret geçerli mi "
                "kontrol edin; anonim erişim yalnızca son 12 saati kapsar."
            )
        elif "429" in str(reason):
            reason = (
                "OpenSky anonim uçuş listesi kotası doldu (429). "
                "Kota yenilenince veya credentials.json içine geçerli "
                "OpenSky anahtarı eklenince tekrar deneyin."
            )
        return {
            "available": False,
            "reason": reason,
            "origin": origin.upper(),
            "destination": destination.upper(),
            "search_window": _build_search_window(
                searched_days, searched_hours, max_days, max_hours, hours
            ),
        }

    wanted_type = (aircraft_type or "").strip().upper()
    gc_nm = great_circle_distance(origin, destination)
    from services.airport_service import get_airport

    o_ap, d_ap = get_airport(origin), get_airport(destination)
    origin_coord = (float(o_ap["latitude"]), float(o_ap["longitude"])) if o_ap else None
    dest_coord = (float(d_ap["latitude"]), float(d_ap["longitude"])) if d_ap else None
    first_candidates = [found["flight"]] + list(found.get("alternatives") or [])[:8]

    (
        exact_chosen,
        best_reliable,
        best_rel_tier,
        fallback_unreliable,
        last_unknown_type,
        total_probes,
    ) = await _evaluate_candidates(
        first_candidates,
        wanted_type,
        aircraft_type,
        cost_index,
        gc_nm,
        origin_coord=origin_coord,
        dest_coord=dest_coord,
        max_probes=5,
        exact_only=False,
    )

    # Güvenilir iz bulunmadıysa VEYA seçilen uçak modeli birebir eşleşmediyse
    # +1 gün geriye genişle (maks. max_days); yedek zaten varsa iz kotasını
    # yalnızca birebir model eşleşmelerinde harca.
    need_exact = bool(wanted_type and exact_chosen is None)
    if (
        (best_reliable is None or need_exact)
        and searched_days is not None
        and max_days is not None
        and searched_days < max_days
    ):
        for next_day_idx in range(int(searched_days), int(max_days)):
            if total_probes >= 8:
                break
            rem_h = int(max_hours or (int(max_days) * 24)) - next_day_idx * 24
            if rem_h <= 0:
                break
            span_h = min(24, rem_h)
            extra = await find_flights_in_day(
                origin, destination, next_day_idx, now_ts=anchor_now, slice_hours=span_h
            )
            searched_days = next_day_idx + 1
            searched_hours = int(searched_hours or 0) + span_h

            if extra.get("error"):
                break
            day_matches = extra.get("matches") or []
            if not day_matches:
                continue

            c_exact, c_rel, c_tier, fb2, unk2, p2 = await _evaluate_candidates(
                day_matches,
                wanted_type,
                aircraft_type,
                cost_index,
                gc_nm,
                origin_coord=origin_coord,
                dest_coord=dest_coord,
                max_probes=max(1, 8 - total_probes),
                exact_only=(best_reliable is not None),
            )
            total_probes += p2
            if unk2 and not last_unknown_type:
                last_unknown_type = unk2
            if c_exact is not None:
                exact_chosen = c_exact
                best_reliable = c_exact
                best_rel_tier = 0
                break
            if c_rel is not None and (best_reliable is None or c_tier < best_rel_tier):
                best_reliable = c_rel
                best_rel_tier = c_tier
            if fallback_unreliable is None and fb2 is not None:
                fallback_unreliable = fb2
            if not wanted_type and best_reliable is not None:
                break

    chosen = exact_chosen or best_reliable or fallback_unreliable

    if chosen is None:
        search_window = _build_search_window(
            searched_days,
            searched_hours,
            max_days,
            max_hours,
            hours,
            wanted_aircraft_type=wanted_type or None,
            exact_type_match=False if wanted_type else None,
        )
        if last_unknown_type:
            return {
                "available": False,
                "reason": (
                    f"{last_unknown_type} için performans modeli bulunamadı. "
                    "Yakıt karşılaştırması yanıltıcı olacağı için yapılmadı."
                ),
                "flight": first_candidates[0],
                "origin": origin.upper(),
                "destination": destination.upper(),
                "search_window": search_window,
            }
        return {
            "available": False,
            "reason": (
                f"Son {search_window['searched_days']} gün gün gün tarandı; uçuş bulundu "
                "ancak OpenSky tam ADS-B iz verisi sağlamadı "
                "(okyanus/alıcı kapsama boşluğu veya henüz indekslenmemiş uçuş)."
            ),
            "flight": first_candidates[0],
            "origin": origin.upper(),
            "destination": destination.upper(),
            "search_window": search_window,
        }

    flight, track, meta, actual_type, perf, actual, _, _ = chosen
    search_window = _build_search_window(
        searched_days,
        searched_hours,
        max_days,
        max_hours,
        hours,
        wanted_aircraft_type=wanted_type or None,
        exact_type_match=(
            actual_type.upper() == wanted_type if wanted_type else None
        ),
    )

    # Uçuşun kendi zamanındaki rüzgârla plan (geçmişe izin ver)
    departure_iso = _iso(flight.get("first_seen"))
    planned = await plan_route(
        origin, destination,
        aircraft_type=actual_type,
        weights=weights,
        cost_index=cost_index,
        departure_time=departure_iso,
        with_weather=False,
        allow_past=True,
    )

    if "error" in planned:
        return {
            "available": False,
            "reason": planned["error"],
            "flight": flight,
            "search_window": search_window,
        }

    optimized = planned["optimized_route"]
    standard = planned["standard_route"]

    comparison = _compare(actual, optimized, standard)
    caveats = [
        "Yakıt, OpenAP performans modeliyle hesaplanır; gerçek rüzgâr tam bilinmediği için ±%5 sapabilir.",
        "Gerçek uçuş ATC yönlendirmesi, kısıtlı saha veya yakıt ikmali nedeniyle optimumdan sapabilir.",
        "Gerçek uçuşun kalkış ağırlığı bilinmez; rota mesafesinden tahmin edilir.",
    ]
    calibration = planned.get("real_world_calibration") or {"available": False}
    rl_agent = planned.get("rl_agent") or {"available": False}
    static_physics = planned.get("static_physics_route")
    reliable, reliability_note = _assess_reliability(
        actual, standard, great_circle_distance(origin, destination)
    )

    if perf.is_proxy:
        caveats.append(
            f"{actual_type} için OpenAP'ta doğrudan model yok; "
            f"{perf.performance_type} vekil performansı kullanıldı. "
            "Vekil tip mutlak yakıtta ±%15 sapabilir; asıl anlamlı olan "
            "iki rotanın aynı modeldeki nispi farkıdır."
        )
    if actual.get("gap_count"):
        caveats.append(
            f"ADS-B izinde {actual['gap_count']} boşluk var (en uzun "
            f"{actual.get('max_gap_min', 0):.0f} dk); bu aralıklar tipik cruise "
            "hızıyla dolduruldu."
        )
    if actual.get("end_gap_bridged_nm"):
        caveats.append(
            f"OpenSky /tracks/all izi varışa {actual['end_gap_bridged_nm']:.0f} NM "
            f"({actual.get('end_gap_bridged_min', 0):.0f} dk) kala kesildi (2400 nokta "
            "sınırı); kalan bacak OpenSky iniş zaman damgasıyla (last_seen) aynı "
            "OpenAP motoruyla tamamlandı."
        )
    if actual.get("start_gap_bridged_nm"):
        caveats.append(
            f"OpenSky /tracks/all izi kalkıştan {actual['start_gap_bridged_nm']:.0f} NM "
            f"({actual.get('start_gap_bridged_min', 0):.0f} dk) sonra başladı; ilk bacak "
            "OpenSky kalkış zaman damgasıyla (first_seen) tamamlandı."
        )

    result = {
        "available": True,
        "method": (
            "Gerçek ADS-B izi aynı fizik motoruyla değerlendirildi; "
            "optimizasyon aynı uçak tipi, aynı kalkış saati rüzgârı ve aynı "
            "ağırlıklarla yeniden hesaplandı."
        ),
        "origin": origin.upper(),
        "destination": destination.upper(),
        "flight": {
            **flight,
            "aircraft_type": actual_type,
            "performance_type": perf.performance_type,
            "performance_proxy": perf.is_proxy,
            "registration": (meta or {}).get("registration"),
            "operator": (meta or {}).get("operator"),
            "model": (meta or {}).get("model"),
            "track_points": len(track),
            "first_seen_utc": departure_iso,
            "last_seen_utc": _iso(flight.get("last_seen")),
        },
        "actual": actual,
        "optimized": {
            "distance_nm": optimized["total_distance_nm"],
            "fuel_kg": optimized["estimated_fuel_kg"],
            "time_min": optimized["estimated_time_min"],
            "co2_kg": optimized["co2_emission_kg"],
            "cruise_altitude_ft": optimized["cruise_altitude_ft"],
        },
        "standard": {
            "distance_nm": standard["total_distance_nm"],
            "fuel_kg": standard["estimated_fuel_kg"],
            "time_min": standard["estimated_time_min"],
            "co2_kg": standard["co2_emission_kg"],
            "cruise_altitude_ft": standard["cruise_altitude_ft"],
        },
        "static_physics_route": static_physics,
        "rl_agent": rl_agent,
        "comparison": comparison,
        "real_world_calibration": calibration,
        "reliable": reliable,
        "reliability_note": reliability_note,
        "search_window": search_window,
        "wind_info": planned.get("wind_info"),
        "departure_time": planned.get("departure_time"),
        "caveats": caveats,
    }
    _VALIDATION_CACHE[cache_key] = (time.time(), result)
    return result


async def _track_and_meta(
    icao24: Optional[str],
    callsign: Optional[str],
    primary_time,
    fallback_time=None,
    cached_meta: Optional[dict] = None,
):
    """İz ve uçak kimliğini paralel çek; uçuş-ortası iz boşsa last_seen ile tekrar dene."""
    import asyncio

    if not icao24:
        return {"track": []}, cached_meta
    track_task = get_flight_track(icao24, primary_time)
    if cached_meta is not None:
        try:
            track_result = await track_task
        except Exception as exc:
            track_result = {"track": [], "error": str(exc)}
        meta = cached_meta
    else:
        meta_task = get_aircraft(icao24, callsign=callsign, include_route=True)
        track_result, meta = await asyncio.gather(
            track_task, meta_task, return_exceptions=True
        )
        if isinstance(track_result, Exception):
            track_result = {"track": [], "error": str(track_result)}
        if isinstance(meta, Exception):
            meta = None

    # OpenSky /tracks/all ilk zaman damgasında boş dönerse yedek zaman damgasını dene
    if (
        len(track_result.get("track") or []) < 5
        and fallback_time is not None
        and fallback_time != primary_time
    ):
        try:
            retry = await get_flight_track(icao24, fallback_time)
            if len(retry.get("track") or []) >= 5:
                track_result = retry
        except Exception:
            pass

    return track_result, meta


def _assess_reliability(
    actual: dict, standard: dict, gc_nm: Optional[float]
) -> tuple:
    """
    İz ve karşılaştırmanın güvenilirliğini denetle.

    Eksik ADS-B kapsaması, kopuk zaman damgaları veya fiziksel olarak
    imkânsız yakıt akışı varsa tasarruf iddiası gösterilmemelidir.
    """
    issues = []
    actual_dist = actual.get("distance_nm") or 0.0
    actual_time = actual.get("time_min") or 0.0
    std_time = standard.get("estimated_time_min") or 0.0
    fuel = actual.get("fuel_kg") or 0.0

    if gc_nm and actual_dist < gc_nm * 0.85:
        issues.append(
            f"iz rotanın yalnızca %{actual_dist / gc_nm * 100:.0f}'ini kapsıyor"
        )
    elif gc_nm and actual_dist > gc_nm * 1.6:
        issues.append(
            f"iz mesafesi rotanın %{actual_dist / gc_nm * 100:.0f}'i (veri sıçraması)"
        )

    unbridged_start = actual.get("unbridged_start_gap_nm") or 0.0
    unbridged_end = actual.get("unbridged_end_gap_nm") or 0.0
    if unbridged_start > 100.0:
        issues.append(
            f"iz kalkıştan {unbridged_start:.0f} NM uzakta başlıyor (eksik başlangıç)"
        )
    if unbridged_end > 100.0:
        issues.append(
            f"iz varışa {unbridged_end:.0f} NM kala kesilmiş (eksik bitiş)"
        )

    flight_dur = actual.get("flight_duration_min") or 0.0
    if flight_dur > 0 and actual_time > 0:
        if abs(actual_time - flight_dur) / flight_dur > 0.12:
            issues.append(
                f"iz süresi ({actual_time:.0f} dk) OpenSky uçuş süresinden "
                f"({flight_dur:.0f} dk) ciddi sapıyor"
            )

    if std_time and actual_time:
        ratio = actual_time / std_time
        if ratio < 0.6:
            issues.append(
                f"iz süresi beklenenin %{ratio * 100:.0f}'i (iz eksik veya yarım)"
            )
        elif ratio > 2.0:
            issues.append(
                f"iz süresi beklenenin %{ratio * 100:.0f}'i (bekleme/kesinti olabilir)"
            )

    if actual_time > 0:
        fuel_per_hour = fuel / (actual_time / 60.0)
        if fuel_per_hour < 100 or fuel_per_hour > 15000:
            issues.append(
                f"saatlik yakıt {fuel_per_hour:.0f} kg/h (fiziksel olarak tutarsız)"
            )

    if issues:
        return False, "; ".join(issues) + ". Yakıt karşılaştırması güvenilir değil."
    return True, None


def _compare(actual: dict, optimized: dict, standard: dict) -> dict:
    """Gerçek uçuş vs optimize rota karşılaştırması."""
    actual_fuel = actual.get("fuel_kg") or 0.0
    actual_time = actual.get("time_min") or 0.0
    actual_dist = actual.get("distance_nm") or 0.0

    opt_fuel = optimized.get("estimated_fuel_kg") or 0.0
    opt_time = optimized.get("estimated_time_min") or 0.0
    opt_dist = optimized.get("total_distance_nm") or 0.0

    fuel_saved = actual_fuel - opt_fuel
    time_saved = actual_time - opt_time

    return {
        "fuel_saved_vs_actual_kg": round(fuel_saved, 1),
        "fuel_saved_vs_actual_percent": round(
            fuel_saved / actual_fuel * 100 if actual_fuel else 0.0, 2
        ),
        "time_saved_vs_actual_min": round(time_saved, 1),
        "time_saved_vs_actual_percent": round(
            time_saved / actual_time * 100 if actual_time else 0.0, 2
        ),
        "co2_saved_vs_actual_kg": round(fuel_saved * 3.16, 1),
        "distance_delta_vs_actual_nm": round(actual_dist - opt_dist, 1),
        "actual_longer_than_optimized": actual_dist > opt_dist,
        # Gerçek uçuşun kendi rotası ne kadar "dolambaçlı"ydı?
        "actual_vs_shortest_extra_nm": round(actual_dist - opt_dist, 1),
        "model_time_delta_min": round(actual_time - opt_time, 1),
        "optimized_is_better": fuel_saved > 0,
    }


def great_circle_distance(origin_icao: str, destination_icao: str) -> Optional[float]:
    """Yardımcı: iki ICAO arası great-circle mesafe (NM)."""
    from services.airport_service import get_airport

    a = get_airport(origin_icao)
    b = get_airport(destination_icao)
    if not a or not b:
        return None
    return haversine_nm(
        a["latitude"], a["longitude"], b["latitude"], b["longitude"]
    )
