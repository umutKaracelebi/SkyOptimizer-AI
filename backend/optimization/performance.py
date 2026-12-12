"""
SkyOptimizer AI — Uçak Performans Modeli (4B)

Bu modül rota optimizasyonunun fizik çekirdeğidir. OpenAP'ın uçak veritabanı
ve yakıt modeli üzerine dört ek boyut ekler:

  1. COST INDEX (CI)      — hız–yakıt takası. Havayolları CI ile "zaman
                            maliyeti / yakıt maliyeti" oranını seçer.
  2. TIRMANMA / ALÇALMA   — kısa rotalarda toplam yakıtın büyük kısmı bu
                            fazlarda yanar; cruise tek başına yetersizdir.
  3. KÜTLE AZALMASI       — yakıt yandıkça kütle düşer, yakıt akışı azalır.
  4. İRTİFA KATMANLARI    — FL300/340/390 rüzgârları ayrı ayrı değerlendirilir.

Model dürüstlük ilkesi: taban yakıt akışı OpenAP'tan gelir (ICAO emisyon
veritabanı + Gur vd. 2010 dalga sürüklemesi). OpenAP'ın hız duyarlılığı
M0.74–M0.82 bandında gerçek uçak davranışını yansıtmadığı için (modelde
spesifik menzil hızla sürekli artıyor) hız etkisi, yayınlanmış 737/A320
CI davranışına kalibre edilmiş bir üstel düzeltme ile uygulanır.
`METHOD_NOTES` alanı bu varsayımları API yanıtında açıkça belgeler.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Optional

from utils.geo import fuel_to_co2

try:
    from openap import FuelFlow, prop
    import openap.mass as openap_mass
    OPENAP_AVAILABLE = True
except Exception:  # pragma: no cover - OpenAP kurulu değilse
    OPENAP_AVAILABLE = False


# ─── Sabitler ───────────────────────────────────────────────────────
KTS_TO_MS = 0.514444
FT_TO_M = 0.3048
ISA_SEA_LEVEL_K = 288.15
ISA_LAPSE_K_PER_M = 0.0065
GAMMA = 1.4
R_AIR = 287.05287

# Cost index → Mach eşlemesi (uçak tipine göre ölçeklenir)
CI_MIN = 0
CI_MAX = 200
CI_DEFAULT = 30

# Transonik hız–yakıt modeli: nominal Mach altında yatay, uçağa özgü drag-divergence
# Mach (M_dd = M_nom + 0.55·(M_mo − M_nom)) üstünde M_mo'ya doğru kuadratik dalga
# sürüklemesi (Boeing/Airbus FCOM süperkritik kanat karakteristiği).
SPEED_FUEL_EXPONENT = 0.35
TRANSONIC_WAVE_DRAG_AT_MMO = 0.065
WAVE_DRAG_MDD_FRAC = 0.55

# Yakıt fiyatı (USD/kg, Jet A-1 küresel ortalama)
FUEL_PRICE_USD_PER_KG = 0.80

# OpenAP 2.4'te doğrudan bulunmayan tipler için en yakın vekil.
# Örn. A339 (A330-900) → A333 (A330-300): aynı gövde ailesi, benzer
# yakıt akışı. Vekil kullanıldığında API yanıtı bunu açıkça bildirir.
_OPENAP_PROXIES = {
    "A339": "A333",
    "A338": "A332",
    "A35K": "A359",
    "B78X": "B789",
    "B779": "B77W",
    "E295": "E195",
    "BCS1": "A319",
    "BCS3": "A320",
}

# Basit (OpenAP yoksa) yedek model parametreleri
_FALLBACK = {
    "B738": {"oew": 41400, "mtow": 79000, "nominal_mach": 0.789, "mmo": 0.82,
             "ff_kg_s": 0.70, "cruise_alt": 35000},
}


@dataclass
class PhaseResult:
    """Tek bir uçuş fazının (tırmanma/cruise/alçalma) çıktısı."""
    time_min: float
    fuel_kg: float
    distance_nm: float
    altitude_ft: float = 0.0

    def to_dict(self) -> dict:
        return {
            "time_min": round(self.time_min, 1),
            "fuel_kg": round(self.fuel_kg, 1),
            "distance_nm": round(self.distance_nm, 1),
            "altitude_ft": round(self.altitude_ft, 0),
        }


class AircraftPerformance:
    """
    Tek bir uçak tipi için hız, yakıt akışı ve dikey profil modeli.

    Nesneler uçak tipine göre `get_performance()` üzerinden cache'lenir;
    OpenAP nesneleri pahalı olduğu için her istekte yeniden kurulmaz.
    """

    def __init__(self, aircraft_type: str = "B738"):
        self.aircraft_type = (aircraft_type or "B738").upper()
        self.ac = self.aircraft_type
        self.available = False
        self.known_type = False
        # OpenAP'ta gerçekten kullanılan tip (vekil olabilir).
        self.performance_type: Optional[str] = None
        self.is_proxy = False

        if OPENAP_AVAILABLE:
            candidates = [self.ac]
            proxy = _OPENAP_PROXIES.get(self.ac)
            if proxy:
                candidates.append(proxy)
            last_error = None
            for candidate in candidates:
                try:
                    # use_synonym: A21N→A321, B38M→B737 gibi yeni tipler
                    # OpenAP veritabanında doğrudan yoksa en yakın türe eşlenir.
                    props = prop.aircraft(candidate, use_synonym=True)
                    fuelflow = FuelFlow(ac=candidate, use_synonym=True)
                except Exception as exc:  # pragma: no cover
                    last_error = exc
                    continue

                self.props = props
                self.fuelflow = fuelflow
                self.performance_type = candidate
                self.is_proxy = candidate != self.ac
                cruise = props.get("cruise", {}) or {}
                self.nominal_mach = float(cruise.get("mach") or 0.78)
                self.nominal_alt_ft = float(cruise.get("height") or 10668) / FT_TO_M
                self.mmo = float(props.get("mmo") or 0.82)
                self.mtow = float(props.get("mtow") or 79000)
                self.mlw = float(props.get("mlw") or self.mtow * 0.84)
                self.oew = float(props.get("oew") or self.mtow * 0.52)
                self.mfc_l = float(props.get("mfc") or 20000)
                self.max_fuel_kg = self.mfc_l * 0.8025
                self.available = True
                self.known_type = True
                break
            if not self.available:  # pragma: no cover
                print(
                    f"[UYARI] OpenAP {self.ac} yüklenemedi, basit model: "
                    f"{last_error}"
                )

        if not self.available:
            # Bilinmeyen tip: B738 büyüklüğünde kaba bir yedek. Bu durumda
            # known_type=False kalır; doğrulama karşılaştırmayı reddeder.
            self.performance_type = "B738"
            self.is_proxy = True
            fb = _FALLBACK.get(self.ac, _FALLBACK["B738"])
            self.nominal_mach = fb["nominal_mach"]
            self.nominal_alt_ft = fb["cruise_alt"]
            self.mmo = fb["mmo"]
            self.mtow = fb["mtow"]
            self.mlw = fb["mtow"] * 0.84
            self.oew = fb["oew"]
            self.max_fuel_kg = 16000.0

        # Yakıt akışı cache'i: (irtifa_ft, tas_kts, yuvarlanmış kütle) → kg/s
        self._ff_cache: dict = {}

    # ═══════════════════════════════════════════════════════════════
    #  Hız / irtifa
    # ═══════════════════════════════════════════════════════════════

    @staticmethod
    def speed_of_sound_kts(altitude_ft: float) -> float:
        """ISA troposferde ses hızı (knots)."""
        alt_m = max(0.0, altitude_ft * FT_TO_M)
        temp_k = ISA_SEA_LEVEL_K - ISA_LAPSE_K_PER_M * alt_m
        temp_k = max(temp_k, 216.65)  # tropopoz alt sınırı
        return math.sqrt(GAMMA * R_AIR * temp_k) / KTS_TO_MS

    def mach_for_ci(self, cost_index: float) -> float:
        """
        Cost index → cruise Mach (içbükey FMS eğrisi).

        CI 0   → uzun menzil cruise (LRC = nominal − 0.022).
        CI 30–40 → havayolu standart seyir Mach'ı (OpenAP nominal_mach).
        CI 200 → yüksek hızlı cruise (HSC = min(Mmo − 0.005, nominal + 0.045)).
        """
        ci = max(CI_MIN, min(CI_MAX, float(cost_index)))
        mach_lrc = max(0.68, self.nominal_mach - 0.022)
        mach_hsc = min(self.mmo - 0.005, self.nominal_mach + 0.045)
        if mach_hsc <= mach_lrc:
            return self.nominal_mach
        frac = math.log1p(ci / 20.0) / math.log1p((CI_MAX - CI_MIN) / 20.0)
        return mach_lrc + (mach_hsc - mach_lrc) * frac

    def tas_for_ci(self, cost_index: float, altitude_ft: float) -> float:
        """CI'ya karşılık gelen gerçek hava hızı (TAS, knots)."""
        return self.mach_for_ci(cost_index) * self.speed_of_sound_kts(altitude_ft)

    def optimal_cruise_alt_ft(self, distance_nm: float) -> float:
        """
        Mesafeye göre makul cruise irtifası (fiziksel sınır).

        34 NM'lik bir hop FL390'da uçulmaz; kısa rotalarda irtifa kısıtlanır.
        """
        if distance_nm <= 120:
            return 12000.0
        if distance_nm <= 300:
            return 22000.0
        if distance_nm <= 700:
            return 30000.0
        return 35000.0

    def candidate_levels(self, distance_nm: float) -> list:
        """
        Değerlendirilecek (basınç_hPa, irtifa_ft) katmanları.

        Kısa rotalarda 390 hPa yerine 500/400 hPa kullanılır — FL390'da
        34 NM uçmak fiziksel olarak anlamsızdır.
        """
        if distance_nm <= 60:
            return [(850, 6000)]
        if distance_nm <= 120:
            return [(700, 10000)]
        if distance_nm <= 300:
            return [(500, 18000), (400, 24000)]
        if distance_nm <= 700:
            return [(400, 24000), (300, 30000), (250, 34000)]
        return [(300, 30000), (250, 34000), (200, 39000)]

    # ═══════════════════════════════════════════════════════════════
    #  Kütle
    # ═══════════════════════════════════════════════════════════════

    def time_cost_usd_per_min(self) -> float:
        """
        Uçak MTOW ölçeğine göre doğrudan süre işletme maliyeti (USD/dk).

        Eurocontrol Standard Inputs referansı: dar gövde (B738, 79t) = $25/dk,
        bölgesel (E190, 50t) ≈ $18/dk, geniş gövde (B789/A359/B77W, 250–350t) ≈ $70–93/dk.
        """
        scale = (max(self.mtow, 20000.0) / 79000.0) ** 0.88
        return round(max(18.0, min(110.0, 25.0 * scale)), 1)

    def max_cruise_alt_ft(self, mass_kg: float) -> float:
        """
        Ağırlığa bağlı aerodinamik seyir irtifa tavanı (Boeing/Airbus FCOM zarfı).

        Ağır kalkış kütlesinde uçak doğrudan FL390'a çıkamaz; yakıt yandıkça
        tavan açılır ve uçuş ortası step-climb fiziksel olarak mümkün hâle gelir.
        """
        w_ratio = (float(mass_kg) - self.oew) / max(self.mtow - self.oew, 1.0)
        if w_ratio > 0.76:
            return 31000.0  # FL300 üst sınırı (ağır kalkış)
        if w_ratio > 0.58:
            return 35000.0  # FL340 üst sınırı (orta-ağır yük)
        return 41000.0      # FL390+ serbest (hafiflemiş uçak)

    def initial_mass(self, distance_nm: float, load_factor: float = 0.8) -> float:
        """
        Rota mesafesine göre kalkış kütlesi (kg).

        OpenAP `ac["cruise"]["range"]` kilometre cinsinden olduğu için
        `distance_nm * 1.852` (km) geçirilir. Sonuç OEW–MTOW arasına kırpılır.
        """
        if OPENAP_AVAILABLE:
            try:
                mass = float(openap_mass.from_range(
                    self.performance_type or "B738",
                    max(distance_nm, 100.0) * 1.852,
                    load_factor=load_factor,
                ))
            except Exception:
                mass = self.oew + self.max_fuel_kg * 0.35 + (self.mtow - self.oew) * 0.25
        else:
            mass = self.oew + self.max_fuel_kg * 0.35 + (self.mtow - self.oew) * 0.25

        min_mass = self.oew + (self.mtow - self.oew) * 0.15
        return max(min_mass, min(self.mtow, mass))

    def landing_mass(self, takeoff_mass: float, trip_fuel_kg: float) -> float:
        return max(self.oew, takeoff_mass - trip_fuel_kg)

    # ═══════════════════════════════════════════════════════════════
    #  Yakıt akışı
    # ═══════════════════════════════════════════════════════════════

    def fuel_flow_kg_s(
        self,
        mass_kg: float,
        tas_kts: float,
        altitude_ft: float,
        vertical_rate_fpm: float = 0.0,
    ) -> float:
        """
        Cruise/tırmanma/alçalma yakıt akışı (kg/s).

        OpenAP `enroute` taban alınır (kütle, hız, irtifa ve dikey hız
        gerçekten hesaba girer). Hız etkisi, nominal hıza göre üstel
        düzeltme ile uygulanır (SPEED_FUEL_EXPONENT).
        """
        tas = max(120.0, float(tas_kts))
        a_kts = max(100.0, self.speed_of_sound_kts(altitude_ft))
        nominal_tas = max(150.0, self.nominal_mach * a_kts)

        # Cache anahtarı: 250 kg kütle, 1 kt hız, 500 ft irtifa kuantizasyonu
        key = (
            int(round(altitude_ft / 500.0)),
            int(round(tas)),
            int(round(mass_kg / 250.0)) * 250,
            int(round(vertical_rate_fpm / 250.0)) * 250,
        )
        cached = self._ff_cache.get(key)
        if cached is not None:
            return cached

        base = None
        if self.available:
            try:
                # OpenAP FuelFlow.enroute: mass [kg], tas [kt], alt [ft], vs [fpm]
                base = float(self.fuelflow.enroute(
                    mass=max(mass_kg, self.oew),
                    tas=tas,
                    alt=max(altitude_ft, 0.0),
                    vs=vertical_rate_fpm,
                ))
            except Exception:
                base = None

        if base is None or not math.isfinite(base) or base <= 0:
            # Basit yedek: cruise ~0.70 kg/s, irtifa ile hafif düşüş
            base = 0.70 * (1.0 - 0.25 * (altitude_ft / 40000.0))
            base *= max(0.7, min(1.35, mass_kg / 65000.0))

        # Transonik cruise hız etkisi (yalnızca düz seyirde uygulanır; tırmanma ve
        # alçalma itki/hız profili doğrudan OpenAP enroute(vs=...) ile modellenir).
        # Dalga sürüklemesi her uçağın kendi M_dd = M_nom + 0.55·(M_mo − M_nom)
        # eşiğinden M_mo'ya kadar kuadratik artar (+%6.5 @ M_mo).
        if abs(vertical_rate_fpm) < 100.0:
            ratio = tas / nominal_tas
            mach = tas / a_kts
            m_dd = self.nominal_mach + WAVE_DRAG_MDD_FRAC * max(0.01, self.mmo - self.nominal_mach)
            span = max(0.01, self.mmo - m_dd)
            excess = max(0.0, (mach - m_dd) / span)
            wave_drag = 1.0 + TRANSONIC_WAVE_DRAG_AT_MMO * (excess ** 2)
            speed_factor = (ratio ** SPEED_FUEL_EXPONENT) * wave_drag
            ff = base * speed_factor
        else:
            ff = base

        self._ff_cache[key] = ff
        return ff

    def cruise_flow_per_nm(
        self,
        mass_kg: float,
        cost_index: float,
        altitude_ft: float,
        headwind_kts: float = 0.0,
    ) -> tuple:
        """
        Cruise için NM başına yakıt (kg/NM) ve dakika (dk/NM).

        Dönüş: (fuel_per_nm, min_per_nm, ground_speed, tas, mach)
        """
        tas = self.tas_for_ci(cost_index, altitude_ft)
        gs = max(120.0, tas - headwind_kts)
        ff = self.fuel_flow_kg_s(mass_kg, tas, altitude_ft)
        fuel_per_nm = ff * 3600.0 / gs
        min_per_nm = 60.0 / gs
        return fuel_per_nm, min_per_nm, gs, tas, self.mach_for_ci(cost_index)

    # ═══════════════════════════════════════════════════════════════
    #  Dikey profil (tırmanma / alçalma)
    # ═══════════════════════════════════════════════════════════════

    def climb_profile(
        self,
        from_ft: float,
        to_ft: float,
        mass_kg: float,
        step_ft: float = 2000.0,
        headwind_kts: float = 0.0,
        cost_index: float = CI_DEFAULT,
    ) -> PhaseResult:
        """
        Tırmanma fazı: sabit adımlarla OpenAP yakıt akışı integrasyonu.

        Dikey hız irtifayla azalır (2200 → 1200 fpm), hız 300 kt CAS'tan
        CI'ya karşılık gelen Mach'a kadar TAS'a çevrilir; rüzgâr yer hızına yansır.
        """
        if to_ft <= from_ft + 100:
            return PhaseResult(0.0, 0.0, 0.0, from_ft)

        alt = float(from_ft)
        time_min = 0.0
        fuel = 0.0
        distance = 0.0
        mass = mass_kg
        climb_mach = self.mach_for_ci(cost_index)
        ci_clamped = max(CI_MIN, min(CI_MAX, float(cost_index)))
        ci_frac = math.log1p(ci_clamped / 20.0) / math.log1p((CI_MAX - CI_MIN) / 20.0)
        cas_shift = -15.0 + 38.0 * ci_frac

        while alt < to_ft - 1e-6:
            alt_next = min(to_ft, alt + step_ft)
            mid = (alt + alt_next) / 2.0
            vs = 2200.0 if mid < 15000 else 1800.0 if mid < 25000 else 1200.0
            if mid < 10000:
                cas = 250.0  # ICAO FL100 altı 250 kt sınırı
            elif mid < 25000:
                cas = 300.0 + cas_shift
            else:
                cas = 290.0 + cas_shift
            tas = min(cas / max(self._density_ratio(mid), 1e-3) ** 0.5,
                      climb_mach * self.speed_of_sound_kts(mid))
            gs = max(120.0, tas - headwind_kts)
            dt_min = (alt_next - alt) / vs
            ff = self.fuel_flow_kg_s(mass, tas, mid, vertical_rate_fpm=vs)
            burned = ff * dt_min * 60.0
            fuel += burned
            mass = max(self.oew, mass - burned)
            time_min += dt_min
            distance += gs * dt_min / 60.0
            alt = alt_next

        return PhaseResult(time_min, fuel, distance, to_ft)

    def descent_profile(
        self,
        from_ft: float,
        to_ft: float,
        mass_kg: float,
        step_ft: float = 2000.0,
        headwind_kts: float = 0.0,
        cost_index: float = CI_DEFAULT,
    ) -> PhaseResult:
        """Alçalma fazı — tipik 1500-1800 fpm, düşük itki; rüzgâr ve CI dâhil."""
        if from_ft <= to_ft + 100:
            return PhaseResult(0.0, 0.0, 0.0, to_ft)

        alt = float(from_ft)
        time_min = 0.0
        fuel = 0.0
        distance = 0.0
        mass = mass_kg
        desc_mach = self.mach_for_ci(cost_index)
        ci_clamped = max(CI_MIN, min(CI_MAX, float(cost_index)))
        ci_frac = math.log1p(ci_clamped / 20.0) / math.log1p((CI_MAX - CI_MIN) / 20.0)
        cas_shift = -15.0 + 38.0 * ci_frac

        while alt > to_ft + 1e-6:
            alt_next = max(to_ft, alt - step_ft)
            mid = (alt + alt_next) / 2.0
            vs = -1500.0 if mid > 10000 else -1200.0
            cas = (290.0 + cas_shift) if mid > 10000 else 250.0
            tas = min(cas / max(self._density_ratio(mid), 1e-3) ** 0.5,
                      desc_mach * self.speed_of_sound_kts(mid))
            gs = max(120.0, tas - headwind_kts)
            dt_min = (alt - alt_next) / abs(vs)
            ff = self.fuel_flow_kg_s(mass, tas, mid, vertical_rate_fpm=vs)
            burned = ff * dt_min * 60.0
            fuel += burned
            mass = max(self.oew, mass - burned)
            time_min += dt_min
            distance += gs * dt_min / 60.0
            alt = alt_next

        return PhaseResult(time_min, fuel, distance, to_ft)

    @staticmethod
    def _density_ratio(altitude_ft: float) -> float:
        """
        ISA yoğunluk oranı σ = ρ/ρ0 (CAS → TAS dönüşümü için).

        Troposferde σ = (T/T₀)^(g/(L·R) − 1) ≈ (T/T₀)^4.2561
        """
        alt_m = max(0.0, altitude_ft * FT_TO_M)
        t = max(ISA_SEA_LEVEL_K - ISA_LAPSE_K_PER_M * alt_m, 216.65)
        return (t / ISA_SEA_LEVEL_K) ** 4.2561

    # ═══════════════════════════════════════════════════════════════
    #  Rota profili
    # ═══════════════════════════════════════════════════════════════

    def evaluate_route(
        self,
        segments: Iterable[dict],
        cruise_alt_ft: float,
        cost_index: float,
        takeoff_elev_ft: float = 0.0,
        landing_elev_ft: float = 0.0,
        initial_mass_kg: Optional[float] = None,
    ) -> dict:
        """
        Bir rota boyunca kütle azalmasını ve fazları entegre eder.

        Args:
            segments: [{"distance_nm", "headwind_kts"}] sırayla
            cruise_alt_ft: cruise irtifası
            cost_index: CI
            takeoff_elev_ft / landing_elev_ft: havalimanı yükseklikleri
            initial_mass_kg: verilmezse rota mesafesinden tahmin edilir

        Returns:
            Toplam yakıt/süre/mesafe + faz kırılımı + kütle profili.
        """
        segments = list(segments)
        path_distance = sum(max(0.0, s.get("distance_nm", 0.0)) for s in segments)
        if initial_mass_kg is None:
            initial_mass_kg = self.initial_mass(path_distance + 150)

        first_hw = float(segments[0].get("headwind_kts", 0.0) or 0.0) if segments else 0.0
        last_hw = float(segments[-1].get("headwind_kts", 0.0) or 0.0) if segments else 0.0

        # ── Dikey profil rotaya sığmalı ────────────────────────────
        # Tırmanma + alçalma yatay mesafesi rota uzunluğuna yaklaşırsa
        # (çok kısa hop) cruise irtifası düşürülür; aksi hâlde profil
        # rota mesafesini aşar.
        altitude = float(cruise_alt_ft)
        climb = self.climb_profile(
            takeoff_elev_ft, altitude, initial_mass_kg,
            headwind_kts=first_hw, cost_index=cost_index,
        )
        descent = self.descent_profile(
            altitude, landing_elev_ft, max(self.oew, initial_mass_kg - climb.fuel_kg),
            headwind_kts=last_hw, cost_index=cost_index,
        )
        for _ in range(8):
            vertical_distance = climb.distance_nm + descent.distance_nm
            if vertical_distance <= 0.85 * max(path_distance, 1.0) or altitude <= 3500:
                break
            altitude = max(3500.0, altitude * 0.72)
            climb = self.climb_profile(
                takeoff_elev_ft, altitude, initial_mass_kg,
                headwind_kts=first_hw, cost_index=cost_index,
            )
            descent = self.descent_profile(
                altitude, landing_elev_ft,
                max(self.oew, initial_mass_kg - climb.fuel_kg),
                headwind_kts=last_hw, cost_index=cost_index,
            )

        # ── Cruise: yolun tırmanma/alçalma dışında kalan kısmı ─────
        # Yol mesafesi havalimanı→havalimanıdır; tırmanma ve alçalma bu
        # mesafenin içindedir, üstüne eklenmez.
        mass = max(self.oew, initial_mass_kg - climb.fuel_kg)
        fuel = climb.fuel_kg
        time_min = climb.time_min
        distance = path_distance
        tas = self.tas_for_ci(cost_index, altitude)
        mach = self.mach_for_ci(cost_index)

        cruise_remaining = max(0.0, path_distance - climb.distance_nm - descent.distance_nm)
        climb_remaining = climb.distance_nm
        cruise_distance = 0.0
        cruise_time = 0.0
        headwind_sum = 0.0
        mass_samples = [round(mass, 0)]

        for seg in segments:
            seg_dist = max(0.0, seg.get("distance_nm", 0.0))
            if seg_dist <= 0:
                continue

            if climb_remaining > 0:
                used = min(seg_dist, climb_remaining)
                climb_remaining -= used
                seg_dist -= used
            if seg_dist <= 0 or cruise_remaining <= 0:
                continue

            used = min(seg_dist, cruise_remaining)
            headwind = float(seg.get("headwind_kts", 0.0) or 0.0)
            gs = max(120.0, tas - headwind)
            dt_min = used / gs * 60.0
            ff = self.fuel_flow_kg_s(mass, tas, altitude)
            burned = ff * dt_min * 60.0
            fuel += burned
            mass = max(self.oew, mass - burned)
            cruise_remaining -= used
            cruise_distance += used
            cruise_time += dt_min
            headwind_sum += headwind * used
            mass_samples.append(round(mass, 0))

        time_min += cruise_time

        # Alçalma, cruise sonrası kütleyle yeniden hesaplanır
        descent = self.descent_profile(
            altitude, landing_elev_ft, mass,
            headwind_kts=last_hw, cost_index=cost_index,
        )
        fuel += descent.fuel_kg
        time_min += descent.time_min
        mass = max(self.oew, mass - descent.fuel_kg)

        avg_headwind = headwind_sum / cruise_distance if cruise_distance > 0 else 0.0
        avg_gs = cruise_distance / cruise_time * 60.0 if cruise_time > 0 else tas

        return {
            "total_distance_nm": round(distance, 1),
            "cruise_distance_nm": round(cruise_distance, 1),
            "fuel_kg": round(fuel, 1),
            "time_min": round(time_min, 1),
            "co2_kg": round(fuel_to_co2(fuel), 1),
            "takeoff_mass_kg": round(initial_mass_kg, 0),
            "landing_mass_kg": round(mass, 0),
            "mass_samples_kg": mass_samples,
            "fuel_capacity_kg": round(self.max_fuel_kg, 0),
            "feasible": fuel <= self.max_fuel_kg * 1.02,
            "fuel_margin_kg": round(self.max_fuel_kg - fuel, 0),
            "cruise_altitude_ft": round(altitude, 0),
            "tas_kts": round(tas, 0),
            "mach": round(mach, 3),
            "avg_ground_speed_kts": round(avg_gs, 0),
            "avg_headwind_kts": round(avg_headwind, 0),
            "cost_index": int(max(CI_MIN, min(CI_MAX, cost_index))),
            "phases": {
                "climb": climb.to_dict(),
                "cruise": {
                    "time_min": round(cruise_time, 1),
                    "fuel_kg": round(fuel - climb.fuel_kg - descent.fuel_kg, 1),
                    "distance_nm": round(cruise_distance, 1),
                    "altitude_ft": round(altitude, 0),
                },
                "descent": descent.to_dict(),
            },
            "fuel_cost_usd": round(fuel * FUEL_PRICE_USD_PER_KG, 2),
        }

    def evaluate_route_4d(
        self,
        segments: Iterable[dict],
        takeoff_elev_ft: float = 0.0,
        landing_elev_ft: float = 0.0,
        initial_mass_kg: Optional[float] = None,
    ) -> dict:
        """
        4B (yatay + dikey step-climb + dinamik Cost Index) rota profili.

        Her segment kendi `altitude_ft` ve `cost_index` değerini taşıyabilir.
        İrtifa değişimlerinde gerçek OpenAP tırmanma/alçalma yakıtı ve süresi
        hesaba katılır; böylece RL ajanının 4B kararları fizik motoruyla
        %100 tutarlı şekilde değerlendirilir.
        """
        segments = list(segments)
        if not segments:
            return self.evaluate_route(
                [], cruise_alt_ft=30000.0, cost_index=CI_DEFAULT,
                takeoff_elev_ft=takeoff_elev_ft, landing_elev_ft=landing_elev_ft,
                initial_mass_kg=initial_mass_kg,
            )

        path_distance = sum(max(0.0, float(s.get("distance_nm", 0.0))) for s in segments)
        if initial_mass_kg is None:
            initial_mass_kg = self.initial_mass(path_distance + 150)

        first_alt = float(segments[0].get("altitude_ft", 30000.0))
        last_alt = float(segments[-1].get("altitude_ft", first_alt))
        first_hw = float(segments[0].get("headwind_kts", 0.0) or 0.0)
        last_hw = float(segments[-1].get("headwind_kts", 0.0) or 0.0)
        first_ci = float(max(CI_MIN, min(CI_MAX, float(segments[0].get("cost_index", CI_DEFAULT)))))
        last_ci = float(max(CI_MIN, min(CI_MAX, float(segments[-1].get("cost_index", first_ci)))))

        # İlk tırmanma ve son alçalmanın rota uzunluğuna sığmasını sağla
        alt_scale = 1.0
        climb = self.climb_profile(
            takeoff_elev_ft, first_alt, initial_mass_kg,
            headwind_kts=first_hw, cost_index=first_ci,
        )
        descent = self.descent_profile(
            last_alt, landing_elev_ft, max(self.oew, initial_mass_kg - climb.fuel_kg),
            headwind_kts=last_hw, cost_index=last_ci,
        )
        for _ in range(8):
            if (climb.distance_nm + descent.distance_nm) <= 0.85 * max(path_distance, 1.0) or first_alt * alt_scale <= 3500:
                break
            alt_scale *= 0.72
            climb = self.climb_profile(
                takeoff_elev_ft, max(3500.0, first_alt * alt_scale), initial_mass_kg,
                headwind_kts=first_hw, cost_index=first_ci,
            )
            descent = self.descent_profile(
                max(3500.0, last_alt * alt_scale), landing_elev_ft,
                max(self.oew, initial_mass_kg - climb.fuel_kg),
                headwind_kts=last_hw, cost_index=last_ci,
            )

        mass = max(self.oew, initial_mass_kg - climb.fuel_kg)
        fuel = climb.fuel_kg
        time_min = climb.time_min
        current_alt = max(3500.0, first_alt * alt_scale)

        cruise_remaining = max(0.0, path_distance - climb.distance_nm - descent.distance_nm)
        climb_remaining = climb.distance_nm
        cruise_distance = 0.0
        cruise_time = 0.0
        headwind_sum = 0.0
        ci_weighted_sum = 0.0
        alt_weighted_sum = 0.0
        tas_weighted_sum = 0.0
        mach_weighted_sum = 0.0
        mass_samples = [round(mass, 0)]
        altitude_profile = []
        step_changes = 0

        for idx, seg in enumerate(segments):
            seg_dist = max(0.0, float(seg.get("distance_nm", 0.0)))
            seg_alt = max(3500.0, float(seg.get("altitude_ft", current_alt)) * alt_scale)
            seg_ci = float(max(CI_MIN, min(CI_MAX, float(seg.get("cost_index", CI_DEFAULT)))))
            headwind = float(seg.get("headwind_kts", 0.0) or 0.0)

            altitude_profile.append({
                "step": idx,
                "altitude_ft": round(seg_alt, 0),
                "level_mb": int(seg.get("level_mb", 300)),
                "cost_index": int(round(seg_ci)),
                "headwind_kts": round(headwind, 1),
                "distance_nm": round(seg_dist, 1),
            })

            if seg_dist <= 0:
                continue

            if climb_remaining > 0:
                used_c = min(seg_dist, climb_remaining)
                climb_remaining -= used_c
                seg_dist -= used_c
            if seg_dist <= 0 or cruise_remaining <= 0:
                continue

            used = min(seg_dist, cruise_remaining)
            cruise_remaining -= used

            # Uçuş ortası step-climb / step-descent
            if abs(seg_alt - current_alt) >= 500.0:
                if seg_alt > current_alt:
                    step_phase = self.climb_profile(
                        current_alt, seg_alt, mass,
                        headwind_kts=headwind, cost_index=seg_ci,
                    )
                else:
                    step_phase = self.descent_profile(
                        current_alt, seg_alt, mass,
                        headwind_kts=headwind, cost_index=seg_ci,
                    )
                step_changes += 1
                step_tas = self.tas_for_ci(seg_ci, (current_alt + seg_alt) / 2.0)
                step_mach = self.mach_for_ci(seg_ci)
                if step_phase.distance_nm < used:
                    fuel += step_phase.fuel_kg
                    cruise_time += step_phase.time_min
                    mass = max(self.oew, mass - step_phase.fuel_kg)
                    used -= step_phase.distance_nm
                    cruise_distance += step_phase.distance_nm
                    headwind_sum += headwind * step_phase.distance_nm
                    ci_weighted_sum += seg_ci * step_phase.distance_nm
                    alt_weighted_sum += ((current_alt + seg_alt) / 2.0) * step_phase.distance_nm
                    tas_weighted_sum += step_tas * step_phase.distance_nm
                    mach_weighted_sum += step_mach * step_phase.distance_nm
                else:
                    # Segment mesafesi kadar ölçekli geçiş
                    frac = used / max(step_phase.distance_nm, 1e-6)
                    fuel += step_phase.fuel_kg * frac
                    cruise_time += step_phase.time_min * frac
                    mass = max(self.oew, mass - step_phase.fuel_kg * frac)
                    cruise_distance += used
                    headwind_sum += headwind * used
                    ci_weighted_sum += seg_ci * used
                    alt_weighted_sum += ((current_alt + seg_alt) / 2.0) * used
                    tas_weighted_sum += step_tas * used
                    mach_weighted_sum += step_mach * used
                    used = 0.0
                current_alt = seg_alt

            if used > 0:
                tas = self.tas_for_ci(seg_ci, current_alt)
                mach = self.mach_for_ci(seg_ci)
                gs = max(120.0, tas - headwind)
                dt_min = used / gs * 60.0
                ff = self.fuel_flow_kg_s(mass, tas, current_alt)
                burned = ff * dt_min * 60.0
                fuel += burned
                mass = max(self.oew, mass - burned)
                cruise_distance += used
                cruise_time += dt_min
                headwind_sum += headwind * used
                ci_weighted_sum += seg_ci * used
                alt_weighted_sum += current_alt * used
                tas_weighted_sum += tas * used
                mach_weighted_sum += mach * used
                mass_samples.append(round(mass, 0))

        time_min += cruise_time

        descent = self.descent_profile(
            current_alt, landing_elev_ft, mass,
            headwind_kts=last_hw, cost_index=last_ci,
        )
        fuel += descent.fuel_kg
        time_min += descent.time_min
        mass = max(self.oew, mass - descent.fuel_kg)

        denom = max(cruise_distance, 1e-6)
        avg_headwind = headwind_sum / denom if cruise_distance > 0 else 0.0
        avg_gs = cruise_distance / cruise_time * 60.0 if cruise_time > 0 else self.tas_for_ci(CI_DEFAULT, current_alt)
        avg_ci = ci_weighted_sum / denom if cruise_distance > 0 else float(segments[0].get("cost_index", CI_DEFAULT))
        avg_alt = alt_weighted_sum / denom if cruise_distance > 0 else current_alt
        avg_tas = tas_weighted_sum / denom if tas_weighted_sum > 0 else self.tas_for_ci(avg_ci, avg_alt)
        avg_mach = mach_weighted_sum / denom if mach_weighted_sum > 0 else self.mach_for_ci(avg_ci)

        return {
            "total_distance_nm": round(path_distance, 1),
            "cruise_distance_nm": round(cruise_distance, 1),
            "fuel_kg": round(fuel, 1),
            "time_min": round(time_min, 1),
            "co2_kg": round(fuel_to_co2(fuel), 1),
            "takeoff_mass_kg": round(initial_mass_kg, 0),
            "landing_mass_kg": round(mass, 0),
            "mass_samples_kg": mass_samples,
            "fuel_capacity_kg": round(self.max_fuel_kg, 0),
            "feasible": fuel <= self.max_fuel_kg * 1.02,
            "fuel_margin_kg": round(self.max_fuel_kg - fuel, 0),
            "cruise_altitude_ft": round(avg_alt, 0),
            "initial_altitude_ft": round(max(3500.0, first_alt * alt_scale), 0),
            "final_altitude_ft": round(current_alt, 0),
            "step_changes": step_changes,
            "altitude_profile": altitude_profile,
            "tas_kts": round(avg_tas, 0),
            "mach": round(avg_mach, 3),
            "avg_ground_speed_kts": round(avg_gs, 0),
            "avg_headwind_kts": round(avg_headwind, 0),
            "cost_index": int(round(avg_ci)),
            "phases": {
                "climb": climb.to_dict(),
                "cruise": {
                    "time_min": round(cruise_time, 1),
                    "fuel_kg": round(max(0.0, fuel - climb.fuel_kg - descent.fuel_kg), 1),
                    "distance_nm": round(cruise_distance, 1),
                    "altitude_ft": round(avg_alt, 0),
                },
                "descent": descent.to_dict(),
            },
            "fuel_cost_usd": round(fuel * FUEL_PRICE_USD_PER_KG, 2),
        }

    # ═══════════════════════════════════════════════════════════════
    #  Gerçek iz (track) değerlendirmesi — doğrulama için
    # ═══════════════════════════════════════════════════════════════

    def evaluate_track(
        self,
        track: list,
        cost_index: float = CI_DEFAULT,
        *,
        origin_coord: Optional[tuple[float, float]] = None,
        dest_coord: Optional[tuple[float, float]] = None,
        first_seen: Optional[float] = None,
        last_seen: Optional[float] = None,
        gc_nm: Optional[float] = None,
    ) -> Optional[dict]:
        """
        Gerçek ADS-B izi üzerinden yakıt/süre tahmini.

        track: [[timestamp, lat, lon, baro_altitude_m, heading, on_ground], ...]
        (OpenSky `/tracks/all` irtifayı metre cinsinden verir.)

        İz kendi irtifa ve zaman damgalarıyla değerlendirilir. Okyanus üstü
        ADS-B boşlukları zaman çizelgesinden ATILMAZ: uçak o arada da
        uçuyordu. Böylece toplam süre duvar saatine yakın kalır ve yakıt,
        eksik zaman dilimleri nedeniyle olduğundan az hesaplanmaz.

        Çok uzun bir boşluk, aynı icao24'ün farklı uçuşlarının izde
        birleşmesinden de kaynaklanabilir. Bu yüzden boşluk yalnızca
        fiziksel olarak makul bir yer hızıyla (50–900 kt) doldurulur;
        aksi hâlde iz bütünüyle reddedilir.

        Yakıt akışı için TAS, cost index'e karşılık gelen nominal hızdan
        alınır; gözlenen yer hızı rüzgârı bilinmediği için TAS yerine
        kullanılmaz (aksi halde 550-600 kt jet stream yer hızı, yüksek
        hızlı cruise sanılıp yakıtı şişirir). Yer hızı yalnızca mesafe ve
        süre hesabında kullanılır.
        """
        from utils.geo import haversine_nm

        pts = [
            p for p in track
            if len(p) >= 6 and p[0] is not None
            and p[1] is not None and p[2] is not None and not p[5]
        ]
        pts.sort(key=lambda p: float(p[0]))
        if len(pts) < 2:
            return None

        total_dist = 0.0
        for i in range(1, len(pts)):
            total_dist += haversine_nm(pts[i - 1][1], pts[i - 1][2],
                                       pts[i][1], pts[i][2])

        # OpenSky /tracks/all uzun uçuşlarda (2400 nokta sınırı) başlangıç/bitişi
        # kesebilir. Havalimanı koordinatı ve first_seen/last_seen fiziksel olarak
        # tutarlıysa (150–700 kt, <= %25 rota) kesilen uç bacak aynı OpenAP motoruyla
        # tamamlanır ve şeffaf olarak raporlanır.
        ref_dist = max(float(gc_nm or 0.0), total_dist, 100.0)
        start_gap_bridged_nm = 0.0
        start_gap_bridged_min = 0.0
        end_gap_bridged_nm = 0.0
        end_gap_bridged_min = 0.0

        if origin_coord is not None:
            start_gap = haversine_nm(
                origin_coord[0], origin_coord[1], pts[0][1], pts[0][2]
            )
            if first_seen is not None and start_gap > 25.0:
                dt_start = float(pts[0][0]) - float(first_seen)
                if dt_start > 60.0 and start_gap <= 0.25 * ref_dist:
                    v_start = start_gap / (dt_start / 3600.0)
                    if 150.0 <= v_start <= 700.0:
                        pts.insert(0, [
                            float(first_seen),
                            float(origin_coord[0]),
                            float(origin_coord[1]),
                            pts[0][3] if pts[0][3] is not None else 3000.0,
                            pts[0][4] if pts[0][4] is not None else 0.0,
                            False,
                        ])
                        start_gap_bridged_nm = round(start_gap, 1)
                        start_gap_bridged_min = round(dt_start / 60.0, 1)

        if dest_coord is not None:
            end_gap = haversine_nm(
                pts[-1][1], pts[-1][2], dest_coord[0], dest_coord[1]
            )
            if last_seen is not None and end_gap > 25.0:
                dt_end = float(last_seen) - float(pts[-1][0])
                if dt_end > 60.0 and end_gap <= 0.25 * ref_dist:
                    v_end = end_gap / (dt_end / 3600.0)
                    if 150.0 <= v_end <= 700.0:
                        pts.append([
                            float(last_seen),
                            float(dest_coord[0]),
                            float(dest_coord[1]),
                            pts[-1][3] if pts[-1][3] is not None else 3000.0,
                            pts[-1][4] if pts[-1][4] is not None else 0.0,
                            False,
                        ])
                        end_gap_bridged_nm = round(end_gap, 1)
                        end_gap_bridged_min = round(dt_end / 60.0, 1)

        if start_gap_bridged_nm > 0.0 or end_gap_bridged_nm > 0.0:
            total_dist = 0.0
            for i in range(1, len(pts)):
                total_dist += haversine_nm(pts[i - 1][1], pts[i - 1][2],
                                           pts[i][1], pts[i][2])

        unbridged_start_gap_nm = (
            round(haversine_nm(origin_coord[0], origin_coord[1], pts[0][1], pts[0][2]), 1)
            if origin_coord is not None
            else None
        )
        unbridged_end_gap_nm = (
            round(haversine_nm(pts[-1][1], pts[-1][2], dest_coord[0], dest_coord[1]), 1)
            if dest_coord is not None
            else None
        )
        flight_duration_min = (
            round((float(last_seen) - float(first_seen)) / 60.0, 1)
            if (first_seen is not None and last_seen is not None and float(last_seen) > float(first_seen))
            else None
        )

        mass = self.initial_mass(max(total_dist, 100))
        fuel = 0.0
        elapsed_s = 0.0
        cruise_samples = 0
        alt_sum = 0.0
        gap_count = 0
        max_gap_s = 0.0

        for i in range(1, len(pts)):
            p0, p1 = pts[i - 1], pts[i]
            dt_s = float(p1[0]) - float(p0[0])
            if dt_s <= 0:
                # Negatif/zıplayan zaman damgası.
                continue

            dist = haversine_nm(p0[1], p0[2], p1[1], p1[2])
            speed_kt = dist / (dt_s / 3600.0) if dt_s else 0.0
            if dt_s > 3 * 3600:
                # Okyanus boşluğu gerçek olabilir; ama farklı uçuşların
                # birleşmesi de olabilir. Fiziksel olmayan sıçramayı reddet.
                if speed_kt < 50 or speed_kt > 900:
                    return None
            if dt_s > 900:
                gap_count += 1
                max_gap_s = max(max_gap_s, dt_s)

            alt_m = p1[3] if p1[3] is not None else p0[3]
            alt_ft = max(1000.0, float(alt_m or 9000.0) * 3.28084)
            tas = self.tas_for_ci(cost_index, alt_ft)
            ff = self.fuel_flow_kg_s(mass, tas, alt_ft)
            burned = ff * dt_s
            fuel += burned
            mass -= burned
            elapsed_s += dt_s
            if alt_ft > 25000:
                cruise_samples += 1
                alt_sum += alt_ft

        if elapsed_s <= 0:
            return None

        # Harita çizimi için en fazla ~120 noktaya seyreltilmiş gerçek ADS-B izi
        stride = max(1, len(pts) // 120)
        sampled_pts = pts[::stride]
        if sampled_pts[-1] is not pts[-1]:
            sampled_pts.append(pts[-1])
        track_waypoints = [
            {"latitude": round(float(p[1]), 4), "longitude": round(float(p[2]), 4)}
            for p in sampled_pts
        ]

        return {
            "track_points": len(pts),
            "track_waypoints": track_waypoints,
            "distance_nm": round(total_dist, 1),
            "fuel_kg": round(fuel, 1),
            "time_min": round(elapsed_s / 60.0, 1),
            "co2_kg": round(fuel_to_co2(fuel), 1),
            "avg_altitude_ft": round(alt_sum / cruise_samples, 0) if cruise_samples else None,
            "landing_mass_kg": round(mass, 0),
            "cost_index": int(cost_index),
            "source": "adsb_track_model",
            "avg_ground_speed_kts": round(
                total_dist / (elapsed_s / 3600.0), 0
            ) if elapsed_s else None,
            "gap_count": gap_count,
            "max_gap_min": round(max_gap_s / 60.0, 0),
            "start_gap_bridged_nm": start_gap_bridged_nm,
            "start_gap_bridged_min": start_gap_bridged_min,
            "end_gap_bridged_nm": end_gap_bridged_nm,
            "end_gap_bridged_min": end_gap_bridged_min,
            "unbridged_start_gap_nm": unbridged_start_gap_nm,
            "unbridged_end_gap_nm": unbridged_end_gap_nm,
            "flight_duration_min": flight_duration_min,
        }

# ─── Cache'li erişim ────────────────────────────────────────────────

@lru_cache(maxsize=16)
def get_performance(aircraft_type: str = "B738") -> AircraftPerformance:
    """Uçak tipine göre performans nesnesi (cache'li)."""
    return AircraftPerformance(aircraft_type)


METHOD_NOTES = {
    "base_fuel_model": (
        "OpenAP 2.4 FuelFlow.enroute — ICAO emisyon veritabanı yakıt modeli, "
        "Gur vd. (2010) dalga sürüklemesi dahil."
    ),
    "cost_index": (
        "CI 0→200, içbükey FMS eğrisiyle LRC (nominal Mach − 0.022) ile HSC "
        "(nominal + 0.045, Mmo − 0.005 sınırı) arasına eşlenir; CI 30–40 "
        "doğrudan standart havayolu seyir Mach'ına (nominal_mach) oturur."
    ),
    "speed_fuel_coupling": (
        f"OpenAP 2.4 enroute modeli doğru havacılık birimlerinde (kt, ft, kg) "
        f"çalıştırılır; yüksek irtifa ve kütle azalmasına bağlı step-climb fiziği "
        f"doğrudan aerodinamikten gelir. Transonik seyir hız-yakıt eğrisi "
        f"(TAS/nominal TAS)^{SPEED_FUEL_EXPONENT} × (1 + {TRANSONIC_WAVE_DRAG_AT_MMO}·max(0, (M−M_dd)/(M_mo−M_dd))²) "
        "ile her uçağın kendi drag-divergence Mach (M_dd) eşiği üstünde kuadratik dalga sürüklemesi uygular."
    ),
    "mass": (
        "Kalkış kütlesi OpenAP mass.from_range ile rotadan türetilir; yakıt "
        "yanarken kütle ve dolayısıyla yakıt akışı azalır (adım integrasyonu)."
    ),
    "vertical_profile": (
        "Tırmanma/alçalma ve uçuş ortası step-climb geçişleri 2000 ft adımlarla "
        "OpenAP enroute ile entegre edilir; rüzgâr (headwind) ve Cost Index "
        "tüm fazlara tutarlı şekilde yansır."
    ),
    "altitude_layers": (
        "FL300/340/390 (ve kısa rotalarda 180/240) rüzgârları ayrı ayrı "
        "değerlendirilir; en düşük kompozit maliyetli katman seçilir."
    ),
    "co2": "1 kg Jet A-1 = 3.16 kg CO₂ (ICAO yakıt çevrim faktörü).",
    "fuel_price": f"{FUEL_PRICE_USD_PER_KG} USD/kg Jet A-1 (küresel ortalama).",
    "time_cost_scaling": (
        "Doğrudan süre maliyeti Eurocontrol Standard Inputs ölçeğiyle uçak "
        "MTOW'una göre ayarlanır (B738 = $25/dk, geniş gövde = $70–93/dk); "
        "Statik 2B Fizik ve 4B RL aynı birim fiyatı kullanır."
    ),
    "weight_ceiling": (
        "Boeing/Airbus FCOM ağırlık-irtifa zarfı: ağır kalkışta (w_ratio > 0.76 "
        "FL300, > 0.58 FL340) yüksek FL kısıtlıdır; yakıt yandıkça FL390 açılır "
        "(hem 2B Fizik hem 4B RL aynı zarfa tabidir)."
    ),
}
