"""
SkyOptimizer AI — Yapılandırma Modülü
Proje kök dizinindeki credentials.json ve openweatherapi.txt dosyalarından
API anahtarlarını okur.
"""

import json
import os
from pathlib import Path

# Proje kök dizini (backend/ klasörünün bir üstü)
PROJECT_ROOT = Path(__file__).parent.parent

# ─── OpenSky Network Credentials ────────────────────────────────────
# Hem README'deki (opensky_client_id) hem OpenSky panelinden kopyalanan
# (clientId) anahtar adları desteklenir.
_credentials_path = PROJECT_ROOT / "credentials.json"
if _credentials_path.exists():
    with open(_credentials_path, "r") as f:
        _creds = json.load(f)
    OPENSKY_CLIENT_ID = (
        _creds.get("clientId")
        or _creds.get("opensky_client_id")
        or _creds.get("client_id")
        or ""
    )
    OPENSKY_CLIENT_SECRET = (
        _creds.get("clientSecret")
        or _creds.get("opensky_client_secret")
        or _creds.get("client_secret")
        or ""
    )
else:
    OPENSKY_CLIENT_ID = os.getenv("OPENSKY_CLIENT_ID", "")
    OPENSKY_CLIENT_SECRET = os.getenv("OPENSKY_CLIENT_SECRET", "")

if not OPENSKY_CLIENT_ID:
    print(
        "[UYARI] OpenSky kimlik bilgisi bulunamadı — canlı ADS-B trafiği "
        "devre dışı. credentials.json içine clientId/clientSecret ekleyin."
    )

# ─── OpenWeatherMap API Key ─────────────────────────────────────────
_owm_path = PROJECT_ROOT / "openweatherapi.txt"
if _owm_path.exists():
    with open(_owm_path, "r") as f:
        OPENWEATHER_API_KEY = f.read().strip()
else:
    OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY", "")

# ─── Open-Meteo (ücretsiz / ticari API) ─────────────────────────────
# Ücretsiz uç nokta günlük 10.000 istekle sınırlıdır. Ticari abonelik
# varsa OPEN_METEO_API_KEY verilir; istemci otomatik olarak customer-api
# uç noktasına geçer. OPEN_METEO_BASE_URL ile self-host edilen sunucu da
# gösterilebilir.
_openmeteo_key_path = PROJECT_ROOT / "openmeteoapi.txt"
if _openmeteo_key_path.exists():
    OPEN_METEO_API_KEY = _openmeteo_key_path.read_text().strip()
else:
    OPEN_METEO_API_KEY = os.getenv("OPEN_METEO_API_KEY", "").strip()
OPEN_METEO_BASE_URL = os.getenv("OPEN_METEO_BASE_URL", "").strip() or (
    "https://customer-api.open-meteo.com/v1/forecast"
    if OPEN_METEO_API_KEY
    else "https://api.open-meteo.com/v1/forecast"
)

# ─── API Endpoints ──────────────────────────────────────────────────
OPENSKY_BASE_URL = "https://opensky-network.org/api"
OPENSKY_TOKEN_URL = (
    "https://auth.opensky-network.org/auth/realms/opensky-network/"
    "protocol/openid-connect/token"
)
AVIATION_WEATHER_BASE_URL = "https://aviationweather.gov/api/data"
OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"
NOAA_GFS_BASE_URL = "https://nomads.ncep.noaa.gov"

# ─── Rate Limiting & Cache ──────────────────────────────────────────
OPENSKY_DAILY_LIMIT = 4000           # Günlük maksimum istek sayısı
OPENSKY_MIN_INTERVAL_SEC = 5         # İstekler arası minimum süre (saniye)
OPENSKY_CACHE_TTL = 900              # 15 dakika (saniye)
WEATHER_CACHE_TTL = 300              # 5 dakika
WIND_CACHE_TTL = 21600               # 6 saat (GFS güncelleme periyodu)
AIRPORT_CACHE_TTL = 86400            # 24 saat

# ─── Varsayılan Uçak Performans Parametreleri ───────────────────────
DEFAULT_AIRCRAFT = "B738"            # Boeing 737-800
DEFAULT_CRUISE_ALTITUDE_FT = 35000   # Cruise irtifası (feet)
DEFAULT_CRUISE_SPEED_KTS = 460       # Cruise hızı (knots TAS)
DEFAULT_MASS_KG = 65000              # Ortalama uçuş kütlesi

# ─── Varsayılan Harita Görünümü ─────────────────────────────────────
DEFAULT_MAP_VIEW = {
    "center_lat": 30.0,
    "center_lon": 0.0,
    "zoom": 3,
}

# ─── Türkiye Hava Sahası Sınırları (trafik verisi için) ─────────────
TURKEY_BBOX = {
    "lamin": 35.8,   # Güney sınır (enlem)
    "lamax": 42.2,   # Kuzey sınır
    "lomin": 25.5,   # Batı sınır (boylam)
    "lomax": 44.8,   # Doğu sınır
}

# ─── Global Hub Havalimanları ───────────────────────────────────────
GLOBAL_HUB_AIRPORTS = [
    # Türkiye
    "LTFM", "LTAI", "LTAC", "LTBJ",
    # Avrupa
    "EGLL", "LFPG", "EDDF", "EHAM", "LEMD", "LIRF",
    # Kuzey Amerika
    "KJFK", "KLAX", "KORD", "KATL", "KDFW",
    # Asya
    "OMDB", "VHHH", "RJTT", "RKSI", "WSSS",
    # Diğer
    "YSSY", "FAOR", "SBGR",
]

# ─── CORS ────────────────────────────────────────────────────────────
CORS_ORIGINS = [
    "http://localhost:5173",    # Vite dev server
    "http://127.0.0.1:5173",
    "http://localhost:5174",    # Alternatif Vite portu
    "http://127.0.0.1:5174",
    "http://localhost:3000",    # Alternatif
]
