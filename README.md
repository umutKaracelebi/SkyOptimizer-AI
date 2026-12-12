# ✈️ SkyOptimizer AI

**Gerçek ADS-B verisiyle kalibre edilen, ML kontrollü uçuş rota optimizasyonu**

> **İnoTürk** ekibi tarafından Deneyap Takımlaşma Projesi kapsamında geliştirilmiştir.
>
> Sabit hava koridorlarının yarattığı zaman ve yakıt kaybını azaltmak için
> OpenSky ADS-B, OpenAP fizik motoru, GFS üst seviye rüzgârları ve gerçek
> uçuşlardan öğrenilen bir süre kalibrasyon modelini birlikte kullanır.

---

## 🌟 Öne Çıkanlar

| Özellik | Açıklama |
|---------|----------|
| 🧠 **ML kontrollü rota seçimi** | Her irtifada birden çok fizik adayı üretilir; ADS-B kalibrasyonlu maliyetle aralarından seçim yapılır. ML rota kararının *içindedir*, sonradan çarpan değildir. |
| ✈️ **ML vs Gerçek Uçuş** | Son 48 saatteki gerçek ADS-B uçuşuyla ML tahmini yan yana: süre, yakıt, CO₂, hata yüzdesi, güven aralığı ve dürüst kazanç/kayıp notu. |
| ⚙️ **ML vs Statik Fizik** | Aynı uçak/rota/rüzgâr için salt OpenAP fiziği ile ML kalibrasyonlu sonuç; ayrı panel, ayrı tablo, karışmayan değerler. |
| 💰 **Eski tasarruf ekranı korundu** | Standart → optimize için yakıt, süre, CO₂ ve maliyet tasarrufu; her iki panelde de aynı görsel dil. |
| 📡 **Gerçek ADS-B kalibrasyonu** | 18 özellikli PyTorch MLP, fizik süre hatasını düzeltir: test MAPE %12,79 → **%4,41**; fizik baseline'a göre **%65,5 iyileşme**. |
| 🌬️ **3B rüzgâr + irtifa taraması** | FL240/300/340/390 (uçak menziline göre) ayrı ayrı optimize edilir; GFS tahmin saati kullanılır. |
| 🛫 **ADS-B canlı takip** | OpenSky canlı trafiği, uçak sınıfına göre SVG ikonlar ve tıklanınca açılan uçuş detay paneli. |
| 🗺️ **İnteraktif harita** | Leaflet dark tema, standart/optimize rota, hava sahası katmanı, 150 NM koridor filtresi. |
| 🧪 **Bilimsel dürüstlük** | Gerçek uçuş farklı tipteyse ayrı blok; ML fizikten kötüyse gizlenmez; ölçülmeyen yakıt "ölçüldü" diye sunulmaz. |

---

## 🏗️ Mimari

    İstemci (React + TypeScript + Vite + Tailwind + Leaflet)
      │
      ▼
    FastAPI
      ├─ /api/optimize ──► route_planner ──► aday rota havuzu
      │                                      ├─ A* (kullanıcı / yakıt / süre)
      │                                      ├─ OpenAP fizik profili
      │                                      └─ ADS-B kalibrasyonu → ML seçim
      ├─ /api/validate ──► OpenSky ADS-B izi + gerçek tip + yeniden plan
      ├─ /api/model-card ─► kalibrasyon kanıtı, veri künyesi, sınırlar
      └─ /api/benchmark ──► 10 rotalı tekrarlanabilir fizik benchmark'ı

    Optimizasyon katmanı
      ├─ graph_builder  : great-circle koridoru, spatial-hash NetworkX grafı
      ├─ astar          : aday üretimi, A*, ML kontrollü seçim, güvenlik ağı
      ├─ performance    : OpenAP, cost index, tırmanma/seyir/alçalma, azalan kütle
      └─ flight_calibration : CalibrationNet, OOD guard, rota bazlı faktör

    ML katmanı
      ├─ collect_real_flights : OpenSky + hexdb.io + GFS veri toplama
      ├─ train_calibration    : rota grubu ayrımı, Gaussian NLL
      └─ legacy_surrogate     : eski sentetik model (runtime dışı, arşiv)

Ayrıntılı bilimsel ve teknik notlar: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

---

## 🚀 Kurulum

### Gereksinimler

- **Python** 3.10+
- **Node.js** 18+
- **NVIDIA GPU** (opsiyonel; yalnızca model eğitimi için)

### 1. Repo'yu klonlayın

    git clone https://github.com/<user>/deneyap-takimlasma-proje.git
    cd deneyap-takimlasma-proje

### 2. Backend

    cd backend
    python -m venv venv
    .\venv\Scripts\activate    # Windows
    # source venv/bin/activate  # macOS/Linux
    pip install -r requirements.txt
    pip install -r requirements-ml.txt

CUDA'lı eğitim için:

    pip install torch --index-url https://download.pytorch.org/whl/cu128

Fizik motoru torch olmadan da çalışır; torch yoksa ML kalibrasyonu devre dışı
kalır ve sistem salt fizikle devam eder.

### 3. API anahtarları

Proje kökünde:

**`credentials.json`**

    {
      "clientId": "YOUR_OPENSKY_CLIENT_ID",
      "clientSecret": "YOUR_OPENSKY_CLIENT_SECRET"
    }

**`openweatherapi.txt`**

    YOUR_OPENWEATHERMAP_API_KEY

Open-Meteo anahtarsızdır. Ticari kota için `openmeteoapi.txt` veya
`OPEN_METEO_API_KEY` kullanılabilir; istemci otomatik olarak ticari uç
noktaya geçer. Kendi sunucunuz için `OPEN_METEO_BASE_URL` ayarlayın.

### 4. Kalibrasyon modeli (opsiyonel)

    cd backend

    # Gerçek ADS-B uçuşlarını topla (son 2 gün, en fazla 5.000 uçuş)
    .\venv\Scripts\python ml\collect_real_flights.py --days 2 --max-flights 5000

    # 18 özellikli süre kalibrasyonunu eğit
    .\venv\Scripts\python ml\train_calibration.py --epochs 400

    # Tekrarlanabilir 10 rotalı benchmark + ±%20 duyarlılık
    .\venv\Scripts\python ml\benchmark_optimizer.py

Eğitim çıktıları `ml/calibration_model.pt` ve
`ml/calibration_metrics.json`; `/api/model-card` bu kanıtı döndürür.

> Eski sentetik surrogate **eğitilmez ve kullanılmaz**. Yalnızca
> `backend/ml/legacy_surrogate/` altında tarihsel model dosyaları saklanır.

### 5. Frontend

    cd frontend
    npm install

### 6. Çalıştırma

    # Terminal 1 — backend
    cd backend
    .\venv\Scripts\python -m uvicorn main:app --host 127.0.0.1 --port 8000

    # Terminal 2 — frontend
    cd frontend
    npm run dev

Tarayıcıda `http://127.0.0.1:5173` adresine gidin. Başka bir proje 5173'ü
kullanıyorsa Vite'ın gösterdiği portu kullanın.

---

## 📡 API Uç Noktaları

| Method | Endpoint | Açıklama |
|--------|----------|----------|
| `GET` | `/health` | Sağlık, sürüm, havalimanı/hava sahası sayısı |
| `GET` | `/api/status` | API limitleri ve cache istatistikleri |
| `GET` | `/api/config` | Cost index aralığı, uçak tipleri, varsayılanlar |
| `GET` | `/api/model-card` | Kalibrasyon metrikleri, veri kaynakları, sınırlar |
| `GET` | `/api/benchmark` | Sabit rota benchmark'ı ve duyarlılık analizi |
| `GET` | `/api/airports/search?q=istanbul` | Havalimanı arama |
| `GET` | `/api/airports/{icao}` | Havalimanı detayı |
| `GET` | `/api/airports/turkey/all` | Türkiye havalimanları |
| `GET` | `/api/weather/{icao}` | METAR + TAF |
| `GET` | `/api/winds?lat=39&lon=35&level_mb=250` | Üst seviye rüzgâr |
| `GET` | `/api/airspaces` | Kısıtlı/yasak hava sahaları |
| `GET` | `/api/flights/live` | Canlı ADS-B (bbox, enrich) |
| `GET` | `/api/flights/track/{icao24}` | Son ADS-B izi |
| `GET` | `/api/flights/recent?airport=EGLL&hours=48` | Son iniş/kalkışlar (kimlikli 48, anonim 12 saat) |
| `GET` | `/api/flights/find?origin=LTFM&destination=EGLL` | Rotayı son uçan gerçek uçuş |
| `GET` | `/api/aircraft/{icao24}?callsign=THY1` | hexdb.io kimliği |
| `GET` | `/api/traffic` | Türkiye trafik özeti |
| `POST` | `/api/optimize` | ML kontrollü optimum rota |
| `POST` | `/api/validate` | Gerçek uçuşu aynı fizikle değerlendir |
| `POST` | `/api/compare` | Standart vs optimize rota |
| `GET` | `/api/stats/savings?limit=12` | SQLite birikimli tasarruf |
| `POST` | `/api/stats/savings` | Sonucu birikime kaydet |

---

## 🧠 ML Kontrollü Rota Seçimi

Eski yaklaşım: önce fizik rotası seçilir, sonra süre bir ML çarpanıyla düzeltilir.
Yeni yaklaşım: **ML, aday rotalar arasındaki seçimin içindedir.**

### 1. Aday havuzu

Her irtifa katmanında (FL240/300/340/390) aynı graf ve aynı rüzgârla üç arama
yapılır:

| Aday | Ağırlık | Rol |
|---|---|---|
| `user` | kullanıcı: yakıt %40, süre %35, CO₂ %25 | kullanıcı tercihi |
| `fuel_first` | yakıt %78, süre %17, CO₂ %5 | yakıt odaklı uç |
| `time_first` | süre %78, yakıt %17, CO₂ %5 | süre odaklı uç |
| `shortest` | yalnızca mesafe | standart baseline |

Aynı düğüm dizisi tekilleştirilir. Rüzgârsız/kısa rotalarda adaylar çakışabilir;
bu yüzden `candidate_count` 4–12 arasında değişir ve bu sayı gizlenmez.

### 2. Fizik + kalibrasyon

Her aday için OpenAP profili üretilir. `calibrate_profile` o adaya özel
süre faktörü ve log-σ üretir. Kalibre süre, yakıt ve CO₂ kullanıcı ağırlıklarıyla
USD maliyetine çevrilir. ML varsa **kalibre maliyet**, yoksa **fizik maliyeti**
kullanılır.

    score = w_yakıt * yakıt_USD + w_süre * süre_USD + w_CO2 * CO2_USD
    seçilen = argmin score

### 3. Güvenlik ağı

- Standart rota her zaman en kısa **salt fizik** rotadır.
- Optimize rota, aynı bazda standart rotadan daha pahalıysa geri alınır
  (`optimization_reverted: true`).
- ML varsa güvenlik ağı kalibre-kalibre karşılaştırma yapar; fizik ile kalibre
  değer karıştırılmaz.
- `route_selection`; aday sayısını, seçilen adayı, seçilen katmanı,
  ML faktörünü, fizik-only seçimini ve rota değişip değişmediğini döndürür.

### 4. Neden bu daha doğru?

- Rota geometrisi hâlâ OpenAP fiziğiyle üretilir; ML uçak performansı uydurmaz.
- Seçim, gerçek ADS-B sürelerinden öğrenilen sistematik gecikmeyi hesaba katar.
- Kullanıcı ağırlıkları korunur; ML yalnızca adayların gerçek süre beklentisini
  düzeltir.
- Fizik-only seçim de raporlanır; "ML rotayı değiştirdi mi?" sorusu yanıtsız kalmaz.
- Negatif sonuç gizlenmez: bazı uçuşlarda fizik daha yakın çıkabilir.

---

## 📊 Kalibrasyon Modeli ve Kanıt

- **Hedef**: `log(gerçek_süre / fizik_süresi)`
- **Özellikler (18)**: log mesafe, uçak sınıfı, OEW/MTOW, nominal Mach, cruise
  irtifası, rüzgâr, headwind/crosswind, rota orta noktası, bearing, kalkış saati/ayı.
- **Ayrım**: rota grubu bazlı %80/%20; aynı rota eğitim ve testte bulunmaz.
- **Mimari**: 18 → 128 → 128 → 64 → 2; Gaussian NLL (μ, log σ).
- **Veri**: 4.598 uçuş / 2.112 rota (OpenSky + hexdb.io + GFS).
- **Uygulanabilirlik**: 85–5.466 nm, 10.000–39.000 ft; dışında
  `out_of_distribution` ve fizik sonucu.

| Yöntem | Test MAPE |
|---|---:|
| OpenAP fizik | %12.79 |
| Tek global faktör | %9.14 |
| **ADS-B ML kalibrasyonu** | **%4.41** |
| Fizik baseline'a göre iyileşme | **%65.5** |
| %80 aralık kapsaması | %77.9 |
| %90 aralık kapsaması | %87.7 |

> Yakıt ve CO₂ ADS-B tarafından ölçülmez. Kalibre süre faktörü yakıt/CO₂'ye
> oransal uygulanır; bu bir **model varsayımıdır**, ölçüm değildir.

Çıktılar: `backend/ml/calibration_metrics.json`,
`calibration_model.pt`, `calibration_test_predictions.csv`.
`GET /api/model-card` bu kanıtı ve sınırları döndürür.

---

## ✅ İki Ayrı Karşılaştırma Paneli

`POST /api/validate` son 48 saatte aynı rotayı uçmuş bir uçuşu bulur
(OpenSky iniş listesi + ADS-B izi), uçağın tipini hexdb.io'dan alır ve gerçek izi
aynı fizik motoruyla değerlendirir. Rota, gerçek uçağın tipiyle ve aynı kalkış
saati rüzgârıyla yeniden planlanır.

### Üst panel — ML vs GERÇEK UÇUŞ

- ML tahmini: süre, yakıt, CO₂
- Gerçek ADS-B: süre, yakıt, CO₂, çağrı işareti, tip, operatör, tescil
- ML süre/yakıt/CO₂ hatası ve %80 güven aralığı
- "ML TASARRUFU · STANDART → OPTİMİZE" eski tasarruf bloğu (yakıt/süre/CO₂/maliyet)
- Fizik değerleri bu tabloya **girmez**; kıyas yalnızca ML ↔ ADS-B arasındadır.
- Uçak tipi uyuşmazlığında açık uyarı: "Gerçek uçuş A20N; seçilen A321 değil.
  Bu blok gerçek tipin performansıyla yeniden planlandı."

### Alt panel — ML vs STATİK FİZİK

- Aynı uçak, aynı rota, aynı rüzgâr
- Fizik vs ML mutlak değerleri (yakıt, süre, CO₂, maliyet) ve fark
- Aynı görsel dilde ML tasarrufu
- Fizik vs ML tasarruf karşılaştırması
- `route_selection` özeti: aday sayısı, seçilen aday/katman, seçim bazı
  (`ml_calibrated` / `physics_cost` / `standard_fallback`), ML rotayı
  değiştirdi mi ve güvenlik ağı devreye girdi mi?
- Test MAPE, iyileşme ve faktör kartları

**Kural**: Gerçek uçuş değerleri fizik/ML tablosuna karıştırılmaz. İki panel
bilinçli olarak ayrıdır. ML bir uçuşta fizikten kötü çıkarsa bu gizlenmez;
`optimized_is_better: false` ve gerekçe gösterilir.

> İz tabanlı yakıt tahmini, rüzgâr bilinmediği için TAS'ı cost index nominal
> hızından alır ve yaklaşık **±%5** belirsizlik taşır. 3 saatten uzun okyanus
> boşlukları makul yer hızıyla doldurulur; imkânsız sıçramalar izi reddeder.
> Eksik ADS-B kapsaması, kopuk zaman damgası veya fiziksel tutarsızlıkta
> `reliable: false` döner ve arayüz ML hatası/tasarrufu **göstermez**;
> yalnızca ham iz süresi, mesafesi ve gerekçe görünür.

---

## 🧪 Testler

    # Backend — 75 test
    cd backend
    .\venv\Scripts\python.exe -m pytest -q

    # Frontend
    cd frontend
    npm run build
    npx playwright install chromium
    npm run test:e2e

Playwright testleri API'yi fixture'larla mock'lar; ağ/kota gerekmez. Test sunucusu
**5180** portunda çalışır, böylece 5173'teki başka projelerle çakışmaz.
Kapsam: sonuç panelleri, iki ML paneli, uçak ikonları/detay paneli, paylaşım/JSON
ve güvenilmez iz senaryosu.

---

## 📂 Proje Yapısı

    deneyap-takimlasma-proje/
    ├── ARCHITECTURE.md             # Bilimsel mimari + sonraki AI notları
    ├── README.md
    ├── backend/
    │   ├── main.py                 # FastAPI (v0.5.1)
    │   ├── config.py
    │   ├── services/
    │   │   ├── route_planner.py    # Ortak optimizasyon hattı
    │   │   ├── validation_service.py
    │   │   ├── adsb_service.py
    │   │   ├── wind_service.py
    │   │   ├── model_card_service.py
    │   │   └── stats_store.py
    │   ├── optimization/
    │   │   ├── astar.py            # Aday havuzu + ML kontrollü seçim
    │   │   ├── flight_calibration.py
    │   │   ├── performance.py
    │   │   ├── graph_builder.py
    │   │   └── cost_model.py
    │   ├── ml/
    │   │   ├── collect_real_flights.py
    │   │   ├── train_calibration.py
    │   │   ├── benchmark_optimizer.py
    │   │   ├── calibration_model.pt
    │   │   ├── real_flights.csv
    │   │   ├── LEGACY.md           # Hangi model ne, sınırlar
    │   │   └── legacy_surrogate/   # Runtime dışı eski model
    │   └── tests/                  # 75 test
    └── frontend/
        ├── src/components/ui/ComparisonPanel.tsx
        ├── src/pages/AboutPage.tsx
        ├── e2e/optimizer.spec.ts
        └── playwright.config.ts

---

## ⚠️ Sınırlar

- ADS-B yakıt/CO₂ ölçmez; bu değerler fizik + kalibre süre faktörüyle modellenir.
- Kalibrasyon verisi iki günlük OpenSky penceresinden gelir; mevsim/uçuş profili
  kapsaması sınırlıdır.
- Gerçek ATC yönlendirmesi, holding, farklı cruise seviyesi ve iniş manevraları
  modelin dışındadır.
- Bilinmeyen uçak tipleri en yakın gövde ailesiyle temsil edilir; bu durum
  `performance_proxy` ile işaretlenir.
- OpenSky anonim erişimi 12 saat, kimlikli erişimi 48 saat ile sınırlıdır.
- Model eğitim aralığı dışında ML uygulanmaz; sistem fizikle devam eder.
- Negatif ML sonuçları raporlanır; her uçuşta ML'in kazanacağı iddia
  edilmez. Tek bir uçuşta %10'a varan sapma görülebilir; panel ML hatasını
  ve güven aralığını olduğu gibi gösterir.

---

## 🛠️ Teknolojiler

| Katman | Teknoloji |
|--------|-----------|
| Frontend | React 18, TypeScript, Vite, Tailwind CSS, Leaflet, D3.js, Lucide |
| Backend | FastAPI, Python 3.10+, NetworkX, httpx, SQLite |
| Fizik | OpenAP (drag polar, motor, cost index, fazlar, azalan kütle) |
| ML | PyTorch, Gaussian NLL, scikit-learn (GroupShuffleSplit) |
| Veri | OpenSky Network, AviationWeather.gov, Open-Meteo GFS, OpenWeatherMap, OurAirports, hexdb.io |
| Test / CI | pytest, Playwright, GitHub Actions |

---

## 📋 Proje Bilgisi

| | |
|---|---|
| **Geliştirici Takım** | **İnoTürk** |
| **Program** | Deneyap Takımlaşma Projesi 2026 |
| **Lisans** | MIT |

---

*SkyOptimizer AI — Daha akıllı rotalar, daha az yakıt, daha temiz gökyüzü.* ✈️🌍
