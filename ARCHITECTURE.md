# SkyOptimizer AI — Mimari ve Bilimsel Notlar

Bu belge, projenin **güncel** rota seçimi mimarisini ve ML'in bu mimarideki
rolünü açıklar. Eski sentetik "surrogate" modeli artık çalışma zamanında
kullanılmamaktadır; yalnızca tarihsel model dosyaları
`backend/ml/legacy_surrogate/` altında saklanır.

## 1. Kuzey Yıldızı

Sistem üç şeyi birbirine karıştırmadan göstermek zorundadır:

1. **Gerçek uçuş** — OpenSky ADS-B izinden türetilen süre, mesafe, yakıt ve CO₂.
2. **Statik fizik** — OpenAP + GFS rüzgârı + A* ile hesaplanan baseline.
3. **ML** — gerçek ADS-B sürelerinden öğrenilen kalibrasyon ve bu kalibrasyonu
   kullanan aday rota seçimi.

ML'in görevi yeni bir fizik motoru uydurmak değildir. Görevi:

- fizik süresinin gerçek dünyadaki sistematik sapmasını düzeltmek,
- rota adayları arasında **gerçek süre beklentisine göre** seçim yapmak,
- belirsizliği ve uygulanamazlığı dürüstçe raporlamak.

## 2. Çalışma Zamanı Akışı

    İstemci
      │  POST /api/optimize
      ▼
    route_planner.plan_route
      │
      ├─ 1. Havalimanı + uçak performansı + kalkış zamanı
      ├─ 2. Open-Meteo GFS üst rüzgârları (400/300/250/200 hPa)
      ├─ 3. Aday rota havuzu (aşağıda)
      │      ├─ her irtifa katmanı için A* adayları
      │      ├─ her aday için OpenAP fizik profili
      │      └─ her aday için ADS-B kalibrasyonu
      ├─ 4. Kalibre edilmiş maliyetle nihai rota seçimi
      ├─ 5. Standart rota (salt fizik, en kısa) baseline'ı
      └─ 6. savings + route_selection + real_world_calibration

    POST /api/validate
      │
      ├─ OpenSky son uçuşu bulur (en fazla 48 saat; anonimde 12 saat)
      ├─ ADS-B izini aynı fizik motoruyla yeniden değerlendirir
      ├─ gerçek uçağın tipiyle rotayı yeniden planlar
      ├─ gerçek tip için ayrı ML kalibrasyonu üretir
      └─ gerçek / fizik / ML değerlerini ayrı bloklarda döndürür

## 3. ML Kontrollü Aday Rota Seçimi

### 3.1 Aday üretimi

Aynı graf, aynı rüzgâr ve aynı OpenAP motoru kullanılır. Her irtifa katmanında
(FL240/FL300/FL340/FL390, uçak menziline göre) şu adaylar üretilir:

| Aday | Amaç fonksiyonu | Rol |
|---|---|---|
| `shortest` | yalnızca `distance_nm` | standart baseline; ML ile değiştirilmez |
| `user` | kullanıcı ağırlıkları (varsayılan 40/35/25) | kullanıcı tercihi |
| `fuel_first` | yakıt ~%78, süre ~%17, CO₂ ~%5 | yakıt odaklı uç |
| `time_first` | süre ~%78, yakıt ~%17, CO₂ ~%5 | süre odaklı uç |

Aynı normalize ağırlık birden fazla kez aranmaz. Aynı düğüm dizisi dönerse
tekilleştirilir. Bu yüzden `candidate_count` 4 ile 12 arasında değişebilir;
rüzgârsız kısa rotalarda adaylar çakışabilir.

### 3.2 Aday puanlama

Her aday için:

1. `_profile_for_path` OpenAP fizik profilini üretir (yakıt, süre, CO₂).
2. `calibrate_profile` ADS-B modelinden o adaya özel süre faktörü ve
   belirsizlik üretir.
3. Kalibre edilmiş süre, yakıt ve CO₂ kullanıcı ağırlıklarıyla mutlak USD
   maliyetine çevrilir.
4. ML varsa **kalibre maliyet**, yoksa **fizik maliyeti** kullanılır.

Seçim:

    score(candidate) = w_fuel * fuel_usd
                     + w_time * time_usd
                     + w_co2  * co2_usd

    seçilen = argmin score(candidate)

### 3.3 Standart rota ve güvenlik ağı

- Standart rota her zaman `shortest` adayıdır ve **salt fiziktir**.
- Optimize rota, aday havuzunun ML/fizik puanına göre seçilir.
- Seçilen optimize rota, aynı bazda standart rotadan daha pahalıysa güvenlik
  ağı devreye girer: `optimization_reverted = true` ve optimize rota
  standart rotaya döner.
- ML mevcutsa güvenlik ağı **kalibre maliyet** üzerinden çalışır; böylece elma
  ile armut karşılaştırılmaz.
- `route_selection` alanı; aday sayısını, seçilen adayı, seçilen
  katmanı, seçim bazını (`ml_calibrated`, `physics_cost` veya
  `standard_fallback`), ML faktörünü, fizik-only seçimini ve rota değişip
  değişmediğini şeffaf biçimde döndürür.
- Güvenlik ağı devreye girerse `selected_candidate = "standard-fallback"`
  olur; skor ve faktör alanları reddedilen adayı değil, korunan standart
  rotayı temsil eder.

### 3.4 Neden ML gerçekten "öne çıktı"?

Eski akışta ML yalnızca plan bittikten sonra süreye çarpan bir düzeltmeydi.
Yeni akışta ML, **rota kararının içindedir**: aynı fizik adayları arasından
hangisinin gerçek süre beklentisiyle daha iyi olduğunu belirler. Ancak ML hâlâ
fizik yakıtını/CO₂'sini ölçmez; süre faktörünü oransal uygular. Bu iki cümle
birbirinden ayrı tutulmalıdır.

## 4. Kalibrasyon Modeli

- **Dosya**: `backend/ml/calibration_model.pt`
- **Metrik**: `backend/ml/calibration_metrics.json`
- **Eğitim**: `backend/ml/train_calibration.py`
- **Veri**: `backend/ml/real_flights.csv` (OpenSky inişleri + ADS-B izi +
  hexdb.io tipi + GFS rüzgârı)
- **Hedef**: `log(actual_time_min / physics_time_min)`
- **Mimari**: 18 → 128 → 128 → 64 → 2, Gaussian NLL (μ, log σ)
- **Ayrım**: rota grubu bazlı %80/%20; aynı rota eğitim ve testte bulunmaz.
- **Kapsam**: 85–5.466 nm, 10.000–39.000 ft; dışında kalibrasyon uygulanmaz
  (`out_of_distribution`).

### 4.1 Kanıt (24 Kas 2026)

| Yöntem | Test MAPE |
|---|---:|
| OpenAP fizik | %12.79 |
| Tek global faktör | %9.14 |
| ADS-B ML kalibrasyonu | **%4.41** |
| Fizik baseline'a göre iyileşme | **%65.5** |
| %80 aralık kapsaması | %77.9 |
| %90 aralık kapsaması | %87.7 |

Veri: 4.598 uçuş / 2.112 rota. Bu sonuçlar **süre** içindir. Yakıt ve CO₂
ADS-B tarafından ölçülmediği için kalibre süre faktörüyle oransal türetilir.

Bu metrikler test kümesi ortalamasıdır; `/api/validate` tek uçuşluk bir
spot-check'tir. ATC yönlendirmesi, holding veya beklenmeyen rüzgâr nedeniyle
tek bir uçuşta ML fizikten kötü çıkabilir. Panel bunu gizlemez; %80 aralığı
ve açık "ML kazancı negatif" notu gösterilir.

### 4.2 Standart ve optimize rotanın ayrı kalibrasyonu

Eski bir hata, iki rotaya tek faktör uygulamaktı. Güncel `calibrate_route`:

- standart rota için `standard_time_factor`,
- optimize rota için `optimized_time_factor`,
- `calibrated_standard` ve `calibrated_optimized`

üretir. `time_factor` geriye dönük uyumluluk için optimize faktörüdür.
`factor_delta_pct` iki rota farklı irtifa seçtiğinde görünür.

## 5. API Sözleşmesi

### `POST /api/optimize`

Öne çıkan yeni alanlar:

    route_selection:
      method, label, selection_basis, candidate_count,
      selected_candidate, selected_level_mb, selected_level_label,
      ml_available, time_factor,
      calibrated_score_usd, physics_score_usd,
      physics_only_candidate, physics_only_level_mb,
      changed_vs_physics_only, reverted, note

    real_world_calibration:
      available, time_factor, log_sigma,
      calibrated_optimized, calibrated_standard,
      optimized_time_factor, standard_time_factor,
      optimized_available, standard_available,
      factor_delta_pct, reason

### `POST /api/validate`

- `actual`: ADS-B izinden türetilen gerçek uçuş değerleri.
- `optimized` / `standard`: gerçek uçağın tipiyle yeniden planlanan
  fizik değerleri.
- `real_world_calibration`: gerçek tip için ML kalibrasyonu.
- `reliable` / `reliability_note`: eksik iz veya tutarsızlık durumunda
  tasarruf iddiasını reddeder. `false` ise arayüz ML hatası, yakıt/CO₂ farkı
  veya tasarruf göstermez; yalnızca ham iz süresi/mesafesi ve gerekçe görünür.
- 3 saatten uzun okyanus boşlukları, yer hızı 50–900 kt aralığındaysa
  zaman/yakıt hesabına dahil edilir. Bu aralık dışındaki sıçramalar (farklı
  uçuşların birleşmesi) izi bütünüyle reddeder.

## 6. Arayüz Sözleşmesi

`ComparisonPanel.tsx` iki ayrı kart render eder:

1. **ML vs GERÇEK UÇUŞ**
   - ML tahmini (süre, yakıt, CO₂)
   - gerçek ADS-B (süre, yakıt, CO₂, çağrı işareti, tip, operatör, tescil)
   - yalnızca ML süre/yakıt/CO₂ hataları ve %80 aralık (fizik sütunu yok)
   - "ML TASARRUFU · STANDART → OPTİMİZE" eski tasarruf bloğu
   - tip uyuşmazlığı uyarısı; gerçek tipin performansıyla yeniden planlandığı notu

2. **ML vs STATİK FİZİK**
   - aynı uçak, aynı rota, aynı rüzgâr
   - fizik vs ML mutlak değerleri ve fark
   - aynı "ML TASARRUFU" bloğu
   - fizik vs ML tasarruf karşılaştırması
   - `route_selection` özeti, test MAPE/kapsama/faktör

Gerçek uçuş değerleri **asla** fizik/ML tablosuna; fizik değerleri de
ML/gerçek tablosuna karıştırılmaz. İki panel bilinçli olarak ayrıdır; tip
uyuşmazlığında üst panel gerçek tipin kendi yeniden planını gösterir.

## 7. Eski ML'in Durumu

Kaldırıldı:

- `backend/optimization/ml_predictor.py`
- `backend/ml/train_model.py`
- `backend/ml/data_collector.py`
- `POST /api/predict`
- frontend `mlPredict` / `PredictResult`
- model-card `surrogate` kaydı
- Hakkında sayfasındaki sentetik vekil metrikleri

Korundu:

- `backend/ml/legacy_surrogate/model.pt`
- `backend/ml/legacy_surrogate/scaler.pkl`
- `backend/ml/legacy_surrogate/metrics.json`

Bu dosyalar **runtime'da yüklenmez**. Yeni bir özellikte kullanmak için önce
`backend/ml/LEGACY.md` okunmalı ve fizik motorunun yerine geçmediği
açıkça belirtilmelidir.

## 8. Değişmezler (Regression Kuralları)

1. Standart rota salt fizik en kısa yoldur; ML onu değiştirmez.
2. ML tasarrufu, aynı uçak/rota için ML standart − ML optimize farkıdır.
3. Fizik tasarrufu ile ML tasarrufu aynı tabloda tek sütun gibi sunulmaz.
4. Gerçek uçuş farklı uçak tipindeyse mutlak değerler karıştırılmaz.
5. Yakıt/CO₂ ADS-B'de ölçülmüyorsa "ölçüldü" denmez; "modellendi" denir.
6. Negatif ML sonucu gizlenmez; ML'in gerçek uçuşa uzak kaldığı durum
   hata yüzdesi ve güven aralığıyla gösterilir.
7. ML yoksa sistem fizikle çalışmaya devam eder; çökmez.
8. Aday sayısı, seçilen aday ve fizik-only seçim `route_selection`
   içinde şeffaf olmalıdır.
9. Yeni bir ML özelliği eklenirse rota-grubu ayrımı ve OOD guard korunmalıdır.
10. `optimization_reverted` yalnızca aynı bazda (kalibre-kalibre veya
    fizik-fizik) karşılaştırma sonucu true olmalıdır.

## 9. Performans

- Ağ/graf kurulumu ve GFS isteği, çıkarım süresinden büyük ölçüde daha uzundur.
- Sıcak `/api/optimize` ~4 s; `/api/validate` ~0.8 s (yerel ölçüm).
- Aday sayısı 3–4 ile sınırlıdır; her aday için A* + OpenAP profili çalışır.
- `CalibrationNet` çıkarımı CPU'da çok küçüktür; GPU yalnızca eğitimde
  kullanılır.
- Aday havuzu büyütülecekse önce profil cache ve A* maliyeti ölçülmelidir.

## 10. Geliştirme Fikirleri

- Gerçek yakıt verisi (ACARS/FDR) bulunursa yakıt kalibrasyonu ayrı bir hedef
  olarak öğrenilebilir; şimdilik yalnızca süre hedefi vardır.
- Aday havuzuna gerçek havayolu yolları (SID/STAR, airway) eklenebilir; ancak
  serbest koridor varsayımı korunmalı ve karşılaştırma ayrı etiketlenmelidir.
- Belirsizlik-duyarlı seçim: yüksek `log_sigma` olan adaylara ceza
  uygulanabilir. Bu, "daha iyi görünen ama güvenilmez" rotayı engeller.
- Rota bazlı özellikler (corridor offset, hava sahası cezası) modele eklenebilir.
- Model kartında aday seçim istatistikleri (kaç kez fizikten farklı seçti)
  biriktirilebilir.

## 11. Çalıştırma ve Test

    cd backend
    .\venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

    cd frontend
    npm run dev

Test:

    cd backend
    .\venv\Scripts\python.exe -m pytest -q

    cd frontend
    npm run build
    npx playwright test e2e/optimizer.spec.ts --reporter=line

Playwright 5180 numaralı ayrı portu kullanır; 5173'te başka bir proje
çalışıyorsa testler yanlış siteye gitmez.

## 12. Dosya Haritası

| Dosya | Görev |
|---|---|
| `backend/optimization/astar.py` | Aday havuzu, A*, ML kontrollü seçim, güvenlik ağı |
| `backend/optimization/flight_calibration.py` | Model yükleme, aday/rota kalibrasyonu, OOD guard |
| `backend/services/route_planner.py` | Uçtan uca plan hattı |
| `backend/services/validation_service.py` | ADS-B gerçek uçuş doğrulaması |
| `backend/ml/train_calibration.py` | Kalibrasyon eğitimi |
| `frontend/src/components/ui/ComparisonPanel.tsx` | İki ayrı ML paneli |
| `frontend/e2e/optimizer.spec.ts` | UI smoke testleri |

## 13. Sonraki AI'lar İçin Kısa Not

- Önce bu dosyayı, sonra `backend/ml/LEGACY.md` dosyasını oku.
- Eski `model.pt` bir fizik vekilidir; gerçek dünya kalibrasyonu değildir.
- Yeni bir "ML" özelliği eklerken hedefin ne olduğunu (süre mi, yakıt mı,
  seçim mi) açıkça yaz; ölçülmeyen değeri ölçülmüş gibi gösterme.
- İki panelin ayrımını bozma. Gerçek uçuşu fizik tablosuna eklemek, projenin
  bilimsel dürüstlük iddiasını zedeler.
- ML'i rota seçiminden çıkarıp yalnızca sonradan çarpan haline getirme;
  projenin ana katkısı aday havuzu + kalibrasyonlu seçimdir.
- `/api/validate` sonucu kötü çıkan uçuşu gizleme veya iyi çıkanı seçme;
  spot-check örneklemi tek uçuştur, test MAPE'si ise ortalama.
