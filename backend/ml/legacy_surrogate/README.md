# Eski sentetik surrogate modeli

Bu klasör **çalışma zamanında kullanılmaz**. Yalnızca tarihsel kayıt ve
gelecekteki bir deney için saklanmıştır.

## Ne idi?

`FlightCostPredictor`: OpenAP fizik motorunun ürettiği 200.000 sentetik
segmentten eğitilmiş, 7 → 512 → 256 → 128 → 64 → 3 boyutlu bir PyTorch MLP.
Girdiler mesafe, rüzgâr, heading, irtifa, headwind ve crosswind; çıktılar
yakıt/süre/CO₂ idi.

## Neden kaldırıldı?

- Gerçek ADS-B verisiyle eğitilmiş değildi; yalnızca fizik motorunu taklit
  ediyordu.
- Ana rota optimizasyonunda kullanılmıyordu; yalnızca `/api/predict`
  ile ayrı bir demo uç noktası sunuyordu.
- Gerçek dünya doğruluğu iddiası taşımıyordu; yeni ADS-B kalibrasyon modeli
  (18 özellik, Gaussian NLL) bu boşluğu doldurdu.

## Dosyalar

| Dosya | İçerik |
|---|---|
| `model.pt` | Eski MLP ağırlıkları |
| `scaler.pkl` | Girdi ölçekleyici |
| `metrics.json` | Eski sentetik test metrikleri |

## Eğer ileride kullanılacaksa

1. `backend/ml/LEGACY.md` ve `ARCHITECTURE.md` okunmalı.
2. Modelin **fizik vekili** olduğu açıkça belirtilmeli; "gerçek uçuş
   kalibrasyonu" olarak sunulmamalı.
3. Yakıt/CO₂ çıktıları ölçüm değil, fizik türevi olarak etiketlenmeli.
4. Yeni bir eğitim yapılacaksa sentetik veri yerine gerçek ADS-B hedefleri
   tercih edilmeli.
5. `/api/predict` benzeri bir uç nokta geri getirilecekse ayrı ve
   deneysel olduğu açıkça yazılmalı; ana optimizer'a sessizce bağlanmamalı.

## Güncel model

Gerçek ADS-B süre kalibrasyonu için:

- `backend/ml/calibration_model.pt`
- `backend/ml/calibration_metrics.json`
- `backend/ml/train_calibration.py`
- `backend/optimization/flight_calibration.py`

