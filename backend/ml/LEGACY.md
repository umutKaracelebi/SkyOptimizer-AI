# ML klasörü — hangi model ne?

## Güncel: ADS-B süre kalibrasyonu

- `calibration_model.pt` — 18 → 128 → 128 → 64 → 2, Gaussian NLL.
- `calibration_metrics.json` — test MAPE, kapsama, veri künyesi.
- `train_calibration.py` — eğitim betiği.
- `collect_real_flights.py` — OpenSky + hexdb + GFS veri toplama.
- `real_flights.csv` — gerçek ADS-B eğitim verisi.
- `calibration_test_predictions.csv` — test tahminleri.

Bu model `optimization/flight_calibration.py` içinde yüklenir ve
rota adaylarının süre faktörünü üretir. Yakıt/CO₂ doğrudan öğrenilmez; süre
faktörüyle oransal ölçeklenir.

## Eski: sentetik surrogate

`legacy_surrogate/` altındaki `model.pt`, `scaler.pkl` ve
`metrics.json` **runtime'da yüklenmez**. Ayrıntı ve uyarılar için
`legacy_surrogate/README.md` okuyun.

## Değişmezler

- Yeni model dosyası eklerken hedef etiketi ve veri kaynağını yazın.
- Sentetik veriyle eğitilen bir modeli "gerçek uçuş kalibrasyonu" diye
  adlandırmayın.
- Rota-grubu ayrımını (aynı rota train/test'te olmasın) koruyun.
- OOD guard'ı kaldırmayın; eğitim aralığı dışında fizik sonucu dönmelidir.
- Model kartına yeni metrik eklerken `/api/model-card` sözleşmesini
  güncelleyin.

