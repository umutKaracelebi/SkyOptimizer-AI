# SkyOptimizer AI — Güncel Sistem Özeti

> Bu dosya, projede çalışacak yapay zekâ ajanları için kısa bağlamdır.
> Ayrıntılı bilimsel/teknik doküman: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

## Proje

SkyOptimizer AI (İnoTürk — Deneyap Takımlaşma Projesi), iki havalimanı arasında
**4B Pekiştirmeli Öğrenme (Action-Masked PPO)** ajanıyla uçtan uca rota,
step-climb irtifa profili ve dinamik Cost Index (hız) kararları üretir.
OpenAP fizik motoru + 3B GFS rüzgâr haritası + kısıtlı hava sahası katmanı
ajanın **simülasyon ortamı (environment)** ve doğrulama ölçüm aracıdır.

## Güncel Mimari

- **Ana ML Beyni:** 4B BC Warm-Start + Action-Masked PPO Actor-Critic (`backend/ml/rl_policy.pt`, PyTorch + CUDA).
  - Gözlem: 101 boyutlu küresel koridor-göreli durum (7 şerit × 3 katman rüzgâr haritası, uçak yakıt/zaman ekonomik ölçeği, 5 CI / 3 irtifa gradyanları, FCOM ağırlık-irtifa tavan marjı, hava sahası maskesi, kullanıcı ağırlıkları).
  - Aksiyon: 45 ayrık 4B karar (`Δlane ∈ {-1,0,+1}` × `Δalt ∈ {-1,0,+1}` × `CI ofseti ∈ {-25, 0, +30, +80, +150}`).
- **Eşit Koşullar Karşılaştırma Baseline'ları (Ortak 7 Şeritli Koridor + Aynı OpenAP 4B Değerlendirici):**
  1. **Standart Rota:** Ortak koridorda en kısa great-circle yol.
  2. **Statik 2B Fizik (A\*):** Aynı 7 şeritli koridorda sabit irtifa + sabit Cost Index global optimal 2B sonuç (`static_physics_route`); 4B RL bundan tamamen bağımsızdır.
  3. **Gerçek ADS-B Uçuşu:** OpenSky `/tracks/all` izi aynı OpenAP motoruyla değerlendirilir (`/api/validate`).
- **Emekliye Ayrılanlar:**
  - Eski sentetik surrogate (`backend/ml/legacy_surrogate/`) — arşivde, runtime dışı.
  - Eski ADS-B süre kalibrasyonu (`calibration_model.pt`) — runtime'dan kaldırıldı.

## UI Sözleşmesi

1. **ML (4B RL) vs GERÇEK UÇUŞ:** 4B PPO ajanının rotası vs gerçek OpenSky ADS-B izi.
2. **ML (4B RL) vs STATİK FİZİK:** 4B PPO ajanı (step-climb + dinamik CI) vs Statik 2B A*.

## Komutlar

    cd backend
    .\venv\Scripts\python.exe -u ml\train_rl_agent.py --bc-episodes 2500 --iterations 100 --episodes-per-iter 96
    .\venv\Scripts\python.exe ml\benchmark_optimizer.py
    .\venv\Scripts\python.exe -m pytest -q

    cd frontend
    npm run build
