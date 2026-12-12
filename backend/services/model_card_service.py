"""
Model kartı — yarışma jürisi ve arayüz için şeffaf model/veri özeti.

Tüm sayılar eğitim ve benchmark betiklerinin ürettiği JSON dosyalarından
okunur; API içinde yeniden hesaplanmaz.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

ML_DIR = Path(__file__).resolve().parent.parent / "ml"

FILES = {
    "rl": ML_DIR / "rl_metrics.json",
    "benchmark": ML_DIR / "benchmark_report.json",
}


def _read(key: str) -> Optional[dict]:
    path = FILES[key]
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def get_model_card() -> dict:
    rl = _read("rl")
    benchmark = _read("benchmark")

    return {
        "available": bool(rl or benchmark),
        "models": {
            "rl_optimizer": {
                "name": "SkyOptimizer 4D RL Policy (Action-Masked PPO)",
                "type": "PyTorch Actor-Critic PPO — 4B yatay şerit, step-climb ve dinamik Cost Index",
                "metrics": rl,
            },
        },
        "benchmark": benchmark,
        "dataset": None,
        "data_sources": [
            {
                "name": "OpenAP",
                "url": "https://github.com/junzis/openap",
                "use": "RL simülasyon ortamı ve 4B yakıt/performans fiziği",
            },
            {
                "name": "Open-Meteo GFS",
                "url": "https://open-meteo.com/",
                "use": "Gerçek zamanlı 3B üst seviye rüzgârları (200/250/300/400 hPa)",
            },
            {
                "name": "OpenSky Network",
                "url": "https://opensky-network.org/",
                "use": "Gerçek uçuş ADS-B iz doğrulama kıyaslaması (/api/validate)",
            },
            {
                "name": "hexdb.io",
                "url": "https://hexdb.io/",
                "use": "Doğrulamada gerçek uçak tipi eşlemesi",
            },
        ],
        "limitations": [
            "4B RL ajanı doğru havacılık birimlerinde (kt, ft, kg) çalışan OpenAP fizik ortamında, gerçek GFS profilleri + 3B jet-stream alanlarında BC Warm-Start + Action-Masked PPO ile eğitilmiştir; gerçek ATC yönlendirmeleri ortamda yer almaz.",
            "Eşit koşullar protokolü gereği Statik 2B Fizik ve 4B RL aynı 7 yatay şerit × 3 irtifa koridor kafesi, aynı IDW rüzgâr alanı ve aynı OpenAP 4B değerlendirici üzerinde bağımsız yarışır; kısıtlı hava sahası ve yumuşak dönüş action masking ile zorlanır.",
            "Doğrulama (/api/validate) aşamasında gerçek ADS-B izi yakıt ölçümü içermez; gerçek izin yakıtı aynı OpenAP motoruyla modellenir.",
        ],
    }
