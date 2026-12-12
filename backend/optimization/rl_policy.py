"""
SkyOptimizer AI — 4B Pekiştirmeli Öğrenme (PPO) Politika Ağı.

Action-masked Actor-Critic (PyTorch):
  Girdi : 101 boyutlu küresel koridor durum vektörü (7 şerit × 3 katman rüzgâr
          haritası, uçak yakıt/zaman ekonomik ölçeği, 5 CI / 3 irtifa gradyanları,
          FCOM ağırlık-irtifa tavan marjı, hava sahası maskesi, kullanıcı ağırlıkları)
  Çıktı : 45 ayrık 4B aksiyon (Δlane × Δalt × 5 CostIndex) + durum değeri V(s)

Çalışma zamanında PyTorch yoksa sessizce `available=False` döner;
sistem güvenli Statik 2B koridor yedek modunda çalışmaya devam eder.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np

from ml.flight_env import ACTIONS_PER_LANE, NUM_ACTIONS, OBS_DIM

MODEL_FILE = Path(__file__).resolve().parent.parent / "ml" / "rl_policy.pt"
METRICS_FILE = Path(__file__).resolve().parent.parent / "ml" / "rl_metrics.json"


def build_actor_critic(torch, obs_dim: int = OBS_DIM, hidden: int = 256, num_actions: int = NUM_ACTIONS):
    """Action-masked PPO Actor-Critic PyTorch modülü."""
    nn = torch.nn

    class FlightActorCritic(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden // 2),
                nn.LayerNorm(hidden // 2),
                nn.SiLU(),
            )
            self.actor = nn.Linear(hidden // 2, num_actions)
            self.critic = nn.Linear(hidden // 2, 1)

            for m in self.encoder:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=2.0 ** 0.5)
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.actor.weight, gain=0.01)
            nn.init.zeros_(self.actor.bias)
            nn.init.orthogonal_(self.critic.weight, gain=1.0)
            nn.init.zeros_(self.critic.bias)

        def forward(self, obs, mask=None):
            h = self.encoder(obs)
            logits = self.actor(h)
            if mask is not None:
                logits = logits.masked_fill(~mask, -1e9)
            value = self.critic(h).squeeze(-1)
            return logits, value

    return FlightActorCritic()


class RLPolicyRunner:
    """Lazy-load edilen tekil (singleton) 4B RL politika çalıştırıcısı."""

    def __init__(self) -> None:
        self._loaded = False
        self.available = False
        self.reason: Optional[str] = None
        self._torch = None
        self._net = None
        self._obs_mean: Optional[np.ndarray] = None
        self._obs_std: Optional[np.ndarray] = None
        self.metrics: dict = {}

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not MODEL_FILE.exists():
            self.reason = "4B RL politika modeli henüz eğitilmedi (rl_policy.pt yok)."
            return
        try:
            import torch
        except Exception:
            self.reason = "PyTorch kurulu değil; 4B RL devre dışı."
            return
        try:
            ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
            obs_dim = int(ckpt.get("obs_dim", OBS_DIM))
            hidden = int(ckpt.get("hidden", 256))
            num_actions = int(ckpt.get("num_actions", NUM_ACTIONS))
            if obs_dim != OBS_DIM or num_actions != NUM_ACTIONS:
                self.reason = "RL model boyutları ortamla uyuşmuyor."
                return
            net = build_actor_critic(torch, obs_dim, hidden, num_actions)
            net.load_state_dict(ckpt["model_state"])
            net.eval()
            self._torch = torch
            self._net = net
            mean = ckpt.get("obs_mean")
            std = ckpt.get("obs_std")
            self._obs_mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
            self._obs_std = np.asarray(std, dtype=np.float32) if std is not None else None
            if METRICS_FILE.exists():
                self.metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
            self.available = True
        except Exception as exc:
            self.reason = f"RL modeli yüklenemedi: {exc}"

    def predict_policy_and_value(
        self, obs: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, float]:
        """Tek durum için (aksiyon_olasılıkları, Critic V(s)) döndür."""
        self._load()
        if not self.available:
            raise RuntimeError(self.reason or "RL modeli hazır değil")
        torch = self._torch
        x = np.asarray(obs, dtype=np.float32)
        if self._obs_mean is not None and self._obs_std is not None:
            x = np.clip((x - self._obs_mean) / self._obs_std, -8.0, 8.0)
        obs_t = torch.from_numpy(x).unsqueeze(0)
        mask_arr = np.asarray(mask, dtype=bool)
        mask_t = torch.from_numpy(mask_arr).unsqueeze(0)
        with torch.no_grad():
            logits, val = self._net(obs_t, mask_t)
            probs = torch.softmax(logits, dim=-1).squeeze(0).numpy()
            value = float(val.item())
        return probs, value

    def predict_batch(
        self, obs_list: list[np.ndarray], mask_list: list[np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Birden fazla durumu tek batch PyTorch ileri geçişiyle değerlendir (~8x hızlı)."""
        self._load()
        if not self.available:
            raise RuntimeError(self.reason or "RL modeli hazır değil")
        if not obs_list:
            return np.zeros((0, NUM_ACTIONS), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        torch = self._torch
        x = np.asarray(obs_list, dtype=np.float32)
        if self._obs_mean is not None and self._obs_std is not None:
            x = np.clip((x - self._obs_mean) / self._obs_std, -8.0, 8.0)
        m = np.asarray(mask_list, dtype=bool)
        obs_t = torch.from_numpy(x)
        mask_t = torch.from_numpy(m)
        with torch.no_grad():
            logits, vals = self._net(obs_t, mask_t)
            probs = torch.softmax(logits, dim=-1).numpy()
            values = vals.numpy()
        return probs, values

    def select_action(
        self, obs: np.ndarray, mask: np.ndarray, deterministic: bool = True
    ) -> tuple[int, float]:
        """Tek adımda aksiyon ve politika güveni (olasılık) döndür."""
        top = self.top_k_actions(obs, mask, k=1 if deterministic else NUM_ACTIONS)
        if deterministic:
            return top[0]
        torch = self._torch
        acts = [a for a, _ in top]
        probs = torch.tensor([p for _, p in top], dtype=torch.float32)
        probs = probs / probs.sum().clamp_min(1e-8)
        idx = int(torch.distributions.Categorical(probs=probs).sample().item())
        return acts[idx], float(probs[idx].item())

    def top_k_actions(
        self, obs: np.ndarray, mask: np.ndarray, k: int = 6
    ) -> list[tuple[int, float]]:
        """
        Politika ağının önerdiği en olası geçerli `k` aksiyonu döndür.

        k == 1 iken saf greedy argmax; k > 1 iken en olası geçerli aksiyonlar +
        her yatay yön (sol/düz/sağ) için en yüksek olasılıklı 1'er aday korunur.
        """
        probs, _ = self.predict_policy_and_value(obs, mask)
        mask_arr = np.asarray(mask, dtype=bool)
        valid_idxs = np.flatnonzero(mask_arr)
        if len(valid_idxs) == 0:
            return [(0, 1.0)]
        ordered = sorted(
            ((int(i), float(probs[i])) for i in valid_idxs),
            key=lambda item: item[1],
            reverse=True,
        )
        if k <= 1:
            return [ordered[0]]

        picked: list[tuple[int, float]] = []
        picked_set: set[int] = set()
        # Önce en olası (k - 2) aksiyonu doğrudan politikadan al
        direct_n = max(1, k - 2)
        for act, prob in ordered[:direct_n]:
            picked.append((act, prob))
            picked_set.add(act)
        # Her yatay yönde (0:sola, 1:düz, 2:sağa) en olası 1 adayı güvenceye al
        lane_seen = {a // ACTIONS_PER_LANE for a in picked_set}
        for act, prob in ordered:
            lb = act // ACTIONS_PER_LANE
            if lb not in lane_seen and len(picked) < k:
                picked.append((act, prob))
                picked_set.add(act)
                lane_seen.add(lb)
        # Kalan slotları politika sırasıyla doldur
        for act, prob in ordered:
            if len(picked) >= k:
                break
            if act not in picked_set:
                picked.append((act, prob))
                picked_set.add(act)
        return picked[:k]


_RUNNER: Optional[RLPolicyRunner] = None


def get_rl_policy() -> RLPolicyRunner:
    global _RUNNER
    if _RUNNER is None:
        _RUNNER = RLPolicyRunner()
    return _RUNNER


def reset_rl_policy_cache() -> None:
    """Yeni eğitim sonrası bellekteki modeli yenilemek için."""
    global _RUNNER
    _RUNNER = None
