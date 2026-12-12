"""
SkyOptimizer AI — gerçek ADS-B verisiyle uçuş süresi kalibrasyonu.

Fizik motoru (OpenAP) bir rota için "beklenen" süreyi üretir. Gerçek
operasyonda ise hava trafiği, ATC kısıtları, taxi/approach farkları,
rüzgâr tahmini hatası ve şirket prosedürleri devreye girer. Bu model
gerçek uçuşların fizik tahmininden **log-oran sapmasını** öğrenir:

    y = log(gerçek_hava_süresi / fizik_süresi)
    ŷ = μ(x)  ve  σ(x)  (Gaussian NLL)

Böylece sadece bir nokta tahmini değil, belirsizlik aralığı da üretilir.
Değerlendirme, aynı rotanın hem eğitim hem testte bulunmasını engelleyen
**rota-grubu ayrımı** ile yapılır.

Kullanım:
    python ml/train_calibration.py --epochs 400
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from optimization.calibration_features import (  # noqa: E402
    CLASS_CODES,
    FEATURE_NAMES,
    build_feature_vector,
)

DATA_FILE = ML_DIR / "real_flights.csv"
MODEL_FILE = ML_DIR / "calibration_model.pt"
METRICS_FILE = ML_DIR / "calibration_metrics.json"
PRED_FILE = ML_DIR / "calibration_test_predictions.csv"
Z80 = 1.2815515655446004


class CalibrationNet(nn.Module):
    """Paylaşılan gövde + ortalama ve log-sigma başlıkları."""

    def __init__(self, input_dim: int, hidden: int = 128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
        )
        self.mu = nn.Linear(hidden // 2, 1)
        self.log_sigma = nn.Linear(hidden // 2, 1)

    def forward(self, x):
        h = self.body(x)
        return self.mu(h).squeeze(-1), self.log_sigma(h).squeeze(-1)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_matrix(df: pd.DataFrame) -> np.ndarray:
    rows = []
    for r in df.itertuples(index=False):
        rows.append(build_feature_vector(
            distance_nm=float(r.distance_nm),
            headwind_kts=float(r.headwind_kts),
            crosswind_kts=float(r.crosswind_kts),
            wind_speed_kts=float(r.wind_speed_kts),
            cruise_alt_ft=float(r.cruise_alt_ft),
            oew_kg=float(r.oew_kg),
            mtow_kg=float(r.mtow_kg),
            nominal_mach=float(r.nominal_mach),
            mid_lat=float(r.mid_lat),
            mid_lon=float(r.mid_lon),
            bearing_deg=float(r.bearing_deg),
            month=int(r.month),
            hour=int(r.hour),
            aircraft_class=getattr(r, "aircraft_class", "unknown"),
        ))
    return np.asarray(rows, dtype=np.float32)


def _metrics(actual: np.ndarray, pred: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    err = pred - actual
    mape = float(np.mean(np.abs(err) / np.maximum(actual, 1e-6)) * 100.0)
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((actual - actual.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    bias = float(np.mean(err / np.maximum(actual, 1e-6)) * 100.0)
    return {
        "mape_pct": round(mape, 3),
        "mae_min": round(mae, 3),
        "rmse_min": round(rmse, 3),
        "r2": round(r2, 4),
        "bias_pct": round(bias, 3),
    }


def _evaluate(model, loader, device, scaler_mean, scaler_scale):
    model.eval()
    mus, sigmas = [], []
    with torch.no_grad():
        for xb, _ in loader:
            xb = xb.to(device)
            mu, log_sigma = model(xb)
            mus.append(mu.cpu().numpy())
            sigmas.append(log_sigma.exp().clamp(0.01, 0.60).cpu().numpy())
    return np.concatenate(mus), np.concatenate(sigmas)


def train(args: argparse.Namespace) -> None:
    _set_seed(args.seed)
    if not DATA_FILE.exists():
        raise SystemExit(f"Veri bulunamadı: {DATA_FILE}. Önce collect_real_flights.py çalıştır.")

    df = pd.read_csv(DATA_FILE)
    required = {
        "actual_time_min", "physics_time_min", "distance_nm", "headwind_kts",
        "crosswind_kts", "wind_speed_kts", "cruise_alt_ft", "oew_kg", "mtow_kg",
        "nominal_mach", "mid_lat", "mid_lon", "bearing_deg", "month", "hour",
        "aircraft_class", "route_key", "departure_ts", "aircraft_type",
    }
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"CSV eksik kolonlar: {sorted(missing)}")

    df = df[(df["actual_time_min"] > 0) & (df["physics_time_min"] > 0)].copy()
    df["ratio"] = df["actual_time_min"] / df["physics_time_min"]
    df = df[(df["ratio"] >= 0.75) & (df["ratio"] <= 1.50)].copy()
    if len(df) < 150:
        raise SystemExit(f"Yeterli gerçek uçuş yok ({len(df)}). En az 150 gerekli.")

    df["target"] = np.log(df["ratio"])
    X = _build_matrix(df)
    y = df["target"].to_numpy(dtype=np.float32)
    groups = df["route_key"].astype(str).to_numpy()
    print(f"[VERİ] {len(df):,} uçuş | {df['route_key'].nunique():,} rota | "
          f"{df['aircraft_type'].nunique():,} uçak tipi")

    # ── rota-grubu ayrımı: aynı rota sadece bir kümede ─────────────
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=args.seed)
    tv_idx, test_idx = next(gss.split(X, y, groups=groups))
    groups_tv = groups[tv_idx]
    gss2 = GroupShuffleSplit(
        n_splits=1, test_size=0.1875, random_state=args.seed + 1
    )
    tr_rel, val_rel = next(gss2.split(X[tv_idx], y[tv_idx], groups=groups_tv))
    train_idx = tv_idx[tr_rel]
    val_idx = tv_idx[val_rel]

    print(f"[SPLIT] Train {len(train_idx):,} | Val {len(val_idx):,} | "
          f"Test {len(test_idx):,} (rota-grubu)")

    mean = X[train_idx].mean(axis=0)
    scale = X[train_idx].std(axis=0)
    scale[scale < 1e-6] = 1.0
    Xs = (X - mean) / scale

    def loader(idxs, batch_size, shuffle):
        ds = TensorDataset(
            torch.tensor(Xs[idxs], dtype=torch.float32),
            torch.tensor(y[idxs], dtype=torch.float32),
        )
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = loader(train_idx, args.batch_size, True)
    val_loader = loader(val_idx, 1024, False)
    test_loader = loader(test_idx, 1024, False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[GPU] {torch.cuda.get_device_name(0)} | "
              f"{torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("[CPU] CUDA bulunamadı; eğitim CPU'da yapılacak")

    model = CalibrationNet(len(FEATURE_NAMES), args.hidden).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=1e-6
    )

    print(f"[MODEL] CalibrationNet — {param_count:,} parametre | "
          f"{len(FEATURE_NAMES)} özellik | cihaz={device}")
    best_val = float("inf")
    best_epoch = 0
    patience = 0
    history = []
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            mu, log_sigma = model(xb)
            log_var = (2.0 * log_sigma).clamp(-8.0, 1.0)
            loss = 0.5 * (log_var + (yb - mu) ** 2 / log_var.exp()).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_idx)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                mu, log_sigma = model(xb)
                log_var = (2.0 * log_sigma).clamp(-8.0, 1.0)
                val_loss += 0.5 * (
                    log_var + (yb - mu) ** 2 / log_var.exp()
                ).mean().item() * xb.size(0)
        val_loss /= len(val_idx)
        scheduler.step(val_loss)
        lr = optimizer.param_groups[0]["lr"]
        history.append({"epoch": epoch, "train_nll": train_loss, "val_nll": val_loss})

        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_epoch = epoch
            patience = 0
            torch.save({
                "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "input_dim": len(FEATURE_NAMES),
                "hidden": args.hidden,
                "feature_names": FEATURE_NAMES,
                "scaler_mean": mean.tolist(),
                "scaler_scale": scale.tolist(),
                "target": "log(actual_time/physics_time)",
                "best_val_nll": best_val,
                "epoch": epoch,
                "torch_version": torch.__version__,
                "cuda": device.type == "cuda",
            }, MODEL_FILE)
        else:
            patience += 1

        if epoch == 1 or epoch % 10 == 0:
            print(f"{epoch:>4} | train {train_loss:.5f} | val {val_loss:.5f} | "
                  f"lr {lr:.2e} | {time.time()-t0:.1f}s")
        if patience >= args.patience:
            print(f"[STOP] Early stopping @ epoch {epoch} (best {best_epoch})")
            break

    # ── en iyi modeli yükle ve test et ────────────────────────────
    ckpt = torch.load(MODEL_FILE, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state"])
    mu, sigma = _evaluate(model, test_loader, device, mean, scale)

    actual = df["actual_time_min"].to_numpy(dtype=float)[test_idx]
    physics = df["physics_time_min"].to_numpy(dtype=float)[test_idx]
    ratio_train = (
        df["actual_time_min"].to_numpy(dtype=float)[train_idx]
        / df["physics_time_min"].to_numpy(dtype=float)[train_idx]
    )
    global_factor = float(np.mean(ratio_train))
    pred_ml = physics * np.exp(mu)
    pred_global = physics * global_factor

    lower80 = physics * np.exp(mu - Z80 * sigma)
    upper80 = physics * np.exp(mu + Z80 * sigma)
    lower90 = physics * np.exp(mu - 1.6448536269514722 * sigma)
    upper90 = physics * np.exp(mu + 1.6448536269514722 * sigma)

    metrics = {
        "physics": _metrics(actual, physics),
        "global_factor": _metrics(actual, pred_global),
        "ml_calibrated": _metrics(actual, pred_ml),
        "uncertainty": {
            "coverage_80_pct": round(float(np.mean(
                (actual >= lower80) & (actual <= upper80)
            ) * 100.0), 2),
            "coverage_90_pct": round(float(np.mean(
                (actual >= lower90) & (actual <= upper90)
            ) * 100.0), 2),
            "median_interval_width_80_pct": round(float(np.median(
                (upper80 - lower80) / actual
            ) * 100.0), 2),
            "mean_sigma_log": round(float(np.mean(sigma)), 4),
        },
    }
    metrics["ml_calibrated"]["mape_improvement_vs_physics_pct"] = round(
        100.0 * (1.0 - metrics["ml_calibrated"]["mape_pct"]
                 / metrics["physics"]["mape_pct"]), 2
    )
    metrics["ml_calibrated"]["mape_improvement_vs_global_pct"] = round(
        100.0 * (1.0 - metrics["ml_calibrated"]["mape_pct"]
                 / metrics["global_factor"]["mape_pct"]), 2
    )

    # ── dilim bazlı hata ──────────────────────────────────────────
    test_df = df.iloc[test_idx].copy()
    test_df["pred_ml"] = pred_ml
    test_df["pred_global"] = pred_global
    test_df["pred_physics"] = physics
    test_df["lower80"] = lower80
    test_df["upper80"] = upper80
    bins = [0, 300, 800, 1500, 3000, 10000]
    labels = ["<300", "300-800", "800-1500", "1500-3000", ">3000"]
    test_df["distance_band"] = pd.cut(
        test_df["distance_nm"], bins=bins, labels=labels, right=False
    )
    by_distance = []
    for label, part in test_df.groupby("distance_band", observed=True):
        by_distance.append({
            "band_nm": str(label),
            "n": int(len(part)),
            **{f"ml_{k}": v for k, v in _metrics(
                part["actual_time_min"], part["pred_ml"]).items()},
            "physics_mape_pct": _metrics(
                part["actual_time_min"], part["pred_physics"])["mape_pct"],
        })

    by_class = []
    for label, part in test_df.groupby("aircraft_class", observed=True):
        if len(part) < 3:
            continue
        by_class.append({
            "aircraft_class": str(label),
            "n": int(len(part)),
            "ml_mape_pct": _metrics(
                part["actual_time_min"], part["pred_ml"])["mape_pct"],
            "physics_mape_pct": _metrics(
                part["actual_time_min"], part["pred_physics"])["mape_pct"],
        })

    test_df[[
        "icao24", "origin", "destination", "aircraft_type", "route_key",
        "departure_ts", "distance_nm", "actual_time_min", "pred_physics",
        "pred_global", "pred_ml", "lower80", "upper80",
    ]].to_csv(PRED_FILE, index=False)

    generated_at = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    report = {
        "generated_at": generated_at,
        "dataset": {
            "rows": int(len(df)),
            "routes": int(df["route_key"].nunique()),
            "aircraft_types": int(df["aircraft_type"].nunique()),
            "date_min": str(df["departure_ts"].min()),
            "date_max": str(df["departure_ts"].max()),
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "split": "GroupShuffleSplit by route_key",
            "distance_min_nm": round(float(df["distance_nm"].min()), 1),
            "distance_max_nm": round(float(df["distance_nm"].max()), 1),
            "cruise_alt_min_ft": round(float(df["cruise_alt_ft"].min()), 0),
            "cruise_alt_max_ft": round(float(df["cruise_alt_ft"].max()), 0),
        },
        "model": {
            "name": "ADS-B residual time calibration",
            "architecture": f"MLP {len(FEATURE_NAMES)}→128→128→64→2 (Gaussian NLL)",
            "params": int(param_count),
            "device": str(device),
            "best_epoch": int(best_epoch),
            "best_val_nll": round(float(best_val), 5),
            "global_factor_train": round(global_factor, 4),
            "target": "log(actual_time_min / physics_time_min)",
        },
        "metrics": metrics,
        "by_distance": by_distance,
        "by_class": by_class,
        "notes": [
            "Fizik baseline'ı her uçuş için aday cruise seviyeleri arasından "
            "minimum yakıtla seçilen OpenAP profilidir.",
            "Test kümesi rota grubu bazında ayrılmıştır; aynı rota eğitimde "
            "ve testte birlikte bulunmaz.",
            "Yakıt için ADS-B'de doğrudan ölçüm yoktur; kalibre edilmiş süre "
            "faktörü yakıt tahminine oransal uygulanır ve bu bir varsayımdır.",
        ],
    }
    METRICS_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report["metrics"], indent=2, ensure_ascii=False))
    print(f"[KAYIT] {MODEL_FILE}")
    print(f"[KAYIT] {METRICS_FILE}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
