"""
SkyOptimizer AI — 4B Pekiştirmeli Öğrenme (BC Warm-Start + PPO) Eğitim Betiği.

İki aşamalı eğitim mimarisi (AlphaGo / Imitation-then-RL paradigması):
  • Aşama 1 (BC Warm-Start): Eğitim senaryolarında hızlı 4B Dinamik Programlama
    uzmanının optimal yörüngelerinden Actor + Critic ağına denetimli ön-eğitim.
    Mode collapse'ı ortadan kaldırır; jet-stream + step-climb + dinamik CI
    stratejisini başlangıçta kazandırır.
  • Aşama 2 (Action-Masked PPO Fine-Tuning): Gerçek kütle-bağımlı OpenAP
    ortamında γ=1.0, GAE λ=0.98 ile çevrimiçi pekiştirmeli ince ayar.

Doğrulama:
  • Eğitimde hiç görülmemiş 200 rastgele küresel senaryo.
  • Kıyaslama referansı: aynı 7 şeritli koridordaki GERÇEK Statik 2B Fizik
    (sabit irtifa + sabit CI global 2B A*/DP) ve merkez hat baseline'ı.

Çıktılar:
  • backend/ml/rl_policy.pt    (eğitilmiş PyTorch ağırlıkları + normalizer)
  • backend/ml/rl_metrics.json (öğrenme eğrisi + saf PPO & Value-Guided metrikleri)

Kullanım:
    python -u ml/train_rl_agent.py --bc-episodes 2500 --iterations 100 --episodes-per-iter 96
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent
BACKEND_DIR = ML_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from ml.flight_env import (  # noqa: E402
    CENTER_LANE,
    CI_CHOICES,
    CI_OFFSETS,
    DALT_VALUES,
    DLANE_VALUES,
    MAX_STEP_CLIMBS,
    NUM_ACTIONS,
    NUM_LANES,
    OBS_DIM,
    CorridorScenario,
    Flight4DEnv,
    _cached_step_phase,
    effective_ci,
    encode_action,
    sample_training_scenario,
)
from optimization.performance import get_performance  # noqa: E402
from optimization.rl_policy import (  # noqa: E402
    METRICS_FILE,
    MODEL_FILE,
    build_actor_critic,
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _exact_static_2d_cost(env: Flight4DEnv, sc: CorridorScenario) -> tuple[float, float]:
    """
    Aynı 7 şeritli koridorda, sabit irtifa + sabit kullanıcı CI'sı ile
    tüm şeritler üzerinde global optimal Statik 2B Fizik (A*/DP) (maliyet, süre).
    """
    perf = env.perf
    n = sc.num_steps
    best_total = float("inf")
    best_time = 0.0
    max_init_alt = perf.max_cruise_alt_ft(env.initial_mass_kg)
    legal_levels = [
        (li, alt_ft)
        for li, (_, alt_ft) in enumerate(sc.levels)
        if li == 0 or alt_ft <= max_init_alt
    ]

    for li, alt_ft in legal_levels:
        init_cost = env.climb_extra_cost_by_alt.get(li, 0.0)
        desc_cost = env.descent_extra_cost_by_alt.get(li, 0.0)
        dp: list[dict[int, tuple[float, float, float]]] = [
            {CENTER_LANE: (init_cost, env.initial_mass_kg, 0.0)}
        ]

        for step_i in range(n):
            is_last = step_i == n - 1
            rem_after = max(0, (n - 1) - step_i)
            nxt: dict[int, tuple[float, float, float]] = {}
            for allow_blocked in (False, True):
                for lane, (cost_so_far, mass_kg, time_so_far) in dp[step_i].items():
                    for dl in DLANE_VALUES:
                        nl = lane + dl
                        if not (0 <= nl < NUM_LANES):
                            continue
                        if abs(nl - CENTER_LANE) > rem_after:
                            continue
                        if not allow_blocked and not is_last and sc.blocked[step_i, nl]:
                            continue
                        dist = env._segment_distance_nm(step_i, lane, nl)
                        hw = env._segment_headwind_kts(step_i, lane, nl, li)
                        fpn, mpn, _, _, _ = perf.cruise_flow_per_nm(
                            mass_kg, sc.base_ci, alt_ft, hw
                        )
                        f = fpn * dist
                        t = mpn * dist
                        c = cost_so_far + env._usd(f, t) + (desc_cost if is_last else 0.0)
                        nm = max(perf.oew, mass_kg - f)
                        nt = time_so_far + t
                        prev = nxt.get(nl)
                        if prev is None or c < prev[0]:
                            nxt[nl] = (c, nm, nt)
                if nxt:
                    break
            dp.append(nxt)

        if CENTER_LANE in dp[n]:
            level_cost, _, level_time = dp[n][CENTER_LANE]
        else:
            level_cost, _, level_time = min(dp[n].values(), key=lambda v: v[0])
        if level_cost < best_total:
            best_total = level_cost
            best_time = level_time

    return best_total, best_time


def _solve_4d_dp_expert(env: Flight4DEnv, sc: CorridorScenario) -> list[int]:
    """
    Sadece eğitimde kullanılan hızlı ileri 4B Dinamik Programlama uzmanı.

    Durum: (lane ∈ 0..6, alt_idx ∈ 0..n_levels-1, step_climbs ∈ 0..MAX_STEP_CLIMBS)
    (adım başına en fazla 7 × 3 × 3 = 63 durum).
    `Flight4DEnv.step()` ile birebir aynı aksiyon maskesi, kütle azalması,
    step-climb fazı ve başlangıç/bitiş dikey enerji hesabını uygular.
    """
    perf = env.perf
    n = sc.num_steps
    n_levels = len(sc.levels)
    start_alt = env.alt_idx
    tie_usd = 0.002 * (env.baseline_step_cost_usd / 10.0)

    # dp[step][(lane, alt_idx, climbs)] = (cost_usd, mass_kg, prev_state, action)
    dp: list[dict[tuple[int, int, int], tuple[float, float, tuple | None, int]]] = [
        {(CENTER_LANE, start_alt, 0): (0.0, env.initial_mass_kg, None, -1)}
    ]

    for step_i in range(n):
        is_last = step_i == n - 1
        rem_after = max(0, (n - 1) - step_i)
        nxt: dict[tuple[int, int, int], tuple[float, float, tuple | None, int]] = {}

        # Mesafe ön-hesabı (adım başına 7×3)
        for allow_blocked in (False, True):
            for state, (cost_so_far, mass_kg, _, _) in dp[step_i].items():
                lane, alt_idx, climbs = state
                prev_alt_ft = sc.levels[alt_idx][1]
                allow_alt_change = (step_i == 0) or (not is_last and climbs < MAX_STEP_CLIMBS)
                max_alt_now = perf.max_cruise_alt_ft(mass_kg)

                for dl in DLANE_VALUES:
                    nl = lane + dl
                    if not (0 <= nl < NUM_LANES):
                        continue
                    if abs(nl - CENTER_LANE) > rem_after:
                        continue
                    if not allow_blocked and not is_last and sc.blocked[step_i, nl]:
                        continue
                    seg_dist = env._segment_distance_nm(step_i, lane, nl)

                    for da in DALT_VALUES:
                        if not allow_alt_change and da != 0:
                            continue
                        na = alt_idx + da
                        if not (0 <= na < n_levels):
                            continue
                        if na > 0 and sc.levels[na][1] > max_alt_now:
                            continue
                        is_step_chg = (step_i > 0) and (na != alt_idx)
                        n_climbs = climbs + (1 if is_step_chg else 0)
                        next_alt_ft = sc.levels[na][1]
                        hw = env._segment_headwind_kts(step_i, lane, nl, na)

                        step_tie = tie_usd if is_step_chg else 0.0

                        for ci_i in range(len(CI_OFFSETS)):
                            ci = effective_ci(ci_i, sc.base_ci)
                            sf = 0.0
                            st = 0.0
                            cdist = seg_dist
                            if is_step_chg:
                                pf, pt, pd = _cached_step_phase(
                                    perf, prev_alt_ft, next_alt_ft, mass_kg,
                                    headwind_kts=hw, cost_index=ci,
                                )
                                if pd < cdist:
                                    sf += pf
                                    st += pt
                                    cdist -= pd
                                else:
                                    frac = cdist / max(pd, 1e-6)
                                    sf += pf * frac
                                    st += pt * frac
                                    cdist = 0.0
                            if cdist > 0.0:
                                fpn, mpn, _, _, _ = perf.cruise_flow_per_nm(
                                    max(perf.oew, mass_kg - sf), ci, next_alt_ft, hw
                                )
                                sf += fpn * cdist
                                st += mpn * cdist

                            nm = max(perf.oew, mass_kg - sf)
                            phase_extra = step_tie
                            if step_i == 0:
                                phase_extra += env._initial_climb_extra_usd(next_alt_ft, hw, ci)
                            if is_last:
                                phase_extra += env._final_descent_extra_usd(next_alt_ft, hw, ci, nm)

                            c = cost_so_far + env._usd(sf, st) + phase_extra
                            n_state = (nl, na, n_climbs)
                            prev_rec = nxt.get(n_state)
                            if prev_rec is None or c < prev_rec[0]:
                                act = encode_action(dl, da, ci_i)
                                nxt[n_state] = (c, nm, state, act)
            if nxt:
                break
        dp.append(nxt)

    # Terminal durumdan geriye izle
    best_end_state = min(dp[n], key=lambda st: dp[n][st][0])
    actions = [0] * n
    cur_state = best_end_state
    for step_i in range(n - 1, -1, -1):
        _, _, prev_state, act = dp[step_i + 1][cur_state]
        actions[step_i] = act
        cur_state = prev_state
    return actions


def _norm_obs(obs: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.clip((obs - mean) / std, -8.0, 8.0).astype(np.float32)


def _collect_bc_dataset(
    num_expert_episodes: int,
    num_explore_episodes: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    4B DP uzman yörüngelerinden BC veri seti (obs, mask, act, rem_return) ve
    keşif örnekleriyle genişletilmiş (obs_mean, obs_std) topla.
    """
    rng = random.Random(seed)
    env = Flight4DEnv(seed=seed)

    bc_obs = []
    bc_mask = []
    bc_act = []
    bc_ret = []
    all_obs_for_stats = []

    t0 = time.time()
    for ep in range(num_expert_episodes):
        sc = sample_training_scenario(rng)
        obs, mask = env.reset(sc)
        expert_acts = _solve_4d_dp_expert(env, sc)

        ep_obs = []
        ep_mask = []
        ep_act = []
        ep_rew = []
        done = False
        for act in expert_acts:
            if done:
                break
            ep_obs.append(obs)
            ep_mask.append(mask)
            ep_act.append(act)
            all_obs_for_stats.append(obs)
            obs, rew, done, _ = env.step(act)
            ep_rew.append(rew)
            if not done:
                mask = env.action_mask()

        # γ = 1.0 tam kalan bölüm getirisi (Critic hedefi)
        rem = 0.0
        ep_returns = [0.0] * len(ep_rew)
        for t in range(len(ep_rew) - 1, -1, -1):
            rem += ep_rew[t]
            ep_returns[t] = rem

        bc_obs.extend(ep_obs)
        bc_mask.extend(ep_mask)
        bc_act.extend(ep_act)
        bc_ret.extend(ep_returns)

        if (ep + 1) % 500 == 0:
            print(f"  [BC VERİ] {ep + 1}/{num_expert_episodes} uzman epizodu ({time.time() - t0:.1f}s)")

    # Normalizer kapsamını genişletmek için ek rastgele geçerli keşif örnekleri
    for _ in range(num_explore_episodes):
        sc = sample_training_scenario(rng)
        obs, mask = env.reset(sc)
        done = False
        while not done:
            all_obs_for_stats.append(obs)
            valid = np.flatnonzero(mask)
            act = int(rng.choice(valid.tolist()))
            obs, _, done, _ = env.step(act)
            if not done:
                mask = env.action_mask()

    stats_arr = np.asarray(all_obs_for_stats, dtype=np.float32)
    obs_mean = stats_arr.mean(axis=0)
    obs_std = stats_arr.std(axis=0)
    obs_std[obs_std < 1e-4] = 1.0

    return (
        np.asarray(bc_obs, dtype=np.float32),
        np.asarray(bc_mask, dtype=bool),
        np.asarray(bc_act, dtype=np.int64),
        np.asarray(bc_ret, dtype=np.float32),
        obs_mean,
        obs_std,
    )


def _evaluate_suite(
    net_cpu: nn.Module,
    val_scenarios: list[CorridorScenario],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    val_baselines: list[tuple[float, float, float]],
) -> dict:
    """Sabit held-out doğrulama kümesinde saf deterministik PPO değerlendirmesi."""
    net_cpu.eval()
    env = Flight4DEnv(seed=999)
    sav_center = []
    sav_2d = []
    time_sav_2d = []
    wins_center = 0
    wins_2d = 0
    time_wins_2d = 0
    step_climbs_list = []
    first_alt_dist = [0, 0, 0]
    lane_devs = []
    ci_used: dict[int, int] = {int(c): 0 for c in CI_CHOICES}
    total_steps = 0
    t0 = time.perf_counter()

    with torch.no_grad():
        for sc, (center_cost, static2d_cost, static2d_time) in zip(val_scenarios, val_baselines):
            obs, mask = env.reset(sc)
            done = False
            first_alt = None
            while not done:
                x = torch.from_numpy(_norm_obs(obs, obs_mean, obs_std)).unsqueeze(0)
                m = torch.from_numpy(mask).unsqueeze(0)
                logits, _ = net_cpu(x, m)
                act = int(torch.argmax(logits, dim=-1).item())
                obs, _, done, info = env.step(act)
                if first_alt is None:
                    first_alt = env.alt_idx
                    if 0 <= first_alt < 3:
                        first_alt_dist[first_alt] += 1
                lane_devs.append(abs(env.lane - CENTER_LANE))
                if not done:
                    mask = env.action_mask()
                total_steps += 1

            rl_cost = info["total_cost_usd"]
            rl_time = info["total_time_min"]
            sc_pct = (center_cost - rl_cost) / max(center_cost, 1e-6) * 100.0
            s2_pct = (static2d_cost - rl_cost) / max(static2d_cost, 1e-6) * 100.0
            dt_2d = static2d_time - rl_time
            sav_center.append(sc_pct)
            sav_2d.append(s2_pct)
            time_sav_2d.append(dt_2d)
            if rl_cost <= center_cost + 1e-6:
                wins_center += 1
            if rl_cost <= static2d_cost + 1e-6:
                wins_2d += 1
            if dt_2d >= -1e-6:
                time_wins_2d += 1
            step_climbs_list.append(info["step_climbs"])
            for seg in env.trajectory:
                ci_used[int(seg["cost_index"])] = ci_used.get(int(seg["cost_index"]), 0) + 1

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = max(len(val_scenarios), 1)
    return {
        "val_episodes": len(val_scenarios),
        "mean_cost_savings_vs_center_pct": round(float(np.mean(sav_center)), 3),
        "median_cost_savings_vs_center_pct": round(float(np.median(sav_center)), 3),
        "mean_cost_savings_vs_best_2d_pct": round(float(np.mean(sav_2d)), 3),
        "median_cost_savings_vs_best_2d_pct": round(float(np.median(sav_2d)), 3),
        "mean_time_savings_vs_best_2d_min": round(float(np.mean(time_sav_2d)), 2),
        "time_win_rate_vs_best_2d_pct": round(time_wins_2d / n * 100.0, 2),
        "win_rate_vs_center_pct": round(wins_center / n * 100.0, 2),
        "win_rate_vs_best_2d_pct": round(wins_2d / n * 100.0, 2),
        "mean_step_climbs": round(float(np.mean(step_climbs_list)), 2),
        "mean_abs_lane_dev": round(float(np.mean(lane_devs)), 3),
        "first_alt_distribution": first_alt_dist,
        "ci_distribution_pct": {
            str(k): round(v / max(total_steps, 1) * 100.0, 1)
            for k, v in sorted(ci_used.items())
        },
        "avg_inference_ms": round(elapsed_ms / n, 2),
    }


def _evaluate_beam_suite(
    net_cpu: nn.Module,
    val_scenarios: list[CorridorScenario],
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    val_baselines: list[tuple[float, float, float]],
    limit: int = 60,
    beam_width: int = 12,
    top_k: int = 9,
) -> dict:
    """Held-out doğrulamada batched Value-Guided Beam Search değerlendirmesi."""
    from optimization.rl_planner import _clone_env

    net_cpu.eval()
    sub_sc = val_scenarios[:limit]
    sub_base = val_baselines[:limit]
    sav_center = []
    sav_2d = []
    time_sav_2d = []
    wins_2d = 0
    time_wins_2d = 0
    step_climbs_list = []
    t0 = time.perf_counter()

    def _pred_batch(obs_list: list[np.ndarray], mask_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray([_norm_obs(o, obs_mean, obs_std) for o in obs_list], dtype=np.float32)
        m = np.asarray(mask_list, dtype=bool)
        with torch.no_grad():
            logits, vals = net_cpu(torch.from_numpy(x), torch.from_numpy(m))
            return torch.softmax(logits, dim=-1).numpy(), vals.numpy()

    for sc, (center_cost, static2d_cost, static2d_time) in zip(sub_sc, sub_base):
        root = Flight4DEnv(scenario=sc)
        r_obs, r_mask = root.reset(sc)
        val_scale = root.baseline_step_cost_usd / 10.0
        beams = [(root, r_obs, r_mask, 0.0)]

        for step_i in range(sc.num_steps):
            k_now = min(NUM_ACTIONS, max(top_k, 25)) if step_i == 0 else top_k
            beam_probs, _ = _pred_batch([b[1] for b in beams], [b[2] for b in beams])

            raw_children = []
            child_obs_list = []
            child_mask_list = []
            child_need_idx = []

            for b_idx, (eb, _, mb, _) in enumerate(beams):
                probs = beam_probs[b_idx]
                valid = np.flatnonzero(mb)
                ordered = sorted(
                    ((int(a), float(probs[a])) for a in valid),
                    key=lambda item: item[1],
                    reverse=True,
                )
                picked = [a for a, _ in ordered[:k_now]]
                for act in picked:
                    ch = _clone_env(eb)
                    no, _, done, _ = ch.step(act)
                    nm = mb if done else ch.action_mask()
                    c_pos = len(raw_children)
                    raw_children.append((ch, no, nm, done))
                    if not done:
                        child_need_idx.append(c_pos)
                        child_obs_list.append(no)
                        child_mask_list.append(nm)

            child_vals = [0.0] * len(raw_children)
            if child_obs_list:
                _, vals_arr = _pred_batch(child_obs_list, child_mask_list)
                for pos, v in zip(child_need_idx, vals_arr):
                    child_vals[pos] = float(v)

            next_cands = []
            seen: dict[tuple[int, int, int], tuple[float, int]] = {}
            for c_pos, (ch, no, nm, _) in enumerate(raw_children):
                shaped_c = ch.total_cost_usd - ch.potential_usd(ch.step_idx, ch.alt_idx)
                prio = shaped_c - child_vals[c_pos] * val_scale
                key = (ch.lane, ch.alt_idx, ch.step_climbs)
                prev = seen.get(key)
                if prev is not None and prio >= prev[0]:
                    continue
                idx = len(next_cands)
                seen[key] = (prio, idx)
                next_cands.append((ch, no, nm, prio))

            filt = [next_cands[i] for _, i in seen.values()]
            filt.sort(key=lambda item: item[3])
            kept = []
            per_grp: dict[tuple[int, int], int] = {}
            for item in filt:
                g = (item[0].alt_idx, item[0].step_climbs)
                if per_grp.get(g, 0) < 2:
                    kept.append(item)
                    per_grp[g] = per_grp.get(g, 0) + 1
                if len(kept) >= beam_width:
                    break
            for item in filt:
                if len(kept) >= beam_width:
                    break
                if item not in kept:
                    kept.append(item)
            beams = kept[:beam_width]

        best_env = min((b[0] for b in beams), key=lambda e: e.total_cost_usd)
        rl_cost = best_env.total_cost_usd
        dt_2d = static2d_time - best_env.total_time_min
        sav_center.append((center_cost - rl_cost) / max(center_cost, 1e-6) * 100.0)
        sav_2d.append((static2d_cost - rl_cost) / max(static2d_cost, 1e-6) * 100.0)
        time_sav_2d.append(dt_2d)
        if rl_cost <= static2d_cost + 1e-6:
            wins_2d += 1
        if dt_2d >= -1e-6:
            time_wins_2d += 1
        step_climbs_list.append(best_env.step_climbs)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    n = max(len(sub_sc), 1)
    return {
        "val_episodes": len(sub_sc),
        "beam_width": beam_width,
        "top_k": top_k,
        "mean_cost_savings_vs_center_pct": round(float(np.mean(sav_center)), 3),
        "mean_cost_savings_vs_best_2d_pct": round(float(np.mean(sav_2d)), 3),
        "median_cost_savings_vs_best_2d_pct": round(float(np.median(sav_2d)), 3),
        "mean_time_savings_vs_best_2d_min": round(float(np.mean(time_sav_2d)), 2),
        "time_win_rate_vs_best_2d_pct": round(time_wins_2d / n * 100.0, 2),
        "win_rate_vs_best_2d_pct": round(wins_2d / n * 100.0, 2),
        "mean_step_climbs": round(float(np.mean(step_climbs_list)), 2),
        "avg_inference_ms": round(elapsed_ms / n, 2),
    }


def _save_checkpoint(
    net: nn.Module,
    args: argparse.Namespace,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    it: int,
    total_episodes: int,
    ev: dict,
    device: torch.device,
) -> None:
    torch.save({
        "model_state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
        "obs_dim": OBS_DIM,
        "hidden": args.hidden,
        "num_actions": NUM_ACTIONS,
        "obs_mean": obs_mean.tolist(),
        "obs_std": obs_std.tolist(),
        "ci_choices": list(CI_CHOICES),
        "ci_offsets": list(CI_OFFSETS),
        "iteration": it,
        "episodes": total_episodes,
        "val_metrics": ev,
        "torch_version": torch.__version__,
        "cuda": device.type == "cuda",
    }, MODEL_FILE)


def train(args: argparse.Namespace) -> None:
    _set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"[CİHAZ] {device} ({gpu_name})")

    t_start = time.time()

    # ── 1) Sabit held-out doğrulama kümesi (7 şeritli gerçek Statik 2B A* baseline) ──
    print(f"[HAZIRLIK] {args.val_episodes} held-out doğrulama senaryosu ve gerçek 2B A* baseline'ları hazırlanıyor...")
    val_rng = random.Random(args.seed + 7777)
    val_scenarios = [sample_training_scenario(val_rng) for _ in range(args.val_episodes)]
    env_tmp = Flight4DEnv(seed=999)
    val_baselines = []
    dp_sav_2d = []
    dp_time_2d = []
    for sc in val_scenarios:
        env_tmp.reset(sc)
        c_center = env_tmp.evaluate_baseline_center()
        c_2d, t_2d = _exact_static_2d_cost(env_tmp, sc)
        val_baselines.append((c_center, c_2d, t_2d))
        # Teorik 4B üst sınırı ölç (bilgi amaçlı)
        dp_acts = _solve_4d_dp_expert(env_tmp, sc)
        env_tmp.reset(sc)
        for a in dp_acts:
            _, _, done, info = env_tmp.step(a)
            if done:
                break
        dp_sav_2d.append((c_2d - info["total_cost_usd"]) / max(c_2d, 1e-6) * 100.0)
        dp_time_2d.append(t_2d - info["total_time_min"])
    print(
        f"[ÜST SINIR] 4B DP tavan kazancı (7 şeritli 2B A*'a göre): "
        f"maliyet ort {np.mean(dp_sav_2d):+.2f}% | medyan {np.median(dp_sav_2d):+.2f}% | "
        f"süre ort {np.mean(dp_time_2d):+.2f} dk"
    )

    # ── 2) Aşama 1: 4B DP Uzmanından BC Warm-Start Veri Seti ────────
    print(f"[AŞAMA 1 — BC] {args.bc_episodes} uzman epizodu + normalizer toplanıyor...")
    bc_obs_raw, bc_mask_np, bc_act_np, bc_ret_np, obs_mean, obs_std = _collect_bc_dataset(
        num_expert_episodes=args.bc_episodes,
        num_explore_episodes=400,
        seed=args.seed + 100,
    )
    bc_obs_np = np.clip((bc_obs_raw - obs_mean) / obs_std, -8.0, 8.0).astype(np.float32)
    bc_ret_np = np.clip(bc_ret_np, -50.0, 50.0).astype(np.float32)
    print(f"[AŞAMA 1 — BC] {len(bc_act_np):,} uzman adımı toplandı ({time.time() - t_start:.1f}s)")

    net = build_actor_critic(torch, OBS_DIM, args.hidden, NUM_ACTIONS).to(device)
    net_cpu = build_actor_critic(torch, OBS_DIM, args.hidden, NUM_ACTIONS)
    net_cpu.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
    param_count = sum(p.numel() for p in net.parameters())
    print(
        f"[MODEL] FlightActorCritic — {param_count:,} parametre | "
        f"OBS={OBS_DIM}, ACT={NUM_ACTIONS}, HIDDEN={args.hidden}"
    )

    # Eğitimsiz başlangıç ölçümü
    init_eval = _evaluate_suite(net_cpu, val_scenarios, obs_mean, obs_std, val_baselines)
    print(
        f"[BAŞLANGIÇ] vs_center={init_eval['mean_cost_savings_vs_center_pct']:+.2f}% | "
        f"vs_2D_A*={init_eval['mean_cost_savings_vs_best_2d_pct']:+.2f}% | "
        f"win2D={init_eval['win_rate_vs_best_2d_pct']:.1f}%"
    )

    # BC Warm-Start eğitimi (GPU)
    bc_opt = torch.optim.AdamW(net.parameters(), lr=args.bc_lr, weight_decay=1e-4)
    bc_obs_t = torch.from_numpy(bc_obs_np).to(device)
    bc_mask_t = torch.from_numpy(bc_mask_np).to(device)
    bc_act_t = torch.from_numpy(bc_act_np).to(device)
    bc_ret_t = torch.from_numpy(bc_ret_np).to(device)
    n_bc = len(bc_act_np)
    bc_idxs = np.arange(n_bc)

    net.train()
    for ep_i in range(1, args.bc_epochs + 1):
        prog = (ep_i - 1) / max(args.bc_epochs - 1, 1)
        lr_bc = 1e-4 + 0.5 * (args.bc_lr - 1e-4) * (1.0 + math.cos(math.pi * prog))
        for pg in bc_opt.param_groups:
            pg["lr"] = lr_bc
        np.random.shuffle(bc_idxs)
        tot_loss = 0.0
        tot_acc = 0.0
        batches = 0
        for start in range(0, n_bc, 512):
            mb = bc_idxs[start:start + 512]
            logits, val = net(bc_obs_t[mb], bc_mask_t[mb])
            # Maskeli (geçersiz) aksiyonlara -1e9 logit verildiği için label_smoothing
            # yalnızca geçerli aksiyonlar üzerinde uygulanır (aksi hâlde loss ~1e7 şişer).
            ce = F.cross_entropy(logits, bc_act_t[mb])
            vf = F.smooth_l1_loss(val, bc_ret_t[mb])
            loss = ce + 0.5 * vf
            bc_opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            bc_opt.step()
            tot_loss += float(loss.item())
            tot_acc += float((logits.argmax(dim=-1) == bc_act_t[mb]).float().mean().item())
            batches += 1
        if ep_i in (1, args.bc_epochs // 2, args.bc_epochs):
            print(
                f"  [BC Epoch {ep_i:>2}/{args.bc_epochs}] loss={tot_loss / max(batches, 1):.4f} | "
                f"acc={tot_acc / max(batches, 1) * 100:.1f}%"
            )

    net_cpu.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
    bc_eval = _evaluate_suite(net_cpu, val_scenarios, obs_mean, obs_std, val_baselines)
    print(
        f"[BC SONRASI] vs_center={bc_eval['mean_cost_savings_vs_center_pct']:+.2f}% | "
        f"vs_2D_A*={bc_eval['mean_cost_savings_vs_best_2d_pct']:+.2f}% | "
        f"win2D={bc_eval['win_rate_vs_best_2d_pct']:.1f}% | "
        f"Δt_2D={bc_eval['mean_time_savings_vs_best_2d_min']:+.2f}m "
        f"(tw={bc_eval['time_win_rate_vs_best_2d_pct']:.1f}%) | "
        f"step={bc_eval['mean_step_climbs']:.2f} | first_alt={bc_eval['first_alt_distribution']}"
    )

    best_score = bc_eval["mean_cost_savings_vs_best_2d_pct"]
    best_eval = bc_eval
    best_iter = 0
    _save_checkpoint(net, args, obs_mean, obs_std, 0, args.bc_episodes, bc_eval, device)

    # Donmuş BC referans ağı (KL-anchor PPO regülarizasyonu için)
    bc_ref_net = build_actor_critic(torch, OBS_DIM, args.hidden, NUM_ACTIONS).to(device)
    bc_ref_net.load_state_dict({k: v.detach().clone() for k, v in net.state_dict().items()})
    bc_ref_net.eval()
    for p in bc_ref_net.parameters():
        p.requires_grad_(False)

    history = [{
        "iteration": 0,
        "phase": "bc_warmstart",
        "episodes": args.bc_episodes,
        "mean_return": None,
        "entropy": None,
        "val_savings_vs_center_pct": bc_eval["mean_cost_savings_vs_center_pct"],
        "val_savings_vs_best_2d_pct": bc_eval["mean_cost_savings_vs_best_2d_pct"],
        "val_win_rate_2d_pct": bc_eval["win_rate_vs_best_2d_pct"],
        "mean_step_climbs": bc_eval["mean_step_climbs"],
    }]

    # ── 3) Aşama 2: Action-Masked PPO Fine-Tuning (γ=1.0, λ=0.98) ──
    print(f"\n[AŞAMA 2 — PPO] {args.iterations} iterasyon × {args.episodes_per_iter} epizod başlıyor...")
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr, eps=1e-5)
    env = Flight4DEnv(seed=args.seed)
    train_rng = random.Random(args.seed + 1)

    total_episodes = args.bc_episodes
    total_steps = n_bc

    for it in range(1, args.iterations + 1):
        progress = (it - 1) / max(args.iterations - 1, 1)
        lr_now = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * progress))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        ent_coef = args.ent_end + (args.ent_start - args.ent_end) * (1.0 - progress)

        net_cpu.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
        net_cpu.eval()
        buf_obs = []
        buf_mask = []
        buf_act = []
        buf_logp = []
        buf_val = []
        buf_rew = []
        buf_done = []
        ep_returns = []

        with torch.no_grad():
            for _ in range(args.episodes_per_iter):
                sc = sample_training_scenario(train_rng)
                obs, mask = env.reset(sc)
                done = False
                ep_ret = 0.0
                while not done:
                    n_obs = _norm_obs(obs, obs_mean, obs_std)
                    x = torch.from_numpy(n_obs).unsqueeze(0)
                    m = torch.from_numpy(mask).unsqueeze(0)
                    logits, val = net_cpu(x, m)
                    dist = torch.distributions.Categorical(logits=logits)
                    act_t = dist.sample()
                    logp = dist.log_prob(act_t)

                    act = int(act_t.item())
                    next_obs, rew, done, _ = env.step(act)

                    buf_obs.append(n_obs)
                    buf_mask.append(mask)
                    buf_act.append(act)
                    buf_logp.append(float(logp.item()))
                    buf_val.append(float(val.item()))
                    buf_rew.append(rew)
                    buf_done.append(done)

                    ep_ret += rew
                    obs = next_obs
                    if not done:
                        mask = env.action_mask()
                ep_returns.append(ep_ret)
                total_episodes += 1

        n_steps = len(buf_rew)
        total_steps += n_steps

        # GAE (γ=1.0 sonlu ufuk, sıfır iskonto)
        adv = np.zeros(n_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(n_steps)):
            next_val = 0.0 if buf_done[t] else buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * next_val - buf_val[t]
            gae = delta + args.gamma * args.gae_lambda * (0.0 if buf_done[t] else gae)
            adv[t] = gae
        ret = adv + np.asarray(buf_val, dtype=np.float32)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.from_numpy(np.asarray(buf_obs, dtype=np.float32)).to(device)
        mask_t = torch.from_numpy(np.asarray(buf_mask, dtype=bool)).to(device)
        act_t = torch.from_numpy(np.asarray(buf_act, dtype=np.int64)).to(device)
        old_logp_t = torch.from_numpy(np.asarray(buf_logp, dtype=np.float32)).to(device)
        adv_t = torch.from_numpy(adv).to(device)
        ret_t = torch.from_numpy(ret).to(device)

        net.train()
        idxs = np.arange(n_steps)
        last_ent = 0.0
        in_critic_warmup = it <= args.critic_warmup
        for _ in range(args.ppo_epochs):
            np.random.shuffle(idxs)
            for start in range(0, n_steps, args.minibatch):
                mb = idxs[start:start + args.minibatch]
                logits, val = net(obs_t[mb], mask_t[mb])
                dist = torch.distributions.Categorical(logits=logits)
                entropy = dist.entropy().mean()
                vf_loss = 0.5 * ((val - ret_t[mb]) ** 2).mean()

                if in_critic_warmup:
                    # İlk birkaç iterasyonda yalnızca Critic'i çevrimiçi dağılıma alıştır
                    loss = args.vf_coef * vf_loss
                else:
                    new_logp = dist.log_prob(act_t[mb])
                    ratio = (new_logp - old_logp_t[mb]).exp()
                    surr1 = ratio * adv_t[mb]
                    surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv_t[mb]
                    pg_loss = -torch.min(surr1, surr2).mean()

                    with torch.no_grad():
                        ref_logits, _ = bc_ref_net(obs_t[mb], mask_t[mb])
                        ref_log_probs = torch.log_softmax(ref_logits, dim=-1)
                        ref_probs = torch.softmax(ref_logits, dim=-1)
                    cur_log_probs = torch.log_softmax(logits, dim=-1)
                    kl_per_act = torch.where(
                        mask_t[mb],
                        ref_probs * (ref_log_probs - cur_log_probs),
                        torch.zeros_like(ref_probs),
                    )
                    kl_anchor = kl_per_act.sum(dim=-1).mean()

                    loss = (
                        pg_loss
                        + args.vf_coef * vf_loss
                        + args.kl_coef * kl_anchor
                        - ent_coef * entropy
                    )

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 0.5)
                optimizer.step()
                last_ent = float(entropy.item())

        if it == 1 or it % args.eval_every == 0 or it == args.iterations:
            net_cpu.load_state_dict({k: v.detach().cpu() for k, v in net.state_dict().items()})
            ev = _evaluate_suite(net_cpu, val_scenarios, obs_mean, obs_std, val_baselines)
            score = ev["mean_cost_savings_vs_best_2d_pct"]
            elapsed = time.time() - t_start
            history.append({
                "iteration": it,
                "phase": "ppo_finetune",
                "episodes": total_episodes,
                "mean_return": round(float(np.mean(ep_returns)), 3),
                "entropy": round(last_ent, 3),
                "val_savings_vs_center_pct": ev["mean_cost_savings_vs_center_pct"],
                "val_savings_vs_best_2d_pct": ev["mean_cost_savings_vs_best_2d_pct"],
                "val_win_rate_2d_pct": ev["win_rate_vs_best_2d_pct"],
                "mean_step_climbs": ev["mean_step_climbs"],
            })
            mark = ""
            if score > best_score:
                best_score = score
                best_eval = ev
                best_iter = it
                mark = " ★ BEST"
                _save_checkpoint(net, args, obs_mean, obs_std, it, total_episodes, ev, device)
            print(
                f"Iter {it:>3}/{args.iterations} | ep {total_episodes:>5} | "
                f"vs_center {ev['mean_cost_savings_vs_center_pct']:+6.2f}% | "
                f"vs_2D_A* {ev['mean_cost_savings_vs_best_2d_pct']:+6.2f}% | "
                f"win2D {ev['win_rate_vs_best_2d_pct']:5.1f}% | "
                f"Δt {ev['mean_time_savings_vs_best_2d_min']:+5.2f}m | "
                f"step {ev['mean_step_climbs']:.2f} | "
                f"ent {last_ent:.2f} | {elapsed:.1f}s{mark}"
            )

    # En iyi kaydedilmiş modeli geri yükle ve Value-Guided Beam Search'ü ölç
    best_ckpt = torch.load(MODEL_FILE, map_location="cpu", weights_only=False)
    net_cpu.load_state_dict(best_ckpt["model_state"])
    beam_eval = _evaluate_beam_suite(
        net_cpu, val_scenarios, obs_mean, obs_std, val_baselines, limit=60
    )
    print(
        f"\n[BEAM DOĞRULAMA (60 rota)] vs_2D_A*={beam_eval['mean_cost_savings_vs_best_2d_pct']:+.2f}% | "
        f"win2D={beam_eval['win_rate_vs_best_2d_pct']:.1f}% | "
        f"Δt_2D={beam_eval['mean_time_savings_vs_best_2d_min']:+.2f}m "
        f"(tw={beam_eval['time_win_rate_vs_best_2d_pct']:.1f}%) | "
        f"step={beam_eval['mean_step_climbs']:.2f} | {beam_eval['avg_inference_ms']:.1f}ms"
    )

    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "name": "SkyOptimizer 4D RL Policy (BC Warm-Start + Action-Masked PPO)",
            "algorithm": "Behavior Cloning Warm-Start + Proximal Policy Optimization (PPO, γ=1.0, Action Masking)",
            "architecture": f"MLP {OBS_DIM}→{args.hidden}→{args.hidden}→{args.hidden // 2}→({NUM_ACTIONS}, 1)",
            "params": param_count,
            "obs_dim": OBS_DIM,
            "num_actions": NUM_ACTIONS,
            "ci_choices": list(CI_CHOICES),
            "ci_offsets": list(CI_OFFSETS),
            "device": str(device),
            "gpu_name": gpu_name,
            "bc_episodes": args.bc_episodes,
            "bc_epochs": args.bc_epochs,
            "iterations": args.iterations,
            "best_iteration": best_iter,
            "total_episodes": total_episodes,
            "total_steps": total_steps,
            "elapsed_sec": round(time.time() - t_start, 1),
        },
        "initial_validation": init_eval,
        "bc_validation": bc_eval,
        "best_validation": best_eval,
        "greedy_validation": best_eval,
        "beam_validation": beam_eval,
        "dp_upper_bound_vs_2d_pct": round(float(np.mean(dp_sav_2d)), 3),
        "dp_upper_bound_time_vs_2d_min": round(float(np.mean(dp_time_2d)), 2),
        "history": history,
        "notes": [
            "Eşit koşullar doğrulaması: 4B RL ajanı aynı 7 şeritli koridorda ve aynı FCOM kalkış ağırlık-irtifa zarfında çalışan global optimal Statik 2B Fizik (sabit irtifa + sabit CI) ile kıyaslanır.",
            "Ajan yatay şerit (7 koridor), dikey irtifa / step-climb (3 katman) ve 5 kademeli dinamik Cost Index ofseti (−25/0/+30/+80/+150) kararlarını bizzat verir; yakıt yandıkça açılan üst FL'lere step-climb yapar.",
            "OpenAP fizik motoru doğru havacılık birimlerinde (kt, ft, kg, NM→km menzil hesabı), FCOM transonik dalga sürüklemesi (M_dd ≈ 1.018×nominal) ve Eurocontrol MTOW ölçekli zaman maliyetiyle ($18–$110/dk) çalışır; kısıtlı hava sahası ve ağırlık tavanı action masking ile zorlanır.",
            "Doğrulama kümesi eğitimde görülmemiş 200 rastgele küresel rota, 3B GFS+jet-stream alanı ve kullanıcı ağırlığından oluşur.",
        ],
    }
    METRICS_FILE.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[TAMAMLANDI] Model: {MODEL_FILE}")
    print(f"[METRİK]     {METRICS_FILE}")
    print(json.dumps(best_eval, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="4B RL (BC+PPO) uçuş optimizatörü eğitimi")
    parser.add_argument("--bc-episodes", type=int, default=3000)
    parser.add_argument("--bc-epochs", type=int, default=30)
    parser.add_argument("--bc-lr", type=float, default=1e-3)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--episodes-per-iter", type=int, default=96)
    parser.add_argument("--val-episodes", type=int, default=200)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr", type=float, default=6e-5)
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.98)
    parser.add_argument("--clip-eps", type=float, default=0.12)
    parser.add_argument("--vf-coef", type=float, default=0.5)
    parser.add_argument("--kl-coef", type=float, default=0.03)
    parser.add_argument("--critic-warmup", type=int, default=6)
    parser.add_argument("--ent-start", type=float, default=0.002)
    parser.add_argument("--ent-end", type=float, default=0.0004)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch", type=int, default=256)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
