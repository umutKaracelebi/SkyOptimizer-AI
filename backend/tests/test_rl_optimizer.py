"""4B Pekiştirmeli Öğrenme (PPO) ortamı, fizik değerlendirici ve planlayıcı testleri."""

import math
import random

import numpy as np

from ml.flight_env import (
    NUM_ACTIONS,
    OBS_DIM,
    Flight4DEnv,
    build_real_scenario,
    decode_action,
    encode_action,
    sample_training_scenario,
)
from optimization.performance import get_performance
from optimization.rl_planner import plan_route_rl
from optimization import rl_policy as rp
from services.airport_service import get_airport


def test_action_encode_decode_roundtrip():
    for a in range(NUM_ACTIONS):
        dl, da, ci = decode_action(a)
        assert encode_action(dl, da, ci) == a


def test_flight_4d_env_rollout_and_masking():
    rng = random.Random(123)
    sc = sample_training_scenario(rng)
    env = Flight4DEnv(scenario=sc, seed=123)
    obs, mask = env.reset(sc)

    assert obs.shape == (OBS_DIM,)
    assert np.all(np.isfinite(obs))
    assert mask.shape == (NUM_ACTIONS,)
    assert mask.any()

    steps = 0
    done = False
    while not done:
        valid = np.flatnonzero(mask)
        act = int(valid[0])
        obs, rew, done, info = env.step(act)
        assert math.isfinite(rew)
        assert np.all(np.isfinite(obs))
        if not done:
            mask = env.action_mask()
            assert mask.any()
        steps += 1

    assert steps == sc.num_steps
    assert info["total_fuel_kg"] > 0
    assert info["total_time_min"] > 0
    assert info["total_dist_nm"] >= sc.total_dist_nm * 0.98


def test_evaluate_route_4d_handles_step_climb_and_dynamic_ci():
    perf = get_performance("B738")
    segments = [
        {"distance_nm": 250.0, "headwind_kts": 20.0, "altitude_ft": 30000.0, "level_mb": 300, "cost_index": 35.0},
        {"distance_nm": 250.0, "headwind_kts": -15.0, "altitude_ft": 34000.0, "level_mb": 250, "cost_index": 10.0},
        {"distance_nm": 250.0, "headwind_kts": -30.0, "altitude_ft": 39000.0, "level_mb": 200, "cost_index": 100.0},
        {"distance_nm": 250.0, "headwind_kts": -10.0, "altitude_ft": 39000.0, "level_mb": 200, "cost_index": 35.0},
    ]
    prof = perf.evaluate_route_4d(segments)
    assert prof["fuel_kg"] > 0
    assert prof["time_min"] > 0
    assert prof["step_changes"] == 2
    assert prof["initial_altitude_ft"] == 30000.0
    assert prof["final_altitude_ft"] == 39000.0
    assert len(prof["altitude_profile"]) == 4


def test_build_real_scenario_for_ltfm_egll():
    origin = get_airport("LTFM")
    dest = get_airport("EGLL")
    sc = build_real_scenario(
        origin=origin,
        destination=dest,
        aircraft_type="A321",
        wind_levels={300: {(45.0, 15.0): {"speed": 45.0, "dir": 270.0}}},
        weights={"fuel": 0.4, "time": 0.35, "co2": 0.25},
        avoid_airspace=True,
    )
    assert sc.num_steps >= 8
    assert sc.grid_coords is not None
    assert len(sc.grid_coords) == sc.num_steps


def test_rl_planner_handles_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(rp, "MODEL_FILE", tmp_path / "missing_rl.pt")
    rp.reset_rl_policy_cache()
    origin = get_airport("LTFM")
    dest = get_airport("EGLL")
    out = plan_route_rl(
        origin=origin,
        destination=dest,
        aircraft_type="B738",
        wind_levels={},
        weights={"fuel": 0.4, "time": 0.35, "co2": 0.25},
    )
    assert out["available"] is False
    rp.reset_rl_policy_cache()


def test_real_scenario_headwind_observation_matches_step():
    """build_real_scenario gözlem rüzgârı aynı şerit adım rüzgârıyla tutarlı olmalı (sıfır 60° sapma)."""
    origin = get_airport("LFPG")
    dest = get_airport("KJFK")
    # Sabit 70 kt batı rüzgârı
    wmap = {(45.0, -30.0): {"speed": 70.0, "dir": 270.0}}
    sc = build_real_scenario(
        origin=origin,
        destination=dest,
        aircraft_type="B77W",
        wind_levels={300: wmap, 250: wmap, 200: wmap},
        weights={"fuel": 0.4, "time": 0.35, "co2": 0.25},
        avoid_airspace=False,
    )
    env = Flight4DEnv(scenario=sc)
    env.reset(sc)
    for st in range(1, sc.num_steps - 1):
        for lane in range(7):
            obs_hw = float(sc.headwind[st, lane, 2])
            step_hw = env._segment_headwind_kts(st, lane, lane, 2)
            assert abs(obs_hw - step_hw) < 1e-3, f"step={st}, lane={lane}: obs={obs_hw}, step={step_hw}"


def test_smooth_return_mask_prevents_last_step_teleport():
    """Yumuşak dönüş maskesi son adımdan önce |lane - CENTER_LANE| <= 1 olmasını zorunlu kılmalı."""
    from ml.flight_env import CENTER_LANE

    rng = random.Random(77)
    for _ in range(10):
        sc = sample_training_scenario(rng)
        env = Flight4DEnv(scenario=sc, seed=77)
        _, mask = env.reset(sc)
        done = False
        while not done:
            valid = np.flatnonzero(mask)
            # Kasıtlı olarak merkezden en uzağa iten geçerli aksiyonu seç
            act = int(valid[0])
            _, _, done, _ = env.step(act)
            if not done:
                rem_after_prev = (sc.num_steps - 1) - (env.step_idx - 1)
                assert abs(env.lane - CENTER_LANE) <= rem_after_prev
                mask = env.action_mask()
        assert env.lane == CENTER_LANE


def test_equal_conditions_rl_independent_beats_or_ties_static_2d():
    """Ortak koridorda bağımsız 4B RL, Statik 2B Fizik skorunu geçmeli veya eşitlemeli."""
    import asyncio
    from ml.benchmark_optimizer import wind_maps
    from services.route_planner import plan_route

    rp.reset_rl_policy_cache()
    origin = get_airport("LFPG")
    dest = get_airport("KJFK")
    wm = wind_maps(origin, dest, scale=1.0)
    res = asyncio.run(
        plan_route(
            "LFPG", "KJFK",
            aircraft_type="B77W",
            wind_levels=wm,
            with_weather=False,
            record=False,
        )
    )
    assert "error" not in res
    assert res["comparison_basis"]["equal_conditions"] is True
    assert res["rl_agent"]["available"] is True
    assert res["savings"]["vs_static_physics_score_percent"] >= -1e-6


def test_4d_rl_beats_static_2d_in_both_time_and_cost():
    """5 kademeli dinamik CI ve M_dd aerodinamiğiyle 4B RL, Statik 2B'yi hem süre hem skorda geçmeli."""
    import asyncio
    from ml.benchmark_optimizer import wind_maps
    from ml.flight_env import CI_OFFSETS
    from services.route_planner import plan_route

    assert len(CI_OFFSETS) == 5
    assert NUM_ACTIONS == 45
    assert OBS_DIM == 101

    rp.reset_rl_policy_cache()
    for orig, dest, ac, min_time_gain in (
        ("LFPG", "KJFK", "B77W", 5.0),
        ("LTFM", "EGLL", "A321", 3.0),
    ):
        origin = get_airport(orig)
        dest_ap = get_airport(dest)
        wm = wind_maps(origin, dest_ap, scale=1.0)
        res = asyncio.run(
            plan_route(
                orig, dest,
                aircraft_type=ac,
                wind_levels=wm,
                with_weather=False,
                record=False,
            )
        )
        assert "error" not in res
        assert res["savings"]["vs_static_physics_score_percent"] > 0.0
        assert res["savings"]["vs_static_physics_time_min"] >= min_time_gain, (
            f"{orig}-{dest} {ac}: expected >= {min_time_gain} min time gain, "
            f"got {res['savings']['vs_static_physics_time_min']}"
        )


