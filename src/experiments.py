"""Protocoles expérimentaux : ajustement sur validation, benchmark apparié, sensibilité, figures et rapport.

Règles de rigueur scientifique appliquées :
- Les poids MPC de B et C sont ajustés uniquement sur les épisodes de validation
  avec exactement le même budget et la même grille candidate.
- Le benchmark apparié utilise 10 épisodes de test avec météo, stocks initiaux et
  bruits de capteurs strictement identiques entre A, B et C.
- Aucune affirmation de significativité statistique n'est formulée sur 10 épisodes ;
  les différences appariées (C-B, B-A, C-A) sont rapportées en moyenne ± écart-type.
- Le rapport de synthèse est généré dynamiquement à partir des CSV avec une
  formulation conditionnelle reflétant fidèlement les mesures observées.
"""

from __future__ import annotations

from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Tuple
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.controllers import (
    AdaptiveXGBoostMPC,
    BaseController,
    BaseMPCController,
    HysteresisController,
    MPCWeights,
    NominalPhysicsMPC,
    OraclePhysicsMPC,
    XGBoostMPC,
    build_shared_mpc_components,
)
from src.weather_safi import load_safi_weather_sequence
from src.simulator import (
    EpisodePerturbations,
    HydrologicalSimulator,
    WeatherSequence,
    ZoneConfig,
    build_zones_from_config,
    generate_weather_sequence,
)


def _run_single_episode(
    controller: BaseController,
    sim: HydrologicalSimulator,
    seed: int,
    episode_hours: int,
    initial_saturation: np.ndarray,
    weather: WeatherSequence,
    record_trajectory: bool = False,
    measure_ram: bool = False,
) -> Dict[str, Any]:
    """Exécute un épisode complet pour un contrôleur donné et collecte toutes les métriques."""
    controller.reset()
    obs = sim.reset(
        seed=seed,
        episode_hours=episode_hours,
        initial_saturation=initial_saturation,
        weather=weather,
    )

    n_zones = sim.n_zones
    dt_h = sim.dt_hours
    l_per_m3 = sim.l_per_m3
    areas = np.array([z.area_m2 for z in sim.zones], dtype=np.float64)
    theta_stress = np.array([z.theta_stress for z in sim.zones], dtype=np.float64)
    theta_cc = np.array([z.theta_cc for z in sim.zones], dtype=np.float64)

    water_zone_liters = np.zeros(n_zones, dtype=np.float64)
    drainage_zone_mm = np.zeros(n_zones, dtype=np.float64)
    stress_hours_zone = np.zeros(n_zones, dtype=np.float64)
    stress_deficit_zone = np.zeros(n_zones, dtype=np.float64)
    excess_hours_zone = np.zeros(n_zones, dtype=np.float64)

    pump_switches = 0
    valve_switches = 0
    prev_action = 0

    latencies_ms: List[float] = []
    horizon = int(sim.config["controllers"]["mpc"]["horizon_hours"])
    pred_records: List[Tuple[int, np.ndarray]] = []
    theta_true_series = np.zeros((episode_hours + 1, n_zones), dtype=np.float64)

    traj_rows: List[Dict[str, Any]] = []

    peak_bytes = 0
    if measure_ram:
        tracemalloc.start()
    try:
        for t in range(episode_hours):
            t0 = time.perf_counter()
            action = controller.select_action(obs)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

            if t > 0:
                if (action > 0) != (prev_action > 0):
                    pump_switches += 1
                if action != prev_action:
                    valve_switches += 1
            prev_action = action

            if isinstance(controller, BaseMPCController) and controller.last_best_predicted_theta is not None:
                pred_records.append((t, controller.last_best_predicted_theta.copy()))

            next_obs, info, done = sim.step(action)
            if t == 0:
                theta_true_series[0] = info["theta_prev_true"]
            theta_true_series[t + 1] = info["theta_true"]

            water_zone_liters += info["V_liters"]
            drainage_zone_mm += info["D_true"]

            th_true = info["theta_true"]
            stress_hours_zone += (th_true < theta_stress).astype(np.float64) * dt_h
            stress_deficit_zone += np.maximum(0.0, theta_stress - th_true) * dt_h
            excess_hours_zone += (th_true > theta_cc).astype(np.float64) * dt_h

            if record_trajectory:
                row: Dict[str, Any] = {
                    "t": t,
                    "hour": int(obs["hour"]),
                    "action": int(action),
                    "P_eff_true": float(info["P_eff_true"]),
                    "T_air_meas": float(obs["T_air_meas"]),
                    "RH_air_meas": float(obs["RH_air_meas"]),
                }
                for z_idx in range(n_zones):
                    row[f"theta_true_z{z_idx + 1}"] = float(th_true[z_idx])
                    row[f"theta_meas_z{z_idx + 1}"] = float(next_obs["theta_meas"][z_idx])
                    row[f"i_net_z{z_idx + 1}"] = float(info["I_net"][z_idx])
                traj_rows.append(row)

            obs = next_obs
            if done:
                break

        if measure_ram:
            _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if measure_ram:
            tracemalloc.stop()

    s_final_mm = info["S_true"].copy()
    s_final_m3 = s_final_mm * areas / l_per_m3
    water_zone_m3 = water_zone_liters / l_per_m3
    drainage_zone_m3 = drainage_zone_mm * areas / l_per_m3

    # Erreur de prédiction en ligne sur horizons h = 1..6 face à theta_true
    online_sq_errs = [[] for _ in range(horizon)]
    online_abs_errs = [[] for _ in range(horizon)]
    for t_start, pred_mat in pred_records:
        for h_idx in range(horizon):
            t_target = t_start + h_idx + 1
            if t_target <= episode_hours:
                err = pred_mat[h_idx] - theta_true_series[t_target]
                online_abs_errs[h_idx].extend(np.abs(err).tolist())
                online_sq_errs[h_idx].extend((err ** 2).tolist())

    online_mae_h = [float(np.mean(errs)) if errs else np.nan for errs in online_abs_errs]
    online_rmse_h = [float(np.sqrt(np.mean(errs))) if errs else np.nan for errs in online_sq_errs]

    fallback_freq_pct = 0.0
    if isinstance(controller, BaseMPCController) and controller.total_steps > 0:
        fallback_freq_pct = 100.0 * controller.fallback_count / controller.total_steps

    return {
        "water_total_m3": float(np.sum(water_zone_m3)),
        "water_zone_m3": water_zone_m3,
        "stress_hours_total": float(np.sum(stress_hours_zone)),
        "stress_hours_zone": stress_hours_zone,
        "stress_deficit_total": float(np.sum(stress_deficit_zone)),
        "stress_deficit_zone": stress_deficit_zone,
        "excess_hours_total": float(np.sum(excess_hours_zone)),
        "excess_hours_zone": excess_hours_zone,
        "drainage_total_mm": float(np.sum(drainage_zone_mm)),
        "drainage_zone_mm": drainage_zone_mm,
        "drainage_total_m3": float(np.sum(drainage_zone_m3)),
        "drainage_zone_m3": drainage_zone_m3,
        "s_final_total_mm": float(np.sum(s_final_mm)),
        "s_final_zone_mm": s_final_mm,
        "s_final_total_m3": float(np.sum(s_final_m3)),
        "s_final_zone_m3": s_final_m3,
        "pump_switch_count": int(pump_switches),
        "valve_switch_count": int(valve_switches),
        "mean_step_latency_ms": float(np.mean(latencies_ms)) if latencies_ms else 0.0,
        "peak_ram_mb": float(peak_bytes / (1024.0 * 1024.0)),
        "fallback_freq_pct": float(fallback_freq_pct),
        "online_mae_h": online_mae_h,
        "online_rmse_h": online_rmse_h,
        "trajectory": pd.DataFrame(traj_rows) if record_trajectory else None,
    }


def tune_mpc_weights_on_validation(
    config: Dict[str, Any],
    xgb_model: Any,
    results_dir: Path,
) -> Tuple[MPCWeights, MPCWeights, pd.DataFrame]:
    """Ajuste les poids MPC de B et C sur les épisodes de validation uniquement (même budget)."""
    dcfg = config["dataset"]
    mcfg = config["controllers"]["mpc"]
    val_start, val_end = int(dcfg["val_episodes"][0]), int(dcfg["val_episodes"][1])
    val_ids = list(range(val_start, val_end + 1))

    eval_hours = int(mcfg["tuning_budget_eval_hours"])
    candidates = [MPCWeights.from_dict(c) for c in mcfg["tuning_candidates"]]
    mw = mcfg["tuning_metric_weights"]

    zones = build_zones_from_config(config)
    sim = HydrologicalSimulator(config)

    # Génération des épisodes de validation appariés
    val_scenarios: List[Tuple[int, np.ndarray, WeatherSequence]] = []
    sat_min = float(config["benchmark"]["initial_saturation_min"])
    sat_max = float(config["benchmark"]["initial_saturation_max"])
    for ep_id in val_ids:
        seed = int(config["global"]["random_seed"]) + int(dcfg["seed_offset"]) + ep_id
        rng = np.random.default_rng(seed)
        weather = generate_weather_sequence(eval_hours, config, rng)
        init_sat = rng.uniform(sat_min, sat_max, size=len(zones))
        val_scenarios.append((seed, init_sat, weather))

    rows: List[Dict[str, Any]] = []
    best_weights: Dict[str, MPCWeights] = {}

    for strategy_name in ["B_NominalPhysicsMPC", "C_XGBoostMPC"]:
        best_score = np.inf
        best_w = candidates[0]

        for idx, w in enumerate(candidates):
            shared = build_shared_mpc_components(zones, config, weights=w)
            if strategy_name == "B_NominalPhysicsMPC":
                ctrl: BaseMPCController = NominalPhysicsMPC(
                    zones, config, weights=w, shared_components=shared
                )
            else:
                ctrl = XGBoostMPC(
                    zones, config, xgb_model=xgb_model, weights=w, shared_components=shared
                )

            ep_metrics = []
            for seed, init_sat, weather in val_scenarios:
                res = _run_single_episode(ctrl, sim, seed, eval_hours, init_sat, weather)
                ep_metrics.append(res)

            mean_water = float(np.mean([r["water_total_m3"] for r in ep_metrics]))
            mean_stress = float(np.mean([r["stress_deficit_total"] for r in ep_metrics]))
            mean_excess = float(np.mean([r["excess_hours_total"] for r in ep_metrics]))
            mean_switch = float(np.mean([r["valve_switch_count"] for r in ep_metrics]))

            score = (
                float(mw["water_m3"]) * mean_water
                + float(mw["stress_deficit"]) * mean_stress
                + float(mw["excess_hours"]) * mean_excess
                + float(mw["switch_count"]) * mean_switch
            )
            rows.append(
                {
                    "strategy": strategy_name,
                    "candidate_idx": idx,
                    "w_water": w.w_water,
                    "w_stress": w.w_stress,
                    "w_excess": w.w_excess,
                    "w_switch": w.w_switch,
                    "val_water_m3": mean_water,
                    "val_stress_deficit": mean_stress,
                    "val_excess_hours": mean_excess,
                    "val_switch_count": mean_switch,
                    "validation_score": score,
                }
            )
            if score < best_score:
                best_score = score
                best_w = w

        best_weights[strategy_name] = best_w

    tuning_df = pd.DataFrame(rows)
    tuning_df.to_csv(results_dir / "validation_tuning.csv", index=False)
    return best_weights["B_NominalPhysicsMPC"], best_weights["C_XGBoostMPC"], tuning_df


def _generate_paired_episodes(
    n_episodes: int,
    episode_hours: int,
    seed_offset: int,
    sat_min: float,
    sat_max: float,
    config: Dict[str, Any],
    n_zones: int,
) -> List[Tuple[int, int, np.ndarray, WeatherSequence]]:
    """Prépare n_episodes scénarios appariés (seed, init_sat, weather) reproductibles."""
    episodes = []
    base_seed = int(config["global"]["random_seed"])
    for idx in range(n_episodes):
        seed = base_seed + seed_offset + idx
        rng = np.random.default_rng(seed)
        weather = generate_weather_sequence(episode_hours, config, rng)
        init_sat = rng.uniform(sat_min, sat_max, size=n_zones)
        episodes.append((idx, seed, init_sat, weather))
    return episodes


def run_paired_benchmark(
    config: Dict[str, Any],
    xgb_model: Any,
    weights_b: MPCWeights,
    weights_c: MPCWeights,
    results_dir: Path,
) -> Dict[str, Any]:
    """Exécute le benchmark apparié sur 10 épisodes de test et exporte les CSV."""
    bcfg = config["benchmark"]
    n_episodes = int(bcfg["n_episodes"])
    ep_hours = int(bcfg["episode_hours"])
    zones = build_zones_from_config(config)
    sim = HydrologicalSimulator(config)

    episodes = _generate_paired_episodes(
        n_episodes=n_episodes,
        episode_hours=ep_hours,
        seed_offset=int(bcfg["seed_offset"]),
        sat_min=float(bcfg["initial_saturation_min"]),
        sat_max=float(bcfg["initial_saturation_max"]),
        config=config,
        n_zones=len(zones),
    )

    # Objets partagés entre B et C pour la cohérence architecturale
    shared_b = build_shared_mpc_components(zones, config, weights=weights_b)
    shared_c = {
        "sequence_generator": shared_b["sequence_generator"],
        "forecaster": shared_b["forecaster"],
        "fallback_controller": shared_b["fallback_controller"],
    }

    controllers: Dict[str, BaseController] = {
        "A_Hysteresis": HysteresisController(zones, config),
        "B_NominalPhysicsMPC": NominalPhysicsMPC(
            zones, config, weights=weights_b, shared_components=shared_b
        ),
        "C_XGBoostMPC": XGBoostMPC(
            zones, config, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c
        ),
    }

    enable_oracle = bool(config["controllers"]["mpc"].get("enable_oracle", False))

    episode_rows: List[Dict[str, Any]] = []
    per_zone_raw: List[Dict[str, Any]] = []
    online_pred_rows: List[Dict[str, Any]] = []
    sample_trajectories: Dict[str, pd.DataFrame] = {}

    scalar_metrics = [
        "water_total_m3",
        "stress_hours_total",
        "stress_deficit_total",
        "excess_hours_total",
        "drainage_total_mm",
        "drainage_total_m3",
        "s_final_total_mm",
        "s_final_total_m3",
        "pump_switch_count",
        "valve_switch_count",
        "mean_step_latency_ms",
        "peak_ram_mb",
        "fallback_freq_pct",
    ]

    results_by_strat: Dict[str, List[Dict[str, Any]]] = {k: [] for k in controllers}
    if enable_oracle:
        results_by_strat["B_Oracle_Diagnostic"] = []

    for ep_idx, seed, init_sat, weather in episodes:
        record_traj = ep_idx == 0

        for strat_name, ctrl in controllers.items():
            res = _run_single_episode(
                ctrl,
                sim,
                seed,
                ep_hours,
                init_sat,
                weather,
                record_trajectory=record_traj,
                measure_ram=True,
            )
            results_by_strat[strat_name].append(res)
            if record_traj and res["trajectory"] is not None:
                sample_trajectories[strat_name] = res["trajectory"]

            ep_row = {"episode_idx": ep_idx, "strategy": strat_name}
            for m in scalar_metrics:
                ep_row[m] = res[m]
            episode_rows.append(ep_row)

            for z_idx, z in enumerate(zones):
                per_zone_raw.append(
                    {
                        "episode_idx": ep_idx,
                        "strategy": strat_name,
                        "zone_id": z.zone_id,
                        "zone_name": z.name,
                        "water_m3": float(res["water_zone_m3"][z_idx]),
                        "stress_hours": float(res["stress_hours_zone"][z_idx]),
                        "stress_deficit": float(res["stress_deficit_zone"][z_idx]),
                        "excess_hours": float(res["excess_hours_zone"][z_idx]),
                        "drainage_mm": float(res["drainage_zone_mm"][z_idx]),
                        "drainage_m3": float(res["drainage_zone_m3"][z_idx]),
                        "s_final_mm": float(res["s_final_zone_mm"][z_idx]),
                        "s_final_m3": float(res["s_final_zone_m3"][z_idx]),
                    }
                )

            if isinstance(ctrl, BaseMPCController):
                for h_idx, (mae_v, rmse_v) in enumerate(zip(res["online_mae_h"], res["online_rmse_h"])):
                    online_pred_rows.append(
                        {
                            "episode_idx": ep_idx,
                            "strategy": strat_name,
                            "horizon_h": h_idx + 1,
                            "mae": mae_v,
                            "rmse": rmse_v,
                        }
                    )

        if enable_oracle:
            oracle_ctrl = OraclePhysicsMPC(
                zones, config, true_weather=weather, weights=weights_b, shared_components=shared_b
            )
            res_or = _run_single_episode(oracle_ctrl, sim, seed, ep_hours, init_sat, weather)
            results_by_strat["B_Oracle_Diagnostic"].append(res_or)

    episodes_df = pd.DataFrame(episode_rows)
    episodes_df.to_csv(results_dir / "benchmark_episodes.csv", index=False)

    # Agrégation principale (A, B, C uniquement)
    main_strats = ["A_Hysteresis", "B_NominalPhysicsMPC", "C_XGBoostMPC"]
    main_df = episodes_df[episodes_df["strategy"].isin(main_strats)]

    summary_rows: List[Dict[str, Any]] = []
    for strat_name in main_strats:
        sub = main_df[main_df["strategy"] == strat_name]
        row_sum: Dict[str, Any] = {"strategy": strat_name, "n_episodes": len(sub)}
        for m in scalar_metrics:
            vals = sub[m].to_numpy(dtype=np.float64)
            row_sum[f"{m}_mean"] = float(np.mean(vals))
            row_sum[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row_sum)

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(results_dir / "benchmark_summary.csv", index=False)

    # Différences appariées C-B, B-A, C-A (moyenne ± écart-type, sans test de significativité)
    pairs = [
        ("C - B", "C_XGBoostMPC", "B_NominalPhysicsMPC"),
        ("B - A", "B_NominalPhysicsMPC", "A_Hysteresis"),
        ("C - A", "C_XGBoostMPC", "A_Hysteresis"),
    ]
    diff_rows: List[Dict[str, Any]] = []
    for label, s_left, s_right in pairs:
        df_l = main_df[main_df["strategy"] == s_left].sort_values("episode_idx").reset_index(drop=True)
        df_r = main_df[main_df["strategy"] == s_right].sort_values("episode_idx").reset_index(drop=True)
        for m in scalar_metrics:
            diffs = df_l[m].to_numpy(dtype=np.float64) - df_r[m].to_numpy(dtype=np.float64)
            diff_rows.append(
                {
                    "comparison": label,
                    "metric": m,
                    "mean_diff": float(np.mean(diffs)),
                    "std_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
                    "min_diff": float(np.min(diffs)),
                    "max_diff": float(np.max(diffs)),
                }
            )
    paired_df = pd.DataFrame(diff_rows)
    paired_df.to_csv(results_dir / "benchmark_paired_differences.csv", index=False)

    # Détail par zone (moyenne ± écart-type)
    pz_raw_df = pd.DataFrame(per_zone_raw)
    zone_metrics = [
        "water_m3",
        "stress_hours",
        "stress_deficit",
        "excess_hours",
        "drainage_mm",
        "drainage_m3",
        "s_final_mm",
        "s_final_m3",
    ]
    pz_rows: List[Dict[str, Any]] = []
    for (strat_name, z_id, z_name), grp in pz_raw_df.groupby(["strategy", "zone_id", "zone_name"], sort=True):
        z_row: Dict[str, Any] = {
            "strategy": strat_name,
            "zone_id": int(z_id),
            "zone_name": z_name,
        }
        for m in zone_metrics:
            vals = grp[m].to_numpy(dtype=np.float64)
            z_row[f"{m}_mean"] = float(np.mean(vals))
            z_row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        pz_rows.append(z_row)
    per_zone_df = pd.DataFrame(pz_rows)
    per_zone_df.to_csv(results_dir / "benchmark_per_zone.csv", index=False)

    # Prédiction en ligne h=1..6
    online_df_raw = pd.DataFrame(online_pred_rows)
    if not online_df_raw.empty:
        online_summary = (
            online_df_raw.groupby(["strategy", "horizon_h"], as_index=False)[["mae", "rmse"]]
            .mean()
        )
    else:
        online_summary = pd.DataFrame(columns=["strategy", "horizon_h", "mae", "rmse"])
    online_summary.to_csv(results_dir / "online_prediction_metrics.csv", index=False)

    return {
        "summary": summary_df,
        "paired_differences": paired_df,
        "per_zone": per_zone_df,
        "online_prediction": online_summary,
        "sample_trajectories": sample_trajectories,
    }


def _evaluate_controllers_on_sensitivity_scenarios(
    config: Dict[str, Any],
    controllers: Dict[str, BaseController],
    episodes: List[Tuple[int, int, np.ndarray, WeatherSequence]],
) -> pd.DataFrame:
    """Évalue un dictionnaire de contrôleurs sur les scénarios de sensibilité configurés."""
    scfg = config["sensitivity"]
    ep_hours = int(scfg["episode_hours"])
    n_episodes = len(episodes)
    rows: List[Dict[str, Any]] = []

    for scen_cfg in scfg["scenarios"]:
        scen_name = str(scen_cfg["name"])
        pert = EpisodePerturbations(
            name=scen_name,
            drainage_rate_override=float(scen_cfg["drainage_rate"]),
            kc_multiplier=float(scen_cfg["kc_multiplier"]),
            zr_multiplier=float(scen_cfg["zr_multiplier"]),
            noise_multiplier=float(scen_cfg["noise_multiplier"]),
        )
        sim = HydrologicalSimulator(config, perturbations=pert)

        for strat_name, ctrl in controllers.items():
            ep_res = [
                _run_single_episode(ctrl, sim, seed, ep_hours, init_sat, weather)
                for _, seed, init_sat, weather in episodes
            ]
            row: Dict[str, Any] = {"scenario": scen_name, "strategy": strat_name, "n_episodes": n_episodes}
            for m in [
                "water_total_m3",
                "stress_hours_total",
                "stress_deficit_total",
                "excess_hours_total",
                "drainage_total_m3",
                "s_final_total_m3",
                "valve_switch_count",
                "fallback_freq_pct",
            ]:
                vals = np.array([r[m] for r in ep_res], dtype=np.float64)
                row[f"{m}_mean"] = float(np.mean(vals))
                row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rows.append(row)

    return pd.DataFrame(rows)


def run_sensitivity_analysis(
    config: Dict[str, Any],
    xgb_model: Any,
    weights_b: MPCWeights,
    weights_c: MPCWeights,
    results_dir: Path,
) -> pd.DataFrame:
    """Analyse de sensibilité sur 5 épisodes appariés par scénario avec paramètres nominaux des contrôleurs."""
    scfg = config["sensitivity"]
    n_episodes = int(scfg["n_episodes"])
    ep_hours = int(scfg["episode_hours"])
    nominal_zones = build_zones_from_config(config)

    episodes = _generate_paired_episodes(
        n_episodes=n_episodes,
        episode_hours=ep_hours,
        seed_offset=int(scfg["seed_offset"]),
        sat_min=float(scfg["initial_saturation_min"]),
        sat_max=float(scfg["initial_saturation_max"]),
        config=config,
        n_zones=len(nominal_zones),
    )

    shared_b = build_shared_mpc_components(nominal_zones, config, weights=weights_b)
    shared_c = {
        "sequence_generator": shared_b["sequence_generator"],
        "forecaster": shared_b["forecaster"],
        "fallback_controller": shared_b["fallback_controller"],
    }

    # Les contrôleurs conservent STRICTEMENT leurs paramètres nominaux et le modèle n'est pas réentraîné
    controllers: Dict[str, BaseController] = {
        "A_Hysteresis": HysteresisController(nominal_zones, config),
        "B_NominalPhysicsMPC": NominalPhysicsMPC(
            nominal_zones, config, weights=weights_b, shared_components=shared_b
        ),
        "C_XGBoostMPC": XGBoostMPC(
            nominal_zones, config, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c
        ),
    }

    sens_df = _evaluate_controllers_on_sensitivity_scenarios(config, controllers, episodes)
    sens_df.to_csv(results_dir / "sensitivity_results.csv", index=False)

    # Évalue D_AdaptiveXGBoostMPC sur exactement les mêmes épisodes appariés
    ctrl_d: Dict[str, BaseController] = {
        "D_AdaptiveXGBoostMPC": AdaptiveXGBoostMPC(
            nominal_zones, config, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c
        )
    }
    sens_d_df = _evaluate_controllers_on_sensitivity_scenarios(config, ctrl_d, episodes)
    sens_adaptive_df = pd.concat([sens_df, sens_d_df], ignore_index=True)
    sens_adaptive_df.to_csv(results_dir / "sensitivity_adaptive_results.csv", index=False)
    return sens_df


def run_safi_real_weather_benchmark(
    config: Dict[str, Any],
    xgb_model: Any,
    weights_b: MPCWeights,
    weights_c: MPCWeights,
    results_dir: Path,
) -> pd.DataFrame:
    """Évalue A, B, C et D_Adaptive sur 30 jours de météo réelle de Safi (Maroc)."""
    safi_cfg = config["safi_real_weather"]
    n_days = int(safi_cfg["n_days"])
    ep_hours = n_days * 24
    weather_seq, _, weather_source = load_safi_weather_sequence(config)

    nominal_zones = build_zones_from_config(config)
    sim = HydrologicalSimulator(config)

    shared_b = build_shared_mpc_components(nominal_zones, config, weights=weights_b)
    shared_c = {
        "sequence_generator": shared_b["sequence_generator"],
        "forecaster": shared_b["forecaster"],
        "fallback_controller": shared_b["fallback_controller"],
    }
    controllers: Dict[str, BaseController] = {
        "A_Hysteresis": HysteresisController(nominal_zones, config),
        "B_NominalPhysicsMPC": NominalPhysicsMPC(
            nominal_zones, config, weights=weights_b, shared_components=shared_b
        ),
        "C_XGBoostMPC": XGBoostMPC(
            nominal_zones, config, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c
        ),
        "D_AdaptiveXGBoostMPC": AdaptiveXGBoostMPC(
            nominal_zones, config, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c
        ),
    }

    n_trials = int(config["sensitivity"]["n_episodes"])
    base_seed = int(config["global"]["random_seed"]) + int(safi_cfg["seed_offset"])
    sat_min = float(safi_cfg["initial_saturation_min"])
    sat_max = float(safi_cfg["initial_saturation_max"])

    paired_trials = []
    for idx in range(n_trials):
        seed = base_seed + idx
        rng = np.random.default_rng(seed)
        init_sat = rng.uniform(sat_min, sat_max, size=len(nominal_zones))
        paired_trials.append((seed, init_sat))

    scalar_metrics = [
        "water_total_m3",
        "stress_hours_total",
        "stress_deficit_total",
        "excess_hours_total",
        "drainage_total_m3",
        "s_final_total_m3",
        "valve_switch_count",
        "mean_step_latency_ms",
        "fallback_freq_pct",
    ]
    rows: List[Dict[str, Any]] = []
    for strat_name, ctrl in controllers.items():
        ep_res = [
            _run_single_episode(ctrl, sim, seed, ep_hours, init_sat, weather_seq)
            for seed, init_sat in paired_trials
        ]
        row: Dict[str, Any] = {
            "weather_source": weather_source,
            "strategy": strat_name,
            "n_episodes": n_trials,
        }
        for m in scalar_metrics:
            vals = np.array([r[m] for r in ep_res], dtype=np.float64)
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(row)

    safi_bench_df = pd.DataFrame(rows)
    safi_bench_df.to_csv(results_dir / "safi_real_weather_benchmark.csv", index=False)
    return safi_bench_df


def generate_figures(
    config: Dict[str, Any],
    sample_trajectories: Dict[str, pd.DataFrame],
    summary_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    importance_df: pd.DataFrame,
    sensitivity_df: pd.DataFrame,
    figures_dir: Path,
) -> List[Path]:
    """Génère les 5 figures scientifiques à 300 dpi avec légendes en français."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    zones = build_zones_from_config(config)
    saved: List[Path] = []

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    strat_labels = {
        "A_Hysteresis": "A : Hystérésis",
        "B_NominalPhysicsMPC": "B : MPC Physique",
        "C_XGBoostMPC": "C : MPC XGBoost",
    }
    strat_colors = {
        "A_Hysteresis": "#1f77b4",
        "B_NominalPhysicsMPC": "#2ca02c",
        "C_XGBoostMPC": "#d62728",
    }

    # Figure 1 : Trajectoires d'humidité et impulsions d'irrigation par zone (épisode test 0)
    fig, axes = plt.subplots(4, 1, figsize=(12, 11), sharex=True)
    max_plot_hours = min(240, int(config["benchmark"]["episode_hours"]))
    for z_idx, z in enumerate(zones):
        ax = axes[z_idx]
        ax.axhspan(z.theta_stress, z.theta_cc, color="#d4edda", alpha=0.55, label="Zone cible [stress, CC]")
        ax.axhline(z.theta_pfp, color="#7f7f7f", linestyle=":", linewidth=1.2, label="Point de flétrissement (PFP)")
        ax.axhline(z.theta_stress, color="#ff7f0e", linestyle="--", linewidth=1.1, label="Seuil de stress")
        ax.axhline(z.theta_cc, color="#17becf", linestyle="--", linewidth=1.1, label="Capacité au champ (CC)")

        for s_key in ["A_Hysteresis", "B_NominalPhysicsMPC", "C_XGBoostMPC"]:
            if s_key in sample_trajectories:
                df_t = sample_trajectories[s_key]
                df_sub = df_t[df_t["t"] < max_plot_hours]
                ax.plot(
                    df_sub["t"],
                    df_sub[f"theta_true_z{z.zone_id}"],
                    label=strat_labels[s_key],
                    color=strat_colors[s_key],
                    linewidth=1.6,
                )

        # Barres d'impulsion d'irrigation (stratégie C et pluie vraie) en axe secondaire
        ax2 = ax.twinx()
        if "C_XGBoostMPC" in sample_trajectories:
            df_c = sample_trajectories["C_XGBoostMPC"]
            df_c_sub = df_c[df_c["t"] < max_plot_hours]
            ax2.bar(
                df_c_sub["t"],
                df_c_sub[f"i_net_z{z.zone_id}"],
                color=strat_colors["C_XGBoostMPC"],
                alpha=0.25,
                width=0.9,
                label="Apport C (mm)",
            )
            ax2.bar(
                df_c_sub["t"],
                df_c_sub["P_eff_true"],
                color="#4a90e2",
                alpha=0.30,
                width=0.9,
                label="Pluie vraie (mm)",
            )
        ax2.set_ylabel("Lame (mm/h)")
        ax2.set_ylim(0, max(15.0, float(ax2.get_ylim()[1])))
        ax2.grid(False)

        ax.set_ylabel("Humidité θ (m³/m³)")
        ax.set_title(f"Parcelle {z.zone_id} : {z.name} (Zr={z.zr_mm:.0f} mm, Kc={z.kc:.2f})")
        if z_idx == 0:
            ax.legend(loc="upper right", ncol=3, fontsize=8)

    axes[-1].set_xlabel("Temps (heures, 10 premiers jours de l'épisode test n°0)")
    fig.suptitle("Figure 1 — Évolution comparée de l'humidité vraie du sol et impulsions d'irrigation", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    p1 = figures_dir / "fig1_trajectoires_zones.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    saved.append(p1)

    # Figure 2 : Comparaison eau vs stress vs drainage vs stock final S_final
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.8))
    metrics_fig2 = [
        ("water_total_m3", "Eau totale pompée (m³)"),
        ("stress_deficit_total", "Déficit de stress cumulé"),
        ("drainage_total_m3", "Drainage total (m³)"),
        ("s_final_total_m3", "Stock final S_final (m³)"),
    ]
    x_pos = np.arange(len(summary_df))
    labels_short = [strat_labels[s] for s in summary_df["strategy"]]
    colors_short = [strat_colors[s] for s in summary_df["strategy"]]

    for ax, (m_col, title) in zip(axes, metrics_fig2):
        means = summary_df[f"{m_col}_mean"].to_numpy()
        stds = summary_df[f"{m_col}_std"].to_numpy()
        ax.bar(x_pos, means, yerr=stds, capsize=5, color=colors_short, alpha=0.88)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["A", "B", "C"])
        ax.set_title(title)

    fig.suptitle("Figure 2 — Comparaison quantitative sur 10 épisodes appariés (moyenne ± écart-type)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p2 = figures_dir / "fig2_comparaison_benchmark.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    saved.append(p2)

    # Figure 3 : RMSE et R2 en fonction de l'horizon h = 1..6 (incluant Persistance)
    fig, (ax_rmse, ax_r2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ml_labels = {
        "Persistence": "Persistance",
        "LinearRegression": "Régression Linéaire",
        "DecisionTree": "Arbre de Décision",
        "RandomForest": "Forêt Aléatoire",
        "XGBoost": "XGBoost",
    }
    for m_name, grp in horizon_df.groupby("model", sort=False):
        grp_s = grp.sort_values("horizon_h")
        ls = "--" if m_name == "Persistence" else "-"
        lw = 2.2 if m_name in ("XGBoost", "Persistence") else 1.5
        ax_rmse.plot(grp_s["horizon_h"], grp_s["rmse"], marker="o", linestyle=ls, linewidth=lw, label=ml_labels.get(m_name, m_name))
        ax_r2.plot(grp_s["horizon_h"], grp_s["r2"], marker="o", linestyle=ls, linewidth=lw, label=ml_labels.get(m_name, m_name))

    ax_rmse.set_title("RMSE sur l'humidité vraie vs horizon")
    ax_rmse.set_xlabel("Horizon de prédiction h (heures)")
    ax_rmse.set_ylabel("RMSE (m³/m³)")
    ax_rmse.set_xticks([1, 2, 3, 4, 5, 6])
    ax_rmse.legend(fontsize=8)

    ax_r2.set_title("Coefficient R² sur l'humidité vraie vs horizon")
    ax_r2.set_xlabel("Horizon de prédiction h (heures)")
    ax_r2.set_ylabel("R²")
    ax_r2.set_xticks([1, 2, 3, 4, 5, 6])
    ax_r2.legend(fontsize=8)

    fig.suptitle("Figure 3 — Dégradation des prévisions récursives en boucle fermée (épisodes test)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p3 = figures_dir / "fig3_ml_horizons.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    saved.append(p3)

    # Figure 4 : Top-12 des importances de variables XGBoost
    top12 = importance_df.head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top12["feature"], top12["xgboost_importance"], color="#2b6cb0", alpha=0.9)
    ax.set_xlabel("Importance relative (gain XGBoost)")
    ax.set_ylabel("Variable d'entrée (capteurs virtuels & paramètres)")
    ax.set_title("Figure 4 — 12 variables les plus influentes du modèle XGBoost")
    fig.tight_layout()
    p4 = figures_dir / "fig4_feature_importance.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    saved.append(p4)

    # Figure 5 : Analyse de sensibilité (4 scénarios × 3 stratégies)
    def _plot_sensitivity_panel(
        df_src: pd.DataFrame,
        strats_list: List[str],
        labels_map: Dict[str, str],
        colors_map: Dict[str, str],
        suptitle_txt: str,
        out_path: Path,
    ) -> Path:
        fig_s, axes_s = plt.subplots(1, 3, figsize=(14, 4.8))
        scenarios_s = list(df_src["scenario"].unique())
        n_strats = len(strats_list)
        bar_w = 0.8 / max(1, n_strats)
        x_base = np.arange(len(scenarios_s))

        sens_panels = [
            ("water_total_m3", "Eau pompée (m³)"),
            ("stress_deficit_total", "Déficit de stress cumulé"),
            ("drainage_total_m3", "Drainage (m³)"),
        ]
        for ax_s, (col, title) in zip(axes_s, sens_panels):
            for s_idx, s_name in enumerate(strats_list):
                sub = df_src[df_src["strategy"] == s_name].set_index("scenario").loc[scenarios_s]
                offset = (s_idx - (n_strats - 1) / 2.0) * bar_w
                ax_s.bar(
                    x_base + offset,
                    sub[f"{col}_mean"].to_numpy(),
                    yerr=sub[f"{col}_std"].to_numpy(),
                    width=bar_w,
                    capsize=3,
                    label=labels_map[s_name],
                    color=colors_map[s_name],
                    alpha=0.88,
                )
            ax_s.set_xticks(x_base)
            ax_s.set_xticklabels(scenarios_s, rotation=18, ha="right", fontsize=8)
            ax_s.set_title(title)
        axes_s[0].legend(fontsize=8)
        fig_s.suptitle(suptitle_txt, fontsize=12)
        fig_s.tight_layout(rect=[0, 0, 1, 0.93])
        fig_s.savefig(out_path, dpi=300)
        plt.close(fig_s)
        return out_path

    p5 = _plot_sensitivity_panel(
        df_src=sensitivity_df,
        strats_list=["A_Hysteresis", "B_NominalPhysicsMPC", "C_XGBoostMPC"],
        labels_map=strat_labels,
        colors_map=strat_colors,
        suptitle_txt="Figure 5 — Robustesse sous perturbations physiques et bruit accru (5 épisodes appariés)",
        out_path=figures_dir / "fig5_analyse_sensibilite.png",
    )
    saved.append(p5)

    # Figure 6 : Robustesse avec stratégie adaptative D (EWMA + randomisation de domaine)
    adaptive_labels = {
        **strat_labels,
        "D_AdaptiveXGBoostMPC": "D : MPC XGBoost Adaptatif",
    }
    adaptive_colors = {
        **strat_colors,
        "D_AdaptiveXGBoostMPC": "#9467bd",
    }
    sens_adaptive_path = figures_dir.parent / "sensitivity_adaptive_results.csv"
    if sens_adaptive_path.exists():
        sens_ad_df = pd.read_csv(sens_adaptive_path)
        p6 = _plot_sensitivity_panel(
            df_src=sens_ad_df,
            strats_list=[
                "A_Hysteresis",
                "B_NominalPhysicsMPC",
                "C_XGBoostMPC",
                "D_AdaptiveXGBoostMPC",
            ],
            labels_map=adaptive_labels,
            colors_map=adaptive_colors,
            suptitle_txt="Figure 6 — Robustesse comparée incluant D (MPC XGBoost Adaptatif EWMA)",
            out_path=figures_dir / "fig6_adaptive_robustness.png",
        )
        saved.append(p6)

    return saved


def _describe_paired_comparison(
    mean_diff: float,
    std_diff: float,
    lower_is_better: bool,
    metric_label: str,
) -> str:
    """Formule un constat conditionnel neutre sans sur-interprétation statistique."""
    tol = 0.1 * std_diff if std_diff > 0 else 1e-6
    if abs(mean_diff) <= tol:
        return f"{metric_label} : aucune différence nette observée (écart moyen {mean_diff:+.3f} ± {std_diff:.3f})."
    improved = (mean_diff < 0) if lower_is_better else (mean_diff > 0)
    verdict = "amélioration moyenne observée" if improved else "dégradation moyenne observée"
    return f"{metric_label} : {verdict} ({mean_diff:+.3f} ± {std_diff:.3f})."


def generate_french_report(
    config: Dict[str, Any],
    results_dir: Path,
    weights_b: MPCWeights,
    weights_c: MPCWeights,
) -> Path:
    """Génère results/rapport_synthese.md exclusivement à partir des fichiers CSV produits."""
    ml_metrics = pd.read_csv(results_dir / "ml_metrics.csv")
    ml_horizon = pd.read_csv(results_dir / "ml_horizon_metrics.csv")
    bench_sum = pd.read_csv(results_dir / "benchmark_summary.csv")
    paired_df = pd.read_csv(results_dir / "benchmark_paired_differences.csv")
    sens_df = pd.read_csv(results_dir / "sensitivity_results.csv")
    online_df = pd.read_csv(results_dir / "online_prediction_metrics.csv")

    def _get_diff(comp: str, metric: str) -> Tuple[float, float]:
        sub = paired_df[(paired_df["comparison"] == comp) & (paired_df["metric"] == metric)]
        if sub.empty:
            return 0.0, 0.0
        return float(sub["mean_diff"].iloc[0]), float(sub["std_diff"].iloc[0])

    # Constats conditionnels C vs B calculés directement depuis les CSV
    c_b_water = _get_diff("C - B", "water_total_m3")
    c_b_stress = _get_diff("C - B", "stress_deficit_total")
    c_b_drain = _get_diff("C - B", "drainage_total_m3")
    c_b_sfinal = _get_diff("C - B", "s_final_total_m3")
    c_b_switch = _get_diff("C - B", "valve_switch_count")

    # Comparaison globale entre XGBoost et Persistance sur h=1 et h=6
    xgb_h1 = ml_horizon[(ml_horizon["model"] == "XGBoost") & (ml_horizon["horizon_h"] == 1)]
    pers_h1 = ml_horizon[(ml_horizon["model"] == "Persistence") & (ml_horizon["horizon_h"] == 1)]
    xgb_h6 = ml_horizon[(ml_horizon["model"] == "XGBoost") & (ml_horizon["horizon_h"] == 6)]
    pers_h6 = ml_horizon[(ml_horizon["model"] == "Persistence") & (ml_horizon["horizon_h"] == 6)]

    xgb_h1_rmse = float(xgb_h1["rmse"].iloc[0])
    pers_h1_rmse = float(pers_h1["rmse"].iloc[0])
    xgb_h6_rmse = float(xgb_h6["rmse"].iloc[0])
    pers_h6_rmse = float(pers_h6["rmse"].iloc[0])

    ml_verdict_h1 = (
        "inférieure (meilleure)" if xgb_h1_rmse < pers_h1_rmse else "supérieure ou égale (moins bonne)"
    )
    ml_verdict_h6 = (
        "inférieure (meilleure)" if xgb_h6_rmse < pers_h6_rmse else "supérieure ou égale (moins bonne)"
    )

    lines: List[str] = [
        "# Rapport de synthèse — Système intelligent d'irrigation multi-zones (ML + MPC)",
        "",
        "## 1. Contexte et hypothèse de capteurs virtuels",
        "",
        "Ce rapport synthétise les résultats expérimentaux reproductibles du banc de simulation",
        "pour le projet de fin d'études (Mécatronique et IA, EST Safi). Conformément à la",
        "spécification d'acquisition virtuelle, les contrôleurs et modèles d'apprentissage",
        "n'observent **que** la température d'air bruitée (`T_air_meas`), l'humidité relative",
        "bruitée (`RH_air_meas`), l'humidité volumique mesurée par parcelle (`theta_meas[0..3]`),",
        "et les commandes appliquées (`action`, `I_net`). Les grandeurs internes vraies",
        "(`S_true`, `ET0_true`, `P_eff_true`, rayonnement solaire) restent strictement cachées.",
        "",
        "## 2. Performance des modèles d'apprentissage automatique (épisodes de test 25–29)",
        "",
        f"À horizon `h = 1 h`, la RMSE de `XGBoost` sur l'humidité vraie vaut **{xgb_h1_rmse:.5f}**",
        f"contre **{pers_h1_rmse:.5f}** pour la référence de persistance (performance {ml_verdict_h1}).",
        f"À horizon `h = 6 h` en déroulement récursif avec le prédicteur léger T/RH, la RMSE",
        f"de `XGBoost` est de **{xgb_h6_rmse:.5f}** contre **{pers_h6_rmse:.5f}** pour la persistance",
        f"(performance {ml_verdict_h6}).",
        "",
        "| Modèle | Cible | MAE | RMSE | R² |",
        "|---|---|---:|---:|---:|",
    ]
    for _, r in ml_metrics.iterrows():
        lines.append(
            f"| {r['model']} | {r['target']} | {r['mae']:.5f} | {r['rmse']:.5f} | {r['r2']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Résultats du benchmark apparié (10 épisodes de test × 720 h)",
            "",
            f"- Poids sélectionnés sur validation pour B : `w_water={weights_b.w_water}`, "
            f"`w_stress={weights_b.w_stress}`, `w_excess={weights_b.w_excess}`, `w_switch={weights_b.w_switch}`.",
            f"- Poids sélectionnés sur validation pour C : `w_water={weights_c.w_water}`, "
            f"`w_stress={weights_c.w_stress}`, `w_excess={weights_c.w_excess}`, `w_switch={weights_c.w_switch}`.",
            "",
            "| Stratégie | Eau (m³) | Stress (h) | Déficit stress | Excès (h) | Drainage (m³) | S_final (m³) | Commutations vanne | Latence (ms) | Repli (%) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in bench_sum.iterrows():
        lines.append(
            f"| {r['strategy']} "
            f"| {r['water_total_m3_mean']:.2f} ± {r['water_total_m3_std']:.2f} "
            f"| {r['stress_hours_total_mean']:.1f} ± {r['stress_hours_total_std']:.1f} "
            f"| {r['stress_deficit_total_mean']:.2f} ± {r['stress_deficit_total_std']:.2f} "
            f"| {r['excess_hours_total_mean']:.1f} ± {r['excess_hours_total_std']:.1f} "
            f"| {r['drainage_total_m3_mean']:.2f} ± {r['drainage_total_m3_std']:.2f} "
            f"| {r['s_final_total_m3_mean']:.2f} ± {r['s_final_total_m3_std']:.2f} "
            f"| {r['valve_switch_count_mean']:.1f} ± {r['valve_switch_count_std']:.1f} "
            f"| {r['mean_step_latency_ms_mean']:.2f} ± {r['mean_step_latency_ms_std']:.2f} "
            f"| {r['fallback_freq_pct_mean']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### Différences appariées (C − B) et lecture honnête",
            "",
            "Avec seulement **10 épisodes appariés**, aucune revendication de significativité",
            "statistique n'est formulée. Les écarts appariés sont présentés en `moyenne ± écart-type` :",
            "",
            f"- {_describe_paired_comparison(c_b_water[0], c_b_water[1], True, 'Eau soutirée (C - B, m³)')}",
            f"- {_describe_paired_comparison(c_b_stress[0], c_b_stress[1], True, 'Déficit de stress cumulé (C - B)')}",
            f"- {_describe_paired_comparison(c_b_drain[0], c_b_drain[1], True, 'Drainage profond (C - B, m³)')}",
            f"- {_describe_paired_comparison(c_b_sfinal[0], c_b_sfinal[1], False, 'Stock final S_final (C - B, m³)')}",
            f"- {_describe_paired_comparison(c_b_switch[0], c_b_switch[1], True, 'Commutations de vannes (C - B)')}",
            "",
            "La vérification conjointe de `S_final` permet d'éviter qu'un assèchement du sol en fin",
            "d'épisode ne soit interprété à tort comme une économie d'eau réelle.",
            "",
            "| Comparaison | Métrique | Écart moyen ± écart-type | Min | Max |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, r in paired_df.iterrows():
        if r["metric"] in {
            "water_total_m3",
            "stress_deficit_total",
            "drainage_total_m3",
            "s_final_total_m3",
            "valve_switch_count",
        }:
            lines.append(
                f"| {r['comparison']} | {r['metric']} | {r['mean_diff']:+.3f} ± {r['std_diff']:.3f} | {r['min_diff']:+.3f} | {r['max_diff']:+.3f} |"
            )

    if not online_df.empty:
        lines.extend(
            [
                "",
                "### Précision de prédiction en ligne des contrôleurs MPC (h = 1..6)",
                "",
                "| Stratégie | Horizon (h) | MAE en ligne | RMSE en ligne |",
                "|---|---:|---:|---:|",
            ]
        )
        for _, r in online_df.iterrows():
            lines.append(
                f"| {r['strategy']} | {int(r['horizon_h'])} | {r['mae']:.5f} | {r['rmse']:.5f} |"
            )

    lines.extend(
        [
            "",
            "## 4. Analyse de sensibilité (paramètres nominaux maintenus)",
            "",
            "| Scénario | Stratégie | Eau (m³) | Déficit stress | Drainage (m³) | S_final (m³) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in sens_df.iterrows():
        lines.append(
            f"| {r['scenario']} | {r['strategy']} "
            f"| {r['water_total_m3_mean']:.2f} ± {r['water_total_m3_std']:.2f} "
            f"| {r['stress_deficit_total_mean']:.2f} ± {r['stress_deficit_total_std']:.2f} "
            f"| {r['drainage_total_m3_mean']:.2f} ± {r['drainage_total_m3_std']:.2f} "
            f"| {r['s_final_total_m3_mean']:.2f} ± {r['s_final_total_m3_std']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 5. Limites : simulation vs terrain",
            "",
            "- **Données synthétiques** : les séries météorologiques et hydriques de base proviennent d'un générateur stochastique et d'un proxy simplifié d'ET0 (complétés en section 7 par 30 jours de données Safi).",
            "- **Hydrologie simplifiée** : modèle réservoir monocouche à paramètres homogènes par parcelle, sans ruissellement de surface, remontée capillaire ni hétérogénéité spatiale.",
            "- **Hypothèse de drainage instantané** : au régime nominal (`drainage_rate = 1.0`), tout excédent au-dessus de la capacité au champ draine dans l'heure ; la sensibilité `Drainage_Lent` (`0.35`) montre l'impact de cet écart.",
            "- **Capteurs virtuels** : les humidités `theta_meas[0..3]` en simulation sont bruitées ; le banc HIL ESP-32S connecte une sonde réelle en Zone 1 tout en gardant les Zones 2–4 virtuelles.",
            "- **Absence de validation terrain** : aucune campagne expérimentale agronomique réelle n'a été menée dans le cadre de ce travail.",
            "- **Aucune revendication de rendement agricole** : le modèle ne simule ni la biomasse ni le rendement final des cultures.",
        ]
    )

    sens_ad_path = results_dir / "sensitivity_adaptive_results.csv"
    if sens_ad_path.exists():
        sens_ad = pd.read_csv(sens_ad_path)
        sp_c = sens_ad[(sens_ad["scenario"] == "Sol_Perturbe") & (sens_ad["strategy"] == "C_XGBoostMPC")]
        sp_d = sens_ad[(sens_ad["scenario"] == "Sol_Perturbe") & (sens_ad["strategy"] == "D_AdaptiveXGBoostMPC")]
        sp_b = sens_ad[(sens_ad["scenario"] == "Sol_Perturbe") & (sens_ad["strategy"] == "B_NominalPhysicsMPC")]

        lines.extend(
            [
                "",
                "## 6. Adaptation en ligne (`D_AdaptiveXGBoostMPC`) et randomisation de domaine",
                "",
            ]
        )
        if not sp_c.empty and not sp_d.empty and not sp_b.empty:
            c_st = float(sp_c["stress_deficit_total_mean"].iloc[0])
            d_st = float(sp_d["stress_deficit_total_mean"].iloc[0])
            b_st = float(sp_b["stress_deficit_total_mean"].iloc[0])
            verdict_dc = (
                "une réduction du déficit de stress"
                if d_st < c_st - 1e-4
                else ("aucune réduction nette du déficit de stress" if abs(d_st - c_st) <= 1e-4 else "une augmentation du déficit de stress")
            )
            lines.extend(
                [
                    f"Sous `Sol_Perturbe` (`Kc +15%`, `Zr -15%`), le déficit de stress cumulé est de "
                    f"**{d_st:.2f}** pour `D_AdaptiveXGBoostMPC` contre **{c_st:.2f}** pour `C_XGBoostMPC` "
                    f"et **{b_st:.2f}** pour `B_NominalPhysicsMPC` ({verdict_dc} de D par rapport à C).",
                    "",
                ]
            )
        lines.extend(
            [
                "| Scénario | Stratégie | Eau (m³) | Déficit stress | Drainage (m³) | S_final (m³) |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for _, r in sens_ad.iterrows():
            lines.append(
                f"| {r['scenario']} | {r['strategy']} "
                f"| {r['water_total_m3_mean']:.2f} ± {r['water_total_m3_std']:.2f} "
                f"| {r['stress_deficit_total_mean']:.2f} ± {r['stress_deficit_total_std']:.2f} "
                f"| {r['drainage_total_m3_mean']:.2f} ± {r['drainage_total_m3_std']:.2f} "
                f"| {r['s_final_total_m3_mean']:.2f} ± {r['s_final_total_m3_std']:.2f} |"
            )

    safi_path = results_dir / "safi_real_weather_benchmark.csv"
    if safi_path.exists():
        safi_df = pd.read_csv(safi_path)
        w_src = str(safi_df["weather_source"].iloc[0]) if not safi_df.empty else "inconnu"
        lines.extend(
            [
                "",
                f"## 7. Validation météorologique réelle — Safi, Maroc (source : `{w_src}`)",
                "",
                "| Stratégie | Eau (m³) | Déficit stress | Drainage (m³) | S_final (m³) | Latence (ms) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for _, r in safi_df.iterrows():
            lines.append(
                f"| {r['strategy']} "
                f"| {r['water_total_m3_mean']:.2f} ± {r['water_total_m3_std']:.2f} "
                f"| {r['stress_deficit_total_mean']:.2f} ± {r['stress_deficit_total_std']:.2f} "
                f"| {r['drainage_total_m3_mean']:.2f} ± {r['drainage_total_m3_std']:.2f} "
                f"| {r['s_final_total_m3_mean']:.2f} ± {r['s_final_total_m3_std']:.2f} "
                f"| {r['mean_step_latency_ms_mean']:.2f} ± {r['mean_step_latency_ms_std']:.2f} |"
            )

    report_path = results_dir / "rapport_synthese.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_all_experiments(
    config: Dict[str, Any],
    models_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Orchestre l'ajustement sur validation, le benchmark, la sensibilité, Safi réel, les figures et le rapport."""
    base_dir = Path(__file__).resolve().parent.parent
    m_dir = Path(models_dir) if models_dir is not None else base_dir / config["paths"]["models_dir"]
    r_dir = Path(results_dir) if results_dir is not None else base_dir / config["paths"]["results_dir"]
    fig_dir = base_dir / config["paths"]["figures_dir"]

    r_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    xgb_model = joblib.load(m_dir / "xgboost.joblib")

    print("      -> Ajustement des poids MPC sur validation (B et C, budget identique)...", flush=True)
    weights_b, weights_c, tuning_df = tune_mpc_weights_on_validation(config, xgb_model, r_dir)
    print("      -> Benchmark apparié sur 10 épisodes de test...", flush=True)
    bench_out = run_paired_benchmark(config, xgb_model, weights_b, weights_c, r_dir)
    print("      -> Analyse de sensibilité (4 scénarios × 5 épisodes, incl. D adaptatif)...", flush=True)
    sens_df = run_sensitivity_analysis(config, xgb_model, weights_b, weights_c, r_dir)
    print("      -> Évaluation météo réelle Safi (Maroc, 30 jours)...", flush=True)
    safi_df = run_safi_real_weather_benchmark(config, xgb_model, weights_b, weights_c, r_dir)

    horizon_df = pd.read_csv(r_dir / "ml_horizon_metrics.csv")
    importance_df = pd.read_csv(r_dir / "feature_importance.csv")

    figures = generate_figures(
        config=config,
        sample_trajectories=bench_out["sample_trajectories"],
        summary_df=bench_out["summary"],
        horizon_df=horizon_df,
        importance_df=importance_df,
        sensitivity_df=sens_df,
        figures_dir=fig_dir,
    )
    report_path = generate_french_report(config, r_dir, weights_b, weights_c)

    return {
        "weights_b": weights_b,
        "weights_c": weights_c,
        "validation_tuning": tuning_df,
        "benchmark": bench_out,
        "sensitivity": sens_df,
        "safi_benchmark": safi_df,
        "figures": figures,
        "report_path": report_path,
    }
