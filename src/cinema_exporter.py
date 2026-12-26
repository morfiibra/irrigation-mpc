"""Exportateur de trajectoires appariées (7 jours = 168 h) pour la simulation 3D cinéma.

Exécute une simulation appariée sur 168 heures avec `HydrologicalSimulator` pour les
stratégies A (Hystérésis), B (MPC Physique) et C (MPC XGBoost), puis exporte :
- `cinema_3d/data/cinema_trajectory.json`
- `cinema_3d/data/trajectory_bundle.js` (`window.CINEMA_DATA = ...`) pour une lecture
  100 % hors ligne par double-clic (`file://`) sans erreur CORS.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.controllers import (
    BaseController,
    HysteresisController,
    MPCWeights,
    NominalPhysicsMPC,
    XGBoostMPC,
    build_shared_mpc_components,
)
from src.simulator import (
    HydrologicalSimulator,
    WeatherSequence,
    ZoneConfig,
    build_zones_from_config,
    generate_weather_sequence,
)


ZONE_DISPLAY_LABELS_FR: Dict[int, str] = {
    1: "Parcelle 1 : Sableux",
    2: "Parcelle 2 : Limoneux",
    3: "Parcelle 3 : Argileux",
    4: "Parcelle 4 : Sablo-Limoneux",
}


def _load_tuned_weights(config: Dict[str, Any], results_dir: Path) -> Tuple[MPCWeights, MPCWeights]:
    """Charge les poids MPC sélectionnés sur validation s'ils existent, sinon les valeurs initiales."""
    init_w = MPCWeights.from_dict(config["controllers"]["mpc"]["initial_weights"])
    tuning_path = results_dir / "validation_tuning.csv"
    if not tuning_path.exists():
        return init_w, init_w

    t_df = pd.read_csv(tuning_path)
    out = {}
    for strat_key in ["B_NominalPhysicsMPC", "C_XGBoostMPC"]:
        sub = t_df[t_df["strategy"] == strat_key]
        if sub.empty:
            out[strat_key] = init_w
        else:
            best = sub.sort_values("validation_score").iloc[0]
            out[strat_key] = MPCWeights(
                w_water=float(best["w_water"]),
                w_stress=float(best["w_stress"]),
                w_excess=float(best["w_excess"]),
                w_switch=float(best["w_switch"]),
            )
    return out["B_NominalPhysicsMPC"], out["C_XGBoostMPC"]


def _simulate_strategy_hourly_trace(
    controller: BaseController,
    sim: HydrologicalSimulator,
    seed: int,
    episode_hours: int,
    initial_saturation: np.ndarray,
    weather: WeatherSequence,
) -> List[Dict[str, Any]]:
    """Simule 168 h pour une stratégie et retourne l'état horaire détaillé."""
    controller.reset()
    obs = sim.reset(
        seed=seed,
        episode_hours=episode_hours,
        initial_saturation=initial_saturation,
        weather=weather,
    )
    zones = sim.zones
    areas = np.array([z.area_m2 for z in zones], dtype=np.float64)
    theta_stress = [float(z.theta_stress) for z in zones]
    theta_cc = [float(z.theta_cc) for z in zones]
    theta_pfp = [float(z.theta_pfp) for z in zones]

    cum_water_m3 = 0.0
    cum_stress = 0.0
    cum_drainage_m3 = 0.0
    trace: List[Dict[str, Any]] = []

    for t in range(episode_hours):
        action = int(controller.select_action(obs))
        next_obs, info, done = sim.step(action)

        step_water_m3 = float(np.sum(info["V_liters"])) / sim.l_per_m3
        step_drainage_mm = info["D_true"]
        step_drainage_m3 = float(np.sum(step_drainage_mm * areas)) / sim.l_per_m3
        th_true = info["theta_true"]
        step_stress = float(
            np.sum(np.maximum(0.0, np.array(theta_stress) - th_true)) * sim.dt_hours
        )

        cum_water_m3 += step_water_m3
        cum_stress += step_stress
        cum_drainage_m3 += step_drainage_m3

        trace.append(
            {
                "t": int(t),
                "hour": int(obs["hour"]),
                "T_air": float(obs["T_air_meas"]),
                "RH_air": float(obs["RH_air_meas"]),
                "P_eff_true": float(info["P_eff_true"]),
                "ET0_true": float(info["ET0_true"]),
                "action": int(action),
                "theta_true": [float(v) for v in th_true],
                "theta_stress": theta_stress,
                "theta_cc": theta_cc,
                "theta_pfp": theta_pfp,
                "drainage_mm": [float(v) for v in step_drainage_mm],
                "cumulative_water_m3": round(cum_water_m3, 6),
                "cumulative_stress": round(cum_stress, 6),
                "cumulative_drainage_m3": round(cum_drainage_m3, 6),
            }
        )
        obs = next_obs
        if done:
            break

    return trace


def export_cinema_trajectories(
    config: Optional[Dict[str, Any]] = None,
    output_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Génère les trajectoires appariées 7 jours (A, B, C) et les exporte en JSON + JS."""
    cfg = config or load_config(ROOT_DIR / "configs" / "default_config.yaml")
    ccfg = cfg["cinema_3d"]
    n_hours = int(ccfg["episode_hours"])

    seed = int(cfg["global"]["random_seed"]) + int(ccfg["seed_offset"])
    rng = np.random.default_rng(seed)

    zones: List[ZoneConfig] = build_zones_from_config(cfg)
    weather = generate_weather_sequence(n_hours, cfg, rng)
    init_sat = rng.uniform(
        float(ccfg["initial_saturation_min"]),
        float(ccfg["initial_saturation_max"]),
        size=len(zones),
    )

    models_dir = ROOT_DIR / cfg["paths"]["models_dir"]
    results_dir = ROOT_DIR / cfg["paths"]["results_dir"]
    xgb_model = joblib.load(models_dir / "xgboost.joblib")
    weights_b, weights_c = _load_tuned_weights(cfg, results_dir)

    shared_b = build_shared_mpc_components(zones, cfg, weights=weights_b)
    shared_c = {
        "sequence_generator": shared_b["sequence_generator"],
        "forecaster": shared_b["forecaster"],
        "fallback_controller": shared_b["fallback_controller"],
    }

    controllers: Dict[str, BaseController] = {
        "A": HysteresisController(zones, cfg),
        "B": NominalPhysicsMPC(zones, cfg, weights=weights_b, shared_components=shared_b),
        "C": XGBoostMPC(zones, cfg, xgb_model=xgb_model, weights=weights_c, shared_components=shared_c),
    }

    sim = HydrologicalSimulator(cfg)
    traces: Dict[str, List[Dict[str, Any]]] = {}
    for code, ctrl in controllers.items():
        traces[code] = _simulate_strategy_hourly_trace(
            controller=ctrl,
            sim=sim,
            seed=seed,
            episode_hours=n_hours,
            initial_saturation=init_sat,
            weather=weather,
        )

    records: List[Dict[str, Any]] = []
    for idx in range(n_hours):
        ref = traces["A"][idx]
        rec: Dict[str, Any] = {
            "t": ref["t"],
            "hour": ref["hour"],
            "T_air": round(ref["T_air"], 3),
            "RH_air": round(ref["RH_air"], 3),
            "P_eff_true": round(ref["P_eff_true"], 4),
            "ET0_true": round(ref["ET0_true"], 4),
        }
        for code in ["A", "B", "C"]:
            st_row = traces[code][idx]
            rec[code] = {
                "action": st_row["action"],
                "theta_true": [round(v, 5) for v in st_row["theta_true"]],
                "theta_stress": st_row["theta_stress"],
                "theta_cc": st_row["theta_cc"],
                "theta_pfp": st_row["theta_pfp"],
                "drainage_mm": [round(v, 4) for v in st_row["drainage_mm"]],
                "cumulative_water_m3": round(st_row["cumulative_water_m3"], 4),
                "cumulative_stress": round(st_row["cumulative_stress"], 4),
                "cumulative_drainage_m3": round(st_row["cumulative_drainage_m3"], 4),
            }
        records.append(rec)

    payload: Dict[str, Any] = {
        "meta": {
            "title": "Simulation 3D Cinéma — Irrigation Multi-Zones (EST Safi)",
            "n_hours": n_hours,
            "dt_hours": float(cfg["global"]["dt_hours"]),
            "daily_water_budget_m3": float(cfg["global"]["daily_water_budget_m3"]),
            "tank_capacity_m3": float(ccfg["tank_capacity_m3"]),
            "strategies": {
                "A": "Stratégie A : Hystérésis",
                "B": "Stratégie B : MPC Physique",
                "C": "Stratégie C : XGBoost + MPC",
            },
        },
        "zones": [
            {
                "id": z.zone_id,
                "name": z.name,
                "label_fr": ZONE_DISPLAY_LABELS_FR.get(z.zone_id, z.name),
                "zr_mm": z.zr_mm,
                "theta_pfp": z.theta_pfp,
                "theta_stress": z.theta_stress,
                "theta_cc": z.theta_cc,
                "kc": z.kc,
                "area_m2": z.area_m2,
                "flow_lh": z.flow_lh,
                "eta": z.eta,
            }
            for z in zones
        ],
        "records": records,
    }

    out_dir = Path(output_dir) if output_dir is not None else ROOT_DIR / "cinema_3d" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / str(ccfg["json_filename"])
    js_path = out_dir / str(ccfg["js_bundle_filename"])

    json_str = json.dumps(payload, ensure_ascii=False, indent=2)
    json_path.write_text(json_str, encoding="utf-8")

    compact_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    js_path.write_text(f"window.CINEMA_DATA = {compact_json};\n", encoding="utf-8")

    return {
        "payload": payload,
        "json_path": json_path,
        "js_path": js_path,
    }


if __name__ == "__main__":
    res = export_cinema_trajectories()
    recs = res["payload"]["records"]
    last = recs[-1]
    print(f"Exporté {len(recs)} heures vers {res['json_path']} et {res['js_path']}")
    for s in ["A", "B", "C"]:
        print(
            f"  {s}: eau={last[s]['cumulative_water_m3']:.2f} m3 | "
            f"stress={last[s]['cumulative_stress']:.3f} | "
            f"drainage={last[s]['cumulative_drainage_m3']:.2f} m3"
        )
