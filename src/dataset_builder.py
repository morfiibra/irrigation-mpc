"""Générateur de jeux de données d'entraînement, de validation et de test.

Produit 30 épisodes indépendants de 720 heures avec des politiques exploratoires
mixtes (impulsions aléatoires, irrigation à seuil, sous-irrigation et sur-irrigation
délibérées) et une saturation initiale aléatoire dans [0.25, 0.95].
La séparation train / val / test est effectuée par épisodes entiers sans mélange.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.features import FEATURE_NAMES, extract_features_batch
from src.simulator import EpisodePerturbations, HydrologicalSimulator, ZoneConfig


def _choose_exploratory_policy(episode_id: int, config: Dict[str, Any], rng: np.random.Generator) -> str:
    """Sélectionne de manière reproductible la politique exploratoire d'un épisode."""
    # Assure la représentation des 4 régimes dès les premiers épisodes puis suit les probabilités
    ordered_types = ["random_pulse", "threshold", "under_irrigated", "over_irrigated"]
    if episode_id < len(ordered_types):
        return ordered_types[episode_id]

    mix = config["dataset"]["exploratory_policy_mix"]
    probs = np.array(
        [
            float(mix["random_pulse_prob"]),
            float(mix["threshold_prob"]),
            float(mix["under_irrigated_prob"]),
            float(mix["over_irrigated_prob"]),
        ],
        dtype=np.float64,
    )
    probs = probs / probs.sum()
    return str(rng.choice(ordered_types, p=probs))


def _select_exploratory_action(
    policy_type: str,
    obs: Dict[str, Any],
    zones: List[ZoneConfig],
    config: Dict[str, Any],
    rng: np.random.Generator,
    active_zone: int,
) -> Tuple[int, int]:
    """Calcule l'action exploratoire (0..4) selon le régime de l'épisode."""
    n_zones = len(zones)
    dcfg = config["dataset"]
    theta_meas = obs["theta_meas"]

    if policy_type == "random_pulse":
        if rng.random() < float(dcfg["random_pulse_active_prob"]):
            action = int(rng.integers(1, n_zones + 1))
        else:
            action = 0
        return action, action

    if policy_type == "under_irrigated":
        # Irrigue rarement et seulement sous un déficit sévère
        deficits = []
        for idx, z in enumerate(zones):
            crit = z.theta_pfp + float(dcfg["under_irrigated_scale"]) * (z.theta_stress - z.theta_pfp)
            if theta_meas[idx] < crit:
                deficits.append((crit - theta_meas[idx], idx + 1))
        if deficits and rng.random() < 0.5:
            deficits.sort(reverse=True)
            action = deficits[0][1]
        else:
            action = 0
        return action, action

    if policy_type == "over_irrigated":
        # Maintient artificiellement l'humidité proche ou au-delà de la capacité au champ
        deficits = []
        margin = float(dcfg["over_irrigated_trigger_margin"])
        for idx, z in enumerate(zones):
            target = z.theta_cc + margin
            if theta_meas[idx] < target:
                deficits.append(((target - theta_meas[idx]) / max(1e-6, z.theta_cc - z.theta_pfp), idx + 1))
        if deficits:
            deficits.sort(reverse=True)
            action = deficits[0][1]
        else:
            action = int(rng.integers(1, n_zones + 1)) if rng.random() < 0.25 else 0
        return action, action

    # Politique à seuil avec hystérésis simple
    if active_zone > 0:
        z = zones[active_zone - 1]
        stop_th = z.theta_stress + 0.6 * (z.theta_cc - z.theta_stress)
        if theta_meas[active_zone - 1] < stop_th:
            return active_zone, active_zone
        active_zone = 0

    candidates = []
    offset = float(dcfg["threshold_trigger_offset"])
    for idx, z in enumerate(zones):
        trigger = z.theta_stress + offset
        if theta_meas[idx] < trigger:
            norm_def = (z.theta_stress - theta_meas[idx]) / max(1e-6, z.theta_stress - z.theta_pfp)
            candidates.append((norm_def, idx + 1))
    if candidates:
        candidates.sort(reverse=True)
        chosen = candidates[0][1]
        return chosen, chosen
    return 0, 0


def _split_name_for_episode(episode_id: int, config: Dict[str, Any]) -> str:
    """Associe un identifiant d'épisode au sous-ensemble train, val ou test sans chevauchement."""
    dcfg = config["dataset"]
    tr_start, tr_end = int(dcfg["train_episodes"][0]), int(dcfg["train_episodes"][1])
    va_start, va_end = int(dcfg["val_episodes"][0]), int(dcfg["val_episodes"][1])
    te_start, te_end = int(dcfg["test_episodes"][0]), int(dcfg["test_episodes"][1])

    if tr_start <= episode_id <= tr_end:
        return "train"
    if va_start <= episode_id <= va_end:
        return "val"
    if te_start <= episode_id <= te_end:
        return "test"
    raise ValueError(f"Épisode {episode_id} hors des plages train/val/test configurées.")


def generate_episode_dataframe(
    episode_id: int,
    config: Dict[str, Any],
) -> pd.DataFrame:
    """Simule un épisode exploratoire complet et retourne les lignes horaires par zone."""
    dcfg = config["dataset"]
    base_seed = int(config["global"]["random_seed"]) + int(dcfg["seed_offset"]) + episode_id
    rng = np.random.default_rng(base_seed)

    split_name = _split_name_for_episode(episode_id, config)
    dr_cfg = dcfg.get("domain_randomization", {})
    perturbations: EpisodePerturbations | None = None
    if split_name == "train" and bool(dr_cfg.get("enabled", False)):
        n_zones = int(config["global"]["n_zones"])
        kc_rng = float(dr_cfg["kc_rel_range"])
        zr_rng = float(dr_cfg["zr_rel_range"])
        dr_rand = np.random.default_rng(base_seed + 77777)
        kc_mults = dr_rand.uniform(1.0 - kc_rng, 1.0 + kc_rng, size=n_zones).tolist()
        zr_mults = dr_rand.uniform(1.0 - zr_rng, 1.0 + zr_rng, size=n_zones).tolist()
        perturbations = EpisodePerturbations(
            name=f"train_dr_{episode_id}",
            kc_multiplier=kc_mults,
            zr_multiplier=zr_mults,
        )

    sim = HydrologicalSimulator(config, perturbations=perturbations)
    sat_min = float(dcfg["initial_saturation_min"])
    sat_max = float(dcfg["initial_saturation_max"])
    init_sat = rng.uniform(sat_min, sat_max, size=sim.n_zones)

    policy_type = _choose_exploratory_policy(episode_id, config, rng)
    n_hours = int(dcfg["episode_hours"])

    obs = sim.reset(seed=base_seed, episode_hours=n_hours, initial_saturation=init_sat)
    rows: List[Dict[str, Any]] = []
    active_zone = 0

    for _ in range(n_hours):
        action, active_zone = _select_exploratory_action(
            policy_type=policy_type,
            obs=obs,
            zones=sim.zones,
            config=config,
            rng=rng,
            active_zone=active_zone,
        )
        i_net_arr, _ = sim.compute_zone_net_irrigation_mm(action)
        next_obs, info, done = sim.step(action)

        for z_idx, zone in enumerate(sim.zones):
            theta_curr_meas = float(obs["theta_meas"][z_idx])
            theta_next_meas = float(next_obs["theta_meas"][z_idx])
            rows.append(
                {
                    "episode_id": episode_id,
                    "split": split_name,
                    "policy_type": policy_type,
                    "t": int(obs["t"]),
                    "hour": int(obs["hour"]),
                    "zone_id": zone.zone_id,
                    "zone_name": zone.name,
                    "action": int(action),
                    "irrigated": int(action == zone.zone_id),
                    "T_air_meas": float(obs["T_air_meas"]),
                    "RH_air_meas": float(obs["RH_air_meas"]),
                    "theta_meas": theta_curr_meas,
                    "theta_next_meas": theta_next_meas,
                    "delta_theta": theta_next_meas - theta_curr_meas,
                    "T_air_next_meas": float(next_obs["T_air_meas"]),
                    "RH_air_next_meas": float(next_obs["RH_air_meas"]),
                    # Grandeurs vraies conservées uniquement pour l'évaluation (jamais en entrée des modèles)
                    "theta_true": float(info["theta_prev_true"][z_idx]),
                    "theta_next_true": float(info["theta_true"][z_idx]),
                    "i_net_mm": float(i_net_arr[z_idx]),
                    "zr_mm": zone.zr_mm,
                    "theta_pfp": zone.theta_pfp,
                    "theta_stress": zone.theta_stress,
                    "theta_cc": zone.theta_cc,
                    "kc": zone.kc,
                    "eta": zone.eta,
                    "area_m2": zone.area_m2,
                    "flow_lh": zone.flow_lh,
                }
            )

        obs = next_obs
        if done:
            break

    ep_df = pd.DataFrame(rows)
    feat_df = extract_features_batch(ep_df, config)
    extra_cols = [c for c in FEATURE_NAMES if c not in ep_df.columns]
    return pd.concat([ep_df, feat_df[extra_cols]], axis=1)


def build_and_save_datasets(
    config: Dict[str, Any],
    output_dir: str | Path | None = None,
) -> Dict[str, pd.DataFrame]:
    """Génère les 30 épisodes, découpe par épisode sans mélange et exporte en CSV."""
    base_dir = Path(__file__).resolve().parent.parent
    data_dir = Path(output_dir) if output_dir is not None else base_dir / config["paths"]["data_dir"]
    data_dir.mkdir(parents=True, exist_ok=True)

    n_episodes = int(config["dataset"]["n_episodes"])
    split_frames: Dict[str, List[pd.DataFrame]] = {"train": [], "val": [], "test": []}

    for ep_id in range(n_episodes):
        ep_df = generate_episode_dataframe(ep_id, config)
        split_name = str(ep_df["split"].iloc[0])
        split_frames[split_name].append(ep_df)

    datasets: Dict[str, pd.DataFrame] = {}
    for split_name, frames in split_frames.items():
        if not frames:
            raise RuntimeError(f"Aucune donnée générée pour le jeu {split_name}.")
        df_split = pd.concat(frames, ignore_index=True)
        df_split.to_csv(data_dir / f"{split_name}.csv", index=False)
        datasets[split_name] = df_split

    return datasets
