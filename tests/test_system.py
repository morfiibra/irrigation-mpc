"""Suite de tests unitaires et d'intégration du système d'irrigation IA + MPC."""

from __future__ import annotations

import copy
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.controllers import (
    AdaptiveXGBoostMPC,
    BaseMPCController,
    NominalPhysicsMPC,
    SequenceGenerator,
    XGBoostMPC,
    build_shared_mpc_components,
)
from src.dataset_builder import generate_episode_dataframe
from src.features import FEATURE_NAMES, extract_features_batch, extract_features_vectorized
from src.simulator import HydrologicalSimulator, build_zones_from_config
from src.weather_safi import build_offline_safi_fallback_dataframe, load_safi_weather_sequence


class _DummyXGBModel:
    """Modèle factice linéaire simple pour tester XGBoostMPC sans dépendre d'un fichier entraîné."""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.zeros(x.shape[0], dtype=np.float64)


def test_mass_conservation_under_random_actions_and_rain() -> None:
    """Vérifie que l'erreur de conservation de masse reste < 1e-9 sous actions aléatoires et pluie."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    sim = HydrologicalSimulator(config)
    rng = np.random.default_rng(123)
    sim.reset(seed=77, episode_hours=200)

    tol = float(config["global"]["mass_balance_tol"])
    for _ in range(200):
        action = int(rng.integers(0, sim.n_zones + 1))
        _, info, done = sim.step(action)
        err = np.abs(
            (info["S_true"] - info["S_prev_true"])
            - (info["P_eff_true"] + info["I_net"] - info["ET_true"] - info["D_true"])
        )
        assert np.all(err < tol), f"Erreur de bilan de masse excessive : {err}"
        if done:
            break


def test_observation_never_exposes_hidden_states() -> None:
    """Vérifie que l'observation ne contient jamais ET0_true, P_eff_true, S_true ni radiation."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    sim = HydrologicalSimulator(config)
    obs = sim.reset(seed=42, episode_hours=48)

    forbidden = {"ET0_true", "P_eff_true", "S_true", "radiation", "radiation_wm2", "theta_true"}
    expected_keys = {"t", "hour", "T_air_meas", "RH_air_meas", "theta_meas"}

    assert set(obs.keys()) == expected_keys
    assert forbidden.isdisjoint(obs.keys())
    assert obs["theta_meas"].shape == (4,)

    for step_idx in range(24):
        obs, _, _ = sim.step(step_idx % 5)
        assert set(obs.keys()) == expected_keys
        assert forbidden.isdisjoint(obs.keys())
        assert obs["theta_meas"].shape == (4,)


def test_125_valid_sequences_and_zero_budget_stop() -> None:
    """À budget nul, seule la séquence sans irrigation reste admissible."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    zones = build_zones_from_config(config)
    seq_gen = SequenceGenerator(zones, config)

    assert seq_gen.hourly_sequences.shape == (125, 6)
    assert seq_gen.block_sequences.shape == (125, 3)
    # Contrainte d'électrovanne unique : chaque action horaire est dans {0..4}
    assert np.all((seq_gen.hourly_sequences >= 0) & (seq_gen.hourly_sequences <= 4))
    # Au plus une zone irriguée par pas sur chaque séquence candidate
    nonzero_zones_per_step = np.sum(seq_gen.candidate_i_net > 0.0, axis=2)
    assert np.all(nonzero_zones_per_step <= 1)

    zero_cfg = copy.deepcopy(config)
    zero_cfg["global"]["daily_water_budget_m3"] = 0.0
    sim = HydrologicalSimulator(zero_cfg)
    obs = sim.reset(seed=10, episode_hours=24, initial_saturation=np.array([0.2, 0.2, 0.2, 0.2]))

    shared = build_shared_mpc_components(zones, zero_cfg)
    ctrl_b = NominalPhysicsMPC(zones, zero_cfg, shared_components=shared)
    ctrl_b.reset()
    action_b = ctrl_b.select_action(obs)
    assert action_b == 0
    assert ctrl_b.fallback_count == 0

    ctrl_c = XGBoostMPC(zones, zero_cfg, xgb_model=_DummyXGBModel(), shared_components=shared)
    ctrl_c.reset()
    action_c = ctrl_c.select_action(obs)
    assert action_c == 0
    assert ctrl_c.fallback_count == 0
    # Un historique déjà hors budget impose également l'arrêt en mode repli.
    ctrl_c.budget_checker.record_volume(1.0)
    obs["theta_meas"] = np.array([z.theta_pfp for z in zones])
    assert ctrl_c.select_action(obs) == 0
    assert ctrl_c.fallback_count == 1


def test_b_and_c_share_exact_components() -> None:
    """Vérifie que B et C partagent les mêmes objets (coût, séquences, prévision T/RH et repli)."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    zones = build_zones_from_config(config)
    shared = build_shared_mpc_components(zones, config)

    ctrl_b = NominalPhysicsMPC(zones, config, shared_components=shared)
    ctrl_c = XGBoostMPC(zones, config, xgb_model=_DummyXGBModel(), shared_components=shared)

    assert isinstance(ctrl_b, BaseMPCController)
    assert isinstance(ctrl_c, BaseMPCController)
    assert ctrl_b.cost_evaluator is ctrl_c.cost_evaluator
    assert ctrl_b.sequence_generator is ctrl_c.sequence_generator
    assert ctrl_b.forecaster is ctrl_c.forecaster
    assert ctrl_b.fallback_controller is ctrl_c.fallback_controller
    assert ctrl_b.select_action.__func__ is ctrl_c.select_action.__func__


def test_batch_and_vectorized_feature_builders_agree() -> None:
    """Vérifie que le mode batch pandas et le mode vectorisé NumPy donnent des valeurs identiques."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    zones = build_zones_from_config(config)
    sim = HydrologicalSimulator(config)
    obs = sim.reset(seed=99, episode_hours=12)

    rows = []
    t_hist, rh_hist, th_hist = [], [], []
    vec_rows = []

    for t in range(12):
        action = (t % 5)
        i_net, _ = sim.compute_zone_net_irrigation_mm(action)
        t_hist.append(float(obs["T_air_meas"]))
        rh_hist.append(float(obs["RH_air_meas"]))
        th_hist.append(obs["theta_meas"].copy())

        idx0 = t
        idx1 = max(0, t - 1)
        idx2 = max(0, t - 2)
        x_vec = extract_features_vectorized(
            temp_t=np.array([t_hist[idx0]]),
            temp_tm1=np.array([t_hist[idx1]]),
            temp_tm2=np.array([t_hist[idx2]]),
            rh_t=np.array([rh_hist[idx0]]),
            rh_tm1=np.array([rh_hist[idx1]]),
            rh_tm2=np.array([rh_hist[idx2]]),
            theta_t=th_hist[idx0][None, :],
            theta_tm1=th_hist[idx1][None, :],
            theta_tm2=th_hist[idx2][None, :],
            hour=np.array([obs["hour"]]),
            i_net_mm=i_net[None, :],
            zones=zones,
            config=config,
        )
        vec_rows.append(x_vec)

        for z_idx, z in enumerate(zones):
            rows.append(
                {
                    "episode_id": 0,
                    "t": int(obs["t"]),
                    "hour": int(obs["hour"]),
                    "zone_id": z.zone_id,
                    "T_air_meas": float(obs["T_air_meas"]),
                    "RH_air_meas": float(obs["RH_air_meas"]),
                    "theta_meas": float(obs["theta_meas"][z_idx]),
                    "i_net_mm": float(i_net[z_idx]),
                    "zr_mm": z.zr_mm,
                    "theta_pfp": z.theta_pfp,
                    "theta_stress": z.theta_stress,
                    "theta_cc": z.theta_cc,
                    "kc": z.kc,
                    "eta": z.eta,
                    "area_m2": z.area_m2,
                    "flow_lh": z.flow_lh,
                }
            )
        obs, _, _ = sim.step(action)

    df = pd.DataFrame(rows)
    batch_mat = extract_features_batch(df, config)[FEATURE_NAMES].to_numpy(dtype=np.float64)
    vec_mat = np.vstack(vec_rows)

    assert batch_mat.shape == vec_mat.shape
    assert np.allclose(batch_mat, vec_mat, atol=1e-12, rtol=1e-12)


def test_reproducibility_and_disjoint_splits() -> None:
    """Vérifie la reproductibilité à graine fixe et la disjonction des épisodes train/val/test."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")

    df_a = generate_episode_dataframe(0, config)
    df_b = generate_episode_dataframe(0, config)
    pd.testing.assert_frame_equal(df_a, df_b)

    dcfg = config["dataset"]
    tr = set(range(int(dcfg["train_episodes"][0]), int(dcfg["train_episodes"][1]) + 1))
    va = set(range(int(dcfg["val_episodes"][0]), int(dcfg["val_episodes"][1]) + 1))
    te = set(range(int(dcfg["test_episodes"][0]), int(dcfg["test_episodes"][1]) + 1))

    assert len(tr & va) == 0
    assert len(tr & te) == 0
    assert len(va & te) == 0
    assert len(tr | va | te) == int(dcfg["n_episodes"])


def test_physical_margin_features_and_domain_randomization() -> None:
    """Vérifie headroom_cc, margin_stress et la randomisation de domaine réservée à l'entraînement."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    assert "headroom_cc" in FEATURE_NAMES
    assert "margin_stress" in FEATURE_NAMES

    df_train = generate_episode_dataframe(0, config)
    df_val = generate_episode_dataframe(int(config["dataset"]["val_episodes"][0]), config)
    df_test = generate_episode_dataframe(int(config["dataset"]["test_episodes"][0]), config)

    # Cohérence mathématique des marges physiques
    assert np.allclose(
        df_train["headroom_cc"].to_numpy(),
        df_train["theta_cc"].to_numpy() - df_train["theta_t"].to_numpy(),
        atol=1e-12,
    )
    assert np.allclose(
        df_train["margin_stress"].to_numpy(),
        df_train["theta_t"].to_numpy() - df_train["theta_stress"].to_numpy(),
        atol=1e-12,
    )

    # Les épisodes val/test conservent strictement les paramètres nominaux (non randomisés)
    nominal_zones = build_zones_from_config(config)
    for z in nominal_zones:
        sub_val = df_val[df_val["zone_id"] == z.zone_id]
        sub_test = df_test[df_test["zone_id"] == z.zone_id]
        assert np.allclose(sub_val["kc"].to_numpy(), z.kc)
        assert np.allclose(sub_val["zr_mm"].to_numpy(), z.zr_mm)
        assert np.allclose(sub_test["kc"].to_numpy(), z.kc)
        assert np.allclose(sub_test["zr_mm"].to_numpy(), z.zr_mm)

    # L'épisode train 0 doit avoir des paramètres randomisés dans [0.80, 1.20] × nominal
    diffs = []
    for z in nominal_zones:
        sub_tr = df_train[df_train["zone_id"] == z.zone_id]
        kc_ratio = float(sub_tr["kc"].iloc[0]) / z.kc
        zr_ratio = float(sub_tr["zr_mm"].iloc[0]) / z.zr_mm
        assert 0.80 <= kc_ratio <= 1.20
        assert 0.80 <= zr_ratio <= 1.20
        diffs.append(abs(kc_ratio - 1.0) + abs(zr_ratio - 1.0))
    assert sum(diffs) > 1e-4


def test_adaptive_xgboost_mpc_residual_ewma_and_sharing() -> None:
    """Vérifie le partage d'architecture de D_AdaptiveXGBoostMPC et la convergence EWMA du biais."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    zones = build_zones_from_config(config)
    shared = build_shared_mpc_components(zones, config)

    ctrl_b = NominalPhysicsMPC(zones, config, shared_components=shared)
    ctrl_d = AdaptiveXGBoostMPC(zones, config, xgb_model=_DummyXGBModel(), shared_components=shared)

    assert isinstance(ctrl_d, BaseMPCController)
    assert ctrl_d.cost_evaluator is ctrl_b.cost_evaluator
    assert ctrl_d.sequence_generator is ctrl_b.sequence_generator
    assert ctrl_d.forecaster is ctrl_b.forecaster
    assert ctrl_d.fallback_controller is ctrl_b.fallback_controller
    assert ctrl_d.ewma_alpha == pytest.approx(float(config["controllers"]["mpc"]["adaptive"]["ewma_alpha"]))

    # Simule un biais constant de -0.005 par pas : le biais EWMA doit converger vers -0.005
    ctrl_d.reset()
    obs = {
        "t": 0,
        "hour": 10,
        "T_air_meas": 24.0,
        "RH_air_meas": 55.0,
        "theta_meas": np.array([0.15, 0.21, 0.28, 0.18], dtype=np.float64),
    }
    ctrl_d.select_action(obs)
    # _DummyXGBModel prédit delta=0 => _prev_raw_one_step_pred == obs["theta_meas"]
    biased_obs = dict(obs)
    for step in range(1, 25):
        biased_obs["t"] = step
        biased_obs["hour"] = (10 + step) % 24
        # Résidu constant = -0.005 sur Zone 1
        prev_pred = ctrl_d._prev_raw_one_step_pred.copy()
        biased_obs["theta_meas"] = prev_pred + np.array([-0.005, 0.0, 0.0, 0.0])
        ctrl_d.select_action(biased_obs)

    assert ctrl_d.residual_bias[0] == pytest.approx(-0.005, abs=2e-4)


def test_safi_weather_loader_and_offline_fallback(tmp_path: Path) -> None:
    """Vérifie le générateur de repli côtier Safi et le chargement mis en cache."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    n_hours = int(config["safi_real_weather"]["n_days"]) * 24

    fallback_df = build_offline_safi_fallback_dataframe(config, n_hours=n_hours)
    assert len(fallback_df) == n_hours + 1
    assert not fallback_df.isna().any().any()
    assert fallback_df["source"].iloc[0] == "offline_fallback"

    # Vérifie le chargement depuis le cache dans tmp_path
    cache_path = tmp_path / str(config["safi_real_weather"]["cache_filename"])
    fallback_df.to_csv(cache_path, index=False)
    seq, df_loaded, source = load_safi_weather_sequence(config, data_dir=tmp_path, force_refresh=False)
    assert source == "offline_fallback"
    assert len(seq.t_air_true) == n_hours + 1
    assert len(seq.et0_true) == n_hours + 1
    assert len(df_loaded) == n_hours + 1
