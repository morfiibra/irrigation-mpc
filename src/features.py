"""Extraction de variables (features) à partir des capteurs virtuels et commandes connues.

Ce module garantit une cohérence mathématique stricte entre :
- le mode batch sur DataFrame pandas (entraînement et évaluation hors ligne) ;
- le mode vectorisé sur tableaux NumPy (prédictions multi-étapes dans le MPC).

Les deux modes appellent la même fonction cœur `compute_feature_matrix_core`.
Aucune grandeur cachée (S_true, ET0_true, P_eff_true, rayonnement) n'est utilisée.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

from src.simulator import ZoneConfig


FEATURE_NAMES: List[str] = [
    "hour_sin",
    "hour_cos",
    "vpd_kpa",
    "vpd_roll3_kpa",
    "rh_pct",
    "rh_lag1_pct",
    "d_rh_pct",
    "rh_roll3_pct",
    "temp_c",
    "temp_lag1_c",
    "d_temp_c",
    "theta_t",
    "theta_lag1",
    "theta_lag2",
    "d_theta_1",
    "d_theta_2",
    "theta_norm",
    "headroom_cc",
    "margin_stress",
    "i_net_mm",
    "zr_mm",
    "theta_pfp",
    "theta_stress",
    "theta_cc",
    "kc",
    "eta",
    "area_m2",
    "flow_lh",
]


def compute_vpd_array(
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    magnus_a: float,
    magnus_b: float,
    magnus_c: float,
) -> np.ndarray:
    """Calcule le déficit de pression de vapeur (kPa) par Magnus-Tetens de façon vectorisée."""
    es = magnus_a * np.exp((magnus_b * temp_c) / (temp_c + magnus_c))
    vpd = es * (1.0 - rh_pct / 100.0)
    return np.maximum(0.0, vpd)


def compute_feature_matrix_core(
    temp_t: np.ndarray,
    temp_tm1: np.ndarray,
    temp_tm2: np.ndarray,
    rh_t: np.ndarray,
    rh_tm1: np.ndarray,
    rh_tm2: np.ndarray,
    theta_t: np.ndarray,
    theta_tm1: np.ndarray,
    theta_tm2: np.ndarray,
    hour: np.ndarray,
    i_net_mm: np.ndarray,
    zr_mm: np.ndarray,
    theta_pfp: np.ndarray,
    theta_stress: np.ndarray,
    theta_cc: np.ndarray,
    kc: np.ndarray,
    eta: np.ndarray,
    area_m2: np.ndarray,
    flow_lh: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Fonction cœur vectorisée construisant la matrice de variables (N, n_features).

    Utilisée à l'identique par le mode batch pandas et le mode vectorisé NumPy.
    """
    fcfg = config["features"]
    magnus_a = float(fcfg["magnus_a"])
    magnus_b = float(fcfg["magnus_b"])
    magnus_c = float(fcfg["magnus_c"])

    temp_t = np.asarray(temp_t, dtype=np.float64)
    temp_tm1 = np.asarray(temp_tm1, dtype=np.float64)
    temp_tm2 = np.asarray(temp_tm2, dtype=np.float64)
    rh_t = np.asarray(rh_t, dtype=np.float64)
    rh_tm1 = np.asarray(rh_tm1, dtype=np.float64)
    rh_tm2 = np.asarray(rh_tm2, dtype=np.float64)
    theta_t = np.asarray(theta_t, dtype=np.float64)
    theta_tm1 = np.asarray(theta_tm1, dtype=np.float64)
    theta_tm2 = np.asarray(theta_tm2, dtype=np.float64)
    hour = np.asarray(hour, dtype=np.float64)
    i_net_mm = np.asarray(i_net_mm, dtype=np.float64)

    zr_mm = np.asarray(zr_mm, dtype=np.float64)
    theta_pfp = np.asarray(theta_pfp, dtype=np.float64)
    theta_stress = np.asarray(theta_stress, dtype=np.float64)
    theta_cc = np.asarray(theta_cc, dtype=np.float64)
    kc = np.asarray(kc, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    area_m2 = np.asarray(area_m2, dtype=np.float64)
    flow_lh = np.asarray(flow_lh, dtype=np.float64)

    angle = 2.0 * np.pi * hour / 24.0
    hour_sin = np.sin(angle)
    hour_cos = np.cos(angle)

    vpd_t = compute_vpd_array(temp_t, rh_t, magnus_a, magnus_b, magnus_c)
    vpd_tm1 = compute_vpd_array(temp_tm1, rh_tm1, magnus_a, magnus_b, magnus_c)
    vpd_tm2 = compute_vpd_array(temp_tm2, rh_tm2, magnus_a, magnus_b, magnus_c)
    vpd_roll3 = (vpd_t + vpd_tm1 + vpd_tm2) / 3.0

    rh_roll3 = (rh_t + rh_tm1 + rh_tm2) / 3.0
    d_rh = rh_t - rh_tm1
    d_temp = temp_t - temp_tm1

    d_theta_1 = theta_t - theta_tm1
    d_theta_2 = theta_tm1 - theta_tm2
    denom = np.maximum(1e-9, theta_cc - theta_pfp)
    theta_norm = (theta_t - theta_pfp) / denom
    headroom_cc = theta_cc - theta_t
    margin_stress = theta_t - theta_stress

    cols = [
        hour_sin,
        hour_cos,
        vpd_t,
        vpd_roll3,
        rh_t,
        rh_tm1,
        d_rh,
        rh_roll3,
        temp_t,
        temp_tm1,
        d_temp,
        theta_t,
        theta_tm1,
        theta_tm2,
        d_theta_1,
        d_theta_2,
        theta_norm,
        headroom_cc,
        margin_stress,
        i_net_mm,
        zr_mm,
        theta_pfp,
        theta_stress,
        theta_cc,
        kc,
        eta,
        area_m2,
        flow_lh,
    ]
    return np.column_stack(cols)


def extract_features_batch(df: pd.DataFrame, config: Dict[str, Any]) -> pd.DataFrame:
    """Mode batch pandas : extrait les variables par (episode_id, zone_id) dans l'ordre temporel.

    Les retards aux instants initiaux (t=0, t=1) sont rétro-remplis avec les premières
    mesures disponibles afin de correspondre exactement au tampon d'historique en ligne.
    """
    ordered = df.sort_values(["episode_id", "zone_id", "t"]).copy()
    grp = ordered.groupby(["episode_id", "zone_id"], sort=False)

    temp_t = ordered["T_air_meas"].to_numpy(dtype=np.float64)
    temp_tm1 = grp["T_air_meas"].shift(1).bfill().to_numpy(dtype=np.float64)
    temp_tm2 = grp["T_air_meas"].shift(2).bfill().to_numpy(dtype=np.float64)

    rh_t = ordered["RH_air_meas"].to_numpy(dtype=np.float64)
    rh_tm1 = grp["RH_air_meas"].shift(1).bfill().to_numpy(dtype=np.float64)
    rh_tm2 = grp["RH_air_meas"].shift(2).bfill().to_numpy(dtype=np.float64)

    theta_t = ordered["theta_meas"].to_numpy(dtype=np.float64)
    theta_tm1 = grp["theta_meas"].shift(1).bfill().to_numpy(dtype=np.float64)
    theta_tm2 = grp["theta_meas"].shift(2).bfill().to_numpy(dtype=np.float64)

    mat = compute_feature_matrix_core(
        temp_t=temp_t,
        temp_tm1=temp_tm1,
        temp_tm2=temp_tm2,
        rh_t=rh_t,
        rh_tm1=rh_tm1,
        rh_tm2=rh_tm2,
        theta_t=theta_t,
        theta_tm1=theta_tm1,
        theta_tm2=theta_tm2,
        hour=ordered["hour"].to_numpy(dtype=np.float64),
        i_net_mm=ordered["i_net_mm"].to_numpy(dtype=np.float64),
        zr_mm=ordered["zr_mm"].to_numpy(dtype=np.float64),
        theta_pfp=ordered["theta_pfp"].to_numpy(dtype=np.float64),
        theta_stress=ordered["theta_stress"].to_numpy(dtype=np.float64),
        theta_cc=ordered["theta_cc"].to_numpy(dtype=np.float64),
        kc=ordered["kc"].to_numpy(dtype=np.float64),
        eta=ordered["eta"].to_numpy(dtype=np.float64),
        area_m2=ordered["area_m2"].to_numpy(dtype=np.float64),
        flow_lh=ordered["flow_lh"].to_numpy(dtype=np.float64),
        config=config,
    )
    feat_df = pd.DataFrame(mat, columns=FEATURE_NAMES, index=ordered.index)
    return feat_df.reindex(df.index)


def extract_features_vectorized(
    temp_t: np.ndarray,
    temp_tm1: np.ndarray,
    temp_tm2: np.ndarray,
    rh_t: np.ndarray,
    rh_tm1: np.ndarray,
    rh_tm2: np.ndarray,
    theta_t: np.ndarray,
    theta_tm1: np.ndarray,
    theta_tm2: np.ndarray,
    hour: np.ndarray,
    i_net_mm: np.ndarray,
    zones: List[ZoneConfig],
    config: Dict[str, Any],
) -> np.ndarray:
    """Mode vectorisé NumPy pour l'inférence rapide sur B candidats × Z zones.

    Les tableaux de variables météorologiques/horaires peuvent être de forme (B,) ou (B, Z) ;
    les tableaux d'humidité et d'irrigation nette doivent être de forme (B, Z).
    Retourne une matrice (B * Z, n_features).
    """
    theta_t_2d = np.atleast_2d(np.asarray(theta_t, dtype=np.float64))
    theta_tm1_2d = np.atleast_2d(np.asarray(theta_tm1, dtype=np.float64))
    theta_tm2_2d = np.atleast_2d(np.asarray(theta_tm2, dtype=np.float64))
    i_net_2d = np.atleast_2d(np.asarray(i_net_mm, dtype=np.float64))

    batch_size, n_zones = theta_t_2d.shape
    if n_zones != len(zones):
        raise ValueError(f"Nombre de zones incohérent : {n_zones} vs {len(zones)}.")

    def _expand_bz(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        if a.ndim == 0:
            return np.full((batch_size, n_zones), float(a), dtype=np.float64).ravel()
        if a.ndim == 1:
            if a.shape[0] == batch_size:
                return np.repeat(a[:, None], n_zones, axis=1).ravel()
            raise ValueError(f"Forme 1D inattendue : {a.shape}, attendu ({batch_size},).")
        if a.shape == (batch_size, n_zones):
            return a.ravel()
        raise ValueError(f"Forme 2D inattendue : {a.shape}, attendu ({batch_size}, {n_zones}).")

    zr_arr = np.tile([z.zr_mm for z in zones], batch_size)
    pfp_arr = np.tile([z.theta_pfp for z in zones], batch_size)
    stress_arr = np.tile([z.theta_stress for z in zones], batch_size)
    cc_arr = np.tile([z.theta_cc for z in zones], batch_size)
    kc_arr = np.tile([z.kc for z in zones], batch_size)
    eta_arr = np.tile([z.eta for z in zones], batch_size)
    area_arr = np.tile([z.area_m2 for z in zones], batch_size)
    flow_arr = np.tile([z.flow_lh for z in zones], batch_size)

    return compute_feature_matrix_core(
        temp_t=_expand_bz(temp_t),
        temp_tm1=_expand_bz(temp_tm1),
        temp_tm2=_expand_bz(temp_tm2),
        rh_t=_expand_bz(rh_t),
        rh_tm1=_expand_bz(rh_tm1),
        rh_tm2=_expand_bz(rh_tm2),
        theta_t=theta_t_2d.ravel(),
        theta_tm1=theta_tm1_2d.ravel(),
        theta_tm2=theta_tm2_2d.ravel(),
        hour=_expand_bz(hour),
        i_net_mm=i_net_2d.ravel(),
        zr_mm=zr_arr,
        theta_pfp=pfp_arr,
        theta_stress=stress_arr,
        theta_cc=cc_arr,
        kc=kc_arr,
        eta=eta_arr,
        area_m2=area_arr,
        flow_lh=flow_arr,
        config=config,
    )


def get_static_zone_arrays(zones: List[ZoneConfig]) -> Tuple[np.ndarray, ...]:
    """Retourne les vecteurs NumPy des paramètres statiques des zones."""
    return (
        np.array([z.zr_mm for z in zones], dtype=np.float64),
        np.array([z.theta_pfp for z in zones], dtype=np.float64),
        np.array([z.theta_stress for z in zones], dtype=np.float64),
        np.array([z.theta_cc for z in zones], dtype=np.float64),
        np.array([z.kc for z in zones], dtype=np.float64),
        np.array([z.eta for z in zones], dtype=np.float64),
        np.array([z.area_m2 for z in zones], dtype=np.float64),
        np.array([z.flow_lh for z in zones], dtype=np.float64),
    )


class WeatherForecaster:
    """Prédicteur léger de température et d'humidité relative à partir des capteurs récents.

    Combine un ajustement harmonique diurne (période 24 h) sur la fenêtre récente
    avec une persistance décroissante de l'anomalie instantanée. Aucune donnée
    météorologique future cachée n'est utilisée.
    """

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialise les paramètres de prévision depuis la configuration."""
        f_cfg = config["controllers"]["mpc"]["forecaster"]
        s_cfg = config["sensor_noise"]
        self.history_hours = int(f_cfg["history_hours"])
        self.diurnal_blend = float(f_cfg["diurnal_blend"])
        self.persistence_decay = float(f_cfg["persistence_decay"])
        self.temp_min = float(s_cfg["temp_min_c"])
        self.temp_max = float(s_cfg["temp_max_c"])
        self.rh_min = float(s_cfg["rh_min_pct"])
        self.rh_max = float(s_cfg["rh_max_pct"])

    def _forecast_series(
        self,
        values: np.ndarray,
        hours: np.ndarray,
        current_hour: int,
        horizon: int,
        vmin: float,
        vmax: float,
    ) -> np.ndarray:
        """Prédit une série scalaire sur `horizon` heures à partir de son historique récent."""
        hist_vals = np.asarray(values[-self.history_hours :], dtype=np.float64)
        hist_hrs = np.asarray(hours[-self.history_hours :], dtype=np.float64)
        cur_val = float(hist_vals[-1])

        future_hrs = (current_hour + np.arange(1, horizon + 1, dtype=np.float64)) % 24.0
        if len(hist_vals) < 8:
            # Historique trop court pour ajuster une harmonique fiable : persistance simple
            return np.clip(np.full(horizon, cur_val, dtype=np.float64), vmin, vmax)

        # Régression harmonique diurne : y(h) = c0 + c1*sin(2*pi*h/24) + c2*cos(2*pi*h/24)
        ang_hist = 2.0 * np.pi * hist_hrs / 24.0
        design_hist = np.column_stack([np.ones_like(ang_hist), np.sin(ang_hist), np.cos(ang_hist)])
        coeffs, _, _, _ = np.linalg.lstsq(design_hist, hist_vals, rcond=None)

        cur_ang = 2.0 * np.pi * float(current_hour) / 24.0
        cur_harmonic = coeffs[0] + coeffs[1] * np.sin(cur_ang) + coeffs[2] * np.cos(cur_ang)
        anomaly = cur_val - cur_harmonic

        ang_fut = 2.0 * np.pi * future_hrs / 24.0
        harmonic_fut = coeffs[0] + coeffs[1] * np.sin(ang_fut) + coeffs[2] * np.cos(ang_fut)
        decays = self.persistence_decay ** np.arange(1, horizon + 1, dtype=np.float64)

        harmonic_with_anom = harmonic_fut + decays * anomaly
        persistence_curve = cur_val * np.ones(horizon, dtype=np.float64)
        pred = self.diurnal_blend * harmonic_with_anom + (1.0 - self.diurnal_blend) * persistence_curve
        return np.clip(pred, vmin, vmax)

    def forecast(
        self,
        temp_history: np.ndarray,
        rh_history: np.ndarray,
        hour_history: np.ndarray,
        current_hour: int,
        horizon: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Retourne les profils prévus (T_forecast, RH_forecast) de longueur `horizon`."""
        t_fc = self._forecast_series(
            temp_history, hour_history, current_hour, horizon, self.temp_min, self.temp_max
        )
        rh_fc = self._forecast_series(
            rh_history, hour_history, current_hour, horizon, self.rh_min, self.rh_max
        )
        return t_fc, rh_fc

