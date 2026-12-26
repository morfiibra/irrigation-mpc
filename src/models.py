"""Entraînement, sauvegarde et évaluation multi-horizons des modèles d'apprentissage automatique.

Modèles entraînés sur la variation horaire d'humidité (delta_theta) :
- LinearRegression (avec StandardScaler)
- DecisionTreeRegressor (max_depth=8)
- RandomForestRegressor (100 arbres, max_depth=10)
- XGBRegressor (arrêt anticipé sur le jeu de validation)

Évaluation effectuée sur les épisodes de test face à l'humidité VRAIE aux horizons h = 1..6
en mode 1-pas et en boucle fermée récursive avec le même prédicteur T/RH que les contrôleurs,
ainsi qu'une référence de persistance (theta_{t+h} = theta_t).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from src.features import FEATURE_NAMES, WeatherForecaster, compute_feature_matrix_core


@dataclass
class MetricSummary:
    """Indicateurs de performance de régression (MAE, RMSE, R2)."""

    mae: float
    rmse: float
    r2: float


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> MetricSummary:
    """Calcule MAE, RMSE et R2 entre vérité et prédiction."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return MetricSummary(mae=mae, rmse=rmse, r2=r2)


def build_model_registry(config: Dict[str, Any]) -> Dict[str, Any]:
    """Instancie les 4 modèles à partir des hyperparamètres de la configuration."""
    seed = int(config["global"]["random_seed"])
    mcfg = config["models"]
    dt_cfg = mcfg["decision_tree"]
    rf_cfg = mcfg["random_forest"]
    xgb_cfg = mcfg["xgboost"]

    return {
        "LinearRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "DecisionTree": DecisionTreeRegressor(
            max_depth=int(dt_cfg["max_depth"]),
            min_samples_leaf=int(dt_cfg["min_samples_leaf"]),
            random_state=seed,
        ),
        "RandomForest": RandomForestRegressor(
            n_estimators=int(rf_cfg["n_estimators"]),
            max_depth=int(rf_cfg["max_depth"]),
            min_samples_leaf=int(rf_cfg["min_samples_leaf"]),
            n_jobs=int(rf_cfg["n_jobs"]),
            random_state=seed,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=int(xgb_cfg["n_estimators"]),
            max_depth=int(xgb_cfg["max_depth"]),
            learning_rate=float(xgb_cfg["learning_rate"]),
            subsample=float(xgb_cfg["subsample"]),
            colsample_bytree=float(xgb_cfg["colsample_bytree"]),
            min_child_weight=int(xgb_cfg["min_child_weight"]),
            reg_lambda=float(xgb_cfg["reg_lambda"]),
            early_stopping_rounds=int(xgb_cfg["early_stopping_rounds"]),
            eval_metric=str(xgb_cfg["eval_metric"]),
            n_jobs=int(xgb_cfg["n_jobs"]),
            tree_method=str(xgb_cfg["tree_method"]),
            random_state=seed,
        ),
    }


def _precompute_episode_weather_forecasts(
    df_test: pd.DataFrame,
    config: Dict[str, Any],
    max_horizon: int,
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Précalcule les profils prévus (T_fc, RH_fc) pour chaque épisode et chaque pas t."""
    forecaster = WeatherForecaster(config)
    forecasts: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    # Une seule série météo par épisode (on prend la zone 1 qui partage la même météo)
    z1 = int(df_test["zone_id"].min())
    for ep_id, ep_df in df_test[df_test["zone_id"] == z1].groupby("episode_id", sort=True):
        ep_sorted = ep_df.sort_values("t")
        t_meas = ep_sorted["T_air_meas"].to_numpy(dtype=np.float64)
        rh_meas = ep_sorted["RH_air_meas"].to_numpy(dtype=np.float64)
        hrs = ep_sorted["hour"].to_numpy(dtype=np.int64)
        n_steps = len(t_meas)

        t_fc_all = np.zeros((n_steps, max_horizon), dtype=np.float64)
        rh_fc_all = np.zeros((n_steps, max_horizon), dtype=np.float64)
        for t in range(n_steps):
            t_fc, rh_fc = forecaster.forecast(
                t_meas[: t + 1],
                rh_meas[: t + 1],
                hrs[: t + 1],
                int(hrs[t]),
                max_horizon,
            )
            t_fc_all[t] = t_fc
            rh_fc_all[t] = rh_fc
        forecasts[int(ep_id)] = (t_fc_all, rh_fc_all)

    return forecasts


def evaluate_recursive_horizons(
    models: Dict[str, Any],
    df_test: pd.DataFrame,
    config: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Évalue tous les modèles (+ persistance) sur les horizons h = 1..6 face à theta_true."""
    horizons = [int(h) for h in config["models"]["horizons"]]
    max_h = max(horizons)
    theta_min = float(config["sensor_noise"]["theta_min"])
    theta_max = float(config["sensor_noise"]["theta_max"])

    ep_forecasts = _precompute_episode_weather_forecasts(df_test, config, max_h)

    # Construction des tableaux initiaux par trajectoire (episode_id, zone_id)
    ordered = df_test.sort_values(["episode_id", "zone_id", "t"]).reset_index(drop=True)
    traj_groups = list(ordered.groupby(["episode_id", "zone_id"], sort=False))

    n_valid_list = [len(g) - max_h + 1 for _, g in traj_groups]
    if any(n <= 0 for n in n_valid_list):
        raise ValueError("Les épisodes de test sont trop courts pour l'horizon maximal demandé.")

    # Préparation vectorisée de tous les points de départ valides t = 0 .. L - max_h
    blocks: Dict[str, List[np.ndarray]] = {
        "T_t": [],
        "T_tm1": [],
        "T_tm2": [],
        "RH_t": [],
        "RH_tm1": [],
        "RH_tm2": [],
        "theta_t": [],
        "theta_tm1": [],
        "theta_tm2": [],
        "hour": [],
        "zr_mm": [],
        "theta_pfp": [],
        "theta_stress": [],
        "theta_cc": [],
        "kc": [],
        "eta": [],
        "area_m2": [],
        "flow_lh": [],
    }
    i_net_fut_list = [[] for _ in range(max_h)]
    theta_true_fut_list = [[] for _ in range(max_h)]
    t_fc_fut_list = [[] for _ in range(max_h)]
    rh_fc_fut_list = [[] for _ in range(max_h)]

    for (ep_id, _), grp in traj_groups:
        n_len = len(grp)
        n_valid = n_len - max_h + 1
        sl = slice(0, n_valid)

        t_arr = grp["T_air_meas"].to_numpy(dtype=np.float64)
        rh_arr = grp["RH_air_meas"].to_numpy(dtype=np.float64)
        th_arr = grp["theta_meas"].to_numpy(dtype=np.float64)
        hr_arr = grp["hour"].to_numpy(dtype=np.float64)
        inet_arr = grp["i_net_mm"].to_numpy(dtype=np.float64)
        th_true_next = grp["theta_next_true"].to_numpy(dtype=np.float64)

        idx = np.arange(n_valid)
        idx_m1 = np.maximum(0, idx - 1)
        idx_m2 = np.maximum(0, idx - 2)

        blocks["T_t"].append(t_arr[idx])
        blocks["T_tm1"].append(t_arr[idx_m1])
        blocks["T_tm2"].append(t_arr[idx_m2])
        blocks["RH_t"].append(rh_arr[idx])
        blocks["RH_tm1"].append(rh_arr[idx_m1])
        blocks["RH_tm2"].append(rh_arr[idx_m2])
        blocks["theta_t"].append(th_arr[idx])
        blocks["theta_tm1"].append(th_arr[idx_m1])
        blocks["theta_tm2"].append(th_arr[idx_m2])
        blocks["hour"].append(hr_arr[idx])

        for col in ["zr_mm", "theta_pfp", "theta_stress", "theta_cc", "kc", "eta", "area_m2", "flow_lh"]:
            blocks[col].append(grp[col].to_numpy(dtype=np.float64)[sl])

        t_fc_ep, rh_fc_ep = ep_forecasts[int(ep_id)]
        for h_idx in range(max_h):
            i_net_fut_list[h_idx].append(inet_arr[idx + h_idx])
            theta_true_fut_list[h_idx].append(th_true_next[idx + h_idx])
            t_fc_fut_list[h_idx].append(t_fc_ep[idx, h_idx])
            rh_fc_fut_list[h_idx].append(rh_fc_ep[idx, h_idx])

    init_state = {k: np.concatenate(v) for k, v in blocks.items()}
    i_net_fut = [np.concatenate(lst) for lst in i_net_fut_list]
    theta_true_fut = [np.concatenate(lst) for lst in theta_true_fut_list]
    t_fc_fut = [np.concatenate(lst) for lst in t_fc_fut_list]
    rh_fc_fut = [np.concatenate(lst) for lst in rh_fc_fut_list]

    horizon_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    # Référence de persistance : theta_hat(t+h) = theta_meas(t)
    pers_maes, pers_rmses, pers_r2s = [], [], []
    for h_idx in range(max_h):
        h = h_idx + 1
        m = compute_regression_metrics(theta_true_fut[h_idx], init_state["theta_t"])
        horizon_rows.append(
            {
                "model": "Persistence",
                "horizon_h": h,
                "mae": m.mae,
                "rmse": m.rmse,
                "r2": m.r2,
            }
        )
        pers_maes.append(m.mae)
        pers_rmses.append(m.rmse)
        pers_r2s.append(m.r2)

    summary_rows.append(
        {
            "model": "Persistence",
            "target": "theta_h1_true",
            "mae": pers_maes[0],
            "rmse": pers_rmses[0],
            "r2": pers_r2s[0],
        }
    )
    summary_rows.append(
        {
            "model": "Persistence",
            "target": f"theta_h{max_h}_true",
            "mae": pers_maes[-1],
            "rmse": pers_rmses[-1],
            "r2": pers_r2s[-1],
        }
    )
    summary_rows.append(
        {
            "model": "Persistence",
            "target": f"theta_h1_to_h{max_h}_mean_true",
            "mae": float(np.mean(pers_maes)),
            "rmse": float(np.mean(pers_rmses)),
            "r2": float(np.mean(pers_r2s)),
        }
    )

    # Évaluation 1-pas sur delta_theta brut + récursif h=1..6 pour chaque modèle entraîné
    X_test_1step = ordered[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_test_delta = ordered["delta_theta"].to_numpy(dtype=np.float64)

    for model_name, model in models.items():
        # 1) Métrique 1-pas sur delta_theta mesuré
        delta_pred_1step = model.predict(X_test_1step)
        m_delta = compute_regression_metrics(y_test_delta, delta_pred_1step)
        summary_rows.append(
            {
                "model": model_name,
                "target": "delta_theta_meas_1step",
                "mae": m_delta.mae,
                "rmse": m_delta.rmse,
                "r2": m_delta.r2,
            }
        )

        # 2) Déroulement récursif en boucle fermée h = 1..max_h avec T/RH prévus
        th_t = init_state["theta_t"].copy()
        th_tm1 = init_state["theta_tm1"].copy()
        th_tm2 = init_state["theta_tm2"].copy()
        t_t = init_state["T_t"].copy()
        t_tm1 = init_state["T_tm1"].copy()
        t_tm2 = init_state["T_tm2"].copy()
        rh_t = init_state["RH_t"].copy()
        rh_tm1 = init_state["RH_tm1"].copy()
        rh_tm2 = init_state["RH_tm2"].copy()
        hr_t = init_state["hour"].copy()

        m_maes, m_rmses, m_r2s = [], [], []
        for h_idx in range(max_h):
            h = h_idx + 1
            x_mat = compute_feature_matrix_core(
                temp_t=t_t,
                temp_tm1=t_tm1,
                temp_tm2=t_tm2,
                rh_t=rh_t,
                rh_tm1=rh_tm1,
                rh_tm2=rh_tm2,
                theta_t=th_t,
                theta_tm1=th_tm1,
                theta_tm2=th_tm2,
                hour=hr_t,
                i_net_mm=i_net_fut[h_idx],
                zr_mm=init_state["zr_mm"],
                theta_pfp=init_state["theta_pfp"],
                theta_stress=init_state["theta_stress"],
                theta_cc=init_state["theta_cc"],
                kc=init_state["kc"],
                eta=init_state["eta"],
                area_m2=init_state["area_m2"],
                flow_lh=init_state["flow_lh"],
                config=config,
            )
            delta_hat = model.predict(x_mat)
            th_next = np.clip(th_t + delta_hat, theta_min, theta_max)

            m_h = compute_regression_metrics(theta_true_fut[h_idx], th_next)
            horizon_rows.append(
                {
                    "model": model_name,
                    "horizon_h": h,
                    "mae": m_h.mae,
                    "rmse": m_h.rmse,
                    "r2": m_h.r2,
                }
            )
            m_maes.append(m_h.mae)
            m_rmses.append(m_h.rmse)
            m_r2s.append(m_h.r2)

            # Mise à jour des retards pour le pas suivant
            th_tm2, th_tm1, th_t = th_tm1, th_t, th_next
            t_tm2, t_tm1, t_t = t_tm1, t_t, t_fc_fut[h_idx]
            rh_tm2, rh_tm1, rh_t = rh_tm1, rh_t, rh_fc_fut[h_idx]
            hr_t = (hr_t + 1.0) % 24.0

        summary_rows.append(
            {
                "model": model_name,
                "target": "theta_h1_true",
                "mae": m_maes[0],
                "rmse": m_rmses[0],
                "r2": m_r2s[0],
            }
        )
        summary_rows.append(
            {
                "model": model_name,
                "target": f"theta_h{max_h}_true",
                "mae": m_maes[-1],
                "rmse": m_rmses[-1],
                "r2": m_r2s[-1],
            }
        )
        summary_rows.append(
            {
                "model": model_name,
                "target": f"theta_h1_to_h{max_h}_mean_true",
                "mae": float(np.mean(m_maes)),
                "rmse": float(np.mean(m_rmses)),
                "r2": float(np.mean(m_r2s)),
            }
        )

    return pd.DataFrame(summary_rows), pd.DataFrame(horizon_rows)


def train_and_evaluate_models(
    config: Dict[str, Any],
    data_dir: str | Path | None = None,
    models_dir: str | Path | None = None,
    results_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Entraîne les modèles sur train.csv, évalue sur test.csv et exporte artefacts + CSV."""
    base_dir = Path(__file__).resolve().parent.parent
    d_dir = Path(data_dir) if data_dir is not None else base_dir / config["paths"]["data_dir"]
    m_dir = Path(models_dir) if models_dir is not None else base_dir / config["paths"]["models_dir"]
    r_dir = Path(results_dir) if results_dir is not None else base_dir / config["paths"]["results_dir"]

    m_dir.mkdir(parents=True, exist_ok=True)
    r_dir.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(d_dir / "train.csv")
    df_val = pd.read_csv(d_dir / "val.csv")
    df_test = pd.read_csv(d_dir / "test.csv")

    X_train = df_train[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_train = df_train["delta_theta"].to_numpy(dtype=np.float64)

    X_val = df_val[FEATURE_NAMES].to_numpy(dtype=np.float64)
    y_val = df_val["delta_theta"].to_numpy(dtype=np.float64)

    registry = build_model_registry(config)
    trained_models: Dict[str, Any] = {}

    for name, model in registry.items():
        if name == "XGBoost":
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
        else:
            model.fit(X_train, y_train)
        trained_models[name] = model
        joblib.dump(model, m_dir / f"{name.lower()}.joblib")

    joblib.dump(FEATURE_NAMES, m_dir / "feature_names.joblib")

    metrics_df, horizon_df = evaluate_recursive_horizons(trained_models, df_test, config)
    metrics_df.to_csv(r_dir / "ml_metrics.csv", index=False)
    horizon_df.to_csv(r_dir / "ml_horizon_metrics.csv", index=False)

    xgb_imp = trained_models["XGBoost"].feature_importances_
    rf_imp = trained_models["RandomForest"].feature_importances_
    dt_imp = trained_models["DecisionTree"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "xgboost_importance": xgb_imp,
            "random_forest_importance": rf_imp,
            "decision_tree_importance": dt_imp,
        }
    ).sort_values("xgboost_importance", ascending=False, ignore_index=True)
    imp_df.to_csv(r_dir / "feature_importance.csv", index=False)

    return {
        "models": trained_models,
        "ml_metrics": metrics_df,
        "ml_horizon_metrics": horizon_df,
        "feature_importance": imp_df,
    }
