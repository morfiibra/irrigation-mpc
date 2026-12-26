"""Chargement et mise en cache de données météorologiques réelles pour Safi (Maroc).

Récupère 30 jours de séries horaires historiques (température, humidité relative,
rayonnement solaire à ondes courtes et précipitations) via l'API gratuite
Open-Meteo Archive pour Safi (lat=32.2994, lon=-9.2372), avec mise en cache
dans `data/safi_real_weather.csv` et repli déterministe réaliste hors ligne.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd
import requests

from src.simulator import WeatherSequence, compute_vpd_kpa, generate_weather_sequence


OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
DEFAULT_SAFI_START_DATE = "2024-05-01"
DEFAULT_SAFI_END_DATE = "2024-05-31"


def _compute_et0_from_weather_arrays(
    temp_c: np.ndarray,
    rh_pct: np.ndarray,
    radiation_wm2: np.ndarray,
    config: Dict[str, Any],
) -> np.ndarray:
    """Calcule ET0_true (mm/h) à partir de T, RH et du rayonnement selon la configuration."""
    wcfg = config["weather"]
    fcfg = config["features"]
    et0 = np.zeros_like(temp_c, dtype=np.float64)
    for i in range(len(temp_c)):
        vpd_kpa = compute_vpd_kpa(
            float(temp_c[i]),
            float(rh_pct[i]),
            float(fcfg["magnus_a"]),
            float(fcfg["magnus_b"]),
            float(fcfg["magnus_c"]),
        )
        temp_factor = max(
            0.0,
            (float(temp_c[i]) - float(wcfg["et0_temp_ref_c"])) / float(wcfg["et0_temp_scale_c"]),
        )
        rad = float(radiation_wm2[i])
        val = (
            float(wcfg["et0_rad_coeff"]) * rad * temp_factor
            + float(wcfg["et0_vpd_coeff"]) * vpd_kpa * (0.25 if rad <= 1e-6 else 1.0)
        )
        et0[i] = float(np.clip(val, 0.0, float(wcfg["et0_max_mm_h"])))
    return et0


def fetch_open_meteo_safi_dataframe(
    config: Dict[str, Any],
    start_date: str = DEFAULT_SAFI_START_DATE,
    end_date: str = DEFAULT_SAFI_END_DATE,
) -> pd.DataFrame:
    """Télécharge les séries horaires Open-Meteo Archive pour Safi et calcule ET0."""
    scfg = config["safi_real_weather"]
    params = {
        "latitude": float(scfg["latitude"]),
        "longitude": float(scfg["longitude"]),
        "start_date": start_date,
        "end_date": end_date,
        "hourly": "temperature_2m,relative_humidity_2m,shortwave_radiation,precipitation",
        "timezone": "UTC",
    }
    resp = requests.get(
        OPEN_METEO_ARCHIVE_URL,
        params=params,
        timeout=float(scfg["timeout_sec"]),
    )
    resp.raise_for_status()
    payload = resp.json()
    hourly = payload["hourly"]

    df = pd.DataFrame(
        {
            "time": hourly["time"],
            "T_air_true": pd.to_numeric(hourly["temperature_2m"], errors="coerce"),
            "RH_air_true": pd.to_numeric(hourly["relative_humidity_2m"], errors="coerce"),
            "radiation_wm2": pd.to_numeric(hourly["shortwave_radiation"], errors="coerce"),
            "P_eff_true": pd.to_numeric(hourly["precipitation"], errors="coerce"),
        }
    )
    for col in ["T_air_true", "RH_air_true", "radiation_wm2", "P_eff_true"]:
        df[col] = df[col].interpolate(method="linear").ffill().bfill()
    df["RH_air_true"] = df["RH_air_true"].clip(
        float(config["sensor_noise"]["rh_min_pct"]),
        float(config["sensor_noise"]["rh_max_pct"]),
    )
    df["radiation_wm2"] = df["radiation_wm2"].clip(lower=0.0)
    df["P_eff_true"] = df["P_eff_true"].clip(lower=0.0)

    df["ET0_true"] = _compute_et0_from_weather_arrays(
        df["T_air_true"].to_numpy(dtype=np.float64),
        df["RH_air_true"].to_numpy(dtype=np.float64),
        df["radiation_wm2"].to_numpy(dtype=np.float64),
        config,
    )
    df["source"] = "open-meteo"
    return df


def build_offline_safi_fallback_dataframe(config: Dict[str, Any], n_hours: int) -> pd.DataFrame:
    """Générateur côtier déterministe de repli pour Safi en l'absence d'accès réseau."""
    scfg = config["safi_real_weather"]
    seed = int(config["global"]["random_seed"]) + int(scfg["seed_offset"])
    rng = np.random.default_rng(seed)
    seq = generate_weather_sequence(n_hours, config, rng)
    times = pd.date_range(start=DEFAULT_SAFI_START_DATE, periods=n_hours + 1, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "time": [t.isoformat() for t in times],
            "T_air_true": seq.t_air_true,
            "RH_air_true": seq.rh_air_true,
            "radiation_wm2": seq.radiation_wm2,
            "P_eff_true": seq.p_eff_true,
            "ET0_true": seq.et0_true,
            "source": "offline_fallback",
        }
    )


def load_safi_weather_sequence(
    config: Dict[str, Any],
    data_dir: str | Path | None = None,
    force_refresh: bool = False,
) -> Tuple[WeatherSequence, pd.DataFrame, str]:
    """Charge ou télécharge 30 jours de météo horaire de Safi et retourne WeatherSequence."""
    base_dir = Path(__file__).resolve().parent.parent
    d_dir = Path(data_dir) if data_dir is not None else base_dir / config["paths"]["data_dir"]
    d_dir.mkdir(parents=True, exist_ok=True)

    scfg = config["safi_real_weather"]
    n_hours = int(scfg["n_days"]) * 24
    cache_path = d_dir / str(scfg["cache_filename"])

    df: pd.DataFrame | None = None
    if cache_path.exists() and not force_refresh:
        cached = pd.read_csv(cache_path)
        if len(cached) >= n_hours + 1 and not cached.isna().any().any():
            df = cached

    if df is None:
        try:
            df = fetch_open_meteo_safi_dataframe(config)
            if len(df) < n_hours + 1:
                raise ValueError(f"Série Open-Meteo trop courte ({len(df)} < {n_hours + 1}).")
        except Exception:
            df = build_offline_safi_fallback_dataframe(config, n_hours=n_hours)
        df.to_csv(cache_path, index=False)

    df_slice = df.iloc[: n_hours + 1].reset_index(drop=True)
    source_label = str(df_slice["source"].iloc[0]) if "source" in df_slice.columns else "open-meteo"
    seq = WeatherSequence(
        t_air_true=df_slice["T_air_true"].to_numpy(dtype=np.float64),
        rh_air_true=df_slice["RH_air_true"].to_numpy(dtype=np.float64),
        p_eff_true=df_slice["P_eff_true"].to_numpy(dtype=np.float64),
        radiation_wm2=df_slice["radiation_wm2"].to_numpy(dtype=np.float64),
        et0_true=df_slice["ET0_true"].to_numpy(dtype=np.float64),
    )
    return seq, df_slice, source_label
