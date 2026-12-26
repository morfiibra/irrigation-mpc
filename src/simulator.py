"""Simulateur hydrologique horaire multi-zones et générateur météorologique synthétique.

Ce module implémente :
1. Les structures de données typées pour les parcelles (zones), la météo cachée,
   les observations bruitées des capteurs virtuels et les informations internes d'évaluation.
2. Un générateur météorologique stochastique (vagues chaudes/fraîches, cycle diurne,
   pluie intermittente, humidité relative corrélée, rayonnement solaire caché).
3. Un proxy simplifié d'évapotranspiration de référence ET0 piloté par le rayonnement
   et le déficit de pression de vapeur (il ne s'agit PAS de l'équation de Penman-Monteith).
4. Le bilan hydrique horaire par zone sous contrainte d'électrovanne unique, avec
   vérification stricte de la conservation de masse (< 1e-9).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
import numpy as np


@dataclass(frozen=True)
class ZoneConfig:
    """Paramètres agronomiques et hydrauliques d'une parcelle d'irrigation."""

    zone_id: int
    name: str
    zr_mm: float
    theta_pfp: float
    theta_stress: float
    theta_cc: float
    kc: float
    area_m2: float
    flow_lh: float
    eta: float
    drainage_rate: float

    @property
    def s_pfp_mm(self) -> float:
        """Stock hydrique au point de flétrissement permanent (mm)."""
        return self.theta_pfp * self.zr_mm

    @property
    def s_stress_mm(self) -> float:
        """Stock hydrique au seuil de stress hydrique (mm)."""
        return self.theta_stress * self.zr_mm

    @property
    def s_cc_mm(self) -> float:
        """Stock hydrique à la capacité au champ (mm)."""
        return self.theta_cc * self.zr_mm


@dataclass
class WeatherSequence:
    """Série météorologique complète sur un épisode (états vrais cachés)."""

    t_air_true: np.ndarray
    rh_air_true: np.ndarray
    p_eff_true: np.ndarray
    radiation_wm2: np.ndarray
    et0_true: np.ndarray


@dataclass
class EpisodePerturbations:
    """Paramètres optionnels de perturbation physique pour l'analyse de sensibilité ou la randomisation."""

    name: str = "Nominal"
    drainage_rate_override: Optional[float] = None
    kc_multiplier: float | List[float] = 1.0
    zr_multiplier: float | List[float] = 1.0
    noise_multiplier: float = 1.0


def build_zones_from_config(
    config: Dict[str, Any],
    perturbations: Optional[EpisodePerturbations] = None,
) -> List[ZoneConfig]:
    """Construit la liste des objets ZoneConfig à partir du dictionnaire de configuration."""
    pert = perturbations or EpisodePerturbations()
    zones: List[ZoneConfig] = []
    for idx, raw in enumerate(config["zones"]):
        drainage = (
            pert.drainage_rate_override
            if pert.drainage_rate_override is not None
            else float(raw["drainage_rate"])
        )
        kc_mult = (
            float(pert.kc_multiplier[idx])
            if isinstance(pert.kc_multiplier, (list, tuple, np.ndarray))
            else float(pert.kc_multiplier)
        )
        zr_mult = (
            float(pert.zr_multiplier[idx])
            if isinstance(pert.zr_multiplier, (list, tuple, np.ndarray))
            else float(pert.zr_multiplier)
        )
        zones.append(
            ZoneConfig(
                zone_id=int(raw["id"]),
                name=str(raw["name"]),
                zr_mm=float(raw["zr_mm"]) * zr_mult,
                theta_pfp=float(raw["theta_pfp"]),
                theta_stress=float(raw["theta_stress"]),
                theta_cc=float(raw["theta_cc"]),
                kc=float(raw["kc"]) * kc_mult,
                area_m2=float(raw["area_m2"]),
                flow_lh=float(raw["flow_lh"]),
                eta=float(raw["eta"]),
                drainage_rate=drainage,
            )
        )
    return zones


def compute_vpd_kpa(temp_c: float, rh_pct: float, magnus_a: float, magnus_b: float, magnus_c: float) -> float:
    """Calcule le déficit de pression de vapeur (kPa) via la formule de Magnus-Tetens."""
    es = magnus_a * math.exp((magnus_b * temp_c) / (temp_c + magnus_c))
    return max(0.0, es * (1.0 - rh_pct / 100.0))


def generate_weather_sequence(
    n_hours: int,
    config: Dict[str, Any],
    rng: np.random.Generator,
) -> WeatherSequence:
    """Génère une séquence météorologique horaire synthétique réaliste.

    Combine des vagues chaudes/fraîches multi-jours (processus AR(1)), un cycle
    diurne de température, des épisodes pluvieux intermittents (chaîne de Markov +
    loi Gamma), une humidité relative corrélée à la température et à la pluie, un
    rayonnement solaire diurne atténué par les nuages, et un proxy simplifié d'ET0
    piloté par le rayonnement (et non l'équation complète de Penman-Monteith).
    """
    wcfg = config["weather"]
    fcfg = config["features"]
    scfg = config["sensor_noise"]

    total_steps = n_hours + 1
    t_air = np.zeros(total_steps, dtype=np.float64)
    rh_air = np.zeros(total_steps, dtype=np.float64)
    p_eff = np.zeros(total_steps, dtype=np.float64)
    radiation = np.zeros(total_steps, dtype=np.float64)
    et0 = np.zeros(total_steps, dtype=np.float64)

    episode_mean_temp = float(wcfg["base_temp_mean_c"]) + rng.normal(0.0, float(wcfg["temp_mean_std_c"]))
    diurnal_amp = max(
        1.5,
        float(wcfg["diurnal_temp_amp_base_c"]) + rng.normal(0.0, float(wcfg["diurnal_temp_amp_std_c"])),
    )

    spell_anomaly = rng.normal(0.0, float(wcfg["temp_mean_std_c"]))
    rh_anomaly = 0.0
    raining = False

    sunrise = float(wcfg["solar_sunrise_hour"])
    sunset = float(wcfg["solar_sunset_hour"])
    day_len = max(1.0, sunset - sunrise)
    peak_hour = float(wcfg["temp_peak_hour"])

    for t in range(total_steps):
        hour = t % 24
        # Vagues chaudes / fraîches multi-jours : évolution lente chaque heure
        spell_anomaly = (
            float(wcfg["spell_ar_coef"]) * spell_anomaly
            + rng.normal(0.0, float(wcfg["spell_noise_std_c"]) / math.sqrt(24.0))
        )

        # Pluie intermittente (chaîne de Markov à 2 états)
        rain_prob = float(wcfg["rain_persistence_prob"]) if raining else float(wcfg["rain_prob_base"])
        raining = bool(rng.random() < rain_prob)
        if raining:
            rain_mm = float(
                rng.gamma(float(wcfg["rain_gamma_shape"]), float(wcfg["rain_gamma_scale_mm"]))
            )
            rain_mm = min(rain_mm, float(wcfg["rain_max_mm_h"]))
        else:
            rain_mm = 0.0
        p_eff[t] = rain_mm

        # Cycle diurne de température avec déphasage vers l'après-midi et refroidissement pluvieux
        diurnal_phase = 2.0 * math.pi * (hour - (peak_hour - 6.0)) / 24.0
        temp_val = (
            episode_mean_temp
            + spell_anomaly
            + diurnal_amp * math.sin(diurnal_phase)
            - (float(wcfg["rain_temp_drop_c"]) if raining else 0.0)
            + rng.normal(0.0, float(wcfg["temp_hourly_noise_c"]))
        )
        temp_val = float(np.clip(temp_val, float(scfg["temp_min_c"]), float(scfg["temp_max_c"])))
        t_air[t] = temp_val

        # Humidité relative corrélée négativement à la température et positivement à la pluie
        rh_anomaly = float(wcfg["rh_ar_coef"]) * rh_anomaly + rng.normal(0.0, float(wcfg["rh_noise_std_pct"]))
        rh_val = (
            float(wcfg["rh_base_pct"])
            + float(wcfg["rh_temp_slope_pct_per_c"]) * (temp_val - float(wcfg["base_temp_mean_c"]))
            + (float(wcfg["rh_rain_boost_pct"]) if raining else 0.0)
            + rh_anomaly
        )
        rh_val = float(np.clip(rh_val, float(scfg["rh_min_pct"]), float(scfg["rh_max_pct"])))
        rh_air[t] = rh_val

        # Rayonnement solaire caché (W/m2)
        if sunrise < hour < sunset:
            solar_phase = math.pi * (hour - sunrise) / day_len
            clear_sky_rad = float(wcfg["solar_peak_wm2"]) * math.sin(solar_phase)
            cloud_factor = 1.0 - float(wcfg["solar_cloud_rh_slope"]) * max(0.0, rh_val - 40.0)
            if raining:
                cloud_factor *= float(wcfg["solar_cloud_rain_factor"])
            rad_val = max(0.0, clear_sky_rad * max(0.1, cloud_factor))
        else:
            rad_val = 0.0
        radiation[t] = rad_val

        # Proxy simplifié d'ET0 piloté par le rayonnement et le VPD (PAS Penman-Monteith)
        vpd_kpa = compute_vpd_kpa(
            temp_val,
            rh_val,
            float(fcfg["magnus_a"]),
            float(fcfg["magnus_b"]),
            float(fcfg["magnus_c"]),
        )
        temp_factor = max(
            0.0,
            (temp_val - float(wcfg["et0_temp_ref_c"])) / float(wcfg["et0_temp_scale_c"]),
        )
        et0_val = (
            float(wcfg["et0_rad_coeff"]) * rad_val * temp_factor
            + float(wcfg["et0_vpd_coeff"]) * vpd_kpa * (0.25 if rad_val == 0.0 else 1.0)
        )
        et0[t] = float(np.clip(et0_val, 0.0, float(wcfg["et0_max_mm_h"])))

    return WeatherSequence(
        t_air_true=t_air,
        rh_air_true=rh_air,
        p_eff_true=p_eff,
        radiation_wm2=radiation,
        et0_true=et0,
    )


class HydrologicalSimulator:
    """Simulateur hydrologique horaire multi-zones à capteurs virtuels.

    Les états vrais (S_true, ET0_true, P_eff_true, rayonnement solaire) sont
    encapsulés en interne et ne sont jamais exposés dans `get_observation()`.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        perturbations: Optional[EpisodePerturbations] = None,
    ) -> None:
        """Initialise le simulateur à partir de la configuration et de perturbations optionnelles."""
        self.config = config
        self.perturbations = perturbations or EpisodePerturbations()
        self.zones: List[ZoneConfig] = build_zones_from_config(config, self.perturbations)
        self.n_zones = int(config["global"]["n_zones"])
        self.dt_hours = float(config["global"]["dt_hours"])
        self.pump_max_flow_lh = float(config["global"]["pump_max_flow_lh"])
        self.l_per_m3 = float(config["global"]["l_per_m3"])
        self.mm_per_l_m2 = float(config["global"]["mm_per_l_m2"])
        self.mass_balance_tol = float(config["global"]["mass_balance_tol"])

        self.episode_hours = int(config["dataset"]["episode_hours"])
        self._weather: Optional[WeatherSequence] = None
        self._noise_t: Optional[np.ndarray] = None
        self._noise_rh: Optional[np.ndarray] = None
        self._noise_theta: Optional[np.ndarray] = None
        self._s_true: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self._t: int = 0

    def reset(
        self,
        seed: Optional[int] = None,
        episode_hours: Optional[int] = None,
        initial_saturation: Optional[np.ndarray] = None,
        weather: Optional[WeatherSequence] = None,
    ) -> Dict[str, Any]:
        """Réinitialise le simulateur pour un nouvel épisode et retourne la première observation."""
        base_seed = int(self.config["global"]["random_seed"]) if seed is None else int(seed)
        rng = np.random.default_rng(base_seed)

        self.episode_hours = int(episode_hours) if episode_hours is not None else int(
            self.config["dataset"]["episode_hours"]
        )

        # Génération météo (ou réutilisation d'une série fournie pour comparaisons appariées)
        self._weather = (
            weather
            if weather is not None
            else generate_weather_sequence(self.episode_hours, self.config, rng)
        )

        # Génération préalable du bruit de mesure (identique pour toutes les stratégies à graine fixée)
        scfg = self.config["sensor_noise"]
        noise_mult = float(self.perturbations.noise_multiplier)
        noise_rng = np.random.default_rng(base_seed + 99991)
        total_steps = self.episode_hours + 1
        self._noise_t = noise_rng.normal(0.0, float(scfg["temp_sigma_c"]) * noise_mult, size=total_steps)
        self._noise_rh = noise_rng.normal(0.0, float(scfg["rh_sigma_pct"]) * noise_mult, size=total_steps)
        self._noise_theta = noise_rng.normal(
            0.0,
            float(scfg["theta_sigma"]) * noise_mult,
            size=(total_steps, self.n_zones),
        )

        # Initialisation des stocks hydriques vrais à partir de la saturation relative
        if initial_saturation is None:
            sat_min = float(self.config["dataset"]["initial_saturation_min"])
            sat_max = float(self.config["dataset"]["initial_saturation_max"])
            sat_rng = np.random.default_rng(base_seed + 55553)
            sat = sat_rng.uniform(sat_min, sat_max, size=self.n_zones)
        else:
            sat = np.asarray(initial_saturation, dtype=np.float64)
            if sat.shape != (self.n_zones,):
                raise ValueError(f"initial_saturation doit avoir la forme ({self.n_zones},), reçu {sat.shape}.")

        for idx, zone in enumerate(self.zones):
            theta_init = zone.theta_pfp + float(sat[idx]) * (zone.theta_cc - zone.theta_pfp)
            self._s_true[idx] = theta_init * zone.zr_mm

        self._t = 0
        return self.get_observation()

    def get_observation(self) -> Dict[str, Any]:
        """Retourne uniquement les grandeurs observables par capteurs virtuels.

        Clés retournées : t, hour, T_air_meas, RH_air_meas, theta_meas (forme (4,)).
        Les états vrais (S_true, ET0_true, P_eff_true, rayonnement) ne sont jamais exposés.
        """
        if self._weather is None or self._noise_t is None or self._noise_rh is None or self._noise_theta is None:
            raise RuntimeError("Le simulateur doit être réinitialisé avec reset() avant get_observation().")

        scfg = self.config["sensor_noise"]
        idx = min(self._t, self.episode_hours)

        t_meas = float(
            np.clip(
                self._weather.t_air_true[idx] + self._noise_t[idx],
                float(scfg["temp_min_c"]),
                float(scfg["temp_max_c"]),
            )
        )
        rh_meas = float(
            np.clip(
                self._weather.rh_air_true[idx] + self._noise_rh[idx],
                float(scfg["rh_min_pct"]),
                float(scfg["rh_max_pct"]),
            )
        )

        zr_arr = np.array([z.zr_mm for z in self.zones], dtype=np.float64)
        theta_true = self._s_true / zr_arr
        theta_meas = np.clip(
            theta_true + self._noise_theta[idx],
            float(scfg["theta_min"]),
            float(scfg["theta_max"]),
        ).astype(np.float64)

        return {
            "t": int(self._t),
            "hour": int(self._t % 24),
            "T_air_meas": t_meas,
            "RH_air_meas": rh_meas,
            "theta_meas": theta_meas,
        }

    def inject_ambient_measurement(self, temp_c: float, rh_pct: float, p_eff_mm: float = 0.0) -> None:
        """Injecte une mesure ambiante réelle (DHT22) pour piloter les zones virtuelles en mode HIL."""
        if self._weather is None:
            raise RuntimeError("Le simulateur doit être réinitialisé avec reset() avant inject_ambient_measurement().")
        idx = min(self._t, self.episode_hours)
        wcfg = self.config["weather"]
        fcfg = self.config["features"]
        scfg = self.config["sensor_noise"]

        t_clip = float(np.clip(temp_c, float(scfg["temp_min_c"]), float(scfg["temp_max_c"])))
        rh_clip = float(np.clip(rh_pct, float(scfg["rh_min_pct"]), float(scfg["rh_max_pct"])))
        self._weather.t_air_true[idx] = t_clip
        self._weather.rh_air_true[idx] = rh_clip
        self._weather.p_eff_true[idx] = max(0.0, float(p_eff_mm))

        # Recalcule ET0 cohérente avec la mesure réelle DHT22 et l'heure courante
        hour = idx % 24
        sunrise = float(wcfg["solar_sunrise_hour"])
        sunset = float(wcfg["solar_sunset_hour"])
        day_len = max(1.0, sunset - sunrise)
        if sunrise < hour < sunset:
            solar_phase = math.pi * (hour - sunrise) / day_len
            clear_sky_rad = float(wcfg["solar_peak_wm2"]) * math.sin(solar_phase)
            cloud_factor = max(0.1, 1.0 - float(wcfg["solar_cloud_rh_slope"]) * max(0.0, rh_clip - 40.0))
            rad_val = max(0.0, clear_sky_rad * cloud_factor)
        else:
            rad_val = 0.0
        self._weather.radiation_wm2[idx] = rad_val

        vpd_kpa = compute_vpd_kpa(
            t_clip,
            rh_clip,
            float(fcfg["magnus_a"]),
            float(fcfg["magnus_b"]),
            float(fcfg["magnus_c"]),
        )
        temp_factor = max(0.0, (t_clip - float(wcfg["et0_temp_ref_c"])) / float(wcfg["et0_temp_scale_c"]))
        et0_val = (
            float(wcfg["et0_rad_coeff"]) * rad_val * temp_factor
            + float(wcfg["et0_vpd_coeff"]) * vpd_kpa * (0.25 if rad_val == 0.0 else 1.0)
        )
        self._weather.et0_true[idx] = float(np.clip(et0_val, 0.0, float(wcfg["et0_max_mm_h"])))

    def compute_zone_net_irrigation_mm(self, action: int) -> Tuple[np.ndarray, np.ndarray]:
        """Calcule l'irrigation nette I_net (mm) et le volume brut V (L) pour une action donnée."""
        if not (0 <= action <= self.n_zones):
            raise ValueError(f"Action invalide {action} : doit être dans {{0..{self.n_zones}}}.")
        i_net = np.zeros(self.n_zones, dtype=np.float64)
        v_liters = np.zeros(self.n_zones, dtype=np.float64)
        if action > 0:
            z_idx = action - 1
            zone = self.zones[z_idx]
            q_effective = min(zone.flow_lh, self.pump_max_flow_lh)
            tau = 1.0
            vol_l = q_effective * tau * self.dt_hours
            v_liters[z_idx] = vol_l
            i_net[z_idx] = zone.eta * vol_l / zone.area_m2 * self.mm_per_l_m2
        return i_net, v_liters

    def step(self, action: int) -> Tuple[Dict[str, Any], Dict[str, Any], bool]:
        """Avance la simulation d'un pas horaire et retourne (observation, internal_info, done)."""
        if self._weather is None:
            raise RuntimeError("Le simulateur doit être réinitialisé avec reset() avant step().")
        if self._t >= self.episode_hours:
            raise RuntimeError("L'épisode est déjà terminé ; appelez reset() pour recommencer.")

        action_int = int(action)
        i_net_arr, v_liters_arr = self.compute_zone_net_irrigation_mm(action_int)

        p_eff = float(self._weather.p_eff_true[self._t])
        et0 = float(self._weather.et0_true[self._t])
        rad = float(self._weather.radiation_wm2[self._t])
        t_true = float(self._weather.t_air_true[self._t])
        rh_true = float(self._weather.rh_air_true[self._t])

        s_prev = self._s_true.copy()
        s_next = np.zeros(self.n_zones, dtype=np.float64)
        theta_prev = np.zeros(self.n_zones, dtype=np.float64)
        theta_next = np.zeros(self.n_zones, dtype=np.float64)
        d_arr = np.zeros(self.n_zones, dtype=np.float64)
        et_arr = np.zeros(self.n_zones, dtype=np.float64)
        ks_arr = np.zeros(self.n_zones, dtype=np.float64)

        for idx, zone in enumerate(self.zones):
            s = float(s_prev[idx])
            theta = s / zone.zr_mm
            theta_prev[idx] = theta

            i_net = float(i_net_arr[idx])
            w = s + p_eff + i_net
            drain = zone.drainage_rate * max(0.0, w - zone.s_cc_mm)

            if theta <= zone.theta_pfp:
                ks = 0.0
            elif theta >= zone.theta_stress:
                ks = 1.0
            else:
                ks = (theta - zone.theta_pfp) / (zone.theta_stress - zone.theta_pfp)

            et_pot = ks * zone.kc * et0 * self.dt_hours
            et_actual = min(et_pot, max(0.0, w - drain))
            s_new = w - drain - et_actual

            # Vérification stricte de la conservation de masse à chaque zone et chaque pas
            mass_err = abs((s_new - s) - (p_eff + i_net - et_actual - drain))
            assert mass_err < self.mass_balance_tol, (
                f"Erreur de conservation de masse sur la zone {zone.name} à t={self._t} : {mass_err}"
            )

            s_next[idx] = s_new
            theta_next[idx] = s_new / zone.zr_mm
            d_arr[idx] = drain
            et_arr[idx] = et_actual
            ks_arr[idx] = ks

        self._s_true = s_next
        step_t = self._t
        self._t += 1
        done = self._t >= self.episode_hours

        obs = self.get_observation()
        internal_info: Dict[str, Any] = {
            "t": step_t,
            "action": action_int,
            "S_prev_true": s_prev,
            "S_true": s_next.copy(),
            "theta_prev_true": theta_prev,
            "theta_true": theta_next,
            "ET0_true": et0,
            "P_eff_true": p_eff,
            "radiation_wm2": rad,
            "T_air_true": t_true,
            "RH_air_true": rh_true,
            "I_net": i_net_arr,
            "V_liters": v_liters_arr,
            "D_true": d_arr,
            "ET_true": et_arr,
            "Ks_true": ks_arr,
        }
        return obs, internal_info, done
