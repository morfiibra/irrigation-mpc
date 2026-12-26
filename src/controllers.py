"""Stratégies de commande d'irrigation multi-zones : Hystérésis (A), MPC Physique (B) et MPC XGBoost (C).

Les stratégies B et C héritent d'une classe de base commune `BaseMPCController` et
partagent exactement les mêmes objets pour :
- le générateur de 125 séquences admissibles (`SequenceGenerator`),
- la fonction de coût quadratique et ses poids (`MPCCostEvaluator`, `MPCWeights`),
- la contrainte de budget hydrique glissant sur 24 h (`RollingBudgetChecker`),
- la pénalité de commutation des vannes,
- le repli sur hystérésis avec compteur (`HysteresisController`),
- le prédicteur léger T/RH (`WeatherForecaster`).

La seule différence entre B et C réside dans le modèle de transition utilisé pour
prédire l'humidité future sur l'horizon de 6 heures.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import itertools
import os
from typing import Any, Deque, Dict, List, Optional, Tuple
import numpy as np

from src.features import WeatherForecaster, compute_vpd_array, extract_features_vectorized, get_static_zone_arrays
from src.simulator import WeatherSequence, ZoneConfig


@dataclass(frozen=True)
class MPCWeights:
    """Pondérations de la fonction de coût du MPC."""

    w_water: float
    w_stress: float
    w_excess: float
    w_switch: float

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "MPCWeights":
        """Construit un objet MPCWeights à partir d'un dictionnaire YAML."""
        return cls(
            w_water=float(raw["w_water"]),
            w_stress=float(raw["w_stress"]),
            w_excess=float(raw["w_excess"]),
            w_switch=float(raw["w_switch"]),
        )


class BaseController(ABC):
    """Classe de base abstraite pour tous les contrôleurs d'irrigation."""

    def __init__(self, zones: List[ZoneConfig], config: Dict[str, Any]) -> None:
        """Initialise le contrôleur avec les paramètres statiques des zones."""
        self.zones = zones
        self.config = config
        self.n_zones = len(zones)
        self.dt_hours = float(config["global"]["dt_hours"])
        self.pump_max_flow_lh = float(config["global"]["pump_max_flow_lh"])
        self.mm_per_l_m2 = float(config["global"]["mm_per_l_m2"])
        self.last_action: int = 0
        self.last_best_predicted_theta: Optional[np.ndarray] = None
        self.last_best_cand_idx: Optional[int] = None

    def reset(self) -> None:
        """Réinitialise l'état interne du contrôleur en début d'épisode."""
        self.last_action = 0
        self.last_best_predicted_theta = None
        self.last_best_cand_idx = None

    def compute_action_volume_and_inet(self, action: int) -> Tuple[float, np.ndarray]:
        """Calcule le volume brut (L) et la lame nette (mm) par zone pour une action."""
        i_net = np.zeros(self.n_zones, dtype=np.float64)
        vol_l = 0.0
        if action > 0:
            z_idx = action - 1
            zone = self.zones[z_idx]
            q_eff = min(zone.flow_lh, self.pump_max_flow_lh)
            vol_l = q_eff * self.dt_hours
            i_net[z_idx] = zone.eta * vol_l / zone.area_m2 * self.mm_per_l_m2
        return vol_l, i_net

    @abstractmethod
    def select_action(self, observation: Dict[str, Any]) -> int:
        """Choisit une action dans {0..n_zones} à partir de la seule observation capteur."""


class HysteresisController(BaseController):
    """Stratégie A : commande par hystérésis avec priorité au déficit normalisé."""

    def __init__(self, zones: List[ZoneConfig], config: Dict[str, Any]) -> None:
        """Initialise les seuils d'ouverture et de fermeture par zone."""
        super().__init__(zones, config)
        hcfg = config["controllers"]["hysteresis"]
        self.open_fraction = float(hcfg["open_fraction"])
        self.close_fraction = float(hcfg["close_fraction"])
        self.active_states: np.ndarray = np.zeros(self.n_zones, dtype=bool)

    def reset(self) -> None:
        """Réinitialise les états d'hystérésis de toutes les parcelles."""
        super().reset()
        self.active_states = np.zeros(self.n_zones, dtype=bool)

    def select_action(self, observation: Dict[str, Any]) -> int:
        """Met à jour l'état d'hystérésis par zone et sélectionne la zone prioritaire."""
        theta_meas = np.asarray(observation["theta_meas"], dtype=np.float64)

        for idx, z in enumerate(self.zones):
            open_th = z.theta_stress + self.open_fraction * (z.theta_cc - z.theta_stress)
            close_th = z.theta_stress + self.close_fraction * (z.theta_cc - z.theta_stress)
            if theta_meas[idx] < open_th:
                self.active_states[idx] = True
            elif theta_meas[idx] >= close_th:
                self.active_states[idx] = False

        active_indices = np.where(self.active_states)[0]
        if len(active_indices) == 0:
            self.last_action = 0
            return 0

        best_zone_idx = int(active_indices[0])
        best_deficit = -np.inf
        for idx in active_indices:
            z = self.zones[int(idx)]
            denom = max(1e-9, z.theta_stress - z.theta_pfp)
            norm_deficit = (z.theta_stress - theta_meas[int(idx)]) / denom
            if norm_deficit > best_deficit:
                best_deficit = norm_deficit
                best_zone_idx = int(idx)

        action = best_zone_idx + 1
        self.last_action = action
        return action


class SequenceGenerator:
    """Générateur des 125 séquences admissibles à électrovanne unique sur l'horizon."""

    def __init__(self, zones: List[ZoneConfig], config: Dict[str, Any]) -> None:
        """Construit les séquences bloc (125, 3), horaires (125, 6) et apports associés."""
        mcfg = config["controllers"]["mpc"]
        self.horizon_hours = int(mcfg["horizon_hours"])
        self.n_blocks = int(mcfg["n_blocks"])
        self.block_hours = int(mcfg["block_hours"])
        self.n_actions = int(mcfg["n_actions"])
        if self.n_blocks * self.block_hours != self.horizon_hours:
            raise ValueError("n_blocks * block_hours doit être égal à horizon_hours.")

        dt_hours = float(config["global"]["dt_hours"])
        pump_max = float(config["global"]["pump_max_flow_lh"])
        mm_per_l_m2 = float(config["global"]["mm_per_l_m2"])
        n_zones = len(zones)

        block_seqs = np.array(
            list(itertools.product(range(self.n_actions), repeat=self.n_blocks)),
            dtype=np.int64,
        )
        hourly_seqs = np.repeat(block_seqs, self.block_hours, axis=1)

        n_cands = hourly_seqs.shape[0]
        cand_i_net = np.zeros((n_cands, self.horizon_hours, n_zones), dtype=np.float64)
        cand_v_liters = np.zeros((n_cands, self.horizon_hours), dtype=np.float64)

        for action in range(1, n_zones + 1):
            z_idx = action - 1
            z = zones[z_idx]
            vol_l = min(z.flow_lh, pump_max) * dt_hours
            i_net = z.eta * vol_l / z.area_m2 * mm_per_l_m2
            mask = hourly_seqs == action
            cand_v_liters[mask] = vol_l
            cand_i_net[mask, z_idx] = i_net

        self.block_sequences: np.ndarray = block_seqs
        self.hourly_sequences: np.ndarray = hourly_seqs
        self.candidate_i_net: np.ndarray = cand_i_net
        self.candidate_v_liters: np.ndarray = cand_v_liters


class RollingBudgetChecker:
    """Vérificateur de la contrainte de budget hydrique glissant sur 24 heures."""

    def __init__(self, config: Dict[str, Any]) -> None:
        """Initialise la capacité journalière en litres et l'historique glissant."""
        self.l_per_m3 = float(config["global"]["l_per_m3"])
        self.daily_budget_m3 = float(config["global"]["daily_water_budget_m3"])
        self.budget_liters = self.daily_budget_m3 * self.l_per_m3
        self.history: Deque[float] = deque(maxlen=23)

    def reset(self) -> None:
        """Vide l'historique des volumes pompés sur les 23 dernières heures."""
        self.history.clear()

    def record_volume(self, volume_liters: float) -> None:
        """Enregistre le volume réellement soutiré au pas courant (en litres)."""
        self.history.append(float(volume_liters))

    def get_feasible_mask(self, candidate_v_liters: np.ndarray) -> np.ndarray:
        """Retourne un masque booléen (n_candidates,) des séquences respectant le budget 24 h."""
        n_cands, horizon = candidate_v_liters.shape
        hist_arr = np.array(self.history, dtype=np.float64)
        feasible = np.ones(n_cands, dtype=bool)
        cum_future = np.cumsum(candidate_v_liters, axis=1)

        for h in range(horizon):
            past_len = max(0, 23 - h)
            past_sum = float(hist_arr[-past_len:].sum()) if (past_len > 0 and len(hist_arr) > 0) else 0.0
            total_24h = past_sum + cum_future[:, h]
            feasible &= total_24h <= self.budget_liters + 1e-9

        return feasible


class MPCCostEvaluator:
    """Évaluateur vectorisé de la fonction de coût J du MPC sur les 125 séquences."""

    def __init__(self, zones: List[ZoneConfig], config: Dict[str, Any], weights: MPCWeights) -> None:
        """Stocke les poids et bornes agronomiques des zones."""
        self.weights = weights
        self.v_max_liters = float(config["global"]["pump_max_flow_lh"]) * float(config["global"]["dt_hours"])
        self.theta_pfp = np.array([z.theta_pfp for z in zones], dtype=np.float64)
        self.theta_stress = np.array([z.theta_stress for z in zones], dtype=np.float64)
        self.theta_cc = np.array([z.theta_cc for z in zones], dtype=np.float64)
        self.stress_denom = np.maximum(1e-9, self.theta_stress - self.theta_pfp)
        self.excess_denom = np.maximum(1e-9, self.theta_cc - self.theta_stress)

    def evaluate(
        self,
        theta_hat: np.ndarray,
        hourly_sequences: np.ndarray,
        candidate_v_liters: np.ndarray,
        last_action: int,
    ) -> np.ndarray:
        """Calcule le coût total J (forme (n_candidates,)) pour chaque séquence candidate."""
        # Terme eau : sum_h w_water * V_h / V_max
        water_cost = self.weights.w_water * np.sum(candidate_v_liters / self.v_max_liters, axis=1)

        # Terme stress hydrique : sum_h w_stress * sum_i max(0, (theta_stress - theta_hat)/(theta_stress - theta_pfp))^2
        stress_ratio = np.maximum(
            0.0,
            (self.theta_stress[None, None, :] - theta_hat) / self.stress_denom[None, None, :],
        )
        stress_cost = self.weights.w_stress * np.sum(stress_ratio ** 2, axis=(1, 2))

        # Terme excès d'eau : sum_h w_excess * sum_i max(0, (theta_hat - theta_cc)/(theta_cc - theta_stress))^2
        excess_ratio = np.maximum(
            0.0,
            (theta_hat - self.theta_cc[None, None, :]) / self.excess_denom[None, None, :],
        )
        excess_cost = self.weights.w_excess * np.sum(excess_ratio ** 2, axis=(1, 2))

        # Terme commutation : sum_h w_switch * 1(a_h != a_{h-1})
        prev_actions = np.concatenate(
            [np.full((hourly_sequences.shape[0], 1), last_action, dtype=np.int64), hourly_sequences[:, :-1]],
            axis=1,
        )
        switches = (hourly_sequences != prev_actions).astype(np.float64)
        switch_cost = self.weights.w_switch * np.sum(switches, axis=1)

        return water_cost + stress_cost + excess_cost + switch_cost


class BaseMPCController(BaseController, ABC):
    """Classe de base partagée pour les stratégies B (MPC Physique) et C (MPC XGBoost)."""

    def __init__(
        self,
        zones: List[ZoneConfig],
        config: Dict[str, Any],
        weights: Optional[MPCWeights] = None,
        shared_components: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialise les objets partagés : séquences, coût, budget, prévision T/RH et repli."""
        super().__init__(zones, config)
        mcfg = config["controllers"]["mpc"]
        self.horizon_hours = int(mcfg["horizon_hours"])
        self.weights = weights or MPCWeights.from_dict(mcfg["initial_weights"])

        # Objets partagés explicitement pour garantir une identité stricte entre B et C
        shared = shared_components or {}
        self.sequence_generator: SequenceGenerator = shared.get(
            "sequence_generator", SequenceGenerator(zones, config)
        )
        self.cost_evaluator: MPCCostEvaluator = shared.get(
            "cost_evaluator", MPCCostEvaluator(zones, config, self.weights)
        )
        self.forecaster: WeatherForecaster = shared.get(
            "forecaster", WeatherForecaster(config)
        )
        # Chaque instance de contrôleur garde son propre compteur/historique d'épisode
        self.budget_checker = RollingBudgetChecker(config)
        self.fallback_controller: HysteresisController = shared.get(
            "fallback_controller", HysteresisController(zones, config)
        )

        self.fallback_count: int = 0
        self.total_steps: int = 0

        # Tampon glissant d'historique capteur (uniquement les observations reçues)
        hist_cap = max(self.forecaster.history_hours, 4)
        self._temp_hist: Deque[float] = deque(maxlen=hist_cap)
        self._rh_hist: Deque[float] = deque(maxlen=hist_cap)
        self._hour_hist: Deque[int] = deque(maxlen=hist_cap)
        self._theta_hist: Deque[np.ndarray] = deque(maxlen=3)

    def reset(self) -> None:
        """Réinitialise le contrôleur, les tampons d'historique et le compteur de repli."""
        super().reset()
        self.budget_checker.reset()
        self.fallback_controller.reset()
        self.fallback_count = 0
        self.total_steps = 0
        self._temp_hist.clear()
        self._rh_hist.clear()
        self._hour_hist.clear()
        self._theta_hist.clear()

    def _update_sensor_history(self, obs: Dict[str, Any]) -> None:
        """Met à jour les tampons d'observations disponibles."""
        temp = float(obs["T_air_meas"])
        rh = float(obs["RH_air_meas"])
        hr = int(obs["hour"])
        theta = np.asarray(obs["theta_meas"], dtype=np.float64).copy()

        # Au premier pas, pré-remplit 3 points pour aligner les retards avec le mode batch
        if len(self._theta_hist) == 0:
            for _ in range(3):
                self._theta_hist.append(theta)
        else:
            self._theta_hist.append(theta)

        self._temp_hist.append(temp)
        self._rh_hist.append(rh)
        self._hour_hist.append(hr)

    @abstractmethod
    def _predict_trajectories(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
    ) -> np.ndarray:
        """Prédit l'humidité (125, horizon, 4) pour toutes les séquences candidates."""

    def select_action(self, observation: Dict[str, Any]) -> int:
        """Évalue les 125 séquences sur l'horizon fuyant et applique la première action."""
        self.total_steps += 1
        self._update_sensor_history(observation)

        t_arr = np.array(self._temp_hist, dtype=np.float64)
        rh_arr = np.array(self._rh_hist, dtype=np.float64)
        hr_arr = np.array(self._hour_hist, dtype=np.int64)
        t_fc, rh_fc = self.forecaster.forecast(
            t_arr, rh_arr, hr_arr, int(observation["hour"]), self.horizon_hours
        )

        theta_hat = self._predict_trajectories(observation, t_fc, rh_fc)
        feasible_mask = self.budget_checker.get_feasible_mask(
            self.sequence_generator.candidate_v_liters
        )

        if not np.any(feasible_mask):
            self.fallback_count += 1
            action = self.fallback_controller.select_action(observation)
            fallback_volume, _ = self.compute_action_volume_and_inet(action)
            if not self.budget_checker.get_feasible_mask(np.array([[fallback_volume]]))[0]:
                action = 0
            self.last_best_predicted_theta = None
            self.last_best_cand_idx = None
        else:
            costs = self.cost_evaluator.evaluate(
                theta_hat=theta_hat,
                hourly_sequences=self.sequence_generator.hourly_sequences,
                candidate_v_liters=self.sequence_generator.candidate_v_liters,
                last_action=self.last_action,
            )
            masked_costs = np.where(feasible_mask, costs, np.inf)
            best_idx = int(np.argmin(masked_costs))
            action = int(self.sequence_generator.hourly_sequences[best_idx, 0])
            self.last_best_predicted_theta = theta_hat[best_idx].copy()
            self.last_best_cand_idx = best_idx

        vol_l, _ = self.compute_action_volume_and_inet(action)
        self.budget_checker.record_volume(vol_l)
        self.last_action = action
        return action


class NominalPhysicsMPC(BaseMPCController):
    """Stratégie B : MPC utilisant les équations nominales de bilan hydrique (pluie nulle)."""

    def __init__(
        self,
        zones: List[ZoneConfig],
        config: Dict[str, Any],
        weights: Optional[MPCWeights] = None,
        shared_components: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialise les paramètres physiques nominaux et le modèle empirique d'ET0."""
        super().__init__(zones, config, weights=weights, shared_components=shared_components)
        (
            self.zr_arr,
            self.pfp_arr,
            self.stress_arr,
            self.cc_arr,
            self.kc_arr,
            _,
            _,
            _,
        ) = get_static_zone_arrays(zones)
        self.drainage_arr = np.array([z.drainage_rate for z in zones], dtype=np.float64)
        self.s_cc_arr = self.cc_arr * self.zr_arr

        et0_cfg = config["controllers"]["mpc"]["nominal_et0"]
        self.c_vpd = float(et0_cfg["c_vpd"])
        self.c_temp = float(et0_cfg["c_temp"])
        self.temp_base_c = float(et0_cfg["temp_base_c"])
        self.day_sin_amp = float(et0_cfg["day_sin_amp"])
        self.day_peak_hour = float(et0_cfg["day_peak_hour"])
        self.et0_min = float(et0_cfg["min_mm_h"])
        self.et0_max = float(et0_cfg["max_mm_h"])

        fcfg = config["features"]
        self.magnus_a = float(fcfg["magnus_a"])
        self.magnus_b = float(fcfg["magnus_b"])
        self.magnus_c = float(fcfg["magnus_c"])

    def _estimate_nominal_et0(self, temp_c: float, rh_pct: float, hour: int) -> float:
        """Estime ET0 (mm/h) à partir de T, RH et de l'heure par formule empirique configurée."""
        vpd = float(
            compute_vpd_array(
                np.array([temp_c]),
                np.array([rh_pct]),
                self.magnus_a,
                self.magnus_b,
                self.magnus_c,
            )[0]
        )
        temp_term = max(0.0, temp_c - self.temp_base_c)
        diurnal = max(0.0, 1.0 + self.day_sin_amp * np.sin(2.0 * np.pi * (hour - (self.day_peak_hour - 6.0)) / 24.0))
        et0 = (self.c_vpd * vpd + self.c_temp * temp_term) * diurnal
        return float(np.clip(et0, self.et0_min, self.et0_max))

    def _predict_trajectories(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
    ) -> np.ndarray:
        """Déroule le bilan hydrique nominal (P_eff=0) sur les 125 séquences en vectorisé (125, 4)."""
        cand_i_net = self.sequence_generator.candidate_i_net
        n_cands = cand_i_net.shape[0]
        theta_meas = np.asarray(obs["theta_meas"], dtype=np.float64)
        cur_hour = int(obs["hour"])

        s_hat = np.repeat((theta_meas * self.zr_arr)[None, :], n_cands, axis=0)
        theta_traj = np.zeros((n_cands, self.horizon_hours, self.n_zones), dtype=np.float64)

        for h in range(self.horizon_hours):
            if h == 0:
                t_val = float(obs["T_air_meas"])
                rh_val = float(obs["RH_air_meas"])
            else:
                t_val = float(t_forecast[h - 1])
                rh_val = float(rh_forecast[h - 1])
            hr_val = (cur_hour + h) % 24
            et0_est = self._estimate_nominal_et0(t_val, rh_val, hr_val)

            theta_cur = s_hat / self.zr_arr[None, :]
            w = s_hat + cand_i_net[:, h, :]
            drain = self.drainage_arr[None, :] * np.maximum(0.0, w - self.s_cc_arr[None, :])
            ks = np.clip(
                (theta_cur - self.pfp_arr[None, :]) / np.maximum(1e-9, self.stress_arr[None, :] - self.pfp_arr[None, :]),
                0.0,
                1.0,
            )
            et_pot = ks * self.kc_arr[None, :] * et0_est * self.dt_hours
            et_actual = np.minimum(et_pot, np.maximum(0.0, w - drain))
            s_hat = w - drain - et_actual
            theta_traj[:, h, :] = s_hat / self.zr_arr[None, :]

        return theta_traj


class XGBoostMPC(BaseMPCController):
    """Stratégie C : MPC utilisant les déroulements récursifs du modèle XGBoost entraîné."""

    def __init__(
        self,
        zones: List[ZoneConfig],
        config: Dict[str, Any],
        xgb_model: Any,
        weights: Optional[MPCWeights] = None,
        shared_components: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialise le contrôleur prédictif avec le modèle XGBoost entraîné."""
        super().__init__(zones, config, weights=weights, shared_components=shared_components)
        self.xgb_model = xgb_model
        self.theta_min = float(config["sensor_noise"]["theta_min"])
        self.theta_max = float(config["sensor_noise"]["theta_max"])

        self._booster: Any = None
        self._iteration_range: Tuple[int, int] = (0, 0)
        if hasattr(xgb_model, "get_booster"):
            self._booster = xgb_model.get_booster()
            self._booster.set_param({"nthread": min(4, os.cpu_count() or 1)})
            best_iter = getattr(xgb_model, "best_iteration", None)
            if best_iter is not None:
                self._iteration_range = (0, int(best_iter) + 1)

    def _predict_step_delta(self, x_batch: np.ndarray, n_cands: int) -> np.ndarray:
        """Prédit la variation horaire delta_theta sur un lot vectorisé (n_cands * n_zones,)."""
        if self._booster is not None:
            x_f32 = np.ascontiguousarray(x_batch, dtype=np.float32)
            if self._iteration_range[1] > 0:
                raw_pred = self._booster.inplace_predict(
                    x_f32, iteration_range=self._iteration_range
                )
            else:
                raw_pred = self._booster.inplace_predict(x_f32)
            return np.asarray(raw_pred, dtype=np.float64).reshape(n_cands, self.n_zones)
        return self.xgb_model.predict(x_batch).reshape(n_cands, self.n_zones)

    def _rollout_xgb(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
        bias_vec: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Déroule XGBoost sur l'horizon 6 h avec correction optionnelle du biais résiduel."""
        cand_i_net = self.sequence_generator.candidate_i_net
        n_cands = cand_i_net.shape[0]
        cur_hour = int(obs["hour"])

        th_hist = list(self._theta_hist)
        theta_t = np.repeat(th_hist[-1][None, :], n_cands, axis=0)
        theta_tm1 = np.repeat(th_hist[-2][None, :], n_cands, axis=0)
        theta_tm2 = np.repeat(th_hist[-3][None, :], n_cands, axis=0)

        t_list = list(self._temp_hist)
        t_t_val = float(t_list[-1])
        t_tm1_val = float(t_list[-2]) if len(t_list) >= 2 else t_t_val
        t_tm2_val = float(t_list[-3]) if len(t_list) >= 3 else t_tm1_val

        rh_list = list(self._rh_hist)
        rh_t_val = float(rh_list[-1])
        rh_tm1_val = float(rh_list[-2]) if len(rh_list) >= 2 else rh_t_val
        rh_tm2_val = float(rh_list[-3]) if len(rh_list) >= 3 else rh_tm1_val

        theta_traj = np.zeros((n_cands, self.horizon_hours, self.n_zones), dtype=np.float64)
        raw_h1_cands = np.zeros((n_cands, self.n_zones), dtype=np.float64)
        bias_offset = bias_vec[None, :] if bias_vec is not None else 0.0

        for h in range(self.horizon_hours):
            hr_val = float((cur_hour + h) % 24)
            x_batch = extract_features_vectorized(
                temp_t=np.full(n_cands, t_t_val, dtype=np.float64),
                temp_tm1=np.full(n_cands, t_tm1_val, dtype=np.float64),
                temp_tm2=np.full(n_cands, t_tm2_val, dtype=np.float64),
                rh_t=np.full(n_cands, rh_t_val, dtype=np.float64),
                rh_tm1=np.full(n_cands, rh_tm1_val, dtype=np.float64),
                rh_tm2=np.full(n_cands, rh_tm2_val, dtype=np.float64),
                theta_t=theta_t,
                theta_tm1=theta_tm1,
                theta_tm2=theta_tm2,
                hour=np.full(n_cands, hr_val, dtype=np.float64),
                i_net_mm=cand_i_net[:, h, :],
                zones=self.zones,
                config=self.config,
            )
            delta_pred = self._predict_step_delta(x_batch, n_cands)
            if h == 0:
                raw_h1_cands = np.clip(theta_t + delta_pred, self.theta_min, self.theta_max)

            theta_next = np.clip(theta_t + delta_pred + bias_offset, self.theta_min, self.theta_max)
            theta_traj[:, h, :] = theta_next

            theta_tm2, theta_tm1, theta_t = theta_tm1, theta_t, theta_next
            if h < self.horizon_hours - 1:
                t_tm2_val, t_tm1_val, t_t_val = t_tm1_val, t_t_val, float(t_forecast[h])
                rh_tm2_val, rh_tm1_val, rh_t_val = rh_tm1_val, rh_t_val, float(rh_forecast[h])

        return theta_traj, raw_h1_cands

    def _predict_trajectories(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
    ) -> np.ndarray:
        """Déroule XGBoost sur l'horizon 6 h par lots vectorisés de 500 lignes (125 × 4)."""
        theta_traj, _ = self._rollout_xgb(obs, t_forecast, rh_forecast, bias_vec=None)
        return theta_traj


class AdaptiveXGBoostMPC(XGBoostMPC):
    """Stratégie D : MPC XGBoost avec adaptation en ligne du résidu de prédiction par EWMA."""

    def __init__(
        self,
        zones: List[ZoneConfig],
        config: Dict[str, Any],
        xgb_model: Any,
        weights: Optional[MPCWeights] = None,
        shared_components: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialise le contrôleur adaptatif partageant l'architecture MPC commune."""
        super().__init__(
            zones,
            config,
            xgb_model=xgb_model,
            weights=weights,
            shared_components=shared_components,
        )
        acfg = config["controllers"]["mpc"].get("adaptive", {})
        self.ewma_alpha = float(acfg.get("ewma_alpha", 0.25))
        self.residual_bias: np.ndarray = np.zeros(self.n_zones, dtype=np.float64)
        self._last_raw_h1_candidates: Optional[np.ndarray] = None
        self._prev_raw_one_step_pred: Optional[np.ndarray] = None

    def reset(self) -> None:
        """Réinitialise l'état MPC et le biais résiduel EWMA par parcelle."""
        super().reset()
        self.residual_bias = np.zeros(self.n_zones, dtype=np.float64)
        self._last_raw_h1_candidates = None
        self._prev_raw_one_step_pred = None

    def update_residual_bias(self, theta_meas: np.ndarray) -> None:
        """Met à jour le biais EWMA à partir du résidu 1-pas observé."""
        if self._prev_raw_one_step_pred is not None:
            residual = np.asarray(theta_meas, dtype=np.float64) - self._prev_raw_one_step_pred
            self.residual_bias = (1.0 - self.ewma_alpha) * self.residual_bias + self.ewma_alpha * residual

    def _predict_trajectories(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
    ) -> np.ndarray:
        """Déroule XGBoost sur 6 h en ajoutant le biais résiduel adaptatif b_hat à chaque pas."""
        theta_traj, raw_h1_cands = self._rollout_xgb(
            obs, t_forecast, rh_forecast, bias_vec=self.residual_bias
        )
        self._last_raw_h1_candidates = raw_h1_cands
        return theta_traj

    def select_action(self, observation: Dict[str, Any]) -> int:
        """Met à jour le biais EWMA, choisit l'action optimale puis mémorise la prédiction 1-pas brute."""
        self.update_residual_bias(np.asarray(observation["theta_meas"], dtype=np.float64))
        action = super().select_action(observation)
        cand_idx = getattr(self, "last_best_cand_idx", None)
        if self._last_raw_h1_candidates is not None and cand_idx is not None:
            self._prev_raw_one_step_pred = self._last_raw_h1_candidates[cand_idx].copy()
        else:
            self._prev_raw_one_step_pred = None
        return action


class OraclePhysicsMPC(NominalPhysicsMPC):
    """Diagnostic optionnel (désactivé par défaut) : MPC physique avec météo vraie cachée."""

    def __init__(
        self,
        zones: List[ZoneConfig],
        config: Dict[str, Any],
        true_weather: WeatherSequence,
        weights: Optional[MPCWeights] = None,
        shared_components: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Initialise l'oracle diagnostique avec accès à la série météo vraie."""
        super().__init__(zones, config, weights=weights, shared_components=shared_components)
        self.true_weather = true_weather

    def _predict_trajectories(
        self,
        obs: Dict[str, Any],
        t_forecast: np.ndarray,
        rh_forecast: np.ndarray,
    ) -> np.ndarray:
        """Déroule le bilan hydrique avec les valeurs vraies de pluie et d'ET0."""
        cand_i_net = self.sequence_generator.candidate_i_net
        n_cands = cand_i_net.shape[0]
        theta_meas = np.asarray(obs["theta_meas"], dtype=np.float64)
        cur_t = int(obs["t"])

        s_hat = np.repeat((theta_meas * self.zr_arr)[None, :], n_cands, axis=0)
        theta_traj = np.zeros((n_cands, self.horizon_hours, self.n_zones), dtype=np.float64)

        max_idx = len(self.true_weather.et0_true) - 1
        for h in range(self.horizon_hours):
            idx = min(cur_t + h, max_idx)
            et0_true = float(self.true_weather.et0_true[idx])
            p_eff_true = float(self.true_weather.p_eff_true[idx])

            theta_cur = s_hat / self.zr_arr[None, :]
            w = s_hat + p_eff_true + cand_i_net[:, h, :]
            drain = self.drainage_arr[None, :] * np.maximum(0.0, w - self.s_cc_arr[None, :])
            ks = np.clip(
                (theta_cur - self.pfp_arr[None, :]) / np.maximum(1e-9, self.stress_arr[None, :] - self.pfp_arr[None, :]),
                0.0,
                1.0,
            )
            et_pot = ks * self.kc_arr[None, :] * et0_true * self.dt_hours
            et_actual = np.minimum(et_pot, np.maximum(0.0, w - drain))
            s_hat = w - drain - et_actual
            theta_traj[:, h, :] = s_hat / self.zr_arr[None, :]

        return theta_traj


def build_shared_mpc_components(
    zones: List[ZoneConfig],
    config: Dict[str, Any],
    weights: Optional[MPCWeights] = None,
) -> Dict[str, Any]:
    """Construit le dictionnaire d'objets partagés entre B et C."""
    w = weights or MPCWeights.from_dict(config["controllers"]["mpc"]["initial_weights"])
    return {
        "sequence_generator": SequenceGenerator(zones, config),
        "cost_evaluator": MPCCostEvaluator(zones, config, w),
        "forecaster": WeatherForecaster(config),
        "fallback_controller": HysteresisController(zones, config),
    }
