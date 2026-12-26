"""Pont série Hardware-in-the-Loop (HIL) entre l'ESP-32S réel et les contrôleurs ML/MPC.

Ce module assure :
- La communication série JSON avec le NodeMCU ESP-32S via `pyserial`,
- Un simulateur matériel intégré (`MockESP32Serial`) permettant de tester et
  démontrer l'intégralité du pipeline sans carte physique branchée,
- La calibration linéaire de l'ADC 12 bits du sol vers l'humidité volumique de la Zone 1,
- La fusion hybride entre la Zone 1 réelle (pot physique) et les Zones 2, 3, 4 virtuelles
  pilotées dans `HydrologicalSimulator` avec les vraies mesures T/RH du DHT22,
- L'application stricte du plafond de sécurité matériel (`max_pump_pulse_sec`),
- La journalisation horodatée dans `results/hil_live_log.csv`.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Protocol
import joblib
import numpy as np
import pandas as pd
import serial

from src import load_config
from src.controllers import (
    AdaptiveXGBoostMPC,
    BaseController,
    HysteresisController,
    MPCWeights,
    NominalPhysicsMPC,
    XGBoostMPC,
    build_shared_mpc_components,
)
from src.simulator import HydrologicalSimulator, ZoneConfig, build_zones_from_config


HIL_LOG_COLUMNS: List[str] = [
    "timestamp",
    "step",
    "strategy",
    "T_air",
    "RH_air",
    "soil_raw",
    "theta_z1_real",
    "theta_z1_pred",
    "theta_z2",
    "theta_z3",
    "theta_z4",
    "action",
    "pulse_ms",
    "latency_ms",
]


class SerialTransportProtocol(Protocol):
    """Interface minimale d'un transport série (réel `serial.Serial` ou `MockESP32Serial`)."""

    def readline(self) -> bytes:
        """Lit une ligne terminée par '\\n'."""

    def write(self, data: bytes) -> int:
        """Écrit des octets sur la liaison."""

    def flush(self) -> None:
        """Vide le tampon d'émission."""

    def reset_input_buffer(self) -> None:
        """Réinitialise le tampon de réception."""

    def close(self) -> None:
        """Ferme la liaison série."""


@dataclass(frozen=True)
class ESP32Telemetry:
    """Trame de télémétrie JSON reçue depuis l'ESP-32S."""

    temp_c: float
    rh_pct: float
    soil_raw: int
    pump_active: int
    status: str


class MockESP32Serial:
    """Simulateur série complet d'un banc ESP-32S (DHT22 + sonde sol ADC + relais pompe).

    Produit et consomme exactement les mêmes trames JSON que le firmware `.ino`,
    afin de valider la chaîne complète sans matériel branché.
    """

    def __init__(self, config: Dict[str, Any], seed: Optional[int] = None) -> None:
        """Initialise l'état physique simulé du pot réel et des capteurs."""
        self.config = config
        hcfg = config["hardware_hil"]
        mcfg = hcfg["mock"]
        cal = hcfg["calibration"]
        tsafe = hcfg["timing_and_safety"]

        self.rng = np.random.default_rng(
            int(config["global"]["random_seed"]) if seed is None else int(seed)
        )
        zone1 = build_zones_from_config(config)[0]
        self.theta_pfp = zone1.theta_pfp
        self.theta_cc = zone1.theta_cc
        self.adc_dry = int(cal["adc_dry"])
        self.adc_wet = int(cal["adc_wet"])
        self.adc_min = int(cal["adc_min"])
        self.adc_max = int(cal["adc_max"])
        self.hard_watchdog_ms = int(float(tsafe["hard_watchdog_sec"]) * 1000.0)

        self.temp_c = float(mcfg["base_temp_c"])
        self.rh_pct = float(mcfg["base_rh_pct"])
        self.temp_noise_std = float(mcfg["temp_noise_std"])
        self.rh_noise_std = float(mcfg["rh_noise_std"])
        self.adc_noise_std = float(mcfg["adc_noise_std"])

        self.theta_pot = float(mcfg["initial_theta_z1"])
        self.drying_per_step = float(mcfg["drying_per_step_theta"])
        self.pump_gain_per_sec = float(mcfg["pump_theta_gain_per_sec"])

        self._pump_active = 0
        self._pump_started_at = 0.0
        self._pump_until = 0.0
        self._pump_updated_at = 0.0
        self._last_cmd_response: Optional[bytes] = None

    def _theta_to_adc(self, theta: float) -> int:
        """Convertit l'humidité simulée du pot en valeur ADC 12 bits bruitée."""
        span = max(1e-9, self.theta_cc - self.theta_pfp)
        sat = float(np.clip((theta - self.theta_pfp) / span, 0.0, 1.0))
        adc_clean = self.adc_dry - sat * (self.adc_dry - self.adc_wet)
        adc_noisy = adc_clean + float(self.rng.normal(0.0, self.adc_noise_std))
        return int(np.clip(round(adc_noisy), self.adc_min, self.adc_max))

    def _update_pump(self, now: float) -> None:
        if self._pump_active:
            elapsed = min(now, self._pump_until) - self._pump_updated_at
            self.theta_pot = min(self.theta_cc + 0.01, self.theta_pot + self.pump_gain_per_sec * elapsed)
            self._pump_updated_at = now
            self._pump_active = int(now < self._pump_until)

    def _build_telemetry_bytes(self, cmd_echo: Optional[str] = None) -> bytes:
        """Construit une ligne JSON identique à celle émise par l'ESP-32S."""
        t_meas = round(self.temp_c + float(self.rng.normal(0.0, self.temp_noise_std)), 2)
        rh_meas = round(
            float(np.clip(self.rh_pct + float(self.rng.normal(0.0, self.rh_noise_std)), 5.0, 100.0)),
            2,
        )
        soil_raw = self._theta_to_adc(self.theta_pot)
        payload: Dict[str, Any] = {
            "T": t_meas,
            "RH": rh_meas,
            "soil_raw": soil_raw,
            "pump_active": self._pump_active,
            "status": "OK",
        }
        if cmd_echo is not None:
            payload["cmd"] = cmd_echo
        return (json.dumps(payload) + "\n").encode("utf-8")

    def readline(self) -> bytes:
        """Retourne la réponse en attente ou génère une nouvelle trame de télémétrie."""
        if self._last_cmd_response is not None:
            resp = self._last_cmd_response
            self._last_cmd_response = None
            return resp
        # Assèchement naturel léger du pot d'un pas à l'autre
        self.theta_pot = max(self.theta_pfp, self.theta_pot - self.drying_per_step)
        self._update_pump(time.monotonic())
        return self._build_telemetry_bytes()

    def write(self, data: bytes) -> int:
        """Reçoit une commande JSON Python et simule la réaction de la pompe/relais."""
        text = data.decode("utf-8").strip()
        try:
            cmd = json.loads(text)
        except json.JSONDecodeError:
            return len(data)

        now = time.monotonic()
        self._update_pump(now)
        if cmd.get("cmd") == "CAL":
            self._last_cmd_response = self._build_telemetry_bytes(cmd_echo="CAL")
            return len(data)

        action = int(cmd.get("action", 0))
        pulse_ms = int(cmd.get("pulse_ms", 0))
        if action == 1 and pulse_ms > 0:
            if not self._pump_active:
                self._pump_started_at = now
                self._pump_updated_at = now
            self._pump_active = 1
            self._pump_until = min(
                now + pulse_ms / 1000.0, self._pump_started_at + self.hard_watchdog_ms / 1000.0
            )
        else:
            self._pump_active = 0

        self._last_cmd_response = self._build_telemetry_bytes()
        return len(data)

    def flush(self) -> None:
        """Méthode de compatibilité série."""

    def reset_input_buffer(self) -> None:
        """Vide la réponse tamponnée."""
        self._last_cmd_response = None

    def close(self) -> None:
        """Ferme le port simulé."""
        self._pump_active = 0


def calibrate_soil_adc_to_theta(
    soil_raw: int,
    adc_dry: int,
    adc_wet: int,
    theta_pfp: float,
    theta_cc: float,
) -> float:
    """Convertit une lecture ADC 12 bits en humidité volumique bornée sur [theta_pfp, theta_cc]."""
    if adc_dry == adc_wet:
        raise ValueError("adc_dry et adc_wet doivent être distincts pour la calibration linéaire.")
    sat = (float(adc_dry) - float(soil_raw)) / (float(adc_dry) - float(adc_wet))
    sat_clamped = float(np.clip(sat, 0.0, 1.0))
    return float(theta_pfp + sat_clamped * (theta_cc - theta_pfp))


def clamp_pump_pulse_ms(
    requested_pulse_sec: float,
    max_pump_pulse_sec: float,
    hard_watchdog_sec: float,
) -> int:
    """Borne la durée d'impulsion envoyée à l'ESP-32S selon le plafond de sécurité."""
    safe_sec = min(max(0.0, float(requested_pulse_sec)), float(max_pump_pulse_sec), float(hard_watchdog_sec))
    return int(round(safe_sec * 1000.0))


class SerialHILBridge:
    """Pont Hardware-in-the-Loop fusionnant Zone 1 réelle (ESP-32S) et Zones 2–4 virtuelles."""

    def __init__(
        self,
        config: Dict[str, Any],
        controller: BaseController,
        strategy_name: str,
        use_mock: bool = True,
        serial_port: Optional[str] = None,
        adc_dry: Optional[int] = None,
        adc_wet: Optional[int] = None,
        pump_pulse_sec: Optional[float] = None,
        log_path: Optional[str | Path] = None,
        transport: Optional[SerialTransportProtocol] = None,
    ) -> None:
        """Initialise le pont série HIL, le simulateur des zones virtuelles et le journal CSV."""
        self.config = config
        self.controller = controller
        self.strategy_name = strategy_name
        self.use_mock = use_mock

        hcfg = config["hardware_hil"]
        cal = hcfg["calibration"]
        tsafe = hcfg["timing_and_safety"]

        self.serial_port = serial_port or str(hcfg["serial_port"])
        self.baud_rate = int(hcfg["baud_rate"])
        self.serial_timeout_sec = float(hcfg["serial_timeout_sec"])
        self.adc_dry = int(cal["adc_dry"]) if adc_dry is None else int(adc_dry)
        self.adc_wet = int(cal["adc_wet"]) if adc_wet is None else int(adc_wet)

        self.max_pump_pulse_sec = float(tsafe["max_pump_pulse_sec"])
        self.hard_watchdog_sec = float(tsafe["hard_watchdog_sec"])
        req_pulse = (
            float(tsafe["default_pump_pulse_sec"]) if pump_pulse_sec is None else float(pump_pulse_sec)
        )
        self.pulse_ms_on_zone1 = clamp_pump_pulse_ms(
            req_pulse, self.max_pump_pulse_sec, self.hard_watchdog_sec
        )

        self.zones: List[ZoneConfig] = build_zones_from_config(config)
        self.zone1 = self.zones[0]
        self.sim = HydrologicalSimulator(config)
        self.controller.reset()

        base_dir = Path(__file__).resolve().parent.parent
        default_log = base_dir / config["paths"]["results_dir"] / str(hcfg["log_filename"])
        self.log_path = Path(log_path) if log_path is not None else default_log
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        if transport is not None:
            self.transport: SerialTransportProtocol = transport
        elif self.use_mock:
            self.transport = MockESP32Serial(config)
        else:
            self.transport = serial.Serial(
                port=self.serial_port,
                baudrate=self.baud_rate,
                timeout=self.serial_timeout_sec,
            )

        self._step_idx: int = 0
        self._last_sent_command: Optional[Dict[str, Any]] = None
        self._sim_obs: Optional[Dict[str, Any]] = None
        self._pending_z1_pred: Optional[float] = None

    def reset(self, max_steps: int = 720, seed: Optional[int] = None) -> None:
        """Réinitialise le simulateur virtuel et le contrôleur au début d'une session HIL."""
        self.controller.reset()
        self._step_idx = 0
        self._last_sent_command = None
        self._pending_z1_pred = None
        sim_seed = int(self.config["global"]["random_seed"]) if seed is None else int(seed)
        self._sim_obs = self.sim.reset(seed=sim_seed, episode_hours=max(max_steps + 10, 720))

    def read_telemetry(self, max_attempts: int = 5, *, expected_cmd: Optional[str] = None) -> ESP32Telemetry:
        """Lit et valide une ligne JSON de télémétrie provenant de l'ESP-32S."""
        for _ in range(max_attempts):
            raw_bytes = self.transport.readline()
            if not raw_bytes:
                continue
            line = raw_bytes.decode("utf-8", errors="ignore").strip()
            if not line or not line.startswith("{"):
                continue
            try:
                data = json.loads(line)
                if expected_cmd is not None and data.get("cmd") != expected_cmd:
                    continue
                return ESP32Telemetry(
                    temp_c=float(data["T"]),
                    rh_pct=float(data["RH"]),
                    soil_raw=int(data["soil_raw"]),
                    pump_active=int(data.get("pump_active", 0)),
                    status=str(data.get("status", "OK")),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        raise TimeoutError(f"Aucune trame JSON valide reçue depuis {self.serial_port} après {max_attempts} essais.")

    def query_calibration(self) -> ESP32Telemetry:
        """Envoie la commande `{\"cmd\": \"CAL\"}` et retourne la lecture brute immédiate."""
        payload = (json.dumps({"cmd": "CAL"}) + "\n").encode("utf-8")
        self.transport.reset_input_buffer()
        self.transport.write(payload)
        self.transport.flush()
        return self.read_telemetry(expected_cmd="CAL")

    def _send_zone1_pump_command(self, pulse_ms: int) -> None:
        """Envoie l'ordre JSON d'activation physique de la pompe sur la Zone 1."""
        safe_ms = min(max(0, int(pulse_ms)), int(self.max_pump_pulse_sec * 1000), int(self.hard_watchdog_sec * 1000))
        cmd = {"action": int(safe_ms > 0), "pulse_ms": safe_ms}
        self._last_sent_command = cmd
        self.transport.write((json.dumps(cmd) + "\n").encode("utf-8"))
        self.transport.flush()

    def step(self) -> Dict[str, Any]:
        """Exécute un cycle complet mesure -> fusion -> décision ML/MPC -> action -> journalisation."""
        if self._sim_obs is None:
            self.reset()

        t0 = time.perf_counter()
        telemetry = self.read_telemetry()
        theta_z1_real = calibrate_soil_adc_to_theta(
            soil_raw=telemetry.soil_raw,
            adc_dry=self.adc_dry,
            adc_wet=self.adc_wet,
            theta_pfp=self.zone1.theta_pfp,
            theta_cc=self.zone1.theta_cc,
        )

        # Injection des vraies mesures DHT22 (T, RH) dans le simulateur pour les zones virtuelles 2..4
        self.sim.inject_ambient_measurement(telemetry.temp_c, telemetry.rh_pct, p_eff_mm=0.0)
        sim_obs_now = self.sim.get_observation()

        fused_theta = sim_obs_now["theta_meas"].copy()
        fused_theta[0] = theta_z1_real
        fused_obs: Dict[str, Any] = {
            "t": int(self._step_idx),
            "hour": int(sim_obs_now["hour"]),
            "T_air_meas": float(telemetry.temp_c),
            "RH_air_meas": float(telemetry.rh_pct),
            "theta_meas": fused_theta,
        }

        # Prédiction alignée sur le pas courant (prévue au pas précédent)
        theta_z1_pred = (
            float(self._pending_z1_pred)
            if self._pending_z1_pred is not None
            else float(theta_z1_real)
        )

        action = int(self.controller.select_action(fused_obs))
        if self.controller.last_best_predicted_theta is not None:
            self._pending_z1_pred = float(self.controller.last_best_predicted_theta[0, 0])
        else:
            self._pending_z1_pred = None

        sent_pulse_ms = self.pulse_ms_on_zone1 if action == 1 else 0
        self._send_zone1_pump_command(sent_pulse_ms)
        self.read_telemetry()

        # Avance le simulateur hydrologique pour les zones virtuelles 2, 3 et 4
        next_sim_obs, _, _ = self.sim.step(action)
        self._sim_obs = next_sim_obs

        latency_ms = (time.perf_counter() - t0) * 1000.0
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "step": int(self._step_idx),
            "strategy": self.strategy_name,
            "T_air": float(telemetry.temp_c),
            "RH_air": float(telemetry.rh_pct),
            "soil_raw": int(telemetry.soil_raw),
            "theta_z1_real": float(theta_z1_real),
            "theta_z1_pred": float(theta_z1_pred),
            "theta_z2": float(fused_theta[1]),
            "theta_z3": float(fused_theta[2]),
            "theta_z4": float(fused_theta[3]),
            "action": int(action),
            "pulse_ms": int(sent_pulse_ms),
            "latency_ms": float(latency_ms),
        }
        self._step_idx += 1
        return row

    def run_steps(
        self,
        n_steps: int,
        step_delay_sec: float = 0.0,
        append_log: bool = False,
    ) -> pd.DataFrame:
        """Exécute `n_steps` cycles HIL et enregistre le journal dans `results/hil_live_log.csv`."""
        self.reset(max_steps=n_steps)
        rows: List[Dict[str, Any]] = []
        for idx in range(n_steps):
            rows.append(self.step())
            if step_delay_sec > 0.0 and idx < n_steps - 1:
                time.sleep(step_delay_sec)

        df = pd.DataFrame(rows, columns=HIL_LOG_COLUMNS)
        if append_log and self.log_path.exists():
            df.to_csv(self.log_path, mode="a", header=False, index=False)
        else:
            df.to_csv(self.log_path, index=False)
        return df

    def close(self) -> None:
        """Ferme proprement la liaison série."""
        try:
            if self._last_sent_command and self._last_sent_command["action"] == 1:
                self._send_zone1_pump_command(0)
        finally:
            self.transport.close()


def build_hil_controller(
    strategy_name: str,
    config: Dict[str, Any],
    xgb_model: Any = None,
    weights: Optional[MPCWeights] = None,
) -> BaseController:
    """Instancie le contrôleur demandé (A, B ou C) en réutilisant `src/controllers.py`."""
    zones = build_zones_from_config(config)
    if strategy_name == "A_Hysteresis":
        return HysteresisController(zones, config)

    w = weights or MPCWeights.from_dict(config["controllers"]["mpc"]["initial_weights"])
    shared = build_shared_mpc_components(zones, config, weights=w)
    if strategy_name == "B_NominalPhysicsMPC":
        return NominalPhysicsMPC(zones, config, weights=w, shared_components=shared)
    if strategy_name in ("C_XGBoostMPC", "D_AdaptiveXGBoostMPC"):
        if xgb_model is None:
            base_dir = Path(__file__).resolve().parent.parent
            xgb_path = base_dir / config["paths"]["models_dir"] / "xgboost.joblib"
            xgb_model = joblib.load(xgb_path)
        if strategy_name == "D_AdaptiveXGBoostMPC":
            return AdaptiveXGBoostMPC(zones, config, xgb_model=xgb_model, weights=w, shared_components=shared)
        return XGBoostMPC(zones, config, xgb_model=xgb_model, weights=w, shared_components=shared)
    raise ValueError(f"Stratégie HIL inconnue : {strategy_name}")


if __name__ == "__main__":
    cfg = load_config()
    ctrl = build_hil_controller("C_XGBoostMPC", cfg)
    bridge = SerialHILBridge(cfg, controller=ctrl, strategy_name="C_XGBoostMPC", use_mock=True)
    try:
        log_df = bridge.run_steps(n_steps=10, step_delay_sec=0.0)
        print(log_df.to_string(index=False))
    finally:
        bridge.close()
