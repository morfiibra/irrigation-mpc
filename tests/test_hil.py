"""Tests unitaires et d'intégration pour le pont Hardware-in-the-Loop (HIL ESP-32S)."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.hil_bridge import (
    HIL_LOG_COLUMNS,
    MockESP32Serial,
    SerialHILBridge,
    build_hil_controller,
    calibrate_soil_adc_to_theta,
    clamp_pump_pulse_ms,
)
from src.simulator import build_zones_from_config


def test_repeated_pulses_share_one_watchdog_deadline(monkeypatch) -> None:
    config = load_config()
    device = MockESP32Serial(config)
    now = 100.0
    monkeypatch.setattr("src.hil_bridge.time.monotonic", lambda: now)
    pulse = b'{"action":1,"pulse_ms":4000}\n'
    for offset in (0, 3, 6):
        now = 100.0 + offset
        device.write(pulse)
        assert json.loads(device.readline())["pump_active"] == 1
    now = 100.0 + device.hard_watchdog_ms / 1000.0
    assert json.loads(device.readline())["pump_active"] == 0


@pytest.mark.parametrize("next_action", [0, 2, 3, 4])
def test_decision_cancels_active_zone1_pulse(next_action, monkeypatch) -> None:
    config = load_config()
    ctrl = build_hil_controller("A_Hysteresis", config)
    device = MockESP32Serial(config)
    bridge = SerialHILBridge(config, ctrl, "A_Hysteresis", transport=device)
    actions = iter([1, next_action])
    monkeypatch.setattr(ctrl, "select_action", lambda obs: next(actions))
    monkeypatch.setattr("src.hil_bridge.time.monotonic", lambda: 100.0)
    try:
        bridge.step()
        assert json.loads(device.readline())["pump_active"] == 1
        assert bridge.step()["action"] == next_action
        assert json.loads(device.readline())["pump_active"] == 0
        assert bridge._last_sent_command == {"action": 0, "pulse_ms": 0}
    finally:
        bridge.close()


@pytest.mark.parametrize("has_reply", [True, False])
def test_calibration_requires_tagged_reply(has_reply, monkeypatch) -> None:
    config = load_config()
    ctrl = build_hil_controller("A_Hysteresis", config)
    device = MockESP32Serial(config)
    bridge = SerialHILBridge(config, ctrl, "A_Hysteresis", transport=device)
    periodic = b'{"T":22,"RH":55,"soil_raw":10}\n'
    tagged = b'{"cmd":"CAL","T":22,"RH":55,"soil_raw":2000}\n'
    frames = iter([periodic, tagged] if has_reply else [periodic] * 5)
    monkeypatch.setattr(device, "readline", lambda: next(frames))
    try:
        if has_reply:
            assert bridge.query_calibration().soil_raw == 2000
        else:
            with pytest.raises(TimeoutError):
                bridge.query_calibration()
    finally:
        bridge.close()


def test_adc_to_theta_calibration_and_clamping() -> None:
    """Vérifie la conversion linéaire ADC -> theta et le bornage sur [theta_pfp, theta_cc]."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    zone1 = build_zones_from_config(config)[0]
    cal = config["hardware_hil"]["calibration"]
    adc_dry = int(cal["adc_dry"])
    adc_wet = int(cal["adc_wet"])

    # Bornes exactes
    assert calibrate_soil_adc_to_theta(adc_dry, adc_dry, adc_wet, zone1.theta_pfp, zone1.theta_cc) == pytest.approx(
        zone1.theta_pfp
    )
    assert calibrate_soil_adc_to_theta(adc_wet, adc_dry, adc_wet, zone1.theta_pfp, zone1.theta_cc) == pytest.approx(
        zone1.theta_cc
    )

    # Milieu de plage
    adc_mid = (adc_dry + adc_wet) // 2
    expected_mid = 0.5 * (zone1.theta_pfp + zone1.theta_cc)
    assert calibrate_soil_adc_to_theta(adc_mid, adc_dry, adc_wet, zone1.theta_pfp, zone1.theta_cc) == pytest.approx(
        expected_mid, abs=1e-3
    )

    # Dépassement hors plage borné proprement
    assert calibrate_soil_adc_to_theta(4095, adc_dry, adc_wet, zone1.theta_pfp, zone1.theta_cc) == pytest.approx(
        zone1.theta_pfp
    )
    assert calibrate_soil_adc_to_theta(0, adc_dry, adc_wet, zone1.theta_pfp, zone1.theta_cc) == pytest.approx(
        zone1.theta_cc
    )


def test_pump_pulse_safety_clamp() -> None:
    """Vérifie que pulse_ms envoyé à l'ESP-32S ne dépasse jamais max_pump_pulse_sec * 1000."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    tsafe = config["hardware_hil"]["timing_and_safety"]
    max_sec = float(tsafe["max_pump_pulse_sec"])
    wd_sec = float(tsafe["hard_watchdog_sec"])
    max_ms = int(round(max_sec * 1000.0))

    assert clamp_pump_pulse_ms(99.0, max_sec, wd_sec) == max_ms
    assert clamp_pump_pulse_ms(-5.0, max_sec, wd_sec) == 0

    # Vérifie le bridage au sein de SerialHILBridge même si une durée excessive est demandée
    ctrl = build_hil_controller("A_Hysteresis", config)
    bridge = SerialHILBridge(
        config=config,
        controller=ctrl,
        strategy_name="A_Hysteresis",
        use_mock=True,
        pump_pulse_sec=45.0,
    )
    try:
        assert bridge.pulse_ms_on_zone1 <= max_ms
        bridge._send_zone1_pump_command(99999)
        assert bridge._last_sent_command is not None
        assert bridge._last_sent_command["action"] == 1
        assert bridge._last_sent_command["pulse_ms"] <= max_ms
    finally:
        bridge.close()


def test_end_to_end_10_step_mock_hil_with_xgboost(tmp_path: Path) -> None:
    """Exécute 10 pas HIL complets avec MockESP32Serial et XGBoostMPC et vérifie trames + CSV."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    xgb_path = ROOT_DIR / config["paths"]["models_dir"] / "xgboost.joblib"
    assert xgb_path.exists(), "Le modèle xgboost.joblib doit être présent avant le test HIL."
    xgb_model = joblib.load(xgb_path)

    # Vérifie le cadrage JSON brut de MockESP32Serial (télémétrie + CAL + commande pompe)
    mock_serial = MockESP32Serial(config, seed=42)
    cal_resp = mock_serial.write((json.dumps({"cmd": "CAL"}) + "\n").encode("utf-8"))
    assert cal_resp > 0
    cal_line = json.loads(mock_serial.readline().decode("utf-8"))
    assert {"T", "RH", "soil_raw", "pump_active", "status"}.issubset(cal_line.keys())
    assert cal_line["cmd"] == "CAL"

    # Force un sol sec sur le pot simulé pour déclencher également l'arrosage Zone 1
    mock_serial.theta_pot = 0.11

    ctrl = build_hil_controller("C_XGBoostMPC", config, xgb_model=xgb_model)
    log_file = tmp_path / "hil_live_log.csv"
    bridge = SerialHILBridge(
        config=config,
        controller=ctrl,
        strategy_name="C_XGBoostMPC",
        use_mock=True,
        log_path=log_file,
        transport=mock_serial,
    )
    try:
        df = bridge.run_steps(n_steps=10, step_delay_sec=0.0)
    finally:
        bridge.close()

    assert len(df) == 10
    assert list(df.columns) == HIL_LOG_COLUMNS
    assert log_file.exists()

    df_disk = pd.read_csv(log_file)
    assert len(df_disk) == 10
    assert not df_disk.isna().any().any()
    assert "theta_z1_pred" in df_disk.columns

    # Vérifie la fusion Zone 1 réelle + Zones 2-4 virtuelles et les bornes d'action
    assert np.all((df_disk["action"] >= 0) & (df_disk["action"] <= 4))
    max_ms = int(float(config["hardware_hil"]["timing_and_safety"]["max_pump_pulse_sec"]) * 1000.0)
    assert np.all((df_disk["pulse_ms"] >= 0) & (df_disk["pulse_ms"] <= max_ms))
    assert np.all(df_disk["pulse_ms"][df_disk["action"] != 1] == 0)
    # Les zones 2, 3 et 4 doivent être distinctes et non constantes
    assert df_disk["theta_z2"].std() > 0 or df_disk["theta_z3"].std() > 0 or df_disk["theta_z4"].std() > 0


def test_hil_cal_command_and_adaptive_controller(tmp_path: Path) -> None:
    """Vérifie la commande CAL via SerialHILBridge et le mode D_AdaptiveXGBoostMPC."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    xgb_path = ROOT_DIR / config["paths"]["models_dir"] / "xgboost.joblib"
    xgb_model = joblib.load(xgb_path)

    ctrl_d = build_hil_controller("D_AdaptiveXGBoostMPC", config, xgb_model=xgb_model)
    log_file = tmp_path / "hil_adaptive_log.csv"
    bridge = SerialHILBridge(
        config=config,
        controller=ctrl_d,
        strategy_name="D_AdaptiveXGBoostMPC",
        use_mock=True,
        log_path=log_file,
    )
    try:
        tel = bridge.query_calibration()
        assert 0 <= tel.soil_raw <= 4095
        assert tel.status == "OK"
        df_d = bridge.run_steps(n_steps=5, step_delay_sec=0.0)
        assert len(df_d) == 5
        assert not df_d.isna().any().any()
        assert "theta_z1_pred" in df_d.columns
    finally:
        bridge.close()
