"""Tests de validation de la simulation 3D cinéma, des exports JSON/JS et de la vidéo MP4."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import imageio.v2 as imageio

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config


def test_cinema_offline_bundle_and_trajectory_json() -> None:
    """Vérifie la présence de three.min.js hors ligne, cinema_trajectory.json et trajectory_bundle.js."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    ccfg = config["cinema_3d"]
    cinema_dir = ROOT_DIR / "cinema_3d"

    three_path = cinema_dir / "vendor" / "three.min.js"
    index_path = cinema_dir / "index.html"
    cinema_js_path = cinema_dir / "cinema.js"
    json_path = cinema_dir / "data" / str(ccfg["json_filename"])
    js_bundle_path = cinema_dir / "data" / str(ccfg["js_bundle_filename"])

    assert three_path.exists() and three_path.stat().st_size > 100_000
    assert index_path.exists() and index_path.stat().st_size > 1_000
    assert cinema_js_path.exists() and cinema_js_path.stat().st_size > 5_000
    assert json_path.exists() and json_path.stat().st_size > 10_000
    assert js_bundle_path.exists() and js_bundle_path.stat().st_size > 10_000

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records = payload["records"]
    assert len(records) == int(ccfg["episode_hours"])

    sample = records[0]
    for key in ["t", "hour", "T_air", "RH_air", "P_eff_true", "ET0_true", "A", "B", "C"]:
        assert key in sample

    for strat in ["A", "B", "C"]:
        s_block = sample[strat]
        assert 0 <= int(s_block["action"]) <= 4
        assert len(s_block["theta_true"]) == 4
        assert len(s_block["theta_stress"]) == 4
        assert len(s_block["theta_cc"]) == 4
        assert len(s_block["theta_pfp"]) == 4
        assert "cumulative_water_m3" in s_block
        assert "cumulative_stress" in s_block
        assert "cumulative_drainage_m3" in s_block

    js_text = js_bundle_path.read_text(encoding="utf-8")
    assert js_text.startswith("window.CINEMA_DATA = ")


def test_cinema_mp4_video_generated_and_readable() -> None:
    """Vérifie que results/simulation_3d_cinema.mp4 existe, est non vide et lisible."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    ccfg = config["cinema_3d"]
    mp4_path = ROOT_DIR / config["paths"]["results_dir"] / str(ccfg["video_filename"])

    assert mp4_path.exists()
    assert mp4_path.stat().st_size > 50_000

    reader = imageio.get_reader(str(mp4_path))
    try:
        first_frame = reader.get_data(0)
        assert first_frame.ndim == 3
        assert first_frame.shape[0] == int(ccfg["video_height"])
        assert first_frame.shape[1] == int(ccfg["video_width"])
    finally:
        reader.close()
