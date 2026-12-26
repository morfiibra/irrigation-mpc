"""Générateur vidéo MP4 3D comparatif (Stratégie A vs Stratégie C) pour présentation PowerPoint.

Utilise matplotlib (projection 3D isométrique/perspective animée), Pillow et
imageio-ffmpeg pour produire une vidéo H.264 de 30 secondes (`results/simulation_3d_cinema.mp4`)
à partir des trajectoires réelles exportées dans `cinema_3d/data/cinema_trajectory.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple
import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.cinema_exporter import export_cinema_trajectories


def _lerp_rgb(c1: Tuple[float, float, float], c2: Tuple[float, float, float], t: float) -> Tuple[float, float, float]:
    """Interpole linéairement deux couleurs RGB dans [0, 1]."""
    tc = float(np.clip(t, 0.0, 1.0))
    return (
        c1[0] + tc * (c2[0] - c1[0]),
        c1[1] + tc * (c2[1] - c1[1]),
        c1[2] + tc * (c2[2] - c1[2]),
    )


def _draw_box_3d(
    ax: Any,
    cx: float,
    cy: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
    facecolor: Any,
    edgecolor: str = "#1e293b",
    alpha: float = 0.92,
    lw: float = 0.7,
) -> None:
    """Ajoute un prisme rectangulaire 3D sur un axe Matplotlib 3D."""
    x0, x1 = cx - dx / 2.0, cx + dx / 2.0
    y0, y1 = cy - dy / 2.0, cy + dy / 2.0
    z1 = z0 + dz
    verts = [
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
    ]
    poly = Poly3DCollection(
        verts,
        facecolors=facecolor,
        edgecolors=edgecolor,
        linewidths=lw,
        alpha=alpha,
    )
    ax.add_collection3d(poly)


def _render_strategy_3d_panel(
    ax: Any,
    rec_t: float,
    records: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    strategy_code: str,
    title_fr: str,
    tank_capacity_m3: float,
    azim_deg: float,
    elev_deg: float,
    rain_seed_phase: float,
) -> None:
    """Dessine la scène 3D (4 parcelles, colonnes d'humidité, réservoir, vannes, pluie) sur `ax`."""
    ax.cla()
    idx0 = min(len(records) - 1, max(0, int(np.floor(rec_t))))
    idx1 = min(len(records) - 1, idx0 + 1)
    frac = rec_t - idx0

    r0 = records[idx0]
    r1 = records[idx1]
    s0 = r0[strategy_code]
    s1 = r1[strategy_code]

    action = int(s0["action"])
    rain_mm = float(r0["P_eff_true"])
    hour_val = float(r0["hour"]) + frac
    cum_water = float(s0["cumulative_water_m3"]) + frac * (float(s1["cumulative_water_m3"]) - float(s0["cumulative_water_m3"]))
    cum_stress = float(s0["cumulative_stress"]) + frac * (float(s1["cumulative_stress"]) - float(s0["cumulative_stress"]))
    cum_drain = float(s0["cumulative_drainage_m3"]) + frac * (float(s1["cumulative_drainage_m3"]) - float(s0["cumulative_drainage_m3"]))

    # Teinte du fond selon le cycle diurne et la pluie
    is_day = 6.0 <= hour_val <= 19.0
    bg_hex = "#101a2d" if not is_day else ("#3a4659" if rain_mm > 0.05 else "#17253d")
    ax.set_facecolor(bg_hex)

    # Coordonnées 3D des 4 parcelles et des 4 vannes
    plot_xy = [(-2.2, -1.6), (2.2, -1.6), (-2.2, 2.0), (2.2, 2.0)]
    valve_xy = [(-2.0, -4.6), (-0.7, -4.6), (0.7, -4.6), (2.0, -4.6)]
    valve_colors = ["#f97316", "#06b6d4", "#a855f7", "#10b981"]

    dry_rgb = (0.84, 0.72, 0.56)
    wet_rgb = (0.29, 0.18, 0.09)

    # Base station hydraulique + réservoir d'eau
    _draw_box_3d(ax, 0.0, -4.8, 0.0, 7.6, 1.4, 0.25, facecolor="#475569", alpha=0.95)
    tank_fill = float(np.clip(1.0 - cum_water / max(1.0, tank_capacity_m3), 0.06, 1.0))
    _draw_box_3d(ax, -3.3, -4.8, 0.25, 1.1, 1.1, 2.8, facecolor="#94a3b8", edgecolor="#e2e8f0", alpha=0.22)
    _draw_box_3d(ax, -3.3, -4.8, 0.27, 0.95, 0.95, 2.7 * tank_fill, facecolor="#0ea5e9", edgecolor="#38bdf8", alpha=0.82)
    ax.text(-3.3, -4.8, 3.25, f"Eau\n{cum_water:.1f} m³", color="#e0f2fe", fontsize=7.5, ha="center", fontweight="bold")

    # Pompe & 4 électrovannes
    pump_color = "#22c55e" if action > 0 else "#64748b"
    _draw_box_3d(ax, 3.1, -4.8, 0.25, 0.9, 0.7, 0.65, facecolor=pump_color, edgecolor="#f8fafc", alpha=0.95)
    for idx in range(4):
        vx, vy = valve_xy[idx]
        px, py = plot_xy[idx]
        is_active = action == idx + 1
        v_col = "#22c55e" if is_active else valve_colors[idx]
        _draw_box_3d(ax, vx, vy, 0.25, 0.45, 0.45, 0.45 if is_active else 0.3, facecolor=v_col, alpha=0.95)
        # Tuyau entre la vanne et la parcelle
        pipe_col = "#38bdf8" if is_active else "#475569"
        ax.plot([vx, px], [vy + 0.2, py - 1.2], [0.42, 0.48], color=pipe_col, linewidth=2.6 if is_active else 1.2)

    # 4 parcelles surélevées + colonnes de niveau d'humidité + gouttelettes
    for idx, zmeta in enumerate(zones):
        px, py = plot_xy[idx]
        th0 = float(s0["theta_true"][idx])
        th1 = float(s1["theta_true"][idx])
        th = th0 + frac * (th1 - th0)
        pfp = float(zmeta["theta_pfp"])
        stress = float(zmeta["theta_stress"])
        cc = float(zmeta["theta_cc"])

        wetness = (th - pfp) / max(1e-5, cc - pfp)
        soil_rgb = _lerp_rgb(dry_rgb, wet_rgb, wetness)

        # Bac sol 3D
        _draw_box_3d(ax, px, py, 0.0, 2.9, 2.2, 0.55, facecolor=soil_rgb, edgecolor="#785a3c", alpha=0.95)

        # Colonne verticale d'humidité relative (à côté de la parcelle)
        bar_h = float(np.clip(wetness, 0.05, 1.15)) * 2.1
        bar_col = "#f59e0b" if th < stress else ("#38bdf8" if th > cc else "#22c55e")
        _draw_box_3d(ax, px + 1.25, py + 0.85, 0.55, 0.36, 0.36, bar_h, facecolor=bar_col, edgecolor="#f8fafc", alpha=0.9)

        # Cultures stylisées sur la parcelle
        crop_col = "#b8962e" if th < stress else ("#38a169" if idx != 2 else "#74a644")
        crop_h = 0.38 if th >= stress else 0.25
        for ox in [-0.7, 0.0, 0.7]:
            for oy in [-0.5, 0.35]:
                _draw_box_3d(ax, px + ox, py + oy, 0.55, 0.28, 0.28, crop_h, facecolor=crop_col, edgecolor="#14532d", alpha=0.88, lw=0.4)

        ax.text(
            px,
            py,
            1.45,
            f"Z{idx + 1}: {th:.3f}",
            color="#f8fafc",
            fontsize=8,
            ha="center",
            fontweight="bold",
        )

        # Gouttes d'irrigation si vanne active sur cette parcelle
        if action == idx + 1:
            xs = px + np.linspace(-1.0, 1.0, 12)
            ys = py + np.array([-0.5, 0.35] * 6)
            zs = 1.05 - ((rain_seed_phase + np.linspace(0, 0.8, 12)) % 0.5)
            ax.scatter(xs, ys, zs, color="#38bdf8", s=22, alpha=0.9)

    # Pluie 3D
    if rain_mm > 0.05:
        rng_r = np.random.default_rng(int(rain_seed_phase * 1000) % 10000)
        rx = rng_r.uniform(-4.0, 4.0, 35)
        ry = rng_r.uniform(-4.5, 3.5, 35)
        rz = rng_r.uniform(0.8, 3.8, 35)
        ax.scatter(rx, ry, rz, color="#bae6fd", s=10, marker="|", alpha=0.7)

    ax.set_xlim(-4.4, 4.4)
    ax.set_ylim(-5.6, 3.8)
    ax.set_zlim(0.0, 3.8)
    ax.view_init(elev=elev_deg, azim=azim_deg)
    ax.set_axis_off()
    ax.set_title(
        f"{title_fr}\nEau: {cum_water:.2f} m³ | Stress: {cum_stress:.3f} | Drainage: {cum_drain:.2f} m³",
        color="#f8fafc",
        fontsize=10.5,
        fontweight="bold",
        pad=4,
    )


def generate_cinema_mp4(
    config: Optional[Dict[str, Any]] = None,
    trajectory_json_path: Optional[str | Path] = None,
    output_mp4_path: Optional[str | Path] = None,
) -> Path:
    """Génère la vidéo MP4 3D comparant Stratégie A et Stratégie C pendant 30 secondes."""
    cfg = config or load_config(ROOT_DIR / "configs" / "default_config.yaml")
    ccfg = cfg["cinema_3d"]

    json_path = (
        Path(trajectory_json_path)
        if trajectory_json_path is not None
        else ROOT_DIR / "cinema_3d" / "data" / str(ccfg["json_filename"])
    )
    if not json_path.exists():
        export_cinema_trajectories(cfg)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    records: List[Dict[str, Any]] = payload["records"]
    zones: List[Dict[str, Any]] = payload["zones"]
    tank_cap = float(payload["meta"].get("tank_capacity_m3", ccfg["tank_capacity_m3"]))

    out_path = (
        Path(output_mp4_path)
        if output_mp4_path is not None
        else ROOT_DIR / cfg["paths"]["results_dir"] / str(ccfg["video_filename"])
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    duration_sec = int(ccfg["video_duration_sec"])
    fps = int(ccfg["video_fps"])
    width = int(ccfg["video_width"])
    height = int(ccfg["video_height"])
    n_frames = duration_sec * fps
    n_hours = len(records)

    fig = plt.figure(figsize=(width / 100.0, height / 100.0), dpi=100, facecolor="#0b1320")
    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    ax_right = fig.add_subplot(1, 2, 2, projection="3d")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.06, top=0.84, wspace=0.04)

    header_txt = fig.text(
        0.5,
        0.955,
        "",
        ha="center",
        va="top",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
    )
    footer_txt = fig.text(
        0.5,
        0.02,
        "",
        ha="center",
        va="bottom",
        color="#4ade80",
        fontsize=12,
        fontweight="bold",
    )

    with imageio.get_writer(
        str(out_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        quality=7,
    ) as writer:
        for f_idx in range(n_frames):
            prog = f_idx / max(1, n_frames - 1)
            rec_t = prog * (n_hours - 1)
            idx0 = min(n_hours - 1, int(np.floor(rec_t)))
            rec = records[idx0]

            # Mouvement cinématique doux de la caméra 3D
            azim = -52.0 + 38.0 * np.sin(2.0 * np.pi * prog)
            elev = 26.0 + 6.0 * np.cos(2.0 * np.pi * prog)

            _render_strategy_3d_panel(
                ax_left,
                rec_t=rec_t,
                records=records,
                zones=zones,
                strategy_code="A",
                title_fr="Stratégie A : Hystérésis (Référence)",
                tank_capacity_m3=tank_cap,
                azim_deg=azim,
                elev_deg=elev,
                rain_seed_phase=f_idx * 0.15,
            )
            _render_strategy_3d_panel(
                ax_right,
                rec_t=rec_t,
                records=records,
                zones=zones,
                strategy_code="C",
                title_fr="Stratégie C : XGBoost + MPC",
                tank_capacity_m3=tank_cap,
                azim_deg=azim,
                elev_deg=elev,
                rain_seed_phase=f_idx * 0.15,
            )

            day_num = idx0 // 24 + 1
            hr_val = int(rec["hour"])
            rain_val = float(rec["P_eff_true"])
            meteo_lbl = f"Pluie {rain_val:.1f} mm/h" if rain_val > 0.05 else f"ET₀ {float(rec['ET0_true']):.2f} mm/h"
            header_txt.set_text(
                f"Simulation 3D Cinéma — Jour {day_num}/7 · {hr_val:02d}:00 (t={idx0} h) | "
                f"T={float(rec['T_air']):.1f} °C · RH={float(rec['RH_air']):.0f} % · {meteo_lbl}"
            )

            w_a = float(rec["A"]["cumulative_water_m3"])
            w_c = float(rec["C"]["cumulative_water_m3"])
            if w_a > 1e-6:
                save_pct = (w_a - w_c) / w_a * 100.0
                save_str = f"{save_pct:+.1f} % ({w_a - w_c:+.2f} m³)"
            else:
                save_str = "0.0 % (0.00 m³)"

            footer_txt.set_text(
                f"Compteur d'économie d'eau (C vs A) : {save_str}   |   "
                f"Vanne A : {int(rec['A']['action'])}   ·   Vanne C : {int(rec['C']['action'])}"
            )

            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            writer.append_data(rgba[:, :, :3].copy())
            if (f_idx + 1) % 108 == 0 or f_idx == n_frames - 1:
                print(f"Rendu MP4 : {f_idx + 1}/{n_frames} images", flush=True)

    plt.close(fig)
    return out_path


if __name__ == "__main__":
    mp4_path = generate_cinema_mp4()
    size_mb = mp4_path.stat().st_size / (1024.0 * 1024.0)
    print(f"Vidéo MP4 générée : {mp4_path} ({size_mb:.2f} Mo)")
