"""Interface Streamlit en français pour la simulation et l'analyse du système d'irrigation IA + MPC."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.controllers import (
    HysteresisController,
    MPCWeights,
    NominalPhysicsMPC,
    XGBoostMPC,
    build_shared_mpc_components,
)
from src.experiments import _run_single_episode
from src.hil_bridge import SerialHILBridge, build_hil_controller
from src.simulator import (
    EpisodePerturbations,
    HydrologicalSimulator,
    build_zones_from_config,
    generate_weather_sequence,
)


st.set_page_config(
    page_title="Irrigation Intelligente ML + MPC (EST Safi)",
    layout="wide",
)


@st.cache_resource
def load_system_resources() -> Dict[str, Any]:
    """Charge la configuration, le modèle XGBoost entraîné et les paramètres nominaux."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")
    models_dir = ROOT_DIR / config["paths"]["models_dir"]
    results_dir = ROOT_DIR / config["paths"]["results_dir"]
    xgb_path = models_dir / "xgboost.joblib"
    xgb_model = joblib.load(xgb_path) if xgb_path.exists() else None

    tuning_path = results_dir / "validation_tuning.csv"
    weights_b = MPCWeights.from_dict(config["controllers"]["mpc"]["initial_weights"])
    weights_c = MPCWeights.from_dict(config["controllers"]["mpc"]["initial_weights"])
    if tuning_path.exists():
        t_df = pd.read_csv(tuning_path)
        for strat, attr in [("B_NominalPhysicsMPC", "b"), ("C_XGBoostMPC", "c")]:
            sub = t_df[t_df["strategy"] == strat]
            if not sub.empty:
                best = sub.sort_values("validation_score").iloc[0]
                w_obj = MPCWeights(
                    w_water=float(best["w_water"]),
                    w_stress=float(best["w_stress"]),
                    w_excess=float(best["w_excess"]),
                    w_switch=float(best["w_switch"]),
                )
                if attr == "b":
                    weights_b = w_obj
                else:
                    weights_c = w_obj

    return {
        "config": config,
        "xgb_model": xgb_model,
        "weights_b": weights_b,
        "weights_c": weights_c,
        "results_dir": results_dir,
        "figures_dir": ROOT_DIR / config["paths"]["figures_dir"],
    }


def _read_csv_if_exists(path: Path) -> pd.DataFrame | None:
    """Lit un CSV s'il existe, sinon retourne None."""
    return pd.read_csv(path) if path.exists() else None


def main() -> None:
    """Point d'entrée de l'application Streamlit à 5 onglets."""
    res = load_system_resources()
    config = res["config"]
    results_dir: Path = res["results_dir"]
    figures_dir: Path = res["figures_dir"]

    st.title("Système intelligent d'irrigation multi-zones : Apprentissage automatique et MPC")
    st.caption(
        "Projet de fin d'études — Mécatronique et Intelligence Artificielle (EST Safi) | "
        "Acquisition virtuelle : capteurs T_air, RH_air et θ_meas[0..3] uniquement"
    )

    tabs = st.tabs(
        [
            "1. Simulation interactive",
            "2. Comparaison quantitative",
            "3. Performance IA",
            "4. Analyse de sensibilité",
            "5. Architecture, protocole et limites",
            "6. Banc d'Essai Réel (HIL ESP32)",
            "7. Simulation 3D Cinéma",
        ]
    )

    # ------------------------------------------------------------------
    # ONGLET 1 : Simulation interactive
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Simulation interactive en boucle fermée")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            strat_choice = st.selectbox(
                "Stratégie de commande",
                ["A_Hysteresis", "B_NominalPhysicsMPC", "C_XGBoostMPC"],
            )
        with col2:
            scen_names = [s["name"] for s in config["sensitivity"]["scenarios"]]
            scen_choice = st.selectbox("Scénario physique du simulateur", scen_names)
        with col3:
            n_days = st.slider("Durée de simulation (jours)", min_value=3, max_value=30, value=10)
        with col4:
            seed_val = st.number_input("Graine aléatoire", min_value=0, max_value=999999, value=5000, step=1)

        if strat_choice == "C_XGBoostMPC" and res["xgb_model"] is None:
            st.warning("Modèle XGBoost introuvable dans `models/`. Exécutez d'abord `python main.py`.")
        else:
            scen_cfg = next(s for s in config["sensitivity"]["scenarios"] if s["name"] == scen_choice)
            pert = EpisodePerturbations(
                name=scen_choice,
                drainage_rate_override=float(scen_cfg["drainage_rate"]),
                kc_multiplier=float(scen_cfg["kc_multiplier"]),
                zr_multiplier=float(scen_cfg["zr_multiplier"]),
                noise_multiplier=float(scen_cfg["noise_multiplier"]),
            )
            nominal_zones = build_zones_from_config(config)
            sim = HydrologicalSimulator(config, perturbations=pert)
            ep_hours = int(n_days) * 24

            rng = np.random.default_rng(int(seed_val))
            weather = generate_weather_sequence(ep_hours, config, rng)
            init_sat = rng.uniform(
                float(config["benchmark"]["initial_saturation_min"]),
                float(config["benchmark"]["initial_saturation_max"]),
                size=len(nominal_zones),
            )

            if strat_choice == "A_Hysteresis":
                ctrl = HysteresisController(nominal_zones, config)
            elif strat_choice == "B_NominalPhysicsMPC":
                shared = build_shared_mpc_components(nominal_zones, config, weights=res["weights_b"])
                ctrl = NominalPhysicsMPC(
                    nominal_zones, config, weights=res["weights_b"], shared_components=shared
                )
            else:
                shared = build_shared_mpc_components(nominal_zones, config, weights=res["weights_c"])
                ctrl = XGBoostMPC(
                    nominal_zones,
                    config,
                    xgb_model=res["xgb_model"],
                    weights=res["weights_c"],
                    shared_components=shared,
                )

            sim_out = _run_single_episode(
                ctrl,
                sim,
                seed=int(seed_val),
                episode_hours=ep_hours,
                initial_saturation=init_sat,
                weather=weather,
                record_trajectory=True,
            )

            k1, k2, k3, k4, k5, k6 = st.columns(6)
            k1.metric("Eau pompée (m³)", f"{sim_out['water_total_m3']:.2f}")
            k2.metric("Déficit de stress", f"{sim_out['stress_deficit_total']:.3f}")
            k3.metric("Drainage (m³)", f"{sim_out['drainage_total_m3']:.2f}")
            k4.metric("Stock final S_final (m³)", f"{sim_out['s_final_total_m3']:.2f}")
            k5.metric("Commutations vanne", f"{sim_out['valve_switch_count']}")
            k6.metric("Latence moyenne (ms)", f"{sim_out['mean_step_latency_ms']:.2f}")

            traj_df = sim_out["trajectory"]
            fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
            for z_idx, z in enumerate(nominal_zones):
                ax = axes[z_idx]
                ax.axhspan(z.theta_stress, z.theta_cc, color="#d4edda", alpha=0.55, label="Bande cible [stress, CC]")
                ax.axhline(z.theta_pfp, color="#7f7f7f", linestyle=":", linewidth=1.2, label="PFP")
                ax.axhline(z.theta_stress, color="#ff7f0e", linestyle="--", linewidth=1.1, label="Seuil stress")
                ax.axhline(z.theta_cc, color="#17becf", linestyle="--", linewidth=1.1, label="Capacité au champ")
                ax.plot(
                    traj_df["t"],
                    traj_df[f"theta_true_z{z.zone_id}"],
                    color="#1f77b4",
                    linewidth=1.5,
                    label="θ vraie",
                )
                ax.plot(
                    traj_df["t"],
                    traj_df[f"theta_meas_z{z.zone_id}"],
                    color="#9467bd",
                    alpha=0.45,
                    linewidth=0.9,
                    label="θ mesurée (bruitée)",
                )
                ax2 = ax.twinx()
                ax2.bar(
                    traj_df["t"],
                    traj_df[f"i_net_z{z.zone_id}"],
                    color="#d62728",
                    alpha=0.35,
                    width=0.9,
                    label="Irrigation nette (mm)",
                )
                ax2.set_ylabel("I_net (mm)")
                ax2.set_ylim(0, max(12.0, float(ax2.get_ylim()[1])))
                ax2.grid(False)
                ax.set_ylabel("θ (m³/m³)")
                ax.set_title(f"Zone {z.zone_id} — {z.name}")
                ax.grid(True, alpha=0.3)
                if z_idx == 0:
                    ax.legend(loc="upper right", ncol=3, fontsize=8)
            axes[-1].set_xlabel("Temps (heures)")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    # ------------------------------------------------------------------
    # ONGLET 2 : Comparaison quantitative
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Benchmark apparié sur 10 épisodes de test (moyenne ± écart-type)")
        st.info(
            "Avec 10 épisodes appariés, aucune affirmation de significativité statistique n'est formulée. "
            "Le stock final S_final est présenté conjointement afin d'éviter toute confusion entre "
            "économie d'eau réelle et assèchement du sol en fin d'épisode."
        )
        sum_df = _read_csv_if_exists(results_dir / "benchmark_summary.csv")
        paired_df = _read_csv_if_exists(results_dir / "benchmark_paired_differences.csv")
        pz_df = _read_csv_if_exists(results_dir / "benchmark_per_zone.csv")

        if sum_df is not None:
            st.markdown("**Tableau synthétique par stratégie**")
            st.dataframe(sum_df, use_container_width=True)
        else:
            st.warning("Exécutez `python main.py` pour générer `benchmark_summary.csv`.")

        if paired_df is not None:
            st.markdown("**Différences appariées (C - B, B - A, C - A)**")
            st.dataframe(paired_df, use_container_width=True)

        if pz_df is not None:
            st.markdown("**Détail par parcelle et vérification de S_final**")
            st.dataframe(pz_df, use_container_width=True)

        fig2_path = figures_dir / "fig2_comparaison_benchmark.png"
        if fig2_path.exists():
            st.image(str(fig2_path), caption="Comparaison eau, stress, drainage et stock final S_final")

    # ------------------------------------------------------------------
    # ONGLET 3 : Performance IA
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Évaluation des modèles d'apprentissage automatique sur les épisodes de test")
        ml_df = _read_csv_if_exists(results_dir / "ml_metrics.csv")
        hor_df = _read_csv_if_exists(results_dir / "ml_horizon_metrics.csv")
        imp_df = _read_csv_if_exists(results_dir / "feature_importance.csv")
        online_df = _read_csv_if_exists(results_dir / "online_prediction_metrics.csv")

        if ml_df is not None:
            st.markdown("**Métriques globales (1-pas et horizons 1..6 vs Persistance)**")
            st.dataframe(ml_df, use_container_width=True)
        if hor_df is not None:
            st.markdown("**Dégradation multi-horizons en boucle fermée (h = 1..6)**")
            st.dataframe(hor_df, use_container_width=True)
        if online_df is not None:
            st.markdown("**Précision de prédiction en ligne des contrôleurs MPC (B vs C)**")
            st.dataframe(online_df, use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            f3 = figures_dir / "fig3_ml_horizons.png"
            if f3.exists():
                st.image(str(f3), caption="Dégradation RMSE et R² par horizon")
        with c_right:
            f4 = figures_dir / "fig4_feature_importance.png"
            if f4.exists():
                st.image(str(f4), caption="Top-12 importances XGBoost")

        if imp_df is not None:
            st.markdown("**Importance complète des variables**")
            st.dataframe(imp_df, use_container_width=True)

    # ------------------------------------------------------------------
    # ONGLET 4 : Analyse de sensibilité
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Robustesse sous perturbations (sans réentraînement ni recalibrage)")
        sens_df = _read_csv_if_exists(results_dir / "sensitivity_results.csv")
        if sens_df is not None:
            st.dataframe(sens_df, use_container_width=True)
        f5 = figures_dir / "fig5_analyse_sensibilite.png"
        if f5.exists():
            st.image(str(f5), caption="Analyse de sensibilité sur 4 scénarios")

        sens_ad_df = _read_csv_if_exists(results_dir / "sensitivity_adaptive_results.csv")
        if sens_ad_df is not None:
            st.markdown("**Comparaison avec D_AdaptiveXGBoostMPC (randomisation ±20 % + EWMA α=0,25)**")
            st.dataframe(sens_ad_df, use_container_width=True)
        f6 = figures_dir / "fig6_adaptive_robustness.png"
        if f6.exists():
            st.image(str(f6), caption="Robustesse comparée incluant D_AdaptiveXGBoostMPC")

        safi_df = _read_csv_if_exists(results_dir / "safi_real_weather_benchmark.csv")
        if safi_df is not None:
            st.markdown("**Validation météorologique réelle — Safi, Maroc (30 jours)**")
            st.dataframe(safi_df, use_container_width=True)

    # ------------------------------------------------------------------
    # ONGLET 5 : Architecture, protocole et limites
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Architecture du système, équations et limites méthodologiques")
        st.markdown(
            """
### Architecture et flux d'information
```
[Simulateur Hydrologique Caché: S_true, ET0_true, P_eff_true, Rayonnement]
        │
        ▼ (Capteurs virtuels bruités uniquement)
[Observations: t, hour, T_air_meas, RH_air_meas, theta_meas[0..3]]
        │
        ├──► Stratégie A : Hystérésis (seuils stress + 15% / 65% RU utile)
        ├──► Stratégie B : MPC Physique Nominale (P_eff = 0, ET0 empirique)
        └──► Stratégie C : MPC XGBoost (prédiction récursive delta_theta sur 6 h)
                  ▲
                  └── Objets partagés : 125 séquences, coût J, budget 24 h, repli, prévision T/RH
```

### Équations du bilan hydrique (pas horaire)
- Humidité volumique : $\\theta = S / Z_r$
- Lame nette d'irrigation : $I_{\\text{net}} = \\eta \\cdot (q \\cdot \\tau) / A$ (avec $1\\text{ L/m}^2 = 1\\text{ mm}$)
- Stock disponible et drainage : $W = S + P_{\\text{eff}} + I_{\\text{net}}$, $D = r_d \\cdot \\max(0, W - \\theta_{\\text{cc}} Z_r)$
- Stress hydrique $K_s$ : nul sous $\\theta_{\\text{pfp}}$, linéaire sur $[\\theta_{\\text{pfp}}, \\theta_{\\text{stress}}]$, unitaire au-dessus
- Évapotranspiration et bilan : $ET = \\min(K_s K_c ET_0, W - D)$, $S_{t+1} = W - D - ET$

### Limites : capteurs et validation terrain
- **Capteurs virtuels** : un capteur d'air (T, RH) seul ne mesure pas l'humidité du sol ; un prototype physique impose des sondes capacitives/TDR réelles sur chaque parcelle.
- **Simulateur synthétique** : proxy simplifié d'ET0 (et non Penman-Monteith), drainage instantané au régime nominal, pas de validation agronomique sur champ ni de modèle de rendement.
            """
        )

        report_path = results_dir / "rapport_synthese.md"
        if report_path.exists():
            report_text = report_path.read_text(encoding="utf-8")
            st.download_button(
                label="Télécharger le rapport complet (rapport_synthese.md)",
                data=report_text,
                file_name="rapport_synthese.md",
                mime="text/markdown",
            )
            with st.expander("Aperçu du rapport de synthèse généré"):
                st.markdown(report_text)

    # ------------------------------------------------------------------
    # ONGLET 6 : Banc d'Essai Réel (HIL ESP32)
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Banc d'Essai Hybride Hardware-in-the-Loop (NodeMCU ESP-32S)")
        st.info(
            "Architecture hybride : la Zone 1 (Sableux_Maraichage) correspond au pot physique "
            "mesuré en temps réel par la sonde sur GPIO 34 et irrigué par le relais/pompe sur GPIO 26 ; "
            "les Zones 2, 3 et 4 évoluent en parallèle dans le simulateur hydrologique avec les "
            "mesures réelles de température et d'humidité de l'air du capteur DHT22 (GPIO 4)."
        )

        hcfg = config["hardware_hil"]
        cal_cfg = hcfg["calibration"]
        tsafe_cfg = hcfg["timing_and_safety"]

        if "hil_adc_dry" not in st.session_state:
            st.session_state["hil_adc_dry"] = int(cal_cfg["adc_dry"])
        if "hil_adc_wet" not in st.session_state:
            st.session_state["hil_adc_wet"] = int(cal_cfg["adc_wet"])
        if "hil_cal_status" not in st.session_state:
            st.session_state["hil_cal_status"] = ""

        c1, c2, c3 = st.columns(3)
        with c1:
            hil_mode = st.radio(
                "Mode matériel",
                ["Simulation Matérielle (Mock ESP32)", "Port Série Réel (USB)"],
            )
            use_mock = hil_mode == "Simulation Matérielle (Mock ESP32)"
            com_port = st.text_input("Port série (COM / /dev/ttyUSB0)", value=str(hcfg["serial_port"]))
        with c2:
            strat_ui_map = {
                "A - Hystérésis": "A_Hysteresis",
                "B - MPC Physique": "B_NominalPhysicsMPC",
                "C - XGBoost + MPC": "C_XGBoostMPC",
                "D - XGBoost Adaptatif + MPC": "D_AdaptiveXGBoostMPC",
            }
            strat_label = st.selectbox("Stratégie de commande HIL", list(strat_ui_map.keys()), index=3)
            strat_key = strat_ui_map[strat_label]
            pulse_sec = st.slider(
                "Durée d'impulsion pompe (s) [plafonnée par sécurité]",
                min_value=1.0,
                max_value=6.0,
                value=float(tsafe_cfg["default_pump_pulse_sec"]),
                step=0.5,
            )
            st.caption(
                f"Plafond logiciel : {float(tsafe_cfg['max_pump_pulse_sec']):.1f} s | "
                f"Chien de garde matériel ESP32 : {float(tsafe_cfg['hard_watchdog_sec']):.1f} s"
            )
        with c3:
            cal_b1, cal_b2 = st.columns(2)
            cal_dry_btn = cal_b1.button("Calibrer ADC Sec (Air/Sol Sec)")
            cal_wet_btn = cal_b2.button("Calibrer ADC Humide (Sol Saturé)")
            if cal_dry_btn or cal_wet_btn:
                try:
                    cal_ctrl = build_hil_controller("A_Hysteresis", config)
                    cal_bridge = SerialHILBridge(
                        config=config,
                        controller=cal_ctrl,
                        strategy_name="CAL",
                        use_mock=use_mock,
                        serial_port=com_port,
                    )
                    try:
                        cal_tel = cal_bridge.query_calibration()
                        if cal_dry_btn:
                            st.session_state["hil_adc_dry"] = int(cal_tel.soil_raw)
                            st.session_state["hil_cal_status"] = (
                                f"ADC Sec calibré à {cal_tel.soil_raw} "
                                f"(T={cal_tel.temp_c:.1f} °C, RH={cal_tel.rh_pct:.1f} %)."
                            )
                        else:
                            st.session_state["hil_adc_wet"] = int(cal_tel.soil_raw)
                            st.session_state["hil_cal_status"] = (
                                f"ADC Humide calibré à {cal_tel.soil_raw} "
                                f"(T={cal_tel.temp_c:.1f} °C, RH={cal_tel.rh_pct:.1f} %)."
                            )
                    finally:
                        cal_bridge.close()
                except Exception as exc:
                    st.session_state["hil_cal_status"] = f"Erreur de calibration ({com_port}) : {exc}"

            if st.session_state["hil_cal_status"]:
                st.caption(st.session_state["hil_cal_status"])

            adc_dry = st.number_input(
                "Calibration ADC Sec (0..4095)",
                min_value=0,
                max_value=4095,
                step=50,
                key="hil_adc_dry",
            )
            adc_wet = st.number_input(
                "Calibration ADC Humide (0..4095)",
                min_value=0,
                max_value=4095,
                step=50,
                key="hil_adc_wet",
            )
            n_hil_steps = st.slider("Nombre de pas HIL à exécuter", min_value=3, max_value=40, value=10)
            step_pause_sec = st.slider(
                "Temporisation inter-pas (s)",
                min_value=0.0,
                max_value=float(tsafe_cfg["demo_step_seconds"]),
                value=0.0 if use_mock else 2.0,
                step=0.5,
            )

        run_hil_btn = st.button("Lancer la session HIL", type="primary")
        kpi_placeholder = st.empty()
        plot_placeholder = st.empty()
        log_path = results_dir / str(hcfg["log_filename"])

        if run_hil_btn:
            if strat_key in ("C_XGBoostMPC", "D_AdaptiveXGBoostMPC") and res["xgb_model"] is None:
                st.error("Modèle XGBoost introuvable dans `models/`. Exécutez d'abord `python main.py`.")
            elif int(adc_dry) == int(adc_wet):
                st.error("Les valeurs ADC Sec et ADC Humide doivent être distinctes.")
            else:
                weights_hil = (
                    res["weights_c"]
                    if strat_key in ("C_XGBoostMPC", "D_AdaptiveXGBoostMPC")
                    else res["weights_b"]
                )
                ctrl_hil = build_hil_controller(
                    strategy_name=strat_key,
                    config=config,
                    xgb_model=res["xgb_model"],
                    weights=weights_hil,
                )
                try:
                    bridge = SerialHILBridge(
                        config=config,
                        controller=ctrl_hil,
                        strategy_name=strat_key,
                        use_mock=use_mock,
                        serial_port=com_port,
                        adc_dry=int(adc_dry),
                        adc_wet=int(adc_wet),
                        pump_pulse_sec=float(pulse_sec),
                        log_path=log_path,
                    )
                except Exception as exc:
                    st.error(f"Impossible d'ouvrir le port série {com_port} : {exc}")
                    bridge = None

                if bridge is not None:
                    zones = build_zones_from_config(config)
                    live_rows = []
                    try:
                        bridge.reset(max_steps=int(n_hil_steps))
                        for step_i in range(int(n_hil_steps)):
                            row = bridge.step()
                            live_rows.append(row)
                            live_df = pd.DataFrame(live_rows)

                            with kpi_placeholder.container():
                                k1, k2, k3, k4, k5 = st.columns(5)
                                k1.metric("Température DHT22", f"{row['T_air']:.1f} °C")
                                k2.metric("Humidité Air DHT22", f"{row['RH_air']:.1f} %")
                                k3.metric(
                                    "Humidité Sol Réelle (Z1)",
                                    f"{row['theta_z1_real']:.4f} m³/m³",
                                    delta=f"Prédit: {row['theta_z1_pred']:.4f}",
                                )
                                act_lbl = "Repos (0)" if row["action"] == 0 else f"Zone {row['action']}"
                                k4.metric("Décision MPC", act_lbl)
                                pump_lbl = f"ACTIVE ({row['pulse_ms']} ms)" if row["pulse_ms"] > 0 else "ARRÊT"
                                k5.metric("État Pompe Physique", pump_lbl)

                            fig_hil, ax_hil = plt.subplots(figsize=(11, 4.5))
                            ax_hil.axhspan(
                                zones[0].theta_stress,
                                zones[0].theta_cc,
                                color="#d4edda",
                                alpha=0.45,
                                label="Bande cible Z1 [stress, CC]",
                            )
                            ax_hil.plot(
                                live_df["step"],
                                live_df["theta_z1_real"],
                                marker="o",
                                linewidth=2.4,
                                color="#d62728",
                                label="Zone 1 : RÉELLE (Pot physique ESP32)",
                            )
                            ax_hil.plot(
                                live_df["step"],
                                live_df["theta_z1_pred"],
                                marker="s",
                                linestyle=":",
                                linewidth=2.0,
                                color="#ff7f0e",
                                label="Zone 1 : Prédiction 1-pas (Contrôleur)",
                            )
                            virt_colors = ["#1f77b4", "#2ca02c", "#9467bd"]
                            for z_i in [2, 3, 4]:
                                ax_hil.plot(
                                    live_df["step"],
                                    live_df[f"theta_z{z_i}"],
                                    linestyle="--",
                                    marker="x",
                                    linewidth=1.5,
                                    color=virt_colors[z_i - 2],
                                    label=f"Zone {z_i} : Virtuelle ({zones[z_i - 1].name})",
                                )
                            ax_hil.set_xlabel("Pas de commande HIL")
                            ax_hil.set_ylabel("Humidité volumique θ (m³/m³)")
                            ax_hil.set_title("Suivi en direct : Zone 1 Réelle + Prédiction vs Zones 2–4 Virtuelles")
                            ax_hil.grid(True, alpha=0.3)
                            ax_hil.legend(loc="best", fontsize=8, ncol=2)
                            fig_hil.tight_layout()
                            plot_placeholder.pyplot(fig_hil)
                            plt.close(fig_hil)

                            if step_pause_sec > 0.0 and step_i < int(n_hil_steps) - 1:
                                time.sleep(float(step_pause_sec))

                        pd.DataFrame(live_rows).to_csv(log_path, index=False)
                        st.success(f"Session HIL terminée ({len(live_rows)} pas journalisés dans `{log_path.name}`).")
                    finally:
                        bridge.close()

        hil_df = _read_csv_if_exists(log_path)
        if hil_df is not None:
            st.markdown("**Journal matériel HIL (`results/hil_live_log.csv`)**")
            st.dataframe(hil_df, use_container_width=True)
            st.download_button(
                label="Télécharger le journal HIL (hil_live_log.csv)",
                data=hil_df.to_csv(index=False),
                file_name="hil_live_log.csv",
                mime="text/csv",
            )

    # ------------------------------------------------------------------
    # ONGLET 7 : Simulation 3D Cinéma
    # ------------------------------------------------------------------
    with tabs[6]:
        st.subheader("Simulation 3D Cinéma en temps réel (WebGL hors ligne) et export vidéo")
        st.caption(
            "Scène 3D interactive pilotée par les trajectoires réelles de 7 jours (168 h) : "
            "humidité dynamique du sol, croissance/stress des cultures, réservoir, pompe, vannes, "
            "goutte-à-goutte, percolation, pluie et cycle solaire jour/nuit."
        )

        cinema_dir = ROOT_DIR / "cinema_3d"
        index_path = cinema_dir / "index.html"
        three_path = cinema_dir / "vendor" / "three.min.js"
        bundle_path = cinema_dir / "data" / str(config["cinema_3d"]["js_bundle_filename"])
        cinema_js_path = cinema_dir / "cinema.js"
        mp4_path = results_dir / str(config["cinema_3d"]["video_filename"])

        standalone_html: str | None = None
        if (
            index_path.exists()
            and three_path.exists()
            and bundle_path.exists()
            and cinema_js_path.exists()
        ):
            raw_html = index_path.read_text(encoding="utf-8")
            three_js = three_path.read_text(encoding="utf-8")
            bundle_js = bundle_path.read_text(encoding="utf-8")
            cinema_js = cinema_js_path.read_text(encoding="utf-8")

            # Injection inline via str.replace afin de fonctionner dans l'iframe Streamlit et en téléchargement autonome
            standalone_html = (
                raw_html.replace('<script src="vendor/three.min.js"></script>', f"<script>{three_js}</script>")
                .replace('<script src="data/trajectory_bundle.js"></script>', f"<script>{bundle_js}</script>")
                .replace('<script src="cinema.js"></script>', f"<script>{cinema_js}</script>")
            )
            components.html(standalone_html, height=760, scrolling=False)
        else:
            st.warning(
                "Les fichiers de la scène 3D sont incomplets. Exécutez `python src/cinema_exporter.py`."
            )

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            if mp4_path.exists():
                mp4_bytes = mp4_path.read_bytes()
                st.download_button(
                    label="Télécharger la vidéo PowerPoint (simulation_3d_cinema.mp4)",
                    data=mp4_bytes,
                    file_name="simulation_3d_cinema.mp4",
                    mime="video/mp4",
                )
            else:
                st.info("Vidéo MP4 non encore générée : exécutez `python src/cinema_video.py`.")
        with dl_col2:
            if standalone_html is not None:
                st.download_button(
                    label="Télécharger le package HTML 3D hors ligne (.html autonome)",
                    data=standalone_html.encode("utf-8"),
                    file_name="simulation_3d_irrigation_autonome.html",
                    mime="text/html",
                )


if __name__ == "__main__":
    main()
