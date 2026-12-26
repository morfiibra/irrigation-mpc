"""Point d'entrée principal du pipeline complet de simulation, apprentissage et évaluation."""

from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd

# Garantit l'importation du package `src` quel que soit le répertoire courant
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import load_config
from src.dataset_builder import build_and_save_datasets
from src.experiments import run_all_experiments
from src.models import train_and_evaluate_models


def verify_result_csvs(results_dir: Path) -> None:
    """Vérifie que tous les CSV générés sont non vides, sans NaN et contiennent S_final."""
    required_csvs = [
        "ml_metrics.csv",
        "ml_horizon_metrics.csv",
        "feature_importance.csv",
        "validation_tuning.csv",
        "benchmark_summary.csv",
        "benchmark_paired_differences.csv",
        "benchmark_per_zone.csv",
        "benchmark_episodes.csv",
        "online_prediction_metrics.csv",
        "sensitivity_results.csv",
        "sensitivity_adaptive_results.csv",
        "safi_real_weather_benchmark.csv",
    ]
    for filename in required_csvs:
        path = results_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Fichier résultat manquant : {path}")
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError(f"Fichier résultat vide : {path}")
        if df.isna().any().any():
            raise ValueError(f"Valeurs NaN détectées dans : {path}")

    summary_df = pd.read_csv(results_dir / "benchmark_summary.csv")
    if "s_final_total_m3_mean" not in summary_df.columns:
        raise ValueError("La colonne s_final_total_m3_mean est absente de benchmark_summary.csv.")
    per_zone_df = pd.read_csv(results_dir / "benchmark_per_zone.csv")
    if "s_final_mm_mean" not in per_zone_df.columns or "s_final_m3_mean" not in per_zone_df.columns:
        raise ValueError("Les colonnes S_final sont absentes de benchmark_per_zone.csv.")


def main() -> None:
    """Exécute séquentiellement : jeu de données, modèles IA, tuning, benchmark, sensibilité, figures et rapport."""
    config = load_config(ROOT_DIR / "configs" / "default_config.yaml")

    print("[1/4] Génération des 30 épisodes exploratoires et découpage train/val/test...")
    datasets = build_and_save_datasets(config)
    print(
        f"      Lignes générées : train={len(datasets['train'])}, "
        f"val={len(datasets['val'])}, test={len(datasets['test'])}"
    )

    print("[2/4] Entraînement des modèles ML et évaluation multi-horizons (h=1..6)...")
    ml_out = train_and_evaluate_models(config)
    print("      Modèles sauvegardés et métriques exportées dans results/.")

    print("[3/4] Ajustement sur validation, benchmark apparié (10 épisodes), sensibilité, figures et rapport...")
    exp_out = run_all_experiments(config)

    results_dir = ROOT_DIR / config["paths"]["results_dir"]
    print("[4/4] Vérification de cohérence interne des CSV exportés...")
    verify_result_csvs(results_dir)

    print("Pipeline terminé avec succès.")
    print(f"Rapport généré : {exp_out['report_path']}")
    print(f"Figures générées : {len(exp_out['figures'])}")
    print("\nRésumé benchmark (extrait) :")
    cols = [
        "strategy",
        "water_total_m3_mean",
        "stress_deficit_total_mean",
        "drainage_total_m3_mean",
        "s_final_total_m3_mean",
    ]
    print(exp_out["benchmark"]["summary"][cols].to_string(index=False))


if __name__ == "__main__":
    main()
