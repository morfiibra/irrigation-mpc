"""Prépare les modèles de test sans lancer les campagnes de comparaison."""

from src import load_config
from src.dataset_builder import build_and_save_datasets
from src.models import train_and_evaluate_models


if __name__ == "__main__":
    config = load_config()
    build_and_save_datasets(config)
    train_and_evaluate_models(config)
