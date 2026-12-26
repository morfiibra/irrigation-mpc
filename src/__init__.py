"""Package principal du cadre de simulation et de commande prédictive pour l'irrigation multi-zones."""

from pathlib import Path
from typing import Any, Dict
import yaml


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Charge la configuration YAML complète du système depuis le chemin fourni ou par défaut."""
    if config_path is None:
        config_path = Path(__file__).resolve().parent.parent / "configs" / "default_config.yaml"
    else:
        config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)
