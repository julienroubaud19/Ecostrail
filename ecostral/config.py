"""Central configuration and secrets loader for Ecostral."""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
SECRETS_PATH = PROJECT_ROOT / "secrets.json"


@dataclass
class Secrets:
    mistral_api_key: str
    wandb_api_key: str
    huggingface_token: str = ""
    electricity_price_eur_kwh: float = 0.12
    gpu_hourly_cost_eur: float = 3.50
    carbon_price_eur_per_kg: float = 0.05
    carbon_intensity_kg_kwh: float = 0.233


def load_secrets() -> Secrets:
    """Load secrets from secrets.json, falling back to environment variables."""
    if SECRETS_PATH.exists():
        data = json.loads(SECRETS_PATH.read_text())
    else:
        data = {
            "mistral_api_key": os.environ.get("MISTRAL_API_KEY", ""),
            "wandb_api_key": os.environ.get("WANDB_API_KEY", ""),
            "electricity_price_eur_kwh": float(os.environ.get("ELECTRICITY_PRICE_EUR_KWH", "0.12")),
            "gpu_hourly_cost_eur": float(os.environ.get("GPU_HOURLY_COST_EUR", "3.50")),
            "carbon_price_eur_per_kg": float(os.environ.get("CARBON_PRICE_EUR_PER_KG", "0.05")),
            "carbon_intensity_kg_kwh": float(os.environ.get("CARBON_INTENSITY_KG_KWH", "0.233")),
        }
    return Secrets(**data)


SECRETS: Secrets = load_secrets()

# W&B project settings
WANDB_PROJECT = "ecostral-optimizer"
WANDB_ENTITY: str | None = None  # Set to your W&B team name if applicable

# NeMo Framework Docker image
NEMO_IMAGE = "nvcr.io/nvidia/nemo:25.01"
NEMO_CACHE_DIR = Path("/home/nvidia/nemo_cache")
