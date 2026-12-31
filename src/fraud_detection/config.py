"""Settings from configs/settings.yaml and project paths."""

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(os.getenv("FRAUD_ROOT", Path.cwd()))
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
SETTINGS_FILE = ROOT / "configs" / "settings.yaml"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Costs(_Strict):
    review_cost: float = Field(gt=0)
    fixed_fraud_loss: float = Field(ge=0)
    review_cost_grid: list[float]


class Rules(_Strict):
    min_seconds_since_signup: float = Field(ge=0)
    max_device_purchases_24h: int = Field(ge=1)


class DateSplit(_Strict):
    validation_start: str
    test_start: str


class ShareSplit(_Strict):
    validation_start: float = Field(gt=0, lt=1)
    test_start: float = Field(gt=0, lt=1)


class Training(_Strict):
    seed: int
    tuning_folds: int = Field(ge=2)
    bootstrap_samples: int = Field(ge=10)


class Settings(_Strict):
    costs: Costs
    rules: Rules
    ecommerce: DateSplit
    bank: ShareSplit
    training: Training


def load_settings(path: Path = SETTINGS_FILE) -> Settings:
    raw: dict[str, Any] = yaml.safe_load(path.read_text())
    return Settings(**raw)
