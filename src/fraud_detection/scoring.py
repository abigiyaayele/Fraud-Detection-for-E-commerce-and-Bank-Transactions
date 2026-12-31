"""Turn one payment into a decision with reasons."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from fraud_detection import features as ft
from fraud_detection.config import Settings
from fraud_detection.evaluation import expected_loss
from fraud_detection.models import FraudModel
from fraud_detection.store import HistoryStore, to_epoch

Decision = Literal["approve", "review", "block"]


@dataclass
class Score:
    decision: Decision
    fraud_probability: float | None  # None when a rule decided before the model
    expected_loss: float | None
    rules_broken: list[str]
    reasons: list[dict[str, str | float]]


class Scorer:
    """Load the saved models and score payments one at a time."""

    def __init__(self, model_dir: Path, settings: Settings) -> None:
        self.settings = settings
        self.ecommerce: FraudModel = joblib.load(model_dir / "ecommerce.joblib")
        self.bank: FraudModel = joblib.load(model_dir / "bank.joblib")
        self.history = HistoryStore(model_dir / "history.sqlite")

    def score_ecommerce(self, transaction_id: str, purchase: dict) -> Score:
        """Score a purchase, then remember it for later purchases on the same device."""
        row = pd.DataFrame([purchase])
        at = int(to_epoch(row["purchase_time"]).iloc[0])
        key = (transaction_id, purchase["device_id"], purchase["ip_address"], at)
        features = ft.ecommerce_features(row.assign(**self.history.lookup(*key)))
        self.history.add(*key)
        hits = ft.rule_hits(features, self.settings.rules).iloc[0]
        if hits.any():
            return Score("block", None, None, hits.index[hits].tolist(), [])
        return self._with_model(self.ecommerce, features, float(purchase["purchase_value"]))

    def score_bank(self, payment: dict) -> Score:
        features = ft.bank_features(pd.DataFrame([payment]))
        return self._with_model(self.bank, features, float(payment["Amount"]))

    def _with_model(self, model: FraudModel, features: pd.DataFrame, amount: float) -> Score:
        probability = float(model.predict(features)[0])
        costs = self.settings.costs
        loss = float(expected_loss(np.array([probability]), np.array([amount]), costs)[0])
        effect = model.contributions(features).iloc[0]
        top = effect.reindex(effect.abs().sort_values(ascending=False).index).head(3)
        reasons: list[dict[str, str | float]] = [
            {
                "feature": str(name),
                "effect": "raises risk" if value > 0 else "lowers risk",
                "size": round(float(abs(value)), 3),
            }
            for name, value in top.items()
            if value != 0
        ]
        decision: Decision = "review" if loss > costs.review_cost else "approve"
        return Score(decision, probability, loss, [], reasons)
