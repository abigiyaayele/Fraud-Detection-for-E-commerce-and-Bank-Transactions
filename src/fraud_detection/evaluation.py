"""Metrics and costs suited to rare fraud."""

from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from fraud_detection.config import Costs


def ranking_metrics(y: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    """Measure how well scores put fraud above genuine payments."""
    return {
        "average_precision": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
    }


def expected_loss(probability: np.ndarray, amount: np.ndarray, costs: Costs) -> np.ndarray:
    return probability * (amount + costs.fixed_fraud_loss)


def alert_metrics(
    y: np.ndarray, alert: np.ndarray, amount: np.ndarray, costs: Costs
) -> dict[str, float]:
    """Count alerts and price them, assuming that a review always stops the fraud."""
    y, alert = y.astype(bool), alert.astype(bool)
    loss = amount + costs.fixed_fraud_loss
    caught = y & alert
    without_checks = float(loss[y].sum())
    with_checks = float(loss[y & ~alert].sum() + alert.sum() * costs.review_cost)
    return {
        "payments": int(len(y)),
        "fraud": int(y.sum()),
        "alerts": int(alert.sum()),
        "caught": int(caught.sum()),
        "precision": float(caught.sum() / alert.sum()) if alert.any() else 0.0,
        "recall": float(caught.sum() / y.sum()) if y.any() else 0.0,
        "loss_without_checks": without_checks,
        "total_cost": with_checks,
        "saving": without_checks - with_checks,
    }


def bootstrap_interval(
    y: np.ndarray, probability: np.ndarray, samples: int, seed: int
) -> tuple[float, float]:
    """95% interval for average precision, resampling payments."""
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(samples):
        rows = rng.integers(0, len(y), len(y))
        if y[rows].any():
            scores.append(average_precision_score(y[rows], probability[rows]))
    low, high = np.percentile(scores, [2.5, 97.5])
    return float(low), float(high)


def calibration_table(y: np.ndarray, probability: np.ndarray, bins: int = 5) -> list[dict]:
    """Compare predicted and actual fraud rates in groups of rising risk."""
    order = np.argsort(probability, kind="stable")
    return [
        {
            "payments": int(len(part)),
            "predicted": float(probability[part].mean()),
            "actual": float(y[part].mean()),
        }
        for part in np.array_split(order, bins)
    ]


def summary(y: np.ndarray, probability: np.ndarray, samples: int, seed: int) -> dict[str, Any]:
    low, high = bootstrap_interval(y, probability, samples, seed)
    return {
        **ranking_metrics(y, probability),
        "average_precision_95": [low, high],
        "fraud_rate": float(y.mean()),
        "brier": float(brier_score_loss(y, probability)),
        "brier_constant": float(y.mean() * (1 - y.mean())),
        "predicted_fraud_rate": float(probability.mean()),
    }
