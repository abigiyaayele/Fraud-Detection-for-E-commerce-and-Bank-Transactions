import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraud_detection import evaluation
from fraud_detection import features as ft
from fraud_detection.data import DataError, load_bank
from fraud_detection.models import FraudModel, candidates
from fraud_detection.training import split_by_time


def test_costs_match_a_hand_calculation(settings) -> None:
    costs = settings.costs.model_copy(update={"review_cost": 5, "fixed_fraud_loss": 15})
    y = np.array([1, 1, 0, 0])
    amount = np.array([85.0, 35.0, 10.0, 10.0])
    result = evaluation.alert_metrics(y, np.array([1, 0, 1, 0]), amount, costs)
    assert (result["precision"], result["recall"]) == (0.5, 0.5)
    assert result["loss_without_checks"] == 150
    assert result["total_cost"] == 60  # one missed fraud of 50, two reviews of 5
    assert result["saving"] == 90


def test_no_alerts_is_not_an_error(settings) -> None:
    y, nothing = np.array([0, 1]), np.zeros(2)
    result = evaluation.alert_metrics(y, nothing, np.ones(2), settings.costs)
    assert result["precision"] == result["recall"] == result["saving"] == 0


def test_time_split_keeps_order_and_needs_both_classes() -> None:
    time = pd.Series(range(9))
    frame = pd.DataFrame({"time": time, "is_fraud": [0, 1, 0] * 3})
    parts = split_by_time(frame, time >= 3, time >= 6)
    assert [len(p) for p in parts.values()] == [3, 3, 3]
    assert parts["train"]["time"].max() < parts["validation"]["time"].min()
    assert parts["validation"]["time"].max() < parts["test"]["time"].min()
    with pytest.raises(DataError, match="test period"):
        split_by_time(frame.assign(is_fraud=[0, 1, 0, 0, 1, 0, 0, 0, 0]), time >= 3, time >= 6)


@pytest.fixture(scope="module")
def payments(data_dir: Path) -> pd.DataFrame:
    return ft.bank_features(load_bank(data_dir / "creditcard.csv"))


@pytest.mark.parametrize("name", ["Logistic regression", "Random forest", "LightGBM (weighted)"])
def test_calibration_and_explanations(payments: pd.DataFrame, name: str) -> None:
    train, later = payments.iloc[:2500], payments.iloc[2500:]
    pipeline = candidates(ft.BANK_NUMERIC, [], seed=0)[name]
    model = FraudModel(name, pipeline, ft.BANK_NUMERIC).fit(train, train["is_fraud"])
    model.calibrate(later, later["is_fraud"])
    probability = model.predict(later)
    assert ((probability >= 0) & (probability <= 1)).all()
    assert probability.mean() == pytest.approx(later["is_fraud"].mean(), abs=0.005)
    effect = model.contributions(later)
    assert effect.abs().mean().idxmax() == "V14"  # the only informative column
    fraud = later["is_fraud"] == 1
    assert effect.loc[fraud, "V14"].mean() > effect.loc[~fraud, "V14"].mean()


def test_training_writes_consistent_results(trained: Path) -> None:
    results = json.loads((trained / "reports" / "results.json").read_text())
    shop, bank = results["ecommerce"], results["bank"]
    assert shop["rules"][-1]["fraud"] >= 60  # the scripted attack is blocked
    assert sum(p["payments"] for p in shop["periods"]) + shop["rules"][-1]["blocked"] == 4060
    for result in (shop, bank):
        assert len(result["models"]) == 6
        assert result["chosen"] == result["models"][0]["model"]
        scores = result["test"]["scores"]
        assert scores["average_precision"] > 2 * scores["fraud_rate"]
        savings = [row["alerts"] for row in result["test"]["by_review_cost"]]
        assert savings == sorted(savings, reverse=True)  # dearer reviews, fewer alerts
    report = (trained / "reports" / "results.md").read_text()
    assert "nan" not in report.lower().split()
    assert len(list((trained / "reports" / "figures").glob("*.png"))) == 3


def test_saved_model_gives_the_same_scores(trained: Path, payments: pd.DataFrame) -> None:
    path = trained / "models" / "bank.joblib"
    first, second = joblib.load(path), joblib.load(path)
    np.testing.assert_array_equal(first.predict(payments), second.predict(payments))
