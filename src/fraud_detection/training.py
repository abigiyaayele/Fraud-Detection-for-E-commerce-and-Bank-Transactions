"""Compare models on later payments, test the chosen one once and save it."""

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from fraud_detection import data, evaluation
from fraud_detection import features as ft
from fraud_detection.config import Settings
from fraud_detection.models import FraudModel, candidates, tune_lightgbm
from fraud_detection.store import HistoryStore

logger = logging.getLogger(__name__)

Parts = dict[str, pd.DataFrame]


def split_by_time(frame: pd.DataFrame, validation: pd.Series, test: pd.Series) -> Parts:
    """Split rows using masks that say which are at or after each boundary."""
    parts = {
        "train": frame[~validation],
        "validation": frame[validation & ~test],
        "test": frame[test],
    }
    for name, part in parts.items():
        if part["is_fraud"].nunique() < 2:
            raise data.DataError(f"The {name} period needs both fraud and genuine payments")
    return parts


def compare_models(
    parts: Parts, numeric: list[str], categorical: list[str], settings: Settings
) -> tuple[FraudModel, list[dict[str, Any]]]:
    """Fit every candidate on the training period and rank them on the validation period."""
    columns = numeric + categorical
    train, validation = parts["train"], parts["validation"]
    seed = settings.training.seed
    models: dict[str, FraudModel] = {}
    rows: list[dict[str, Any]] = []
    for name, pipeline in candidates(numeric, categorical, seed).items():
        chosen: dict[str, Any] = {}
        if name.startswith("LightGBM"):
            chosen = tune_lightgbm(
                pipeline, train[columns], train["is_fraud"], settings.training.tuning_folds, seed
            )
            pipeline.set_params(**chosen)
        model = FraudModel(name, pipeline, columns).fit(train, train["is_fraud"])
        model.calibrate(validation, validation["is_fraud"])
        metrics = evaluation.ranking_metrics(
            validation["is_fraud"].to_numpy(), model.predict(validation)
        )
        logger.info("%s: average precision %.3f", name, metrics["average_precision"])
        models[name] = model
        rows.append({"model": name, **metrics, "settings": chosen})
    rows.sort(key=lambda row: row["average_precision"], reverse=True)
    return models[rows[0]["model"]], rows


def final_test(
    model: FraudModel, test: pd.DataFrame, amount_column: str, settings: Settings
) -> dict[str, Any]:
    """Score the test period once with the chosen model."""
    y = test["is_fraud"].to_numpy()
    amount = test[amount_column].to_numpy(dtype=float)
    probability = model.predict(test)
    training, costs = settings.training, settings.costs
    by_cost = []
    for review_cost in costs.review_cost_grid:
        scenario = costs.model_copy(update={"review_cost": review_cost})
        alert = evaluation.expected_loss(probability, amount, scenario) > review_cost
        everything = np.ones(len(y), dtype=bool)
        by_cost.append(
            {
                "review_cost": review_cost,
                **evaluation.alert_metrics(y, alert, amount, scenario),
                "saving_if_all_reviewed": evaluation.alert_metrics(y, everything, amount, scenario)[
                    "saving"
                ],
            }
        )
    alert = evaluation.expected_loss(probability, amount, costs) > costs.review_cost
    sample = test.sample(min(len(test), 2000), random_state=training.seed)  # SHAP is slow
    importance = model.contributions(sample).abs().mean().sort_values(ascending=False)
    return {
        "scores": evaluation.summary(y, probability, training.bootstrap_samples, training.seed),
        "alerts": evaluation.alert_metrics(y, alert, amount, costs),
        "by_review_cost": by_cost,
        "calibration": evaluation.calibration_table(y, probability),
        "importance": importance.head(10).to_dict(),
    }


def _rule_results(features: pd.DataFrame, hits: pd.DataFrame) -> list[dict[str, Any]]:
    results = []
    for name, hit in [*hits.items(), ("either_rule", hits.any(axis=1))]:
        caught = features.loc[hit]
        results.append(
            {
                "rule": name,
                "blocked": int(hit.sum()),
                "fraud": int(caught["is_fraud"].sum()),
                "blocked_since_february": int((caught["purchase_time"] >= "2015-02-01").sum()),
            }
        )
    return results


def reproduce_first_version(features: pd.DataFrame, settings: Settings) -> list[dict[str, Any]]:
    """Show what random splitting hid: the same model tested in two ways."""
    columns = ["seconds_since_signup", "purchase_value", "purchase_hour", "purchase_weekday"]
    random_train, random_test = train_test_split(
        features, test_size=0.2, random_state=settings.training.seed
    )
    later = features["purchase_time"] >= settings.ecommerce.test_start
    before = features["purchase_time"] < settings.ecommerce.validation_start
    rows = []
    for name, train, test in (
        ("Random rows (first version)", random_train, random_test),
        ("Later purchases", features[before], features[later]),
    ):
        model = LGBMClassifier(random_state=settings.training.seed, verbose=-1)
        model.fit(train[columns], train["is_fraud"])
        alert = np.asarray(model.predict_proba(test[columns]))[:, 1] >= 0.5
        too_soon = test["seconds_since_signup"] < settings.rules.min_seconds_since_signup
        rows.append(
            {
                "test": name,
                "precision": float(precision_score(test["is_fraud"], alert, zero_division=0)),
                "recall": float(recall_score(test["is_fraud"], alert)),
                "alerts": int(alert.sum()),
                "alerts_explained_by_signup_rule": int((alert & too_soon).sum()),
            }
        )
    return rows


def compare_feature_groups(parts: Parts, settings: Settings) -> list[dict[str, Any]]:
    """Measure on the validation period what each group of features adds."""
    basic = [c for c in ft.ECOMMERCE_NUMERIC if c not in ft.HISTORY_FEATURES]
    numeric, categorical = ft.ECOMMERCE_NUMERIC, ft.ECOMMERCE_CATEGORICAL
    groups: dict[str, tuple[list[str], list[str]]] = {
        "Purchase details only": (basic, categorical),
        "+ device and IP history (used)": (numeric, categorical),
        "+ country from IP address": (numeric, [*categorical, "country"]),
        "+ age and sex": ([*numeric, "age"], [*categorical, "sex"]),
    }
    train, validation = parts["train"], parts["validation"]
    rows: list[dict[str, Any]] = []
    for name, (numbers, categories) in groups.items():
        pipeline = candidates(numbers, categories, settings.training.seed)["Logistic regression"]
        pipeline.fit(train[numbers + categories], train["is_fraud"])
        score = pipeline.predict_proba(validation[numbers + categories])[:, 1]
        metrics = evaluation.ranking_metrics(validation["is_fraud"].to_numpy(), score)
        rows.append({"features": name, **metrics})
    return rows


def group_check(model: FraudModel, test: pd.DataFrame, settings: Settings) -> list[dict[str, Any]]:
    """Compare alerts across sex and age groups. Neither is used by the model."""
    amount = test["purchase_value"].to_numpy(dtype=float)
    costs = settings.costs
    alert = evaluation.expected_loss(model.predict(test), amount, costs) > costs.review_cost
    age_band = pd.cut(test["age"], [17, 29, 44, 120], labels=["18-29", "30-44", "45+"])
    rows = []
    for column in (test["sex"], age_band.astype(str)):
        for group in sorted(column.unique()):
            inside = (column == group).to_numpy()
            y = test["is_fraud"].to_numpy()[inside].astype(bool)
            flagged = alert[inside]
            rows.append(
                {
                    "group": group,
                    "payments": int(inside.sum()),
                    "fraud_rate": float(y.mean()),
                    "alert_rate": float(flagged.mean()),
                    "genuine_customers_flagged": float(flagged[~y].mean()),
                    "fraud_caught": float(flagged[y].mean()) if y.any() else None,
                }
            )
    return rows


def train_ecommerce(
    folder: Path, model_dir: Path, settings: Settings
) -> tuple[dict[str, Any], Parts, FraudModel]:
    purchases = data.load_ecommerce(folder / "Fraud_Data.csv")
    purchases = data.add_country(purchases, folder / "IpAddress_to_Country.csv")
    features = ft.ecommerce_features(ft.add_history(purchases))
    hits = ft.rule_hits(features, settings.rules)

    # Purchases the rules already block never reach the model, so it does not learn from them.
    remaining = features[~hits.any(axis=1)]
    time = remaining["purchase_time"]
    parts = split_by_time(
        remaining,
        time >= settings.ecommerce.validation_start,
        time >= settings.ecommerce.test_start,
    )
    model, comparison = compare_models(
        parts, ft.ECOMMERCE_NUMERIC, ft.ECOMMERCE_CATEGORICAL, settings
    )
    test = parts["test"]
    seen_before = {
        name: (part["device_earlier_purchases"] > 0).to_numpy() for name, part in parts.items()
    }
    result = {
        "months": [
            {"month": str(month), "purchases": int(len(g)), "fraud": int(g["is_fraud"].sum()),
             "fraud_blocked_by_rules": int(
                 (hits.loc[g.index].any(axis=1) & (g["is_fraud"] == 1)).sum())}
            for month, g in features.groupby(features["purchase_time"].dt.to_period("M"))
        ],
        "rules": _rule_results(features, hits),
        "first_version": reproduce_first_version(features, settings),
        "models": comparison,
        "feature_groups": compare_feature_groups(parts, settings),
        "device_seen_before": {
            "validation_average_precision": float(
                average_precision_score(parts["validation"]["is_fraud"], seen_before["validation"])
            ),
            "test_average_precision": float(
                average_precision_score(test["is_fraud"], seen_before["test"])
            ),
            "test_alerts": evaluation.alert_metrics(
                test["is_fraud"].to_numpy(), seen_before["test"],
                test["purchase_value"].to_numpy(dtype=float), settings.costs,
            ),
        },
        "chosen": model.name,
        "test": final_test(model, test, "purchase_value", settings),
        "groups": group_check(model, test, settings),
        "periods": _periods(parts, "purchase_time"),
    }  # fmt: skip
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "ecommerce.joblib")
    history = model_dir / "history.sqlite"
    history.unlink(missing_ok=True)
    HistoryStore(history).add_many(purchases)
    return result, parts, model


def train_bank(
    folder: Path, model_dir: Path, settings: Settings
) -> tuple[dict[str, Any], Parts, FraudModel]:
    payments = ft.bank_features(data.load_bank(folder / "creditcard.csv"))
    # Boundaries are times, so payments made in the same second stay together.
    time = payments["Time"]
    parts = split_by_time(
        payments,
        time >= time.iloc[int(len(time) * settings.bank.validation_start)],
        time >= time.iloc[int(len(time) * settings.bank.test_start)],
    )
    model, comparison = compare_models(parts, ft.BANK_NUMERIC, [], settings)
    result = {
        "models": comparison,
        "chosen": model.name,
        "test": final_test(model, parts["test"], "Amount", settings),
        "periods": _periods(parts, "Time"),
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "bank.joblib")
    return result, parts, model


def _periods(parts: Parts, column: str) -> list[dict[str, Any]]:
    return [
        {
            "period": name,
            "from": str(part[column].min()),
            "to": str(part[column].max()),
            "payments": int(len(part)),
            "fraud": int(part["is_fraud"].sum()),
        }
        for name, part in parts.items()
    ]


def _rounded(value: Any) -> Any:
    """Drop the last digits, which change between runs, so that reports can be compared."""
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_rounded(item) for item in value]
    return float(f"{value:.8g}") if isinstance(value, float) else value


def save_json(result: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_rounded(result), indent=2) + "\n")
