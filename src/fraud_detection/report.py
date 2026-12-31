"""Write the results report and draw its charts."""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from fraud_detection.config import Settings
from fraud_detection.models import FraudModel

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e1e0d9"
TITLES = {"ecommerce": "E-commerce purchases", "bank": "Bank card payments"}
STYLE: dict[Any, Any] = {
    "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff", "savefig.facecolor": "#ffffff",
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.axisbelow": True, "grid.color": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
    "font.size": 10, "legend.frameon": False,
}  # fmt: skip


def _table(rows: list[dict[str, Any]], columns: dict[str, tuple[str, str]]) -> str:
    """Build a Markdown table from {key: (heading, format)}."""
    head = "| " + " | ".join(title for title, _ in columns.values()) + " |"
    rule = "| " + " | ".join("---" if not f else "---:" for _, f in columns.values()) + " |"
    body = [
        "| " + " | ".join(format(row[key], f) for key, (_, f) in columns.items()) + " |"
        for row in rows
    ]
    return "\n".join([head, rule, *body])


PERIODS = {
    "period": ("Period", ""), "from": ("From", ""), "to": ("To", ""),
    "payments": ("Payments", ",d"), "fraud": ("Fraud", ",d"),
}  # fmt: skip
MODELS = {
    "model": ("Model", ""), "average_precision": ("Average precision", ".3f"),
    "roc_auc": ("ROC AUC", ".3f"),
}  # fmt: skip
FEATURES = {"features": ("Features", ""), **{k: v for k, v in MODELS.items() if k != "model"}}
COSTS = {
    "review_cost": ("Cost of one review", "g"), "alerts": ("Alerts", ",d"),
    "precision": ("Alerts that are fraud", ".1%"), "recall": ("Fraud caught", ".1%"),
    "saving": ("Net saving", ",.0f"),
    "saving_if_all_reviewed": ("If everything is reviewed", ",.0f"),
}  # fmt: skip


def _test_section(result: dict[str, Any], settings: Settings) -> str:
    scores, alerts = result["test"]["scores"], result["test"]["alerts"]
    low, high = scores["average_precision_95"]
    calibration = _table(
        result["test"]["calibration"],
        {"payments": ("Payments", ",d"), "predicted": ("Predicted fraud rate", ".3%"),
         "actual": ("Actual fraud rate", ".3%")},
    )  # fmt: skip
    return f"""### Final test: {result["chosen"]}

- Average precision: **{scores["average_precision"]:.3f}** (95% range {low:.3f} to {high:.3f}). \
Random guessing would score {scores["fraud_rate"]:.4f}.
- ROC AUC: {scores["roc_auc"]:.3f}.
- With a review cost of {settings.costs.review_cost:g}: {alerts["alerts"]:,} alerts out of \
{alerts["payments"]:,} payments. {alerts["precision"]:.1%} of alerts are fraud, and they catch \
{alerts["caught"]:,} of {alerts["fraud"]:,} frauds ({alerts["recall"]:.1%}).

The alert rule is: review when probability x (amount + {settings.costs.fixed_fraud_loss:g}) is \
more than the cost of a review. These costs are assumptions, so the table shows other values.

{_table(result["test"]["by_review_cost"], COSTS)}

Payments sorted by risk into five equal groups, to check that probabilities can be trusted:

{calibration}
"""


def write_report(results: dict[str, Any], settings: Settings, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    shop, bank = results["ecommerce"], results["bank"]
    rule = shop["device_seen_before"]
    rule_alerts, model_alerts = rule["test_alerts"], shop["test"]["alerts"]
    text = f"""# Results

Created by `make train`. Do not edit by hand.

## E-commerce purchases

{_table(shop["periods"], PERIODS)}

Purchases blocked by the hard rules are left out of these periods.

### Hard rules

{
        _table(
            shop["rules"],
            {
                "rule": ("Rule", ""),
                "blocked": ("Blocked", ",d"),
                "fraud": ("Of which fraud", ",d"),
                "blocked_since_february": ("Blocked after January", ",d"),
            },
        )
    }

### Why the first version looked better than it was

The same model, using purchase details only, tested in two ways:

{
        _table(
            shop["first_version"],
            {
                "test": ("Test rows", ""),
                "precision": ("Precision", ".1%"),
                "recall": ("Recall", ".1%"),
                "alerts": ("Alerts", ",d"),
                "alerts_explained_by_signup_rule": ("Alerts the signup rule also makes", ",d"),
            },
        )
    }

### Models on the validation period

{_table(shop["models"], MODELS)}

### What each group of features adds (logistic regression, validation period)

{_table(shop["feature_groups"], FEATURES)}

{_test_section(shop, settings)}
### Compared with one simple rule

Reviewing every purchase from a device that was used before:

- catches {rule_alerts["caught"]:,} frauds with {rule_alerts["alerts"]:,} alerts, saving \
{rule_alerts["saving"]:,.0f}
- the model catches {model_alerts["caught"]:,} with {model_alerts["alerts"]:,} alerts, saving \
{model_alerts["saving"]:,.0f}

### Alerts by sex and age

Neither is used by the model.

{
        _table(
            shop["groups"],
            {
                "group": ("Group", ""),
                "payments": ("Purchases", ",d"),
                "fraud_rate": ("Fraud rate", ".1%"),
                "alert_rate": ("Alert rate", ".1%"),
                "genuine_customers_flagged": ("Genuine customers flagged", ".1%"),
                "fraud_caught": ("Fraud caught", ".1%"),
            },
        )
    }

## Bank card payments

Times are seconds since the first payment.

{_table(bank["periods"], PERIODS)}

### Models on the validation period

{_table(bank["models"], MODELS)}

{_test_section(bank, settings)}"""
    (folder / "results.md").write_text(text)


def draw_figures(
    results: dict[str, Any], tested: dict[str, tuple[FraudModel, pd.DataFrame]], folder: Path
) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        _fraud_by_month(results["ecommerce"]["months"], folder / "fraud_by_month.png")
        _precision_recall(results, tested, folder / "precision_recall.png")
        _importance(results, folder / "importance.png")


def _save(figure: Any, path: Path) -> None:
    figure.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(figure)


def _fraud_by_month(months: list[dict[str, Any]], path: Path) -> None:
    labels = pd.PeriodIndex([m["month"] for m in months], freq="M").strftime("%b")
    attack = np.array([m["fraud_blocked_by_rules"] for m in months])
    other = np.array([m["fraud"] for m in months]) - attack
    figure, axes = plt.subplots(figsize=(8, 3.8))
    axes.grid(axis="y")
    axes.bar(list(labels), other, 0.6, color=BLUE, edgecolor="#ffffff", label="Other fraud")
    axes.bar(list(labels), attack, 0.6, bottom=other, color=ORANGE, edgecolor="#ffffff",
             label="Blocked by the hard rules")  # fmt: skip
    axes.set(title="Fraudulent e-commerce purchases by month, 2015", ylabel="Purchases")
    axes.legend()
    _save(figure, path)


def _precision_recall(
    results: dict[str, Any], tested: dict[str, tuple[FraudModel, pd.DataFrame]], path: Path
) -> None:
    figure, panels = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for axes, (name, (model, test)) in zip(panels, tested.items(), strict=True):
        precision, recall, _ = precision_recall_curve(test["is_fraud"], model.predict(test))
        alerts = results[name]["test"]["alerts"]
        axes.grid()
        axes.step(recall, precision, where="post", color=BLUE, linewidth=2)
        axes.plot(alerts["recall"], alerts["precision"], "o", color=ORANGE, markersize=9)
        axes.annotate("Chosen alert level", (alerts["recall"], alerts["precision"]),
                      xytext=(8, 10), textcoords="offset points", color=INK)  # fmt: skip
        axes.set(title=TITLES[name], xlabel="Share of fraud caught", xlim=(0, 1.02), ylim=(0, 1.05))
    panels[0].set_ylabel("Share of alerts that are fraud")
    _save(figure, path)


def _importance(results: dict[str, Any], path: Path) -> None:
    figure, panels = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for axes, name in zip(panels, TITLES, strict=True):
        values = pd.Series(results[name]["test"]["importance"]).head(8)[::-1]
        axes.grid(axis="x")
        axes.barh(values.index.str.replace("_", " "), values, 0.6, color=BLUE)
        axes.set(title=TITLES[name], xlabel="Average effect on the score")
    _save(figure, path)
