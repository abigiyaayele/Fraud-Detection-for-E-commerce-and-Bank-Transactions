"""Candidate models, calibration and explanations."""

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterSampler, TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LIGHTGBM_GRID = {
    "model__num_leaves": [4, 7, 15, 31],
    "model__learning_rate": [0.02, 0.05],
    "model__n_estimators": [100, 200, 400],
    "model__min_child_samples": [20, 100, 300],
    "model__reg_lambda": [0, 5, 20],
}


def candidates(numeric: list[str], categorical: list[str], seed: int) -> dict[str, Pipeline]:
    """Three model types, each with and without extra weight on fraud."""

    def pipeline(model: Any, scale: bool) -> Pipeline:
        # A missing "days since" means the device is new, so it gets its own indicator.
        steps: list[Any] = [SimpleImputer(strategy="median", add_indicator=True)]
        if scale:
            steps.append(StandardScaler())
        transformers: list[Any] = [("number", make_pipeline(*steps), numeric)]
        if categorical:
            encoder = OneHotEncoder(handle_unknown="ignore", min_frequency=200, sparse_output=False)
            transformers.append(("category", encoder, categorical))
        prepare = ColumnTransformer(transformers, verbose_feature_names_out=False)
        return Pipeline([("prepare", prepare.set_output(transform="pandas")), ("model", model)])

    result = {}
    for suffix, weight in (("", None), (" (weighted)", "balanced")):
        result[f"Logistic regression{suffix}"] = pipeline(
            LogisticRegression(alpha=10, max_iter=2000, class_weight=weight), scale=True
        )
        result[f"Random forest{suffix}"] = pipeline(
            RandomForestClassifier(
                200, min_samples_leaf=10, max_samples=0.5, class_weight=weight,
                n_jobs=-1, random_state=seed,
            ),
            scale=False,
        )  # fmt: skip
        result[f"LightGBM{suffix}"] = pipeline(
            LGBMClassifier(class_weight=weight, random_state=seed, verbose=-1, n_jobs=-1),
            scale=False,
        )
    return result


def tune_lightgbm(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int, seed: int, tries: int = 8
) -> dict[str, Any]:
    """Pick settings on the training period only, always testing on later payments."""
    best_score, best = -np.inf, {}
    for parameters in ParameterSampler(LIGHTGBM_GRID, tries, random_state=seed):
        scores = cross_val_score(
            pipeline.set_params(**parameters), X, y,
            cv=TimeSeriesSplit(folds), scoring="average_precision",
        )  # fmt: skip
        if scores.mean() > best_score:
            best_score, best = scores.mean(), parameters
    return best


@dataclass
class FraudModel:
    """A fitted pipeline whose scores are corrected to behave like probabilities."""

    name: str
    pipeline: Pipeline
    columns: list[str]
    calibrator: LogisticRegression = field(default_factory=lambda: LogisticRegression(alpha=1e-6))
    average_input: np.ndarray | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FraudModel":
        self.pipeline.fit(X[self.columns], y)
        if "n_jobs" in self.pipeline["model"].get_params():
            # One thread is quicker for single payments. It also makes repeated scores identical,
            # because threads add up a forest's trees in varying order.
            self.pipeline.set_params(model__n_jobs=1)
        self.average_input = self.pipeline["prepare"].transform(X[self.columns]).mean().to_numpy()
        return self

    def _log_odds(self, X: pd.DataFrame) -> np.ndarray:
        raw = self.pipeline.predict_proba(X[self.columns])[:, 1].clip(1e-6, 1 - 1e-6)
        return np.log(raw / (1 - raw)).reshape(-1, 1)

    def calibrate(self, X: pd.DataFrame, y: pd.Series) -> "FraudModel":
        self.calibrator.fit(self._log_odds(X), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.calibrator.predict_proba(self._log_odds(X))[:, 1]

    def contributions(self, X: pd.DataFrame) -> pd.DataFrame:
        """How far each feature moves the score, in the model's own units.

        Tree models use SHAP. For logistic regression the exact equivalent is the coefficient
        times the distance from the training average.
        """
        ready = self.pipeline["prepare"].transform(X[self.columns])
        model = self.pipeline["model"]
        if isinstance(model, LogisticRegression):
            values = (ready.to_numpy() - self.average_input) * model.coef_[0]
        else:
            values = shap.TreeExplainer(model)(ready).values
            if values.ndim == 3:  # some model types return one layer per class
                values = values[:, :, 1]
        names = ready.columns.str.replace(
            "missingindicator_days_since_device_seen", "device_seen_before"
        )
        return pd.DataFrame(values, columns=names, index=X.index)
