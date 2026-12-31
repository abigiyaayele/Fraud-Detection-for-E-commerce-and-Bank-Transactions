"""Features and rules that use only what is known when a payment is made."""

import numpy as np
import pandas as pd

from fraud_detection.config import Rules

DAY = pd.Timedelta(days=1)

HISTORY_FEATURES = ["device_earlier_purchases", "days_since_device_seen", "ip_earlier_purchases"]
ECOMMERCE_NUMERIC = [
    "hours_since_signup", "purchase_value", "purchase_hour", "purchase_weekday",
    *HISTORY_FEATURES,
]  # fmt: skip
ECOMMERCE_CATEGORICAL = ["source", "browser"]
BANK_NUMERIC = [*[f"V{i}" for i in range(1, 29)], "log_amount"]


def _earlier(keys: pd.Series, times: pd.Series) -> pd.DataFrame:
    """For each row, describe strictly earlier rows that have the same key.

    Rows with the same timestamp do not count: neither was known when the other happened.
    """
    # One unit for every timestamp, whatever resolution pandas chose when parsing.
    stamps = times.to_numpy().astype("datetime64[ns]").astype("int64")
    count = np.zeros(len(keys), dtype="int64")
    last_day = np.zeros(len(keys), dtype="int64")
    days_since = np.full(len(keys), np.nan)
    repeated = np.flatnonzero(keys.duplicated(keep=False).to_numpy())
    for positions in pd.Series(repeated).groupby(keys.to_numpy()[repeated]):
        rows = positions[1].to_numpy()
        rows = rows[np.argsort(stamps[rows], kind="stable")]
        t = stamps[rows]
        before = np.searchsorted(t, t, side="left")
        count[rows] = before
        last_day[rows] = before - np.searchsorted(t, t - DAY.value, side="left")
        seen = before > 0
        days_since[rows[seen]] = (t[seen] - t[before[seen] - 1]) / DAY.value
    return pd.DataFrame(
        {"count": count, "last_24h": last_day, "days_since": days_since}, index=keys.index
    )


def add_history(purchases: pd.DataFrame) -> pd.DataFrame:
    """Add what earlier purchases say about this device and IP address."""
    device = _earlier(purchases["device_id"], purchases["purchase_time"])
    ip = _earlier(purchases["ip_address"], purchases["purchase_time"])
    return purchases.assign(
        device_earlier_purchases=device["count"],
        device_purchases_24h=device["last_24h"],
        days_since_device_seen=device["days_since"],
        ip_earlier_purchases=ip["count"],
    )


def ecommerce_features(purchases: pd.DataFrame) -> pd.DataFrame:
    """Turn purchases that already have history columns into model features."""
    time = purchases["purchase_time"]
    age = (time - purchases["signup_time"]).dt.total_seconds()
    return purchases.assign(
        seconds_since_signup=age,
        hours_since_signup=age / 3600,
        purchase_hour=time.dt.hour,
        purchase_weekday=time.dt.day_of_week,
    )


def bank_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Compress the very uneven amounts. V1 to V28 are used as supplied."""
    return payments.assign(log_amount=np.log1p(payments["Amount"]))


def rule_hits(features: pd.DataFrame, rules: Rules) -> pd.DataFrame:
    """Say which hard rule each purchase breaks."""
    return pd.DataFrame(
        {
            "bought_too_soon_after_signup": features["seconds_since_signup"]
            < rules.min_seconds_since_signup,
            "device_used_too_often": features["device_purchases_24h"]
            >= rules.max_device_purchases_24h,
        }
    )
