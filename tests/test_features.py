from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection import data
from fraud_detection import features as ft
from fraud_detection.store import HistoryStore, to_epoch


def purchases(times: list[str], devices: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "user_id": range(1, len(times) + 1),
            "purchase_time": pd.to_datetime(times, format="ISO8601"),
            "signup_time": pd.to_datetime(times, format="ISO8601") - pd.Timedelta(days=3),
            "device_id": devices,
            "ip_address": range(len(times)),
        }
    )


def test_history_counts_only_strictly_earlier_purchases() -> None:
    frame = purchases(
        ["2015-03-01", "2015-03-01", "2015-03-01 12:00", "2015-03-05", "2015-03-02"],
        ["A", "A", "A", "A", "B"],
    )
    result = ft.add_history(frame)
    assert result["device_earlier_purchases"].tolist() == [0, 0, 2, 3, 0]
    assert result["device_purchases_24h"].tolist() == [0, 0, 2, 0, 0]
    assert result["days_since_device_seen"].tolist()[2:4] == [0.5, 3.5]
    assert result["days_since_device_seen"].isna().tolist() == [True, True, False, False, True]


def test_later_purchases_never_change_earlier_features(data_dir: Path) -> None:
    full = data.load_ecommerce(data_dir / "Fraud_Data.csv")
    cut = full["purchase_time"] < "2015-06-01"
    columns = [*ft.HISTORY_FEATURES, "device_purchases_24h"]
    pd.testing.assert_frame_equal(
        ft.add_history(full).loc[cut, columns], ft.add_history(full[cut])[columns]
    )


def test_api_history_matches_training_history(data_dir: Path, tmp_path: Path) -> None:
    frame = data.load_ecommerce(data_dir / "Fraud_Data.csv").head(600)
    expected = ft.add_history(frame)
    store = HistoryStore(tmp_path / "history.sqlite")
    rows = []
    for row, at in zip(frame.itertuples(), to_epoch(frame["purchase_time"]), strict=True):
        key = (str(row.user_id), row.device_id, row.ip_address, int(at))
        rows.append(store.lookup(*key))
        store.add(*key)
    online = pd.DataFrame(rows, index=expected.index)
    assert online["device_earlier_purchases"].max() > 2
    pd.testing.assert_frame_equal(online, expected[online.columns], check_dtype=False)


def test_bulk_and_single_history_agree(data_dir: Path, tmp_path: Path) -> None:
    frame = data.load_ecommerce(data_dir / "Fraud_Data.csv").head(300)
    store = HistoryStore(tmp_path / "history.sqlite")
    store.add_many(frame)
    store.add_many(frame)
    assert len(store) == 300
    last = frame.iloc[-1]
    at = int(to_epoch(frame["purchase_time"]).iloc[-1])
    found = store.lookup(f"user-{last.user_id}", last.device_id, int(last.ip_address), at)
    count = ft.add_history(frame).iloc[-1]["device_earlier_purchases"]
    assert found["device_earlier_purchases"] == count


def test_rules_at_their_limits(settings) -> None:
    features = pd.DataFrame(
        {"seconds_since_signup": [59, 60, 1e6, 1e6], "device_purchases_24h": [0, 0, 2, 3]}
    )
    hits = ft.rule_hits(features, settings.rules)
    assert hits.any(axis=1).tolist() == [True, False, False, True]


def test_bank_amount_of_zero_is_finite() -> None:
    result = ft.bank_features(pd.DataFrame({"Amount": [0.0, 99.0]}))
    assert np.allclose(result["log_amount"], [0, np.log(100)])
