import hashlib
from pathlib import Path

import pandas as pd
import pytest

from conftest import make_payments, make_purchases
from fraud_detection import cli, config, data


def save(frame: pd.DataFrame, folder: Path) -> Path:
    path = folder / "file.csv"
    frame.to_csv(path, index=False)
    return path


def test_purchases_are_sorted_and_labelled(data_dir: Path) -> None:
    loaded = data.load_ecommerce(data_dir / "Fraud_Data.csv")
    assert loaded["purchase_time"].is_monotonic_increasing
    assert set(loaded["is_fraud"]) == {0, 1}
    assert loaded["ip_address"].dtype == "int64"


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("class", 2, "class must be"),
        ("purchase_value", 0, "must be positive"),
        ("age", 7, "age is outside"),
        ("browser", None, "missing values"),
        ("purchase_time", "2010-01-01 00:00:00", "before signup"),
        ("ip_address", 2**40, "IPv4"),
    ],
)
def test_bad_purchase_is_rejected(tmp_path: Path, column: str, value: object, message: str) -> None:
    frame = make_purchases(20).astype({column: object})
    frame.loc[3, column] = value
    with pytest.raises(data.DataError, match=message):
        data.load_ecommerce(save(frame, tmp_path))


def test_repeated_user_and_missing_column_are_rejected(tmp_path: Path) -> None:
    frame = make_purchases(20)
    with pytest.raises(data.DataError, match="device_id"):
        data.load_ecommerce(save(frame.drop(columns="device_id"), tmp_path))
    with pytest.raises(data.DataError, match="repeated"):
        data.load_ecommerce(save(frame.assign(user_id=1), tmp_path))


def test_exact_duplicate_payments_are_removed(tmp_path: Path) -> None:
    payments = make_payments(50)
    doubled = pd.concat([payments, payments.head(5)])
    assert len(data.load_bank(save(doubled, tmp_path))) == 50


def test_country_lookup_uses_both_ends_of_a_range(tmp_path: Path) -> None:
    ranges = pd.DataFrame(
        {
            "lower_bound_ip_address": [100, 300],
            "upper_bound_ip_address": [199, 399],
            "country": ["A", "B"],
        }
    )
    purchases = pd.DataFrame({"ip_address": [99, 100, 199, 200, 399, 400]})
    found = data.add_country(purchases, save(ranges, tmp_path))
    assert found["country"].tolist() == ["unknown", "A", "A", "unknown", "B", "unknown"]


def test_download_tries_the_next_copy_and_checks_content(tmp_path: Path) -> None:
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.write_bytes(b"right")
    bad.write_bytes(b"tampered")
    digest = hashlib.sha256(b"right").hexdigest()
    urls = [(tmp_path / "absent").as_uri(), bad.as_uri(), good.as_uri()]
    folder = tmp_path / "data"
    data.download(folder, {"file.csv": data.Source(urls, digest)})
    assert (folder / "file.csv").read_bytes() == b"right"

    with pytest.raises(data.DataError, match="No copy"):
        data.download(tmp_path / "other", {"file.csv": data.Source([bad.as_uri()], digest)})
    assert not list((tmp_path / "other").iterdir())

    (folder / "file.csv").write_bytes(b"edited")
    with pytest.raises(data.DataError, match="not the expected file"):
        data.download(folder, {"file.csv": data.Source(urls, digest)})


def test_command_explains_missing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, settings
) -> None:
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    assert cli.main(["train"]) == 1
    assert "make data" in caplog.text
