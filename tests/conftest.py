"""Small invented datasets with the same traps as the real ones."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fraud_detection import config
from fraud_detection.config import Settings, load_settings

REPOSITORY = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def settings() -> Settings:
    loaded = load_settings(REPOSITORY / "configs" / "settings.yaml")
    quick = loaded.training.model_copy(update={"tuning_folds": 2, "bootstrap_samples": 20})
    return loaded.model_copy(update={"training": quick})


def make_purchases(rows: int = 4000) -> pd.DataFrame:
    """Purchases all year, one scripted attack in January and riskier reused devices."""
    rng = np.random.default_rng(0)
    bought = pd.Timestamp("2015-01-02") + pd.to_timedelta(
        np.sort(rng.integers(0, 330 * 86400, rows)), unit="s"
    )
    reused = rng.random(rows) < 0.2
    device = np.where(reused, rng.integers(0, 40, rows), np.arange(rows) + 1000)
    fraud = rng.random(rows) < np.where(reused, 0.45, 0.03)
    normal = pd.DataFrame(
        {
            "signup_time": bought - pd.to_timedelta(rng.integers(200, 10**7, rows), unit="s"),
            "purchase_time": bought,
            "device_id": [f"D{d}" for d in device],
            "ip_address": rng.integers(2**24, 2**31, rows).astype(float) + 0.5,
            "class": fraud.astype(int),
        }
    )
    start = pd.Timestamp("2015-01-05") + pd.to_timedelta(np.arange(60) * 7, unit="s")
    attack = pd.DataFrame(
        {
            "signup_time": start - pd.Timedelta(seconds=1),
            "purchase_time": start,
            "device_id": "ATTACKER",
            "ip_address": 2.0**25,
            "class": 1,
        }
    )
    data = pd.concat([normal, attack], ignore_index=True)
    size = len(data)
    return data.assign(
        user_id=rng.permutation(size) + 1,
        purchase_value=rng.integers(9, 150, size),
        source=rng.choice(["SEO", "Ads", "Direct"], size),
        browser=rng.choice(["Chrome", "Safari"], size),
        sex=rng.choice(["M", "F"], size),
        age=rng.integers(18, 70, size),
    )


def make_payments(rows: int = 4000) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    fraud = rng.random(rows) < 0.05
    data = pd.DataFrame(rng.normal(size=(rows, 28)), columns=[f"V{i}" for i in range(1, 29)])
    data["V14"] -= 4 * fraud
    data.insert(0, "Time", np.sort(rng.integers(0, 172_800, rows)).astype(float))
    return data.assign(Amount=rng.gamma(1, 60, rows).round(2), Class=fraud.astype(int))


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("project") / "data"
    folder.mkdir()
    make_purchases().to_csv(folder / "Fraud_Data.csv", index=False)
    make_payments().to_csv(folder / "creditcard.csv", index=False)
    pd.DataFrame(
        {
            "lower_bound_ip_address": [2**24, 2**30],
            "upper_bound_ip_address": [2**30 - 1, 2**31 - 2**20],
            "country": ["Ethiopia", "Kenya"],
        }
    ).to_csv(folder / "IpAddress_to_Country.csv", index=False)
    return folder


@pytest.fixture(scope="session")
def trained(data_dir: Path, settings: Settings) -> Path:
    """Run the real `train` command once in a temporary project folder."""
    from fraud_detection import cli

    root = data_dir.parent
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "DATA_DIR", data_dir)
        patch.setattr(config, "MODEL_DIR", root / "models")
        patch.setattr(config, "REPORT_DIR", root / "reports")
        patch.setattr(config, "load_settings", lambda: settings)
        assert cli.main(["train"]) == 0
    return root
