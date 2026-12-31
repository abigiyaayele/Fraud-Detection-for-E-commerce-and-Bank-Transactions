"""Download the public datasets, check them and load them."""

import hashlib
import logging
import shutil
import urllib.request
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_GITHUB = "https://raw.githubusercontent.com"
_MIRRORS = [
    f"{_GITHUB}/Mounaki/Identifying-Fraudulent-Activities/d84674e8967f099a7fced1542a8aac59e151e28a",
    f"{_GITHUB}/rzhou1/FraudDetection/35896fee6586cd4c74ed0fc53be85ad1cef9ba37",
]


class Source(NamedTuple):
    urls: list[str]
    sha256: str


SOURCES = {
    "Fraud_Data.csv": Source(
        [f"{m}/Fraud_Data.csv" for m in _MIRRORS],
        "467b1144f3fe03f094816f04aee70434c51389c1ef1999b9d1927bb6bce72c74",
    ),
    "IpAddress_to_Country.csv": Source(
        [f"{m}/IpAddress_to_Country.csv" for m in _MIRRORS],
        "720d44848a2b965d17cf4d69e597fb5dbdcef65b78249a29a2f644a9a260594d",
    ),
    "creditcard.csv": Source(
        ["https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"],
        "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89",
    ),
}

ECOMMERCE_COLUMNS = [
    "user_id", "signup_time", "purchase_time", "purchase_value", "device_id",
    "source", "browser", "sex", "age", "ip_address", "class",
]  # fmt: skip
BANK_COLUMNS = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]


class DataError(ValueError):
    """The data does not have the expected content."""


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(folder: Path, sources: dict[str, Source] | None = None) -> None:
    """Fetch every file that is missing, trying each copy in turn."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, source in (SOURCES if sources is None else sources).items():
        target = folder / name
        if target.exists():
            if file_sha256(target) != source.sha256:
                raise DataError(f"{target} is not the expected file. Delete it and try again.")
            logger.info("%s is already here", name)
            continue
        partial = target.with_suffix(".part")
        for url in source.urls:
            try:
                logger.info("Downloading %s", url)
                with urllib.request.urlopen(url, timeout=60) as response, partial.open("wb") as out:
                    shutil.copyfileobj(response, out)
            except OSError as error:
                logger.warning("Could not download %s: %s", url, error)
                continue
            if file_sha256(partial) == source.sha256:
                partial.replace(target)
                break
            logger.warning("%s has unexpected content", url)
        partial.unlink(missing_ok=True)
        if not target.exists():
            raise DataError(f"No copy of {name} could be used. See data/README.md.")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DataError(message)


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"{path} is missing. Run `make data` first.")
    data = pd.read_csv(path)
    missing = [c for c in columns if c not in data.columns]
    _require(not missing, f"{path.name} lacks columns: {missing}")
    data = data[columns]
    empty = data.columns[data.isna().any()].tolist()
    _require(not empty, f"{path.name} has missing values in: {empty}")
    return data


def load_ecommerce(path: Path) -> pd.DataFrame:
    """Load purchases in time order, with the label in `is_fraud`."""
    data = _read(path, ECOMMERCE_COLUMNS).rename(columns={"class": "is_fraud"})
    for column in ("signup_time", "purchase_time"):
        data[column] = pd.to_datetime(data[column], format="%Y-%m-%d %H:%M:%S")
    _require(data["user_id"].is_unique, "user_id is repeated")
    _require(data["is_fraud"].isin([0, 1]).all(), "class must be 0 or 1")
    _require((data["purchase_value"] > 0).all(), "purchase_value must be positive")
    _require(data["age"].between(18, 120).all(), "age is outside 18 to 120")
    _require(data["ip_address"].between(0, 2**32).all(), "ip_address is not an IPv4 number")
    _require((data["purchase_time"] >= data["signup_time"]).all(), "purchase before signup")
    data["ip_address"] = data["ip_address"].astype("int64")
    return data.sort_values(["purchase_time", "user_id"], ignore_index=True)


def load_bank(path: Path) -> pd.DataFrame:
    """Load card payments in time order, without exact duplicate rows."""
    data = _read(path, BANK_COLUMNS).rename(columns={"Class": "is_fraud"})
    _require(data["is_fraud"].isin([0, 1]).all(), "Class must be 0 or 1")
    _require((data["Amount"] >= 0).all(), "Amount must not be negative")
    unique = data.drop_duplicates()
    logger.info("Removed %d duplicate card payments", len(data) - len(unique))
    return unique.sort_values("Time", kind="stable", ignore_index=True)


def add_country(purchases: pd.DataFrame, path: Path) -> pd.DataFrame:
    """Look up each IP address in the table of address ranges."""
    ranges = _read(path, ["lower_bound_ip_address", "upper_bound_ip_address", "country"])
    ranges = ranges.sort_values("lower_bound_ip_address")
    lower = ranges["lower_bound_ip_address"].to_numpy()
    upper = ranges["upper_bound_ip_address"].to_numpy()
    _require(bool((lower[1:] > upper[:-1]).all()), "IP address ranges overlap")
    address = purchases["ip_address"].to_numpy()
    position = np.searchsorted(lower, address, side="right") - 1
    found = (position >= 0) & (address <= upper[position])
    country = np.where(found, ranges["country"].to_numpy()[position], "unknown")
    return purchases.assign(country=country)
