"""Purchase history kept in SQLite, so the API can compute the same features as training."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

DAY_SECONDS = 86_400

_SCHEMA = """
CREATE TABLE IF NOT EXISTS purchases (
    transaction_id TEXT PRIMARY KEY,
    device_id TEXT NOT NULL,
    ip_address INTEGER NOT NULL,
    purchased_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS by_device ON purchases (device_id, purchased_at);
CREATE INDEX IF NOT EXISTS by_ip ON purchases (ip_address, purchased_at);
"""


def to_epoch(times: pd.Series) -> pd.Series:
    return (times - pd.Timestamp(0)) // pd.Timedelta(seconds=1)


class HistoryStore:
    """Remember who bought from which device and address, and when."""

    def __init__(self, path: Path) -> None:
        self.path = path
        with self._connect() as db:
            db.executescript(_SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            yield db

    def add_many(self, purchases: pd.DataFrame) -> None:
        rows = zip(
            "user-" + purchases["user_id"].astype(str),
            purchases["device_id"],
            purchases["ip_address"].tolist(),
            to_epoch(purchases["purchase_time"]).tolist(),
            strict=True,
        )
        with self._connect() as db:
            db.executemany("INSERT OR IGNORE INTO purchases VALUES (?, ?, ?, ?)", rows)

    def add(self, transaction_id: str, device_id: str, ip_address: int, at: int) -> None:
        """Record one purchase. Sending the same transaction again changes nothing."""
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO purchases VALUES (?, ?, ?, ?)",
                (transaction_id, device_id, ip_address, at),
            )

    def lookup(
        self, transaction_id: str, device_id: str, ip_address: int, at: int
    ) -> dict[str, float]:
        """Describe strictly earlier purchases, leaving out this transaction itself."""
        with self._connect() as db:
            count, last, recent = db.execute(
                "SELECT COUNT(*), MAX(purchased_at), COALESCE(SUM(purchased_at >= ?), 0) "
                "FROM purchases WHERE device_id = ? AND purchased_at < ? AND transaction_id != ?",
                (at - DAY_SECONDS, device_id, at, transaction_id),
            ).fetchone()
            (ip_count,) = db.execute(
                "SELECT COUNT(*) FROM purchases "
                "WHERE ip_address = ? AND purchased_at < ? AND transaction_id != ?",
                (ip_address, at, transaction_id),
            ).fetchone()
        return {
            "device_earlier_purchases": count,
            "device_purchases_24h": recent,
            "days_since_device_seen": (at - last) / DAY_SECONDS if count else np.nan,
            "ip_earlier_purchases": ip_count,
        }

    def __len__(self) -> int:
        with self._connect() as db:
            return int(db.execute("SELECT COUNT(*) FROM purchases").fetchone()[0])
