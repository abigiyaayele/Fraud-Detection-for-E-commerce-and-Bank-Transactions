import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from fraud_detection import config
from fraud_detection.api import app

PURCHASE = {
    "transaction_id": "t1",
    "signup_time": "2016-01-04T09:12:00",
    "purchase_time": "2016-01-20T18:30:00",
    "purchase_value": 48,
    "device_id": "new-device",
    "source": "SEO",
    "browser": "Chrome",
    "ip_address": "43.172.249.140",
}
PAYMENT = {**{f"V{i}": 0.0 for i in range(1, 29)}, "Amount": 80.0}


@pytest.fixture
def client(
    trained: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings
) -> Iterator[TestClient]:
    models = tmp_path / "models"
    shutil.copytree(trained / "models", models)
    monkeypatch.setattr(config, "MODEL_DIR", models)
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_history(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["purchases_in_history"] == 4060


def test_reused_device_raises_the_risk(client: TestClient) -> None:
    first = client.post("/score/ecommerce", json=PURCHASE).json()
    later = {**PURCHASE, "transaction_id": "t2", "purchase_time": "2016-02-20T18:30:00"}
    second = client.post("/score/ecommerce", json=later).json()
    assert second["fraud_probability"] > 2 * first["fraud_probability"]
    assert second["reasons"][0]["feature"].startswith("device")
    assert second["reasons"][0]["effect"] == "raises risk"


def test_retry_gives_the_same_answer(client: TestClient) -> None:
    first, retry = (client.post("/score/ecommerce", json=PURCHASE).json() for _ in range(2))
    assert first == retry


def test_scripted_purchases_are_blocked(client: TestClient) -> None:
    fast = {**PURCHASE, "signup_time": "2016-01-20T18:29:59"}
    body = client.post("/score/ecommerce", json=fast).json()
    assert body["decision"] == "block"
    assert body["rules_broken"] == ["bought_too_soon_after_signup"]
    assert body["fraud_probability"] is None

    for number in range(4):
        order = {
            **PURCHASE,
            "device_id": "farm",
            "transaction_id": f"farm-{number}",
            "purchase_time": f"2016-01-20T18:3{number}:00",
        }
        body = client.post("/score/ecommerce", json=order).json()
    assert body["rules_broken"] == ["device_used_too_often"]


def test_time_zones_are_converted(client: TestClient) -> None:
    utc = client.post("/score/ecommerce", json=PURCHASE).json()
    addis = {
        **PURCHASE,
        "signup_time": "2016-01-04T12:12:00+03:00",
        "purchase_time": "2016-01-20T21:30:00+03:00",
    }
    assert client.post("/score/ecommerce", json=addis).json() == utc


def test_bank_payment(client: TestClient) -> None:
    normal = client.post("/score/bank", json=PAYMENT).json()
    odd = client.post("/score/bank", json={**PAYMENT, "V14": -5.0}).json()
    assert normal["decision"] == "approve"
    assert odd["decision"] == "review"
    assert odd["reasons"][0]["feature"] == "V14"
    assert odd["reasons"][0]["effect"] == "raises risk"


@pytest.mark.parametrize(
    "change",
    [
        {"purchase_value": -1},
        {"ip_address": "not-an-address"},
        {"purchase_time": "2015-01-01T00:00:00"},
        {"device_id": ""},
        {"sex": "F"},
    ],
)
def test_invalid_purchase_is_rejected(client: TestClient, change: dict) -> None:
    assert client.post("/score/ecommerce", json={**PURCHASE, **change}).status_code == 422


def test_incomplete_bank_payment_is_rejected(client: TestClient) -> None:
    assert client.post("/score/bank", json={"Amount": 5}).status_code == 422


def test_start_without_models_explains_what_to_do(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, settings
) -> None:
    monkeypatch.setattr(config, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(config, "load_settings", lambda: settings)
    with pytest.raises(RuntimeError, match="make train"), TestClient(app):
        pass
