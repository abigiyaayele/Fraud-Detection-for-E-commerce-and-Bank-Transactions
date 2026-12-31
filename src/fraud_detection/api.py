"""HTTP API for scoring payments."""

import ipaddress
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from fraud_detection import __doc__ as description
from fraud_detection import config
from fraud_detection.scoring import Scorer


class Purchase(BaseModel):
    """One e-commerce purchase. Times without a zone are read as UTC."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "examples": [
                {
                    "transaction_id": "order-1001",
                    "signup_time": "2016-01-04T09:12:00",
                    "purchase_time": "2016-01-20T18:30:00",
                    "purchase_value": 48,
                    "device_id": "QVPSPJUOCKZAR",
                    "source": "SEO",
                    "browser": "Chrome",
                    "ip_address": "43.172.249.140",
                }
            ]
        },
    )

    transaction_id: str = Field(min_length=1, max_length=100)
    signup_time: datetime
    purchase_time: datetime
    purchase_value: float = Field(gt=0, allow_inf_nan=False)
    device_id: str = Field(min_length=1, max_length=100)
    source: str = Field(description="SEO, Ads or Direct", max_length=50)
    browser: str = Field(max_length=50)
    ip_address: ipaddress.IPv4Address

    @field_validator("signup_time", "purchase_time")
    @classmethod
    def as_plain_utc(cls, value: datetime) -> datetime:
        return value.astimezone(UTC).replace(tzinfo=None) if value.tzinfo else value

    @model_validator(mode="after")
    def purchase_follows_signup(self) -> "Purchase":
        if self.purchase_time < self.signup_time:
            raise ValueError("purchase_time is before signup_time")
        return self


_Number = Annotated[float, Field(allow_inf_nan=False)]
_components: dict = {f"V{i}": (_Number, ...) for i in range(1, 29)}
CardPayment = create_model(
    "CardPayment",
    __config__=ConfigDict(extra="forbid"),
    __doc__="One card payment, with the bank's 28 anonymised components.",
    Amount=(Annotated[float, Field(ge=0, allow_inf_nan=False)], ...),
    **_components,
)


class Reason(BaseModel):
    feature: str
    effect: Literal["raises risk", "lowers risk"]
    size: float


class ScoreResponse(BaseModel):
    decision: Literal["approve", "review", "block"]
    fraud_probability: float | None = Field(description="Empty when a rule blocked the payment")
    expected_loss: float | None = Field(description="Probability times the amount at risk")
    rules_broken: list[str]
    reasons: list[Reason]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.scorer = Scorer(config.MODEL_DIR, config.load_settings())
    except FileNotFoundError as error:
        raise RuntimeError("No trained models found. Run `make train` first.") from error
    yield


app = FastAPI(title="Fraud scoring API", description=description or "", lifespan=lifespan)


@app.get("/health")
def health(request: Request) -> dict[str, str | int]:
    scorer: Scorer = request.app.state.scorer
    return {
        "status": "ok",
        "ecommerce_model": scorer.ecommerce.name,
        "bank_model": scorer.bank.name,
        "purchases_in_history": len(scorer.history),
    }


@app.post("/score/ecommerce")
def score_ecommerce(purchase: Purchase, request: Request) -> ScoreResponse:
    values = purchase.model_dump(exclude={"transaction_id"})
    values["ip_address"] = int(purchase.ip_address)
    score = request.app.state.scorer.score_ecommerce(purchase.transaction_id, values)
    return ScoreResponse(**asdict(score))


@app.post("/score/bank")
def score_bank(payment: CardPayment, request: Request) -> ScoreResponse:  # type: ignore[valid-type]
    values = payment.model_dump()  # type: ignore[attr-defined]
    return ScoreResponse(**asdict(request.app.state.scorer.score_bank(values)))
