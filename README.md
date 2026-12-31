# Fraud detection for e-commerce and bank payments

This project scores payments for fraud risk and decides which ones to approve, review or block. It covers two public datasets: 151,112 online purchases and 284,807 bank card payments.

The first version reported 100% precision on e-commerce fraud. This version shows why that result was misleading, and replaces it with tests on later payments.

## Main findings

| | E-commerce | Bank cards |
| --- | ---: | ---: |
| Payments in the final test | 29,484 | 56,746 |
| Fraud rate in the test | 4.6% | 0.13% |
| Average precision (95% range) | 0.145 (0.130 to 0.165) | 0.797 (0.704 to 0.879) |
| Average precision of random guessing | 0.046 | 0.001 |
| Alerts that are fraud | 23.0% | 67.5% |
| Fraud caught | 33.4% | 75.7% |

Alert figures assume that one review costs 5 and each fraud costs its amount plus 15. Full results are in [reports/results.md](reports/results.md).

1. **Half of the e-commerce fraud is one scripted attack.** From 1 to 13 January 2015, 7,600 purchases were made exactly one second after signup, and all were fraud. Two simple rules block them.
2. **The first version only learned that attack.** Tested on random rows, a model gets 100% precision and 53% recall. Trained on January to June and tested on September to December, the same model catches nothing.
3. **After January, one signal matters: whether the device was used before.** About 23% of purchases from a reused device are fraud, against 3 to 4% from a new one. Country, age and sex added nothing.
4. **On e-commerce, the model does not beat a simple rule.** Reviewing every reused device caught 461 frauds with 2,000 alerts. The model caught 453 with 1,973.
5. **On bank cards, the model is useful.** It caught 56 of 74 frauds with 83 alerts among 56,746 payments.

![Fraud by month](reports/figures/fraud_by_month.png)

## Business problem

A shop or bank cannot check every payment by hand. Missing fraud costs money, but every false alarm costs staff time and annoys a genuine customer.

- **Users:** fraud analysts who review alerts, and the payment system that asks for a decision.
- **Objective:** send a payment to review only when the expected loss is greater than the cost of checking it.
- **Measures:** share of alerts that are fraud, share of fraud caught, and net saving. Accuracy is not used, because approving everything would be 99.8% accurate on bank cards.

## How it works

```mermaid
flowchart LR
    A[Download and check files] --> B[Validate and sort by time]
    B --> C[Features from earlier payments only]
    C --> D[Hard rules for scripted attacks]
    D --> E[Compare six models on later payments]
    E --> F[Calibrate and test once]
    F --> G[Report and saved models]
    G --> H[Scoring API]
    I[(Purchase history)] --> H
    H --> I
```

- **Time order.** Models train on the earliest payments, are compared on later ones, and the winner is tested on the last ones. Settings are tuned inside the training period.
- **No information from the future.** Device history counts only strictly earlier purchases. A test checks that adding later purchases never changes earlier features.
- **Class imbalance.** Each model is tried with and without extra weight on fraud, then calibrated so that its scores behave like probabilities.
- **Alert level.** Review when `probability x (amount + fixed loss) > review cost`. The costs are in [configs/settings.yaml](configs/settings.yaml).
- **Reasons.** Every model score comes with the three features that moved it most, using SHAP for tree models and exact contributions for logistic regression.

### Model comparison

Average precision on the validation period:

| Model | E-commerce | Bank cards |
| --- | ---: | ---: |
| Logistic regression | **0.123** | 0.633 |
| Logistic regression (weighted) | 0.121 | 0.752 |
| Random forest | 0.121 | 0.753 |
| Random forest (weighted) | 0.119 | 0.759 |
| LightGBM | 0.123 | 0.748 |
| LightGBM (weighted) | 0.123 | **0.780** |

The e-commerce models are practically tied. The bank validation period has only 57 frauds, so those differences are uncertain too.

![Precision and recall](reports/figures/precision_recall.png)

The marked points use the cost rule, which also considers the amount, so they need not sit exactly on the curve.

## Run it

You need [uv](https://docs.astral.sh/uv/) and `make`. uv installs Python if needed.

```bash
make setup      # install the pinned dependencies
make pipeline   # download 170 MB of data, train, write reports/ (about 3 minutes on 4 cores)
make serve      # start the API on http://127.0.0.1:8000
```

Or with Docker, which does all three steps:

```bash
docker compose up --build
```

### Score a payment

Interactive documentation is at `/docs`. With the API running:

```bash
curl localhost:8000/score/ecommerce --json @examples/purchase.json
```

```json
{
  "decision": "review",
  "fraud_probability": 0.1627710552067116,
  "expected_loss": 10.25457647802283,
  "rules_broken": [],
  "reasons": [
    {"feature": "device_seen_before", "effect": "raises risk", "size": 1.957},
    {"feature": "days_since_device_seen", "effect": "lowers risk", "size": 0.333},
    {"feature": "device_earlier_purchases", "effect": "lowers risk", "size": 0.079}
  ]
}
```

The device in this example was used in 2015, so the purchase goes to review.

```bash
curl localhost:8000/score/bank --json @examples/card_payment.json
```

```json
{
  "decision": "review",
  "fraud_probability": 0.9956752062715899,
  "expected_loss": 16.110024837474324,
  "rules_broken": [],
  "reasons": [
    {"feature": "V14", "effect": "raises risk", "size": 9.178},
    {"feature": "V10", "effect": "raises risk", "size": 4.553},
    {"feature": "V4", "effect": "raises risk", "size": 4.245}
  ]
}
```

| Endpoint | Purpose |
| --- | --- |
| `POST /score/ecommerce` | Score a purchase and remember its device and address |
| `POST /score/bank` | Score a card payment |
| `GET /health` | Loaded models and size of the purchase history |

## Tests

```bash
make lint   # Ruff and mypy
make test   # 39 tests with coverage
```

The tests use small invented datasets, so they need no download. They cover file checks, invalid data, features, rules, costs, calibration, explanations, a complete training run and the API. One test checks that the API computes the same history as training. GitHub Actions also runs the whole workflow on the real data in Docker.

## Project structure

```text
configs/settings.yaml   costs, rules and test periods
src/fraud_detection/
  data.py               download, validation and country lookup
  features.py           history features and hard rules
  models.py             candidates, tuning, calibration and explanations
  evaluation.py         metrics and costs
  training.py           comparison, final test and saved models
  report.py             results.md and charts
  store.py              purchase history in SQLite
  scoring.py, api.py    decisions and HTTP API
tests/                  automated tests
reports/                generated results and charts
archive/                first version of the notebooks
```

## Technology choices

- **scikit-learn and LightGBM** suit tables of this size. The neural networks in the first version treated unrelated columns as a sequence, so they were dropped.
- **FastAPI** replaces an unfinished Flask file and checks every request.
- **SQLite** keeps device history without another server. Several API servers would need a shared database such as PostgreSQL.
- **One results file in Git** replaces MLflow, because there are only two experiments to compare.

## Recommendations

- Block purchases made within a minute of signup, and devices that already made three purchases in 24 hours.
- On e-commerce, start with the reused-device rule. Collect better signals, such as failed payments, delivery address and confirmed fraud on the account, before investing in a more complex model.
- On bank cards, use the model to rank payments for review, and set the alert level from real review costs.

## Limitations

- **Costs are assumptions**, and savings assume that a review always stops the fraud. The report shows five review costs.
- **The e-commerce data looks simulated.** Its source does not say how it was made, but time from signup to purchase is spread evenly over 120 days and fraud barely differs between browsers.
- **Both datasets are old.** They are from 2013 and 2015, and the bank data covers only two days.
- **The bank features are anonymous.** `V1` to `V28` can rank risk, but they cannot tell an analyst what went wrong. They were also prepared by the publisher using the whole file, which this project cannot undo.
- **The final e-commerce period was not untouched.** Feature ideas were tried on it once during exploration, before the validation comparison was written.
- **Small frauds are often approved** because reviewing them costs more than they lose. Fraudsters also test stolen cards with small payments, which this rule does not consider.
- **Group check:** 5.6% of genuine women and 5.2% of genuine men are flagged, and 5.3% to 6.1% across age groups. Neither sex nor age is used, but larger differences could appear on other data.
- **The API has no login or rate limit.** Put it behind a gateway before any real use.

## Data

See [data/README.md](data/README.md) for sources. The data is downloaded, not committed.

## Author

Abigiya Ayele
