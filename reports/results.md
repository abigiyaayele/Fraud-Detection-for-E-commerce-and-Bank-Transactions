# Results

Created by `make train`. Do not edit by hand.

## E-commerce purchases

| Period | From | To | Payments | Fraud |
| --- | --- | --- | ---: | ---: |
| train | 2015-01-01 15:26:23 | 2015-06-30 23:59:29 | 75,850 | 3,460 |
| validation | 2015-07-01 00:00:31 | 2015-08-31 23:57:11 | 38,169 | 1,733 |
| test | 2015-09-01 00:02:07 | 2015-12-16 02:56:05 | 29,484 | 1,356 |

Purchases blocked by the hard rules are left out of these periods.

### Hard rules

| Rule | Blocked | Of which fraud | Blocked after January |
| --- | ---: | ---: | ---: |
| bought_too_soon_after_signup | 7,600 | 7,600 | 0 |
| device_used_too_often | 5,333 | 5,326 | 0 |
| either_rule | 7,609 | 7,602 | 0 |

### Why the first version looked better than it was

The same model, using purchase details only, tested in two ways:

| Test rows | Precision | Recall | Alerts | Alerts the signup rule also makes |
| --- | ---: | ---: | ---: | ---: |
| Random rows (first version) | 100.0% | 53.4% | 1,484 | 1,484 |
| Later purchases | 0.0% | 0.0% | 1 | 0 |

### Models on the validation period

| Model | Average precision | ROC AUC |
| --- | ---: | ---: |
| Logistic regression | 0.123 | 0.616 |
| LightGBM (weighted) | 0.123 | 0.617 |
| LightGBM | 0.123 | 0.620 |
| Random forest | 0.121 | 0.603 |
| Logistic regression (weighted) | 0.121 | 0.617 |
| Random forest (weighted) | 0.119 | 0.604 |

### What each group of features adds (logistic regression, validation period)

| Features | Average precision | ROC AUC |
| --- | ---: | ---: |
| Purchase details only | 0.051 | 0.525 |
| + device and IP history (used) | 0.123 | 0.616 |
| + country from IP address | 0.120 | 0.616 |
| + age and sex | 0.123 | 0.613 |

### Final test: Logistic regression

- Average precision: **0.145** (95% range 0.130 to 0.165). Random guessing would score 0.0460.
- ROC AUC: 0.643.
- With a review cost of 5: 1,973 alerts out of 29,484 payments. 23.0% of alerts are fraud, and they catch 453 of 1,356 frauds (33.4%).

The alert rule is: review when probability x (amount + 15) is more than the cost of a review. These costs are assumptions, so the table shows other values.

| Cost of one review | Alerts | Alerts that are fraud | Fraud caught | Net saving | If everything is reviewed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27,213 | 4.7% | 94.1% | 41,118 | 41,017 |
| 2 | 12,391 | 6.4% | 58.9% | 22,919 | 11,533 |
| 5 | 1,973 | 23.0% | 33.4% | 13,747 | -76,919 |
| 10 | 1,137 | 23.5% | 19.7% | 5,459 | -224,339 |
| 20 | 93 | 25.8% | 1.8% | 319 | -519,179 |

Payments sorted by risk into five equal groups, to check that probabilities can be trusted:

| Payments | Predicted fraud rate | Actual fraud rate |
| ---: | ---: | ---: |
| 5,897 | 3.207% | 3.222% |
| 5,897 | 3.363% | 3.341% |
| 5,897 | 3.481% | 3.103% |
| 5,897 | 3.763% | 3.409% |
| 5,896 | 10.250% | 9.922% |

### Compared with one simple rule

Reviewing every purchase from a device that was used before:

- catches 461 frauds with 2,000 alerts, saving 13,939
- the model catches 453 with 1,973 alerts, saving 13,747

### Alerts by sex and age

Neither is used by the model.

| Group | Purchases | Fraud rate | Alert rate | Genuine customers flagged | Fraud caught |
| --- | ---: | ---: | ---: | ---: | ---: |
| F | 12,302 | 4.6% | 6.9% | 5.6% | 33.2% |
| M | 17,182 | 4.6% | 6.5% | 5.2% | 33.5% |
| 18-29 | 10,933 | 4.7% | 6.5% | 5.3% | 30.9% |
| 30-44 | 15,485 | 4.6% | 6.8% | 5.4% | 35.4% |
| 45+ | 3,066 | 4.1% | 7.1% | 6.1% | 32.3% |

## Bank card payments

Times are seconds since the first payment.

| Period | From | To | Payments | Fraud |
| --- | --- | --- | ---: | ---: |
| train | 0.0 | 120392.0 | 170,235 | 342 |
| validation | 120393.0 | 145233.0 | 56,745 | 57 |
| test | 145234.0 | 172792.0 | 56,746 | 74 |

### Models on the validation period

| Model | Average precision | ROC AUC |
| --- | ---: | ---: |
| LightGBM (weighted) | 0.780 | 0.953 |
| Random forest (weighted) | 0.759 | 0.970 |
| Random forest | 0.753 | 0.959 |
| Logistic regression (weighted) | 0.752 | 0.969 |
| LightGBM | 0.748 | 0.911 |
| Logistic regression | 0.633 | 0.970 |

### Final test: LightGBM (weighted)

- Average precision: **0.797** (95% range 0.704 to 0.879). Random guessing would score 0.0013.
- ROC AUC: 0.940.
- With a review cost of 5: 83 alerts out of 56,746 payments. 67.5% of alerts are fraud, and they catch 56 of 74 frauds (75.7%).

The alert rule is: review when probability x (amount + 15) is more than the cost of a review. These costs are assumptions, so the table shows other values.

| Cost of one review | Alerts | Alerts that are fraud | Fraud caught | Net saving | If everything is reviewed |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 176 | 33.0% | 78.4% | 6,655 | -47,908 |
| 2 | 115 | 50.4% | 78.4% | 6,601 | -104,654 |
| 5 | 83 | 67.5% | 75.7% | 5,747 | -274,892 |
| 10 | 69 | 76.8% | 71.6% | 5,188 | -558,622 |
| 20 | 27 | 81.5% | 29.7% | 4,829 | -1,126,082 |

Payments sorted by risk into five equal groups, to check that probabilities can be trusted:

| Payments | Predicted fraud rate | Actual fraud rate |
| ---: | ---: | ---: |
| 11,350 | 0.018% | 0.000% |
| 11,349 | 0.018% | 0.018% |
| 11,349 | 0.018% | 0.026% |
| 11,349 | 0.018% | 0.018% |
| 11,349 | 0.556% | 0.590% |
