# Data

`make data` downloads three public files here and checks each one against a known SHA-256 checksum. They are not committed.

| File | Rows | Original source |
| --- | --- | --- |
| `Fraud_Data.csv` | 151,112 purchases, 2015 | [Kaggle: Fraud e-commerce](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce) |
| `IpAddress_to_Country.csv` | 138,846 address ranges | Same Kaggle dataset |
| `creditcard.csv` | 284,807 card payments, two days in September 2013 | [Kaggle: Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group) |

Kaggle needs an account, so the command uses public copies: TensorFlow's copy of the card file, and copies on GitHub for the other two. If a copy disappears, download the file from Kaggle into this folder; the same checksum is applied.

No licence is stated on the GitHub copies. Check the Kaggle pages before any commercial use.
