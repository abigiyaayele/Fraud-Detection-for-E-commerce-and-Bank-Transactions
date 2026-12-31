# First version (June 2024)

These notebooks are kept to show where the project started. Do not reuse their results:

- **E-commerce:** the 100% precision and 54% recall come from one pattern, purchases made one second after signup. It appears only from 1 to 13 January 2015. Random splitting put that attack in both training and test data.
- **Bank cards:** accuracy above 99.8% means little when 0.17% of payments are fraud.
- **`transaction_frequency`** is always 1, because every user in the file buys once.
- Device identifiers were label-encoded, which removes the useful fact that a device is shared.

`python -m fraud_detection train` reproduces the first problem and reports it in `reports/results.md`.
The two script-only tests and the unfinished Flask file were removed; they remain in the Git history.
