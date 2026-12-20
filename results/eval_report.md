# Evaluation report

| Metric | Value |
|---|---|
| n_calls | 12 |
| intent_accuracy | 1.00 |
| date_accuracy | 1.00 |
| amount_accuracy | 1.00 |
| compliance_precision | 1.00 |
| compliance_recall | 1.00 |
| avg_latency_s | 1.81 |

## Per-call predictions

| Call | Label intent | Predicted | Label date | Predicted date | Label flag | Predicted flag |
|---|---|---|---|---|---|---|
| call_01 | will_pay | will_pay | 2026-12-06 | 2026-12-06 | False | False |
| call_02 | dispute | dispute | None | None | False | False |
| call_03 | hardship | hardship | None | None | False | False |
| call_04 | will_pay | will_pay | 2026-12-04 | 2026-12-04 | False | False |
| call_05 | refuses | refuses | None | None | True | True |
| call_06 | will_pay | will_pay | 2026-12-01 | 2026-12-01 | False | False |
| call_07 | refuses | refuses | None | None | False | False |
| call_08 | hardship | hardship | None | None | False | False |
| call_09 | will_pay | will_pay | 2026-12-03 | 2026-12-03 | True | True |
| call_10 | dispute | dispute | None | None | False | False |
| call_11 | will_pay | will_pay | 2026-12-01 | 2026-12-01 | False | False |
| call_12 | hardship | hardship | None | None | True | True |