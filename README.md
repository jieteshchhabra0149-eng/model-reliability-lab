# Model Reliability Lab

A dependency-free Python toolkit for auditing precomputed binary classifier scores. It demonstrates a practical ML reliability workflow: establish a decision policy on earlier, entity-disjoint calibration data, freeze it, and compare later evaluation data for calibration, coverage, subgroup performance, and distribution drift.

The project is original AI-assisted code prepared for Jietesh Chhabra's educational portfolio. The project is not a claim of independent student authorship or a production monitoring system. There are no third-party code/data dependencies, real client records, competition datasets, or trained model weights. **The included example data are completely fictional.**

## Quick start

Python 3.10+; only the standard library.

From the project folder:

```sh
python reliability.py demo demo_data.csv --seed 142
python reliability.py audit demo_data.csv --output demo_report.json --bins 10 --margin 0.12 --min-segment 20
python -m unittest discover -s tests -v
```

The CLI deliberately refuses to overwrite an existing input or output file. Use a new filename for each evaluation. The checked-in examples are a reproducible frozen demonstration, not benchmark data.

## Input contract

Exactly these UTF-8 CSV columns, in order:

| Column | Meaning |
|---|---|
| split | calibration or test |
| timestamp | ISO 8601 with explicit timezone |
| entity_id | Pseudonymous entity ID, unique across splits; an entity may have multiple timestamped observations in one split |
| segment | Meaningful evaluation cohort, not the leakage grouping ID |
| label | Actual binary outcome, exactly 0 or 1 |
| score | Precomputed positive-class score in [0, 1]; probability metrics meaningful when scores represent probabilities |
| feature | Example numeric monitored feature, finite |

The toolkit rejects invalid/nonfinite data, duplicate entity/timestamp pairs, shared entities across splits, overlapping times, missing splits, and one-class calibration sets. The latest calibration timestamp must strictly precede the earliest test timestamp. The gate does not prove that a score-generating model never saw these rows, that the identifiers are correct, or that features were available at prediction time. Check those separately before treating a result as valid.

## Measured fictional demonstration

Generated from deterministic seed 142, with a deliberately introduced change in feature distribution, cohort mixture, and label process. Each of 80 earlier calibration entities and 100 later test entities has five observations; no entity crosses the time boundary. The algorithm scores inputs using a deliberately imperfect fixed sigmoid; **no model training occurs**. The held-out test window is evaluated once under the frozen policy. Do not tune it on these outcomes.

| Metric | Calibration (400 rows) | Test (500 rows) |
|---|---:|---:|
| F1 | 0.6411 | 0.8151 |
| Accuracy | 0.6725 | 0.7360 |
| Recall | 0.7597 | 0.8899 |
| Specificity | 0.6179 | 0.4451 |
| ROC AUC (tie-aware) | 0.7165 | 0.7578 |
| Brier score | 0.2315 | 0.1903 |
| Positive-class ECE, 10 bins | 0.1480 | 0.0976 |
| Fixed-margin retained coverage | 81.00% (324) | 87.60% (438) |
| Accuracy among retained | 68.52% | 76.71% |

The earlier calibration set chooses threshold **0.405625087**, maximizing F1 with deterministic higher-threshold tie breaking. The same threshold is used for the test. Retain predictions only when their absolute score distance from this threshold is at least the fixed, non-tuned margin 0.12.

The report detects feature KS distance **0.3395**, score KS distance **0.3635**, and a positive prevalence increase from 38.5% to 65.4% (+26.9 percentage points). Despite higher test F1, specificity falls from 61.79% to 44.51%: the classifier catches more positives but makes more mistakes among actual negatives. Test cohort A specificity is 48.25% against cohort B 37.29%. These are descriptive differences on fictional, correlated observations, not statistical significance or field evidence. The point is to show why monitoring needs more than one aggregate metric.

## Implementation

- O(n log n) calibration-only F1 threshold selection across unique scores, and tie-aware ROC AUC.
- Confusion matrix, F1, precision, recall, specificity, positive rate, predicted-positive rate, and accuracy. Undefined ratios are JSON null, not zero.
- Probability Brier score, clipped log-loss, equal-width positive-class reliability bins and ECE; empty bins have null means.
- Fixed-margin abstention with retained count, coverage and retained metrics, overall and per segment. Margin is not probability of correctness or confidence guarantee.
- Exact empirical two-sample KS distances for the monitored feature and score (no p-values), plus prevalence change.
- Suppressed segment metrics below a minimum count, not a formal privacy guarantee or fairness proof. No real sensitive groups in included sample.
- Input validation, exclusive output creation, and strict JSON serialization without NaN.

See `examples/fictional_predictions.csv` and `examples/fictional_audit.json` for the exact demo artifacts. `tests/test_reliability.py` contains unit/regression and subprocess entrypoint tests.

## Operational limitations

This is a small labeled, binary, offline score audit: one feature, one prior/one future window, no estimates for delayed labels, no online service, no automated alerts or policy update, no model fitting, and no external validation. F1 is illustrative; real threshold selection should reflect costs and group/operational constraints using appropriate earlier data. Distribution shift does not imply a cause. Calibration and coverage metrics depend on cohort and binning; retention can hide errors or disproportionately exclude segments. Entity observations are correlated; no IID confidence or significance tests are presented. Use carefully governed, genuinely untouched future evaluation windows before making deployment decisions. Never distribute confidential CSVs/reports.

Original code is available under the MIT License (see `LICENSE`). The sample CSV and report are fictional reproducible artifacts, not real customer or model data.
