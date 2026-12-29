# Model Reliability Lab

A dependency-free Python toolkit for auditing precomputed binary classifier scores. It demonstrates a practical ML reliability workflow: establish a decision policy on earlier, entity-disjoint calibration data, freeze it, and compare later evaluation data for calibration, coverage, subgroup performance, and distribution drift.

The project is original AI-assisted code prepared for Jietesh Chhabra's educational portfolio. The project is not a claim of independent student authorship or a production monitoring system. There are no third-party code/data dependencies, real client records, competition datasets, or trained model weights. **The included example data are completely fictional.**

## Quick start

Python 3.10+; only the standard library.

From the project folder:

```sh
python reliability.py demo demo_data.csv --seed 142
python reliability.py audit demo_data.csv --output demo_report.json --bins 10 --margin 0.12 --min-segment 20
python entity_intervals.py demo_data.csv --output demo_intervals.json --margin 0.12 --min-segment 20 --min-entities 20 --replicates 1000 --seed 142
python -m unittest discover -s tests -v
```

Both CLIs deliberately refuse to overwrite an existing input or output file. Use a new filename for each evaluation. The checked-in examples are a reproducible frozen demonstration, not benchmark data.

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

The toolkit rejects malformed CSV quoting (including an unterminated final quoted field), invalid/nonfinite data, duplicate entity/timestamp pairs, shared entities across splits, overlapping times, missing splits, and one-class calibration sets. The latest calibration timestamp must strictly precede the earliest test timestamp. The gate does not prove that a score-generating model never saw these rows, that the identifiers are correct, or that features were available at prediction time. Check those separately before treating a result as valid.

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

## Optional test-window uncertainty diagnostic

The separate `entity_intervals.py` command quantifies sampling variability that the original point estimates do not address. It uses the same calibration-only threshold and specified margin; it **never re-selects a threshold within a test bootstrap sample**, refits a model, or changes the original report. The diagnostic resamples *whole test entities* with replacement, retaining every observation per selected entity (including unequal bundle sizes), then recomputes observation-weighted accuracy, precision, recall, specificity, F1, coverage and retained accuracy. It does not average per-entity accuracies. Overall and each segment are evaluated using deterministic separate random streams; within a segment, only that segment's observations of a selected entity are included.

A 95% nominal percentile interval uses the linearly interpolated 2.5th and 97.5th percentiles of defined replicate ratios. The report includes the number of entities and observations. It suppresses a segment when it has fewer than the specified minimum rows or independent entity IDs. For each ratio, it also checks how many *distinct entity IDs* can contribute to its denominator; if under the minimum (20 by default), it records the descriptive point, reason, and null interval. F1's denominator is `2TP+FP+FN`, so its support includes entities with actual or predicted positives. A ratio undefined in a bootstrap draw is excluded and counted. If less than 90% of draws are defined, no interval is reported. These configurable safeguards are not privacy guarantees or proofs of statistical power. To bound local work, the optional command accepts 200–5,000 replicates, up to 1,000 segments, and rejects requests exceeding five million eligible entity draws instead of hanging or silently truncating.

On the *same existing fictional test window*, seed 142 / 1,000 replicates / min 20 entities (no new model or window):

| Test metric | Fixed point | Nominal conditional percentile interval |
|---|---:|---:|
| Accuracy | 0.7360 | [0.6980, 0.7720] |
| F1 | 0.8151 | [0.7830, 0.8447] |
| Specificity | 0.4451 | [0.3735, 0.5128] |
| Coverage | 0.8760 | [0.8500, 0.9020] |
| Retained accuracy | 0.7671 | [0.7236, 0.8054] |

Overall uses 100 synthetic entities (500 rows); cohort A has 64 entities (320 rows), B 36 (180 rows). All 1,000 draws are defined for the reported demo ratios. Compare `examples/fictional_entity_intervals.json` with the immutable original `examples/fictional_audit.json` to see identical point estimates. These are illustrative intervals conditional on the fitted *decision policy* (not model training or calibration-selection uncertainty). Entity independence is an assumption; correlated entities, temporal drift, rare events, or non-representative cohorts can invalidate nominal coverage. Do not treat segment intervals as intervals for differences (entity IDs can overlap between segments), or a zero-width interval as certainty about unseen data. Do not tune or make production deployment decisions from this consumed demonstration; use a genuinely untouched evaluation window.

The tests check denominator support, undefined replicate suppression, reproducibility, original point parity, threshold invariance to changed test labels/scores, and a correlated-row replication example where replicating every entity's rows five times leaves intervals exactly unchanged. This last regression guards against falsely increasing independent sample size by treating repeated visits as IID rows.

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

This is a small labeled, binary, offline score audit: one feature, one prior/one future window, no estimates for delayed labels, no online service, no automated alerts or policy update, no model fitting, and no external validation. F1 is illustrative; real threshold selection should reflect costs and group/operational constraints using appropriate earlier data. Distribution shift does not imply a cause. Calibration and coverage metrics depend on cohort and binning; retention can hide errors or disproportionately exclude segments. Entity observations are correlated; no IID confidence or significance tests are presented. The standalone optional cluster-bootstrap diagnostic assumes independent entities and does not provide unconditional calibration, model-selection or deployment confidence. Use carefully governed, genuinely untouched future evaluation windows before making deployment decisions. Never distribute confidential CSVs/reports.

Original code is available under the MIT License (see `LICENSE`). The sample CSV and report are fictional reproducible artifacts, not real customer or model data.
