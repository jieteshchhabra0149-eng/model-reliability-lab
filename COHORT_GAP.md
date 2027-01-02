# Optional joint-bootstrap cohort-gap diagnostic

The original Model Reliability Lab reports marginal intervals per segment. Those
intervals do **not** quantify uncertainty in a difference between segments,
especially when an entity contributes observations to both. This standalone,
AI-assisted educational extension leaves the frozen descriptive audit and
entity-interval implementation/results untouched.

Predeclare two distinct test-segment names, candidate metrics, margin and count
settings on an untouched window before examining its outcomes:

```sh
python cohort_gap.py your_predictions.csv --segment-a cohort-A --segment-b cohort-B --output new_gap.json --replicates 1000 --seed 142
python -m unittest discover -s tests -v
```

Input is the same validated CSV contract documented in README.md. The original
calibration-only F1 policy and fixed distance margin are reused; no model
training or tuning is performed. Output must be a newly created file. The
command rejects absent segments, insufficient/invalid configuration and a
request above the five-million-cluster-draw work cap (when sampling is eligible).

For each draw, jointly sample the full number of test entities with replacement,
including entities in neither requested segment. Aggregate every sampled
entity's counts for each requested segment, then subtract each ratio B from A.
A shared entity receives the same multiplicity in both cohorts, retaining
cross-segment dependence. The estimand is a difference of observation-weighted
ratios, not an average of within-entity gaps. Unequal bundle sizes are retained.
The output shows segment and shared-entity counts, both point estimates,
differences, and nominal 95% percentile intervals if both per-metric entity
supports meet the chosen minimum and at least 90% of draws define both ratios.
Undefined draws are counted separately for A, B and both; overlap means A and
B's undefined counts must not simply be added. Suppressed intervals are null.

The tests use newly constructed wholly fictional cases only, including a shared
entity with correlated outcomes in each segment, unequal bundles, disjoint and
overlapping segments, undefined ratios and reproducibility. They are exercises,
not new benchmark data. The tool reports seven marginal contrasts for
descriptive exploration; no multiplicity adjustment or inferential decision
rule. Independence across entities is an assumption. The nominal conditional
interval does not account for model fitting, calibration selection, future drift
or confounding. Zero-width intervals are not certainty about future data. This is
not a matched-pair analysis, causal effect, p-value, statistical guarantee,
fairness/privacy proof or deployment recommendation. Don't run or tune it on a
consumed test window and then call the findings unseen validation.
