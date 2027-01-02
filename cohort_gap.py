"""Optional AI-assisted cohort-gap diagnostic: a joint test-entity bootstrap."""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

from entity_intervals import (
    Counts, INTERVAL_LEVEL, MAX_CLUSTER_DRAWS, METRICS, MIN_VALID_FRACTION,
    ZERO, add, metric_pairs, percentile, row_counts, stable_seed, total_counts,
)
from reliability import Record, choose_threshold, read_records, verify_split


def cohort_gap(rows: list[Record], segment_a: str, segment_b: str, *,
               margin: float = .12, min_segment: int = 20,
               min_entities: int = 20, replicates: int = 1000,
               seed: int = 142) -> dict:
    """A-minus-B observation-weighted ratios, jointly sampling test entity IDs."""
    if (not segment_a.strip() or not segment_b.strip() or segment_a == segment_b
            or not math.isfinite(margin) or not 0 <= margin <= 1
            or min_segment < 1 or min_entities < 2 or not 200 <= replicates <= 5000):
        raise ValueError("two distinct nonempty segment names; margin [0,1]; "
                         "min-segment >=1; min-entities >=2; replicates 200..5000 required")
    calibration, test = verify_split(rows)
    threshold, cal_f1 = choose_threshold(calibration)

    # Each unique test entity has one pair of count vectors. Keep entities
    # in neither segment as zero bundles, so the sampling frame is the
    # whole test-window entity population, not two independent segment lists.
    bundles: dict[str, tuple[Counts, Counts]] = {}
    for row in test:
        a, b = bundles.get(row.entity_id, (ZERO, ZERO))
        if row.segment == segment_a:
            a = add(a, row_counts(row, threshold, margin))
        elif row.segment == segment_b:
            b = add(b, row_counts(row, threshold, margin))
        bundles[row.entity_id] = a, b
    clusters = [bundles[k] for k in sorted(bundles)]
    a_rows = sum(sum(a[:4]) for a, _ in clusters)
    b_rows = sum(sum(b[:4]) for _, b in clusters)
    if not a_rows or not b_rows:
        raise ValueError("both requested segments must be present in the test split")
    a_entities = sum(bool(sum(a[:4])) for a, _ in clusters)
    b_entities = sum(bool(sum(b[:4])) for _, b in clusters)
    shared = sum(bool(sum(a[:4])) and bool(sum(b[:4])) for a, b in clusters)
    draw_count = len(clusters) * replicates

    pairs_a = metric_pairs(total_counts([a for a, _ in clusters]))
    pairs_b = metric_pairs(total_counts([b for _, b in clusters]))
    support_a = [0] * len(METRICS)
    support_b = [0] * len(METRICS)
    for a, b in clusters:
        for i, ((_, da), (_, db)) in enumerate(zip(metric_pairs(a), metric_pairs(b))):
            support_a[i] += da > 0
            support_b[i] += db > 0

    reasons = []
    for i in range(len(METRICS)):
        if min(a_rows, b_rows) < min_segment:
            reason = "below_minimum_segment_observations"
        elif min(a_entities, b_entities) < min_entities:
            reason = "below_minimum_segment_entities"
        elif min(support_a[i], support_b[i]) < min_entities:
            reason = "below_minimum_supporting_entities"
        else:
            reason = None
        reasons.append(reason)
    enabled = [i for i, reason in enumerate(reasons) if reason is None]
    # Cap before running random draws. No random sampling when no ratio is eligible.
    if enabled and draw_count > MAX_CLUSTER_DRAWS:
        raise ValueError(f"bootstrap work limit exceeded ({draw_count} cluster draws; "
                         f"limit {MAX_CLUSTER_DRAWS})")
    results: list[list[float]] = [[] for _ in METRICS]
    zero_a, zero_b, zero_both = ([0] * len(METRICS) for _ in range(3))
    if enabled:
        # Same ordered pair of names for either requested direction, so that
        # reversing A and B mirrors the same resampled differences.
        name = json.dumps(sorted([segment_a, segment_b]), ensure_ascii=True)
        rng = random.Random(stable_seed(seed, "cohort_gap", name))
        for _ in range(replicates):
            a_total = b_total = ZERO
            for _ in range(len(clusters)):
                a, b = clusters[rng.randrange(len(clusters))]
                a_total, b_total = add(a_total, a), add(b_total, b)
            pa, pb = metric_pairs(a_total), metric_pairs(b_total)
            for i in enabled:
                (na, da), (nb, db) = pa[i], pb[i]
                zero_a[i] += not da
                zero_b[i] += not db
                zero_both[i] += not da and not db
                if da and db:
                    results[i].append(na / da - nb / db)

    output = {}
    for i, metric in enumerate(METRICS):
        (na, da), (nb, db) = pairs_a[i], pairs_b[i]
        va, vb = na / da if da else None, nb / db if db else None
        row = {
            "point_a": va, "point_b": vb,
            "difference_a_minus_b": va - vb if va is not None and vb is not None else None,
            "supporting_entities_a": support_a[i], "supporting_entities_b": support_b[i],
            "interval": None, "reason": reasons[i],
            "valid_replicates": None, "undefined_replicates": None,
            "undefined_a": None, "undefined_b": None, "undefined_both": None,
        }
        if i in enabled:
            values = sorted(results[i])
            row.update(valid_replicates=len(values), undefined_replicates=replicates-len(values),
                       undefined_a=zero_a[i], undefined_b=zero_b[i], undefined_both=zero_both[i])
            if len(values) < math.ceil(MIN_VALID_FRACTION * replicates):
                row["reason"] = "too_many_undefined_resamples"
            else:
                alpha = (1 - INTERVAL_LEVEL) / 2
                row["interval"] = {"lower": percentile(values, alpha),
                                   "upper": percentile(values, 1 - alpha)}
        output[metric] = row

    return {
        "protocol": {
            "segment_a": segment_a, "segment_b": segment_b,
            "threshold": threshold, "calibration_f1": cal_f1, "margin": margin,
            "sampling_frame": "all test entities including entities in neither requested segment",
            "sampling": "n test entity IDs with replacement, one shared sample for both segments",
            "estimand": "difference A-minus-B between observation-weighted ratios",
            "method": "conditional percentile bootstrap of jointly sampled differences",
            "confidence_level_nominal": INTERVAL_LEVEL,
            "replicates": replicates, "seed": seed,
            "min_segment_observations": min_segment,
            "min_supporting_entities": min_entities,
            "min_valid_resample_fraction": MIN_VALID_FRACTION,
            "cluster_draws_upper_bound": draw_count if enabled else 0,
        },
        "cohorts": {
            "all_test_entities": len(clusters),
            "observations_a": a_rows, "observations_b": b_rows,
            "entities_a": a_entities, "entities_b": b_entities,
            "shared_entities": shared,
            "neither_entities": len(clusters) - a_entities - b_entities + shared,
        },
        "metrics": output,
        "limitations": [
            "Caller must predeclare segments, settings and metrics before opening evaluation outcomes.",
            "Conditional on calibration-only threshold and fixed margin; no training or calibration uncertainty propagated.",
            "Whole-entity resampling preserves cross-segment dependence within an entity, not dependence across entities or time.",
            "Difference of observation-weighted ratios is not an average of per-entity differences, causal effect, or matched-pair analysis.",
            "An entity can contribute to one, both, or neither cohort; overlapping observations are not duplicated across segments.",
            "Undefined ratio in either cohort makes the contrast undefined for that draw; overlapping undefined counts are not additive.",
            "Count guards and nominal percentile intervals do not guarantee coverage, statistical power, privacy, fairness or deployment validity.",
            "Multiple contrasts or seven reported metrics are not corrected for multiplicity. No p-value or significance claim.",
            "Do not select or tune models, thresholds, margins or cohorts on this consumed window.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--segment-a", required=True)
    p.add_argument("--segment-b", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--margin", type=float, default=.12)
    p.add_argument("--min-segment", type=int, default=20)
    p.add_argument("--min-entities", type=int, default=20)
    p.add_argument("--replicates", type=int, default=1000)
    p.add_argument("--seed", type=int, default=142)
    args = p.parse_args(argv)
    try:
        result = cohort_gap(read_records(args.csv), args.segment_a, args.segment_b,
            margin=args.margin, min_segment=args.min_segment, min_entities=args.min_entities,
            replicates=args.replicates, seed=args.seed)
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as f:
            f.write(payload)
        return 0
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
