"""Optional test-only entity-cluster bootstrap for frozen binary predictions.

This is an AI-assisted educational diagnostic. The original descriptive audit
remains unchanged; no model fitting, threshold retuning or IID-row resampling.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

from reliability import Record, choose_threshold, read_records, verify_split

# Counts: TP, FP, TN, FN, retained observations, correct retained observations.
Counts = tuple[int, int, int, int, int, int]
METRICS = ("accuracy", "precision", "recall", "specificity", "f1",
           "coverage", "retained_accuracy")
ZERO: Counts = (0, 0, 0, 0, 0, 0)
MAX_CLUSTER_DRAWS = 5_000_000
MAX_SEGMENTS = 1_000
INTERVAL_LEVEL = 0.95
MIN_VALID_FRACTION = 0.9


def add(a: Counts, b: Counts) -> Counts:
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3],
            a[4]+b[4], a[5]+b[5])


def row_counts(row: Record, threshold: float, margin: float) -> Counts:
    predicted = row.score >= threshold
    retained = abs(row.score-threshold) >= margin
    correct = predicted == bool(row.label)
    return (int(predicted and row.label == 1),
            int(predicted and row.label == 0),
            int(not predicted and row.label == 0),
            int(not predicted and row.label == 1),
            int(retained), int(retained and correct))


def metric_pairs(counts: Counts) -> tuple[tuple[int, int], ...]:
    tp, fp, tn, fn, retained, retained_correct = counts
    n = tp+fp+tn+fn
    return ((tp+tn, n), (tp, tp+fp), (tp, tp+fn), (tn, tn+fp),
            (2*tp, 2*tp+fp+fn), (retained, n),
            (retained_correct, retained))


def total_counts(clusters: list[Counts]) -> Counts:
    total = ZERO
    for cluster in clusters:
        total = add(total, cluster)
    return total


def group_counts(rows: list[Record], threshold: float, margin: float
                 ) -> tuple[list[Counts], dict[str, list[Counts]]]:
    """Summarize whole-entity observation bundles; order independent of CSV."""
    overall: dict[str, Counts] = {}
    segments: dict[str, dict[str, Counts]] = defaultdict(dict)
    for row in rows:
        counts = row_counts(row, threshold, margin)
        overall[row.entity_id] = add(overall.get(row.entity_id, ZERO), counts)
        segment = segments[row.segment]
        segment[row.entity_id] = add(segment.get(row.entity_id, ZERO), counts)
        if len(segments) > MAX_SEGMENTS:
            raise ValueError(f"too many segments for interval audit (limit {MAX_SEGMENTS})")
    return ([overall[key] for key in sorted(overall)],
            {name: [by_entity[key] for key in sorted(by_entity)]
             for name, by_entity in sorted(segments.items())})


def percentile(sorted_values: list[float], q: float) -> float:
    """Linearly interpolate between adjacent order statistics (type 7)."""
    position = (len(sorted_values)-1)*q
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (position-low)*(sorted_values[high]-sorted_values[low])


def draw_totals(clusters: list[Counts], rng: random.Random) -> Counts:
    """Draw exactly n whole clusters with replacement; unequal sizes retained."""
    total = ZERO
    for _ in range(len(clusters)):
        total = add(total, clusters[rng.randrange(len(clusters))])
    return total


def cohort_info(clusters: list[Counts], min_rows: int, min_entities: int) -> dict:
    total = total_counts(clusters)
    n = sum(total[:4])
    count = len(clusters)
    reason = None
    if n < min_rows:
        reason = "below_minimum_observations"
    elif count < min_entities:
        reason = "below_minimum_entities"
    return {"observations": n, "entities": count, "eligible": reason is None,
            "reason": reason}


def stable_seed(seed: int, domain: str, name: str = "") -> int:
    # Independent deterministic streams per cohort, no Python process hashes.
    material = json.dumps([seed, domain, name], ensure_ascii=True).encode()
    return int.from_bytes(hashlib.sha256(material).digest(), "big")


def cohort_intervals(clusters: list[Counts], min_rows: int, min_entities: int,
                     replicates: int, seed: int) -> dict:
    info = cohort_info(clusters, min_rows, min_entities)
    if not info["eligible"]:
        return info
    pairs = metric_pairs(total_counts(clusters))
    supports = [0] * len(METRICS)
    for cluster in clusters:
        for i, (_, denominator) in enumerate(metric_pairs(cluster)):
            supports[i] += denominator > 0
    enabled = [i for i, count in enumerate(supports) if count >= min_entities]
    distributions: list[list[float]] = [[] for _ in METRICS]
    if enabled:
        rng = random.Random(seed)
        for _ in range(replicates):
            sample = metric_pairs(draw_totals(clusters, rng))
            for i in enabled:
                numerator, denominator = sample[i]
                if denominator:
                    distributions[i].append(numerator/denominator)

    output = {}
    for i, name in enumerate(METRICS):
        numerator, denominator = pairs[i]
        point = numerator/denominator if denominator else None
        row = {"point_estimate": point, "supporting_entities": supports[i],
               "interval": None}
        if i not in enabled:
            row.update(reason="below_minimum_supporting_entities",
                       valid_replicates=None, undefined_replicates=None)
        else:
            values = distributions[i]
            row.update(valid_replicates=len(values), undefined_replicates=replicates-len(values))
            if len(values) < math.ceil(MIN_VALID_FRACTION*replicates):
                row["reason"] = "too_many_undefined_resamples"
            else:
                values.sort()
                alpha = (1-INTERVAL_LEVEL)/2
                row.update(interval={"lower": percentile(values, alpha),
                                     "upper": percentile(values, 1-alpha)}, reason=None)
        output[name] = row
    info["metrics"] = output
    return info


def entity_interval_audit(rows: list[Record], *, margin: float = .12,
                          min_segment: int = 20, min_entities: int = 20,
                          replicates: int = 1000, seed: int = 142) -> dict:
    if (not math.isfinite(margin) or not 0 <= margin <= 1 or min_segment < 1
            or min_entities < 2 or not 200 <= replicates <= 5000):
        raise ValueError("margin must be [0,1], min-segment >=1, min-entities >=2, "
                         "replicates 200..5000")
    calibration, test = verify_split(rows)
    threshold, calibration_f1 = choose_threshold(calibration)
    overall, segments = group_counts(test, threshold, margin)
    # Guard runtime before sampling; each group's eligible cluster count is
    # charged even if some of its ratios ultimately lack enough support.
    draws = replicates * sum(len(clusters) for clusters, min_rows in
        [(overall, 1), *((group, min_segment) for group in segments.values())]
        if cohort_info(clusters, min_rows, min_entities)["eligible"])
    if draws > MAX_CLUSTER_DRAWS:
        raise ValueError(f"bootstrap work limit exceeded ({draws} cluster draws; "
                         f"limit {MAX_CLUSTER_DRAWS}); reduce replicates or audit a smaller window")
    return {
        "protocol": {
            "threshold": threshold,
            "calibration_f1": calibration_f1,
            "margin": margin,
            "selection": "same calibration-only F1 policy as descriptive audit; frozen for all replicates",
            "calibration_entities": len({r.entity_id for r in calibration}),
            "test_entities": len(overall),
            "window_start_utc": min(r.timestamp for r in test).isoformat(),
            "window_end_utc": max(r.timestamp for r in test).isoformat(),
            "sampling": "n test entities with replacement; all observations per drawn entity retained",
            "cohort_sampling": "independent streams, each segment's entities sampled within segment",
            "estimand": "observation-weighted ratio, not average per-entity ratio",
            "confidence_level_nominal": INTERVAL_LEVEL,
            "method": "conditional percentile bootstrap; linear interpolation; undefined draws excluded",
            "replicates": replicates,
            "seed": seed,
            "min_segment_observations": min_segment,
            "min_supporting_entities": min_entities,
            "min_valid_resample_fraction": MIN_VALID_FRACTION,
            "cluster_draws_upper_bound": draws,
        },
        "test_overall": cohort_intervals(overall, 1, min_entities, replicates,
                                          stable_seed(seed, "overall")),
        "test_segments": {name: cohort_intervals(clusters, min_segment, min_entities, replicates,
                                                  stable_seed(seed, "segment", name))
                          for name, clusters in segments.items()},
        "limitations": [
            "Conditional on the already selected calibration policy and fixed margin; calibration/model-selection uncertainty is not propagated.",
            "Resampling treats test entities as independent draws; cross-entity/time dependence and future distribution shift may invalidate coverage.",
            "Percentile intervals are finite-sample descriptive uncertainty estimates, not guaranteed 95% coverage, p-values, or deployment/fairness guarantees.",
            "Support guards count distinct entities with nonzero ratio denominators; they are not proof of privacy, representativeness or statistical power.",
            "Separate segment intervals are marginal; entities may appear in multiple segments, so do not treat these intervals as intervals for cohort differences.",
            "Undefined resample ratios are excluded and counted; coverage may be misleading under rare events or small supports.",
            "Decision policy and interval settings are fixed before resampling; support is checked descriptively. Do not tune based on this test output.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=.12)
    parser.add_argument("--min-segment", type=int, default=20)
    parser.add_argument("--min-entities", type=int, default=20)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=142)
    args = parser.parse_args(argv)
    try:
        report = entity_interval_audit(read_records(args.csv), margin=args.margin,
            min_segment=args.min_segment, min_entities=args.min_entities,
            replicates=args.replicates, seed=args.seed)
        payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(payload)
        return 0
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
