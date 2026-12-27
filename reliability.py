"""Audit precomputed binary predictions, without fitting models or retuning test data.

Designed as a transparent, dependency-free teaching/portfolio tool.
AI-assisted development; synthetic demonstration only.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Iterable

FIELDS = ["split", "timestamp", "entity_id", "segment", "label", "score", "feature"]
SPLITS = ("calibration", "test")
MAX_ROWS = 200_000


@dataclass(frozen=True)
class Record:
    split: str
    timestamp: datetime
    entity_id: str
    segment: str
    label: int
    score: float
    feature: float


def finite(value: str, name: str) -> float:
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite {name}")
    return number


def read_records(path: Path) -> list[Record]:
    """Require exact named columns; reject missing, extra, or malformed data."""
    records = []
    with path.open(newline="", encoding="utf-8") as handle:
        # Fail closed on truncated quoted fields and invalid quote closures.
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"expected exact columns: {','.join(FIELDS)}")
        for line, raw in enumerate(reader, 2):
            if line > MAX_ROWS + 1:
                raise ValueError("row limit exceeded")
            try:
                if None in raw or any(v is None for v in raw.values()):
                    raise ValueError("wrong number of fields")
                if any(len(v) > 500 for v in raw.values()):
                    raise ValueError("field length exceeds 500")
                split, entity, segment = (raw[k] for k in ("split", "entity_id", "segment"))
                if split not in SPLITS or not entity.strip() or not segment.strip():
                    raise ValueError("invalid split, entity_id, or segment")
                if entity != entity.strip() or segment != segment.strip():
                    raise ValueError("surrounding whitespace in identifiers")
                when = datetime.fromisoformat(raw["timestamp"].replace("Z", "+00:00"))
                if when.tzinfo is None:
                    raise ValueError("timestamp must have explicit timezone")
                when = when.astimezone(timezone.utc)
                if raw["label"] not in ("0", "1"):
                    raise ValueError("label must be 0 or 1")
                score = finite(raw["score"], "score")
                if not 0 <= score <= 1:
                    raise ValueError("score must lie in [0, 1]")
                feature = finite(raw["feature"], "feature")
                records.append(Record(split, when, entity, segment, int(raw["label"]), score, feature))
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"CSV line {line}: {exc}") from exc
    verify_split(records)
    return records


def verify_split(rows: Iterable[Record]) -> tuple[list[Record], list[Record]]:
    groups = {split: [] for split in SPLITS}
    seen = set()
    for row in rows:
        if row.split not in groups:
            raise ValueError("unknown split")
        key = (row.entity_id, row.timestamp)
        if key in seen:
            raise ValueError("duplicate entity/timestamp")
        seen.add(key)
        groups[row.split].append(row)
    cal, test = (groups[split] for split in SPLITS)
    if not cal or not test:
        raise ValueError("both calibration and test splits required")
    if {r.entity_id for r in cal} & {r.entity_id for r in test}:
        raise ValueError("entity leakage: calibration and test share entity IDs")
    if max(r.timestamp for r in cal) >= min(r.timestamp for r in test):
        raise ValueError("temporal leakage: calibration must strictly precede test")
    if {r.label for r in cal} != {0, 1}:
        raise ValueError("calibration must contain both classes")
    return cal, test


def ratio(n: int | float, d: int | float) -> float | None:
    return n / d if d else None


def classification(rows: list[Record], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for row in rows:
        positive = row.score >= threshold
        if positive and row.label:
            tp += 1
        elif positive:
            fp += 1
        elif row.label:
            fn += 1
        else:
            tn += 1
    return {"n": len(rows), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "accuracy": ratio(tp + tn, len(rows)), "precision": ratio(tp, tp + fp),
            "recall": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "positive_rate": ratio(tp + fn, len(rows)),
            "predicted_positive_rate": ratio(tp + fp, len(rows))}


def rank_auc(rows: list[Record]) -> float | None:
    """Tie-aware Mann-Whitney ROC AUC, O(n log n)."""
    positives = sum(r.label for r in rows)
    negatives = len(rows) - positives
    if not positives or not negatives:
        return None
    sorted_rows = sorted(rows, key=lambda r: r.score)
    total = 0.0
    start = 0
    while start < len(sorted_rows):
        end = start + 1
        while end < len(sorted_rows) and sorted_rows[end].score == sorted_rows[start].score:
            end += 1
        avg_rank = (start + 1 + end) / 2
        total += avg_rank * sum(r.label for r in sorted_rows[start:end])
        start = end
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def choose_threshold(cal: list[Record]) -> tuple[float, float]:
    """F1 over observed score groups on calibration only; higher threshold wins ties.

    Include an all-negative sentinel >1; minimum observed score yields all-positive.
    Walk sorted score groups rather than evaluating O(n^2) candidates.
    """
    total_positive = sum(r.label for r in cal)
    counts = Counter()
    pos_counts = Counter()
    for row in cal:
        counts[row.score] += 1
        pos_counts[row.score] += row.label
    best_threshold, best_f1 = math.nextafter(1.0, math.inf), 0.0
    tp = fp = 0
    for score in sorted(counts, reverse=True):
        tp += pos_counts[score]
        fp += counts[score] - pos_counts[score]
        f1 = ratio(2 * tp, tp + fp + total_positive) or 0.0
        if f1 > best_f1:
            best_threshold, best_f1 = score, f1
    return best_threshold, best_f1


def calibration_metrics(rows: list[Record], bins: int) -> dict:
    """Positive-class probability ECE with equal-width bins (not top-label ECE)."""
    if not rows:
        raise ValueError("calibration metrics require observations")
    bucket = [[] for _ in range(bins)]
    for row in rows:
        bucket[min(bins - 1, int(row.score * bins))].append(row)
    ece = 0.0
    detail = []
    for i, items in enumerate(bucket):
        mean_score = ratio(sum(r.score for r in items), len(items))
        mean_outcome = ratio(sum(r.label for r in items), len(items))
        if items:
            ece += len(items) / len(rows) * abs(mean_score - mean_outcome)
        detail.append({"low": i / bins, "high": (i + 1) / bins, "n": len(items),
                       "mean_score": mean_score, "observed_rate": mean_outcome})
    eps = 1e-15
    logloss = -sum(r.label * math.log(max(eps, r.score)) +
                   (1 - r.label) * math.log(max(eps, 1-r.score)) for r in rows) / len(rows)
    return {"brier": sum((r.score-r.label)**2 for r in rows)/len(rows),
            "log_loss_clipped_at_1e-15": logloss, "probability_ece": ece, "bins": detail}


def selective(rows: list[Record], threshold: float, margin: float) -> dict:
    # Distance from decision boundary, not a probability of being correct.
    accepted = [r for r in rows if abs(r.score - threshold) >= margin]
    rejected = len(rows) - len(accepted)
    return {"margin": margin, "retained": len(accepted), "abstained": rejected,
            "coverage": ratio(len(accepted), len(rows)), "retained_metrics": classification(accepted, threshold)}


def ks_distance(a: list[float], b: list[float]) -> float:
    """Exact empirical KS maximum CDF difference, no p-value or causal claim."""
    if not a or not b:
        raise ValueError("KS requires two nonempty samples")
    a, b = sorted(a), sorted(b)
    i = j = 0
    maximum = 0.0
    while i < len(a) or j < len(b):
        v = min(a[i] if i < len(a) else math.inf, b[j] if j < len(b) else math.inf)
        while i < len(a) and a[i] <= v:
            i += 1
        while j < len(b) and b[j] <= v:
            j += 1
        maximum = max(maximum, abs(i / len(a) - j / len(b)))
    return maximum


def describe(rows: list[Record], threshold: float, bins: int, margin: float, min_segment: int) -> dict:
    segments = defaultdict(list)
    for row in rows:
        segments[row.segment].append(row)
    return {"classification": classification(rows, threshold), "auc": rank_auc(rows),
            "calibration": calibration_metrics(rows, bins), "selective": selective(rows, threshold, margin),
            "segments": {name: ({"n": len(subset), "reported": False, "reason": "below minimum segment count"}
                                if len(subset) < min_segment else
                                {"n": len(subset), "reported": True, "metrics": classification(subset, threshold),
                                 "auc": rank_auc(subset), "selective": selective(subset, threshold, margin)})
                         for name, subset in sorted(segments.items())}}


def audit(rows: list[Record], bins: int = 10, margin: float = 0.12, min_segment: int = 20) -> dict:
    if not 2 <= bins <= 50 or not math.isfinite(margin) or not 0 <= margin <= 1 or min_segment < 1:
        raise ValueError("invalid bins, margin or min-segment")
    cal, test = verify_split(rows)
    threshold, objective = choose_threshold(cal)
    return {"protocol": {"threshold": threshold, "calibration_f1": objective,
             "selection": "maximize calibration F1; higher threshold breaks ties",
             "margin_selection": "fixed user-specified distance from threshold, not tuned on test",
             "calibration_end_utc": max(r.timestamp for r in cal).isoformat(),
             "test_start_utc": min(r.timestamp for r in test).isoformat(),
             "calibration_entities": len({r.entity_id for r in cal}),
             "test_entities": len({r.entity_id for r in test}),
             "entity_overlap": 0, "min_segment_count": min_segment, "ece_bins": bins},
            "calibration": describe(cal, threshold, bins, margin, min_segment),
            "test": describe(test, threshold, bins, margin, min_segment),
            "drift": {"feature_ks": ks_distance([r.feature for r in cal], [r.feature for r in test]),
                      "score_ks": ks_distance([r.score for r in cal], [r.score for r in test]),
                      "prevalence_delta": sum(r.label for r in test)/len(test) - sum(r.label for r in cal)/len(cal)},
            "limitations": ["Checks only supplied predictions and split IDs; cannot prove training-data provenance or eliminate leakage upstream.",
                            "Repeated samples by entity are correlated; no IID significance tests or confidence guarantees.",
                            "Probability calibration, margin selection, drift and segment metrics are descriptive, not production guarantees.",
                            "A small ECE is bin-dependent; a small KS statistic does not prove absence of drift.",
                            "Test data must remain untouched for future tuning; create a fresh evaluation window for revised policies."]}


def sigmoid(x: float) -> float:
    return 1/(1+math.exp(-x))


def generate_demo(path: Path, seed: int = 142) -> None:
    """Fictional temporally separated cohorts with score and covariate shift."""
    rng = random.Random(seed)
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for split, n_entities, day_offset in [("calibration", 80, 0), ("test", 100, 120)]:
            for entity in range(n_entities):
                shared = rng.gauss(0, 0.55)
                segment = "cohort-B" if rng.random() < (0.25 if split == "calibration" else 0.4) else "cohort-A"
                for visit in range(5):
                    feature = rng.gauss(0 if split == "calibration" else 0.8, 1)
                    actual = sigmoid(1.4*feature + shared - 0.6 + (0.7 if segment == "cohort-B" and split == "test" else 0))
                    target = int(rng.random() < actual)
                    score = sigmoid(2.1*feature - 0.3 + rng.gauss(0, 0.5))
                    writer.writerow(dict(split=split, timestamp=(start+timedelta(days=day_offset+entity, minutes=visit)).isoformat(),
                        entity_id=f"{split}-{entity:04d}", segment=segment, label=target, score=f"{score:.9f}", feature=f"{feature:.9f}"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="generate reproducible fictional data, new file only")
    demo.add_argument("csv", type=Path)
    demo.add_argument("--seed", type=int, default=142)
    check = sub.add_parser("audit", help="validate partitions and audit precomputed scores")
    check.add_argument("csv", type=Path)
    check.add_argument("--output", type=Path, required=True)
    check.add_argument("--bins", type=int, default=10)
    check.add_argument("--margin", type=float, default=.12)
    check.add_argument("--min-segment", type=int, default=20)
    args = parser.parse_args(argv)
    try:
        if args.action == "demo":
            generate_demo(args.csv, args.seed)
        else:
            report = audit(read_records(args.csv), args.bins, args.margin, args.min_segment)
            # Exclusive create protects source/previous reports, including symlink aliases.
            payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
            with args.output.open("x", encoding="utf-8") as handle:
                handle.write(payload)
        return 0
    except (OSError, ValueError, csv.Error, OverflowError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
