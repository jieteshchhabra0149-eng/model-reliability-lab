import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from cohort_gap import cohort_gap
from reliability import FIELDS, Record, classification, choose_threshold


def fictional():
    t = datetime(2025, 1, 1, tzinfo=timezone.utc)
    rows = [
        Record("calibration", t, "train-0", "earlier", 0, .2, 0.),
        Record("calibration", t, "train-1", "earlier", 1, .8, 0.),
    ]
    start = t + timedelta(days=30)
    # Mixed correctness but identical A and B within every shared entity.
    for i in range(6):
        for j, segment in enumerate(("A", "B")):
            rows.append(Record("test", start+timedelta(minutes=j), str(i),
                               segment, i % 2, .9 if i % 3 else .1, 0.))
    rows.append(Record("test", start, "neither", "C", 1, .9, 0.))
    return rows


def unequal():
    rows = fictional()
    start = rows[-1].timestamp
    rows.extend([
        Record("test", start + timedelta(minutes=2), "0", "A", 1, .9, 0.),
        Record("test", start, "a-only", "A", 0, .9, 0.),
        Record("test", start, "b-only", "B", 1, .1, 0.),
    ])
    return rows


def run_gap(rows, a="A", b="B", **kwargs):
    opts = dict(min_segment=1, min_entities=2, replicates=200)
    opts.update(kwargs)
    return cohort_gap(rows, a, b, **opts)


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(dict(split=r.split, timestamp=r.timestamp.isoformat(),
                            entity_id=r.entity_id, segment=r.segment, label=r.label,
                            score=r.score, feature=r.feature))


class CohortGapTests(unittest.TestCase):
    def test_joint_identical_shared_entities_zero_interval(self):
        got = run_gap(fictional())
        self.assertEqual(got["cohorts"]["shared_entities"], 6)
        self.assertEqual(got["cohorts"]["neither_entities"], 1)
        self.assertEqual(got["protocol"]["cluster_draws_upper_bound"], 7*200)
        for metric in ("accuracy", "recall", "specificity", "f1", "coverage"):
            row = got["metrics"][metric]
            self.assertEqual(row["difference_a_minus_b"], 0)
            self.assertEqual(row["interval"], {"lower": 0., "upper": 0.})
            self.assertGreaterEqual(row["valid_replicates"], 180)

    def test_unequal_weights_point_parity_and_order_determinism(self):
        rows = unequal()
        got = run_gap(rows)
        threshold, _ = choose_threshold(rows[:2])
        for metric in ("accuracy", "precision", "recall", "specificity", "f1"):
            a = classification([r for r in rows if r.split=="test" and r.segment=="A"], threshold)[metric]
            b = classification([r for r in rows if r.split=="test" and r.segment=="B"], threshold)[metric]
            self.assertEqual(got["metrics"][metric]["point_a"], a)
            self.assertEqual(got["metrics"][metric]["point_b"], b)
            self.assertAlmostEqual(got["metrics"][metric]["difference_a_minus_b"], a-b)
        self.assertEqual(got, run_gap(list(reversed(rows))))

    def test_reverse_pair_mirrors_same_draws(self):
        rows = unequal()
        ab, ba = run_gap(rows), run_gap(rows, "B", "A")
        for metric, r in ab["metrics"].items():
            rev = ba["metrics"][metric]
            self.assertAlmostEqual(r["difference_a_minus_b"], -rev["difference_a_minus_b"])
            self.assertEqual(r["valid_replicates"], rev["valid_replicates"])
            self.assertEqual(r["undefined_a"], rev["undefined_b"])
            if r["interval"] is not None:
                self.assertAlmostEqual(r["interval"]["lower"], -rev["interval"]["upper"])
                self.assertAlmostEqual(r["interval"]["upper"], -rev["interval"]["lower"])

    def test_support_and_no_draws(self):
        out = run_gap(fictional(), min_entities=10)
        self.assertEqual(out["protocol"]["cluster_draws_upper_bound"], 0)
        self.assertEqual(out["metrics"]["accuracy"]["reason"], "below_minimum_segment_entities")
        self.assertIsNone(out["metrics"]["accuracy"]["interval"])
        self.assertEqual(out["metrics"]["accuracy"]["difference_a_minus_b"], 0)
        sparse = run_gap(fictional(), min_entities=4)
        self.assertEqual(sparse["metrics"]["recall"]["reason"], "below_minimum_supporting_entities")

    def test_undefined_both_counted_and_suppressed(self):
        rows = fictional()
        t = rows[-1].timestamp
        # 98 additional neither-segment entities; exactly two A positives and
        # exactly two B positives in disjoint entity IDs, while rows remain valid.
        rows = rows[:2]
        for i in range(2):
            rows.append(Record("test", t, f"a-{i}", "A", 1, .9, 0.))
            rows.append(Record("test", t, f"b-{i}", "B", 1, .9, 0.))
        for i in range(98):
            rows.append(Record("test", t, f"other-{i}", "C", 0, .1, 0.))
        m = run_gap(rows, replicates=1000)["metrics"]["recall"]
        self.assertEqual(m["undefined_replicates"], m["undefined_a"] + m["undefined_b"] - m["undefined_both"])
        self.assertLess(m["valid_replicates"], 900)
        self.assertEqual(m["reason"], "too_many_undefined_resamples")
        self.assertIsNone(m["interval"])

    def test_invalid_requests_and_work_cap(self):
        for a,b in (("A","A"),("A","missing"),("","B")):
            with self.assertRaises(ValueError):
                run_gap(fictional(), a,b)
        for kwargs in (dict(margin=math.nan),dict(replicates=199),dict(min_entities=1)):
            with self.assertRaises(ValueError):
                run_gap(fictional(), **kwargs)
        with patch("cohort_gap.MAX_CLUSTER_DRAWS", 1399):
            with self.assertRaisesRegex(ValueError, "work limit exceeded"):
                run_gap(fictional())

    def test_calibration_policy_unchanged_and_cli_protects_output(self):
        rows = unequal()
        changed = [r if r.split=="calibration" else Record(r.split, r.timestamp,
                   r.entity_id, r.segment, 1-r.label, 1-r.score, r.feature) for r in rows]
        self.assertEqual(run_gap(rows)["protocol"]["threshold"], run_gap(changed)["protocol"]["threshold"])
        with tempfile.TemporaryDirectory() as td:
            inp, out = Path(td)/"input.csv", Path(td)/"out.json"
            write_rows(inp, rows)
            cmd = [sys.executable, "cohort_gap.py", str(inp), "--segment-a","A","--segment-b","B",
                   "--output",str(out),"--min-segment","1","--min-entities","2","--replicates","200"]
            p = subprocess.run(cmd, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr.decode())
            self.assertEqual(json.loads(out.read_text()), run_gap(rows))
            old = out.read_bytes()
            self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
            self.assertEqual(old, out.read_bytes())


if __name__ == "__main__":
    unittest.main()
