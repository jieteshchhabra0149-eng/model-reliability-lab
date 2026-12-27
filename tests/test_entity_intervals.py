import json
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import entity_intervals as m
import reliability as base

DEMO = ROOT / "examples" / "fictional_predictions.csv"
OLD_REPORT = ROOT / "examples" / "fictional_audit.json"
NEW_REPORT = ROOT / "examples" / "fictional_entity_intervals.json"
NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)


def example(split, entity, visit, label, score, segment="A"):
    return base.Record(split, NOW + timedelta(days=0 if split == "calibration" else 100,
                                                seconds=visit),
                       entity, segment, label, score, 0.)


def calibration():
    return [example("calibration", "cal-0", 0, 0, .1),
            example("calibration", "cal-1", 1, 1, .5)]


class CountAndBootstrap(unittest.TestCase):
    def test_point_ratios_match_base(self):
        rng = random.Random(44)
        test = [example("test", str(i//4), i, rng.randrange(2), rng.random())
                for i in range(120)]
        for threshold, margin in ((.5, .12), (.5, .0), (.9, .2), (1., 1.)):
            with self.subTest(threshold=threshold, margin=margin):
                clusters, _ = m.group_counts(test, threshold, margin)
                got = [n/d if d else None for n,d in m.metric_pairs(m.total_counts(clusters))]
                classification = base.classification(test, threshold)
                selective = base.selective(test, threshold, margin)
                expected = [classification[k] for k in m.METRICS[:5]] + [
                    selective["coverage"], selective["retained_metrics"]["accuracy"]]
                self.assertEqual(got, expected)

    def test_whole_clusters_not_rows(self):
        clusters = [(3,0,0,0,3,3), (0,1,0,0,1,0)]
        class Stub:
            def __init__(self): self.indices = iter([0,0])
            def randrange(self, n):
                assert n == 2
                return next(self.indices)
        self.assertEqual(m.draw_totals(clusters, Stub()), (6,0,0,0,6,6))
        values = m.cohort_intervals(clusters,1,2,1000,14)
        self.assertEqual(values["metrics"]["accuracy"]["point_estimate"], .75)
        self.assertEqual(values["metrics"]["accuracy"]["interval"], {"lower":0., "upper":1.})

    def test_replicating_each_entity_rows_preserves_intervals(self):
        # Same per-entity information, five exact replication bundles; a row
        # IID bootstrap would spuriously narrow intervals for the larger file.
        clusters = [(0,0,1,0,1,1)]*12 + [(0,1,0,0,1,0)]*8
        repeated = [tuple(5*x for x in c) for c in clusters]
        a = m.cohort_intervals(clusters,1,2,500,31)
        b = m.cohort_intervals(repeated,1,2,500,31)
        self.assertEqual(a["metrics"], b["metrics"])
        self.assertEqual((a["observations"], b["observations"]), (20,100))
        self.assertEqual((a["entities"], b["entities"]), (20,20))

    def test_percentile_exact_and_interpolated(self):
        self.assertEqual(m.percentile([.2,.4,.6],.5),.4)
        self.assertAlmostEqual(m.percentile([0.,1.],.025),.025)
        self.assertEqual(m.percentile([.4],.975),.4)

    def test_cohort_row_and_entity_support_are_distinct(self):
        group = [(0,0,100,0,100,100)]
        q = m.cohort_intervals(group,20,20,200,142)
        self.assertEqual(q["reason"], "below_minimum_entities")
        self.assertEqual(q["observations"],100)
        self.assertNotIn("metrics",q)
        q = m.cohort_intervals([(0,0,1,0,1,1)]*3,4,2,200,142)
        self.assertEqual(q["reason"],"below_minimum_observations")

    def test_denominator_support_does_not_hide_undefined_point(self):
        group = [(0,0,1,0,1,1)]*20 + [(1,0,0,0,1,1)]
        r = m.cohort_intervals(group,1,20,200,142)["metrics"]
        self.assertEqual(r["recall"]["supporting_entities"],1)
        self.assertEqual(r["recall"]["point_estimate"],1.)
        self.assertIsNone(r["recall"]["interval"])
        self.assertEqual(r["recall"]["reason"],"below_minimum_supporting_entities")
        self.assertIsNotNone(r["specificity"]["interval"])
        r = m.cohort_intervals([(0,0,1,0,0,0)]*20,1,20,200,142)["metrics"]
        self.assertIsNone(r["recall"]["point_estimate"])
        self.assertIsNone(r["retained_accuracy"]["point_estimate"])
        self.assertEqual(r["coverage"]["interval"],{"lower":0., "upper":0.})

    def test_excess_undefined_replicates_fail_closed(self):
        group = [(1,0,0,0,1,1)]*2 + [(0,0,1,0,1,1)]*50
        r = m.cohort_intervals(group,1,2,2000,142)["metrics"]["recall"]
        self.assertEqual(r["valid_replicates"]+r["undefined_replicates"],2000)
        self.assertGreater(r["undefined_replicates"],200)
        self.assertEqual(r["reason"], "too_many_undefined_resamples")
        self.assertIsNone(r["interval"])
        # Guard threshold is about independent entities with support, not rows.
        self.assertEqual(r["supporting_entities"],2)


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = base.read_records(DEMO)
        cls.baseline = json.loads(OLD_REPORT.read_text())

    def test_frozen_policy_and_existing_metrics_match_fixture(self):
        q = m.entity_interval_audit(self.rows, replicates=200)
        self.assertEqual(q["protocol"]["threshold"],self.baseline["protocol"]["threshold"])
        self.assertEqual(q["protocol"]["calibration_f1"],self.baseline["protocol"]["calibration_f1"])
        self.assertEqual(q["test_overall"]["entities"],100)
        self.assertEqual(q["test_overall"]["observations"],500)
        original = self.baseline["test"]
        for key in m.METRICS[:5]:
            self.assertEqual(q["test_overall"]["metrics"][key]["point_estimate"],
                             original["classification"][key])
        self.assertEqual(q["test_overall"]["metrics"]["coverage"]["point_estimate"],
                         original["selective"]["coverage"])
        for segment, values in q["test_segments"].items():
            for key in m.METRICS[:5]:
                self.assertEqual(values["metrics"][key]["point_estimate"],
                    original["segments"][segment]["metrics"][key])
        for _, group in [("overall",q["test_overall"]),*q["test_segments"].items()]:
            for name, values in group["metrics"].items():
                with self.subTest(name=name):
                    self.assertEqual(values["valid_replicates"]+values["undefined_replicates"],200)
                    self.assertTrue(0 <= values["interval"]["lower"] <= values["interval"]["upper"] <= 1)

    def test_input_order_invariant(self):
        shuffled = self.rows[:]
        random.Random(10).shuffle(shuffled)
        self.assertEqual(m.entity_interval_audit(self.rows,replicates=200),
                         m.entity_interval_audit(shuffled,replicates=200))

    def test_test_mutation_does_not_change_policy(self):
        changed = [replace(r,label=1-r.label,score=1-r.score) if r.split=="test" else r
                   for r in self.rows]
        a = m.entity_interval_audit(self.rows,replicates=200)
        b = m.entity_interval_audit(changed,replicates=200)
        for key in ("threshold","calibration_f1","margin","selection"):
            self.assertEqual(a["protocol"][key],b["protocol"][key])
        self.assertNotEqual(a["test_overall"],b["test_overall"])

    def test_segment_entity_overlap_keeps_overall_counts_unique(self):
        rows = calibration()+[example("test","x",0,1,.8,"A"),
            example("test","x",1,0,.1,"B"),example("test","y",2,0,.2,"A"),
            example("test","y",3,1,.7,"B")]
        q = m.entity_interval_audit(rows,min_segment=1,min_entities=2,replicates=200)
        self.assertEqual(q["test_overall"]["entities"],2)
        self.assertEqual(q["test_segments"]["A"]["entities"],2)
        self.assertEqual(q["test_segments"]["B"]["entities"],2)
        self.assertEqual(q["test_overall"]["metrics"]["accuracy"]["point_estimate"],1.)

    def test_work_cap_before_resampling(self):
        with patch.object(m,"MAX_CLUSTER_DRAWS",100),patch.object(m,"draw_totals") as draw:
            with self.assertRaisesRegex(ValueError,"work limit"):
                m.entity_interval_audit(self.rows,replicates=200)
            draw.assert_not_called()

    def test_invalid_parameters_and_leakage(self):
        for params in (dict(replicates=199),dict(replicates=5001),dict(min_entities=1),
                       dict(min_segment=0),dict(margin=float("nan")),dict(margin=1.1)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                m.entity_interval_audit(self.rows,**params)
        rows = calibration()+[example("test","cal-0",1,1,.8)]
        with self.assertRaisesRegex(ValueError,"entity leakage"):
            m.entity_interval_audit(rows,replicates=200)


class CommandLine(unittest.TestCase):
    def test_actual_entrypoint_and_frozen_artifact(self):
        script = ROOT / "entity_intervals.py"
        original_before = OLD_REPORT.read_bytes()
        data_before = DEMO.read_bytes()
        run = lambda *a: subprocess.run([sys.executable,str(script),*map(str,a)],
                                         capture_output=True,text=True)
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp) / "report.json"
            p = run(DEMO,"--output",dest)
            self.assertEqual(p.returncode,0,p.stderr)
            self.assertEqual(dest.read_bytes(),NEW_REPORT.read_bytes())
            self.assertEqual(run(DEMO,"--output",dest).returncode,2)
            self.assertEqual(dest.read_bytes(),NEW_REPORT.read_bytes())
            bad = Path(temp)/"bad.csv"; bad.write_text("invalid\n")
            absent = Path(temp)/"absent.json"
            self.assertEqual(run(bad,"--output",absent).returncode,2)
            self.assertFalse(absent.exists())
            self.assertEqual(run(DEMO,"--output",DEMO).returncode,2)
        self.assertEqual(OLD_REPORT.read_bytes(),original_before)
        self.assertEqual(DEMO.read_bytes(),data_before)


if __name__ == "__main__":
    unittest.main()
