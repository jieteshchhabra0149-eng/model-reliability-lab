import csv
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reliability as m

BASE = datetime(2025, 1, 1, tzinfo=timezone.utc)
SCRIPT = Path(m.__file__).resolve()
def row(label, score, i, split="calibration", entity=None, segment="A", feature=0.0):
    return m.Record(split, BASE + timedelta(days=i + (100 if split == "test" else 0)),
                    entity or f"{split}-{i}", segment, label, score, feature)


class Metrics(unittest.TestCase):
    def test_confusion_and_f1(self):
        r = [row(1,.8,0), row(1,.2,1), row(0,.9,2), row(0,.1,3)]
        self.assertEqual(m.classification(r,.5)["f1"], .5)
        self.assertEqual(m.classification(r,.5)["specificity"], .5)
        self.assertEqual(m.classification(r,.5)["accuracy"], .5)
        self.assertEqual(m.classification(r,.5)["fp"], 1)

    def test_undefined_denominators(self):
        r = [row(0,.1,0)]
        q = m.classification(r,.5)
        for k in ("recall","precision","f1"):
            self.assertIsNone(q[k])
        self.assertIsNone(m.rank_auc(r))
        self.assertIsNone(m.classification([], .5)["accuracy"])

    def test_auc_ranks_and_ties(self):
        self.assertEqual(m.rank_auc([row(1,.8,0), row(0,.1,1)]), 1)
        self.assertEqual(m.rank_auc([row(1,.2,0), row(0,.8,1)]), 0)
        self.assertEqual(m.rank_auc([row(1,.8,0), row(0,.8,1)]), .5)
        self.assertEqual(m.rank_auc([row(1,.8,0), row(1,.2,1), row(0,.2,2),row(0,.5,3)]), .625)

    def test_calibration_bin_endpoints(self):
        r=[row(0,0,0),row(1,1,1)]
        q=m.calibration_metrics(r,2)
        self.assertEqual(q["brier"],0); self.assertEqual(q["probability_ece"],0)
        self.assertEqual([b["n"] for b in q["bins"]],[1,1])
        q=m.calibration_metrics([row(1,0,0),row(0,1,1)],4)
        self.assertEqual(q["brier"],1); self.assertEqual(q["probability_ece"],1)
        self.assertEqual(q["bins"][1]["mean_score"],None)
        self.assertTrue(math.isfinite(q["log_loss_clipped_at_1e-15"]))

    def test_threshold_matches_brute_force(self):
        rng=random.Random(17)
        for _ in range(50):
            labels = [0,1] + [rng.randrange(2) for k in range(20)]
            r=[row(y,rng.randrange(0,6)/5,i) for i,y in enumerate(labels)]
            values = [math.nextafter(1, math.inf)] + [z.score for z in r]
            brute=max((m.classification(r,t)["f1"] or 0,t) for t in values)
            t,f=m.choose_threshold(r)
            self.assertEqual((f,t),brute)

    def test_selective_all_abstain(self):
        r=[row(0,.4,0),row(1,.5,1)]
        q=m.selective(r,.5,.2)
        self.assertEqual(q["coverage"],0)
        self.assertEqual(q["abstained"],2)
        self.assertIsNone(q["retained_metrics"]["accuracy"])

    def test_coverage_boundary(self):
        r=[row(0,0,0),row(1,1,1),row(1,.5,2)]
        self.assertEqual(m.selective(r,.5,.5)["retained"], 2)
        self.assertEqual(m.selective(r,.5,0)["coverage"],1)

    def test_ks(self):
        self.assertEqual(m.ks_distance([1,2],[1,2]),0)
        self.assertEqual(m.ks_distance([1,2],[3,4]),1)
        self.assertEqual(m.ks_distance([0,0,1],[0,1,1]),1/3)
        with self.assertRaises(ValueError): m.ks_distance([], [1])


class Protocol(unittest.TestCase):
    def setUp(self):
        self.rows = [row(0,.1,0),row(1,.8,1),row(0,.2,0,"test"),row(1,.9,1,"test")]
    def test_temporal_and_entity(self):
        cal,test=m.verify_split(self.rows)
        self.assertEqual((len(cal),len(test)),(2,2))
        with self.assertRaisesRegex(ValueError,"entity leakage"):
            m.verify_split(self.rows[:2]+[replace(self.rows[2],entity_id=cal[0].entity_id), self.rows[3]])
        with self.assertRaisesRegex(ValueError,"temporal leakage"):
            m.verify_split(self.rows[:2]+[replace(self.rows[2],timestamp=cal[-1].timestamp), self.rows[3]])
    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError,"duplicate"): m.verify_split(self.rows + [self.rows[0]])
    def test_calibration_classes_and_required_split(self):
        with self.assertRaisesRegex(ValueError,"both classes"): m.verify_split(self.rows[1:])
        with self.assertRaisesRegex(ValueError,"both calibration and test"): m.verify_split(self.rows[:2])
    def test_test_label_flip_cannot_change_policy(self):
        a=m.audit(self.rows)
        b=m.audit(self.rows[:2]+[replace(r,label=1-r.label, score=1-r.score) for r in self.rows[2:]])
        self.assertEqual(a["protocol"],b["protocol"])
        self.assertNotEqual(a["test"],b["test"])
    def test_rare_segment_suppressed(self):
        q=m.audit(self.rows,min_segment=3)
        self.assertFalse(q["test"]["segments"]["A"]["reported"])
        self.assertNotIn("metrics",q["test"]["segments"]["A"])
    def test_invalid_params(self):
        for args in (dict(bins=1), dict(bins=51),dict(margin=float("nan")),dict(margin=-1),dict(min_segment=0)):
            with self.subTest(args=args), self.assertRaises(ValueError): m.audit(self.rows,**args)


class InputsAndCLI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.dir=Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.data=self.dir/"demo.csv"
        m.generate_demo(self.data)
    def mutate(self, field, value):
        with self.data.open(newline="") as f:
            records=list(csv.DictReader(f))
        records[0][field]=value
        with self.data.open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=m.FIELDS);w.writeheader();w.writerows(records)
    def test_demo_reproducible(self):
        clone=self.dir/"clone.csv"; m.generate_demo(clone)
        self.assertEqual(self.data.read_bytes(),clone.read_bytes())
        r=m.read_records(self.data)
        self.assertEqual(len(r),900)
        self.assertEqual(m.audit(r)["protocol"]["entity_overlap"],0)
        self.assertAlmostEqual(m.audit(r)["drift"]["feature_ks"],0.3395)
    def test_invalid_score_nan_and_outside(self):
        for value in ("nan","1.1","-1","inf"):
            self.mutate("score",value)
            with self.subTest(value=value),self.assertRaisesRegex(ValueError,"score"):
                m.read_records(self.data)
    def test_invalid_feature(self):
        self.mutate("feature","-inf")
        with self.assertRaisesRegex(ValueError,"feature"): m.read_records(self.data)
    def test_invalid_label(self):
        self.mutate("label","yes")
        with self.assertRaisesRegex(ValueError,"label"): m.read_records(self.data)
    def test_invalid_timestamp(self):
        self.mutate("timestamp","2025-01-01")
        with self.assertRaisesRegex(ValueError,"timezone"): m.read_records(self.data)
    def test_invalid_entity_and_split(self):
        self.mutate("entity_id","  ")
        with self.assertRaisesRegex(ValueError,"entity_id"):m.read_records(self.data)
    def test_malformed_header(self):
        self.data.write_text("split,timestamp\ncalibration,2025\n")
        with self.assertRaisesRegex(ValueError,"exact columns"):m.read_records(self.data)
    def test_cli_real_entrypoint_and_exclusive_outputs(self):
        generated=self.dir/"real.csv";output=self.dir/"report.json"
        run=lambda *args: subprocess.run([sys.executable,str(SCRIPT),*map(str,args)],capture_output=True,text=True)
        self.assertEqual(run("demo",generated).returncode,0)
        self.assertEqual(run("audit",generated,"--output",output).returncode,0)
        payload=output.read_bytes()
        self.assertEqual(json.loads(payload)["test"]["classification"]["n"],500)
        self.assertEqual(run("audit",generated,"--output",output).returncode,2)
        self.assertEqual(output.read_bytes(),payload)
        self.assertEqual(run("demo",generated).returncode,2)
        self.assertEqual(generated.read_bytes(),self.data.read_bytes())
    def test_cli_rejects_bad_csv_without_creating_output(self):
        self.mutate("score","nan")
        dest=self.dir/"no-report.json"
        p=subprocess.run([sys.executable,str(SCRIPT),"audit",str(self.data),"--output",str(dest)],capture_output=True)
        self.assertEqual(p.returncode,2)
        self.assertFalse(dest.exists())


if __name__=="__main__":
    unittest.main()
