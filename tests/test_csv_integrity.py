"""Regression tests for strict CSV parsing through both real CLI entrypoints."""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reliability

HEADER = "split,timestamp,entity_id,segment,label,score,feature\n"
ROWS = (
    "calibration,2025-01-01T00:00:00+00:00,c0,A,0,.1,.2\n"
    "calibration,2025-01-02T00:00:00+00:00,c1,A,1,.9,.3\n"
    "test,2025-02-01T00:00:00+00:00,t0,A,0,.2,.4\n"
)
LAST_PREFIX = "test,2025-02-02T00:00:00+00:00,t1,A,1,.8,"


class StrictCSVTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)

    def exercise(self, final_field, expected_success):
        source = self.folder / "input.csv"
        source.write_text(HEADER + ROWS + LAST_PREFIX + final_field, encoding="utf-8")
        before = source.read_bytes()
        for name, args in (
            ("audit", ["reliability.py", "audit", str(source)]),
            ("intervals", ["entity_intervals.py", str(source), "--replicates", "200"]),
        ):
            with self.subTest(cli=name, field=final_field):
                dest = self.folder / (name+".json")
                p = subprocess.run([sys.executable, str(ROOT/args[0]), *args[1:], "--output", str(dest)],
                                   capture_output=True, text=True)
                if expected_success:
                    self.assertEqual(p.returncode, 0, p.stderr)
                    self.assertTrue(dest.exists())
                else:
                    self.assertEqual(p.returncode, 2)
                    self.assertIn("error:", p.stderr)
                    self.assertFalse(dest.exists())
                self.assertEqual(source.read_bytes(), before)

    def test_truncated_final_quote_rejected(self):
        self.exercise('"0.5', expected_success=False)

    def test_missing_quote_with_trailing_newline_rejected(self):
        self.exercise('"0.5\n', expected_success=False)

    def test_junk_after_closing_quote_rejected(self):
        # Old csv default joined 0. and 5, silently turning malformed syntax
        # into a finite numeric feature value.
        self.exercise('"0."5\n', expected_success=False)

    def test_valid_quoted_number_without_trailing_newline(self):
        self.exercise('"0.5"', expected_success=True)

    def test_legal_newline_inside_quoted_segment(self):
        source = self.folder / "multiline.csv"
        text = HEADER + ROWS + LAST_PREFIX + '"0.5"\n'
        source.write_text(text.replace("t1,A,", 't1,"cohort\nA",'), encoding="utf-8")
        records = reliability.read_records(source)
        self.assertEqual(records[-1].segment, 'cohort\nA')
        for name, args in (
            ("audit", ["reliability.py", "audit", str(source)]),
            ("intervals", ["entity_intervals.py", str(source), "--replicates", "200"]),
        ):
            with self.subTest(cli=name):
                output = self.folder / (name+".json")
                p = subprocess.run([sys.executable, str(ROOT/args[0]), *args[1:], "--output", str(output)],
                                   capture_output=True, text=True)
                self.assertEqual(p.returncode, 0, p.stderr)
                self.assertTrue(output.exists())

    def test_legal_escaped_quotes_in_text(self):
        source = self.folder / "quoted.csv"
        text = HEADER + ROWS + LAST_PREFIX + '"0.5"\n'
        source.write_text(text.replace("t1,A,", 't1,"cohort ""A""",'), encoding="utf-8")
        records = reliability.read_records(source)
        self.assertEqual(records[-1].segment, 'cohort "A"')
        self.assertEqual(records[-1].feature, .5)


if __name__ == "__main__":
    unittest.main()
