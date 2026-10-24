"""Statistical checks using small, independently calculable examples."""
import json
import tempfile
import unittest
from pathlib import Path
import evaluate as ev


class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self):
        m = ev.metrics([(0,0),(0,0),(1,1),(1,1)])
        self.assertEqual(m['brier'],0)
        self.assertEqual(m['auc'],1)
        self.assertEqual(m['ece']['10'],0)
        self.assertEqual(m['bins']['10'][-1]['n'],2)

    def test_constant_probability_and_boundary_ties(self):
        rows = [(.5,0),(.5,0),(.5,1),(.5,1)]
        m = ev.metrics(rows)
        self.assertEqual(m['brier'],.25)
        self.assertEqual(m['auc'],.5)
        self.assertEqual(m['ece']['10'],0)
        self.assertEqual(m['coverage'],[.5]*100)
        self.assertEqual(len(m['bins']['equal']),1)
        self.assertEqual(m['bins']['10'][5]['n'],4)

    def test_auroc_ties_and_coverage_fraction(self):
        rows = [(.8,1),(.8,0),(.2,0),(.1,1)]
        self.assertEqual(ev.auc(rows),.375)
        self.assertAlmostEqual(ev.coverage(rows)[74],1/3)
        self.assertEqual(ev.coverage(list(reversed(rows))),ev.coverage(rows))

    def test_confidence_cutoffs_include_ties_and_handle_empty_selection(self):
        points = ev.confidence_cutoffs([(.5,0),(.8,1),(.8,0),(.99,1)])
        self.assertEqual(points[0]['n'],4)
        self.assertEqual(points[80]['n'],3)
        self.assertAlmostEqual(points[80]['accuracy'],2/3)
        self.assertEqual(points[80]['retained'],.75)
        self.assertEqual(points[81]['n'],1)
        self.assertEqual(points[100]['n'],0)
        self.assertIsNone(points[100]['accuracy'])
        self.assertEqual(points[100]['interval'],[None,None])
        self.assertEqual(ev.confidence_cutoffs([(1,1)])[100]['accuracy'],1)

    def test_sliding_windows_boundaries_and_five_percent_bins(self):
        rows=[(.8,1),(.85,0),(.9,1),(1,1)]
        windows=ev.confidence_windows(rows)
        self.assertEqual(len(windows),91)
        self.assertEqual(windows[80]['n'],2)
        self.assertEqual(windows[81]['n'],2)
        self.assertEqual(windows[90]['n'],2)
        self.assertEqual(windows[0]['n'],0)
        self.assertIsNone(windows[0]['accuracy'])
        bins=ev.groups(rows,'5')
        self.assertEqual(len(bins),20)
        self.assertEqual(sum(b['n'] for b in bins),4)
        self.assertEqual(bins[16]['n'],1)
        self.assertEqual(bins[-1]['n'],1)

    def test_wilson_nonzero_uncertainty_at_extremes(self):
        low,high=ev.wilson(10,10)
        self.assertGreater(low,.7)
        self.assertLess(low,.8)
        self.assertAlmostEqual(high,1)

    def test_snapshot_ignores_only_unfinished_tail(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'results.jsonl'
            p.write_bytes(b'{"a":1}\n{"a":')
            self.assertEqual(ev.snapshot(p),[{'a':1}])
            p.write_bytes(b'{oops}\n')
            with self.assertRaises(json.JSONDecodeError):
                ev.snapshot(p)

    def test_paired_bootstrap_same_predictions(self):
        rows=[(.9,1),(.7,0),(.4,1)]
        gaps,pairs=ev.bootstrap([rows,rows],repeats=100)
        self.assertEqual(gaps[0],gaps[1])
        self.assertEqual(pairs[0]['interval'],[0,0])


if __name__=='__main__':
    unittest.main()
