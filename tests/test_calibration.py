import unittest

from src.calibration import metrics
from experiments.report import averages, report


def score(*pairs):
    return metrics({"confidence": p, "correct": y} for p, y in pairs)


class CalibrationTests(unittest.TestCase):
    def test_endpoints(self):
        perfect = score((0, False), (1, True))
        self.assertEqual(perfect["brier"], 0)
        self.assertEqual(perfect["ece"], 0)

    def test_cancellation_and_weighted_bins(self):
        result = score((.25, True), (.25, False), (.5, False))
        self.assertEqual(result["gap"], 0)
        self.assertAlmostEqual(result["ece"], 1 / 3)
        self.assertAlmostEqual(result["brier"], .875 / 3)

    def test_decile_boundary(self):
        self.assertAlmostEqual(score((.099, True), (.10, False))["ece"], .5005)

    def test_missing_or_invalid_data(self):
        for pairs in [[], [(float("nan"), True)], [(1.1, False)], [(.4, 2)]]:
            with self.assertRaises(ValueError):
                score(*pairs)

    def test_article_results(self):
        n, groups = report()
        self.assertEqual(n, 4309)
        for source, size, expected in [
            ("selected_choice_probability", 10, (61.2, 5.1, 5.5)),
            ("verbal_probability", 9, (74.7, 11.7, 13.1)),
        ]:
            self.assertEqual(len(groups[source]), size)
            result = averages(groups[source])
            actual = tuple(round(100 * result[k], 1) for k in ("accuracy", "absolute_gap", "ece"))
            self.assertEqual(actual, expected)
