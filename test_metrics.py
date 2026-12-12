import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import football_model as fm


class MetricsTests(unittest.TestCase):
    def test_metrics_perfect_predictions(self):
        frame = pd.DataFrame({
            "hg": [2, 1, 0], "ag": [0, 1, 2],
            "ph": [0.98, 0.01, 0.01],
            "pd": [0.01, 0.98, 0.01],
            "pa": [0.01, 0.01, 0.98],
        })
        result = fm.metrics(frame)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["acc"], 1.0)
        self.assertGreaterEqual(result["logloss"], 0.0)

    def test_wilson_interval_contains_observed_rate(self):
        low, high = fm.wilson(7, 10)
        self.assertLessEqual(low, 0.7)
        self.assertGreaterEqual(high, 0.7)

    def test_wilson_empty_sample(self):
        low, high = fm.wilson(0, 0)
        self.assertTrue(pd.isna(low))
        self.assertTrue(pd.isna(high))


if __name__ == "__main__":
    unittest.main()
