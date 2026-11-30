"""Boundary, missing-data and training-isolation checks for new RQ comparisons."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import run_research_question_comparisons as rq


class Features(unittest.TestCase):
    def test_constant(self):
        r = rq.temporal_features(np.arange(300), np.ones(300) * 4)
        self.assertTrue(r["eligible"])
        self.assertEqual(r["slope_per_1000_steps"], 0)
        self.assertEqual(r["last_minus_first_tenth"], 0)
        self.assertEqual(r["mean_60_step_std"], 0)

    def test_linear(self):
        t = np.arange(300)
        r = rq.temporal_features(t + 17, 3*t + 4)
        self.assertAlmostEqual(r["slope_per_1000_steps"], 3000)
        self.assertAlmostEqual(r["last_minus_first_tenth"], 810)
        self.assertAlmostEqual(r["mean_60_step_std"], 3 * np.std(np.arange(60), ddof=1))

    def test_missing_edges_not_imputed(self):
        x = np.ones(600)
        x[:7] = np.nan
        r = rq.temporal_features(np.arange(600), x)
        self.assertTrue(r["overall_coverage_pass"])
        self.assertFalse(r["edge_coverage_pass"])
        self.assertFalse(r["eligible"])
        self.assertEqual(r["finite_count"], 593)
        self.assertTrue(np.isnan(x[:7]).all())

    def test_window_exclusion_not_zero_filled(self):
        x = np.arange(600, dtype=float)
        x[61:68] = np.nan
        r = rq.temporal_features(np.arange(600), x)
        self.assertEqual(r["qualifying_windows"], 9)
        self.assertTrue(r["eligible"])
        self.assertAlmostEqual(r["mean_60_step_std"], np.std(np.arange(60), ddof=1))

    def test_trailing_partial_window(self):
        x = np.ones(319)
        x[300:] = 100
        r = rq.temporal_features(np.arange(319), x)
        self.assertEqual(r["complete_windows"], 5)
        self.assertEqual(r["mean_60_step_std"], 0)
        self.assertGreater(r["last_minus_first_tenth"], 0)

    def test_unsorted_duplicate_and_gap_rejected(self):
        for t in [np.arange(300)[::-1], np.zeros(300), np.arange(300)*2]:
            with self.assertRaises(ValueError):
                rq.temporal_features(t, np.ones(300))

    def test_short_rejected(self):
        with self.assertRaises(ValueError):
            rq.temporal_features(np.arange(299), np.ones(299))


class Splits(unittest.TestCase):
    def test_training_only_terciles_and_boundaries(self):
        q = rq.boundaries(np.arange(1, 10))
        np.testing.assert_allclose(q, [11/3, 19/3])
        self.assertEqual(list(rq.assign([0, q[0], q[0]+.001, q[1], 100000], q)),
                         ["short", "short", "medium", "medium", "long"])
        np.testing.assert_allclose(q, rq.boundaries(np.arange(1, 10)))

    def test_duplicate_lengths_stay_together(self):
        lengths = [300, 300, 400, 400, 600, 600, 900, 900, 1000]
        bands = rq.assign(lengths, rq.boundaries(lengths))
        for x in set(lengths):
            self.assertEqual(len(set(bands[np.asarray(lengths) == x])), 1)

    def test_nonseparable_lengths_fail(self):
        with self.assertRaises(ValueError):
            rq.boundaries([300] * 9)

    def test_validation_outlier_not_used_for_scaling(self):
        train = pd.DataFrame({"flight_id": range(10), "x": np.arange(10),
                              "target_pre_maintenance": [0]*5+[1]*5})
        valid = pd.DataFrame({"flight_id": [20,21], "x": [-10000,10000],
                              "target_pre_maintenance": [0,1]})
        probabilities, predicted = rq.fit_one(train, valid, ["x"])
        self.assertEqual(list(predicted), [0,1])
        self.assertTrue(np.isfinite(probabilities).all())

    def test_overlapping_ids_rejected(self):
        f = pd.DataFrame({"flight_id": [1,2], "x": [1,2], "target_pre_maintenance": [0,1]})
        with self.assertRaises(AssertionError):
            rq.fit_one(f, f, ["x"])

    def test_one_class_training_rejected(self):
        f = pd.DataFrame({"flight_id": [1,2], "x": [1,2], "target_pre_maintenance": [1,1]})
        with self.assertRaises(ValueError):
            rq.fit_one(f, f.assign(flight_id=[3,4]), ["x"])


if __name__ == "__main__":
    unittest.main()
