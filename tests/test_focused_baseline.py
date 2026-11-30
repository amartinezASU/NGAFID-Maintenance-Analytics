import json
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_focused_baseline as baseline


def tables():
    rows, assignments = [], []
    flight_id = 0
    for category in baseline.CATEGORIES:
        for timing in ["before", "after"]:
            for partition, n in [("development", 6), ("holdout", 2)]:
                for number in range(n):
                    flight_id += 1
                    target = int(timing == "before")
                    row = {
                        "flight_id": flight_id, "maintenance_label": category,
                        "before_after": timing, "target_pre_maintenance": target,
                        "baseline_core16_eligible": True,
                    }
                    for index, feature in enumerate(baseline.BASELINE_FEATURES):
                        row[feature] = target * 0.7 + index / 10 + (number % 3) / 10
                        row["eligible__" + feature] = True
                    rows.append(row)
                    assignments.append({"flight_id": flight_id, "maintenance_label": category, "before_after": timing, "partition": partition})
    wide = pd.DataFrame(rows)
    manifest = pd.DataFrame(assignments)
    joined = wide.merge(manifest, on=["flight_id", "maintenance_label", "before_after"])
    counts = []
    for (category, partition, timing), group in joined.groupby(["maintenance_label", "partition", "before_after"]):
        counts.append({"maintenance_label": category, "partition": partition, "before_after": timing, "candidate_associations": len(group), "baseline_eligible": len(group)})
    configuration = {
        "associations": len(wide), "baseline_predictor_allowlist": baseline.BASELINE_FEATURES.copy(),
        "target": {"column": "target_pre_maintenance", "before": 1, "after": 0},
        "category_partition_timing_counts": counts,
    }
    return wide, manifest, configuration


def save(folder, wide, manifest, configuration):
    wide.to_csv(folder / "associations_wide.csv", index=False)
    manifest.to_csv(folder / "split_manifest.csv", index=False)
    (folder / "preparation_summary.json").write_text(json.dumps(configuration), encoding="utf-8")


class FocusedBaselineTests(unittest.TestCase):
    def test_loader_removes_all_holdout_rows(self):
        wide, manifest, configuration = tables()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save(folder, wide, manifest, configuration)
            development, counts = baseline.load_development(folder)
        heldout = set(manifest.loc[manifest.partition.eq("holdout"), "flight_id"])
        self.assertFalse(set(development.flight_id) & heldout)
        self.assertEqual(len(development), 36)
        self.assertEqual(counts["holdout_rows_fitted_or_scored"], 0)
        baseline.check_cv_support(development)

    def test_cv_is_reproducible_and_paired(self):
        wide, manifest, _ = tables()
        development = wide.merge(manifest, on=["flight_id", "maintenance_label", "before_after"]).query("partition == 'development'")
        first = baseline.run_cv(development, n_splits=3)
        second = baseline.run_cv(development.sample(frac=1, random_state=19), n_splits=3)
        for actual, expected in zip(first, second):
            pd.testing.assert_frame_equal(actual, expected)
        folds, summary, predictions = first
        self.assertEqual(len(folds), 18)
        self.assertEqual(len(summary), 6)
        self.assertEqual(len(predictions), 72)
        self.assertFalse(predictions.duplicated(["flight_id", "model"]).any())
        self.assertTrue(predictions.groupby("flight_id").fold.nunique().eq(1).all())
        self.assertTrue(summary.oof_macro_f1.between(0, 1).all())

    def test_scaler_fits_only_training_fold_ids(self):
        wide, manifest, _ = tables()
        development = wide.merge(manifest, on=["flight_id", "maintenance_label", "before_after"]).query("partition == 'development'")
        fitted = []
        original = baseline.StandardScaler.fit

        def tracked_fit(estimator, x, y=None, **kwargs):
            fitted.append(set(x.index))
            self.assertEqual(list(x.columns), baseline.BASELINE_FEATURES)
            return original(estimator, x, y, **kwargs)

        with patch.object(baseline.StandardScaler, "fit", new=tracked_fit):
            _, _, predictions = baseline.run_cv(development, n_splits=3)
        expected = []
        for category in baseline.CATEGORIES:
            category_ids = set(development.loc[development.maintenance_label.eq(category), "flight_id"])
            for fold in range(1, 4):
                validation_ids = set(predictions.loc[predictions.maintenance_label.eq(category) & predictions.fold.eq(fold), "flight_id"])
                expected.append(category_ids - validation_ids)
        self.assertEqual(fitted, expected)

    def test_changing_holdout_measurements_cannot_change_cv(self):
        wide, manifest, configuration = tables()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save(folder, wide, manifest, configuration)
            first, _ = baseline.load_development(folder)
            holdout_ids = manifest.loc[manifest.partition.eq("holdout"), "flight_id"]
            wide.loc[wide.flight_id.isin(holdout_ids), baseline.BASELINE_FEATURES] = 1e12
            save(folder, wide, manifest, configuration)
            second, _ = baseline.load_development(folder)
        pd.testing.assert_frame_equal(first, second)
        for actual, expected in zip(baseline.run_cv(first, n_splits=3), baseline.run_cv(second, n_splits=3)):
            pd.testing.assert_frame_equal(actual, expected)

    def test_target_and_manifest_changes_fail_validation(self):
        wide, manifest, configuration = tables()
        for bad_source in ["target", "manifest", "allowlist", "eligible"]:
            with self.subTest(source=bad_source), TemporaryDirectory() as temporary:
                w, m = wide.copy(), manifest.copy()
                config = json.loads(json.dumps(configuration))
                if bad_source == "target":
                    w.loc[0, "target_pre_maintenance"] = 0
                elif bad_source == "manifest":
                    m.loc[0, "partition"] = "holdout"
                elif bad_source == "allowlist":
                    config["baseline_predictor_allowlist"][0] = "flight_id"
                else:
                    w.loc[0, baseline.BASELINE_FEATURES[0]] = np.nan
                folder = Path(temporary)
                save(folder, w, m, config)
                with self.assertRaises((ValueError, AssertionError)):
                    baseline.load_development(folder)

    def test_direct_cv_rejects_holdout_rows_and_small_classes(self):
        wide, manifest, _ = tables()
        joined = wide.merge(manifest, on=["flight_id", "maintenance_label", "before_after"])
        with self.assertRaises(ValueError):
            baseline.run_cv(joined)
        development = joined.query("partition == 'development'")
        with self.assertRaises(ValueError):
            baseline.run_cv(development, n_splits=7)

    def test_macro_f1_and_class_recall_are_not_accuracy(self):
        measured = baseline.scores([0, 0, 1, 1], [1, 1, 1, 1])
        self.assertAlmostEqual(measured["macro_f1"], 1 / 3)
        self.assertEqual(measured["accuracy"], 0.5)
        self.assertEqual(measured["balanced_accuracy"], 0.5)
        self.assertEqual(measured["before_recall"], 1)
        self.assertEqual(measured["after_recall"], 0)

    def test_validate_only_never_calls_fitting_or_creates_results(self):
        wide, manifest, configuration = tables()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save(folder, wide, manifest, configuration)
            output = folder / "must_not_exist"
            with patch.object(baseline, "DATA", folder), patch.object(baseline, "OUTPUT", output), \
                 patch.object(sys, "argv", ["run_focused_baseline.py", "--validate-only"]), \
                 patch.object(baseline, "run_cv") as fit, redirect_stdout(io.StringIO()):
                baseline.main()
                fit.assert_not_called()
                self.assertFalse(output.exists())

    def test_full_cli_writes_reconciling_reports_on_synthetic_data_only(self):
        wide, manifest, configuration = tables()
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            save(folder, wide, manifest, configuration)
            output = folder / "synthetic_results"
            original_hashes = baseline.input_hashes(folder)
            with patch.object(baseline, "DATA", folder), patch.object(baseline, "OUTPUT", output), \
                 patch.object(sys, "argv", ["run_focused_baseline.py"]), redirect_stdout(io.StringIO()):
                baseline.main()
                self.assertEqual(len(pd.read_csv(output / "fold_metrics.csv")), 30)
                self.assertEqual(len(pd.read_csv(output / "cv_summary.csv")), 6)
                predictions = pd.read_csv(output / "development_oof_predictions.csv")
                self.assertEqual(len(predictions), 72)
                self.assertTrue(predictions.partition.eq("development").all())
                recorded = json.loads((output / "run_metadata.json").read_text())
                self.assertFalse(recorded["holdout_scored"])
                self.assertEqual(recorded["cross_validation_estimators_fitted"], 30)
                self.assertEqual(baseline.input_hashes(folder), original_hashes)
                with patch.object(baseline, "run_cv") as repeat_fit:
                    with self.assertRaises(FileExistsError):
                        baseline.main()
                    repeat_fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
