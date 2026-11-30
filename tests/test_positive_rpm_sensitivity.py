"""All fitting here uses synthetic fixtures, never the project's real records."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import run_positive_rpm_sensitivity as sensitivity
from test_focused_baseline import tables, save


def fixture(folder, restrict=True):
    data = folder / "data"
    reference = folder / "reference"
    data.mkdir()
    reference.mkdir()
    wide, manifest, configuration = tables()
    wide["positive_rpm_sensitivity_eligible"] = True
    if restrict:
        joined = wide.merge(manifest, on=["flight_id", "maintenance_label", "before_after"])
        for (_, _), group in joined[joined.partition.eq("development")].groupby(["maintenance_label", "before_after"]):
            flight_id = int(group.flight_id.iloc[0])
            for stat in ["mean", "std", "min", "max"]:
                wide.loc[wide.flight_id.eq(flight_id), "E1 RPM__" + stat] = 0.0
            wide.loc[wide.flight_id.eq(flight_id), "positive_rpm_sensitivity_eligible"] = False
    save(data, wide, manifest, configuration)
    development, counts = sensitivity.baseline.load_development(data)
    folds, summary, predictions = sensitivity.baseline.run_cv(development, n_splits=3)
    folds.to_csv(reference / "fold_metrics.csv", index=False)
    summary.to_csv(reference / "cv_summary.csv", index=False)
    predictions.to_csv(reference / "development_oof_predictions.csv", index=False)
    metadata = {
        "input_sha256": sensitivity.baseline.input_hashes(data),
        "predictors": sensitivity.baseline.BASELINE_FEATURES,
        "models": {name: repr(model) for name, model in sensitivity.baseline.make_models().items()},
        "versions": {"scikit_learn": sensitivity.sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "holdout_scored": False, "counts": counts, "folds": 3,
    }
    (reference / "run_metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return data, reference


class PositiveRpmSensitivityTests(unittest.TestCase):
    def test_same_positive_validation_ids_and_original_folds(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary))
            dev, old, cohort, counts, n = sensitivity.load_inputs(data, reference)
            folds, comparison, predictions = sensitivity.run_comparison(dev, old, n)
            positive_ids = set(dev.loc[dev.positive_rpm_sensitivity_eligible, "flight_id"])
            self.assertEqual(len(positive_ids), 30)
            self.assertEqual(len(predictions), 120)
            self.assertEqual(len(folds), 36)
            self.assertEqual(len(comparison), 6)
            self.assertEqual(counts["not_in_positive_rpm_sensitivity"], 6)
            self.assertEqual(cohort.positive_rpm_associations.sum(), 30)
            self.assertEqual(set(predictions.flight_id), positive_ids)
            self.assertTrue(predictions.groupby("flight_id").fold.nunique().eq(1).all())
            saved = old[["flight_id", "fold"]].drop_duplicates().set_index("flight_id").fold
            self.assertTrue(predictions.fold.eq(predictions.flight_id.map(saved)).all())
            for strategy in [sensitivity.ORIGINAL, sensitivity.RESTRICTED]:
                self.assertEqual(set(predictions.loc[predictions.training_strategy.eq(strategy), "flight_id"]), positive_ids)

    def test_original_predictions_are_reused_without_changes(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary))
            dev, old, _, _, n = sensitivity.load_inputs(data, reference)
            _, _, predictions = sensitivity.run_comparison(dev, old, n)
            reused = predictions[predictions.training_strategy.eq(sensitivity.ORIGINAL)]
            original = old[old.flight_id.isin(reused.flight_id)]
            columns = ["flight_id", "model", "fold", "actual_pre_maintenance", "predicted_pre_maintenance"]
            pd.testing.assert_frame_equal(
                reused[columns].sort_values(["flight_id", "model"]).reset_index(drop=True),
                original[columns].sort_values(["flight_id", "model"]).reset_index(drop=True),
            )

    def test_scaler_sees_only_positive_training_ids_outside_the_validation_fold(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary))
            dev, old, _, _, n = sensitivity.load_inputs(data, reference)
            fitted = []
            original = sensitivity.baseline.StandardScaler.fit

            def tracked_fit(estimator, x, y=None, **kwargs):
                fitted.append(set(x.index))
                self.assertEqual(list(x.columns), sensitivity.baseline.BASELINE_FEATURES)
                return original(estimator, x, y, **kwargs)

            with patch.object(sensitivity.baseline.StandardScaler, "fit", new=tracked_fit):
                sensitivity.run_comparison(dev, old, n)
            expected = []
            for category in sensitivity.baseline.CATEGORIES:
                for fold in range(1, n + 1):
                    expected.append(set(dev.loc[dev.maintenance_label.eq(category) & dev.fold.ne(fold) & dev.positive_rpm_sensitivity_eligible, "flight_id"]))
            self.assertEqual(fitted, expected)

    def test_all_positive_is_identical_to_original_training(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary), restrict=False)
            dev, old, _, _, n = sensitivity.load_inputs(data, reference)
            _, comparison, predictions = sensitivity.run_comparison(dev, old, n)
            self.assertTrue(np.allclose(comparison.paired_cv_macro_f1_change, 0))
            pivot = predictions.pivot(index=["flight_id", "model"], columns="training_strategy", values="predicted_pre_maintenance")
            self.assertTrue(pivot[sensitivity.ORIGINAL].eq(pivot[sensitivity.RESTRICTED]).all())

    def test_row_order_does_not_change_folds_or_results(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary))
            dev, old, _, _, n = sensitivity.load_inputs(data, reference)
            first = sensitivity.run_comparison(dev, old, n)
            second = sensitivity.run_comparison(dev.sample(frac=1, random_state=4), old.sample(frac=1, random_state=5), n)
            for a, b in zip(first, second):
                pd.testing.assert_frame_equal(a, b)

    def test_unsupported_positive_fold_fails_without_reassignment(self):
        with TemporaryDirectory() as temporary:
            data, reference = fixture(Path(temporary))
            dev, old, _, _, n = sensitivity.load_inputs(data, reference)
            category = sensitivity.baseline.CATEGORIES[0]
            dev.loc[dev.maintenance_label.eq(category) & dev.fold.eq(1) & dev.target_pre_maintenance.eq(1), "positive_rpm_sensitivity_eligible"] = False
            with self.assertRaises(ValueError):
                sensitivity.run_comparison(dev, old, n)

    def test_changed_inputs_or_reference_metrics_are_rejected(self):
        for changed in ["data", "metrics", "folds"]:
            with self.subTest(changed=changed), TemporaryDirectory() as temporary:
                data, reference = fixture(Path(temporary))
                if changed == "data":
                    wide = pd.read_csv(data / "associations_wide.csv")
                    wide.loc[0, "E1 RPM__mean"] += 0.01
                    wide.to_csv(data / "associations_wide.csv", index=False)
                elif changed == "metrics":
                    folds = pd.read_csv(reference / "fold_metrics.csv")
                    folds.loc[0, "macro_f1"] += 0.01
                    folds.to_csv(reference / "fold_metrics.csv", index=False)
                else:
                    predictions = pd.read_csv(reference / "development_oof_predictions.csv")
                    predictions.loc[0, "fold"] = (int(predictions.fold.iloc[0]) % 3) + 1
                    predictions.to_csv(reference / "development_oof_predictions.csv", index=False)
                with self.assertRaises(ValueError):
                    sensitivity.load_inputs(data, reference)

    def test_validation_only_never_fits_or_writes_reports(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            data, reference = fixture(folder)
            output = folder / "must_not_exist"
            before = sensitivity.hashes(data, reference)
            with patch.object(sensitivity, "DATA", data), patch.object(sensitivity, "REFERENCE", reference), \
                 patch.object(sensitivity, "OUTPUT", output), patch.object(sys, "argv", ["sensitivity", "--validate-only"]), \
                 patch.object(sensitivity, "run_comparison") as fit, redirect_stdout(io.StringIO()):
                sensitivity.main()
                fit.assert_not_called()
            self.assertFalse(output.exists())
            self.assertEqual(sensitivity.hashes(data, reference), before)

    def test_full_cli_reports_are_paired_and_existing_results_are_protected(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            data, reference = fixture(folder)
            output = folder / "synthetic_results"
            before = sensitivity.hashes(data, reference)
            with patch.object(sensitivity, "DATA", data), patch.object(sensitivity, "REFERENCE", reference), \
                 patch.object(sensitivity, "OUTPUT", output), patch.object(sys, "argv", ["sensitivity"]), redirect_stdout(io.StringIO()):
                sensitivity.main()
                self.assertEqual(len(pd.read_csv(output / "positive_rpm_comparison.csv")), 6)
                self.assertEqual(len(pd.read_csv(output / "paired_fold_metrics.csv")), 36)
                self.assertEqual(len(pd.read_csv(output / "positive_rpm_oof_predictions.csv")), 120)
                self.assertEqual(len(pd.read_csv(output / "cohort_counts.csv")), 6)
                recorded = json.loads((output / "run_metadata.json").read_text())
                self.assertFalse(recorded["holdout_scored"])
                self.assertFalse(recorded["folds_reassigned"])
                self.assertEqual(recorded["new_cv_estimators_fitted"], 18)
                self.assertEqual(sensitivity.hashes(data, reference), before)
                with patch.object(sensitivity, "run_comparison") as fit:
                    with self.assertRaises(FileExistsError):
                        sensitivity.main()
                    fit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
