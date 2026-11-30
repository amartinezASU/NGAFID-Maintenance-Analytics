import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

MODULE = Path(__file__).resolve().parents[1] / "src/prepare_focused_modeling.py"
SPEC = importlib.util.spec_from_file_location("focused_preparation", MODULE)
prep = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prep)


def fixture():
    rows = []
    flight_id = 0
    for category in prep.CATEGORIES:
        for timing in ["before", "after"]:
            for _ in range(5):
                flight_id += 1
                for feature in prep.FEATURES:
                    rows.append({
                        "flight_id": flight_id, "maintenance_label": category,
                        "before_after": timing, "target_pre_maintenance": int(timing == "before"),
                        "recorded_rows": 100, "band_start_rows": 0, "band_end_rows": 999,
                        "feature": feature, "value": 2.0, "n_observed": 100,
                        "n_total": 100, "finite_coverage_pct": 100.0,
                        "eligible_for_analysis": True,
                    })
    return pd.DataFrame(rows)


class FocusedPreparationTests(unittest.TestCase):
    def test_roundtrip_masks_preserve_missing_zero_and_negative(self):
        source = fixture()
        bad = source.flight_id.eq(1) & source.feature.str.startswith("E1 RPM__")
        source.loc[bad, ["value", "n_observed", "finite_coverage_pct", "eligible_for_analysis"]] = [np.nan, 0, 0.0, False]
        source.loc[source.flight_id.eq(2) & source.feature.eq("OAT__mean"), "value"] = -12.5
        source.loc[source.flight_id.eq(3) & source.feature.eq("E1 RPM__max"), "value"] = 0.0
        original = source.copy(deep=True)
        wide, manifest, exclusions = prep.prepare(source)
        pd.testing.assert_frame_equal(source, original)
        self.assertEqual(len(wide), 30)
        self.assertEqual(len(manifest), 30)
        self.assertEqual(exclusions.flight_id.tolist(), [1])
        lookup = wide.set_index("flight_id")
        self.assertTrue(np.isnan(lookup.loc[1, "E1 RPM__std"]))
        self.assertEqual(lookup.loc[2, "OAT__mean"], -12.5)
        self.assertEqual(lookup.loc[3, "E1 RPM__max"], 0)
        self.assertFalse(lookup.loc[3, "positive_rpm_sensitivity_eligible"])
        self.assertEqual(len(prep.BASELINE_FEATURES), 16)
        self.assertTrue(set(prep.BASELINE_FEATURES).isdisjoint(prep.META))

    def test_split_reproducible_and_row_order_independent(self):
        source = fixture()
        _, first, _ = prep.prepare(source)
        _, shuffled, _ = prep.prepare(source.sample(frac=1, random_state=17))
        pd.testing.assert_frame_equal(first, shuffled)
        self.assertEqual(first.partition.value_counts().to_dict(), {"development": 24, "holdout": 6})
        self.assertFalse(first.flight_id.duplicated().any())
        self.assertTrue(first.groupby(["maintenance_label", "before_after"]).partition.nunique().eq(2).all())

    def test_split_does_not_depend_on_sensor_values_or_eligibility(self):
        source = fixture()
        _, first, _ = prep.prepare(source)
        source.loc[:, "value"] = np.nan
        source.loc[:, "eligible_for_analysis"] = False
        _, second, exclusions = prep.prepare(source)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(exclusions), 30)

    def test_duplicate_key_missing_feature_and_inconsistent_metadata_fail(self):
        source = fixture()
        inconsistent = source.copy()
        inconsistent.loc[0, "recorded_rows"] = 99
        cases = [pd.concat([source, source.iloc[[0]]], ignore_index=True), source.iloc[1:], inconsistent]
        for case in cases:
            with self.subTest(size=len(case)), self.assertRaises(ValueError):
                prep.prepare(case)

    def test_bad_target_flags_coverage_and_infinity_fail(self):
        source = fixture()
        for column, value in [
            ("target_pre_maintenance", 0), ("finite_coverage_pct", 99.0),
            ("eligible_for_analysis", False), ("value", np.inf),
        ]:
            changed = source.copy()
            changed.loc[0, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                prep.prepare(changed)

    def test_small_stratum_fails_instead_of_silently_losing_a_partition(self):
        metadata = fixture()[prep.META].drop_duplicates().iloc[[0]]
        with self.assertRaises(ValueError):
            prep.assign_partitions(metadata)


if __name__ == "__main__":
    unittest.main()
