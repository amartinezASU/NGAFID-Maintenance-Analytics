import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds

MODULE = Path(__file__).resolve().parents[1] / "src/audit_recording_identity.py"
SPEC = importlib.util.spec_from_file_location("recording_identity", MODULE)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class RecordingIdentityTests(unittest.TestCase):
    def dataset(self, rows):
        frame = pd.DataFrame(rows, columns=[audit.ID, "timestep", "a", "b"])
        frame[["a", "b"]] = frame[["a", "b"]].astype(float)
        return ds.dataset(pa.Table.from_pandas(frame, preserve_index=False))

    def test_cross_id_exact_match_ignores_order_and_normalizes_zero_missing(self):
        dataset = self.dataset([
            [1, 0, 2, np.nan], [1, 1, -0.0, 4],
            [2, 1, 0.0, 4], [2, 0, 2, np.nan],
            [3, 0, 2, np.nan], [3, 1, 0.0, 5],
        ])
        first, scanned = audit.fingerprints(dataset, [1, 2, 3], ["a", "b"], 1, False)
        second, _ = audit.fingerprints(dataset, [1, 2, 3], ["a", "b"], 5, False)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(scanned, 6)
        matches = audit.confirm_candidates(dataset, first, ["a", "b"])
        self.assertEqual(set(matches.flight_id), {1, 2})
        self.assertTrue(matches.exact_duplicate_confirmed.all())
        self.assertTrue(matches.exact_group_size.eq(2).all())

    def test_time_order_matters_but_input_row_order_does_not(self):
        dataset = self.dataset([
            [1, 0, 2, 3], [1, 1, 4, 5],
            [2, 0, 4, 5], [2, 1, 2, 3],
        ])
        report, _ = audit.fingerprints(dataset, [1, 2], ["a", "b"], 3, False)
        self.assertFalse(report.duplicated(["recorded_rows", "row_hash_sum", "row_hash_xor"]).any())

    def test_hash_collision_does_not_confirm_different_recordings(self):
        dataset = self.dataset([[1, 0, 1, 2], [2, 0, 3, 4]])
        report, _ = audit.fingerprints(dataset, [1, 2], ["a", "b"], 2, False)
        report[["row_hash_sum", "row_hash_xor"]] = "forced_collision"
        matches = audit.confirm_candidates(dataset, report, ["a", "b"])
        self.assertEqual(len(matches), 2)
        self.assertFalse(matches.exact_duplicate_confirmed.any())

    def test_missing_id_unknown_id_and_infinity_fail(self):
        for rows, ids in [
            ([[1, 0, 1, 2]], [1, 2]),
            ([[2, 0, 1, 2]], [1]),
            ([[1, 0, np.inf, 2]], [1]),
            ([[1, -1, 1, 2]], [1]),
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.fingerprints(self.dataset(rows), ids, ["a", "b"], 2, False)

    def test_identical_readings_at_different_timesteps_do_not_match(self):
        dataset = self.dataset([[1, 0, 1, 2], [2, 1, 1, 2]])
        report, _ = audit.fingerprints(dataset, [1, 2], ["a", "b"], 2, False)
        self.assertTrue(audit.confirm_candidates(dataset, report, ["a", "b"]).empty)


if __name__ == "__main__":
    unittest.main()
