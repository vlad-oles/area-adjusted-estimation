"""Published scientific inputs must load independently and fail on mismatches."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "visualizations"))
import grid_plotting


class PublishedGridSummaryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.configurations = pd.DataFrame([{
            "r": 0.1, "q": 0.2, "p1": 0.1, "p2": 0.2 / 9,
            "N1": 100, "N2": 900, "true_area": 110.0,
            "eps": 0.1, "alpha": 0.05,
            "archive_path": self.root / "absent.tar.xz",
        }])
        self.path = self.root / "q=0.2,r=0.1,replications=all,steps=all.npz"
        errors = np.asarray([0.05, 0.1, 0.2])
        levels = grid_plotting.RELATIVE_ERROR_QUANTILE_LEVELS.copy()
        curves = np.tile(np.quantile(errors, levels)[:, None], (1, 3)).astype(np.float32)
        self.values = {
            name: np.asarray(self.configurations.loc[0, name])
            for name in ("r", "q", "p1", "p2", "N1", "N2", "true_area", "eps", "alpha")
        }
        self.values.update({
            "summary_version": np.asarray(1),
            "replications": np.asarray([0, 1, 2], dtype=np.int32),
            "n": np.asarray([4, 5, 6], dtype=np.int32),
            "ratio": np.asarray([0.1, 0.2, 0.3]),
            "terminal_relative_error": errors,
            "relative_error_quantile_levels": levels,
            "relative_error_quantiles": curves,
            "q95_relative_error": curves[-2].copy(),
            "source_count": np.asarray(3),
            "skipped": np.asarray(0),
        })
        self.write()

    def tearDown(self):
        self.temporary.cleanup()

    def write(self, **changes):
        np.savez_compressed(self.path, **{**self.values, **changes})

    def load(self, **kwargs):
        return grid_plotting.load_published_grid_results(
            self.configurations, self.root, expected_replications=3, **kwargs
        )

    def test_loads_with_raw_archive_absent_without_mutating_inputs(self):
        before = self.path.read_bytes(), self.path.stat().st_mtime_ns
        with mock.patch.object(
            grid_plotting, "_archive_fingerprint", side_effect=AssertionError("raw archive")
        ), mock.patch.object(
            grid_plotting, "_choose_source", side_effect=AssertionError("source lookup")
        ), mock.patch.object(
            grid_plotting.tarfile, "open", side_effect=AssertionError("raw archive")
        ), mock.patch.object(
            grid_plotting, "load_configuration", side_effect=AssertionError("cache rebuild")
        ):
            result = self.load()[(0.1, 0.2)]
        np.testing.assert_array_equal(result["n"], [4, 5, 6])
        np.testing.assert_array_equal(result["terminal_relative_error"], [0.05, 0.1, 0.2])
        self.assertEqual(result["source"], "published_summary")
        self.assertTrue(result["cache_hit"])
        self.assertEqual(result["source_count"], 3)
        self.assertEqual(result["skipped"], 0)
        self.assertEqual(before, (self.path.read_bytes(), self.path.stat().st_mtime_ns))
        self.assertEqual([self.path], list(self.root.iterdir()))

    def test_missing_summary_raises_without_creating_directory(self):
        missing = self.root / "missing"
        with self.assertRaisesRegex(FileNotFoundError, "Missing published summary"):
            grid_plotting.load_published_grid_results(self.configurations, missing)
        self.assertFalse(missing.exists())

    def test_rejects_other_format_or_physical_configuration(self):
        for field, value in (
            ("summary_version", 2), ("r", 0.2), ("q", 0.3),
            ("p1", 0.15), ("p2", 0.03), ("N1", 101), ("N2", 901),
            ("true_area", 111.0), ("eps", 0.2), ("alpha", 0.1),
        ):
            with self.subTest(field=field):
                self.write(**{field: np.asarray(value)})
                with self.assertRaisesRegex(ValueError, field):
                    self.load()

    def test_rejects_partial_nonfinite_or_inconsistent_data(self):
        for changes, message in (
            ({"source_count": np.asarray(2)}, "source_count"),
            ({"skipped": np.asarray(1)}, "skipped"),
            ({"replications": np.asarray([0, 0, 2])}, "unique"),
            ({"n": np.asarray([4, 5])}, "n must contain"),
            ({"n": np.asarray([4.0, 5.0, 6.0])}, "integer sample"),
            ({"ratio": np.asarray([0.1, np.nan, 0.3])}, "finite"),
            ({"terminal_relative_error": np.asarray([0.05, -0.1, 0.2])}, "negative"),
            ({"relative_error_quantiles": self.values["relative_error_quantiles"][:, :2]}, "full common history"),
            ({"q95_relative_error": np.asarray([0.2, 0.2, 0.2])}, "q95_relative_error"),
            ({"terminal_relative_error": np.asarray([0.05, 0.1, 0.3])}, "stopping percentiles"),
        ):
            with self.subTest(changes=list(changes)):
                self.write(**changes)
                with self.assertRaisesRegex(ValueError, message):
                    self.load()

    def test_rejects_pickle_payloads_and_missing_fields(self):
        self.write(r=np.asarray({"value": 0.1}, dtype=object))
        with self.assertRaisesRegex(ValueError, "Invalid published summary"):
            self.load()
        values = self.values.copy()
        del values["eps"]
        np.savez_compressed(self.path, **values)
        with self.assertRaisesRegex(ValueError, "missing fields: eps"):
            self.load()

    def test_expected_replications_must_be_positive_integer(self):
        for value, error in ((0, ValueError), (-1, ValueError), (3.0, TypeError), (True, TypeError)):
            with self.subTest(value=value), self.assertRaises(error):
                grid_plotting.load_published_grid_results(
                    self.configurations, self.root, expected_replications=value
                )


if __name__ == "__main__":
    unittest.main()
