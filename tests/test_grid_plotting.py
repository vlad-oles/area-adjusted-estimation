import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VISUALIZATIONS_DIR = Path(__file__).resolve().parents[1] / "visualizations"
sys.path.insert(0, str(VISUALIZATIONS_DIR))

import grid_plotting


CSV_MEMBERS = {
    7: (
        "sampling_ratio,p1_hat,p2_hat,N_dot1\n"
        "0.2,0,0,\n"
        "0.3,0,0,90\n"
        "0.4,0,0,100\n"
    ),
    2: (
        "sampling_ratio,p1_hat,p2_hat,N_dot1\n"
        "0.5,0,0,80\n"
        "0.6,0,0,110\n"
    ),
}


class GridPlottingArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.sim_dir = self.root / "config"
        nested = self.sim_dir / "config"
        nested.mkdir(parents=True)
        for replication, text in CSV_MEMBERS.items():
            (nested / f"replication_{replication}.csv").write_text(text)

        self.archive_path = self.root / "config.tar.gz"
        with tarfile.open(self.archive_path, "w:gz") as archive:
            for replication in (7, 2):
                payload = CSV_MEMBERS[replication].encode()
                member = tarfile.TarInfo(
                    f"config/replication_{replication}.csv"
                )
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))

        self.config = SimpleNamespace(
            r=0.1,
            q=0.2,
            true_area=100.0,
            n_min=2.0,
            lambda_opt=0.5,
            sim_dir=self.sim_dir,
            archive_path=self.archive_path,
        )

    def tearDown(self):
        self.temporary.cleanup()

    def test_archive_and_nested_directory_have_equal_full_results(self):
        archive = grid_plotting.load_configuration(
            self.config,
            self.root / "archive-cache",
            source_mode="archive",
            max_steps_before_stop=2,
        )
        directory = grid_plotting.load_configuration(
            self.config,
            self.root / "directory-cache",
            source_mode="directory",
            max_steps_before_stop=2,
        )

        self.assertEqual(archive["source_count"], 2)
        self.assertEqual(archive["skipped"], 0)
        self.assertEqual(directory["source_count"], 2)
        self.assertEqual(directory["skipped"], 0)
        np.testing.assert_allclose(
            archive["q95_relative_error"],
            directory["q95_relative_error"],
        )
        np.testing.assert_array_equal(
            archive["relative_error_quantile_levels"],
            grid_plotting.RELATIVE_ERROR_QUANTILE_LEVELS,
        )
        np.testing.assert_allclose(
            archive["relative_error_quantiles"],
            directory["relative_error_quantiles"],
        )
        expected_quantiles = np.column_stack(
            (
                grid_plotting.RELATIVE_ERROR_QUANTILE_LEVELS * 0.1,
                0.1
                + grid_plotting.RELATIVE_ERROR_QUANTILE_LEVELS * 0.1,
            )
        )
        np.testing.assert_allclose(
            archive["relative_error_quantiles"],
            expected_quantiles,
            rtol=1e-6,
            atol=1e-7,
        )
        q95_index = int(
            np.flatnonzero(
                np.isclose(
                    archive["relative_error_quantile_levels"], 0.95
                )
            )[0]
        )
        np.testing.assert_allclose(
            archive["q95_relative_error"],
            archive["relative_error_quantiles"][q95_index],
        )

        archive_order = np.argsort(archive["replications"])
        directory_order = np.argsort(directory["replications"])
        for metric in ("n", "ratio", "terminal_relative_error"):
            np.testing.assert_allclose(
                archive[metric][archive_order],
                directory[metric][directory_order],
            )

    def test_archive_preview_uses_physical_member_order_and_cache(self):
        first = grid_plotting.load_configuration(
            self.config,
            self.root / "preview-cache",
            source_mode="archive",
            max_replications=1,
            max_steps_before_stop=2,
        )
        self.assertEqual(first["replications"].tolist(), [7])

        with mock.patch.object(
            grid_plotting.tarfile,
            "open",
            side_effect=AssertionError("cache was not used"),
        ):
            cached = grid_plotting.load_configuration(
                self.config,
                self.root / "preview-cache",
                source_mode="archive",
                max_replications=1,
                max_steps_before_stop=2,
            )
        self.assertEqual(cached["replications"].tolist(), [7])

    def _config_with_legacy_sources(self):
        config = SimpleNamespace(**vars(self.config))
        config.legacy_sim_dir = config.sim_dir
        config.legacy_archive_path = config.archive_path
        config.sim_dir = self.root / "current-config"
        config.archive_path = self.root / "current-config.tar.gz"
        return config

    def test_legacy_archive_and_directory_remain_readable(self):
        config = self._config_with_legacy_sources()
        for mode in ("auto", "archive", "directory"):
            with self.subTest(mode=mode):
                result = grid_plotting.load_configuration(
                    config,
                    self.root / f"legacy-source-{mode}",
                    source_mode=mode,
                    max_steps_before_stop=2,
                )
                self.assertEqual(result["source_count"], 2)
                self.assertEqual(result["r"], 0.1)
                self.assertEqual(result["q"], 0.2)
                np.testing.assert_array_equal(
                    sorted(result["replications"]), [2, 7]
                )

    def test_legacy_cache_is_reused_without_reopening_archive(self):
        config = self._config_with_legacy_sources()
        cache_dir = self.root / "legacy-cache"
        first = grid_plotting.load_configuration(
            config,
            cache_dir,
            source_mode="archive",
            max_steps_before_stop=2,
        )
        current_path = grid_plotting._cache_path(cache_dir, config, None, 2)
        legacy_path = grid_plotting._legacy_cache_path(
            cache_dir, config, None, 2
        )
        current_path.replace(legacy_path)

        with mock.patch.object(
            grid_plotting.tarfile,
            "open",
            side_effect=AssertionError("legacy cache was not reused"),
        ), mock.patch.object(
            grid_plotting,
            "_read_replication_csv",
            side_effect=AssertionError("raw trajectories were reloaded"),
        ):
            cached = grid_plotting.load_configuration(
                config,
                cache_dir,
                source_mode="archive",
                max_steps_before_stop=2,
            )

        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["r"], config.r)
        self.assertEqual(cached["q"], config.q)
        np.testing.assert_array_equal(cached["n"], first["n"])
        np.testing.assert_array_equal(
            cached["relative_error_quantiles"],
            first["relative_error_quantiles"],
        )

    def test_current_sources_take_precedence_over_legacy_sources(self):
        config = self._config_with_legacy_sources()
        config.sim_dir.mkdir()
        current_csv = config.sim_dir / "replication_99.csv"
        current_csv.write_text(CSV_MEMBERS[2])

        directory = grid_plotting.load_configuration(
            config,
            self.root / "current-directory-cache",
            source_mode="auto",
            max_steps_before_stop=2,
        )
        self.assertEqual(directory["replications"].tolist(), [99])

        with tarfile.open(config.archive_path, "w:gz") as archive:
            archive.add(current_csv, arcname="current/replication_99.csv")
        for mode in ("auto", "archive", "directory"):
            with self.subTest(mode=mode):
                current = grid_plotting.load_configuration(
                    config,
                    self.root / f"current-source-{mode}",
                    source_mode=mode,
                    max_steps_before_stop=2,
                )
                self.assertEqual(current["replications"].tolist(), [99])

    def test_swapped_cell_cannot_consume_another_cells_legacy_cache(self):
        cache_dir = self.root / "collision-cache"
        grid_plotting.load_configuration(
            self.config,
            cache_dir,
            source_mode="archive",
            max_steps_before_stop=2,
        )
        current_path = grid_plotting._cache_path(
            cache_dir, self.config, None, 2
        )
        legacy_path = grid_plotting._legacy_cache_path(
            cache_dir, self.config, None, 2
        )
        current_path.replace(legacy_path)
        swapped = SimpleNamespace(**vars(self.config))
        swapped.r, swapped.q = self.config.q, self.config.r
        # Keep the source and true-area fingerprint identical so the test
        # detects a naming collision independently of fingerprint checks.
        with mock.patch.object(
            grid_plotting,
            "_read_replication_csv",
            wraps=grid_plotting._read_replication_csv,
        ) as read_csv:
            result = grid_plotting.load_configuration(
                swapped,
                cache_dir,
                source_mode="archive",
                max_steps_before_stop=2,
            )
        self.assertFalse(result["cache_hit"])
        self.assertEqual(read_csv.call_count, 2)
        self.assertEqual(result["r"], 0.2)
        self.assertEqual(result["q"], 0.1)

    def test_version_one_cache_is_rebuilt_with_percentile_bands(self):
        cache_dir = self.root / "migration-cache"
        cache_dir.mkdir()
        cache_path = grid_plotting._cache_path(
            cache_dir,
            self.config,
            max_replications=1,
            max_steps=2,
        )
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        old_fingerprint = grid_plotting._archive_fingerprint(
            self.archive_path, self.config
        )
        old_fingerprint[0] = 1
        np.savez_compressed(
            cache_path,
            fingerprint=old_fingerprint,
            replications=np.asarray([999], dtype=np.int32),
            n=np.asarray([1], dtype=np.int32),
            ratio=np.asarray([1.0]),
            terminal_relative_error=np.asarray([1.0]),
            q95_relative_error=np.asarray([1.0], dtype=np.float32),
            source_count=np.asarray(1),
            skipped=np.asarray(0),
        )

        real_tarfile_open = tarfile.open
        with mock.patch.object(
            grid_plotting.tarfile,
            "open",
            wraps=real_tarfile_open,
        ) as archive_open:
            result = grid_plotting.load_configuration(
                self.config,
                cache_dir,
                source_mode="archive",
                max_replications=1,
                max_steps_before_stop=2,
            )

        self.assertTrue(archive_open.called)
        self.assertFalse(result["cache_hit"])
        self.assertIn("relative_error_quantiles", result)
        with np.load(cache_path, allow_pickle=False) as rebuilt:
            self.assertEqual(
                int(rebuilt["fingerprint"][0]),
                grid_plotting.CACHE_VERSION,
            )
            self.assertIn("relative_error_quantiles", rebuilt.files)

    def test_cache_depends_on_true_area(self):
        cache_dir = self.root / "cache"
        grid_plotting.load_configuration(
            self.config,
            cache_dir,
            source_mode="archive",
            max_replications=1,
            max_steps_before_stop=2,
        )
        changed = SimpleNamespace(**vars(self.config))
        changed.true_area = 101.0
        with mock.patch.object(
            grid_plotting.tarfile,
            "open",
            side_effect=AssertionError("expected a cache miss"),
        ):
            with self.assertRaisesRegex(AssertionError, "cache miss"):
                grid_plotting.load_configuration(
                    changed,
                    cache_dir,
                    source_mode="archive",
                    max_replications=1,
                    max_steps_before_stop=2,
                )

    def test_loader_limits_are_validated(self):
        cases = (
            ({"max_replications": 1.5}, TypeError),
            ({"max_replications": -1}, ValueError),
            ({"max_steps_before_stop": 0}, ValueError),
            ({"trajectory_chunk_size": 0}, ValueError),
            ({"progress_interval": 0}, ValueError),
        )
        for kwargs, error in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(error):
                    grid_plotting.load_configuration(
                        self.config,
                        self.root / "invalid-cache",
                        source_mode="archive",
                        **kwargs,
                    )

    def test_plot_three_iteration_limit_is_validated(self):
        configurations = pd.DataFrame([vars(self.config)])
        empty = grid_plotting._empty_result(self.config)
        results = {(self.config.r, self.config.q): empty}
        cases = ((1.5, TypeError), (0, ValueError), (-1, ValueError))
        for limit, error in cases:
            with self.subTest(limit=limit):
                with self.assertRaises(error):
                    grid_plotting.plot_relative_error_grid(
                        configurations,
                        results,
                        eps=0.1,
                        max_iterations_before_stop=limit,
                    )

    def test_q_and_r_percentage_formatting(self):
        cases = (
            (0.001, "0.1%"),
            (0.0025, "0.25%"),
            (0.008102046062972126, "0.810205%"),
            (0.025, "2.5%"),
            (0.5794698840965228, "57.947%"),
            (2.0, "200%"),
        )
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    grid_plotting._percent_label(value), expected
                )


    def test_extended_grid_preserves_axes_and_original_map_values(self):
        root = self.root / "extended-grid"
        root.mkdir()
        params = {
            "eps": 0.1,
            "alpha": 0.05,
            "N1dot": 21052,
            "N2dot": 2577304,
            "p1": 0.08873266197985939,
            "p2": 0.0047332406266393096,
            "px_per_km2": 1111.11,
        }
        expected_grid = {
            "r": [0.001, 0.0025, 0.008102046062972126, 0.01, 0.025],
            "q": [
                0.05,
                0.1,
                0.25,
                0.5,
                0.5794698840965228,
                1.0,
                2.0,
            ],
        }
        (root / "map_params.json").write_text(json.dumps(params))
        (root / "map_params_grid.json").write_text(
            json.dumps(expected_grid)
        )

        _, grid, configurations = grid_plotting.build_configurations(root)
        r_values, q_values = grid_plotting._grid_values(configurations)

        self.assertEqual(grid, expected_grid)
        self.assertEqual(len(configurations), 35)
        self.assertEqual(r_values, expected_grid["r"])
        self.assertEqual(q_values, expected_grid["q"])
        self.assertAlmostEqual(
            configurations.attrs["original_r"], expected_grid["r"][2]
        )
        self.assertAlmostEqual(
            configurations.attrs["original_q"], expected_grid["q"][4]
        )

        total = round((params["N1dot"] + params["N2dot"]) * params["px_per_km2"])
        np.testing.assert_array_equal(
            configurations["N1"] + configurations["N2"],
            np.full(len(configurations), total),
        )
        np.testing.assert_allclose(
            configurations["N1"] / total,
            configurations["r"],
            rtol=0,
            atol=0.5 / total,
        )
        np.testing.assert_allclose(
            configurations["p2"] * configurations["N2"] / configurations["N1"],
            configurations["q"],
            rtol=1e-14,
        )
        original = configurations.loc[
            np.isclose(configurations["r"], configurations.attrs["original_r"])
            & np.isclose(configurations["q"], configurations.attrs["original_q"])
        ].iloc[0]
        self.assertAlmostEqual(original.p2, params["p2"], places=9)

    def test_original_map_facet_labels_are_bold(self):
        original_r = 0.008102046062972126
        original_q = 0.5794698840965228
        figure, axes = plt.subplots(1, 2)
        try:
            grid_plotting._mark_panel(
                axes[0],
                original_r,
                original_q,
                0,
                0,
                0,
                "metric",
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            grid_plotting._mark_panel(
                axes[1],
                0.01,
                0.5,
                0,
                0,
                0,
                "metric",
                show_count=False,
                original_r=original_r,
                original_q=original_q,
            )
            figure.canvas.draw()
            self.assertIn(r"\mathbf{r=", axes[0].get_title())
            self.assertIn(r"\mathbf{q=", axes[0].get_ylabel())
            self.assertNotIn(r"\mathbf", axes[1].get_title())
            self.assertNotIn(r"\mathbf", axes[1].get_ylabel())
        finally:
            plt.close(figure)

    def test_overview_adds_raw_stopping_error_heatmap(self):
        result = grid_plotting.load_configuration(
            self.config,
            self.root / "overview-cache",
            source_mode="archive",
            max_steps_before_stop=2,
        )
        configurations = pd.DataFrame([vars(self.config)])
        configurations.attrs["original_r"] = self.config.r
        configurations.attrs["original_q"] = self.config.q
        results = {(self.config.r, self.config.q): result}

        figure, summary = grid_plotting.plot_grid_overview(
            configurations,
            results,
            stopping_tolerance=0.1,
        )
        try:
            self.assertAlmostEqual(
                summary.loc[0, "q95_stopping_relative_error"],
                0.095,
            )
            axes_by_title = {
                axis.get_title(): axis
                for axis in figure.axes
                if axis.get_title()
            }
            stopping_axis = axes_by_title[
                "95th percentile stopping relative error"
            ]
            self.assertEqual(
                [tick.get_text() for tick in stopping_axis.get_xticklabels()],
                ["20%"],
            )
            self.assertEqual(
                [tick.get_text() for tick in stopping_axis.get_yticklabels()],
                ["10%"],
            )
            self.assertEqual(
                [
                    tick.get_fontweight()
                    for tick in stopping_axis.get_xticklabels()
                ],
                ["bold"],
            )
            self.assertEqual(
                [
                    tick.get_fontweight()
                    for tick in stopping_axis.get_yticklabels()
                ],
                ["bold"],
            )
            self.assertIn(r"median $n/n_{\min}$", axes_by_title)
            self.assertIn(
                r"median $(n_1:n_2)/\lambda_{\mathrm{opt}}$",
                axes_by_title,
            )
        finally:
            plt.close(figure)

    def test_panel_plots_report_subplot_progress(self):
        result = grid_plotting.load_configuration(
            self.config,
            self.root / "progress-cache",
            source_mode="archive",
            max_steps_before_stop=2,
        )
        configurations = pd.DataFrame([vars(self.config)])
        results = {(self.config.r, self.config.q): result}
        figures = []

        try:
            with mock.patch.object(
                grid_plotting, "report_progress"
            ) as reporter:
                figures.append(
                    grid_plotting.plot_relative_error_grid(
                        configurations,
                        results,
                        eps=0.1,
                        show_progress=True,
                    )
                )
                figures.append(
                    grid_plotting.plot_sample_size_grid(
                        configurations,
                        results,
                        show_progress=True,
                    )
                )
                figures.append(
                    grid_plotting.plot_allocation_ratio_grid(
                        configurations,
                        results,
                        show_progress=True,
                    )
                )
        finally:
            for figure in figures:
                plt.close(figure)

        self.assertEqual(
            [call.args[0] for call in reporter.call_args_list],
            [
                "Plot 3: completed subplot 1/1 (r=10%, q=20%)",
                "Plot 4: completed subplot 1/1 (r=10%, q=20%)",
                "Plot 5: completed subplot 1/1 (r=10%, q=20%)",
            ],
        )

    def test_plot_three_keeps_each_panel_history_and_adds_bands(self):
        configurations = pd.DataFrame(
            [
                {"r": 0.1, "q": 0.1},
                {"r": 0.1, "q": 0.2},
            ]
        )
        levels = grid_plotting.RELATIVE_ERROR_QUANTILE_LEVELS

        def make_result(q, history):
            upper = np.linspace(0.1, 0.2, history, dtype=np.float32)
            quantiles = np.multiply.outer(levels, upper).astype(np.float32)
            q95_index = int(np.flatnonzero(np.isclose(levels, 0.95))[0])
            return {
                "r": 0.1,
                "q": q,
                "n": np.asarray([10, 11, 12]),
                "q95_relative_error": quantiles[q95_index].copy(),
                "relative_error_quantile_levels": levels.copy(),
                "relative_error_quantiles": quantiles,
            }

        results = {
            (0.1, 0.1): make_result(0.1, 2),
            (0.1, 0.2): make_result(0.2, 5),
        }
        figure = grid_plotting.plot_relative_error_grid(
            configurations,
            results,
            eps=0.1,
            max_iterations_before_stop=5,
        )
        try:
            short_axis, long_axis = figure.axes[:2]
            self.assertEqual(short_axis.get_title(), r"$r=10\%$")
            self.assertEqual(long_axis.get_title(), "")
            self.assertEqual(short_axis.get_ylabel(), "$q=10\\%$\nrelative error")
            self.assertEqual(long_axis.get_ylabel(), "$q=20\\%$\nrelative error")
            np.testing.assert_allclose(short_axis.get_xlim(), (1.0, 0.0))
            np.testing.assert_allclose(long_axis.get_xlim(), (4.0, 0.0))
            self.assertFalse(
                short_axis.get_shared_x_axes().joined(short_axis, long_axis)
            )

            short_red = [
                line
                for line in short_axis.lines
                if line.get_color() == grid_plotting.RED
            ]
            long_red = [
                line
                for line in long_axis.lines
                if line.get_color() == grid_plotting.RED
            ]
            self.assertEqual(len(short_red[0].get_xdata()), 2)
            self.assertEqual(len(long_red[0].get_xdata()), 5)
            self.assertEqual(len(short_axis.collections), 11)
            self.assertEqual(len(long_axis.collections), 11)
            np.testing.assert_allclose(
                short_axis.collections[-2].get_facecolor()[0],
                grid_plotting.to_rgba(grid_plotting.DARK),
            )
            np.testing.assert_allclose(
                short_axis.collections[-1].get_facecolor()[0],
                grid_plotting.to_rgba(grid_plotting.GREY),
            )
            self.assertEqual(
                figure.axes[-1].get_title(),
                "percentile of relative error",
            )
            for axis in (short_axis, long_axis):
                panel_text = [text.get_text() for text in axis.texts]
                self.assertNotIn("median n = 11", panel_text)
                self.assertFalse(
                    any(
                        "history=" in text or "m=" in text
                        for text in panel_text
                    )
                )
            self.assertEqual(figure.texts, [])
        finally:
            plt.close(figure)

    def test_grid_loading_reports_timestamped_progress_and_cache_hits(self):
        configurations = pd.DataFrame([vars(self.config)])
        cache_dir = self.root / "grid-progress-cache"

        with mock.patch.object(
            grid_plotting, "report_progress"
        ) as reporter:
            grid_plotting.load_grid_results(
                configurations,
                cache_dir,
                source_mode="archive",
                max_replications=1,
                max_steps_before_stop=2,
                show_progress=True,
            )
        messages = [call.args[0] for call in reporter.call_args_list]
        self.assertEqual(
            messages[0],
            "Grid load: starting configuration 1/1 (r=10%, q=20%)",
        )
        self.assertEqual(
            messages[1],
            (
                "Grid load: configuration 1/1 (r=10%, q=20%): "
                "read 1/1 replication files"
            ),
        )
        self.assertIn("processed in", messages[2])

        with mock.patch.object(
            grid_plotting, "report_progress"
        ) as reporter:
            grid_plotting.load_grid_results(
                configurations,
                cache_dir,
                source_mode="archive",
                max_replications=1,
                max_steps_before_stop=2,
                show_progress=True,
            )
        self.assertIn("cache hit in", reporter.call_args_list[1].args[0])

        output = io.StringIO()
        with redirect_stdout(output):
            grid_plotting.report_progress("timestamp check")
        self.assertRegex(
            output.getvalue(),
            (
                r"^\[\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}"
                r"[+-]\d{2}:\d{2}\] timestamp check\r?\n$"
            ),
        )


if __name__ == "__main__":
    unittest.main()
