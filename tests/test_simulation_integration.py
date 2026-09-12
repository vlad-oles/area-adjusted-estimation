"""Exercise resume, publication and diagnostics without MPI or real simulations."""

import ast
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "simulations" / "simulate.py"
TREE = ast.parse(RUNNER_PATH.read_text(encoding="utf-8"))
LOOP_INDEX = next(i for i, node in enumerate(TREE.body) if isinstance(node, ast.For)
                  and isinstance(node.iter, ast.Name) and node.iter.id == "configurations")
TAIL_CODE = compile(ast.Module(body=TREE.body[LOOP_INDEX:], type_ignores=[]), str(RUNNER_PATH), "exec")


def isolated_function(name, namespace):
    node = next(node for node in TREE.body if isinstance(node, ast.FunctionDef) and node.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(RUNNER_PATH), "exec"), namespace)
    return namespace[name]


REPLICATION_RNG = isolated_function("replication_rng", {"np": np})
CONFIG = ({1: 0.1, 2: 0.5 * 10 / 990}, {1: 10, 2: 990}, 0.5, 0.01)


def scenario_name(configuration, legacy=False):
    ps, Ns, q, r = configuration
    stem = f"eps=0.1,alpha=0.05,p1={ps[1]:.4f},p2={ps[2]:.4f},N1={Ns[1]:.0f},N2={Ns[2]:.0f}"
    if q is not None:
        stem += f",q={r if legacy else q!r},r={q if legacy else r!r}"
    return stem


class SimulationResumeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def run_tail(self, root=None, configurations=None, n=3, rank=0, size=1, fail_write=False):
        root = root or self.root
        configurations = configurations or [CONFIG]
        events = []
        estimates = []
        stdout, stderr = io.StringIO(), io.StringIO()

        class Frame:
            def __init__(self, data, columns):
                self.data = data

            def to_csv(self, path, index):
                events.append(("write", Path(path)))
                Path(path).write_text(json.dumps(self.data), encoding="utf-8")
                if fail_write:
                    raise OSError("interrupted write")

        def replace(source, destination):
            events.append(("replace", Path(source), Path(destination)))
            os.replace(source, destination)

        def estimate_area(eps, alpha, ps, Ns, rng):
            values = rng.random(4).tolist()
            estimates.append((ps.copy(), Ns.copy(), values))
            events.append(("estimate",))
            return 0, [values]

        namespace = {
            "root_dir": str(root), "configurations": configurations,
            "eps": 0.1, "alpha": 0.05, "n_simulations": n,
            "rank": rank, "size": size,
            "os": SimpleNamespace(path=os.path, makedirs=os.makedirs, replace=replace),
            "np": np, "time": SimpleNamespace(ctime=lambda: "test-time"),
            "pd": SimpleNamespace(DataFrame=Frame), "estimate_area": estimate_area,
            "replication_rng": REPLICATION_RNG,
            "RATIO_COL": "sampling_ratio", "P1_HAT_COL": "p1_hat",
            "P2_HAT_COL": "p2_hat", "AREA_COL": "N_dot1",
            "sys": SimpleNamespace(stdout=stdout, stderr=stderr),
            "comm": SimpleNamespace(Barrier=lambda: events.append(("barrier",))),
            "print": lambda *args, **kwargs: None,
        }
        exec(TAIL_CODE, namespace)
        self.assertEqual(events[-1], ("barrier",))
        return estimates, events

    def test_archives_in_both_locations_and_notations_skip_the_cell(self):
        for legacy in (False, True):
            for subdirectory in ("", "grid"):
                with self.subTest(legacy=legacy, location=subdirectory):
                    root = self.root / f"case-{legacy}-{subdirectory}"
                    archive = root / subdirectory / (scenario_name(CONFIG, legacy) + ".tar.gz")
                    archive.parent.mkdir(parents=True)
                    archive.write_bytes(b"existing archive")
                    estimates, events = self.run_tail(root=root)
                    self.assertEqual(estimates, [])
                    self.assertEqual(events, [("barrier",)])
                    self.assertEqual(archive.read_bytes(), b"existing archive")

    def test_completed_archive_takes_precedence_over_partial_directory(self):
        current = self.root / scenario_name(CONFIG)
        current.mkdir()
        (current / "replication_0.csv.partial").write_text("unfinished")
        archive = self.root / "grid" / (scenario_name(CONFIG, legacy=True) + ".tar.gz")
        archive.parent.mkdir()
        archive.write_bytes(b"completed")
        estimates, _ = self.run_tail()
        self.assertEqual(estimates, [])
        self.assertFalse((current / "replication_0.csv").exists())

    def test_existing_directories_resume_in_place_for_both_notations_and_locations(self):
        for legacy in (False, True):
            for subdirectory in ("", "grid"):
                with self.subTest(legacy=legacy, location=subdirectory):
                    root = self.root / f"case-{legacy}-{subdirectory}"
                    existing = root / subdirectory / scenario_name(CONFIG, legacy)
                    existing.mkdir(parents=True)
                    completed = existing / "replication_0.csv"
                    completed.write_text("preserved completed result")
                    estimates, events = self.run_tail(root=root)
                    self.assertEqual(len(estimates), 2)
                    self.assertEqual(completed.read_text(), "preserved completed result")
                    self.assertEqual({path.name for path in existing.glob("*.csv")},
                                     {f"replication_{i}.csv" for i in range(3)})
                    self.assertTrue(all(event[1].parent == existing for event in events if event[0] == "write"))
                    if existing != root / scenario_name(CONFIG):
                        self.assertFalse((root / scenario_name(CONFIG)).exists())

    def test_first_existing_directory_is_used_as_one_coherent_history(self):
        selected = self.root / "grid" / scenario_name(CONFIG)
        alternative = self.root / scenario_name(CONFIG, legacy=True)
        selected.mkdir(parents=True)
        alternative.mkdir()
        (selected / "replication_1.csv").write_text("selected")
        (alternative / "replication_0.csv").write_text("alternative")
        estimates, _ = self.run_tail()
        self.assertEqual(len(estimates), 2)
        self.assertEqual((selected / "replication_1.csv").read_text(), "selected")
        self.assertEqual((alternative / "replication_0.csv").read_text(), "alternative")
        self.assertEqual(len(list(selected.glob("*.csv"))), 3)
        self.assertEqual(len(list(alternative.glob("*.csv"))), 1)

    def test_partial_file_is_replaced_only_after_the_csv_write_finishes(self):
        directory = self.root / scenario_name(CONFIG)
        directory.mkdir()
        partial = directory / "replication_0.csv.partial"
        partial.write_text("interrupted old contents")
        estimates, events = self.run_tail(n=1)
        self.assertEqual(len(estimates), 1)
        final = directory / "replication_0.csv"
        self.assertTrue(final.is_file())
        self.assertFalse(partial.exists())
        self.assertEqual([event[0] for event in events], ["estimate", "write", "replace", "barrier"])
        self.assertEqual(events[2], ("replace", partial, final))
        self.assertEqual(json.loads(final.read_text()), [estimates[0][2]])

    def test_interrupted_csv_write_never_publishes_a_completed_replication(self):
        with self.assertRaisesRegex(OSError, "interrupted write"):
            self.run_tail(n=1, fail_write=True)
        directory = self.root / scenario_name(CONFIG)
        self.assertTrue((directory / "replication_0.csv.partial").is_file())
        self.assertFalse((directory / "replication_0.csv").exists())
        estimates, _ = self.run_tail(n=1)
        self.assertEqual(len(estimates), 1)
        self.assertTrue((directory / "replication_0.csv").is_file())
        self.assertFalse((directory / "replication_0.csv.partial").exists())

    def test_standalone_baseline_archive_is_also_reused(self):
        baseline = (CONFIG[0], CONFIG[1], None, None)
        archive = self.root / (scenario_name(baseline) + ".tar.gz")
        archive.write_bytes(b"baseline")
        estimates, _ = self.run_tail(configurations=[baseline])
        self.assertEqual(estimates, [])

    def test_replications_are_identical_after_resume_and_mpi_repartitioning(self):
        reference = self.root / "reference"
        resumed = self.root / "resumed"
        self.run_tail(root=reference, n=6)
        self.run_tail(root=resumed, n=2)
        for rank in range(3):
            self.run_tail(root=resumed, n=6, rank=rank, size=3)
        for i in range(6):
            relative = Path(scenario_name(CONFIG)) / f"replication_{i}.csv"
            self.assertEqual((reference / relative).read_bytes(), (resumed / relative).read_bytes())


class ReplicationRandomnessTests(unittest.TestCase):
    def draws(self, ps=None, Ns=None, replication=4):
        return REPLICATION_RNG(ps or CONFIG[0], Ns or CONFIG[1], replication).random(12)

    def test_repeated_stream_is_independent_of_other_calls_and_dictionary_order(self):
        reference = self.draws()
        self.draws(replication=900)
        self.draws(ps={1: 0.2, 2: CONFIG[0][2]})
        actual = self.draws(ps={2: CONFIG[0][2], 1: 0.1}, Ns={2: 990, 1: 10})
        np.testing.assert_array_equal(actual, reference)

    def test_changing_replication_or_any_physical_parameter_changes_stream(self):
        reference = self.draws()
        variations = [self.draws(replication=5)]
        for key in (1, 2):
            ps = CONFIG[0].copy()
            ps[key] = np.nextafter(ps[key], np.inf)
            variations.append(self.draws(ps=ps))
            Ns = CONFIG[1].copy()
            Ns[key] += 1
            variations.append(self.draws(Ns=Ns))
        for actual in variations:
            self.assertFalse(np.array_equal(actual, reference))


class IntegrationDiagnosticTests(unittest.TestCase):
    def diagnostic_function(self, quad_result):
        stderr = io.StringIO()
        namespace = {
            "np": np, "sys": SimpleNamespace(stderr=stderr),
            "scipy": SimpleNamespace(
                __version__="test", integrate=SimpleNamespace(quad=lambda *args, **kwargs: quad_result),
                special=SimpleNamespace(beta=lambda *args: 1.0, betaln=lambda *args: 0.0)),
            "beta_pdf_cached": lambda *args: lambda value: 1.0,
            "beta_cdf_cached": lambda *args: lambda value: max(0, min(1, value)),
            "_integration_diagnostic_reported": False,
            "rank": 2, "replication": 7, "q": CONFIG[2], "r": CONFIG[3], "ps": CONFIG[0],
        }
        return isolated_function("Ndot1_cdf", namespace), namespace, stderr

    def test_successful_integration_does_not_emit_diagnostics(self):
        cdf, namespace, stderr = self.diagnostic_function((0.4, 1e-8, {"neval": 21, "last": 1}))
        self.assertEqual(cdf(20, {1: 1.5, 2: 2.5}, {1: 5.5, 2: 6.5}, CONFIG[1]), 0.4)
        self.assertEqual(stderr.getvalue(), "")
        self.assertFalse(namespace["_integration_diagnostic_reported"])

    def test_failed_integration_reports_full_context_once(self):
        cdf, namespace, stderr = self.diagnostic_function((0.4, 1e-3, {"neval": 42, "last": 2}, "roundoff"))
        for _ in range(2):
            self.assertEqual(cdf(20, {1: 1.5, 2: 2.5}, {1: 5.5, 2: 6.5}, CONFIG[1]), 0.4)
        lines = stderr.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("INTEGRATION_DIAGNOSTIC "))
        diagnostic = ast.literal_eval(lines[0].split(" ", 1)[1])
        self.assertEqual((diagnostic["rank"], diagnostic["replication"]), (2, 7))
        self.assertEqual((diagnostic["q"], diagnostic["r"]), (0.5, 0.01))
        self.assertEqual(diagnostic["quad_message"], "roundoff")
        self.assertEqual(diagnostic["Ns"], CONFIG[1])
        self.assertEqual(diagnostic["as"], {1: 1.5, 2: 2.5})
        self.assertEqual(diagnostic["n1"], 6)
        self.assertTrue(namespace["_integration_diagnostic_reported"])


if __name__ == "__main__":
    unittest.main()
