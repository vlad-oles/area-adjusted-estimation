"""Check grid semantics without importing MPI or running replications.

The runner executes simulations at module scope, so these tests execute only
its configuration and output-path statements with standard-library dependencies.
"""

import ast
import io
import json
import os
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNNER_PATH = ROOT / "simulations" / "simulate.py"
TREE = ast.parse(RUNNER_PATH.read_text(encoding="utf-8"))


def assigned_name(node):
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    return None


CONFIG_START = next(i for i, node in enumerate(TREE.body) if assigned_name(node) == "params_path")
CONFIG_END = next(i for i, node in enumerate(TREE.body) if assigned_name(node) == "comm")
CONFIG_CODE = compile(ast.Module(body=TREE.body[CONFIG_START:CONFIG_END], type_ignores=[]), str(RUNNER_PATH), "exec")
RUN_LOOP = next(node for node in TREE.body if isinstance(node, ast.For) and isinstance(node.iter, ast.Name) and node.iter.id == "configurations")
PATH_CODE = compile(ast.Module(body=RUN_LOOP.body[:2], type_ignores=[]), str(RUNNER_PATH), "exec")


class SimulationGridNotationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.params = {
            "eps": 0.1,
            "alpha": 0.05,
            "p1": 0.1,
            "p2": 0.002,
            "N1dot": 20,
            "N2dot": 980,
            "px_per_km2": 1,
        }
        (self.root / "map_params.json").write_text(json.dumps(self.params))
        self.addCleanup(self.temporary.cleanup)

    def configurations(self, grid=None):
        if grid is not None:
            (self.root / "map_params_grid.json").write_text(json.dumps(grid))
        namespace = {
            "root_dir": str(self.root),
            "json": json,
            "os": os,
            # The production code uses json.load(open(...)); StringIO avoids
            # leaving real file handles open while evaluating that code.
            "open": lambda path: io.StringIO(Path(path).read_text()),
        }
        exec(CONFIG_CODE, namespace)
        return namespace["configurations"]

    def output_path(self, configuration):
        ps, Ns, q, r = configuration
        namespace = {
            "root_dir": str(self.root), "eps": self.params["eps"],
            "alpha": self.params["alpha"], "ps": ps, "Ns": Ns,
            "q": q, "r": r, "os": os,
        }
        exec(PATH_CODE, namespace)
        return Path(namespace["sim_dir"]).name

    def test_current_grid_preserves_values_and_physical_scenario_order(self):
        grid = json.loads((ROOT / "simulations" / "map_params_grid.json").read_text())
        table_s1 = json.loads((ROOT / "simulations" / "map_params.json").read_text())
        original_r = table_s1["N1dot"] / (table_s1["N1dot"] + table_s1["N2dot"])
        original_q = table_s1["p2"] * table_s1["N2dot"] / table_s1["N1dot"]
        prevalence = [0.001, 0.0025, original_r, 0.01, 0.025]
        omission_ratio = [0.05, 0.1, 0.25, 0.5, original_q, 1.0, 2.0]
        self.assertEqual(grid["r"], prevalence)
        self.assertEqual(grid["q"], omission_ratio)
        configurations = self.configurations(grid)
        self.assertEqual(len(prevalence) * len(omission_ratio), 35)
        self.assertEqual(len(configurations), 36)  # 35 grid cells plus standalone baseline.
        self.assertEqual(configurations[0], ({1: 0.1, 2: 0.002}, {1: 20, 2: 980}, None, None))
        expected = []
        for mapped_fraction in prevalence:
            N1 = round(mapped_fraction * 1000)
            N2 = 1000 - N1
            for ratio in omission_ratio:
                expected.append(({1: 0.1, 2: ratio * N1 / N2}, {1: N1, 2: N2}, ratio, mapped_fraction))
        self.assertEqual(configurations[1:], expected)

    def test_original_configuration_is_unchanged_without_grid(self):
        self.assertEqual(self.configurations(), [({1: 0.1, 2: 0.002}, {1: 20, 2: 980}, None, None)])

    def test_rounding_and_omission_derivation_use_new_meanings(self):
        ps, Ns, q, r = self.configurations({"r": [0.1234], "q": [0.5]})[1]
        self.assertEqual(Ns, {1: 123, 2: 877})
        self.assertEqual((q, r), (0.5, 0.1234))
        self.assertAlmostEqual(ps[2] * Ns[2] / Ns[1], q)

    def test_mapped_prevalence_boundaries_report_r(self):
        for r in [0, -0.1, 1, 1.1]:
            with self.subTest(r=r), self.assertRaisesRegex(ValueError, "r must be between 0 and 1"):
                self.configurations({"r": [r], "q": [0.5]})

    def test_rounded_empty_mapped_classes_report_r(self):
        for r in [0.0001, 0.9999]:
            with self.subTest(r=r), self.assertRaisesRegex(ValueError, r"r=.*produces an empty mapped class"):
                self.configurations({"r": [r], "q": [0.5]})

    def test_omission_ratio_derives_valid_and_invalid_p2_boundaries(self):
        configurations = self.configurations({"r": [0.2], "q": [0, 4]})
        self.assertEqual([config[0][2] for config in configurations[1:]], [0, 1])
        for q in [-0.1, 4.1]:
            with self.subTest(q=q), self.assertRaisesRegex(ValueError, rf"q={q}, r=0.2 produces invalid p2="):
                self.configurations({"r": [0.2], "q": [q]})

    def test_output_labels_match_new_meanings_and_keep_original_path(self):
        original, grid = self.configurations({"r": [0.01], "q": [0.5]})
        self.assertEqual(self.output_path(original), "eps=0.1,alpha=0.05,p1=0.1000,p2=0.0020,N1=20,N2=980")
        self.assertEqual(self.output_path(grid), "eps=0.1,alpha=0.05,p1=0.1000,p2=0.0051,N1=10,N2=990,q=0.5,r=0.01")


if __name__ == "__main__":
    unittest.main()