"""Regression tests for the sequential area estimator."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch

import estimate_area as estimator


class SequentialSamplingTests(unittest.TestCase):
    def test_stratum_selection_uses_the_current_ratio_and_assigns_ties_to_two(self):
        # Equal areas give a tie after the initial pair. With areas 64 and 100,
        # the next target ratio is about 0.554 after three labels, just above 1/2.
        for area1 in (100, 64):
            with self.subTest(area1=area1):
                labels = Mock(side_effect=[2, 1, 2, 1])
                expected_area = (area1 + 100) / 2
                intervals = [(0, 200), (0, 200), (expected_area - 1, expected_area + 1)]
                with patch.object(estimator, "credible_interval", side_effect=intervals):
                    estimate, _, _, history = estimator.estimate_area(area1, 100, .1, .05, simulate=labels)

                self.assertEqual(labels.call_args_list, [call(1), call(2), call(2), call(1)])
                self.assertEqual(
                    [(row["n1"], row["n2"], row["x1"], row["x2"]) for row in history],
                    [(1, 1, 1, 1), (1, 2, 1, 1), (2, 2, 1, 1)],
                )
                self.assertEqual([row["achieved"] for row in history], [False, False, True])
                self.assertEqual(estimate, expected_area)

    def test_interrupted_initialization_resumes_with_the_second_stratum(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run.checkpoint.json"
            with patch("builtins.input", side_effect=["2", KeyboardInterrupt]), \
                    patch.object(estimator, "credible_interval") as interval:
                with self.assertRaises(KeyboardInterrupt):
                    estimator.estimate_area(10, 1000, .1, .05, checkpoint_file=checkpoint)
                interval.assert_not_called()

            saved = estimator.load_checkpoint(checkpoint)
            with patch.object(estimator, "prompt_sample", side_effect=[1]) as labels, \
                    patch.object(estimator, "credible_interval", return_value=(999, 1001)):
                estimate, _, _, history = estimator.estimate_area(
                    10, 1000, .1, .05, checkpoint_file=checkpoint, resume_state=saved,
                )

            labels.assert_called_once_with(2)
            self.assertEqual(estimate, 1000)
            self.assertEqual([(row["n1"], row["n2"]) for row in history], [(1, 1)])
            self.assertFalse(checkpoint.exists())

    def test_prompt_accepts_only_reference_class_labels(self):
        with patch("builtins.input", side_effect=["0", "three", "3", " 2 "]) as read:
            self.assertEqual(estimator.prompt_sample(1), 2)
        self.assertEqual(read.call_count, 4)

    def test_resume_rechecks_saved_observation_before_requesting_another_label(self):
        with TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "run.checkpoint.json"
            with patch("builtins.input", side_effect=["1", "2"]), \
                    patch.object(estimator, "credible_interval", side_effect=KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    estimator.estimate_area(10, 1000, .1, .05, checkpoint_file=checkpoint)

            saved = estimator.load_checkpoint(checkpoint)
            with patch("builtins.input") as read, \
                    patch.object(estimator, "credible_interval", return_value=(9.5, 10.5)):
                estimate, _, _, _ = estimator.estimate_area(
                    10, 1000, .1, .05, checkpoint_file=checkpoint, resume_state=saved,
                )
            read.assert_not_called()
            self.assertEqual(estimate, 10)
