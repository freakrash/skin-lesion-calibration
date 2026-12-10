"""Checks against hand-computed values and exact properties. No dataset needed.

    python -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import torch

from skinlesion import metrics
from skinlesion.calibration import fit_temperature
from skinlesion.clinical import operating_point, referral_probability
from skinlesion.data import augment, channel_stats, to_model_input
from skinlesion.model import build_model
from skinlesion.train import class_weights


class TestMetrics(unittest.TestCase):
    def test_ece_hand_computed(self):
        # 4 predictions, all with confidence 0.8, 2 of them correct -> accuracy 0.5,
        # one occupied bin, ECE = |0.5 - 0.8| = 0.3
        probs = np.array([[0.8, 0.2]] * 4)
        labels = np.array([0, 0, 1, 1])
        self.assertAlmostEqual(metrics.ece(probs, labels, n_bins=10), 0.3, places=12)

    def test_ece_two_bins(self):
        # bin A: conf 0.6, 3 cases, all correct -> gap 0.4, weight 3/5
        # bin B: conf 0.9, 2 cases, 1 correct   -> gap 0.4, weight 2/5   => ECE 0.4
        probs = np.array([[0.6, 0.4]] * 3 + [[0.9, 0.1]] * 2)
        labels = np.array([0, 0, 0, 0, 1])
        self.assertAlmostEqual(metrics.ece(probs, labels, n_bins=10), 0.4, places=12)

    def test_perfectly_calibrated_has_zero_ece(self):
        probs = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(metrics.ece(probs, np.array([0, 1]), n_bins=15), 0.0)

    def test_nll_and_brier_known_values(self):
        probs = np.array([[0.5, 0.5], [0.25, 0.75]])
        labels = np.array([0, 1])
        self.assertAlmostEqual(metrics.nll(probs, labels), -(np.log(0.5) + np.log(0.75)) / 2, places=12)
        self.assertAlmostEqual(metrics.brier(probs, labels), (0.5 + 0.125) / 2, places=12)

    def test_softmax_rows_sum_to_one_and_uniform_at_high_temperature(self):
        logits = np.array([[1000.0, 0.0, -1000.0], [0.1, 0.2, 0.3]])
        p = metrics.softmax(logits, 1.0)
        self.assertTrue(np.allclose(p.sum(axis=1), 1.0) and np.isfinite(p).all())
        self.assertTrue(np.allclose(metrics.softmax(logits[1:], 1e6), 1 / 3, atol=1e-6))

    def test_per_class_sensitivity(self):
        probs = np.eye(3)[[0, 0, 1, 2, 2, 2]].astype(float)  # predictions 0,0,1,2,2,2
        labels = np.array([0, 1, 1, 2, 2, 0])
        self.assertEqual(metrics.per_class_sensitivity(probs, labels), [0.5, 0.5, 1.0])

    def test_bootstrap_interval_contains_point_estimate(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, 3, size=300)
        logits = rng.normal(size=(300, 3)) + 2.0 * np.eye(3)[labels]
        probs = metrics.softmax(logits, 1.0)
        point = metrics.all_metrics(probs, labels, 10)
        ci = metrics.bootstrap_ci(probs, labels, 10, n_bootstrap=200, seed=0, level=0.95)
        for name in ("accuracy", "macro_auc", "nll"):
            self.assertLessEqual(ci[name][0], point[name])
            self.assertGreaterEqual(ci[name][1], point[name])


class TestTemperature(unittest.TestCase):
    def test_recovers_known_temperature(self):
        # Labels are sampled from softmax(z). If the model reports logits 3*z it is
        # overconfident by exactly a factor 3, so the fitted temperature must be ~3.
        rng = np.random.default_rng(0)
        z = rng.normal(size=(20000, 4)) * 1.5
        p = metrics.softmax(z, 1.0)
        labels = np.array([rng.choice(4, p=row) for row in p])
        self.assertAlmostEqual(fit_temperature(3.0 * z, labels), 3.0, delta=0.15)

    def test_scaling_does_not_change_predicted_class(self):
        logits = np.random.default_rng(1).normal(size=(50, 7))
        a = metrics.softmax(logits, 1.0).argmax(axis=1)
        b = metrics.softmax(logits, 2.7).argmax(axis=1)
        self.assertTrue((a == b).all())


class TestClinical(unittest.TestCase):
    def test_referral_probability_sums_chosen_classes(self):
        probs = np.array([[0.1, 0.2, 0.3, 0.4]])
        self.assertAlmostEqual(referral_probability(probs, [0, 3])[0], 0.5)

    def test_operating_point_counts(self):
        p = np.array([0.9, 0.8, 0.2, 0.7, 0.1, 0.3])
        truth = np.array([True, True, True, False, False, False])
        op = operating_point(p, truth, 0.5)
        self.assertEqual(op["counts"], {"tp": 2, "fp": 1, "fn": 1, "tn": 2})
        self.assertAlmostEqual(op["sensitivity"], 2 / 3)
        self.assertAlmostEqual(op["specificity"], 2 / 3)
        self.assertEqual(op["missed_referrals"], 1)


class TestDataAndModel(unittest.TestCase):
    def test_standardisation_uses_given_statistics(self):
        images = np.random.default_rng(0).integers(0, 256, size=(64, 28, 28, 3), dtype=np.uint8)
        mean, std = channel_stats(images)
        x = to_model_input(images, mean, std)
        self.assertEqual(tuple(x.shape), (64, 3, 28, 28))
        self.assertTrue(torch.allclose(x.mean(dim=(0, 2, 3)), torch.zeros(3), atol=1e-4))
        self.assertTrue(torch.allclose(x.std(dim=(0, 2, 3)), torch.ones(3), atol=1e-3))

    def test_augmentation_only_rearranges_pixels(self):
        x = torch.rand(32, 3, 28, 28, generator=torch.Generator().manual_seed(0))
        y = augment(x, torch.Generator().manual_seed(1))
        self.assertFalse(torch.equal(x, y))
        for i in range(len(x)):  # same multiset of values per image and channel
            self.assertTrue(torch.equal(x[i].flatten(1).sort(dim=1).values, y[i].flatten(1).sort(dim=1).values))

    def test_class_weights(self):
        labels = np.array([0] * 6 + [1] * 2 + [2] * 4)
        w = class_weights(labels, 3, "inverse_frequency")
        self.assertTrue(torch.allclose(w, torch.tensor([12 / 18, 12 / 6, 12 / 12])))
        self.assertIsNone(class_weights(labels, 3, "none"))
        # each class contributes the same total weight
        self.assertTrue(np.allclose([w[c].item() * (labels == c).sum() for c in range(3)], 4.0))

    def test_model_output_shape(self):
        out = build_model(7)(torch.zeros(2, 3, 28, 28))
        self.assertEqual(tuple(out.shape), (2, 7))


if __name__ == "__main__":
    unittest.main()
