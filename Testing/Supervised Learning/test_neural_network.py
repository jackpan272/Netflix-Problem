"""Check backpropagation, target separation, and the observed-zero mask."""
import unittest
from types import SimpleNamespace
import numpy as np
from neural_network import Network, encode, split_clues


class NetworkTests(unittest.TestCase):
    def test_gradients_against_finite_differences(self):
        model = Network(3, hidden=2, seed=4)
        x = np.random.default_rng(8).normal(size=(2, 6))
        target = np.array([[1., np.nan, -0.3], [np.nan, 0.7, np.nan]])
        _, gradient = model.loss_and_gradients(x, target, 0.03)
        step = 1e-6
        for name, parameter in model.params.items():
            for index in np.ndindex(parameter.shape):
                old = parameter[index]
                parameter[index] = old + step
                plus, _ = model.loss_and_gradients(x, target, 0.03)
                parameter[index] = old - step
                minus, _ = model.loss_and_gradients(x, target, 0.03)
                parameter[index] = old
                self.assertAlmostEqual(gradient[name][index], (plus - minus) / (2 * step), places=7)

    def test_mask_distinguishes_missing_and_zero_residual(self):
        visible = np.array([[3., np.nan]])
        x, baseline = encode(visible, np.array([3., 3.]))
        np.testing.assert_array_equal(x, [[0., 0., 1., 0.]])
        np.testing.assert_array_equal(baseline, [[3., 3.]])

    def test_hidden_targets_never_enter_input(self):
        ratings = np.arange(1., 16.)[None, :]
        visible, hidden = split_clues(ratings, np.random.default_rng(11))
        self.assertEqual(np.isfinite(visible).sum(), 10)
        self.assertEqual(np.isfinite(hidden).sum(), 5)
        self.assertFalse(np.any(np.isfinite(visible) & np.isfinite(hidden)))
        x, _ = encode(visible, np.full(15, 3.))
        self.assertTrue(np.all(x[0, :15][np.isfinite(hidden[0])] == 0))

    def test_training_learns_synthetic_user_preferences(self):
        # Same overall mean for both user types; movie preference must be learned.
        ratings = np.tile([[5., 5., 1., 1.], [1., 1., 5., 5.]], (16, 1))
        means = np.full(4, 3.)
        model = Network(4, hidden=4, seed=2)
        args = SimpleNamespace(batch_size=16, weight_decay=0., momentum=0.9, learning_rate=0.03)
        velocity = {name: np.zeros_like(value) for name, value in model.params.items()}
        visible, hidden = np.full_like(ratings, np.nan), np.full_like(ratings, np.nan)
        visible[:, [0, 2]] = ratings[:, [0, 2]]
        hidden[:, [1, 3]] = ratings[:, [1, 3]]
        x, baseline = encode(visible, means)
        start, _ = model.loss_and_gradients(x, hidden - baseline, 0.)
        # Two opposing clues distinguish the two types even after centering.
        for _ in range(150):
            _, gradients = model.loss_and_gradients(x, hidden - baseline, 0.)
            for name in model.params:
                velocity[name] = args.momentum * velocity[name] + gradients[name]
                model.params[name] -= args.learning_rate * velocity[name]
        end, _ = model.loss_and_gradients(x, hidden - baseline, 0.)
        self.assertLess(end, start * 0.3)


if __name__ == "__main__":
    unittest.main()
