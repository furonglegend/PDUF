import math
import unittest

from budgeted_pref.risk import beta_expected_label_variance, risk_reduction_per_cost, sharp_acquisition, update_risk


class RiskTests(unittest.TestCase):
    def test_update_risk(self):
        self.assertAlmostEqual(update_risk(0.5, 2.0), 1.0)
        self.assertEqual(update_risk(1.0, 2.0), 0.0)
        self.assertEqual(update_risk(0.5, 0.0), 0.0)

    def test_beta_one_step_variance_matches_direct_enumeration(self):
        # Independently enumerate the two possible observations, without using
        # the closed-form implementation under test.
        for a, b, w in ((2, 2, 1), (1.5, 3.0, 0.7), (4.0, 2.0, 2.0)):
            n = a + b
            q = a / n
            posterior_a = (a + w) * b / (n + w) ** 2
            posterior_b = a * (b + w) / (n + w) ** 2
            expected = q * posterior_a + (1 - q) * posterior_b
            self.assertAlmostEqual(beta_expected_label_variance(a, b, w), expected, places=12)
            self.assertAlmostEqual(expected, q * (1 - q) * n * (n + 2 * w) / (n + w) ** 2, places=12)

    def test_beta_variance_reduction_identity(self):
        for a, b, w in ((2, 2, 1), (1.5, 3.0, 0.7), (4.0, 2.0, 2.0)):
            n = a + b
            q = a / n
            reduction = q * (1 - q) - beta_expected_label_variance(a, b, w)
            self.assertAlmostEqual(reduction, q * (1 - q) * (w / (n + w)) ** 2, places=12)

    def test_risk_per_cost(self):
        absolute, score = risk_reduction_per_cost(0.5, 2.0, 2.0, 2, 2)
        self.assertAlmostEqual(absolute, 0.04)
        self.assertAlmostEqual(score, 0.02)
        _, cheaper = risk_reduction_per_cost(0.5, 2.0, 1.0, 2, 2)
        self.assertAlmostEqual(cheaper, score * 2)

    def test_calibrated_mean_preserves_evidence_concentration(self):
        q, a, b, w, sensitivity = 0.6, 1.0, 3.0, 0.7, 1.5
        n = a + b
        alpha, beta = n * q, n * (1 - q)
        self.assertNotEqual(q, a / n)
        self.assertEqual((alpha, beta), (2.4, 1.6))
        posterior_a_mean = (alpha + w) / (n + w)
        posterior_b_mean = alpha / (n + w)
        expected_variance = (
            q * posterior_a_mean * (1 - posterior_a_mean)
            + (1 - q) * posterior_b_mean * (1 - posterior_b_mean)
        )
        expected_reduction = q * (1 - q) - expected_variance
        absolute, score = risk_reduction_per_cost(q, sensitivity, 2.0, a, b, w, 0.5)
        self.assertAlmostEqual(expected_reduction, q * (1 - q) - beta_expected_label_variance(alpha, beta, w), places=12)
        self.assertAlmostEqual(absolute, sensitivity ** 2 * expected_reduction, places=12)
        self.assertAlmostEqual(score / sensitivity ** 2, expected_reduction / 2.5, places=12)
        self.assertEqual(risk_reduction_per_cost(0.0, sensitivity, 2.0, a, b, w), (0.0, 0.0))
        self.assertEqual(risk_reduction_per_cost(1.0, sensitivity, 2.0, a, b, w), (0.0, 0.0))

    def test_sharp_matches_two_outcome_gradient_ratio(self):
        for z in (-3.0, -0.4, 0.7, 4.0):
            g_a = 1.0 / (1.0 + math.exp(z))
            g_b = 1.0 - g_a
            uniform_mean = (g_a + g_b) / 2.0
            uniform_std = math.sqrt(0.5 * (g_a - uniform_mean) ** 2 + 0.5 * (g_b - uniform_mean) ** 2)
            self.assertAlmostEqual(sharp_acquisition(z), uniform_mean / uniform_std, places=12)
            p = g_b
            weighted_mean = p * g_a + (1.0 - p) * g_b
            weighted_std = math.sqrt(p * (g_a - weighted_mean) ** 2 + (1.0 - p) * (g_b - weighted_mean) ** 2)
            self.assertAlmostEqual(sharp_acquisition(z, weighted=True), weighted_mean / weighted_std, places=12)
            self.assertAlmostEqual(sharp_acquisition(z), sharp_acquisition(-z), places=12)
            self.assertAlmostEqual(sharp_acquisition(z, True), sharp_acquisition(-z, True), places=12)
        self.assertAlmostEqual(sharp_acquisition(2.0), 1.0 / math.tanh(1.0), places=12)
        self.assertGreater(sharp_acquisition(0.1), sharp_acquisition(2.0))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            update_risk(1.1, 1)
        with self.assertRaises(ValueError):
            risk_reduction_per_cost(0.5, 1, 0, 1, 1)


if __name__ == "__main__":
    unittest.main()
