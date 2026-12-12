from math import log
from unittest import TestCase

from shift_inversion import Labels, adjust, estimate, fit_likelihood
from shift_inversion.evidence import Evidence


class LikelihoodTests(TestCase):
    def evidence(self, matrix, target):
        labels = Labels(tuple('abcd'[:len(matrix)]))
        return Evidence(labels, matrix, target, 1)

    def test_interior_matches_inversion_and_adjust_accepts_result(self):
        evidence = self.evidence(((80, 10, 20), (10, 80, 10), (10, 10, 70)), (360, 450, 190))
        direct, fitted = estimate(evidence), fit_likelihood(evidence)
        self.assertEqual((direct.status, fitted.status), ('ok', 'ok'))
        self.assertGreater(fitted.iterations, 0)
        self.assertLessEqual(fitted.duality_gap, 1e-9)
        for actual, expected in zip(fitted.target, direct.target, strict=True):
            self.assertAlmostEqual(actual, expected, places=8)
        self.assertAlmostEqual(sum(adjust(fitted, (.2, .3, .5))), 1.0)

    def test_outside_hull_stays_on_simplex_and_finds_boundary(self):
        evidence = self.evidence(((80, 20), (20, 80)), (95, 5))
        self.assertEqual(estimate(evidence).status, 'incompatible-observations')
        fitted = fit_likelihood(evidence)
        self.assertEqual(fitted.status, 'ok')
        self.assertEqual(fitted.target, (1.0, 0.0))
        self.assertEqual(fitted.fitted_predictions, (.8, .2))
        self.assertAlmostEqual(fitted.cross_entropy, -.95 * log(.8) - .05 * log(.2))

    def test_preserves_identifiability_and_reports_budget(self):
        for matrix, target, status in (
            (((10, 20), (0, 0)), (9, 1), 'unsupported-predictions'),
            (((10, 20), (10, 20)), (9, 1), 'unidentifiable'),
            (((10, 0), (0, 0)), (9, 1), 'insufficient-evidence'),
        ):
            self.assertEqual(fit_likelihood(self.evidence(matrix, target)).status, status)
        fit = fit_likelihood(self.evidence(((8, 2), (2, 8)), (19, 1)), max_steps=0)
        self.assertEqual(fit.status, 'iteration-limit')
        self.assertGreater(fit.duality_gap, 0.0)
        with self.assertRaises(ValueError):
            adjust(fit, (.5, .5))
