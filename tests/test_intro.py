"""Check the budget needed to reach a given mean true positive rate."""
import unittest

import numpy as np

from intro import target_budgets


class IntroTests(unittest.TestCase):
    def test_simultaneous_rejections_and_false_discoveries(self):
        # Two signals per trial. The first jump rejects one null and one signal.
        times = np.array([[3, 3, 8], [5, 9, np.nan]])
        fdps = np.array([[.5, .5, 1/3], [0., 0., np.nan]])
        rows = target_budgets(times, fdps, 2, 9, [25, 26, 50, 75, 99])
        self.assertEqual([row['budget'] for row in rows], [3, 5, 5, 8, 9])
        self.assertEqual(rows[2]['tpr_before'], .25)
        self.assertEqual(rows[2]['tpr_at_budget'], .5)

    def test_unreached_targets_are_not_imputed_at_the_horizon(self):
        times = np.array([[2.], [np.nan]])
        fdps = np.array([[0.], [np.nan]])
        with self.assertRaisesRegex(ValueError, 'did not reach 51%'):
            target_budgets(times, fdps, 1, 10, [51])
