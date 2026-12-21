"""Check point weighting, full deferral with historical reselection and audit failures."""

import unittest

from experiments.audit_recommendation_churn import summarize_provider


def point(mode, kc_count, deferred, after, churn):
    return {
        "probe_kc_ids": list(range(kc_count)),
        "providers": {mode: {
            "top5_item_ids": [1, 2, 3, 4, 5], "perturbed_top5_item_ids": after,
            "churn": churn, "probe_deferred": bool(deferred),
            "probe_deferred_kc_observations": deferred,
        }},
    }


class ChurnAuditTests(unittest.TestCase):
    def test_weight_points_not_kcs_and_ignore_reordering(self):
        rows = [point("C", 2, 2, [2, 1, 5, 3, 4], 0),
                point("C", 3, 1, [6, 2, 3, 4, 5], 0.2),
                point("C", 1, 0, [7, 6, 3, 4, 5], 0.4),
                point("C", 1, 0, [1, 2, 3, 4, 5], 0)]
        result = summarize_provider(rows, "C")
        self.assertEqual(result["groups"]["all_deferred"]["deferred_kcs"], 2)
        self.assertEqual(result["groups"]["partial"]["points"], 1)
        self.assertEqual(result["overall_churn"], 3 / 20)
        self.assertEqual(result["two_term_abs_error"], 0)

    def test_full_deferral_with_history_reselection_must_contribute(self):
        rows = [point("E", 1, 1, [1, 2, 3, 4, 6], 0.2),
                point("E", 1, 0, [1, 2, 3, 4, 5], 0)]
        result = summarize_provider(rows, "E")
        self.assertIsNone(result["groups"]["partial"]["churn"])
        self.assertEqual(result["all_deferred_changed_log_lines"], [1])
        self.assertEqual(result["two_term_abs_error"], 0.1)
        self.assertEqual(result["three_term_abs_error"], 0)
        self.assertEqual(result["three_term_churn"], 0.1)

    def test_bad_probe_or_stale_logged_churn_fails(self):
        for row in (point("C", 1, 2, [1, 2, 3, 4, 5], 0),
                    point("C", 1, 0, [1, 2, 3, 4, 6], 0)):
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize_provider([row], "C")
