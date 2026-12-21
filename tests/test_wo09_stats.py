"""Synthetic checks for the frozen WO-09 student-cluster inference."""

import unittest

from experiments.wo09_stats import decide, summarize_contrasts


def _student(student_id, overall, main, cold, *, jumps=False):
    record = {
        "student_id": student_id,
        "layers": {
            "overall": {"count": overall[0], "losses": dict(zip("ABCDE", overall[1:]))},
            "main": {"count": main[0], "losses": dict(zip("ABCDE", main[1:]))},
            "0": {"count": cold[0], "losses": dict(zip("ABCDE", cold[1:]))},
        },
    }
    if jumps:
        record["eligible_updates"] = 50
        record["jump_sums"] = {"A": 2.0, "B": 1.8, "C": 1.0,
                               "D": 2.1, "E": 1.9}
    return record


class WO09StatsTests(unittest.TestCase):
    def test_strict_three_tier_thresholds(self):
        self.assertEqual(decide(0.0021, -0.0009), "预测改善")
        self.assertEqual(decide(0.002, -0.0009), "预测不劣")
        self.assertEqual(decide(0.0021, -0.001), "未建立")
        self.assertEqual(decide(0.0, -0.0009), "未建立")

    def test_paired_cluster_contrasts_and_separate_jump_interval(self):
        students = [
            _student(i, (100, 20, 19.8, 19.7, 20.1, 19.9),
                     (25, 5, 4.95, 4.925, 5.025, 4.975),
                     (50, 10, 9.9, 9.85, 10.05, 9.95), jumps=True)
            for i in range(20)
        ]
        result = summarize_contrasts(students, replicates=64, seed=9)
        self.assertEqual(result["decision"]["grade"], "预测改善")
        self.assertEqual(result["layers"]["overall"]["count"], 2000)
        self.assertEqual(result["layers"]["main"]["count"], 500)
        self.assertEqual(result["layers"]["0"]["count"], 1000)
        for layer in ("overall", "main", "0"):
            for mode in "ABCDE":
                point = result["layers"][layer]["brier"][mode]
                lower, upper = result["layers"][layer]["brier_95"][mode]
                self.assertAlmostEqual(lower, point)
                self.assertAlmostEqual(upper, point)
        main = result["layers"]["main"]["contrasts"]
        self.assertAlmostEqual(main["A_minus_C"]["point"], 0.003)
        self.assertAlmostEqual(main["E_minus_C"]["point"], 0.002)
        self.assertAlmostEqual(main["D_minus_C"]["point"], 0.004)
        self.assertAlmostEqual(main["A_minus_C"]["interval_95"][0], 0.003)
        self.assertAlmostEqual(result["layers"]["0"]["contrasts"]["A_minus_C"]["point"], 0.003)
        self.assertEqual(result["main_student_outcomes"]["improved"], 20)
        self.assertEqual(result["main_student_outcomes"]["worsened"], 0)
        self.assertEqual(result["jump_stability"]["eligible_updates"], 1000)
        self.assertAlmostEqual(result["jump_stability"]["A_minus_C"]["point"], 0.02)
        self.assertAlmostEqual(result["jump_stability"]["A_minus_C"]["interval_95"][0], 0.02)
        self.assertTrue(result["jump_stability"]["separate_from_predictive_decision"])

    def test_student_outcome_counts_and_seed_reproduce(self):
        students = [
            _student(1, (20, 4, 4, 3.9, 4.1, 4.0),
                     (10, 2, 2, 1.9, 2.1, 2.0),
                     (10, 2, 2, 2.0, 2.0, 2.0)),
            _student(2, (20, 4, 4, 4.1, 3.9, 4.0),
                     (10, 2, 2, 2.1, 1.9, 2.0),
                     (10, 2, 2, 2.0, 2.0, 2.0)),
            _student(3, (20, 4, 4, 4.0, 4.0, 4.0),
                     (10, 2, 2, 2.0, 2.0, 2.0),
                     (10, 2, 2, 2.0, 2.0, 2.0)),
        ]
        first = summarize_contrasts(students, replicates=101, seed=20261128)
        second = summarize_contrasts(students, replicates=101, seed=20261128)
        self.assertEqual(first, second)
        self.assertEqual(first["main_student_outcomes"]["improved"], 1)
        self.assertEqual(first["main_student_outcomes"]["unchanged"], 1)
        self.assertEqual(first["main_student_outcomes"]["worsened"], 1)
        self.assertEqual(first["decision"]["grade"], "未建立")

    def test_rejects_misaligned_or_incomplete_student_records(self):
        student = _student(1, (1, .2, .2, .2, .2, .2),
                           (1, .2, .2, .2, .2, .2),
                           (0, 0, 0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize_contrasts([student, student], replicates=2)
        incomplete = dict(student, eligible_updates=1)
        with self.assertRaisesRegex(ValueError, "incomplete jump"):
            summarize_contrasts([incomplete], replicates=2)


if __name__ == "__main__":
    unittest.main()
