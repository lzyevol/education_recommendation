"""WO-C invariants on generated student sequences."""

import unittest
from unittest.mock import patch

from experiments import kc_prior as job
from experiments.reset_protocol import Interaction
from src.knowledge.estimator import BKTParameters


def event(uid, pos, answer, kcs=(1,)):
    return Interaction(f"{uid}/{pos}", uid, pos, kcs, answer, pos)


class KCPriorTests(unittest.TestCase):
    def test_counts_per_question_and_per_kc(self):
        counts = job.count_student([event(1, 0, 1, (1, 2)), event(1, 1, 0, (1,))])
        self.assertEqual(counts.rate, 0.5)
        self.assertEqual(counts.n, {1: 2, 2: 1})
        self.assertEqual(counts.c, {1: 1, 2: 1})
        # Even a singleton is shrunk, then mapped to clipped mastery.
        p, m = job.prior_table(counts, 5)[2]
        self.assertAlmostEqual(p, (1 + 5 * 0.5) / 6)
        self.assertAlmostEqual(m, (p - 0.20) / 0.65)
        self.assertEqual(job.prior_table(counts, 5)[1][1], 0.50)
        self.assertEqual(job.prior_table(job.count_student([event(1, 0, 1)]), 5)[1][1], 0.95)

    def test_partitions_disallow_leakage_and_missing_or_repeated_students(self):
        folds = [{"train_student_ids": [2], "eval_student_ids": [1]},
                 {"train_student_ids": [1], "eval_student_ids": [2]}]
        job.validate_partition(folds, {1, 2})
        for bad in (folds[:1], folds * 2, [dict(folds[0], train_student_ids=[1, 2]), folds[1]],
                    [dict(folds[0], eval_student_ids=[1, 1]), folds[1]]):
            with self.assertRaises(ValueError):
                job.validate_partition(bad, {1, 2})
        with self.assertRaises(ValueError):
            job.validate_partition(folds, {1, 2, 3})

    def test_inner_priors_use_only_inner_training_labels(self):
        training = [event(1, i, int(i != 0), (1 if i else 2,)) for i in range(4)]
        validation = [event(2, 0, 1)]
        folds = [{"inner_folds": [{"fold": 0, "train_student_ids": [1]}]}]
        refit = {"outer_parameters": [{"outer_fold": 0, "inner_folds": [
            {"train_correct_rate": 0.75, "sample_student_ids": [2], "sample_targets": 1}]}]}
        with patch.object(job, "SAMPLE_SIZE", 1), patch.object(
                job, "students", return_value=[(2, validation)]) as sample:
            choice, = job.select_alphas(folds, refit, {1: job.count_student(training)})
        sample.assert_called_once_with({2})
        self.assertEqual(choice["selected_alpha"], 5)
        for a in job.ALPHAS:
            p = min(0.8175, (3 + a * 0.75) / (3 + a))
            self.assertAlmostEqual(choice["inner_pooled_brier"][a], (1 - p) ** 2)

    def test_outer_label_flip_changes_only_score_not_prior_or_fallback(self):
        train = [event(1, i, int(i != 0), (1 if i else 2,)) for i in range(4)]
        fold = {"fold": 0, "train_student_ids": [1], "eval_student_ids": [2]}
        l0 = (0.75 - job.G) / (1 - job.SLIP - job.G)
        refit = {"outer_parameters": [{"outer_train_correct_rate": 0.75, "selected_l0": l0}]}

        def evaluate(answer):
            held_out = [event(2, 0, answer, (1, 99))]
            data = {1: job.count_student(train), 2: job.count_student(held_out)}
            info = {"selected_alpha": 20}
            with patch.object(job, "students", return_value=[(2, held_out)]):
                scores, rows = job.evaluate([fold], refit, data, [info])
            return rows, info, scores[2]["layers"]["overall"]["squared_error_sum"]

        rows, info, loss0 = evaluate(0)
        other, other_info, loss1 = evaluate(1)
        self.assertEqual(rows, other)
        self.assertEqual(info, other_info)
        self.assertEqual(info["fallback_kcs"], [99])
        self.assertEqual(rows[-1]["m0"], l0)
        self.assertEqual(rows[-1]["n"], 0)
        prediction = ((3 + 20 * 0.75) / 23 + 0.75) / 2
        self.assertAlmostEqual(loss0, prediction ** 2)
        self.assertAlmostEqual(loss1, (1 - prediction) ** 2)

    def test_capped_replay_excludes_same_key_and_uses_min_history(self):
        events = [event(1, i, 1) for i in range(200)]
        # KC 2's only previous event has the exact target key.
        events[199] = event(1, 199, 0, (1, 2))
        events.extend([event(1, 199, 1, (1, 2)), event(1, 201, 0, (1, 2))])
        cells = job.score_student(events, BKTParameters(0.9, 0.05, 0.20, 0.15), {1: 0.7})
        self.assertEqual(cells["0"]["count"], 201)
        self.assertEqual(cells["2"]["count"], 1)
        self.assertEqual(cells["overall"]["count"], 202)

    def test_grid_is_fixed_and_selection_pools_question_losses(self):
        self.assertEqual(job.ALPHAS, (5, 20, 50, 100, 200))
        with self.assertRaises(ValueError):
            job.prior_table(job.count_student([event(1, 0, 1)]), 500)
        losses = {a: [0.9, 1.0] for a in job.ALPHAS}
        losses[5] = [0.0, 2.0]
        best, curve = job.pooled_choice(losses, 101)
        self.assertEqual(best, 20)
        self.assertAlmostEqual(curve[best], 1.9 / 101)

    def test_stop_is_strict_and_applies_before_rounding(self):
        for delta in (-0.002, 0, 0.0009999999):
            self.assertTrue(job.gate(delta)["stop"])
            self.assertEqual(job.gate(delta)["verdict"], "收益可忽略")
        self.assertFalse(job.gate(0.001)["stop"])


if __name__ == "__main__":
    unittest.main()
