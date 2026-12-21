import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.baselines import (
    KC_TEST_WINDOW_FILE,
    PARAMETER_CANDIDATES,
    TEST_WINDOW_FILE,
    _ranking_key,
    score_all_candidates,
    score_native_kc_fold,
    score_native_kc_strict_test,
    score_strict_sealed_test,
    score_train_valid,
)
from experiments.metrics import BinaryMetrics
from experiments.audit_test_gap import audit_first_question_gap
from experiments.window_scorer import score_window_csv
from src.data.learning_event import LearningEvent
from src.data.kc_observation import KCObservation
from src.knowledge.estimator import BKTParameters, BKTTracker


def event(row, pos, qid, correct, mask=1, uid=1, fold=0, kcs=(5,)):
    return LearningEvent(
        event_id=f"question_level/example.csv:{row}:{pos}",
        student_id=uid,
        question_id=qid,
        knowledge_point_ids=kcs,
        correct=correct,
        timestamp_ms=1000 + row * 10 + pos,
        fold=fold,
        selectmask=mask,
        source_file="question_level/example.csv",
        source_row=row,
        position=pos,
        window_index=row,
    )


class BaselineTests(unittest.TestCase):
    def test_17_explicit_global_candidates(self):
        self.assertEqual(len(PARAMETER_CANDIDATES), 17)
        self.assertEqual(len(set(PARAMETER_CANDIDATES)), 17)
        self.assertEqual(PARAMETER_CANDIDATES[0], BKTParameters())

    def test_auc_ties_and_single_class(self):
        metrics = BinaryMetrics()
        for probability, label in [(0.2, 0), (0.8, 1), (0.5, 0), (0.5, 1)]:
            metrics.add(probability, label)
        self.assertAlmostEqual(metrics.summarize()["auc"], 0.875)
        only_one_class = BinaryMetrics()
        only_one_class.add(0.8, 1)
        self.assertIsNone(only_one_class.summarize()["auc"])

    def test_ranking_auc_then_brier_then_acc(self):
        a = {"question": {"auc": 0.7, "brier": 0.2, "acc": 0.8}}
        b = {"question": {"auc": 0.7, "brier": 0.1, "acc": 0.6}}
        c = {"question": {"auc": 0.8, "brier": 0.3, "acc": 0.5}}
        self.assertGreater(_ranking_key(b), _ranking_key(a))
        self.assertGreater(_ranking_key(c), _ranking_key(b))

    def test_fold_selection_and_one_question_per_multikc(self):
        sequence = [
            event(0, 0, 10, 1, kcs=(5, 6)),
            event(0, 1, 11, 0, kcs=(5,)),
            event(1, 0, 12, 1, fold=4, uid=2),
        ]
        with patch("experiments.baselines.iter_xes_events", return_value=iter(sequence)):
            result = score_train_valid(BKTParameters(), {0, 1, 2, 3})
        self.assertEqual(result["question"]["count"], 2)
        self.assertEqual(result["kc_from_question"]["count"], 3)
        self.assertEqual(result["students"], 1)

    def test_one_pass_candidate_matches_reference_bkt(self):
        sequence = [
            event(0, 0, 10, 1, kcs=(5, 6)),
            event(0, 1, 11, 0, kcs=(5,)),
            event(0, 2, 12, 1, kcs=(6,)),
        ]
        with patch("experiments.baselines.iter_xes_events",
                   side_effect=lambda *args, **kwargs: iter(sequence)):
            all_scores = score_all_candidates()[0]["question"]
            reference = score_train_valid(BKTParameters(), {0, 1, 2, 3})["question"]
        for key in ("auc", "acc", "brier"):
            self.assertAlmostEqual(all_scores[key], reference[key])

    def test_strict_test_target_does_not_update_state(self):
        sequence = [
            event(0, 0, 10, 1, mask=-1, fold=-1),
            event(0, 1, 11, 0, mask=1, fold=-1),
            event(0, 2, 12, 1, mask=1, fold=-1),
            event(1, 0, 13, 0, mask=1, fold=-1),
        ]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "test_predictions.jsonl"
            with patch("experiments.baselines.iter_xes_events", return_value=iter(sequence)):
                result = score_strict_sealed_test(BKTParameters(), path)
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(result["history_position_count"], 1)
        self.assertEqual(result["question"]["count"], 3)
        self.assertAlmostEqual(records[0]["predicted_probability"], records[1]["predicted_probability"])
        self.assertAlmostEqual(records[2]["predicted_probability"], 0.34)

    def test_read_only_prediction_does_not_use_answer(self):
        tracker = BKTTracker()
        right = tracker.predict_event(event(0, 0, 10, 1, kcs=(5, 6)))
        wrong = tracker.predict_event(event(0, 0, 10, 0, kcs=(5, 6)))
        self.assertEqual([x.predicted_correct for x in right],
                         [x.predicted_correct for x in wrong])
        self.assertEqual(tracker.question_event_count, 0)
        self.assertEqual(tracker.states, {})

    def test_native_kc_is_reported_separately(self):
        source = [
            KCObservation.from_learning_event(event(0, 0, 10, 1, kcs=(5, 6)))[0],
            KCObservation.from_learning_event(event(0, 0, 10, 1, kcs=(5, 6)))[1],
            KCObservation.from_learning_event(event(1, 0, 11, 0, uid=2, fold=4))[0],
        ]
        with patch("experiments.baselines.iter_xes_kc_observations", return_value=iter(source)):
            result = score_native_kc_fold(BKTParameters(), {0})
        self.assertEqual(result["kc_native"]["count"], 2)
        self.assertNotIn("question", result)

    def test_native_kc_strict_target_remains_unobserved(self):
        history = KCObservation.from_learning_event(event(0, 0, 10, 1, mask=-1, fold=-1))[0]
        target_a = KCObservation.from_learning_event(event(0, 1, 11, 0, fold=-1))[0]
        target_b = KCObservation.from_learning_event(event(0, 2, 12, 1, fold=-1))[0]
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "kc_predictions.jsonl"
            with patch("experiments.baselines.iter_xes_kc_observations",
                       return_value=iter([history, target_a, target_b])):
                result = score_native_kc_strict_test(BKTParameters(), path)
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(result["kc_native"]["count"], 2)
        self.assertAlmostEqual(records[0]["predicted_probability"],
                               records[1]["predicted_probability"])

    def test_fast_window_scorer_matches_reference_on_real_rows(self):
        params = BKTParameters()
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            directory = Path(directory)
            for level, source, reference_fn, metrics_key in (
                ("question", TEST_WINDOW_FILE, score_strict_sealed_test, "question"),
                ("kc", KC_TEST_WINDOW_FILE, score_native_kc_strict_test, "kc_native"),
            ):
                reference_path = directory / f"{level}_reference.jsonl"
                fast_path = directory / f"{level}_fast.jsonl"
                reference = reference_fn(params, reference_path, max_rows=300)
                fast = score_window_csv(source, fast_path, params,
                                        level=level, max_rows=300)
                self.assertEqual(reference[metrics_key]["count"], fast[metrics_key]["count"])
                reference_rows = [json.loads(line) for line in reference_path.read_text(encoding="utf-8").splitlines()]
                fast_rows = [json.loads(line) for line in fast_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(reference_rows), len(fast_rows))
                for old, new in zip(reference_rows, fast_rows):
                    for key in ("student_id", "question_id", "actual_response",
                                "source_file", "source_row", "window_index", "position"):
                        self.assertEqual(old[key], new[key])
                    self.assertAlmostEqual(old["predicted_probability"],
                                           new["predicted_probability"], delta=1e-12)
                    if level == "question":
                        self.assertEqual(
                            [item["knowledge_point_id"] for item in old["kc_predictions"]],
                            [item["knowledge_point_id"] for item in new["kc_predictions"]],
                        )
                        for x, y in zip(old["kc_predictions"], new["kc_predictions"]):
                            self.assertAlmostEqual(x["predicted_probability"],
                                                   y["predicted_probability"], delta=1e-12)

    def test_ambiguous_history_exclusion_does_not_depend_on_target_answer(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            directory = Path(directory)
            source = directory / "test_window_sequences_quelevel.csv"
            results = []
            for target_answer in (0, 1):
                with source.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=[
                        "fold", "uid", "questions", "concepts", "responses",
                        "timestamps", "selectmasks",
                    ])
                    writer.writeheader()
                    writer.writerow({"fold": -1, "uid": 1, "questions": "9,9",
                                     "concepts": "5,5", "responses": f"1,{target_answer}",
                                     "timestamps": "1000,1000", "selectmasks": "-1,1"})
                with patch("experiments.window_scorer.DATASET_ROOT", directory):
                    summary = score_window_csv(
                        source, directory / f"predictions_{target_answer}.jsonl",
                        BKTParameters(), level="question",
                    )
                prediction = json.loads((directory / f"predictions_{target_answer}.jsonl")
                                        .read_text(encoding="utf-8").splitlines()[0])
                results.append((summary, prediction))
            self.assertEqual(results[0][0]["excluded_history_same_target_key_count"], 1)
            self.assertEqual(results[1][0]["excluded_history_same_target_key_count"], 1)
            self.assertAlmostEqual(results[0][1]["predicted_probability"], 0.34)
            self.assertEqual(results[0][1]["predicted_probability"],
                             results[1][1]["predicted_probability"])

    def test_distinct_history_updates_target_kc(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            directory = Path(directory)
            source = directory / "test_window_sequences_quelevel.csv"
            with source.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "fold", "uid", "questions", "concepts", "responses",
                    "timestamps", "selectmasks",
                ])
                writer.writeheader()
                writer.writerow({"fold": -1, "uid": 1, "questions": "8,9",
                                 "concepts": "5,5", "responses": "1,0",
                                 "timestamps": "1000,1001", "selectmasks": "-1,1"})
            with patch("experiments.window_scorer.DATASET_ROOT", directory):
                summary = score_window_csv(
                    source, directory / "predictions.jsonl", BKTParameters(), level="question"
                )
            prediction = json.loads((directory / "predictions.jsonl")
                                    .read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(summary["excluded_history_same_target_key_count"], 0)
            self.assertGreater(prediction["predicted_probability"], 0.34)

    def test_real_question_window_331_ambiguous_history_is_excluded(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "predictions.jsonl"
            report = score_window_csv(TEST_WINDOW_FILE, path, BKTParameters(),
                                      level="question", max_rows=332)
            target = [record for line in path.read_text(encoding="utf-8").splitlines()
                      if (record := json.loads(line))["source_row"] == 331
                      and record["position"] == 199]
        self.assertGreaterEqual(report["excluded_history_same_target_key_count"], 1)
        self.assertEqual(len(target), 1)
        self.assertEqual(target[0]["question_id"], 372)
        self.assertEqual(target[0]["source_row"], 331)

    def test_first_question_gap_audit(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            directory = Path(directory)
            original = directory / "test.csv"
            baseline = directory / "report.json"
            with original.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["uid", "questions", "is_repeat"])
                writer.writeheader()
                writer.writerow({"uid": 1, "questions": "1,1,2", "is_repeat": "0,1,0"})
                writer.writerow({"uid": 2, "questions": "3,4,4,5", "is_repeat": "0,0,1,0"})
            baseline.write_text(json.dumps({
                "independent_native_kc_test": {"kc_native": {"count": 4}}
            }), encoding="utf-8")
            result = audit_first_question_gap(original, baseline)
        self.assertEqual(result["student_sequences"], 2)
        self.assertEqual(result["raw_kc_positions"], 7)
        self.assertEqual(result["first_question_kc_positions"], 3)
        self.assertEqual(result["window_target_kc_positions"], 4)
        self.assertTrue(result["matches_exactly"])


if __name__ == "__main__":
    unittest.main()
