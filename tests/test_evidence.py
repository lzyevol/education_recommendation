import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments.evidence_study import Comparison, Engine
from experiments.analyze_evidence import classify
from experiments.synthetic_shift import generate, run_synthetic
from experiments.evidence_test import run_test
from experiments.evidence_study import C11, TEST_WINDOW
from experiments.window_scorer import score_window_csv
from src.data.xes_loader import iter_xes_events
from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.evidence.evaluator import EvidenceEvaluator
from src.knowledge.estimator import BKTParameters


PARAMS = BKTParameters(0.30, 0.05, 0.20, 0.05)


def event(i, correct, kcs=(10,), *, row=0, pos=None, window=0, mask=1):
    pos = i if pos is None else pos
    return LearningEvent(
        event_id=f"xes:test:{row}:{pos}", student_id=7, question_id=i,
        knowledge_point_ids=kcs, correct=correct, timestamp_ms=1000 + i,
        fold=4, selectmask=mask, source_file="test.csv", source_row=row,
        position=pos, window_index=window,
    )


class EvidenceTests(unittest.TestCase):
    def test_deferred_raw_answer_triggers_sustained_conflict(self):
        evaluator = EvidenceEvaluator()
        memory = LearnerMemory(7)
        phases = []
        for i, answer in enumerate((1, 1, 0, 0, 1)):
            current = event(i, answer)
            decisions = evaluator.decide(current)
            record = memory.process_decisions(current, PARAMS, decisions)
            evaluator.commit(current, decisions)
            phases.append(decisions[0].phase)
            if i == 2:
                self.assertEqual(decisions[0].weight, 0)
                self.assertEqual(record.kc_decisions[0].jump, 0)
                self.assertEqual(memory.get_state(10).observation_count, 2)
        self.assertEqual(phases, ["ordinary", "ordinary", "first", "sustained", "return"])
        self.assertEqual(memory.get_state(10).observation_count, 4)
        self.assertEqual(len(evaluator.history[(7, 10)]), 2)

    def test_multikc_mixed_decision_atomic_idempotent(self):
        evaluator = EvidenceEvaluator()
        memory = LearnerMemory(7)
        for i in (0, 1):
            e = event(i, 1, (10,))
            d = evaluator.decide(e)
            memory.process_decisions(e, PARAMS, d)
            evaluator.commit(e, d)
        current = event(2, 0, (10, 11))
        decisions = evaluator.decide(current)
        self.assertEqual([d.weight for d in decisions], [0, 1])
        record = memory.process_decisions(current, PARAMS, decisions)
        evaluator.commit(current, decisions)
        self.assertEqual(record.decision, "mixed")
        self.assertEqual(record.version, 3)
        self.assertEqual(memory.state_at(3, 10), memory.state_at(2, 10))
        self.assertEqual(memory.get_state(11).observation_count, 1)
        self.assertIs(memory.process_decisions(current, PARAMS, decisions), record)
        self.assertEqual(memory.memory_version, 3)
        with self.assertRaises(ValueError):
            memory.process_decisions(current, PARAMS, tuple(d.__class__(
                d.event_id, d.knowledge_point_id, 1, d.phase, d.reason,
                d.history_support, d.time_gap_ms, d.rule_version) for d in decisions))

    def test_alias_keeps_target_count_and_cached_prediction(self):
        with tempfile.TemporaryDirectory() as temp:
            study = Comparison(Path(temp))
            try:
                first = event(0, 1, row=0, pos=0, window=0)
                alias = LearningEvent(
                    event_id="xes:test:1:0", student_id=7, question_id=0,
                    knowledge_point_ids=(10,), correct=1, timestamp_ms=1000,
                    fold=4, selectmask=1, source_file="test.csv", source_row=1,
                    position=0, window_index=1)
                study.feed(first)
                study.feed(alias)
                report = study.report()
            finally:
                study.close()
        self.assertEqual(report["alias_count"], 1)
        self.assertEqual(report["physical_target_positions"], 2)
        self.assertEqual(report["methods"]["per_kc"]["scored_target_positions"], 2)
        self.assertEqual(report["methods"]["per_kc"]["unique_logical_target_question"]["count"], 1)
        self.assertEqual(report["methods"]["per_kc"]["question"]["brier"],
                         report["methods"]["per_kc"]["unique_logical_target_question"]["brier"])
        self.assertEqual(report["methods"]["per_kc"]["counts"]["logical_updates"], 1)

    def test_alternating_answers_never_trigger_first_conflict(self):
        evaluator = EvidenceEvaluator()
        phases = []
        for i, answer in enumerate((1, 0, 1, 0)):
            current = event(i, answer)
            decision = evaluator.decide(current)
            phases.append(decision[0].phase)
            evaluator.commit(current, decision)
        self.assertEqual(phases, ["ordinary"] * 4)

    def test_whole_question_defers_only_on_first_conflict(self):
        with tempfile.TemporaryDirectory() as temp:
            study = Comparison(Path(temp), write_log=False)
            try:
                study.feed(event(0, 1, (10,)))
                study.feed(event(1, 1, (10,)))
                study.feed(event(2, 0, (10, 11)))
                first = study.engines["whole_question"].memory.trace_evidence("xes:test:0:2")
                self.assertEqual([x.evidence.weight for x in first.kc_decisions], [0, 0])
                study.feed(event(3, 0, (10, 11)))
                sustained = study.engines["whole_question"].memory.trace_evidence("xes:test:0:3")
                self.assertEqual([x.evidence.weight for x in sustained.kc_decisions], [1, 1])
            finally:
                study.close()

    def test_recovery_window_categories_and_synthetic_repeatability(self):
        self.assertEqual(classify([0.5] * 6, 0.5, 0.05, True), ("never_deviated", None))
        self.assertEqual(classify([0.7, 0.5] + [0.5] * 4, 0.5, 0.05, True), ("recovered", 1))
        self.assertEqual(classify([0.7] * 6, 0.5, 0.05, True), ("unrecovered", None))
        self.assertEqual(classify([0.7, 0.7], 0.5, 0.05, False), ("censored", None))
        self.assertEqual(generate(0, 7), generate(0, 7))
        synthetic = run_synthetic(5)
        self.assertEqual(synthetic["conditions"]["0"]["generated"], 5)

    def test_mixed_decision_failure_is_atomic(self):
        evaluator = EvidenceEvaluator()
        memory = LearnerMemory(7)
        prior = event(0, 1, (11,))
        decision = evaluator.decide(prior)
        memory.process_decisions(prior, PARAMS, decision)
        evaluator.commit(prior, decision)
        earlier = event(1, 0, (10, 11))
        earlier = earlier.__class__(**{**earlier.__dict__, "timestamp_ms": 999})
        proposed = evaluator.decide(earlier)
        original_state = dict(memory.knowledge_states)
        original_version = memory.memory_version
        with self.assertRaises(ValueError):
            memory.process_decisions(earlier, PARAMS, proposed)
        self.assertEqual(memory.knowledge_states, original_state)
        self.assertEqual(memory.memory_version, original_version)
        self.assertNotIn(earlier.event_id, evaluator.committed)

    def test_sealed_test_baseline_matches_existing_scorer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            new = run_test(root / "new", max_rows=5)
            old = score_window_csv(TEST_WINDOW, root / "old.jsonl", C11,
                                   level="question", max_rows=5)
        self.assertEqual(new["target_positions"], old["question"]["count"])
        self.assertAlmostEqual(new["methods"]["bkt"]["question"]["brier"],
                               old["question"]["brier"])

    def test_lightweight_test_rule_matches_memory_path(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run_test(root, max_rows=3)
            with (root / "test_predictions.jsonl").open(encoding="utf-8") as source:
                predictions = {row["event_id"]: row for row in map(json.loads, source)}
            windows = {}
            for current in iter_xes_events(TEST_WINDOW, max_rows=3):
                windows.setdefault(current.source_row, []).append(current)
            for events in windows.values():
                targets = {(e.question_id, e.knowledge_point_ids, e.timestamp_ms)
                           for e in events if e.selectmask == 1}
                engines = {mode: Engine.create(mode, events[0].student_id)
                           for mode in ("bkt", "per_kc", "whole_question")}
                for current in events:
                    key = (current.question_id, current.knowledge_point_ids, current.timestamp_ms)
                    if current.selectmask in (-1, 0):
                        if key not in targets:
                            for engine in engines.values():
                                engine.apply(current)
                    else:
                        expected = predictions[current.event_id]
                        self.assertEqual(expected["fold"], current.fold)
                        self.assertEqual(expected["selectmask"], current.selectmask)
                        self.assertEqual(expected["source_row"], current.source_row)
                        for mode, engine in engines.items():
                            values = engine.predict(current)
                            self.assertAlmostEqual(sum(values) / len(values),
                                                   expected["predictions"][mode])


    def test_sealed_test_conflict_path_matches_memory(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "window.csv"
            qids = (1, 2, 3, 4, 5)
            kcs = ((10,), (10,), (10, 11), (10, 11), (10, 11))
            answers = (1, 1, 0, 0, 0)
            with path.open("w", encoding="utf-8", newline="") as source:
                writer = csv.writer(source)
                writer.writerow(("fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"))
                writer.writerow((-1, 7, ",".join(map(str, qids)),
                                 ",".join("_".join(map(str, group)) for group in kcs),
                                 ",".join(map(str, answers)), "1000,1001,1002,1003,1004",
                                 "0,0,0,0,1"))
            with patch("experiments.evidence_test.TEST_WINDOW", path):
                report = run_test(root / "out")
            engines = {mode: Engine.create(mode, 7) for mode in ("bkt", "per_kc", "whole_question")}
            for index in range(4):
                current = LearningEvent(f"test:{index}", 7, qids[index], kcs[index],
                                        answers[index], 1000 + index, -1, 0, str(path), 0, index, 0)
                for engine in engines.values():
                    engine.apply(current)
            target = LearningEvent("test:4", 7, 5, kcs[4], 0, 1004, -1, 1, str(path), 0, 4, 0)
            for mode, engine in engines.items():
                actual = sum(engine.predict(target)) / len(kcs[4])
                self.assertAlmostEqual(report["methods"][mode]["question"]["brier"], actual * actual)
            self.assertEqual(report["deferred_kc_history"]["per_kc"], 1)
            self.assertEqual(report["deferred_kc_history"]["whole_question"], 2)


if __name__ == "__main__":
    unittest.main()
