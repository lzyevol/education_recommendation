"""证据约束的同口径回放：题目级主实验，原 BKT 与三项记忆对照。"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from experiments.metrics import BinaryMetrics
from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learner_memory import LearnerMemory
from src.data.learning_event import LearningEvent
from src.data.xes_loader import iter_xes_events
from src.evidence.evaluator import EvidenceEvaluator, EvidenceDecision, RULE_VERSION
from src.knowledge.estimator import BKTParameters, BKTTracker, predict_correct
from src.paths import PROJECT_ROOT, TRAIN_FILE, DATASET_ROOT


C11 = BKTParameters(0.30, 0.05, 0.20, 0.05)
MODES = ("bkt", "logged_w1", "per_kc", "whole_question", "keep_boundary")
OUTPUT = PROJECT_ROOT / "experiments" / "results" / "evidence_v1"
TEST_WINDOW = DATASET_ROOT / "question_level" / "test_window_sequences_quelevel.csv"


def same_logical_interaction(left: LearningEvent, right: LearningEvent) -> bool:
    return (left.student_id == right.student_id and
            left.window_index is not None and right.window_index == left.window_index + 1 and
            left.source_row != right.source_row and right.position == 0 and
            (left.question_id, left.correct, left.timestamp_ms) ==
            (right.question_id, right.correct, right.timestamp_ms) and
            set(left.knowledge_point_ids) == set(right.knowledge_point_ids))


@dataclass
class Engine:
    mode: str
    tracker: BKTTracker | None = None
    memory: LearnerMemory | None = None
    evaluator: EvidenceEvaluator | None = None

    @classmethod
    def create(cls, mode: str, uid: int) -> "Engine":
        if mode in ("bkt", "keep_boundary"):
            return cls(mode, tracker=BKTTracker(C11))
        return cls(mode, memory=LearnerMemory(uid), evaluator=EvidenceEvaluator())

    def predict(self, event: LearningEvent) -> tuple[float, ...]:
        if self.tracker is not None:
            return tuple(x.predicted_correct for x in self.tracker.predict_event(event))
        result = []
        for observation in KCObservation.from_learning_event(event):
            state = self.memory.get_state(observation.knowledge_point_id) or KnowledgeState(
                event.student_id, observation.knowledge_point_id, C11.initial_mastery)
            result.append(predict_correct(state, C11))
        return tuple(result)

    def apply(self, event: LearningEvent) -> tuple[tuple[float, ...], list[dict]]:
        if self.tracker is not None:
            steps = self.tracker.process_event(event)
            return tuple(x.predicted_correct for x in steps), [
                {"kc": x.observation.knowledge_point_id, "w": 1, "phase": "baseline",
                 "prior": x.prior_mastery, "next": x.state.mastery_probability,
                 "jump": abs(x.state.mastery_probability - x.prior_mastery),
                 "predicted": x.predicted_correct, "evidence_id": x.observation.evidence_id}
                for x in steps]
        proposed = self.evaluator.decide(event)
        if self.mode == "logged_w1":
            decisions = tuple(replace(x, weight=1) for x in proposed)
        elif self.mode == "whole_question" and any(x.phase == "first" for x in proposed):
            decisions = tuple(replace(x, weight=0, reason="整题首次冲突对照") for x in proposed)
        else:
            decisions = proposed
        record = self.memory.process_decisions(event, C11, decisions)
        self.evaluator.commit(event, decisions)  # 包括 w=0 的原始答案
        details = [{
            "kc": item.observation.knowledge_point_id, "w": item.evidence.weight,
            "phase": item.evidence.phase, "reason": item.evidence.reason,
            "rule_version": item.evidence.rule_version,
            "support": item.evidence.history_support, "gap_ms": item.evidence.time_gap_ms,
            "prior": item.prior_state.mastery_probability,
            "estimation_uncertainty": item.prior_state.mastery_probability * (1 - item.prior_state.mastery_probability),
            "next": item.next_state.mastery_probability, "jump": item.jump,
            "predicted": item.predicted_correct,
            "evidence_id": item.observation.evidence_id,
            "applied_count": item.next_state.observation_count,
            "last_applied_evidence_id": item.next_state.last_evidence_id,
        } for item in record.kc_decisions]
        return tuple(item.predicted_correct for item in record.kc_decisions), details


class Comparison:
    def __init__(self, output: Path, *, write_log: bool = True):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.engines = {}
        self.student = None
        self.previous = None
        self.previous_predictions = {}
        self.aliases: dict[str, str] = {}
        self.alias_role_counts = Counter()
        self.physical_targets = 0
        self.scored_targets = Counter()
        self.unique_target_ids = defaultdict(set)
        self.metrics = {mode: {"question": BinaryMetrics(), "kc": BinaryMetrics()} for mode in MODES}
        self.unique_metrics = {mode: {"question": BinaryMetrics(), "kc": BinaryMetrics()} for mode in MODES}
        self.counts = defaultdict(Counter)
        self.equal_checks = 0
        self.log = (self.output / "decision_log.jsonl").open("w", encoding="utf-8") if write_log else None

    def close(self):
        if self.log:
            self.log.close()

    def _reset(self, uid: int):
        self.engines = {mode: Engine.create(mode, uid) for mode in MODES}
        self.student = uid
        self.previous = None
        self.previous_predictions = {}

    def feed(self, event: LearningEvent, *, update_allowed: bool = True,
             exclude_history: bool = False):
        if event.student_id != self.student:
            self._reset(event.student_id)
        alias = (update_allowed and self.previous is not None and
                 same_logical_interaction(self.previous, event))
        if alias:
            self.aliases[event.event_id] = self.previous.event_id
            self.alias_role_counts[event.position_role] += 1
        if event.selectmask == 1:
            self.physical_targets += 1

        predictions_by_mode = {}
        details_by_mode = {}
        for mode, engine in self.engines.items():
            collapse = alias and mode != "keep_boundary"
            if collapse:
                probabilities = self.previous_predictions[mode]
                details = []
            elif update_allowed and not exclude_history:
                probabilities, details = engine.apply(event)
            else:
                probabilities, details = engine.predict(event), []
            predictions_by_mode[mode] = probabilities
            details_by_mode[mode] = details
            if event.selectmask == 1:
                self.metrics[mode]["question"].add(sum(probabilities) / len(probabilities), event.correct)
                for probability in probabilities:
                    self.metrics[mode]["kc"].add(probability, event.correct)
                self.scored_targets[mode] += 1
                logical_id = self.aliases.get(event.event_id, event.event_id)
                if logical_id not in self.unique_target_ids[mode]:
                    self.unique_metrics[mode]["question"].add(sum(probabilities) / len(probabilities), event.correct)
                    for probability in probabilities:
                        self.unique_metrics[mode]["kc"].add(probability, event.correct)
                    self.unique_target_ids[mode].add(logical_id)
            if details:
                self.counts[mode]["logical_updates"] += 1
                self.counts[mode]["kc_updates"] += len(details)
                self.counts[mode]["kc_deferred"] += sum(x["w"] == 0 for x in details)
                self.counts[mode]["question_deferred"] += any(x["w"] == 0 for x in details)
                self.counts[mode]["mixed_multikc"] += len(details) > 1 and len({x["w"] for x in details}) > 1
                self.counts[mode]["multi_kc_questions"] += len(details) > 1
                self.counts[mode]["first_conflicts"] += sum(x["phase"] == "first" for x in details)
                self.counts[mode]["sustained_conflicts"] += sum(x["phase"] == "sustained" for x in details)
                if any(x["w"] == 0 and x["jump"] != 0 for x in details):
                    raise AssertionError("暂缓 KC 的状态跳变必须为 0")

        # 不同实现的全 w=1 路径必须逐次等价。
        if update_allowed and not alias and not exclude_history:
            base = details_by_mode["bkt"]
            logged = details_by_mode["logged_w1"]
            if len(base) != len(logged) or any(
                abs(a["predicted"] - b["predicted"]) > 1e-12 or
                abs(a["next"] - b["next"]) > 1e-12 for a, b in zip(base, logged)
            ):
                raise AssertionError("全 w=1 记忆路径与原 BKT 不等价")
            self.equal_checks += 1

        if self.log and (not alias or event.selectmask == 1):
            self.log.write(json.dumps({
                "event_id": event.event_id, "logical_event_id": self.aliases.get(event.event_id, event.event_id),
                "student_id": event.student_id, "question_id": event.question_id,
                "fold": event.fold, "position_role": event.position_role,
                "knowledge_point_ids": event.knowledge_point_ids, "correct": event.correct,
                "timestamp_ms": event.timestamp_ms, "source_file": event.source_file,
                "source_row": event.source_row, "window_index": event.window_index,
                "position": event.position, "selectmask": event.selectmask,
                "is_alias": bool(alias), "target_scored": event.selectmask == 1,
                "predictions": {k: sum(v) / len(v) for k, v in predictions_by_mode.items()},
                "bkt_kc_decisions": details_by_mode["bkt"],
                "logged_w1_kc_decisions": details_by_mode["logged_w1"],
                "kc_decisions": details_by_mode["per_kc"],
                "whole_question_kc_decisions": details_by_mode["whole_question"],
            }, ensure_ascii=False) + "\n")
        self.previous = event
        self.previous_predictions = predictions_by_mode

    def report(self) -> dict:
        result = {
            "rule_version": RULE_VERSION, "parameters": asdict(C11),
            "physical_target_positions": self.physical_targets,
            "alias_count": len(self.aliases), "alias_roles": dict(self.alias_role_counts),
            "alias_examples": list(self.aliases.items())[:20],
            "bkt_logged_w1_equal_checks": self.equal_checks,
            "methods": {},
        }
        for mode in MODES:
            q = self.metrics[mode]["question"].summarize()
            kc = self.metrics[mode]["kc"].summarize()
            counts = self.counts[mode]
            result["methods"][mode] = {
                "question": q, "kc_from_question": kc, "counts": dict(counts),
                "unique_logical_target_question": self.unique_metrics[mode]["question"].summarize(),
                "unique_logical_target_kc": self.unique_metrics[mode]["kc"].summarize(),
                "scored_target_positions": self.scored_targets[mode],
                "unique_logical_targets": len(self.unique_target_ids[mode]),
                "kc_defer_rate": counts["kc_deferred"] / counts["kc_updates"] if counts["kc_updates"] else None,
                "question_defer_rate": counts["question_deferred"] / counts["logical_updates"] if counts["logical_updates"] else None,
                "mixed_w_rate": counts["mixed_multikc"] / counts["multi_kc_questions"] if counts["multi_kc_questions"] else None,
            }
            if self.scored_targets[mode] != self.physical_targets:
                raise AssertionError("边界折叠不得改变主口径目标位置数")
        return result


def run_fold(output: Path, folds: set[int], max_rows: int | None = None) -> dict:
    comparison = Comparison(output)
    try:
        for index, event in enumerate(iter_xes_events(TRAIN_FILE, max_rows=max_rows, folds=folds), 1):
            comparison.feed(event)
            if index % 200_000 == 0:
                print(f"训练验证回放 {index:,} 题", flush=True)
        report = comparison.report()
    finally:
        comparison.close()
    report.update({"protocol": "train_valid_prequential", "folds": sorted(folds)})
    (Path(output) / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT / "fold4")
    parser.add_argument("--folds", type=int, nargs="+", default=[4])
    parser.add_argument("--max-rows", type=int)
    args = parser.parse_args()
    report = run_fold(args.output, set(args.folds), args.max_rows)
    print(json.dumps({"aliases": report["alias_count"], "targets": report["physical_target_positions"],
                      "question_brier": {k: v["question"]["brier"] for k, v in report["methods"].items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
