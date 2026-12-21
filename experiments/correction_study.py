"""Module ④ correction calibration, source triage, and sealed injection study.

Run as ``python -m experiments.correction_study`` with one operation flag.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from array import array
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import groupby
from math import log
from pathlib import Path
from statistics import median

from experiments.evidence_study import C11
from src.data.xes_loader import iter_xes_events
from src.data.learner_memory import LearnerMemory
from src.memory.trace import (
    EvidenceDetector, calibrate_surprise, same_boundary_alias,
    surprise_percentile, trace_evidence_chain,
)
from src.data.kc_observation import KCObservation
from src.evidence.evaluator import EvidenceEvaluator
from src.memory.updater import EvidenceCorrection, PhysicalEvidence, correct_evidence
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/correction/calibration"
PREFLIGHT_OUTPUT = PROJECT_ROOT / "experiments/results/correction/preflight"
STUDY_OUTPUT = PROJECT_ROOT / "experiments/results/correction"
DUPLICATE_AUDIT_OUTPUT = STUDY_OUTPUT / "duplicate_audit"
BOUNDARY_AUDIT = PROJECT_ROOT / "experiments/results/evidence_v1/boundary_audit.json"
FOLDS = (0, 1)
SEED = 20261128
CASE_TARGET = 64
CLASSES = ("answer", "duplicate", "timestamp", "alias")
STRUCTURE_CLASSES = ("duplicate", "timestamp_nonmonotonic", "alias_misfold")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def calibrate(output: Path = OUTPUT) -> dict:
    """Set the one-percent answer threshold on unmodified Fold 0-1 evidence."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    scores: list[float] = []
    structural = Counter()
    student_ids: set[int] = set()
    contributing_students: set[int] = set()
    students_with_answer_candidates: set[int] = set()
    previous = None
    detector = None
    physical_events = logical_events = valid_aliases = 0
    structurally_flagged_events = excluded_eligible_scores = 0
    insufficient_history_scores = answer_candidate_count = 0

    for event in iter_xes_events(TRAIN_FILE, folds=set(FOLDS)):
        physical_events += 1
        if event.student_id != (previous.student_id if previous is not None else None):
            if event.student_id in student_ids:
                raise ValueError(f"noncontiguous calibration student {event.student_id}")
            student_ids.add(event.student_id)
            detector = EvidenceDetector(event.student_id)
            previous = None
            if len(student_ids) % 1000 == 0:
                print(f"Correction calibration: {len(student_ids):,} students", flush=True)
        if event.fold not in FOLDS:
            raise ValueError("calibration stream escaped Fold 0-1")
        alias_of = (previous.event_id if previous is not None and
                    same_boundary_alias(previous, event) else None)
        audit = detector.observe(event, alias_of=alias_of)
        previous = event
        if audit.valid_alias:
            valid_aliases += 1
            continue
        if audit.structural_flags:
            structurally_flagged_events += 1
            structural.update(audit.structural_flags)
            excluded_eligible_scores += sum(score.surprise is not None for score in audit.scores)
            continue
        logical_events += 1
        for score in audit.scores:
            if score.surprise is None:
                insufficient_history_scores += 1
                continue
            scores.append(score.surprise)
            contributing_students.add(event.student_id)
            if len(event.knowledge_point_ids) == 1:
                answer_candidate_count += 1
                students_with_answer_candidates.add(event.student_id)

    if not scores:
        raise ValueError("no eligible clean answer observations in Fold 0-1")
    ordered = sorted(scores)
    threshold = calibrate_surprise(ordered)
    if threshold.empirical_alert_rate > 0.01 + 1e-15:
        raise AssertionError("calibration empirical alert rate exceeds 1%")
    if BOUNDARY_AUDIT.exists():
        audit = json.loads(BOUNDARY_AUDIT.read_text(encoding="utf-8"))
        expected_aliases = sum(audit["counts"].get(f"alias_fold_{fold}", 0) for fold in FOLDS)
        if valid_aliases != expected_aliases:
            raise AssertionError(f"legal alias count {valid_aliases} != {expected_aliases}")
    else:
        expected_aliases = None

    output.mkdir(parents=True)
    scores_path = output / "scores.bin"
    with scores_path.open("wb") as stream:
        array("d", ordered).tofile(stream)
    report = {
        "task": "Module ④ stage 3.2 answer anomaly calibration",
        "protocol": "PROTOCOL_CORRECTION.md §§3-4",
        "source_file": str(TRAIN_FILE),
        "folds": list(FOLDS),
        "unit": "KC evidence after structural quarantine and legal alias folding",
        "seed_reserved_for_injection": SEED,
        "min_prior_kc_observations": 5,
        "score": "negative log Beta(1,1) posterior predictive probability of arrived answer",
        "quantile": "nearest-rank ceil(0.99*N), strict score > threshold; ties not split",
        "physical_events": physical_events,
        "students": len(student_ids),
        "logical_events_in_clean_stream": logical_events,
        "valid_boundary_aliases": valid_aliases,
        "expected_boundary_aliases_from_frozen_audit": expected_aliases,
        "structurally_flagged_events": structurally_flagged_events,
        "structural_flag_counts": dict(structural),
        "eligible_scores_excluded_by_structure": excluded_eligible_scores,
        "kc_observations_with_insufficient_history": insufficient_history_scores,
        "calibration_observations": threshold.observation_count,
        "calibration_students": len(contributing_students),
        "threshold": threshold.threshold,
        "calibration_alerts": threshold.alert_count,
        "empirical_false_alarm_rate": threshold.empirical_alert_rate,
        "single_kc_answer_injection_candidates_in_calibration_folds": answer_candidate_count,
        "students_with_single_kc_candidates": len(students_with_answer_candidates),
        "scores_file": str(scores_path),
        "scores_sha256": _sha256(scores_path),
        "detector_sha256": _sha256(PROJECT_ROOT / "src/memory/trace.py"),
        "injection_evaluation_run": False,
        "clean_data_limit": "Unmodified Fold 0-1 source, not verified answer truth",
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 模块④ 3.2：答案异常阈值校准", "",
             "只读 Fold 0—1 未注入证据流；结构报警隔离，合法边界别名只计一次。",
             "当前答案在到达后用于异常分数；没有预测指标或注入评价。", "",
             f"学生：{len(student_ids):,}（贡献合格分数 {len(contributing_students):,}）；"
             f"物理事件：{physical_events:,}；合法别名：{valid_aliases:,}。",
             f"合格 KC 观察：{threshold.observation_count:,}；"
             f"第 99 百分位阈值：{threshold.threshold:.17g}。",
             f"严格超过阈值的报警：{threshold.alert_count:,}；"
             f"经验误报率：{threshold.empirical_alert_rate:.9%}（目标 ≤1%）。",
             f"结构报警事件：{structurally_flagged_events:,}；"
             f"结构排除的合格分数：{excluded_eligible_scores:,}。",
             f"校准折单 KC 答案注入候选：{answer_candidate_count:,}，涉及"
             f"{len(students_with_answer_candidates):,} 名学生；正式随机抽样留待 3.3。",
             "", "未注入真实来源是操作性阴性参照，不能保证没有未知错标。",
             "检出率与报警精度须在 3.3 的已知注入真值及独立阴性样本上测量。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "students", "calibration_students", "calibration_observations",
        "threshold", "calibration_alerts", "empirical_false_alarm_rate",
        "valid_boundary_aliases", "structurally_flagged_events")},
        ensure_ascii=False, indent=2), flush=True)
    return report


def verify_calibration(output: Path = OUTPUT) -> dict:
    """Read-only verification of the sealed score distribution and report."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    scores_path = output / "scores.bin"
    if _sha256(scores_path) != report["scores_sha256"]:
        raise ValueError("calibration score file differs from frozen report")
    scores = array("d")
    with scores_path.open("rb") as stream:
        scores.fromfile(stream, report["calibration_observations"])
        if stream.read(1):
            raise ValueError("calibration score file has trailing bytes")
    if any(a > b for a, b in zip(scores, scores[1:])):
        raise ValueError("calibration scores are not sorted")
    checked = calibrate_surprise(scores)
    if (checked.threshold != report["threshold"] or
            checked.observation_count != report["calibration_observations"] or
            checked.alert_count != report["calibration_alerts"] or
            checked.empirical_alert_rate != report["empirical_false_alarm_rate"]):
        raise ValueError("calibration summary is inconsistent with sealed scores")
    return {"passed": True, "threshold": checked.threshold,
            "observations": checked.observation_count,
            "alerts": checked.alert_count,
            "empirical_false_alarm_rate": checked.empirical_alert_rate}


@dataclass
class _Reservoir:
    """Independent uniform sample without replacement over a streamed pool."""

    rng: random.Random
    seen: int = 0
    selected: list[dict] | None = None

    def __post_init__(self) -> None:
        self.selected = []

    def add(self, item: dict) -> None:
        self.seen += 1
        if len(self.selected) < CASE_TARGET:
            self.selected.append(item)
        else:
            index = self.rng.randrange(self.seen)
            if index < CASE_TARGET:
                self.selected[index] = item


def _frozen_alias_claims() -> tuple[dict[str, str], dict]:
    audit = json.loads(BOUNDARY_AUDIT.read_text(encoding="utf-8"))
    claims = {entry["alias_position_id"]: entry["logical_event_id"]
              for entry in audit["aliases"]}
    if len(claims) != audit["counts"]["boundary_aliases"]:
        raise ValueError("frozen boundary audit has duplicate alias IDs")
    return claims, audit


def _top(counter: Counter, limit: int = 10) -> list[dict]:
    return [{"key": str(key), "count": count} for key, count in counter.most_common(limit)]


def _triage_duplicates(claims: dict[str, str]) -> tuple[dict, list[dict]]:
    """Reproduce and dissect every Fold 0-1 clean-stream duplicate alarm."""
    detector = None
    previous = None
    first_by_key = {}
    physical_index = 0
    first_index = {}
    pairs = []
    students = Counter()
    windows = Counter()
    questions = Counter()
    kc_sets = Counter()
    answers = Counter()
    timestamps = Counter()
    repeats_per_key = Counter()
    position_gaps = Counter()
    row_gaps = Counter()
    valid_aliases = 0
    for event in iter_xes_events(TRAIN_FILE, folds={0, 1}):
        if previous is None or event.student_id != previous.student_id:
            detector = EvidenceDetector(event.student_id)
            first_by_key = {}
            first_index = {}
            physical_index = 0
        physical_index += 1
        alias_of = claims.get(event.event_id)
        audit = detector.observe(event, alias_of=alias_of)
        previous = event
        if audit.valid_alias:
            valid_aliases += 1
            continue
        key = (event.question_id, tuple(sorted(event.knowledge_point_ids)),
               event.correct, event.timestamp_ms)
        if "duplicate" in audit.structural_flags:
            first = first_by_key[key]
            gap = physical_index - first_index[key]
            same_row = first.source_row == event.source_row
            position_gap = event.position - first.position if same_row else None
            category = ("same_row_pos_1" if position_gap == 1 else
                        "same_row_pos_2" if position_gap == 2 else
                        "same_row_pos_3_5" if position_gap is not None and 3 <= position_gap <= 5 else
                        "same_row_pos_6plus" if position_gap is not None else
                        "cross_row")
            position_gaps[category] += 1
            row_gaps[abs(event.source_row - first.source_row)] += 1
            students[event.student_id] += 1
            windows[(event.student_id, event.source_row)] += 1
            questions[event.question_id] += 1
            kc_sets[str(tuple(sorted(event.knowledge_point_ids)))] += 1
            answers[event.correct] += 1
            timestamps[event.timestamp_ms] += 1
            repeats_per_key[(event.student_id, *key)] += 1
            pairs.append({
                "student_id": event.student_id, "first_event_id": first.event_id,
                "alarm_event_id": event.event_id, "question_id": event.question_id,
                "knowledge_point_ids": list(event.knowledge_point_ids),
                "correct": event.correct, "timestamp_ms": event.timestamp_ms,
                "first_source_row": first.source_row, "first_position": first.position,
                "alarm_source_row": event.source_row, "alarm_position": event.position,
                "physical_position_gap": gap, "same_source_row": same_row,
                "position_gap_if_same_row": position_gap,
                "matches_legal_boundary_shape": same_boundary_alias(first, event),
            })
        elif not audit.structural_flags:
            first_by_key[key] = event
            first_index[key] = physical_index
    total = len(pairs)
    if total != 18_248 or valid_aliases != 65:
        raise AssertionError(f"duplicate triage changed frozen calibration: {total}/{valid_aliases}")
    multiplicity = Counter(1 + count for count in repeats_per_key.values())
    same_row = total - position_gaps["cross_row"]
    adjacent = position_gaps["same_row_pos_1"]
    top_student = sum(count for _, count in students.most_common(10))
    top_window = sum(count for _, count in windows.most_common(10))
    result = {
        "duplicate_alarm_count": total,
        "all_four_logical_key_fields_identical_by_definition": True,
        "distinct_repeated_logical_keys": len(repeats_per_key),
        "copies_per_key_distribution": dict(sorted(multiplicity.items())),
        "answer_distribution": dict(answers),
        "kc_set_size_distribution": dict(Counter(len(row["knowledge_point_ids"]) for row in pairs)),
        "source_position_gap_distribution": dict(position_gaps),
        "source_row_gap_top": _top(row_gaps),
        "same_source_row_count": same_row,
        "same_source_row_fraction": same_row / total,
        "adjacent_position_count": adjacent,
        "adjacent_position_fraction": adjacent / total,
        "physical_position_gap_top": _top(Counter(row["physical_position_gap"] for row in pairs)),
        "matching_legal_boundary_shape_count": sum(row["matches_legal_boundary_shape"] for row in pairs),
        "legal_adjacent_window_aliases_separately_folded": valid_aliases,
        "students_with_alarms": len(students),
        "source_windows_with_alarms": len(windows),
        "top_10_student_share": top_student / total,
        "top_10_window_share": top_window / total,
        "top_students": _top(students), "top_windows": _top(windows),
        "top_questions": _top(questions), "top_kc_sets": _top(kc_sets),
        "top_timestamps": _top(timestamps),
        "examples": pairs[:20],
    }
    return result, pairs


def _clean_evaluation(claims: dict[str, str], threshold: float) -> tuple[dict, dict, list[dict]]:
    """Scan all Fold 2-3 before injection; lock samples and operational rates."""
    samples = {kind: _Reservoir(random.Random(SEED)) for kind in CLASSES}
    by_student = {}
    previous = None
    detector = None
    accepted_ids = set()
    last_kc_timestamp = {}
    physical_events = valid_aliases = 0
    for event in iter_xes_events(TRAIN_FILE, folds={2, 3}):
        physical_events += 1
        if previous is None or event.student_id != previous.student_id:
            detector = EvidenceDetector(event.student_id, answer_threshold=threshold)
            accepted_ids = set()
            last_kc_timestamp = {}
            by_student[event.student_id] = {kind: {"applicable": 0, "alarms": 0}
                                            for kind in (*STRUCTURE_CLASSES, "answer")}
            if len(by_student) % 1000 == 0:
                print(f"Correction preflight: {len(by_student):,} evaluation students", flush=True)
            previous = None
        stats = by_student[event.student_id]
        prior_logical = detector._last_logical
        prior_physical = previous
        alias_of = claims.get(event.event_id)
        if alias_of is not None:
            stats["alias_misfold"]["applicable"] += 1
        else:
            stats["duplicate"]["applicable"] += 1
            if prior_logical is not None:
                stats["timestamp_nonmonotonic"]["applicable"] += 1
        audit = detector.observe(event, alias_of=alias_of)
        previous = event
        for flag in audit.structural_flags:
            stats[flag]["alarms"] += 1
        if audit.valid_alias:
            valid_aliases += 1
            continue
        if audit.structural_flags:
            continue
        accepted_ids.add(event.event_id)
        if len(event.knowledge_point_ids) == 1:
            kc = event.knowledge_point_ids[0]
            score = audit.scores[0]
            item = {"event_id": event.event_id, "student_id": event.student_id,
                    "evidence_id": score.evidence_id, "fold": event.fold,
                    "source_row": event.source_row, "position": event.position,
                    "knowledge_point_id": kc, "original_correct": event.correct}
            samples["duplicate"].add(dict(item))
            if score.surprise is not None:
                stats["answer"]["applicable"] += 1
                stats["answer"]["alarms"] += int(score.answer_alert)
                samples["answer"].add({**item, "clean_surprise": score.surprise,
                                       "flipped_surprise": -log(
                                           1 - score.prior_correct_probability if event.correct else
                                           score.prior_correct_probability)})
            if (prior_logical is not None and
                    kc not in prior_logical.knowledge_point_ids and
                    event.timestamp_ms >= prior_logical.timestamp_ms and
                    prior_logical.timestamp_ms > 1 and
                    prior_logical.timestamp_ms - 1 > last_kc_timestamp.get(kc, 0)):
                samples["timestamp"].add({**item,
                    "wrong_timestamp_ms": prior_logical.timestamp_ms - 1,
                    "original_timestamp_ms": event.timestamp_ms})
            if (prior_physical is not None and
                    prior_physical.event_id in accepted_ids and
                    prior_physical.window_index is not None and
                    event.window_index == prior_physical.window_index + 1 and
                    event.source_row != prior_physical.source_row and
                    event.position == 0 and
                    not same_boundary_alias(prior_physical, event)):
                samples["alias"].add({**item, "after_event_id": prior_physical.event_id})
        for kc in event.knowledge_point_ids:
            last_kc_timestamp[kc] = event.timestamp_ms

    expected_aliases = sum(1 for entry in json.loads(BOUNDARY_AUDIT.read_text(encoding="utf-8"))["aliases"]
                           if entry["alias_position_id"] in claims and
                           entry["alias_source_row"] >= 0 and
                           # Fold is derived from the evaluation stream below.
                           entry["student_id"] in by_student)
    if valid_aliases != 56 or expected_aliases != valid_aliases:
        raise AssertionError(f"Fold 2-3 alias claims differ: {valid_aliases}/{expected_aliases}")
    totals = {kind: {field: sum(row[kind][field] for row in by_student.values())
                     for field in ("applicable", "alarms")}
              for kind in (*STRUCTURE_CLASSES, "answer")}
    for row in totals.values():
        row["operational_rate"] = (row["alarms"] / row["applicable"]
                                   if row["applicable"] else None)
    positive_students = {item["student_id"] for sample in samples.values()
                         for item in sample.selected}
    negative_used = set()
    negatives = {}
    for kind in ("alias", "answer", "timestamp", "duplicate"):
        key = "alias_misfold" if kind == "alias" else (
            "timestamp_nonmonotonic" if kind == "timestamp" else kind)
        eligible = [uid for uid, stats in by_student.items()
                    if uid not in positive_students and uid not in negative_used and
                    stats[key]["applicable"] > 0]
        random.Random(SEED).shuffle(eligible)
        negatives[kind] = eligible[:CASE_TARGET]
        negative_used.update(negatives[kind])
        if not negatives[kind]:
            raise ValueError(f"no independent negative students for {kind}")
    selection = {
        "seed": SEED, "target_per_class": CASE_TARGET,
        "candidate_counts": {kind: sample.seen for kind, sample in samples.items()},
        "positive_cases": {kind: sorted(sample.selected, key=lambda item: item["event_id"])
                           for kind, sample in samples.items()},
        "negative_students": negatives,
        "positive_student_count": len(positive_students),
        "all_negative_student_count": len(negative_used),
        "positive_negative_student_overlap": len(positive_students & negative_used),
    }
    if any(sample.seen == 0 for sample in samples.values()):
        raise ValueError("at least one real-data injection type has no candidates")
    return ({"physical_events": physical_events, "students": len(by_student),
             "valid_boundary_aliases": valid_aliases,
             "operational_rates": totals}, selection,
            [{"student_id": uid, **stats} for uid, stats in by_student.items()])


def preflight(output: Path = PREFLIGHT_OUTPUT) -> dict:
    """Finish duplicate attribution and full clean structural rates first."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    calibration = json.loads((OUTPUT / "report.json").read_text(encoding="utf-8"))
    claims, _ = _frozen_alias_claims()
    triage, pairs = _triage_duplicates(claims)
    clean, selection, student_stats = _clean_evaluation(claims, calibration["threshold"])
    output.mkdir(parents=True)
    pairs_path = output / "duplicate_pairs.jsonl"
    with pairs_path.open("w", encoding="utf-8") as destination:
        for row in pairs:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    stats_path = output / "clean_student_stats.jsonl"
    with stats_path.open("w", encoding="utf-8") as destination:
        for row in student_stats:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    selection_path = output / "selection.json"
    selection_path.write_text(json.dumps(selection, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    report = {"task": "Module ④ stage 3.3 pre-injection triage and clean evaluation",
              "fold_0_1_duplicate_triage": triage,
              "fold_2_3_clean_evaluation": clean,
              "selection_file": str(selection_path),
              "selection_sha256": _sha256(selection_path),
              "duplicate_pairs_file": str(pairs_path),
              "clean_student_stats_file": str(stats_path),
              "injection_run": False,
              "warning": "Operational clean-stream alarms do not have verified error truth"}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    lines = ["# 模块④ 3.3 注入前预检", "",
             "## Fold 0—1 duplicate 分诊", "",
             f"报警 {triage['duplicate_alarm_count']:,}；重复逻辑键 "
             f"{triage['distinct_repeated_logical_keys']:,}；合法边界别名另计 "
             f"{triage['legal_adjacent_window_aliases_separately_folded']:,}。",
             f"同来源行 {triage['same_source_row_fraction']:.4%}；"
             f"同来源行紧邻位置 {triage['adjacent_position_fraction']:.4%}；"
             f"前 10 学生占 {triage['top_10_student_share']:.4%}，"
             f"前 10 窗口占 {triage['top_10_window_share']:.4%}。",
             "", "| 来源位置间距 | 报警数 |", "| --- | ---: |"]
    for key, count in sorted(triage["source_position_gap_distribution"].items()):
        lines.append(f"| {key} | {count:,} |")
    lines.extend(["", "## Fold 2—3 全量干净流操作误报率", "",
                  "| 类别 | 报警 | 可适用事件 | 操作率 |",
                  "| --- | ---: | ---: | ---: |"])
    for kind in STRUCTURE_CLASSES:
        cell = clean["operational_rates"][kind]
        lines.append(f"| {kind} | {cell['alarms']:,} | {cell['applicable']:,} | "
                     f"{cell['operational_rate']:.6%} |")
    lines.extend(["", f"折 2—3 物理事件 {clean['physical_events']:,}；"
                  f"学生 {clean['students']:,}；合法别名 "
                  f"{clean['valid_boundary_aliases']:,}。",
                  "这些是无注入流的操作报警率，不能作为有真值的错误率。", "",
                  "## 注入前锁定抽样", "",
                  "| 类型 | 候选事件 | 抽中事件 | 独立阴性学生 |",
                  "| --- | ---: | ---: | ---: |"])
    for kind in CLASSES:
        lines.append(f"| {kind} | {selection['candidate_counts'][kind]:,} | "
                     f"{len(selection['positive_cases'][kind]):,} | "
                     f"{len(selection['negative_students'][kind]):,} |")
    lines.extend(["", "本预检未运行注入或更正。候选、抽中 ID 和阴性学生 ID 见 selection.json。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"triage": {key: triage[key] for key in (
        "duplicate_alarm_count", "same_source_row_fraction", "adjacent_position_fraction",
        "top_10_student_share", "top_10_window_share")},
        "clean_rates": clean["operational_rates"],
        "candidate_counts": selection["candidate_counts"],
        "selected": {kind: len(selection["positive_cases"][kind]) for kind in CLASSES},
        "negative_students": {kind: len(selection["negative_students"][kind]) for kind in CLASSES}},
        ensure_ascii=False, indent=2), flush=True)
    return report


def _sealed_student(events: list, claims: dict[str, str], threshold: float):
    """Seal the original decision weights once, before any fault is made."""
    detector = EvidenceDetector(events[0].student_id, answer_threshold=threshold)
    evaluator = EvidenceEvaluator()
    accepted = []
    for event in events:
        audit = detector.observe(event, alias_of=claims.get(event.event_id))
        if audit.valid_alias or audit.structural_flags:
            continue
        decisions = evaluator.decide(event)
        evaluator.commit(event, decisions)
        accepted.append((event, decisions))
    return accepted


def _replay_sealed(uid: int, records: list, kind: str | None = None,
                   target_id: str | None = None, altered=None, clone=None) -> LearnerMemory:
    memory = LearnerMemory(uid)
    for event, decisions in records:
        if kind == "alias" and event.event_id == target_id:
            continue
        current = altered if event.event_id == target_id and altered is not None else event
        memory.process_decisions(current, C11, decisions)
        if kind == "duplicate" and event.event_id == target_id:
            injected_decision = replace(decisions[0], event_id=clone.event_id, weight=1)
            memory.process_decisions(clone, C11, (injected_decision,))
    return memory


def _state_check(actual, expected, *, allow_empty: bool = False) -> dict:
    if allow_empty and actual is not None and expected is None and actual.observation_count == 0:
        expected = replace(actual, mastery_probability=C11.initial_mastery,
                           last_updated_ms=None, last_evidence_id=None)
    if actual is None or expected is None:
        return {"passed": actual is expected, "probability_diff": None,
                "actual": asdict(actual) if actual is not None else None,
                "expected": asdict(expected) if expected is not None else None}
    difference = abs(actual.mastery_probability - expected.mastery_probability)
    exact_fields = ("student_id", "knowledge_point_id", "observation_count",
                    "last_updated_ms", "last_evidence_id")
    passed = difference <= 1e-12 and all(
        getattr(actual, field) == getattr(expected, field) for field in exact_fields)
    return {"passed": passed, "probability_diff": difference,
            "actual": asdict(actual), "expected": asdict(expected)}


def _injected_audit(events: list, claims: dict[str, str], threshold: float,
                    target_id: str, kind: str, altered, clone):
    detector = EvidenceDetector(events[0].student_id, answer_threshold=threshold)
    for event in events:
        current = altered if event.event_id == target_id and altered is not None else event
        alias_of = (claims.get(event.event_id) if kind != "alias" or
                    event.event_id != target_id else None)
        if kind == "alias" and event.event_id == target_id:
            # The faulty fold is a claimed predecessor, not an ordinary arrival.
            alias_of = clone
        audit = detector.observe(current, alias_of=alias_of)
        if event.event_id == target_id:
            if kind == "duplicate":
                return detector.observe(clone), clone
            return audit, current
    raise KeyError(f"injection target absent: {target_id}")


def _case(kind: str, index: int, chosen: dict, events: list, records: list,
          clean: LearnerMemory, claims: dict[str, str], threshold: float,
          scores: array) -> dict:
    target_id = chosen["event_id"]
    target = next((event for event, _ in records if event.event_id == target_id), None)
    if target is None or len(target.knowledge_point_ids) != 1:
        raise AssertionError(f"locked {kind} target missing from accepted single-KC stream: {target_id}")
    kc = chosen["knowledge_point_id"]
    if target.knowledge_point_ids != (kc,):
        raise AssertionError(f"locked {kind} KC changed: {target_id}")
    sealed = next(decisions[0] for event, decisions in records if event.event_id == target_id)
    altered = clone = None
    if kind == "answer":
        altered = replace(target, correct=1 - target.correct)
        correction = EvidenceCorrection(kind, target.correct, "restore injected answer flip")
    elif kind == "timestamp":
        altered = replace(target, timestamp_ms=chosen["wrong_timestamp_ms"])
        correction = EvidenceCorrection(kind, target.timestamp_ms, "restore injected event time")
    elif kind == "duplicate":
        clone = replace(target, event_id=f"{target.event_id}:injected_duplicate",
                        source_file=f"injected_duplicate/{target.source_file}")
        correction = EvidenceCorrection(kind, reason="remove injected physical copy")
    elif kind == "alias":
        clone = chosen["after_event_id"]
        correction = EvidenceCorrection(kind, reason="restore falsely folded physical event")
    else:
        raise ValueError(kind)

    audit, flagged_event = _injected_audit(
        events, claims, threshold, target_id, kind, altered, clone)
    expected_flag = {"duplicate": "duplicate", "timestamp": "timestamp_nonmonotonic",
                     "alias": "alias_misfold"}.get(kind)
    detected = (bool(audit.scores and audit.scores[0].answer_alert) if kind == "answer"
                else expected_flag in audit.structural_flags)
    dirty = _replay_sealed(target.student_id, records, kind, target_id, altered,
                           clone if kind == "duplicate" else None)
    evidence_id = (KCObservation.from_learning_event(clone)[0].evidence_id
                   if kind == "duplicate" else chosen["evidence_id"])
    ledger = ({evidence_id: PhysicalEvidence(target, kc, sealed.weight, clone)}
              if kind == "alias" else None)
    all_kcs = sorted({point for event, _ in records for point in event.knowledge_point_ids})
    old_version = dirty.memory_version
    old_history = dirty.get_history()
    old_states = {(version, point): dirty.state_at(version, point)
                  for version in range(old_version + 1) for point in all_kcs}
    record = correct_evidence(dirty, evidence_id, correction, C11,
                              physical_ledger=ledger)
    if record.version != old_version + 1 or record.decision != "correct":
        raise AssertionError(f"{kind} did not append exactly one correction version: {target_id}")

    expected_path = {}
    for event, decisions in records:
        item = clean.trace_evidence(event.event_id)
        for decision in item.kc_decisions:
            if decision.observation.knowledge_point_id == kc:
                expected_path[event.event_id] = decision.next_state
    replay_checks = []
    maximum = 0.0
    for step in record.replay:
        expected = (expected_path[target_id] if kind == "duplicate" and
                    step.event_id == clone.event_id else expected_path[step.event_id])
        comparison = _state_check(step.next_state, expected)
        if not comparison["passed"]:
            raise AssertionError(f"gate 1 {kind} replay differs: {step.event_id}: {comparison}")
        maximum = max(maximum, comparison["probability_diff"])
        replay_checks.append({"event_id": step.event_id,
                              "evidence_id": step.evidence_id,
                              "source_version": step.source_version,
                              "recorded_weight": step.recorded_weight,
                              "effective_observation": asdict(step.effective_observation)
                              if step.effective_observation is not None else None,
                              "prior_state": asdict(step.prior_state),
                              "next_state": asdict(step.next_state),
                              "clean_comparison": comparison})
    final = _state_check(dirty.get_state(kc), clean.get_state(kc), allow_empty=True)
    if not final["passed"]:
        raise AssertionError(f"gate 1 {kind} final target differs: {target_id}: {final}")
    maximum = max(maximum, final["probability_diff"] or 0.0)
    for point in all_kcs:
        if point != kc and dirty.get_state(point) != clean.get_state(point):
            raise AssertionError(f"gate 1 {kind} unrelated KC changed: {target_id}/kc:{point}")

    for (version, point), expected in old_states.items():
        if dirty.state_at(version, point) != expected:
            raise AssertionError(f"gate 3 {kind} old state changed: {target_id}/{version}/{point}")
    if dirty.get_history()[:-1] != old_history:
        raise AssertionError(f"gate 3 {kind} old history changed: {target_id}")
    fixed_version = dirty.memory_version
    fixed_history = dirty.get_history()
    fixed_states = dict(dirty.knowledge_states)
    for attempt in range(5):
        repeated = correct_evidence(
            dirty, evidence_id,
            replace(correction, reason=f"idempotence repeat {attempt}"), C11,
            physical_ledger=ledger)
        if (repeated is not record or dirty.memory_version != fixed_version or
                dirty.get_history() != fixed_history or dirty.knowledge_states != fixed_states):
            raise AssertionError(f"gate 2 {kind} retry changed memory: {target_id}")
    location, chain = trace_evidence_chain(dirty, evidence_id)
    if len(chain) != 1 or chain[0] is not record or (location is None) != (kind == "alias"):
        raise AssertionError(f"{kind} correction chain incomplete: {target_id}")
    injected_score = (audit.scores[0].surprise if kind == "answer" else None)
    percentile = (surprise_percentile(injected_score, scores)
                  if injected_score is not None else None)
    if kind == "answer" and abs(injected_score - chosen["flipped_surprise"]) > 1e-12:
        raise AssertionError(f"answer surprise changed after locked selection: {target_id}")
    return {"class": kind, "case_index": index, "student_id": target.student_id,
            "original_event": asdict(target), "faulted_event": asdict(flagged_event)
            if kind != "alias" else None,
            "target_evidence_id": evidence_id, "anchor_event_id": clone if kind == "alias" else None,
            "sealed_original_weight": sealed.weight,
            "injected_weight": 1 if kind == "duplicate" else sealed.weight,
            "detector": {"expected_flag": expected_flag,
                         "structural_flags": list(audit.structural_flags),
                         "answer_alert": bool(audit.scores and audit.scores[0].answer_alert),
                         "detected_as_own_class": detected,
                         "surprise": injected_score,
                         "calibration_percentile": percentile},
            "correction": {"version": record.version,
                           "event_id": record.event.event_id,
                           "kind": correction.kind, "value": correction.value,
                           "replay_steps": len(record.replay)},
            "replay": replay_checks,
            "gates": {"restoration_passed": True,
                      "max_probability_diff": maximum,
                      "unrelated_kcs_checked": len(all_kcs) - 1,
                      "old_version_kc_queries_checked": len(old_states),
                      "old_history_unchanged": True,
                      "idempotence_retries_passed": 5},
            "clean_final_target": asdict(clean.get_state(kc))
            if clean.get_state(kc) is not None else None,
            "corrected_final_target": asdict(dirty.get_state(kc)),
            "original_location": {"version": location.version,
                                  "weight": location.weight}
            if location is not None else None}


def _quantile(values: list[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    left = int(position)
    return ordered[left] + (ordered[min(left + 1, len(ordered) - 1)] - ordered[left]) * (position - left)


def _precision(sensitivity: float | None, false_rate: float | None) -> float | None:
    if sensitivity is None or false_rate is None:
        return None
    true_alarm = sensitivity * 0.01
    false_alarm = false_rate * 0.99
    return true_alarm / (true_alarm + false_alarm) if true_alarm + false_alarm else None


def _student_bootstrap(positives: list[dict], negatives: list[dict]) -> dict:
    """Resample complete students, never individual events, in each arm."""
    positive_by_uid = Counter()
    for case in positives:
        uid = case["student_id"]
        hit, total = positive_by_uid.get(uid, (0, 0))
        positive_by_uid[uid] = (hit + int(case["detector"]["detected_as_own_class"]), total + 1)
    positive_clusters = list(positive_by_uid.values())
    negative_clusters = [(row["alarms"], row["applicable"]) for row in negatives]
    if not positive_clusters or not negative_clusters:
        raise ValueError("cluster interval requires both independent arms")
    rng = random.Random(SEED)
    sensitivity_draws = []
    false_rate_draws = []
    precision_draws = []
    undefined_precision_draws = 0
    for _ in range(10_000):
        pos_hit = pos_total = neg_alarm = neg_total = 0
        for _ in positive_clusters:
            hit, count = positive_clusters[rng.randrange(len(positive_clusters))]
            pos_hit += hit
            pos_total += count
        for _ in negative_clusters:
            alarm, count = negative_clusters[rng.randrange(len(negative_clusters))]
            neg_alarm += alarm
            neg_total += count
        sensitivity = pos_hit / pos_total
        false_rate = neg_alarm / neg_total if neg_total else None
        if false_rate is None:
            continue
        sensitivity_draws.append(sensitivity)
        false_rate_draws.append(false_rate)
        precision = _precision(sensitivity, false_rate)
        if precision is None:
            undefined_precision_draws += 1
        else:
            precision_draws.append(precision)
    return {"iterations": 10_000, "seed": SEED,
            "sensitivity_95_interval": [_quantile(sensitivity_draws, 0.025),
                                        _quantile(sensitivity_draws, 0.975)],
            "false_alarm_95_interval": [_quantile(false_rate_draws, 0.025),
                                        _quantile(false_rate_draws, 0.975)],
            "precision_at_1pct_95_interval": [_quantile(precision_draws, 0.025),
                                               _quantile(precision_draws, 0.975)],
            "undefined_precision_draws": undefined_precision_draws}


def inject(output: Path = STUDY_OUTPUT) -> dict:
    """Run the locked Fold 2-3 cases, four gates, and separate regression."""
    output = Path(output)
    if any((output / name).exists() for name in ("report.json", "report.md", "injection.json", "cases")):
        raise FileExistsError(f"existing correction study results preserved: {output}")
    preflight_report = json.loads((PREFLIGHT_OUTPUT / "report.json").read_text(encoding="utf-8"))
    selection_path = PREFLIGHT_OUTPUT / "selection.json"
    if _sha256(selection_path) != preflight_report["selection_sha256"]:
        raise ValueError("locked pre-injection selection changed")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    if selection["seed"] != SEED or selection["positive_negative_student_overlap"]:
        raise ValueError("invalid sealed injection allocation")
    calibration = json.loads((OUTPUT / "report.json").read_text(encoding="utf-8"))
    if not verify_calibration()["passed"]:
        raise ValueError("answer threshold calibration failed verification")
    threshold = calibration["threshold"]
    scores = array("d")
    with (OUTPUT / "scores.bin").open("rb") as source:
        scores.fromfile(source, calibration["calibration_observations"])
    claims, _ = _frozen_alias_claims()
    by_uid = {}
    for kind in CLASSES:
        for index, chosen in enumerate(selection["positive_cases"][kind], 1):
            by_uid.setdefault(chosen["student_id"], []).append((kind, index, chosen))
    cases = {kind: [] for kind in CLASSES}
    processed = set()
    for uid, group in groupby(iter_xes_events(
            TRAIN_FILE, student_ids=set(by_uid), folds={2, 3}),
            key=lambda item: item.student_id):
        if uid in processed:
            raise ValueError(f"noncontiguous selected student {uid}")
        processed.add(uid)
        events = list(group)
        records = _sealed_student(events, claims, threshold)
        clean = _replay_sealed(uid, records)
        for kind, index, chosen in by_uid[uid]:
            case = _case(kind, index, chosen, events, records, clean, claims, threshold, scores)
            cases[kind].append(case)
            print(f"Correction injection {kind}: {len(cases[kind])}/"
                  f"{len(selection['positive_cases'][kind])} passed", flush=True)
    if processed != set(by_uid):
        raise AssertionError(f"selected students absent: {sorted(set(by_uid) - processed)}")
    if any(len(cases[kind]) != len(selection["positive_cases"][kind]) for kind in CLASSES):
        raise AssertionError("injection cases did not cover locked sample")

    negative_ids = {uid for ids in selection["negative_students"].values() for uid in ids}
    student_stats = {}
    with (PREFLIGHT_OUTPUT / "clean_student_stats.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["student_id"] in negative_ids:
                student_stats[row["student_id"]] = row
    if set(student_stats) != negative_ids:
        raise AssertionError("an independent negative student is missing from the clean scan")
    class_results = {}
    for kind in CLASSES:
        key = ("timestamp_nonmonotonic" if kind == "timestamp" else
               "alias_misfold" if kind == "alias" else kind)
        negative = [student_stats[uid][key] for uid in selection["negative_students"][kind]]
        false_alarms = sum(row["alarms"] for row in negative)
        applicable = sum(row["applicable"] for row in negative)
        detected = sum(case["detector"]["detected_as_own_class"] for case in cases[kind])
        total = len(cases[kind])
        if not applicable:
            raise AssertionError(f"no applicable independent negative evidence for {kind}")
        sensitivity = detected / total
        false_rate = false_alarms / applicable
        actual_precision = detected / (detected + false_alarms) if detected + false_alarms else None
        answer_percentiles = [case["detector"]["calibration_percentile"]
                              for case in cases[kind] if kind == "answer"]
        class_results[kind] = {
            "positive_cases": total,
            "positive_students": len({case["student_id"] for case in cases[kind]}),
            "detected_injected_cases": detected,
            "detection_rate": sensitivity,
            "negative_students": len(selection["negative_students"][kind]),
            "negative_applicable_evidence": applicable,
            "negative_alarms": false_alarms,
            "negative_false_alarm_rate": false_rate,
            "actual_mixture_prevalence": total / (total + applicable),
            "actual_mixture_alarm_precision": actual_precision,
            "alarm_precision_at_1pct_prevalence": _precision(sensitivity, false_rate),
            "student_cluster_bootstrap": _student_bootstrap(cases[kind], negative),
            "answer_injected_surprise_percentile": {
                "minimum": _quantile(answer_percentiles, 0),
                "p25": _quantile(answer_percentiles, 0.25),
                "median": _quantile(answer_percentiles, 0.5),
                "p75": _quantile(answer_percentiles, 0.75),
                "maximum": _quantile(answer_percentiles, 1),
            } if kind == "answer" else None,
            "maximum_recovery_probability_diff": max(
                case["gates"]["max_probability_diff"] for case in cases[kind]),
            "old_version_kc_queries_checked": sum(
                case["gates"]["old_version_kc_queries_checked"] for case in cases[kind]),
            "idempotence_retries_checked": 5 * total,
        }

    # This verification writes only to the new correction subtree.
    from experiments.verify_evidence import verify
    verification_path = output / "verification"
    if verification_path.exists():
        raise FileExistsError(f"existing verification preserved: {verification_path}")
    verified = verify(verification_path)
    if not (verified["trace_checked"] == verified["trace_complete"] and
            verified["version_pairs_checked"] == verified["version_pairs_passed"] and
            verified["idempotence_checks"] == verified["idempotence_passed"] and
            verified["bkt_logged_w1_equal_checks"] == verified["logical_events"]):
        raise AssertionError("gate 4 legacy verification checks were not all 100%")

    output.mkdir(parents=True, exist_ok=True)
    case_directory = output / "cases"
    case_directory.mkdir()
    case_paths = {}
    for kind in CLASSES:
        case_paths[kind] = []
        for case in sorted(cases[kind], key=lambda item: item["case_index"]):
            path = case_directory / f"{kind}_{case['case_index']:03d}.json"
            path.write_text(json.dumps(case, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
            case_paths[kind].append(str(path))
    injection_record = {"seed": SEED, "folds": [2, 3],
                        "selection_file": str(selection_path),
                        "selection_sha256": _sha256(selection_path),
                        "calibration_report": str(OUTPUT / "report.json"),
                        "calibration_scores_sha256": calibration["scores_sha256"],
                        "answer_threshold": threshold,
                        "bkt_parameters_for_state_replay_only": asdict(C11),
                        "decision_policy": "seal original EvidenceEvaluator weights once; reuse in both arms",
                        "injection_protocol": selection,
                        "case_files": case_paths}
    (output / "injection.json").write_text(
        json.dumps(injection_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    clean = preflight_report["fold_2_3_clean_evaluation"]
    report = {"task": "Module ④ stage 3.3 controlled real-source injection and correction",
              "protocol": "PROTOCOL_CORRECTION.md §§4-5",
              "duplicate_triage": preflight_report["fold_0_1_duplicate_triage"],
              "duplicate_source_audit": str(DUPLICATE_AUDIT_OUTPUT / "report.md"),
              "duplicate_classification": "c_unable_to_distinguish",
              "prior_suspected_data_quality_finding_withdrawn": True,
              "full_clean_fold_2_3": clean,
              "class_results": class_results,
              "gates": {"restoration_four_classes": True,
                        "tolerance": 1e-12,
                        "five_retries_all_cases": True,
                        "old_versions_all_kcs_unchanged": True,
                        "legacy_four_checks_100pct": True,
                        "baseline_unit_tests": "run separately: python -m unittest discover -s tests -q"},
              "legacy_verification": verified,
              "injection_file": str(output / "injection.json"),
              "cases_directory": str(case_directory),
              "limits": ["Unmodified source has no verified error labels; alarms are operational.",
                         "Fixed recorded weights do not recompute downstream conflict decisions.",
                         "Answer statistical detection excludes structural co-alarms.",
                         "The duplicate key cannot distinguish record duplication from legitimate repeated responses.",
                         "Alias has only 54 negative applicable claims; its zero observed alarms are not a zero-risk guarantee."]}
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
    lines = ["# 模块④ 3.3：四类注入与纠正", "",
             "注入案例来自 Fold 2—3 真实来源候选；注入故障有已知真值。"
             "原始 EvidenceEvaluator 决策权重先封存，干净与污染重放使用同一份权重。", "",
             "## 注入前重复报警分诊", "",
             "Fold 0—1 的 18,248 个 duplicate 报警中，18,188 个在同一来源行；"
             "分布于 3,423 名学生及 4,123 个窗口，合法边界别名 65 个另行折叠。"
             "补充核查发现 282 对异答案同时间戳事件，涉及 255 名学生；"
             "归类为 (c) 该方法无法区分。此前疑似数据质量发现判断已撤回。", "",
             "## Fold 2—3 完整未注入流：结构操作报警率", "",
             "| 检出器 | 报警 | 可适用证据 | 操作报警率 |",
             "| --- | ---: | ---: | ---: |"]
    for key in STRUCTURE_CLASSES:
        row = clean["operational_rates"][key]
        lines.append(f"| {key} | {row['alarms']:,} | {row['applicable']:,} | "
                     f"{row['operational_rate']:.6%} |")
    lines.extend(["", "## 四类注入与独立阴性样本", "",
                  "| 类别 | 检出/注入 | 检出率 [95% 学生簇区间] | "
                  "阴性报警/适用 | 阴性率 [95% 区间] | 1% 流行率报警精度 [95% 区间] |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for kind in CLASSES:
        row = class_results[kind]
        ci = row["student_cluster_bootstrap"]
        formatted = lambda value: "不可估" if value is None else f"{value:.3%}"
        interval = lambda pair: f"[{formatted(pair[0])}, {formatted(pair[1])}]"
        lines.append(f"| {kind} | {row['detected_injected_cases']}/{row['positive_cases']} | "
                     f"{formatted(row['detection_rate'])} {interval(ci['sensitivity_95_interval'])} | "
                     f"{row['negative_alarms']}/{row['negative_applicable_evidence']} | "
                     f"{formatted(row['negative_false_alarm_rate'])} "
                     f"{interval(ci['false_alarm_95_interval'])} | "
                     f"{formatted(row['alarm_precision_at_1pct_prevalence'])} "
                     f"{interval(ci['precision_at_1pct_95_interval'])} |")
    lines.extend(["", "只有时间倒退在本次注入中完整检出，且在 18,997 条独立阴性适用观察上零报警。"
                  "duplicate 与答案须按检出率、阴性报警率和 1% 流行率报警精度三列并列解读；"
                  "duplicate 的逻辑键无法裁定真实同答案配对。"
                  "alias 的阴性分母仅 54，不能据此称为同样的干净胜利。", ""])
    lines.extend(["", "构造样本中的实际注入比例和实测报警精度另列；"
                  "主表精度统一标准化到 1% 注入流行率。", "",
                  "| 类别 | 正例学生 / 阴性学生 | 实际注入比例 | 实际混合报警精度 |",
                  "| --- | ---: | ---: | ---: |"])
    for kind in CLASSES:
        row = class_results[kind]
        actual = row["actual_mixture_alarm_precision"]
        precision_cell = f"{actual:.4%}" if actual is not None else "不可估"
        lines.append(f"| {kind} | {row['positive_students']} / {row['negative_students']} | "
                     f"{row['actual_mixture_prevalence']:.4%} | "
                     f"{precision_cell} |")
    answer = class_results["answer"]["answer_injected_surprise_percentile"]
    lines.extend(["", "答案注入 surprise 在未注入校准分布中的分位数："
                  f"最小 {answer['minimum']:.4f}，P25 {answer['p25']:.4f}，"
                  f"中位 {answer['median']:.4f}，P75 {answer['p75']:.4f}，"
                  f"最大 {answer['maximum']:.4f}。逐例见 cases。", "",
                  "## 四道门", "",
                  "1. 四类逐步轨迹与干净重放一致，概率容差 1e-12，其他字段精确一致。",
                  "2. 每条更正重复 5 次，版本与状态不变。",
                  "3. 更正前每个历史 `(version, kc)` 在更正后查询结果完全一致。",
                  "4. 既有四项独立验证 100%；单元测试另以模块命令执行。", "",
                  "零报警单元的学生簇重抽区间会退化；尤其别名阴性仅 54 条适用声明，"
                  "不能将 0/54 解读为真实误报风险为零或精度保证为 100%。", "",
                  "限制：无注入真实来源没有错标真值，只能作可追溯演示；"
                  "固定历史 w 不会重判下游冲突，若证据本身错，下游冲突判定本应不同。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"class_results": class_results,
                      "legacy_verification": verified}, ensure_ascii=False, indent=2), flush=True)
    return report


def audit_duplicate_source(output: Path = DUPLICATE_AUDIT_OUTPUT) -> dict:
    """Audit opposite-answer same-time pairs and inspect frozen duplicate alarms."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing duplicate source audit preserved: {output}")
    pair_path = PREFLIGHT_OUTPUT / "duplicate_pairs.jsonl"
    with pair_path.open("r", encoding="utf-8") as source:
        alarm_pairs = [json.loads(line) for line in source]
    if len(alarm_pairs) != 18_248:
        raise AssertionError("frozen duplicate alarm count changed")
    by_student = Counter(pair["student_id"] for pair in alarm_pairs)
    if len(by_student) != 3_423:
        raise AssertionError("frozen duplicate student count changed")
    selected = random.Random(SEED).sample(alarm_pairs, 20)
    selected_ids = {pair[field] for pair in selected
                    for field in ("first_event_id", "alarm_event_id")}
    selected_events = {}
    opposite_pairs = opposite_groups = opposite_students = 0
    opposite_same_row = opposite_adjacent = 0
    per_kc_projection_pairs = per_kc_projection_groups = 0
    multiplicity = Counter()
    opposite_student_counts = Counter()
    student_count = 0
    for uid, stream in groupby(iter_xes_events(TRAIN_FILE, folds={0, 1}),
                               key=lambda event: event.student_id):
        student_count += 1
        exact = {}
        per_kc = {}
        for event in stream:
            if event.event_id in selected_ids:
                selected_events[event.event_id] = event
            key = (event.question_id, tuple(sorted(event.knowledge_point_ids)),
                   event.timestamp_ms)
            buckets = exact.setdefault(key, ([], []))
            buckets[event.correct].append(event)
            for kc in event.knowledge_point_ids:
                count = per_kc.setdefault((event.question_id, kc, event.timestamp_ms),
                                          [0, 0])
                count[event.correct] += 1
        student_has_opposite = False
        for wrong, right in exact.values():
            if not wrong or not right:
                continue
            student_has_opposite = True
            count = len(wrong) * len(right)
            opposite_pairs += count
            opposite_groups += 1
            opposite_student_counts[uid] += count
            multiplicity[(len(wrong), len(right))] += 1
            right_by_row = Counter(event.source_row for event in right)
            opposite_same_row += sum(right_by_row[event.source_row] for event in wrong)
            opposite_adjacent += sum(
                left.source_row == other.source_row and
                abs(left.position - other.position) == 1
                for left in wrong for other in right)
        opposite_students += student_has_opposite
        for wrong, right in per_kc.values():
            if wrong and right:
                per_kc_projection_pairs += wrong * right
                per_kc_projection_groups += 1
    if selected_ids != set(selected_events):
        raise AssertionError(f"raw events missing: {sorted(selected_ids - set(selected_events))}")
    source_rows = {event.source_row for event in selected_events.values()}
    raw_rows = {}
    with TRAIN_FILE.open("r", encoding="utf-8-sig", newline="") as source:
        for source_row, raw in enumerate(csv.DictReader(source)):
            if source_row in source_rows:
                raw_rows[source_row] = raw
            if len(raw_rows) == len(source_rows):
                break
    if set(raw_rows) != source_rows:
        raise AssertionError("sampled original CSV rows missing")

    counts = sorted(by_student.values())
    top10 = by_student.most_common(10)
    report = {
        "task": "Fold 0-1 duplicate source decisive check",
        "folds": [0, 1], "seed": SEED,
        "students_scanned": student_count,
        "opposite_answer_same_student_question_exact_kc_set_timestamp": {
            "physical_unordered_pair_count": opposite_pairs,
            "distinct_student_question_kc_set_timestamp_groups": opposite_groups,
            "students_with_pairs": opposite_students,
            "pairs_in_same_source_row": opposite_same_row,
            "pairs_in_different_source_rows": opposite_pairs - opposite_same_row,
            "adjacent_position_pairs_in_same_row": opposite_adjacent,
            "answer_0_answer_1_group_size_distribution": [
                {"answer_0_count": sizes[0], "answer_1_count": sizes[1],
                 "groups": count} for sizes, count in sorted(multiplicity.items())],
            "top_10_students_by_pair_count": [
                {"student_id": uid, "pairs": count}
                for uid, count in opposite_student_counts.most_common(10)],
        },
        "same_single_kc_projection": {
            "pair_count_across_kc_projections": per_kc_projection_pairs,
            "student_question_kc_timestamp_groups": per_kc_projection_groups,
            "unit_warning": "A pair sharing multiple KCs is counted once per shared KC"},
        "frozen_duplicate_alarms_by_student": {
            "alarms": len(alarm_pairs), "students": len(by_student),
            "median_alarms_per_flagged_student": median(counts),
            "maximum_alarms_per_student": max(counts),
            "top_10_alarm_count": sum(count for _, count in top10),
            "top_10_share": sum(count for _, count in top10) / len(alarm_pairs),
            "top_10_students": [{"student_id": uid, "alarms": count}
                                for uid, count in top10],
            "alarm_count_per_student_distribution": dict(sorted(Counter(counts).items())),
        },
        "sample_method": "uniform sample without replacement of 20 frozen alarm pairs",
        "sample_case_files": [str(STUDY_OUTPUT / "cases" /
                                  f"duplicate_source_{index:03d}.json")
                              for index in range(1, 21)],
        "decision_pending": False,
        "classification": "c_unable_to_distinguish",
        "classification_text": "该方法无法区分：同逻辑键报警既未确认为记录重复，也未确认为合法重复作答。",
        "data_quality_finding_withdrawn": True,
        "sample_table": str(STUDY_OUTPUT / "cases" / "duplicate_source_samples.md"),
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    rows = ["# duplicate 来源决定性检查", "",
            "计数单位：同一学生、题目、**完整 KC 集合**、时间戳下，"
            "答案 0 与答案 1 的不同物理事件无序配对。"
            "每组贡献 `n0×n1` 对；另列逐 KC 投影，不与主计数相加。", "",
            f"不同答案配对：{opposite_pairs:,} 对，涉及 {opposite_groups:,} 组、"
            f"{opposite_students:,} 名学生；同来源行 {opposite_same_row:,} 对，"
            f"同来源行相邻位置 {opposite_adjacent:,} 对。", "",
            f"18,248 条 duplicate 报警分布于 3,423 名学生：中位数 "
            f"{median(counts):g}，最大 {max(counts)}，前 10 名合计 "
            f"{sum(count for _, count in top10):,}（"
            f"{sum(count for _, count in top10) / len(alarm_pairs):.4%}）。", "",
            "20 对均匀随机样本的完整原始 CSV 行与来源位置见 `cases/duplicate_source_*.json`。",
            "结论：(c) 该方法无法区分。此前疑似数据质量发现归类已撤回；"
            "同答案报警不能确认为记录重复或合法重复作答。", ""]
    (output / "report.md").write_text("\n".join(rows), encoding="utf-8")
    case_dir = STUDY_OUTPUT / "cases"
    if not case_dir.is_dir():
        raise FileNotFoundError(case_dir)
    printed = []
    for index, pair in enumerate(selected, 1):
        sides = []
        for field in ("first_event_id", "alarm_event_id"):
            event = selected_events[pair[field]]
            raw = raw_rows[event.source_row]
            tokens = {name: raw[name].split(",")[event.position]
                      for name in ("questions", "concepts", "responses", "timestamps",
                                   "selectmasks")}
            if (int(tokens["questions"]) != event.question_id or
                    int(tokens["responses"]) != event.correct or
                    int(tokens["timestamps"]) != event.timestamp_ms):
                raise AssertionError(f"sample raw CSV tokens differ: {event.event_id}")
            sides.append({"event": asdict(event), "source_row": event.source_row,
                          "position": event.position,
                          "window_index": event.window_index,
                          "timestamp_ms": event.timestamp_ms,
                          "original_position_tokens": tokens,
                          "original_csv_row": raw})
        destination = case_dir / f"duplicate_source_{index:03d}.json"
        if destination.exists():
            raise FileExistsError(destination)
        destination.write_text(json.dumps({"sample_index": index,
                                           "selection_seed": SEED,
                                           "frozen_pair": pair,
                                           "first": sides[0],
                                           "alarm": sides[1]},
                                          ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        printed.append({"sample": index, "first_event_id": pair["first_event_id"],
                        "alarm_event_id": pair["alarm_event_id"],
                        "first": {key: sides[0][key] for key in
                                  ("position", "window_index", "source_row", "timestamp_ms")},
                        "alarm": {key: sides[1][key] for key in
                                  ("position", "window_index", "source_row", "timestamp_ms")}})
    print(json.dumps({"opposite_pairs": opposite_pairs,
                      "opposite_groups": opposite_groups,
                      "opposite_students": opposite_students,
                      "same_row": opposite_same_row,
                      "adjacent": opposite_adjacent,
                      "duplicate_students": report["frozen_duplicate_alarms_by_student"],
                      "raw_pair_samples": printed},
                     ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--calibrate", action="store_true")
    operation.add_argument("--verify-calibration", action="store_true")
    operation.add_argument("--preflight", action="store_true")
    operation.add_argument("--inject", action="store_true")
    operation.add_argument("--duplicate-audit", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.calibrate:
        calibrate(args.output)
    elif args.verify_calibration:
        print(json.dumps(verify_calibration(args.output), ensure_ascii=False, indent=2))
    elif args.preflight:
        preflight(args.output if args.output != OUTPUT else PREFLIGHT_OUTPUT)
    elif args.duplicate_audit:
        audit_duplicate_source(args.output if args.output != OUTPUT else DUPLICATE_AUDIT_OUTPUT)
    else:
        inject(args.output if args.output != OUTPUT else STUDY_OUTPUT)


if __name__ == "__main__":
    main()
