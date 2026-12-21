"""WO-05b: stratify frozen out-of-fold constants without rewriting predictions."""

import argparse
import hashlib
import json
from itertools import zip_longest
from math import fsum
from pathlib import Path

from experiments.constant_baseline import OUTPUT
from experiments.evidence_study import C11
from experiments.reset_protocol import score_sequence, stream_interactions
from src.paths import TRAIN_FILE


LAYERS = ("0", "1", "2", "3-5", "6+")
CATEGORIES = ("overall", "with_history", *LAYERS)
LEVELS = ("question", "kc_from_question")


def history_bucket(count: int) -> str:
    if count < 0:
        raise ValueError("negative history count")
    return str(count) if count <= 2 else "3-5" if count <= 5 else "6+"


def _empty_counts() -> dict:
    return {level: {category: [[0, 0] for _ in range(5)] for category in CATEGORIES}
            for level in LEVELS}


def _empty_student() -> dict:
    return {level: {category: [0, 0] for category in CATEGORIES} for level in LEVELS}


def _auc(fold_counts: list[list[int]], scores: list[float]) -> float | None:
    grouped = {}
    for (n, positives), score in zip(fold_counts, scores):
        group = grouped.setdefault(score, [0, 0])
        group[0] += n
        group[1] += positives
    total_pos = sum(pos for _, pos in grouped.values())
    total_neg = sum(n - pos for n, pos in grouped.values())
    if not total_pos or not total_neg:
        return None
    negatives_before = 0
    favorable = 0.0
    for score in sorted(grouped):
        n, pos = grouped[score]
        neg = n - pos
        favorable += pos * (negatives_before + neg / 2)
        negatives_before += neg
    return favorable / (total_pos * total_neg)


def _brier_sum(n: int, positive: int, prediction: float) -> float:
    return positive * (1 - prediction) ** 2 + (n - positive) * prediction ** 2


def _add(student: dict, global_counts: dict, level: str, category: str,
         fold: int, correct: int) -> None:
    student[level][category][0] += 1
    student[level][category][1] += correct
    global_counts[level][category][fold][0] += 1
    global_counts[level][category][fold][1] += correct


def _student_record(uid: int, fold: int, student: dict, rates: dict) -> dict:
    levels = {}
    for level in LEVELS:
        score = rates[fold][level]
        levels[level] = {}
        for category, (n, positive) in student[level].items():
            levels[level][category] = {
                "count": n, "positive": positive,
                "squared_error_sum": _brier_sum(n, positive, score),
            }
    return {"student_id": uid, "outer_fold": fold, "levels": levels}


def _summary(fold_counts: list[list[int]], scores: list[float]) -> dict:
    n = sum(row[0] for row in fold_counts)
    positive = sum(row[1] for row in fold_counts)
    loss_sum = fsum(_brier_sum(count, yes, score)
                    for (count, yes), score in zip(fold_counts, scores))
    return {"count": n, "positive": positive, "negative": n - positive,
            "squared_error_sum": loss_sum,
            "brier": loss_sum / n if n else None,
            "auc": _auc(fold_counts, scores)}


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    report_path = output / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    split_bytes = Path(report["split_file"]).read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != report["split_sha256"]:
        raise ValueError("student splits changed")
    rates = [fold["train_rates"] for fold in report["folds"]]
    counts = _empty_counts()
    student_path = output / "student_sufficient_stats.jsonl"
    temporary = student_path.with_suffix(".jsonl.tmp")
    student_total = 0
    student_count = 0
    current_uid = None
    current_fold = None
    current = None
    try:
        with (output / "predictions.jsonl").open("r", encoding="utf-8") as source, \
             temporary.open("w", encoding="utf-8") as destination:
            scores = score_sequence(stream_interactions(TRAIN_FILE, test_windows=False),
                                    C11, history_mode="capped")
            for index, (line, history) in enumerate(zip_longest(source, scores)):
                if line is None or history is None:
                    raise ValueError(f"target count differs at index {index}")
                prediction = json.loads(line)
                if (prediction["event_id"] != history["event_id"] or
                    prediction["student_id"] != history["student_id"] or
                    prediction["correct"] != history["correct"] or
                    tuple(prediction["knowledge_point_ids"]) != history["knowledge_point_ids"]):
                    raise ValueError(f"prediction/history misalignment at {history['event_id']}")
                uid = history["student_id"]
                fold = prediction["outer_fold"]
                if prediction["predictions"] != rates[fold]:
                    raise ValueError(f"training constant changed at {history['event_id']}")
                if uid != current_uid:
                    if current is not None:
                        record = _student_record(current_uid, current_fold, current, rates)
                        student_total += record["levels"]["question"]["overall"]["count"]
                        student_count += 1
                        destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                    current_uid, current_fold, current = uid, fold, _empty_student()
                elif fold != current_fold:
                    raise ValueError(f"student {uid} crosses outer folds")
                correct = history["correct"]
                common = ("overall", "with_history") if not history["structural_cold"] else ("overall",)
                for category in (*common, history_bucket(history["min_history"])):
                    _add(current, counts, "question", category, fold, correct)
                for kc_count in history["kc_history_counts"]:
                    for category in (*common, history_bucket(kc_count)):
                        _add(current, counts, "kc_from_question", category, fold, correct)
            if current is not None:
                record = _student_record(current_uid, current_fold, current, rates)
                student_total += record["levels"]["question"]["overall"]["count"]
                student_count += 1
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    stratified = {}
    checks = {"student_count": student_count, "student_question_target_sum": student_total}
    for level in LEVELS:
        scores = [rate[level] for rate in rates]
        stratified[level] = {category: _summary(counts[level][category], scores)
                             for category in CATEGORIES}
        overall = stratified[level]["overall"]
        layer_counts = sum(stratified[level][layer]["count"] for layer in LAYERS)
        layer_brier = fsum(stratified[level][layer]["brier"] *
                           stratified[level][layer]["count"] for layer in LAYERS) / overall["count"]
        checks[level] = {"layer_count_sum": layer_counts,
                         "weighted_layer_brier": layer_brier,
                         "overall_brier": overall["brier"],
                         "weighted_brier_difference": abs(layer_brier - overall["brier"]),
                         "original_report_brier_difference": abs(
                             overall["brier"] - report["overall"][
                                 "question_brier" if level == "question" else "kc_brier"])}
        if layer_counts != overall["count"] or checks[level]["weighted_brier_difference"] > 1e-12:
            raise ValueError(f"layer Brier failed to reconstruct overall for {level}")
    if student_total != 3557113 or student_count != 11563:
        raise ValueError("student target count mismatch")
    if stratified["question"]["overall"]["count"] != 3557113:
        raise ValueError("question target count mismatch")
    temporary.replace(student_path)
    report["stratification"] = {
        "history_mode": "capped", "structural_cold_prefix": 200,
        "with_history_definition": "sequence position >= 200; may have zero same-KC history",
        "question_layer_definition": "minimum available same-KC history across question KCs",
        "kc_layer_definition": "available history of the individual derived KC",
        "layers": list(LAYERS), "metrics": stratified,
        "student_statistics_file": str(student_path), "checks": checks,
    }
    report["overall"]["question_auc"] = stratified["question"]["overall"]["auc"]
    report["overall"]["kc_auc"] = stratified["kc_from_question"]["overall"]["auc"]
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    markdown_path = output / "report.md"
    original = markdown_path.read_text(encoding="utf-8").split("\n## WO-05b", 1)[0].rstrip()
    lines = [original, "", "## WO-05b 分层与整体指标", "",
             "按 `capped` 口径分层。有历史层指序列位置 ≥200；五个历史层按可用同 KC 历史数划分，题目取各 KC 的最小值。", "",
             "| 粒度 | 层 | 目标数 | Brier | AUC |", "| --- | --- | ---: | ---: | ---: |"]
    for level in LEVELS:
        for category in CATEGORIES:
            row = stratified[level][category]
            auc = "—" if row["auc"] is None else f"{row['auc']:.6f}"
            lines.append(f"| {level} | {category} | {row['count']:,} | {row['brier']:.6f} | {auc} |")
    lines += ["", f"学生数 {student_count:,}，学生题目目标数之和 {student_total:,}。",
              f"题目级分层加权 Brier 与整体之差 {checks['question']['weighted_brier_difference']:.3g}；"
              f"KC 级之差 {checks['kc_from_question']['weighted_brier_difference']:.3g}。",
              "学生级目标数、正确数与平方误差和见 `student_sufficient_stats.jsonl`；"
              "AUC 使用五个外层折的训练常数作精确带并列秩计算。", ""]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return report["stratification"]


def verify(output: Path = OUTPUT) -> dict:
    """Reconstruct counts and loss sums from persisted student clusters."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    stratified = report["stratification"]["metrics"]
    splits = json.loads(Path(report["split_file"]).read_text(encoding="utf-8"))
    memberships = {uid: fold["fold"] for fold in splits["outer_folds"]
                   for uid in fold["eval_student_ids"]}
    counts = {level: {category: 0 for category in CATEGORIES} for level in LEVELS}
    losses = {level: {category: [] for category in CATEGORIES} for level in LEVELS}
    students = set()
    with (output / "student_sufficient_stats.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            uid = row["student_id"]
            if uid in students or memberships.get(uid) != row["outer_fold"]:
                raise ValueError(f"duplicate or misassigned student {uid}")
            students.add(uid)
            for level in LEVELS:
                for category in CATEGORIES:
                    item = row["levels"][level][category]
                    counts[level][category] += item["count"]
                    losses[level][category].append(item["squared_error_sum"])
    for level in LEVELS:
        for category in CATEGORIES:
            expected = stratified[level][category]
            if counts[level][category] != expected["count"] or abs(
                fsum(losses[level][category]) - expected["squared_error_sum"]) > 1e-8:
                raise ValueError(f"student sums differ for {level}/{category}")
    if len(students) != 11563 or counts["question"]["overall"] != 3557113:
        raise ValueError("student coverage differs")
    return {"verified": True, "students": len(students),
            "question_targets": counts["question"]["overall"],
            "kc_observations": counts["kc_from_question"]["overall"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(), ensure_ascii=False, indent=2))
        return
    result = run()
    print(json.dumps({"checks": result["checks"],
                      "question_overall": result["metrics"]["question"]["overall"],
                      "question_with_history": result["metrics"]["question"]["with_history"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
