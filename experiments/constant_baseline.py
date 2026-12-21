"""Out-of-fold question and derived-KC training-only constant baselines."""

import argparse
import hashlib
import json
from pathlib import Path

from experiments.reset_protocol import load_windows
from experiments.student_splits import OUTPUT as SPLITS_FILE
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/baselines/constant"


def run(output: Path = OUTPUT) -> dict:
    split_bytes = SPLITS_FILE.read_bytes()
    splits = json.loads(split_bytes)
    membership = {}
    for fold in splits["outer_folds"]:
        for uid in fold["eval_student_ids"]:
            if uid in membership:
                raise ValueError(f"student {uid} appears in multiple outer evaluation folds")
            membership[uid] = fold["fold"]
        if set(fold["train_student_ids"]) & set(fold["eval_student_ids"]):
            raise ValueError(f"outer fold {fold['fold']} overlaps")
    if len(membership) != splits["student_count"]:
        raise ValueError("outer folds do not cover all students")

    # A student's labels enter only the training accumulators of the other four
    # outer folds. They never enter the accumulator of their own evaluation fold.
    totals = [{"question_n": 0, "question_correct": 0, "kc_n": 0, "kc_correct": 0}
              for _ in range(5)]
    for window in load_windows(TRAIN_FILE, folds={0, 1, 2, 3}):
        eval_fold = membership[window.student_id]
        for event in window.events:
            if event.selectmask != 1:
                continue
            kc_count = len(event.knowledge_point_ids)
            for fold, values in enumerate(totals):
                if fold == eval_fold:
                    continue
                values["question_n"] += 1
                values["question_correct"] += event.correct
                values["kc_n"] += kc_count
                values["kc_correct"] += kc_count * event.correct
    rates = []
    for fold, values in enumerate(totals):
        if not values["question_n"] or not values["kc_n"]:
            raise ValueError(f"empty training targets in outer fold {fold}")
        rates.append({"question": values["question_correct"] / values["question_n"],
                      "kc_from_question": values["kc_correct"] / values["kc_n"]})

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prediction_path = output / "predictions.jsonl"
    temporary = prediction_path.with_suffix(".jsonl.tmp")
    evaluation = [{"question_n": 0, "question_brier_sum": 0.0,
                   "kc_n": 0, "kc_brier_sum": 0.0} for _ in range(5)]
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            for window in load_windows(TRAIN_FILE, folds={0, 1, 2, 3}):
                fold = membership[window.student_id]
                q_rate = rates[fold]["question"]
                kc_rate = rates[fold]["kc_from_question"]
                score = evaluation[fold]
                for event in window.events:
                    if event.selectmask != 1:
                        continue
                    kc_count = len(event.knowledge_point_ids)
                    score["question_n"] += 1
                    score["question_brier_sum"] += (q_rate - event.correct) ** 2
                    score["kc_n"] += kc_count
                    score["kc_brier_sum"] += kc_count * (kc_rate - event.correct) ** 2
                    destination.write(json.dumps({
                        "event_id": event.event_id, "student_id": event.student_id,
                        "outer_fold": fold, "source_fold": event.fold,
                        "source_row": event.source_row, "position": event.position,
                        "question_id": event.question_id,
                        "knowledge_point_ids": event.knowledge_point_ids,
                        "correct": event.correct,
                        "predictions": {"question": q_rate, "kc_from_question": kc_rate},
                        "kc_predictions": [kc_rate] * kc_count,
                    }, ensure_ascii=False) + "\n")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(prediction_path)
    fold_reports = []
    for fold, (train, score) in enumerate(zip(totals, evaluation)):
        fold_reports.append({
            "outer_fold": fold,
            "train_student_count": len(splits["outer_folds"][fold]["train_student_ids"]),
            "eval_student_count": len(splits["outer_folds"][fold]["eval_student_ids"]),
            "train_targets": train, "train_rates": rates[fold],
            "eval_question_targets": score["question_n"],
            "eval_kc_observations": score["kc_n"],
            "eval_question_brier": score["question_brier_sum"] / score["question_n"],
            "eval_kc_brier": score["kc_brier_sum"] / score["kc_n"],
        })
    q_n = sum(s["question_n"] for s in evaluation)
    kc_n = sum(s["kc_n"] for s in evaluation)
    report = {
        "protocol": "window_level_sealed", "source_folds": [0, 1, 2, 3],
        "source_file": str(TRAIN_FILE), "split_file": str(SPLITS_FILE),
        "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "training_rule": "only selectmask=1 labels of outer-training students; question once, KC once per mapped KC",
        "prediction_rule": "one out-of-fold constant per target, separately for question and derived KC",
        "folds": fold_reports, "overall": {
            "question_targets": q_n, "kc_observations": kc_n,
            "question_brier": sum(s["question_brier_sum"] for s in evaluation) / q_n,
            "kc_brier": sum(s["kc_brier_sum"] for s in evaluation) / kc_n,
        }, "prediction_file": str(prediction_path),
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 训练学生常数基线", "", "Fold 0—3 的学生外层 5 折；每折只用训练学生的目标标签估计常数。",
             "题目级每题计一次，题目衍生 KC 级每个 KC 计一次。外层评价学生的标签不进入该折常数。", "",
             "| 外层折 | 训练学生 | 评价学生 | 题目常数 | KC 常数 | 评价题目数 | 题目 Brier | KC Brier |",
             "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in fold_reports:
        lines.append(f"| {row['outer_fold']} | {row['train_student_count']} | {row['eval_student_count']} | "
                     f"{row['train_rates']['question']:.6f} | {row['train_rates']['kc_from_question']:.6f} | "
                     f"{row['eval_question_targets']} | {row['eval_question_brier']:.6f} | {row['eval_kc_brier']:.6f} |")
    lines += ["", f"整体题目级 Brier：{report['overall']['question_brier']:.6f}；"
              f"题目衍生 KC 级 Brier：{report['overall']['kc_brier']:.6f}。", "",
              f"划分文件 SHA-256：`{report['split_sha256']}`。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def verify(output: Path = OUTPUT) -> dict:
    """Audit every written prediction against the persisted split and rates."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    split_bytes = SPLITS_FILE.read_bytes()
    if report["split_sha256"] != hashlib.sha256(split_bytes).hexdigest():
        raise ValueError("split hash changed")
    splits = json.loads(split_bytes)
    membership = {}
    for fold in splits["outer_folds"]:
        training = set(fold["train_student_ids"])
        evaluation = set(fold["eval_student_ids"])
        if training & evaluation:
            raise ValueError(f"overlap in outer fold {fold['fold']}")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"duplicate outer evaluation student {uid}")
            membership[uid] = fold["fold"]
    counts = [0] * 5
    kc_counts = [0] * 5
    with (output / "predictions.jsonl").open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            row = json.loads(line)
            fold = row["outer_fold"]
            if membership.get(row["student_id"]) != fold:
                raise ValueError(f"prediction {index} has wrong outer fold")
            rates = report["folds"][fold]["train_rates"]
            if row["predictions"] != rates:
                raise ValueError(f"prediction {index} differs from training constants")
            if row["kc_predictions"] != [rates["kc_from_question"]] * len(row["knowledge_point_ids"]):
                raise ValueError(f"prediction {index} has wrong KC values")
            counts[fold] += 1
            kc_counts[fold] += len(row["knowledge_point_ids"])
    for fold, row in enumerate(report["folds"]):
        if counts[fold] != row["eval_question_targets"] or kc_counts[fold] != row["eval_kc_observations"]:
            raise ValueError(f"prediction counts differ in outer fold {fold}")
    return {"verified": True, "question_targets": sum(counts),
            "kc_observations": sum(kc_counts), "split_sha256": report["split_sha256"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify(args.output) if args.verify else run(args.output)["overall"]
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
