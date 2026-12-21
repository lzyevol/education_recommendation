"""25 名学生固定种子的 BKT/记忆回放实验；结果仅用于流程观察。"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from experiments.metrics import BinaryMetrics
from src.data.learner_memory import LearnerMemory
from src.data.xes_loader import iter_xes_events
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "results" / "pilot_25"
DEFAULT_SEED = 20261120

QUESTION_FIELDS = (
    "student_id", "question_id", "knowledge_point_ids", "predicted_probability",
    "actual_response", "mastery_before_mean", "mastery_after_mean", "memory_version",
    "fold", "selectmask", "source_file", "source_row", "window_index", "position",
    "event_id",
)
KC_FIELDS = (
    "student_id", "question_id", "knowledge_point_id", "predicted_probability",
    "actual_response", "mastery_before", "mastery_after", "memory_version",
    "fold", "selectmask", "is_repeat", "source_file", "source_row",
    "window_index", "position", "event_id", "evidence_id",
)


def _write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def choose_students(seed: int = DEFAULT_SEED, count: int = 25) -> tuple[list[int], dict[int, int]]:
    """从 Fold 0—3 的学生中随机抽样；两次扫描保证保留其全部窗口。"""
    folds = {}
    window_counts = Counter()
    # 第一遍只检查 CSV 的 uid/fold/窗口行，不拆解数百万个作答位置。
    with TRAIN_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            fold = int(row["fold"])
            if fold not in (0, 1, 2, 3):
                continue
            uid = int(row["uid"])
            previous = folds.setdefault(uid, fold)
            if previous != fold:
                raise ValueError("同一学生跨 Fold，需停止实验并审查数据")
            window_counts[uid] += 1
    eligible = sorted(window_counts)
    if len(eligible) < count:
        raise ValueError(f"符合条件的学生仅有 {len(eligible)} 名，少于 {count}")
    selected = sorted(random.Random(seed).sample(eligible, count))
    return selected, {uid: window_counts[uid] for uid in selected}


def _find_pattern_examples(kc_sequences: dict, limit: int = 5) -> dict:
    """按同一学生同一 KC 的观察顺序找连续对、连续错和交替片段。"""
    examples = {"correct_run": [], "wrong_run": [], "alternating": []}
    for (uid, kc_id), sequence in sorted(kc_sequences.items()):
        labels = [item["actual_response"] for item in sequence]
        for i in range(len(labels)):
            if i + 3 <= len(labels) and labels[i:i + 3] == [1, 1, 1] and len(examples["correct_run"]) < limit:
                examples["correct_run"].append({"student_id": uid, "knowledge_point_id": kc_id,
                                                "event_ids": [x["event_id"] for x in sequence[i:i + 3]]})
            if i + 3 <= len(labels) and labels[i:i + 3] == [0, 0, 0] and len(examples["wrong_run"]) < limit:
                examples["wrong_run"].append({"student_id": uid, "knowledge_point_id": kc_id,
                                              "event_ids": [x["event_id"] for x in sequence[i:i + 3]]})
            if i + 4 <= len(labels) and all(labels[j] != labels[j + 1] for j in range(i, i + 3)) and len(examples["alternating"]) < limit:
                examples["alternating"].append({"student_id": uid, "knowledge_point_id": kc_id,
                                                "event_ids": [x["event_id"] for x in sequence[i:i + 4]]})
    return examples


def _plot_trajectories(kc_sequences: dict, question_counts: Counter, output_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plot_dir = output_dir / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    for uid, _ in question_counts.most_common(5):
        relevant = [(kc, records) for (student, kc), records in kc_sequences.items()
                    if student == uid]
        relevant.sort(key=lambda item: (-len(item[1]), item[0]))
        if not relevant:
            continue
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for index, (kc_id, records) in enumerate(relevant[:3]):
            x = list(range(1, len(records) + 1))
            y = [record["mastery_after"] for record in records]
            ax.plot(x, y, linewidth=1, label=f"KC {kc_id}")
            right = [i for i, record in enumerate(records) if record["actual_response"] == 1]
            wrong = [i for i, record in enumerate(records) if record["actual_response"] == 0]
            ax.scatter([x[i] for i in right], [y[i] for i in right],
                       c="#2ca02c", s=16, marker="o", zorder=3,
                       label="Correct" if index == 0 else "_nolegend_")
            ax.scatter([x[i] for i in wrong], [y[i] for i in wrong],
                       c="#d62728", s=20, marker="x", zorder=3,
                       label="Wrong" if index == 0 else "_nolegend_")
        ax.set(xlabel="KC observation index", ylabel="Mastery probability",
               title=f"Student {uid}: BKT state trajectory", ylim=(0, 1))
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = plot_dir / f"student_{uid}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figures.append(str(path.relative_to(output_dir)))
    return figures


def run_pilot(output_dir: Path = DEFAULT_OUTPUT, seed: int = DEFAULT_SEED,
              count: int = 25, params: BKTParameters | None = None) -> dict:
    """完整回放被选学生的所有训练验证窗口，输出逐题与逐 KC 日志。"""
    params = params or BKTParameters()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selected, expected_windows = choose_students(seed, count)
    selected_set = set(selected)
    memories = {uid: LearnerMemory(student_id=uid) for uid in selected}
    last_location = {}
    windows = defaultdict(set)
    question_counts = Counter()
    kc_sequences = defaultdict(list)
    question_metrics = BinaryMetrics()
    kc_metrics = BinaryMetrics()

    question_path = output_dir / "question_log.csv"
    kc_path = output_dir / "kc_log.csv"
    with question_path.open("w", encoding="utf-8-sig", newline="") as question_file, \
         kc_path.open("w", encoding="utf-8-sig", newline="") as kc_file:
        question_writer = csv.DictWriter(question_file, fieldnames=QUESTION_FIELDS)
        kc_writer = csv.DictWriter(kc_file, fieldnames=KC_FIELDS)
        question_writer.writeheader()
        kc_writer.writeheader()

        for event in iter_xes_events(TRAIN_FILE, student_ids=selected_set):
            uid = event.student_id
            if uid not in selected_set:
                continue
            if event.fold not in (0, 1, 2, 3):
                raise ValueError("抽样学生出现非训练折记录")
            location = (event.source_row, event.position)
            if uid in last_location and location <= last_location[uid]:
                raise ValueError("学生窗口位置未按 CSV 顺序递增")
            last_location[uid] = location
            windows[uid].add(event.source_row)

            memory = memories[uid]
            before_version = memory.memory_version
            steps = memory.process_event(event, params)
            if memory.memory_version != before_version + 1:
                raise AssertionError("一道题应只增加一个记忆版本")
            predictions = [step.predicted_correct for step in steps]
            q_probability = sum(predictions) / len(predictions)
            question_writer.writerow({
                "student_id": uid,
                "question_id": event.question_id,
                "knowledge_point_ids": "_".join(map(str, event.knowledge_point_ids)),
                "predicted_probability": q_probability,
                "actual_response": event.correct,
                "mastery_before_mean": sum(step.prior_mastery for step in steps) / len(steps),
                "mastery_after_mean": sum(step.state.mastery_probability for step in steps) / len(steps),
                "memory_version": memory.memory_version,
                "fold": event.fold,
                "selectmask": event.selectmask,
                "source_file": event.source_file,
                "source_row": event.source_row,
                "window_index": event.window_index,
                "position": event.position,
                "event_id": event.event_id,
            })
            question_counts[uid] += 1
            if event.selectmask == 1:
                question_metrics.add(q_probability, event.correct)

            for step in steps:
                observation = step.observation
                record = {
                    "student_id": uid,
                    "question_id": event.question_id,
                    "knowledge_point_id": observation.knowledge_point_id,
                    "predicted_probability": step.predicted_correct,
                    "actual_response": event.correct,
                    "mastery_before": step.prior_mastery,
                    "mastery_after": step.state.mastery_probability,
                    "memory_version": memory.memory_version,
                    "fold": event.fold,
                    "selectmask": event.selectmask,
                    "is_repeat": observation.is_repeat,
                    "source_file": event.source_file,
                    "source_row": event.source_row,
                    "window_index": event.window_index,
                    "position": event.position,
                    "event_id": event.event_id,
                    "evidence_id": observation.evidence_id,
                }
                kc_writer.writerow(record)
                kc_sequences[(uid, observation.knowledge_point_id)].append(record)
                if event.selectmask == 1:
                    kc_metrics.add(step.predicted_correct, event.correct)

    actual_windows = {uid: len(windows[uid]) for uid in selected}
    if actual_windows != expected_windows:
        raise AssertionError("所选学生的窗口未全部进入实验")
    patterns = _find_pattern_examples(kc_sequences)
    figures = _plot_trajectories(kc_sequences, question_counts, output_dir)
    report = {
        "status": "exploratory_only",
        "source_file": str(TRAIN_FILE),
        "selected_folds": [0, 1, 2, 3],
        "random_seed": seed,
        "student_ids": selected,
        "student_count": len(selected),
        "windows_per_student": actual_windows,
        "question_events_per_student": dict(question_counts),
        "parameters": asdict(params),
        "question_aggregation": "equal_weight_mean_of_pre_answer_kc_probabilities; heuristic",
        "acc_threshold": 0.5,
        "question_metrics": question_metrics.summarize(),
        "kc_from_question_metrics": kc_metrics.summarize(),
        "kc_metric_source": "由 Question Level 作答展开的 KC 观察，不是原生 KC CSV 指标",
        "pattern_examples": patterns,
        "figures": figures,
        "question_log": str(question_path),
        "kc_log": str(kc_path),
        "note": "仅验证流程和观察状态变化，不作为最终性能结论。",
    }
    _write_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--baseline-report", type=Path,
                        help="可选：使用已完成的 Baseline 报告中选定的参数")
    args = parser.parse_args()
    params = BKTParameters()
    if args.baseline_report:
        baseline = json.loads(args.baseline_report.read_text(encoding="utf-8"))
        if baseline.get("status") != "full":
            raise ValueError("仅接受完整 Baseline 报告提供的参数")
        params = BKTParameters(**baseline["selected_parameters"])
    report = run_pilot(args.output_dir, args.seed, args.count, params)
    print("学生:", report["student_ids"])
    print("题目级:", report["question_metrics"])
    print("Question 衍生 KC 级:", report["kc_from_question_metrics"])
    print("结果目录:", args.output_dir)


if __name__ == "__main__":
    main()
