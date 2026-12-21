"""封存测试口径的冷启动诊断：按窗口内同 KC 历史长度与预测分箱分层。

只读已有预测文件与原始窗口 CSV，不改变任何模型、协议或数据。
目的：把测试集指标退化的原因分解为 (a) 目标 KC 在窗口内几乎没有历史，
(b) 有历史时 C11 参数本身的校准偏差；并与 Fold 4 的累积状态口径对照。
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from experiments.evidence_study import C11, OUTPUT, TEST_WINDOW
from experiments.metrics import BinaryMetrics
from src.paths import PROJECT_ROOT


MODES = ("bkt", "per_kc", "whole_question")
LOG_KEYS = {
    "bkt": "bkt_kc_decisions",
    "logged_w1": "logged_w1_kc_decisions",
    "per_kc": "kc_decisions",
    "whole_question": "whole_question_kc_decisions",
}
BUCKETS = ((0, 0, "0"), (1, 1, "1"), (2, 2, "2"), (3, 5, "3-5"), (6, 10, "6-10"), (11, None, "11+"))
DECILES = ((0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 0.75), (0.75, 0.85), (0.85, 1.01))
FOLD4_LOG = OUTPUT / "fold4" / "decision_log.jsonl"
TEST_PREDICTIONS = OUTPUT / "test" / "test_predictions.jsonl"


def bucket_of(count: int) -> str:
    for low, high, name in BUCKETS:
        if count >= low and (high is None or count <= high):
            return name
    raise ValueError(count)


def decile_of(probability: float) -> str:
    for low, high in DECILES:
        if low <= probability < high:
            return f"[{low:.2f},{high:.2f})"
    return "out-of-range"


class Layers:
    """同一组分层指标，题目级与 KC 级分开累计。"""

    def __init__(self):
        self.question = defaultdict(BinaryMetrics)
        self.kc = defaultdict(BinaryMetrics)
        self.predicted_sum = defaultdict(float)
        self.count = defaultdict(int)

    def add(self, name: str, probabilities: tuple, correct: int) -> None:
        self.question[name].add(sum(probabilities) / len(probabilities), correct)
        for probability in probabilities:
            self.kc[name].add(probability, correct)
        self.predicted_sum[name] += sum(probabilities) / len(probabilities)
        self.count[name] += 1

    def summarize(self) -> dict:
        result = {}
        for name in self.question:
            question = self.question[name].summarize()
            kc = self.kc[name].summarize()
            positive_rate = question["positive"] / question["count"] if question["count"] else None
            result[name] = {
                "targets": question["count"],
                "share": None,
                "question": question,
                "kc": kc,
                "mean_predicted": self.predicted_sum[name] / self.count[name] if self.count[name] else None,
                "actual_positive_rate": positive_rate,
                "miscalibration_gap": (
                    self.predicted_sum[name] / self.count[name] - positive_rate
                    if self.count[name] and positive_rate is not None else None
                ),
                "constant_positive_rate_brier": (
                    positive_rate * (1 - positive_rate) if positive_rate is not None else None
                ),
            }
        total = sum(item["targets"] for item in result.values())
        for item in result.values():
            item["share"] = item["targets"] / total if total else None
        return result


def scan_test(max_rows: int | None = None) -> dict:
    """同步流式读取窗口 CSV 与既有预测文件；计数只复刻防泄漏排除规则。"""
    layers = {mode: Layers() for mode in MODES}
    calibration = Layers()
    cold_start_distribution = Counter()
    target_positions_by_row = Counter()
    windows = 0
    positions_total = 0
    history_total = 0
    excluded_total = 0
    all_cold_windows = 0
    cold_targets = 0
    warm_targets = 0

    with TEST_WINDOW.open("r", encoding="utf-8-sig", newline="") as source, \
            TEST_PREDICTIONS.open("r", encoding="utf-8") as predictions:
        reader = csv.DictReader(source)
        for row_idx, row in enumerate(reader):
            if max_rows is not None and row_idx >= max_rows:
                break
            windows += 1
            if windows % 20_000 == 0:
                print(f"冷启动诊断已处理 {windows:,} 个窗口", flush=True)
            fields = ("questions", "concepts", "responses", "timestamps", "selectmasks")
            seq = {field: row[field].split(",") for field in fields}
            if len({len(values) for values in seq.values()}) != 1:
                raise ValueError(f"数据行 {row_idx} 序列长度不一致")
            positions_total += len(seq["questions"])

            target_keys = set()
            for pos in range(len(seq["questions"])):
                if seq["selectmasks"][pos].strip() != "1" or seq["questions"][pos].strip() == "-1":
                    continue
                target_keys.add((
                    int(seq["questions"][pos]),
                    tuple(int(kc) for kc in seq["concepts"][pos].split("_")),
                    int(seq["timestamps"][pos]),
                ))
                target_positions_by_row[row_idx] += 1

            counts: dict[int, int] = defaultdict(int)
            row_had_history = False
            row_cold = False
            for pos in range(len(seq["questions"])):
                qid = int(seq["questions"][pos])
                mask = int(seq["selectmasks"][pos])
                if qid == -1:
                    continue
                kcs = tuple(int(kc) for kc in seq["concepts"][pos].split("_"))
                correct = int(seq["responses"][pos])
                if mask in (-1, 0):
                    history_total += 1
                    row_had_history = True
                    key = (qid, kcs, int(seq["timestamps"][pos]))
                    if key in target_keys:
                        excluded_total += 1
                        continue
                    for kc in kcs:
                        counts[kc] += 1
                    continue

                line = predictions.readline()
                if not line:
                    raise ValueError(f"预测文件在数据行 {row_idx} 位置 {pos} 提前结束")
                record = json.loads(line)
                if (record["source_row"], record["position"]) != (row_idx, pos):
                    raise ValueError(f"预测文件顺序不匹配：行 {row_idx} 位置 {pos}")
                if record["correct"] != correct or tuple(record["knowledge_point_ids"]) != kcs:
                    raise ValueError(f"预测文件内容与窗口 CSV 不一致：行 {row_idx} 位置 {pos}")

                histories = [counts.get(kc, 0) for kc in kcs]
                bucket = bucket_of(min(histories))
                for kc, history in zip(kcs, histories):
                    cold_start_distribution[bucket_of(history)] += 1
                    if history == 0:
                        cold_targets += 1
                    else:
                        warm_targets += 1
                if not row_had_history:
                    row_cold = True
                for mode in MODES:
                    layers[mode].add(bucket, tuple(record["kc_predictions"][mode]), correct)
                    for probability in record["kc_predictions"][mode]:
                        calibration.add(decile_of(probability), (probability,), correct)
            if row_cold and target_positions_by_row[row_idx]:
                all_cold_windows += 1
        leftover = predictions.readline()

    if leftover and max_rows is None:
        raise ValueError("预测文件中仍有未匹配的记录")

    report = {
        "source_window_file": str(TEST_WINDOW),
        "source_prediction_file": str(TEST_PREDICTIONS),
        "parameters": asdict(C11),
        "window_count": windows,
        "positions_total": positions_total,
        "history_positions": history_total,
        "excluded_same_target_history": excluded_total,
        "target_positions": positions_total - history_total,
        "windows_with_target_before_any_history": all_cold_windows,
        "target_kc_observations": cold_targets + warm_targets,
        "target_kc_observations_without_history": cold_targets,
        "target_kc_observations_with_history": warm_targets,
        "cold_start_share_kc": cold_targets / (cold_targets + warm_targets) if cold_targets + warm_targets else None,
        "history_length_distribution": dict(cold_start_distribution),
        "max_targets_in_one_window": max(target_positions_by_row.values()) if target_positions_by_row else 0,
        "by_history_length": {mode: layers[mode].summarize() for mode in MODES},
        "by_predicted_probability": calibration.summarize(),
        "reference_brier": {},
    }

    def floor(summary: dict) -> float | None:
        """只用分层正例率作常数预测的加权 Brier，即仅重校准可达到的水平。"""
        total = sum(item["targets"] for item in summary.values())
        if not total:
            return None
        return sum(
            item["constant_positive_rate_brier"] * item["targets"] for item in summary.values()
        ) / total

    reference = {"constant_half": 0.25}
    for mode in MODES:
        summary = report["by_history_length"][mode]
        positives = sum(item["question"]["positive"] for item in summary.values())
        count = sum(item["targets"] for item in summary.values())
        reference[f"constant_positive_rate_{mode}"] = positives / count if count else None
        reference[f"bucket_recalibrated_floor_{mode}"] = floor(summary)
    reference["decile_recalibrated_floor_bkt"] = floor(report["by_predicted_probability"])
    report["reference_brier"] = reference
    report["note"] = (
        "历史长度只计入同一窗口内、通过防泄漏排除后、位置在目标之前的同 KC 作答数；"
        "题目级分层取该题所有 KC 的最小历史长度。constant_positive_rate_brier 是"
        "该分层用实际正例率作常数预测的 Brier，代表仅重校准冷启动先验可达到的水平。"
    )
    return report


def scan_fold4(path: Path = FOLD4_LOG) -> dict:
    """Fold 4 累积状态口径的同一套分层。

    日志里只有逐 KC 方法的 applied_count；原 BKT 的 KC 决策没有该字段，
    因此按日志顺序为每个方法重建"本题之前已应用的同 KC 观察数"。
    回放按学生连续处理，学生切换时清空计数即可把内存限制在单学生范围内。
    """
    layers = {mode: Layers() for mode in MODES}
    overall = {mode: BinaryMetrics() for mode in MODES}
    counts = {mode: {} for mode in MODES}
    cold = Counter()
    targets = 0
    alias_targets = 0
    current = None

    def applied(counts_mode: dict, kc: int) -> int:
        return counts_mode.get(kc, 0)

    with path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid != current:
                for mode in MODES:
                    counts[mode].clear()
                current = uid
            if record["is_alias"]:
                # 边界别名位置不再次进入历史或状态，只是沿用首次出现时的缓存预测。
                if record.get("target_scored"):
                    alias_targets += 1
                continue

            kcs = record["knowledge_point_ids"]
            correct = record["correct"]
            if record.get("target_scored"):
                targets += 1
                if targets % 200_000 == 0:
                    print(f"Fold 4 分层已处理 {targets:,} 个目标", flush=True)
                histories = {
                    "bkt": [applied(counts["bkt"], kc) for kc in kcs],
                    "per_kc": [
                        applied(counts["per_kc"], item["kc"]) for item in record[LOG_KEYS["per_kc"]]
                    ],
                    "whole_question": [
                        applied(counts["whole_question"], item["kc"])
                        for item in record[LOG_KEYS["whole_question"]]
                    ],
                }
                for history in histories["bkt"]:
                    cold[bucket_of(history)] += 1
                for mode in MODES:
                    probabilities = tuple(item["predicted"] for item in record[LOG_KEYS[mode]])
                    bucket = bucket_of(min(histories[mode]))
                    layers[mode].add(bucket, probabilities, correct)
                    overall[mode].add(sum(probabilities) / len(probabilities), correct)

            for kc in kcs:
                counts["bkt"][kc] = applied(counts["bkt"], kc) + 1
            for mode in ("per_kc", "whole_question"):
                for item in record[LOG_KEYS[mode]]:
                    if item["w"]:
                        kc = item["kc"]
                        counts[mode][kc] = applied(counts[mode], kc) + 1

    return {
        "source_log": str(path),
        "target_positions": targets,
        "alias_targets_without_detail": alias_targets,
        "history_length_distribution": dict(cold),
        "by_history_length": {mode: layers[mode].summarize() for mode in MODES},
        "overall_recomputed": {mode: overall[mode].summarize() for mode in MODES},
        "note": (
            "历史长度为该 KC 在本题之前已完整应用的观察次数（w=0 不计入应用次数），"
            "按方法分别重建；分布用原 BKT 口径。overall_recomputed 用于与既有报告核对。"
        ),
    }


def figures(report: dict, output: Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    produced = []
    order = [name for _, _, name in BUCKETS]
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    for mode in MODES:
        table = report["test"]["by_history_length"][mode]
        xs = [index for index, name in enumerate(order) if name in table]
        ys = [table[name]["question"]["brier"] for name in order if name in table]
        axis.plot(xs, ys, marker="o", label=f"test {mode}")
    fold4 = report.get("fold4")
    if fold4:
        table = fold4["by_history_length"]["bkt"]
        xs = [index for index, name in enumerate(order) if name in table]
        ys = [table[name]["question"]["brier"] for name in order if name in table]
        axis.plot(xs, ys, marker="s", linestyle="--", label="fold4 bkt")
    axis.axhline(0.25, color="grey", linestyle=":", label="constant 0.5")
    axis.set_xticks(range(len(order)))
    axis.set_xticklabels(order)
    axis.set_xlabel("same-KC history observations before target (min over question KCs)")
    axis.set_ylabel("question-level Brier")
    axis.set_title("Cold start dominates the sealed-test Brier")
    axis.legend(fontsize=8)
    axis.grid(alpha=0.3)
    figure.tight_layout()
    path = output / "brier_by_history_length.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    produced.append(str(path))

    table = report["test"]["by_predicted_probability"]
    figure, axis = plt.subplots(figsize=(5.6, 5.0))
    xs = [table[name]["mean_predicted"] for name in table]
    ys = [table[name]["actual_positive_rate"] for name in table]
    sizes = [table[name]["share"] * 3000 for name in table]
    axis.plot([0, 1], [0, 1], color="grey", linestyle="--")
    axis.scatter(xs, ys, s=sizes, alpha=0.7)
    for name in table:
        axis.annotate(f"{table[name]['share'] * 100:.1f}%",
                      (table[name]["mean_predicted"], table[name]["actual_positive_rate"]),
                      fontsize=8, xytext=(4, -10), textcoords="offset points")
    axis.set_xlabel("mean predicted probability in bucket")
    axis.set_ylabel("observed correct rate")
    axis.set_title("Sealed test calibration (bkt per-KC predictions)")
    axis.grid(alpha=0.3)
    figure.tight_layout()
    path = output / "calibration_by_prediction_bucket.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    produced.append(str(path))
    return produced


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--skip-fold4", action="store_true")
    parser.add_argument("--reuse-test", type=Path,
                        help="复用已写入 report.json 的 test 部分，只补算 Fold 4 与图")
    parser.add_argument("--output", type=Path,
                        default=PROJECT_ROOT / "experiments" / "results" / "diagnostics" / "cold_start")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / "report.json"

    if args.reuse_test:
        report = json.loads(args.reuse_test.read_text(encoding="utf-8"))
        if "test" not in report:
            raise ValueError("复用的报告中没有 test 部分")
        report.pop("fold4", None)  # 显式复用只针对测试部分，Fold 4 始终重算
    else:
        report = {"test": scan_test(args.max_rows), "protocol": "sealed_test_cold_start_diagnostic"}
        # 先落盘测试部分，Fold 4 或绘图失败时不必重扫 76.7M 个位置。
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.skip_fold4 and "fold4" not in report:
        report["fold4"] = scan_fold4()
    report["figures"] = figures(report, args.output)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for mode in MODES:
        table = report["test"]["by_history_length"][mode]
        print(f"\n== {mode} (测试口径，按窗口内同 KC 历史长度) ==")
        for _, _, name in BUCKETS:
            if name not in table:
                continue
            item = table[name]
            print(f"  {name:>5}  目标 {item['targets']:>7,} ({item['share']*100:5.1f}%)  "
                  f"Brier {item['question']['brier']:.4f}  AUC {item['question']['auc'] or float('nan'):.4f}  "
                  f"ACC {item['question']['acc']:.4f}  预测均值 {item['mean_predicted']:.4f}  "
                  f"实际正确率 {item['actual_positive_rate']:.4f}")
    print("\n冷启动 KC 观察占比:", round(report["test"]["cold_start_share_kc"], 4))
    print("目标先于任何历史位置的窗口数:", report["test"]["windows_with_target_before_any_history"])
    print("参考 Brier:", json.dumps(report["test"]["reference_brier"], ensure_ascii=False))
    if "fold4" in report:
        print("\nFold 4 复核（应与既有 fold4/report.json 一致）：")
        for mode, item in report["fold4"]["overall_recomputed"].items():
            print(f"  {mode:>14}  Brier {item['brier']:.6f}  AUC {item['auc']:.6f}  "
                  f"ACC {item['acc']:.6f}  n={item['count']:,}")
    print("报告:", report_path)


if __name__ == "__main__":
    main()
