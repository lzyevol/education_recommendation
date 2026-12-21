"""WO-06a: fixed C11 on the capped replay, aligned to WO-05b strata."""

import argparse
import json
from math import fsum
from pathlib import Path

import numpy as np

from experiments.constant_baseline import OUTPUT as CONSTANT_OUTPUT
from experiments.constant_strata import LAYERS, LEVELS, history_bucket
from experiments.evidence_study import C11
from experiments.metrics import BinaryMetrics
from experiments.reset_protocol import score_sequence, stream_interactions
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/baselines/c11"
CATEGORIES = ("overall", "main", "with_history", *LAYERS)
SEED = 20261128
BOOTSTRAP_REPLICATES = 10_000


def _student_bins() -> dict:
    return {level: {category: [0, 0, 0.0] for category in CATEGORIES}
            for level in LEVELS}


def _metrics() -> dict:
    return {level: {category: BinaryMetrics() for category in CATEGORIES}
            for level in LEVELS}


def _add(student: dict, metrics: dict, level: str, category: str,
         probability: float, label: int) -> None:
    cell = student[level][category]
    cell[0] += 1
    cell[1] += label
    cell[2] += (probability - label) ** 2
    metrics[level][category].add(probability, label)


def _record(uid: int, fold: int, bins: dict) -> dict:
    return {"student_id": uid, "outer_fold": fold,
            "levels": {level: {category: {
                "count": cell[0], "positive": cell[1],
                "squared_error_sum": cell[2],
            } for category, cell in bins[level].items()} for level in LEVELS}}


def _constant_cell(record: dict, level: str, category: str) -> tuple[int, float]:
    layers = ("2", "3-5", "6+") if category == "main" else (category,)
    cells = [record["levels"][level][part] for part in layers]
    return sum(cell["count"] for cell in cells), fsum(
        cell["squared_error_sum"] for cell in cells)


def bootstrap_intervals(c11_path: Path, constant_path: Path,
                        *, repeats: int = BOOTSTRAP_REPLICATES,
                        seed: int = SEED,
                        expected_students: int = 11563,
                        categories: tuple[str, ...] = ("overall", "main", "0")) -> dict:
    """Paired student-cluster Brier intervals for primary reporting layers."""
    baseline = {}
    with constant_path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid in baseline:
                raise ValueError(f"duplicate baseline student {uid}")
            baseline[uid] = record
    n_by_layer = {layer: [] for layer in categories}
    c11_loss = {layer: [] for layer in categories}
    constant_loss = {layer: [] for layer in categories}
    seen = set()
    with c11_path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid in seen or uid not in baseline:
                raise ValueError(f"C11 student {uid} missing or repeated")
            seen.add(uid)
            other = baseline[uid]
            if record["outer_fold"] != other["outer_fold"]:
                raise ValueError(f"outer fold differs for student {uid}")
            for layer in categories:
                c11 = record["levels"]["question"][layer]
                n, loss = _constant_cell(other, "question", layer)
                if c11["count"] != n:
                    raise ValueError(f"target set differs for student {uid}/{layer}")
                n_by_layer[layer].append(n)
                c11_loss[layer].append(c11["squared_error_sum"])
                constant_loss[layer].append(loss)
    if len(seen) != len(baseline) or len(seen) != expected_students:
        raise ValueError("student coverage differs")
    vectors = {layer: (np.asarray(n_by_layer[layer], dtype=np.int64),
                       np.asarray(c11_loss[layer], dtype=np.float64),
                       np.asarray(constant_loss[layer], dtype=np.float64))
               for layer in categories}
    rng = np.random.default_rng(seed)
    draws = {layer: {"c11_brier": np.empty(repeats), "delta_vs_constant": np.empty(repeats)}
             for layer in categories}
    size = len(seen)
    for start in range(0, repeats, 64):
        width = min(64, repeats - start)
        indices = rng.integers(0, size, size=(width, size))
        for layer, (counts, model_loss, base_loss) in vectors.items():
            denominators = counts[indices].sum(axis=1)
            model = model_loss[indices].sum(axis=1) / denominators
            base = base_loss[indices].sum(axis=1) / denominators
            draws[layer]["c11_brier"][start:start + width] = model
            draws[layer]["delta_vs_constant"][start:start + width] = base - model
    return {layer: {key + "_95": [float(x) for x in np.quantile(values, [0.025, 0.975])]
                    for key, values in results.items()}
            for layer, results in draws.items()}


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    constant = json.loads((CONSTANT_OUTPUT / "report.json").read_text(encoding="utf-8"))
    constant_metrics = constant["stratification"]["metrics"]
    fold_by_student = {uid: fold["fold"]
                       for fold in json.loads(Path(constant["split_file"]).read_text(
                           encoding="utf-8"))["outer_folds"]
                       for uid in fold["eval_student_ids"]}
    metrics = _metrics()
    loss_parts = {level: {category: [] for category in CATEGORIES} for level in LEVELS}
    student_path = output / "student_sufficient_stats.jsonl"
    temporary = student_path.with_suffix(".jsonl.tmp")
    uid = None
    fold = None
    bins = None
    student_count = 0
    student_target_sum = 0
    cold_single = {"count": 0, "positive": 0, "max_probability_difference": 0.0}
    cold_constant = C11.initial_mastery * (1 - C11.slip) + (1 - C11.initial_mastery) * C11.guess
    try:
        with temporary.open("w", encoding="utf-8") as destination:
            for score in score_sequence(stream_interactions(TRAIN_FILE, test_windows=False),
                                        C11, history_mode="capped"):
                if score["student_id"] != uid:
                    if bins is not None:
                        record = _record(uid, fold, bins)
                        destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                        student_count += 1
                        student_target_sum += record["levels"]["question"]["overall"]["count"]
                        for level in LEVELS:
                            for category in CATEGORIES:
                                loss_parts[level][category].append(
                                    record["levels"][level][category]["squared_error_sum"])
                    uid = score["student_id"]
                    fold = fold_by_student[uid]
                    bins = _student_bins()
                label = score["correct"]
                question_categories = ["overall", history_bucket(score["min_history"])]
                if score["sequence_position"] >= 200:
                    question_categories.append("with_history")
                if score["min_history"] >= 2:
                    question_categories.append("main")
                for category in question_categories:
                    _add(bins, metrics, "question", category, score["prediction"], label)
                for probability, count in zip(score["kc_predictions"], score["kc_history_counts"]):
                    kc_categories = ["overall", history_bucket(count)]
                    if score["sequence_position"] >= 200:
                        kc_categories.append("with_history")
                    if count >= 2:
                        kc_categories.append("main")
                    for category in kc_categories:
                        _add(bins, metrics, "kc_from_question", category, probability, label)
                if len(score["knowledge_point_ids"]) == 1 and score["min_history"] == 0:
                    cold_single["count"] += 1
                    cold_single["positive"] += label
                    cold_single["max_probability_difference"] = max(
                        cold_single["max_probability_difference"],
                        abs(score["prediction"] - cold_constant))
            if bins is not None:
                record = _record(uid, fold, bins)
                destination.write(json.dumps(record, ensure_ascii=False) + "\n")
                student_count += 1
                student_target_sum += record["levels"]["question"]["overall"]["count"]
                for level in LEVELS:
                    for category in CATEGORIES:
                        loss_parts[level][category].append(
                            record["levels"][level][category]["squared_error_sum"])
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    summaries = {}
    for level in LEVELS:
        summaries[level] = {}
        for category in CATEGORIES:
            result = metrics[level][category].summarize()
            loss = fsum(loss_parts[level][category])
            result["squared_error_sum"] = loss
            result["brier"] = loss / result["count"] if result["count"] else None
            summaries[level][category] = result
    checks = {"student_count": student_count, "student_target_sum": student_target_sum,
              "layer_count_matches": {}, "weighted_brier_difference": {}}
    for level in LEVELS:
        expected = constant_metrics[level]
        for category in ("overall", "with_history", *LAYERS):
            if summaries[level][category]["count"] != expected[category]["count"]:
                raise ValueError(f"C11 and constant counts differ for {level}/{category}")
        checks["layer_count_matches"][level] = True
        overall = summaries[level]["overall"]
        weighted = fsum(summaries[level][layer]["squared_error_sum"] for layer in LAYERS) / overall["count"]
        difference = abs(weighted - overall["brier"])
        checks["weighted_brier_difference"][level] = difference
        if difference > 1e-12:
            raise ValueError(f"weighted Brier differs for {level}")
    if student_count != 11563 or student_target_sum != 3557113:
        raise ValueError("C11 student target count differs")
    if summaries["question"]["main"]["count"] != 510506:
        raise ValueError("main-layer target count differs")
    if cold_single["max_probability_difference"] > 1e-12:
        raise ValueError("single-KC cold prediction is not constant")
    q = cold_single["positive"] / cold_single["count"]
    cold_single["observed_correct_rate"] = q
    cold_single["constant"] = cold_constant
    cold_single["brier"] = (
        cold_single["positive"] * (1 - cold_constant) ** 2 +
        (cold_single["count"] - cold_single["positive"]) * cold_constant ** 2
    ) / cold_single["count"]
    cold_single["brier_identity"] = q * (1 - q) + (cold_constant - q) ** 2
    cold_single["identity_difference"] = abs(cold_single["brier"] - cold_single["brier_identity"])
    if cold_single["identity_difference"] > 1e-12:
        raise ValueError("single-KC cold Brier identity differs")
    overall_brier = summaries["question"]["overall"]["brier"]
    if not 0.20 <= overall_brier <= 0.30:
        raise ValueError(f"C11 overall Brier outside preregistered sanity range: {overall_brier}")

    temporary.replace(student_path)
    intervals = bootstrap_intervals(
        student_path, CONSTANT_OUTPUT / "student_sufficient_stats.jsonl")
    comparisons = {}
    for category in CATEGORIES:
        base_parts = ("2", "3-5", "6+") if category == "main" else (category,)
        base_count = sum(constant_metrics["question"][part]["count"] for part in base_parts)
        base_loss = fsum(constant_metrics["question"][part]["squared_error_sum"] for part in base_parts)
        base_brier = base_loss / base_count
        comparisons[category] = {"constant_brier": base_brier,
                                 "c11_brier": summaries["question"][category]["brier"],
                                 "delta_brier_constant_minus_c11": (
                                     base_brier - summaries["question"][category]["brier"])}
    report = {
        "task": "WO-06a", "protocol": "sliding_200_capped",
        "parameters": {"initial_mastery": C11.initial_mastery,
                       "transition": C11.transition, "guess": C11.guess, "slip": C11.slip},
        "source_file": str(TRAIN_FILE), "constant_report": str(CONSTANT_OUTPUT / "report.json"),
        "categories": list(CATEGORIES), "main_definition": "minimum available same-KC history >= 2",
        "with_history_definition": "sequence position >= 200",
        "metrics": summaries, "question_comparisons": comparisons,
        "student_statistics_file": str(student_path),
        "bootstrap": {"unit": "student", "replicates": BOOTSTRAP_REPLICATES,
                      "seed": SEED, "question_intervals": intervals},
        "single_kc_zero_history": cold_single,
        "checks": checks,
    }
    report_path = output / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# WO-06a：C11 同口径分层", "",
             "固定 C11（L0=0.30、T=0.05、G=0.20、S=0.05），使用 `capped` 回放。"
             "主层为题目所有 KC 可用历史最小值 ≥2；有历史层为序列位置 ≥200。", "",
             "| 粒度 | 层 | 目标数 | Brier | AUC |", "| --- | --- | ---: | ---: | ---: |"]
    for level in LEVELS:
        for category in CATEGORIES:
            row = summaries[level][category]
            auc = "—" if row["auc"] is None else f"{row['auc']:.6f}"
            lines.append(f"| {level} | {category} | {row['count']:,} | {row['brier']:.6f} | {auc} |")
    lines += ["", "| 题目级层 | C11 Brier 95% 区间 | 常数−C11 ΔB | ΔB 95% 区间 |",
              "| --- | --- | ---: | --- |"]
    for category in ("overall", "main", "0"):
        ci = intervals[category]
        delta = comparisons[category]["delta_brier_constant_minus_c11"]
        lines.append(f"| {category} | [{ci['c11_brier_95'][0]:.6f}, {ci['c11_brier_95'][1]:.6f}] | "
                     f"{delta:.6f} | [{ci['delta_vs_constant_95'][0]:.6f}, "
                     f"{ci['delta_vs_constant_95'][1]:.6f}] |")
    lines += ["", f"单 KC 且无同 KC 历史：{cold_single['count']:,} 目标，"
              f"常数误差 {cold_single['max_probability_difference']:.3g}，"
              f"Brier={cold_single['brier']:.6f}，"
              f"与 q(1−q)+(c−q)² 的差 {cold_single['identity_difference']:.3g}。",
              "整层历史 0 包含部分 KC 已有历史的多 KC 题，因此整层题目预测不一定为常数。", "",
              f"学生 {student_count:,} 名，题目目标数合计 {student_target_sum:,}；"
              f"题目级五层加权 Brier 与整体之差 "
              f"{checks['weighted_brier_difference']['question']:.3g}。", "",
              "以上 C11 与常数的差值是同口径描述；尚未进行 WO-06 refit 或规则判定。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    report = run(args.output)
    print(json.dumps({"question": {category: report["metrics"]["question"][category]
                                   for category in ("overall", "main", "0")},
                      "checks": report["checks"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
