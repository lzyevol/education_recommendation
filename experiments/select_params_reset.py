"""WO-06: nested, student-disjoint constrained BKT refit on frozen replay modes."""

import csv
import hashlib
import json
import random
from itertools import groupby
from math import fsum, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.c11_baseline import (
    CATEGORIES, _add, _metrics, _record, _student_bins, bootstrap_intervals,
)
from experiments.constant_baseline import OUTPUT as CONSTANT_OUTPUT
from experiments.constant_strata import LAYERS, LEVELS, history_bucket
from experiments.reset_protocol import score_sequence, stream_interactions
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/bkt_refit"
FULL_OUTPUT = PROJECT_ROOT / "experiments/results/bkt_refit_full"
S_GRID = tuple(round(0.05 + 0.025 * i, 3) for i in range(11))
SAMPLE_SIZE = 600
SEED = 20261128
G = 0.20
T = 0.05
L0_BOUNDS = (0.50, 0.95)


def anchored_l0(correct_rate: float, slip: float) -> tuple[float, float]:
    """Return clipped analytic anchor and its unclipped value."""
    raw = (correct_rate - G) / (1 - slip - G)
    return min(max(raw, L0_BOUNDS[0]), L0_BOUNDS[1]), raw


def _sample_score(events: list, params: BKTParameters, *,
                  history_mode: str = "capped") -> tuple[int, float, float, dict]:
    """Pooled target Brier and student-cluster SE, with no fitted labels here."""
    n = 0
    loss = 0.0
    by_student = {}
    for row in score_sequence(events, params, history_mode=history_mode):
        error = (row["prediction"] - row["correct"]) ** 2
        n += 1
        loss += error
        uid = row["student_id"]
        cell = by_student.setdefault(uid, [0, 0.0])
        cell[0] += 1
        cell[1] += error
    mean = loss / n
    # Cluster sandwich SE of a target-weighted mean, conditional on this sample.
    se = sqrt(sum((student_loss - mean * count) ** 2
                  for count, student_loss in by_student.values())) / n
    return n, loss, se, by_student


def _training_rate(student_counts: dict, ids: list[int]) -> float:
    n = sum(student_counts[uid][0] for uid in ids)
    positive = sum(student_counts[uid][1] for uid in ids)
    if not n:
        raise ValueError("empty inner or outer training targets")
    return positive / n


def _nested_selection(splits: dict, student_counts: dict, *,
                      history_mode: str = "capped") -> tuple[list[dict], list[dict], list[dict]]:
    parameters = []
    selection_curve = []
    profile_curve = []
    for outer in splits["outer_folds"]:
        outer_id = outer["fold"]
        samples = []
        pooled = {slip: [0, 0.0] for slip in S_GRID}
        inner_selected = []
        for inner in outer["inner_folds"]:
            inner_id = inner["fold"]
            evaluation_ids = inner["eval_student_ids"]
            rng = random.Random(SEED + 100 * outer_id + inner_id)
            selected = sorted(rng.sample(evaluation_ids, SAMPLE_SIZE))
            events = list(stream_interactions(TRAIN_FILE, test_windows=False,
                                              student_ids=set(selected)))
            if len({event.student_id for event in events}) != SAMPLE_SIZE:
                raise ValueError(f"outer {outer_id} inner {inner_id}: incomplete sample")
            training = set(inner["train_student_ids"])
            outer_evaluation = set(outer["eval_student_ids"])
            if training & set(selected) or training & outer_evaluation or set(selected) & outer_evaluation:
                raise ValueError("nested training/evaluation student overlap")
            rate = _training_rate(student_counts, inner["train_student_ids"])
            fold_results = []
            for slip in S_GRID:
                l0, raw = anchored_l0(rate, slip)
                count, loss, _, _ = _sample_score(
                    events, BKTParameters(l0, T, G, slip), history_mode=history_mode)
                pooled[slip][0] += count
                pooled[slip][1] += loss
                fold_results.append({"slip": slip, "l0": l0, "l0_unclipped": raw,
                                     "brier": loss / count, "targets": count})
            best_inner = min(fold_results, key=lambda item: (item["brier"], item["slip"]))
            inner_selected.append({"inner_fold": inner_id,
                                   "train_student_count": len(training),
                                   "sample_student_ids": selected,
                                   "sample_targets": len(events),
                                   "train_correct_rate": rate,
                                   "selected_slip": best_inner["slip"],
                                   "selected_l0": best_inner["l0"]})
            samples.append(events)
        candidates = []
        for slip in S_GRID:
            count, loss = pooled[slip]
            item = {"outer_fold": outer_id, "slip": slip,
                    "inner_pooled_targets": count, "inner_pooled_brier": loss / count}
            candidates.append(item)
            selection_curve.append(item)
        selected_slip = min(candidates, key=lambda item: (
            item["inner_pooled_brier"], item["slip"]))["slip"]
        outer_rate = _training_rate(student_counts, outer["train_student_ids"])
        selected_l0, raw_l0 = anchored_l0(outer_rate, selected_slip)
        # A separate fixed-L0 scan gives a true profile Brier on inner samples.
        profile = []
        for slip in S_GRID:
            total_n = 0
            total_loss = 0.0
            student_cells = []
            for events in samples:
                count, loss, _, by_student = _sample_score(
                    events, BKTParameters(selected_l0, T, G, slip),
                    history_mode=history_mode)
                total_n += count
                total_loss += loss
                student_cells.extend(by_student.values())
            pooled_mean = total_loss / total_n
            variance_numerator = sum((student_loss - pooled_mean * count) ** 2
                                     for count, student_loss in student_cells)
            profile.append({"outer_fold": outer_id, "slip": slip,
                            "fixed_l0": selected_l0, "targets": total_n,
                            "brier": pooled_mean,
                            "student_cluster_se": sqrt(variance_numerator) / total_n})
        profile_curve.extend(profile)
        # The profile is descriptive; selection above remains the pooled inner Brier minimum.
        profile_best = min(profile, key=lambda item: item["brier"])
        profile_min = profile_best["brier"]
        profile_near = [item["slip"] for item in profile
                        if item["brier"] - profile_min <= profile_best["student_cluster_se"]]
        parameters.append({"outer_fold": outer_id,
                           "train_student_count": len(outer["train_student_ids"]),
                           "eval_student_count": len(outer["eval_student_ids"]),
                           "outer_train_correct_rate": outer_rate,
                           "selected_l0": selected_l0,
                           "selected_l0_unclipped": raw_l0,
                           "selected_slip": selected_slip,
                           "inner_folds": inner_selected,
                           "profile_brier_min": profile_min,
                           "profile_min_student_cluster_se": profile_best["student_cluster_se"],
                           "profile_slips_within_one_se": profile_near})
        print(f"WO-06 inner selection outer {outer_id}: L0={selected_l0:.4f}, S={selected_slip:.3f}", flush=True)
    return parameters, selection_curve, profile_curve


def _outer_replay(parameters: list[dict], membership: dict[int, int],
                  student_path: Path, *, history_mode: str = "capped") -> tuple[dict, dict]:
    metrics = _metrics()
    losses = {level: {category: [] for category in CATEGORIES} for level in LEVELS}
    seen = set()
    target_total = 0
    student_count = 0
    with student_path.open("w", encoding="utf-8") as destination:
        interactions = stream_interactions(TRAIN_FILE, test_windows=False)
        for uid, group in groupby(interactions, key=lambda event: event.student_id):
            if uid in seen:
                raise ValueError(f"non-contiguous duplicate student {uid}")
            seen.add(uid)
            fold = membership[uid]
            selected = parameters[fold]
            params = BKTParameters(selected["selected_l0"], T, G, selected["selected_slip"])
            bins = _student_bins()
            for score in score_sequence(group, params, history_mode=history_mode):
                label = score["correct"]
                q_categories = ["overall", history_bucket(score["min_history"])]
                if score["sequence_position"] >= 200:
                    q_categories.append("with_history")
                if score["min_history"] >= 2:
                    q_categories.append("main")
                for category in q_categories:
                    _add(bins, metrics, "question", category, score["prediction"], label)
                for probability, count in zip(score["kc_predictions"], score["kc_history_counts"]):
                    categories = ["overall", history_bucket(count)]
                    if score["sequence_position"] >= 200:
                        categories.append("with_history")
                    if count >= 2:
                        categories.append("main")
                    for category in categories:
                        _add(bins, metrics, "kc_from_question", category, probability, label)
            record = _record(uid, fold, bins)
            destination.write(json.dumps(record, ensure_ascii=False) + "\n")
            student_count += 1
            target_total += record["levels"]["question"]["overall"]["count"]
            for level in LEVELS:
                for category in CATEGORIES:
                    losses[level][category].append(
                        record["levels"][level][category]["squared_error_sum"])
    summaries = {}
    for level in LEVELS:
        summaries[level] = {}
        for category in CATEGORIES:
            result = metrics[level][category].summarize()
            loss = fsum(losses[level][category])
            result["squared_error_sum"] = loss
            result["brier"] = loss / result["count"] if result["count"] else None
            summaries[level][category] = result
    return summaries, {"students": student_count, "question_targets": target_total,
                       "unique_student_ids": len(seen)}


def _plot_profile(curve: list[dict], parameters: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for outer in range(5):
        rows = [row for row in curve if row["outer_fold"] == outer]
        ax.plot([row["slip"] for row in rows], [row["brier"] for row in rows],
                marker="o", markersize=2.5, label=f"Outer {outer}")
        selected = parameters[outer]["selected_slip"]
        selected_row = next(row for row in rows if row["slip"] == selected)
        ax.scatter([selected], [selected_row["brier"]], marker="x", s=50)
    ax.set_xlabel("Slip probability (scanned)")
    ax.set_ylabel("Inner validation Brier")
    ax.set_title("Profile Brier with outer-fold L0 fixed")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _full_constant_stats(student_path: Path, constant: dict,
                         destination_path: Path) -> dict:
    """Re-bin frozen training-only constants on the full target strata."""
    rates = {fold["outer_fold"]: fold["train_rates"] for fold in constant["folds"]}
    counts = {level: {category: 0 for category in CATEGORIES} for level in LEVELS}
    positives = {level: {category: 0 for category in CATEGORIES} for level in LEVELS}
    losses = {level: {category: [] for category in CATEGORIES} for level in LEVELS}
    with student_path.open("r", encoding="utf-8") as source, \
            destination_path.open("w", encoding="utf-8") as destination:
        for line in source:
            student = json.loads(line)
            fold_rates = rates[student["outer_fold"]]
            result = {"student_id": student["student_id"],
                      "outer_fold": student["outer_fold"], "levels": {}}
            for level in LEVELS:
                probability = fold_rates[level]
                result["levels"][level] = {}
                for category in CATEGORIES:
                    cell = student["levels"][level][category]
                    n, positive = cell["count"], cell["positive"]
                    loss = positive * (1 - probability) ** 2 + (n - positive) * probability ** 2
                    result["levels"][level][category] = {
                        "count": n, "positive": positive, "squared_error_sum": loss}
                    counts[level][category] += n
                    positives[level][category] += positive
                    losses[level][category].append(loss)
            destination.write(json.dumps(result, ensure_ascii=False) + "\n")
    return {level: {category: {
        "count": counts[level][category],
        "positive": positives[level][category],
        "squared_error_sum": fsum(losses[level][category]),
        "brier": fsum(losses[level][category]) / counts[level][category]
        if counts[level][category] else None,
    } for category in CATEGORIES} for level in LEVELS}


def run(output: Path | None = None, *, history_mode: str = "capped") -> dict:
    if history_mode not in ("capped", "full"):
        raise ValueError("history_mode must be capped or full")
    output = Path(output) if output is not None else (FULL_OUTPUT if history_mode == "full" else OUTPUT)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"existing result directory preserved: {output}; choose a new --output")
    output.mkdir(parents=True, exist_ok=True)
    constant = json.loads((CONSTANT_OUTPUT / "report.json").read_text(encoding="utf-8"))
    c11 = json.loads((PROJECT_ROOT / "experiments/results/baselines/c11/report.json").read_text(
        encoding="utf-8"))
    split_path = Path(constant["split_file"])
    split_bytes = split_path.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != constant["split_sha256"]:
        raise ValueError("frozen student split hash differs")
    splits = json.loads(split_bytes)
    membership = {}
    for outer in splits["outer_folds"]:
        training = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if training & evaluation:
            raise ValueError("outer student overlap")
        for uid in evaluation:
            if uid in membership:
                raise ValueError("student appears in multiple outer folds")
            membership[uid] = outer["fold"]
    student_counts = {}
    with (CONSTANT_OUTPUT / "student_sufficient_stats.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            cell = row["levels"]["question"]["overall"]
            student_counts[row["student_id"]] = (cell["count"], cell["positive"])
    if set(student_counts) != set(membership):
        raise ValueError("student statistics do not match frozen split")

    parameters, selection_curve, profile_curve = _nested_selection(
        splits, student_counts, history_mode=history_mode)
    student_path = output / "student_sufficient_stats.jsonl"
    summaries, coverage = _outer_replay(
        parameters, membership, student_path, history_mode=history_mode)
    for level in LEVELS:
        expected = constant["stratification"]["metrics"][level]
        checked_categories = (("overall", "with_history", *LAYERS)
                              if history_mode == "capped" else ("overall", "with_history"))
        for category in checked_categories:
            if summaries[level][category]["count"] != expected[category]["count"]:
                raise ValueError(f"outer target mismatch: {level}/{category}")
        if sum(summaries[level][category]["count"] for category in LAYERS) != summaries[level]["overall"]["count"]:
            raise ValueError(f"full history layers do not partition targets: {level}")
        overall = summaries[level]["overall"]
        weighted = fsum(summaries[level][layer]["squared_error_sum"] for layer in LAYERS) / overall["count"]
        if abs(weighted - overall["brier"]) > 1e-12:
            raise ValueError(f"weighted Brier mismatch: {level}")
    if coverage != {"students": 11563, "question_targets": 3557113,
                    "unique_student_ids": 11563}:
        raise ValueError("outer evaluation coverage mismatch")

    if history_mode == "full":
        constant_student_path = output / "constant_student_sufficient_stats.jsonl"
        constant_metrics = _full_constant_stats(student_path, constant, constant_student_path)
    else:
        constant_student_path = CONSTANT_OUTPUT / "student_sufficient_stats.jsonl"
        constant_metrics = constant["stratification"]["metrics"]
    categories = CATEGORIES
    constant_intervals = bootstrap_intervals(
        student_path, constant_student_path,
        categories=categories)
    c11_intervals = (bootstrap_intervals(
        student_path, PROJECT_ROOT / "experiments/results/baselines/c11/student_sufficient_stats.jsonl",
        categories=("overall", "main", "0")) if history_mode == "capped" else {})
    for collection, delta_label in ((constant_intervals, "delta_vs_constant_95"),
                                    (c11_intervals, "delta_vs_c11_95")):
        for result in collection.values():
            result["refit_brier_95"] = result.pop("c11_brier_95")
            if delta_label == "delta_vs_c11_95":
                result[delta_label] = result.pop("delta_vs_constant_95")
    comparisons = {}
    for category in CATEGORIES:
        layers = ("2", "3-5", "6+") if category == "main" else (category,)
        base_counts = constant_metrics["question"]
        base_n = sum(base_counts[layer]["count"] for layer in layers)
        base_brier = fsum(base_counts[layer]["squared_error_sum"] for layer in layers) / base_n
        comparisons[category] = {
            "constant_brier": base_brier,
            "refit_brier": summaries["question"][category]["brier"],
            "delta_brier_constant_minus_refit": base_brier - summaries["question"][category]["brier"],
            "delta_brier_c11_minus_refit": (
                c11["metrics"]["question"][category]["brier"] -
                summaries["question"][category]["brier"])
                if history_mode == "capped" else None,
        }
    selected_slips = [row["selected_slip"] for row in parameters]
    slip_range = max(selected_slips) - min(selected_slips)
    inner_selected_slips = [inner["selected_slip"] for outer in parameters
                            for inner in outer["inner_folds"]]
    stability = {"outer_selected_slips": selected_slips, "range": slip_range,
                 "inner_selected_slips": inner_selected_slips,
                 "inner_selected_range": max(inner_selected_slips) - min(inner_selected_slips),
                 "unstable_by_work_order": slip_range > 0.10,
                 "interpretation": "fixed-S sensitivity table retained" if slip_range > 0.10 else "range within 0.10"}
    report = {
        "task": "WO-06", "protocol": ("sliding_200_capped" if history_mode == "capped"
                                      else "PROTOCOL §9 v4 full student cumulative"),
        "history_mode": history_mode,
        "fixed_anchors": {"guess": G, "transition": T},
        "l0_rule": "clip((inner_or_outer_training_correct_rate - G)/(1 - S - G), 0.50, 0.95)",
        "slip_grid": list(S_GRID), "sample_students_per_inner_fold": SAMPLE_SIZE,
        "seed": SEED, "split_file": str(split_path),
        "split_sha256": hashlib.sha256(split_bytes).hexdigest(),
        "outer_parameters": parameters, "selection_curve": selection_curve,
        "profile_curve": profile_curve,
        "profile_note": "L0 fixed at outer-training analytic anchor; scanned S on inner validation samples",
        "profile_platform_rule": "S values within one student-cluster SE of fixed-L0 profile minimum",
        "stability": stability,
        "metrics": summaries, "question_comparisons": comparisons,
        "bootstrap": {"unit": "student", "replicates": 10000, "seed": SEED,
                      "vs_constant": constant_intervals,
                      "vs_c11": c11_intervals},
        "student_statistics_file": str(student_path),
        "constant_student_statistics_file": str(constant_student_path),
        "constant_metrics": constant_metrics if history_mode == "full" else None,
        "coverage": coverage,
    }
    with (output / "selection_curve.csv").open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=list(selection_curve[0]))
        writer.writeheader()
        writer.writerows(selection_curve)
    _plot_profile(profile_curve, parameters, output / "profile_brier.png")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    lines = [f"# WO-06 受约束 BKT refit（{history_mode}）", "",
             "固定 G=0.20、T=0.05；内层以训练学生正确率的解析锚点估 L0，"
             "在预声明 S 网格上以 Brier 选择。外层每名学生只预测一次。", "",
             "| 外层折 | L0 | S | 训练学生 | 评价学生 | profile 近平台 S |",
             "| ---: | ---: | ---: | ---: | ---: | --- |"]
    for row in parameters:
        lines.append(f"| {row['outer_fold']} | {row['selected_l0']:.4f} | "
                     f"{row['selected_slip']:.3f} | {row['train_student_count']} | "
                     f"{row['eval_student_count']} | {row['profile_slips_within_one_se']} |")
    lines += ["", f"外层选中 S 极差 {slip_range:.3f}；"
              f"{'超过 0.10，按固定 S 全表报告' if stability['unstable_by_work_order'] else '未超过 0.10'}。",
              f"15 个内层折选中 S 极差 {stability['inner_selected_range']:.3f}。",
              "profile Brier 固定各外层训练估计的 L0 后扫描 S；"
              "一标准误内的 S 范围列于表中，图见 `profile_brier.png`。", "",
              "| 题目层 | 目标数 | refit Brier | 95% 区间 | 常数−refit ΔB | ΔB 95% 区间 | AUC |",
              "| --- | ---: | ---: | --- | ---: | --- | ---: |"]
    for category in CATEGORIES:
        metric = summaries["question"][category]
        ci = constant_intervals[category]
        delta = comparisons[category]["delta_brier_constant_minus_refit"]
        lines.append(f"| {category} | {metric['count']:,} | {metric['brier']:.6f} | "
                     f"[{ci['refit_brier_95'][0]:.6f}, {ci['refit_brier_95'][1]:.6f}] | "
                     f"{delta:.6f} | [{ci['delta_vs_constant_95'][0]:.6f}, "
                     f"{ci['delta_vs_constant_95'][1]:.6f}] | {metric['auc']:.6f} |")
    if history_mode == "capped":
        lines += ["", "常数、C11、refit 的逐层比较来自同一外层目标集合。"]
    else:
        lines += ["", "常数与 refit 按 full 的同一外层目标及历史层配对；"
                  "capped C11 不参与 full 的逐层比较。"]
    lines += ["主层是否优于常数只依据冻结目标与簇区间报告，不据外层结果改参数。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def verify(output: Path = OUTPUT) -> dict:
    """Check frozen split separation, nested anchors and persisted outer coverage."""
    output = Path(output)
    report = json.loads((output / "report.json").read_text(encoding="utf-8"))
    split_bytes = Path(report["split_file"]).read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != report["split_sha256"]:
        raise ValueError("split hash mismatch")
    splits = json.loads(split_bytes)
    student_counts = {}
    with (CONSTANT_OUTPUT / "student_sufficient_stats.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            cell = record["levels"]["question"]["overall"]
            student_counts[record["student_id"]] = (cell["count"], cell["positive"])
    membership = {}
    for outer, selected in zip(splits["outer_folds"], report["outer_parameters"]):
        outer_id = outer["fold"]
        training = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if training & evaluation or selected["outer_fold"] != outer_id:
            raise ValueError(f"outer fold {outer_id} overlap or misalignment")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} evaluated twice")
            membership[uid] = outer_id
        rate = _training_rate(student_counts, outer["train_student_ids"])
        l0, _ = anchored_l0(rate, selected["selected_slip"])
        if abs(l0 - selected["selected_l0"]) > 1e-12:
            raise ValueError(f"outer fold {outer_id} anchor mismatch")
        rows = [row for row in report["selection_curve"] if row["outer_fold"] == outer_id]
        winner = min(rows, key=lambda row: (row["inner_pooled_brier"], row["slip"]))
        if winner["slip"] != selected["selected_slip"]:
            raise ValueError(f"outer fold {outer_id} selection mismatch")
        for inner, chosen in zip(outer["inner_folds"], selected["inner_folds"]):
            inner_train = set(inner["train_student_ids"])
            inner_eval = set(inner["eval_student_ids"])
            sample = set(chosen["sample_student_ids"])
            if (inner_train & inner_eval or inner_train & evaluation or
                not sample <= inner_eval or len(sample) != SAMPLE_SIZE):
                raise ValueError(f"outer {outer_id} inner {inner['fold']} student overlap")
            inner_rate = _training_rate(student_counts, inner["train_student_ids"])
            if abs(inner_rate - chosen["train_correct_rate"]) > 1e-12:
                raise ValueError(f"outer {outer_id} inner {inner['fold']} train rate mismatch")
    if set(membership) != set(student_counts):
        raise ValueError("split coverage mismatch")
    seen = set()
    target_sum = 0
    losses = {category: [] for category in CATEGORIES}
    counts = {category: 0 for category in CATEGORIES}
    with (output / "student_sufficient_stats.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid in seen or membership.get(uid) != record["outer_fold"]:
                raise ValueError(f"outer prediction student {uid} duplicated or misassigned")
            seen.add(uid)
            cells = record["levels"]["question"]
            if cells["overall"]["count"] != sum(cells[layer]["count"] for layer in LAYERS):
                raise ValueError(f"student {uid} layer counts do not partition targets")
            target_sum += cells["overall"]["count"]
            for category in CATEGORIES:
                counts[category] += cells[category]["count"]
                losses[category].append(cells[category]["squared_error_sum"])
    if len(seen) != 11563 or target_sum != 3557113:
        raise ValueError("outer evaluation coverage mismatch")
    for category in CATEGORIES:
        metric = report["metrics"]["question"][category]
        if counts[category] != metric["count"] or abs(
            fsum(losses[category]) - metric["squared_error_sum"]) > 1e-8:
            raise ValueError(f"student sufficient statistics mismatch for {category}")
    return {"verified": True, "students": len(seen), "question_targets": target_sum,
            "outer_fold_count": len(report["outer_parameters"]),
            "nested_selection_separated": True}


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--history-mode", choices=("capped", "full"), default="capped")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or (FULL_OUTPUT if args.history_mode == "full" else OUTPUT)
    if args.verify:
        print(json.dumps(verify(output), ensure_ascii=False, indent=2))
        return
    report = run(output, history_mode=args.history_mode)
    print(json.dumps({"selected_slips": report["stability"]["outer_selected_slips"],
                      "stability": report["stability"],
                      "coverage": report["coverage"],
                      "question": {category: report["question_comparisons"][category]
                                   for category in ("overall", "main", "0")}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
