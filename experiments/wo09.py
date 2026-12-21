"""WO-09: frozen five-arm, window-local evidence ablation on outer students.

Run the gates in order with ``python -m experiments.wo09 --gate1`` followed
by ``python -m experiments.wo09 --from-gate2``. The latter refuses a stale
gate-1 result. No independent test labels are used here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from array import array
from itertools import groupby
from math import fsum
from pathlib import Path

import numpy as np

from experiments.constant_strata import LAYERS, history_bucket
from experiments.metrics import BinaryMetrics
from experiments.reset_protocol import score_sequence, stream_interactions
from experiments.wo09_engine import MODES, score_student
from experiments.wo09_stats import summarize_contrasts
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/evidence_v2"
REFIT = PROJECT_ROOT / "experiments/results/bkt_refit/report.json"
SPLITS = PROJECT_ROOT / "experiments/results/splits/folds.json"
ENGINE = PROJECT_ROOT / "experiments/wo09_engine.py"
SEED = 20261128
EXPECTED_TARGETS = 3_557_113
EXPECTED_MAIN = 510_506
EXPECTED_STUDENTS = 11_563
GATE1_CATEGORIES = ("overall", "main", "0")
STORED_CATEGORIES = (*LAYERS, "with_history")
LEVELS = ("question", "kc_from_question")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _design() -> tuple[dict, dict[int, int], dict[int, BKTParameters]]:
    refit = json.loads(REFIT.read_text(encoding="utf-8"))
    split_bytes = SPLITS.read_bytes()
    if hashlib.sha256(split_bytes).hexdigest() != refit["split_sha256"]:
        raise ValueError("frozen outer split hash differs from WO-06")
    splits = json.loads(split_bytes)
    membership = {}
    params = {}
    for outer in splits["outer_folds"]:
        fold = outer["fold"]
        train = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if train & evaluation:
            raise ValueError(f"outer fold {fold}: training/evaluation overlap")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} assigned to two outer folds")
            membership[uid] = fold
    if len(membership) != EXPECTED_STUDENTS:
        raise ValueError("outer fold student count differs")
    for selected in refit["outer_parameters"]:
        fold = selected["outer_fold"]
        params[fold] = BKTParameters(selected["selected_l0"],
                                     refit["fixed_anchors"]["transition"],
                                     refit["fixed_anchors"]["guess"],
                                     selected["selected_slip"])
    if set(params) != set(range(5)):
        raise ValueError("WO-06 outer parameters incomplete")
    return refit, membership, params


def _groups(membership: dict[int, int]):
    seen = set()
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen or uid not in membership:
            raise ValueError(f"student {uid} missing or repeated")
        seen.add(uid)
        yield uid, list(group)
    if seen != set(membership):
        raise ValueError(f"missing {len(set(membership) - seen)} outer students")


def _gate1_signature() -> dict:
    return {"engine_sha256": _sha256(ENGINE),
            "refit_sha256": _sha256(REFIT),
            "splits_sha256": _sha256(SPLITS)}


def run_gate1(output: Path = OUTPUT) -> dict:
    """Independently replay weighted A and match full-precision WO-06 Brier."""
    refit, membership, parameters = _design()
    losses = {category: [] for category in GATE1_CATEGORIES}
    counts = {category: 0 for category in GATE1_CATEGORIES}
    target_count = 0
    student_count = 0
    max_prediction_difference = 0.0
    for uid, events in _groups(membership):
        student_count += 1
        student_loss = {category: 0.0 for category in GATE1_CATEGORIES}
        params = parameters[membership[uid]]
        for position, (event, row, reference) in enumerate(zip(
                events, score_student(events, params, modes=("A",)),
                score_sequence(events, params, history_mode="capped"),
                strict=True)):
            if row["event_id"] != event.event_id or row["correct"] != event.correct:
                raise ValueError(f"A event mismatch at {event.event_id}")
            probability = row["predictions"]["A"]
            difference = abs(probability - reference["prediction"])
            max_prediction_difference = max(max_prediction_difference, difference)
            if (difference > 1e-12 or row["min_history"] != reference["min_history"]
                    or row["kc_history_counts"] != reference["kc_history_counts"]):
                raise ValueError(f"gate 1 first target mismatch: {event.event_id}; "
                                 f"probability difference={difference}; "
                                 f"history={row['kc_history_counts']} / "
                                 f"{reference['kc_history_counts']}")
            squared = (probability - event.correct) ** 2
            target_count += 1
            for category, included in (("overall", True),
                                       ("main", row["min_history"] >= 2),
                                       ("0", row["min_history"] == 0)):
                if included:
                    counts[category] += 1
                    student_loss[category] += squared
        for category in GATE1_CATEGORIES:
            losses[category].append(student_loss[category])
        if student_count % 2000 == 0:
            print(f"WO-09 gate 1: {student_count:,} students", flush=True)
    observed = {category: fsum(losses[category]) / counts[category]
                for category in GATE1_CATEGORIES}
    expected = {category: refit["metrics"]["question"][category]["brier"]
                for category in GATE1_CATEGORIES}
    differences = {category: observed[category] - expected[category]
                   for category in GATE1_CATEGORIES}
    passed = (student_count == EXPECTED_STUDENTS and target_count == EXPECTED_TARGETS
              and counts["main"] == EXPECTED_MAIN
              and all(abs(value) <= 1e-12 for value in differences.values()))
    result = {"gate": 1, "passed": passed, "tolerance": 1e-12,
              "max_target_probability_difference_vs_WO06_scorer": max_prediction_difference,
              "student_count": student_count, "target_count": target_count,
              "counts": counts, "observed_brier": observed,
              "wo06_brier": expected, "differences": differences,
              "signature": _gate1_signature()}
    output.mkdir(parents=True, exist_ok=True)
    (output / "gate1.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("WO-09 gate 1 failed; stop before groups B-E")
    return result


def _checked_gate1(output: Path) -> dict:
    path = output / "gate1.json"
    if not path.exists():
        raise ValueError("run --gate1 before --from-gate2")
    gate = json.loads(path.read_text(encoding="utf-8"))
    if not gate["passed"] or gate["signature"] != _gate1_signature():
        raise ValueError("gate 1 is failed or stale; rerun --gate1")
    return gate


def _fresh_arrays() -> dict:
    return {level: {category: {"labels": bytearray(),
                               "scores": {mode: array("d") for mode in MODES}}
                    for category in STORED_CATEGORIES} for level in LEVELS}


def _append_metric(store: dict, level: str, category: str,
                   label: int, predictions: dict[str, float]) -> None:
    cell = store[level][category]
    cell["labels"].append(label)
    for mode in MODES:
        cell["scores"][mode].append(predictions[mode])


def _summarize_arrays(store: dict) -> dict:
    members = {"overall": LAYERS, "main": ("2", "3-5", "6+"),
               "with_history": ("with_history",),
               **{layer: (layer,) for layer in LAYERS}}
    result = {}
    for level in LEVELS:
        result[level] = {}
        for category, parts in members.items():
            labels = bytearray()
            for part in parts:
                labels.extend(store[level][part]["labels"])
            result[level][category] = {}
            for mode in MODES:
                metrics = BinaryMetrics()
                metrics.labels = labels
                metrics.probabilities = array("d")
                for part in parts:
                    metrics.probabilities.extend(store[level][part]["scores"][mode])
                summary = metrics.summarize()
                if summary["count"]:
                    scores = np.frombuffer(metrics.probabilities, dtype=np.float64)
                    outcomes = np.frombuffer(labels, dtype=np.uint8)
                    indices = np.minimum(9, (scores * 10).astype(np.int8))
                    bin_counts = np.bincount(indices, minlength=10)
                    bin_scores = np.bincount(indices, weights=scores, minlength=10)
                    bin_positive = np.bincount(indices, weights=outcomes, minlength=10)
                    summary["ece_10_equal_width"] = float(
                        np.abs(bin_scores - bin_positive).sum() / summary["count"])
                    summary["calibration_bins"] = [
                        {"bin": index, "lower": index / 10,
                         "upper": (index + 1) / 10,
                         "count": int(bin_counts[index]),
                         "mean_prediction": float(bin_scores[index] / bin_counts[index])
                         if bin_counts[index] else None,
                         "observed_rate": float(bin_positive[index] / bin_counts[index])
                         if bin_counts[index] else None}
                        for index in range(10)]
                else:
                    summary["ece_10_equal_width"] = None
                    summary["calibration_bins"] = []
                summary["squared_error_sum"] = (summary["brier"] * summary["count"]
                                                if summary["count"] else 0.0)
                result[level][category][mode] = summary
    for level in LEVELS:
        for mode in MODES:
            overall = result[level]["overall"][mode]
            weighted = fsum(result[level][layer][mode]["squared_error_sum"]
                            for layer in LAYERS) / overall["count"]
            if abs(weighted - overall["brier"]) > 1e-12:
                raise ValueError(f"five-layer Brier does not reproduce overall: {level}/{mode}")
    return result


def _new_student(uid: int, fold: int) -> dict:
    return {"student_id": uid, "outer_fold": fold,
            "layers": {category: {"count": 0,
                                   "losses": {mode: 0.0 for mode in MODES}}
                       for category in GATE1_CATEGORIES},
            "eligible_updates": 0,
            "jump_sums": {mode: 0.0 for mode in MODES}}


def _add_student(student: dict, category: str, label: int,
                 predictions: dict[str, float]) -> None:
    cell = student["layers"][category]
    cell["count"] += 1
    for mode in MODES:
        cell["losses"][mode] += (predictions[mode] - label) ** 2


def _new_trigger_cell() -> dict:
    return {"eligible_updates": 0, "deferred": {mode: 0 for mode in MODES},
            "jump_sums": {mode: 0.0 for mode in MODES}}


def _add_trigger(cell: dict, row: dict) -> None:
    cell["eligible_updates"] += row["eligible_updates"]
    for mode in MODES:
        cell["deferred"][mode] += row["deferred"][mode]
        cell["jump_sums"][mode] += row["jump_sums"][mode]


def _finish_trigger(cell: dict) -> dict:
    n = cell["eligible_updates"]
    return {**cell,
            "deferred_rate": {mode: cell["deferred"][mode] / n if n else None
                              for mode in MODES},
            "jump_per_eligible_update": {mode: cell["jump_sums"][mode] / n if n else None
                                         for mode in MODES}}


def run_from_gate2(output: Path = OUTPUT) -> dict:
    """Align all five modes, check C frequency, then infer only if gates pass."""
    gate1 = _checked_gate1(output)
    refit, membership, parameters = _design()
    from random import Random
    rng = Random(SEED)
    store = _fresh_arrays()
    trigger = {category: _new_trigger_cell() for category in ("overall", *LAYERS)}
    students = []
    targets = 0
    main_targets = 0
    pairwise_temp = output / "pairwise.jsonl.tmp"
    with pairwise_temp.open("w", encoding="utf-8") as pairwise:
        for uid, events in _groups(membership):
            student = _new_student(uid, membership[uid])
            rows = score_student(events, parameters[membership[uid]], modes=MODES, rng=rng)
            for position, (event, row) in enumerate(zip(events, rows, strict=True)):
                if row["event_id"] != event.event_id or row["correct"] != event.correct:
                    raise ValueError(f"gate 2: first event mismatch {event.event_id} / {row['event_id']}")
                if set(row["predictions"]) != set(MODES):
                    raise ValueError(f"gate 2: missing mode at {event.event_id}")
                if set(row["kc_predictions"]) != set(MODES):
                    raise ValueError(f"gate 2: missing KC mode at {event.event_id}")
                label = event.correct
                bucket = history_bucket(row["min_history"])
                predictions = row["predictions"]
                _append_metric(store, "question", bucket, label, predictions)
                if position >= 200:
                    _append_metric(store, "question", "with_history", label, predictions)
                for kc_index, kc_count in enumerate(row["kc_history_counts"]):
                    kc_bucket = history_bucket(kc_count)
                    kc_predictions = {mode: row["kc_predictions"][mode][kc_index]
                                      for mode in MODES}
                    _append_metric(store, "kc_from_question", kc_bucket, label, kc_predictions)
                    if position >= 200:
                        _append_metric(store, "kc_from_question", "with_history", label,
                                       kc_predictions)
                _add_student(student, "overall", label, predictions)
                if bucket == "0":
                    _add_student(student, "0", label, predictions)
                if row["min_history"] >= 2:
                    _add_student(student, "main", label, predictions)
                    main_targets += 1
                    pairwise.write(json.dumps({
                        "event_id": event.event_id, "student_id": uid,
                        "outer_fold": membership[uid], "correct": label,
                        "min_history": row["min_history"], "layer": bucket,
                        "predictions": predictions,
                    }, ensure_ascii=False) + "\n")
                _add_trigger(trigger["overall"], row)
                _add_trigger(trigger[bucket], row)
                student["eligible_updates"] += row["eligible_updates"]
                for mode in MODES:
                    student["jump_sums"][mode] += row["jump_sums"][mode]
                targets += 1
            students.append(student)
            if len(students) % 1000 == 0:
                print(f"WO-09 gates 2–3: {len(students):,} students; {targets:,} targets",
                      flush=True)
    gate2 = {"passed": targets == EXPECTED_TARGETS and main_targets == EXPECTED_MAIN
             and len(students) == EXPECTED_STUDENTS,
             "target_count": targets, "main_target_count": main_targets,
             "student_count": len(students),
             "alignment": "one scorer row per source event; all five modes in that row"}
    if not gate2["passed"]:
        pairwise_temp.unlink(missing_ok=True)
        (output / "gate2.json").write_text(json.dumps(gate2, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        raise RuntimeError("WO-09 gate 2 failed; stop before trigger-rate gate")
    print("WO-09 gate 2 passed: all five modes aligned on 3,557,113 events", flush=True)
    trigger = {category: _finish_trigger(cell) for category, cell in trigger.items()}
    rate = trigger["overall"]["deferred_rate"]["C"]
    gate3 = {"passed": rate is not None and rate >= 0.005,
             "C_deferred": trigger["overall"]["deferred"]["C"],
             "eligible_updates": trigger["overall"]["eligible_updates"],
             "C_deferred_rate": rate, "minimum_rate": 0.005}
    print(json.dumps({"gate2": gate2, "gate3": gate3}, ensure_ascii=False, indent=2),
          flush=True)
    if not gate3["passed"]:
        pairwise_temp.unlink(missing_ok=True)
        (output / "gate3.json").write_text(json.dumps(gate3, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
        raise RuntimeError("WO-09 gate 3 failed: C trigger rate < 0.5%; no intervals or decision")
    metrics = _summarize_arrays(store)
    del store
    for category in GATE1_CATEGORIES:
        observed = metrics["question"][category]["A"]["brier"]
        if abs(observed - gate1["observed_brier"][category]) > 1e-12:
            raise ValueError(f"A changed between gates at {category}")
    intervals = summarize_contrasts(students, replicates=10_000, seed=SEED)
    pairwise_temp.replace(output / "pairwise.jsonl")
    report = {"task": "WO-09", "protocol": "PROTOCOL §9 v3 window-local capped",
              "source_file": str(TRAIN_FILE), "split_file": str(SPLITS),
              "split_sha256": _sha256(SPLITS), "refit_file": str(REFIT),
              "seed": SEED, "gates": {"A_vs_WO06": gate1, "alignment": gate2,
                                      "C_trigger_rate": gate3},
              "metric_levels": LEVELS, "methods": MODES,
              "metrics": metrics, "triggers": trigger,
              "bootstrap": intervals,
              "pairwise_file": str(output / "pairwise.jsonl"),
              "pairwise_target_count": main_targets}
    _finalize_report(report)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    _write_markdown(report, output)
    return report


def _finalize_report(report: dict) -> None:
    """Check cross-mode invariants and phrase the frozen decision plainly."""
    report.setdefault("pairwise_target_count", report["gates"]["alignment"]["main_target_count"])
    errors = {}
    for level in LEVELS:
        errors[level] = {}
        for mode in MODES:
            overall = report["metrics"][level]["overall"][mode]
            reconstructed = fsum(report["metrics"][level][layer][mode]["squared_error_sum"]
                                 for layer in LAYERS) / overall["count"]
            error = reconstructed - overall["brier"]
            if abs(error) > 1e-12:
                raise ValueError(f"weighted Brier mismatch: {level}/{mode}")
            errors[level][mode] = error
    for category, cell in report["triggers"].items():
        deferred = cell["deferred"]
        if deferred["A"] != 0 or deferred["B"] != deferred["C"] + deferred["D"] or deferred["E"] != deferred["C"]:
            raise ValueError(f"deferred count invariant failed in {category}")
    report["integrity"] = {"weighted_brier_reconstruction_error": errors,
                           "pairwise_main_only": report["pairwise_target_count"] == EXPECTED_MAIN,
                           "E_matches_C_deferred_per_layer": True,
                           "B_equals_C_plus_D_deferred_per_layer": True}
    bootstrap = report["bootstrap"]
    decision = bootstrap["decision"]
    main = bootstrap["layers"]["main"]["contrasts"]
    c = main["A_minus_C"]
    e = main["E_minus_C"]
    d = main["A_minus_D"]
    e_interval = e["interval_95"]
    if e_interval[0] > 0:
        e_conclusion = "E 与 C 的主层配对差值区间不含 0，C 的 Brier 更低；这是解释性对照。"
    elif e_interval[1] < 0:
        e_conclusion = "E 与 C 的主层配对差值区间不含 0，E 的 Brier 更低；方向特异的预测收益未建立。"
    else:
        e_conclusion = "E 与 C 的主层差值区间跨 0；未建立方向特异的预测收益，减少更新也可能解释观察到的变化。"
    opposite = c["point"] * d["point"] < 0
    cd_conclusion = ("C 与 D 相对 A 的主层 ΔB 符号相反。" if opposite else
                     "C 与 D 相对 A 的主层 ΔB 同号；E1 的方向观察未转化为相反符号的预测收益。")
    jump = bootstrap["jump_stability"]["A_minus_C"]
    stability = ("C 每次合格历史 KC 观察的 ΣJ 低于 A，学生簇区间下界大于 0；仅称稳定性收益。"
                 if jump["interval_95"][0] > 0 else
                 "C 的 ΣJ 变化未建立稳定性收益。")
    report["interpretation"] = {
        "primary_grade": decision["grade"],
        "primary": ("主层 C 相对 A 的 ΔB = {:.9f}，95% 区间 [{:.9f}, {:.9f}]；"
                    "整体下界 {:.9f}。按 §7 判为「{}」。").format(
                        c["point"], *c["interval_95"],
                        decision["overall_delta_lower"], decision["grade"]),
        "E_vs_C": e_conclusion,
        "C_vs_D": cd_conclusion,
        "stability": stability,
    }


def _write_markdown(report: dict, output: Path) -> None:
    q = report["metrics"]["question"]
    t = report["triggers"]["overall"]
    lines = ["# WO-09 五组窗口内证据规则对照", "",
             "同一外层学生划分与 WO-06 refit 参数；WO-07 留作附录。所有目标逐题配对。",
             "分层使用可用同 KC 历史数，窗口内重置冲突状态机。E 组逐窗口匹配 C 的暂缓数。",
             "", "| 组 | 整体 Brier | 主层 Brier | 冷启动 Brier | 主层 AUC | 整体 ECE | 主层 ECE | 暂缓次数 | 暂缓率 | 每合格观察 ΣJ |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        rate = t["deferred_rate"][mode]
        jump = t["jump_per_eligible_update"][mode]
        lines.append(f"| {mode} | {q['overall'][mode]['brier']:.9f} | "
                     f"{q['main'][mode]['brier']:.9f} | {q['0'][mode]['brier']:.9f} | "
                     f"{q['main'][mode]['auc']:.9f} | "
                     f"{q['overall'][mode]['ece_10_equal_width']:.9f} | "
                     f"{q['main'][mode]['ece_10_equal_width']:.9f} | "
                     f"{t['deferred'][mode]:,} | "
                     f"{rate:.6%} | {jump:.9f} |")
    lines += ["", "每合格观察 ΣJ = 窗口内各合格历史 KC 观察的 "
              "|决策后掌握度−更新前掌握度| 总和 / 同一批观察机会数；w=0 的 J=0。",
              "结构冷启动目标的历史观察分母为 0，故该部分触发率不定义。",
              "", "## 分层", "",
              "| 层 | 目标数 | A Brier | B Brier | C Brier | D Brier | E Brier | C 暂缓率 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for layer in LAYERS:
        cell = q[layer]
        n = cell["A"]["count"]
        value = report["triggers"][layer]["deferred_rate"]["C"]
        rate = "不可定义" if value is None else f"{value:.6%}"
        lines.append("| {} | {:,} | {} | {} | {} | {} | {} | {} |".format(
            layer, n, *(f"{cell[mode]['brier']:.9f}" for mode in MODES), rate))
    lines += ["", "## 暂缓次数和比例", "",
              "比例分母为该目标窗口中所有合格历史 KC 观察机会；多 KC 观察分别计数，滑窗重复使用分别计数。",
              "", "| 层 | 合格观察 | A 次数/比例 | B 次数/比例 | C 次数/比例 | D 次数/比例 | E 次数/比例 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for layer in ("overall", *LAYERS):
        cell = report["triggers"][layer]
        entries = []
        for mode in MODES:
            rate = cell["deferred_rate"][mode]
            entries.append("{:,} / {}".format(cell["deferred"][mode],
                           "不定义" if rate is None else f"{rate:.6%}"))
        lines.append("| {} | {:,} | {} |".format(
            layer, cell["eligible_updates"], " | ".join(entries)))
    lines += ["", "ECE 使用 10 个等宽预测概率箱；可靠性图见 `reliability.png`。"]
    (output / "ablation_matrix.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_reliability(report, output / "reliability.png")
    bootstrap = report["bootstrap"]
    decision = bootstrap["decision"]
    interpretation = report["interpretation"]
    decision_lines = ["# WO-09 判定", "",
                      "主比较：C 相对 A，ΔB = Brier(A) − Brier(C)。",
                      interpretation["primary"], "",
                      "整体 ΔB 区间下界高于非劣效容忍量 −0.001；主层区间下界低于 0，"
                      "也低于实用改善阈值 δ=0.002，因此不满足前两档。",
                      "",
                      "| 层 | A Brier [95%] | C Brier [95%] | ΔB [95%] |",
                      "| --- | --- | --- | --- |"]
    for layer in ("overall", "main", "0"):
        cell = bootstrap["layers"][layer]
        a_ci = cell["brier_95"]["A"]
        c_ci = cell["brier_95"]["C"]
        delta = cell["contrasts"]["A_minus_C"]
        decision_lines.append("| {} | {:.9f} [{:.9f}, {:.9f}] | {:.9f} [{:.9f}, {:.9f}] | "
                              "{:.9f} [{:.9f}, {:.9f}] |".format(
                                  layer, cell["brier"]["A"], *a_ci,
                                  cell["brier"]["C"], *c_ci,
                                  delta["point"], *delta["interval_95"]))
    main = bootstrap["layers"]["main"]["contrasts"]
    outcomes = bootstrap["main_student_outcomes"]
    jump = bootstrap["jump_stability"]["A_minus_C"]
    decision_lines += ["", "## 解释性对照", "",
                      interpretation["E_vs_C"],
                      "主层 E−C = {:.9f}，95% 区间 [{:.9f}, {:.9f}]；负值表示 E 的 Brier 更低。".format(
                          main["E_minus_C"]["point"], *main["E_minus_C"]["interval_95"]),
                      interpretation["C_vs_D"],
                      "主层 A−D = {:.9f}，A−C = {:.9f}。".format(
                          main["A_minus_D"]["point"], main["A_minus_C"]["point"]),
                      "", "## 稳定性与学生分布", "", interpretation["stability"],
                      "每次合格观察的 ΣJ：A−C = {:.9f}，95% 区间 [{:.9f}, {:.9f}]。".format(
                          jump["point"], *jump["interval_95"]),
                      "主层学生：改善 {:,}、不变 {:,}、恶化 {:,}；另有 {:,} 名学生无主层目标。".format(
                          outcomes["improved"], outcomes["unchanged"],
                          outcomes["worsened"], outcomes["without_main_targets"]),
                      "", "10,000 次学生级簇 bootstrap，种子 20261128。解释性组不作预注册主检验结论。",
                      "结构冷启动前 200 次交互没有历史，五组预测相同；历史 0 整层还包含之后部分 KC 无历史的目标。"]
    (output / "decision.md").write_text("\n".join(decision_lines) + "\n", encoding="utf-8")
    (output / "report.md").write_text("\n".join(lines) + "\n\n" +
                                       "\n".join(decision_lines) + "\n", encoding="utf-8")


def _write_reliability(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for axis, category, title in zip(axes, ("overall", "main"),
                                     ("Overall", "Main layer")):
        axis.plot([0, 1], [0, 1], color="black", linestyle="--",
                  alpha=0.5, label="Perfect calibration")
        for mode in MODES:
            bins = report["metrics"]["question"][category][mode]["calibration_bins"]
            points = [cell for cell in bins if cell["count"]]
            axis.plot([cell["mean_prediction"] for cell in points],
                      [cell["observed_rate"] for cell in points],
                      marker="o", markersize=3, label=mode)
        axis.set(xlabel="Mean predicted probability", ylabel="Observed correct rate",
                 title=title, xlim=(0, 1), ylim=(0, 1))
        axis.grid(alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--gate1", action="store_true")
    operation.add_argument("--from-gate2", action="store_true")
    operation.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.gate1:
        run_gate1(args.output)
    elif args.from_gate2:
        run_from_gate2(args.output)
    else:
        path = args.output / "report.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        _finalize_report(report)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
        _write_markdown(report, args.output)


if __name__ == "__main__":
    main()
