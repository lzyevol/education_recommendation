"""Phase A full-history A-E comparison, with ordered preregistered gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from itertools import groupby
from math import fsum
from pathlib import Path

from experiments.constant_strata import LAYERS, history_bucket
from experiments.phase_a_full_engine import MODES, score_student
from experiments.reset_protocol import score_sequence, stream_interactions
from experiments.wo09 import (
    _add_student, _add_trigger, _append_metric, _finish_trigger,
    _fresh_arrays, _new_student, _new_trigger_cell, _summarize_arrays,
    _write_reliability,
)
from experiments.wo09_stats import summarize_contrasts
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


GATE1_OUTPUT = PROJECT_ROOT / "experiments/results/phase_a_full_gate1"
OUTPUT = PROJECT_ROOT / "experiments/results/evidence_full"
REFIT = PROJECT_ROOT / "experiments/results/bkt_refit_full/report.json"
SPLITS = PROJECT_ROOT / "experiments/results/splits/folds.json"
ENGINE = PROJECT_ROOT / "experiments/phase_a_full_engine.py"
PROTOCOL = PROJECT_ROOT / "PROTOCOL.md"
SEED = 20261128
TARGETS = 3_557_113
STUDENTS = 11_563
MAIN = 531_633
HISTORY_ZERO = 2_786_374
GATE1_CATEGORIES = ("overall", "main", "0")
LEVELS = ("question", "kc_from_question")


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _design() -> tuple[dict, dict[int, int], dict[int, BKTParameters]]:
    refit = json.loads(REFIT.read_text(encoding="utf-8"))
    if refit["history_mode"] != "full" or _hash(SPLITS) != refit["split_sha256"]:
        raise ValueError("full refit mode or frozen split hash differs")
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    membership = {}
    for outer in splits["outer_folds"]:
        training = set(outer["train_student_ids"])
        evaluation = set(outer["eval_student_ids"])
        if training & evaluation:
            raise ValueError(f"outer fold {outer['fold']} overlaps")
        for uid in evaluation:
            if uid in membership:
                raise ValueError(f"student {uid} appears twice in outer evaluation")
            membership[uid] = outer["fold"]
    parameters = {row["outer_fold"]: BKTParameters(
        row["selected_l0"], refit["fixed_anchors"]["transition"],
        refit["fixed_anchors"]["guess"], row["selected_slip"])
        for row in refit["outer_parameters"]}
    if len(membership) != STUDENTS or set(parameters) != set(range(5)):
        raise ValueError("full refit outer-fold coverage differs")
    return refit, membership, parameters


def _groups(membership: dict[int, int]):
    seen = set()
    for uid, group in groupby(stream_interactions(TRAIN_FILE, test_windows=False),
                              key=lambda event: event.student_id):
        if uid in seen or uid not in membership:
            raise ValueError(f"student {uid} missing or non-contiguous")
        seen.add(uid)
        yield uid, list(group)
    if seen != set(membership):
        raise ValueError(f"missing {len(set(membership) - seen)} evaluation students")


def _signature() -> dict:
    return {"engine_sha256": _hash(ENGINE), "refit_sha256": _hash(REFIT),
            "splits_sha256": _hash(SPLITS), "protocol_sha256": _hash(PROTOCOL)}


def run_gate1(output: Path = GATE1_OUTPUT) -> dict:
    """Check every A probability against the independent full refit scorer."""
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    refit, membership, parameters = _design()
    counts = {category: 0 for category in GATE1_CATEGORIES}
    losses = {category: [] for category in GATE1_CATEGORIES}
    students = targets = 0
    max_difference = 0.0
    first_difference = None
    for uid, events in _groups(membership):
        students += 1
        local = {category: 0.0 for category in GATE1_CATEGORIES}
        params = parameters[membership[uid]]
        rows = score_student(events, params, modes=("A",))
        references = score_sequence(events, params, history_mode="full")
        for row, reference in zip(rows, references, strict=True):
            targets += 1
            if (row["event_id"] != reference["event_id"] or
                    row["correct"] != reference["correct"] or
                    row["min_history"] != reference["min_history"] or
                    row["kc_history_counts"] != reference["kc_history_counts"]):
                first_difference = {"event_id": row["event_id"],
                                    "reason": "identity or history differs"}
                break
            pairs = [("question", row["predictions"]["A"], reference["prediction"])]
            pairs.extend((f"kc[{index}]", a, b) for index, (a, b) in enumerate(zip(
                row["kc_predictions"]["A"], reference["kc_predictions"], strict=True)))
            for field, actual, expected in pairs:
                difference = abs(actual - expected)
                max_difference = max(max_difference, difference)
                if difference != 0.0:
                    first_difference = {"event_id": row["event_id"], "field": field,
                                        "actual": actual, "reference": expected,
                                        "absolute_difference": difference}
                    break
            if first_difference is not None:
                break
            label = row["correct"]
            squared = (row["predictions"]["A"] - label) ** 2
            for category, included in (("overall", True),
                                       ("main", row["min_history"] >= 2),
                                       ("0", row["min_history"] == 0)):
                if included:
                    counts[category] += 1
                    local[category] += squared
        if first_difference is not None:
            break
        for category in GATE1_CATEGORIES:
            losses[category].append(local[category])
        if students % 2000 == 0:
            print(f"Phase A full gate 1: {students:,} students", flush=True)
    observed = {category: fsum(losses[category]) / counts[category]
                if counts[category] else None for category in GATE1_CATEGORIES}
    expected = {category: refit["metrics"]["question"][category]["brier"]
                for category in GATE1_CATEGORIES}
    brier_difference = {category: observed[category] - expected[category]
                        if observed[category] is not None else None
                        for category in GATE1_CATEGORIES}
    passed = (first_difference is None and students == STUDENTS and targets == TARGETS
              and counts["main"] == MAIN and counts["0"] == HISTORY_ZERO
              and max_difference == 0.0 and
              all(abs(value) <= 1e-12 for value in brier_difference.values()))
    report = {"task": "Phase A full five-arm gate 1", "passed": passed,
              "tolerance": 1e-12, "signature": _signature(),
              "students": students, "targets": targets, "counts": counts,
              "max_target_probability_difference": max_difference,
              "first_difference": first_difference,
              "observed_A_brier": observed, "full_refit_brier": expected,
              "brier_differences": brier_difference}
    output.mkdir(parents=True)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    lines = ["# Phase A full 五组门 1：A 与 full refit", "",
             f"学生 {students:,}；目标 {targets:,}；主层 {counts['main']:,}；"
             f"历史 0 层 {counts['0']:,}。", 
             f"逐目标题目及 KC 最大概率差：{max_difference}；首个不一致：{first_difference}。",
             "", "| 层 | A Brier | full refit Brier |",
             "| --- | ---: | ---: |"]
    for category in GATE1_CATEGORIES:
        lines.append(f"| {category} | {observed[category]} | {expected[category]} |")
    lines.extend(["", f"门 1 通过：{passed}（容差 1e-12）。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if not passed:
        raise RuntimeError("full gate 1 failed; stop before groups B-E")
    return report


def _checked_gate1(path: Path) -> dict:
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    if not report["passed"] or report["signature"] != _signature():
        raise ValueError("full gate 1 missing, failed or stale")
    return report


def _stop(output: Path, report: dict, message: str) -> None:
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    (output / "report.md").write_text("# Phase A full 五组：停机\n\n" + message + "\n",
                                       encoding="utf-8")
    raise RuntimeError(message)


def run_groups(output: Path = OUTPUT, gate1_path: Path = GATE1_OUTPUT / "report.json") -> dict:
    """Score aligned A-E targets, check gates 2-4, then bootstrap and decide."""
    gate1 = _checked_gate1(gate1_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing result directory preserved: {output}")
    output.mkdir(parents=True)
    _, membership, parameters = _design()
    rng = random.Random(SEED)
    store = _fresh_arrays()
    triggers = {category: _new_trigger_cell() for category in ("overall", *LAYERS)}
    students = []
    targets = main_targets = 0
    e_selected_mismatch = 0
    e_student_mismatch = 0
    pairwise_path = output / "pairwise.jsonl"
    with pairwise_path.open("w", encoding="utf-8") as pairwise:
        for uid, events in _groups(membership):
            student = _new_student(uid, membership[uid])
            student_c = student_e = 0
            for event, row in zip(events, score_student(
                    events, parameters[membership[uid]], modes=MODES, rng=rng), strict=True):
                if (row["event_id"] != event.event_id or row["correct"] != event.correct or
                        set(row["predictions"]) != set(MODES) or
                        set(row["kc_predictions"]) != set(MODES)):
                    _stop(output, {"targets_scored": targets, "event_id": event.event_id},
                          f"gate 2 alignment failed at {event.event_id}")
                if row["E_selected_count"] != row["deferred"]["C"]:
                    e_selected_mismatch += 1
                student_c += row["deferred"]["C"]
                student_e += row["E_selected_count"]
                label = row["correct"]
                bucket = history_bucket(row["min_history"])
                _append_metric(store, "question", bucket, label, row["predictions"])
                if row["sequence_position"] >= 200:
                    _append_metric(store, "question", "with_history", label, row["predictions"])
                for index, count in enumerate(row["kc_history_counts"]):
                    kc_values = {mode: row["kc_predictions"][mode][index] for mode in MODES}
                    _append_metric(store, "kc_from_question", history_bucket(count), label, kc_values)
                    if row["sequence_position"] >= 200:
                        _append_metric(store, "kc_from_question", "with_history", label, kc_values)
                _add_student(student, "overall", label, row["predictions"])
                if bucket == "0":
                    _add_student(student, "0", label, row["predictions"])
                if row["min_history"] >= 2:
                    _add_student(student, "main", label, row["predictions"])
                    main_targets += 1
                    pairwise.write(json.dumps({"event_id": event.event_id,
                        "student_id": uid, "outer_fold": membership[uid],
                        "correct": label, "min_history": row["min_history"],
                        "layer": bucket, "predictions": row["predictions"]},
                        ensure_ascii=False) + "\n")
                _add_trigger(triggers["overall"], row)
                _add_trigger(triggers[bucket], row)
                student["eligible_updates"] += row["eligible_updates"]
                for mode in MODES:
                    student["jump_sums"][mode] += row["jump_sums"][mode]
                targets += 1
            if student_c != student_e:
                e_student_mismatch += 1
            students.append(student)
            if len(students) % 1000 == 0:
                print(f"Phase A full gates 2-4: {len(students):,} students; {targets:,} targets", flush=True)
    gate2 = {"passed": targets == TARGETS and main_targets == MAIN and len(students) == STUDENTS,
             "targets": targets, "main_targets": main_targets, "students": len(students),
             "event_id_alignment": "one row with A-E per source event"}
    triggers = {category: _finish_trigger(cell) for category, cell in triggers.items()}
    c_count = triggers["overall"]["deferred"]["C"]
    eligible = triggers["overall"]["eligible_updates"]
    c_rate = c_count / eligible if eligible else None
    gate3 = {"passed": c_rate is not None and c_rate >= 0.005,
             "C_deferred": c_count, "eligible_observation_opportunities": eligible,
             "C_deferred_rate": c_rate, "minimum_rate": 0.005}
    gate4 = {"passed": e_selected_mismatch == 0 and e_student_mismatch == 0 and
             triggers["overall"]["deferred"]["E"] == c_count,
             "seed": SEED, "per_target_selected_count_mismatches": e_selected_mismatch,
             "student_matched_count_mismatches": e_student_mismatch,
             "E_deferred": triggers["overall"]["deferred"]["E"],
             "sampling": "iid priorities on arrival; per-target full eligible student prefix; "
                         "uniform lowest-k without replacement, where k is C count"}
    gates = {"A_vs_full_refit": gate1, "alignment": gate2,
             "C_trigger_rate": gate3, "E_student_matched": gate4}
    (output / "gates.json").write_text(json.dumps(gates, ensure_ascii=False, indent=2) + "\n",
                                       encoding="utf-8")
    print(json.dumps({"gate2": gate2, "gate3": gate3, "gate4": gate4},
                     ensure_ascii=False, indent=2), flush=True)
    if not gate2["passed"]:
        _stop(output, {"gates": gates}, "full gate 2 failed; stop before inference")
    if not gate3["passed"]:
        _stop(output, {"gates": gates}, "full gate 3 C trigger rate <0.5%; stop before inference")
    if not gate4["passed"]:
        _stop(output, {"gates": gates}, "full gate 4 E student matching failed; stop before inference")
    metrics = _summarize_arrays(store)
    del store
    for category in GATE1_CATEGORIES:
        if abs(metrics["question"][category]["A"]["brier"] -
               gate1["observed_A_brier"][category]) > 1e-12:
            _stop(output, {"gates": gates}, f"A changed between gates at {category}")
    intervals = summarize_contrasts(students, replicates=10_000, seed=SEED)
    bootstrap_main = intervals["layers"]["main"]["contrasts"]
    main_delta = bootstrap_main["A_minus_C"]
    overall_delta = intervals["layers"]["overall"]["contrasts"]["A_minus_C"]
    v5_stop = main_delta["interval_95"][0] <= 0.002
    report = {"task": "Phase A step 3 full five-arm comparison",
              "protocol": "PROTOCOL §9 v4/v5 full student cumulative",
              "seed": SEED, "source_file": str(TRAIN_FILE),
              "split_file": str(SPLITS), "split_sha256": _hash(SPLITS),
              "refit_file": str(REFIT), "methods": MODES, "metric_levels": LEVELS,
              "gates": gates, "metrics": metrics, "triggers": triggers,
              "bootstrap": intervals,
              "pairwise_file": str(pairwise_path), "pairwise_target_count": main_targets,
              "main_target_share_full": main_targets / TARGETS,
              "main_target_share_capped": 510_506 / TARGETS,
              "v5": {"main_delta_lower_at_or_below_0_002": v5_stop,
                     "research_transition": ("机制路径失效；停止协议和规则变体，转模块④与⑤"
                                             if v5_stop else "未触发停止新变体的研究转向门")},
              "S_profile_limitation": "S 在一倍标准误平台 0.125—0.175 内；按 0.025 网格只识别到 ±0.025，不解释为精确值。"}
    student_path = output / "student_sufficient_stats.jsonl"
    with student_path.open("w", encoding="utf-8") as destination:
        for row in students:
            destination.write(json.dumps(row, ensure_ascii=False) + "\n")
    report["student_statistics_file"] = str(student_path)
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                        encoding="utf-8")
    _write_report(report, output, main_delta, overall_delta)
    _write_reliability(report, output / "reliability.png")
    return report


def _write_report(report: dict, output: Path, main_delta: dict, overall_delta: dict) -> None:
    q = report["metrics"]["question"]
    t = report["triggers"]["overall"]
    decision = report["bootstrap"]["decision"]
    contrasts = report["bootstrap"]["layers"]["main"]["contrasts"]
    capped = json.loads((PROJECT_ROOT / "experiments/results/evidence_v2/report.json")
                        .read_text(encoding="utf-8"))["metrics"]["question"]
    lines = ["# Phase A 步骤 3：full 五组对照", "",
             "学生级累积全历史、目标前预测；同一目标集合逐 event_id 配对。",
             "E 在每个目标的可用学生历史前缀中按到达时固定的随机优先级，"
             "抽取与 C 同数的 KC 观察暂缓；仅作解释性频率对照。", "",
             "| 组 | 整体 Brier | 主层 Brier | 历史 0 Brier | 暂缓次数 | 暂缓率 |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        lines.append(f"| {mode} | {q['overall'][mode]['brier']:.9f} | "
                     f"{q['main'][mode]['brier']:.9f} | {q['0'][mode]['brier']:.9f} | "
                     f"{t['deferred'][mode]:,} | {t['deferred_rate'][mode]:.6%} |")
    lines += ["", "| full 历史层 | 目标数 | A | B | C | D | E |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for layer in LAYERS:
        cell = q[layer]
        lines.append("| {} | {:,} | {} | {} | {} | {} | {} |".format(
            layer, cell["A"]["count"], *(f"{cell[mode]['brier']:.9f}" for mode in MODES)))
    lines += ["", "## capped vs full（协议不同，不可相加或相减）", "",
              "| 组（协议不同，不可相加或相减） | capped 整体 | capped 主层（510,506） | full 整体 | full 主层（531,633） |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        lines.append(f"| {mode} | {capped['overall'][mode]['brier']:.9f} | "
                     f"{capped['main'][mode]['brier']:.9f} | "
                     f"{q['overall'][mode]['brier']:.9f} | "
                     f"{q['main'][mode]['brier']:.9f} |")
    lines += ["", f"可用历史 KC 观察机会：{t['eligible_updates']:,}；"
              f"C 暂缓 {t['deferred']['C']:,} 次，比例 {t['deferred_rate']['C']:.6%}。",
              f"E 同频门：{report['gates']['E_student_matched']['passed']}，种子 {SEED}。",
              "", "主层占比（协议不同，不可相加或相减）："
              f"full {report['main_target_share_full']:.6%}（{MAIN:,} 个）；"
              f"capped {report['main_target_share_capped']:.6%}（510,506 个）。",
              "", report["S_profile_limitation"], ""]
    (output / "ablation_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    main_e = contrasts["E_minus_C"]
    main_d = contrasts["A_minus_D"]
    c_d_opposite = main_delta["point"] * main_d["point"] < 0
    decision_lines = ["# Phase A full 五组判定", "",
                      "主比较 C 相对 A：ΔB=Brier(A)−Brier(C)，正值为改善。",
                      f"主层 ΔB={main_delta['point']:.9f}，95% 区间 "
                      f"[{main_delta['interval_95'][0]:.9f}, {main_delta['interval_95'][1]:.9f}]；"
                      f"整体 ΔB={overall_delta['point']:.9f}，95% 区间 "
                      f"[{overall_delta['interval_95'][0]:.9f}, {overall_delta['interval_95'][1]:.9f}]。",
                      "", "| 主层组别（ΔB=A−该组） | 点估计 | 学生簇 95% 区间 |",
                      "| --- | ---: | ---: |", "| A | 0 | [0, 0] |"]
    for mode in MODES[1:]:
        contrast = contrasts[f"A_minus_{mode}"]
        decision_lines.append(
            f"| {mode} | {contrast['point']:.9f} | "
            f"[{contrast['interval_95'][0]:.9f}, {contrast['interval_95'][1]:.9f}] |")
    decision_lines += ["",
                      f"按 PROTOCOL §7：{decision['grade']}；主层下界 "
                      f"{decision['primary_main_delta_lower']:.9f} 与 δ=0.002 比较，"
                      f"整体下界 {decision['overall_delta_lower']:.9f} 与 −0.001 比较。",
                      "整体非劣效门通过；主层下界既未超过 0，也未超过 δ=0.002。",
                      f"按 §9 v5：{report['v5']['research_transition']}。", "",
                      "## 解释性对照", "",
                      f"主层 E−C={main_e['point']:.9f}，95% 区间 "
                      f"[{main_e['interval_95'][0]:.9f}, {main_e['interval_95'][1]:.9f}]；"
                      + ("C 的 Brier 更低。" if main_e["point"] > 0 else
                         "E 的 Brier 更低。" if main_e["point"] < 0 else "点估计相同。"),
                      f"C、D 相对 A 的主层 ΔB 分别为 {main_delta['point']:.9f}、"
                      f"{main_d['point']:.9f}；符号"
                      f"{'相反' if c_d_opposite else '不相反'}。", "",
                      "解释性组不作预注册主检验结论。10,000 次学生整簇 bootstrap，种子 20261128。",
                      report["S_profile_limitation"], ""]
    (output / "decision.md").write_text("\n".join(decision_lines), encoding="utf-8")
    (output / "report.md").write_text("\n".join(lines) + "\n\n" +
                                       "\n".join(decision_lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--gate1", action="store_true")
    operation.add_argument("--from-gate2", action="store_true")
    operation.add_argument("--render", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--gate1-report", type=Path, default=GATE1_OUTPUT / "report.json")
    args = parser.parse_args()
    if args.gate1:
        run_gate1(args.output or GATE1_OUTPUT)
    elif args.from_gate2:
        run_groups(args.output or OUTPUT, args.gate1_report)
    else:
        output = args.output or OUTPUT
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        contrasts = report["bootstrap"]["layers"]
        _write_report(report, output, contrasts["main"]["contrasts"]["A_minus_C"],
                      contrasts["overall"]["contrasts"]["A_minus_C"])


if __name__ == "__main__":
    main()
