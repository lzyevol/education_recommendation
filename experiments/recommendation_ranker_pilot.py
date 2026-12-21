"""Module ⑤ 100-point refit-only ranker degeneration pilot.

Run as ``python -m experiments.recommendation_ranker_pilot``.  It performs
only the two preregistered pre-churn gates and the KC concentration observation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import groupby
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.xes_loader import iter_xes_events
from src.knowledge.estimator import BKTParameters, update
from src.paths import PROJECT_ROOT, TRAIN_FILE
from src.recommendation.recommender import QuestionItem, rank_with_scores


SEED = 20261128
OUTPUT = PROJECT_ROOT / "experiments/results/recommendation/ranker_pilot"
FEASIBILITY = PROJECT_ROOT / "experiments/results/recommendation/feasibility/report.json"
REFIT = PROJECT_ROOT / "experiments/results/bkt_refit_full/report.json"
SPLITS = PROJECT_ROOT / "experiments/results/splits/folds.json"
PROTOCOL = PROJECT_ROOT / "PROTOCOL_RECOMMENDATION.md"
WORK_ORDER = PROJECT_ROOT / "WORK_ORDER_RECOMMENDATION.md"
BOUNDARY_AUDIT = PROJECT_ROOT / "experiments/results/evidence_v1/boundary_audit.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _aliases() -> dict[str, str]:
    audit = json.loads(BOUNDARY_AUDIT.read_text(encoding="utf-8"))
    claims = {row["alias_position_id"]: row["logical_event_id"]
              for row in audit["aliases"]}
    if len(claims) != audit["counts"]["boundary_aliases"]:
        raise AssertionError("frozen alias ledger has duplicate IDs")
    return claims


def _question_items(claims: dict[str, str], expected: dict) -> list[QuestionItem]:
    counts = Counter()
    correct = Counter()
    kc_counts = Counter()
    kc_correct = Counter()
    kc_sets = defaultdict(Counter)
    alias_count = 0
    for event in iter_xes_events(TRAIN_FILE, folds={0, 1}):
        if event.event_id in claims:
            alias_count += 1
            continue
        counts[event.question_id] += 1
        correct[event.question_id] += event.correct
        kc_sets[event.question_id][tuple(sorted(event.knowledge_point_ids))] += 1
        for kc in event.knowledge_point_ids:
            kc_counts[kc] += 1
            kc_correct[kc] += event.correct
    if alias_count != 65:
        raise AssertionError(f"training alias count changed: {alias_count}")
    items = []
    fallback = 0
    conflict = 0
    for item_id in sorted(counts):
        groups = kc_sets[item_id]
        kcs = min(groups, key=lambda group: (-groups[group], group))
        conflict += len(groups) > 1
        if counts[item_id] >= 20:
            difficulty = correct[item_id] / counts[item_id]
        else:
            fallback += 1
            difficulty = mean(kc_correct[kc] / kc_counts[kc] for kc in kcs)
        items.append(QuestionItem(item_id, kcs, difficulty))
    if (len(items) != expected["questions"] or
            len({kc for item in items for kc in item.knowledge_point_ids}) !=
            expected["mapped_kcs"] or
            fallback != expected["questions_using_kc_difficulty_fallback"] or
            conflict != expected["questions_with_multiple_kc_sets"]):
        raise AssertionError("pilot catalog differs from frozen feasibility catalog")
    bins = [0] * 10
    for item in items:
        bins[min(9, int(item.difficulty * 10))] += 1
    if bins != [row["questions"] for row in expected["difficulty_bins"]]:
        raise AssertionError("pilot training difficulty bins changed")
    return items


def _outer_params(selected_uids: set[int], feasibility: dict) -> dict[int, BKTParameters]:
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    refit = json.loads(REFIT.read_text(encoding="utf-8"))
    if (_sha256(SPLITS) != feasibility["split_sha256"] or
            refit["split_sha256"] != feasibility["split_sha256"] or
            refit["history_mode"] != "full"):
        raise AssertionError("full refit split or history protocol changed")
    params_by_fold = {row["outer_fold"]: BKTParameters(
        row["selected_l0"], 0.05, 0.20, row["selected_slip"])
        for row in refit["outer_parameters"]}
    selected = {}
    for outer in splits["outer_folds"]:
        fold = outer["fold"]
        for uid in outer["eval_student_ids"]:
            if uid not in selected_uids:
                continue
            if uid in selected:
                raise AssertionError(f"student assigned to multiple outer folds: {uid}")
            selected[uid] = (fold, params_by_fold[fold])
    if set(selected) != selected_uids:
        raise AssertionError(f"selected students absent from outer splits: {selected_uids - set(selected)}")
    return selected


def _record_at_point(uid: int, index: int, event_id: str, states: dict,
                     answered: set[int], items: list[QuestionItem],
                     params: BKTParameters, outer_fold: int,
                     expected_candidate_count: int) -> dict:
    mastery = {kc: state.mastery_probability for kc, state in states.items()}
    ordered = rank_with_scores(items, mastery, params, answered, k=5)
    if len(ordered) != expected_candidate_count or len(ordered) < 5:
        raise AssertionError(f"frozen candidate pool changed at {event_id}")
    top = ordered[:5]
    fifth_score = top[-1].score
    tie_count = sum(row.score >= fifth_score - 1e-6 for row in ordered) - 5
    if tie_count < 0:
        raise AssertionError("gate A tie count below zero")
    top_ids = {row.item.item_id for row in top}
    kcs = {kc for row in top for kc in row.item.knowledge_point_ids}
    common = set(top[0].item.knowledge_point_ids)
    for row in top[1:]:
        common.intersection_update(row.item.knowledge_point_ids)
    probe_kc = min(kcs)
    old_mastery = mastery.get(probe_kc, params.initial_mastery)
    new_mastery = min(1.0, old_mastery + 1e-4)
    perturbed = dict(mastery)
    perturbed[probe_kc] = new_mastery
    after = rank_with_scores(items, perturbed, params, answered, k=5)[:5]
    after_ids = {row.item.item_id for row in after}
    pseudo_churn = 1 - len(top_ids & after_ids) / 5
    if pseudo_churn not in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        # Floating values are compared to the exact integer-over-five form.
        if abs(pseudo_churn * 5 - round(pseudo_churn * 5)) > 1e-12:
            raise AssertionError("pseudo churn escaped 0.2 grid")
    return {
        "student_id": uid, "sequence_index": index, "event_id": event_id,
        "outer_fold": outer_fold,
        "candidate_pool_size": len(ordered),
        "fifth_primary_score": fifth_score,
        "near_fifth_not_selected_T_d": tie_count,
        "top5_item_ids": [row.item.item_id for row in top],
        "top5_primary_scores": [row.score for row in top],
        "top5_training_difficulties": [row.item.difficulty for row in top],
        "top5_distinct_kc_count": len(kcs),
        "top5_common_kc_ids": sorted(common),
        "top5_has_common_kc": bool(common),
        "probe_kc_id": probe_kc,
        "probe_old_mastery": old_mastery,
        "probe_new_mastery": new_mastery,
        "probe_actual_mastery_increase": new_mastery - old_mastery,
        "pseudo_top5_item_ids": [row.item.item_id for row in after],
        "pseudo_churn": pseudo_churn,
    }


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing ranker pilot preserved: {output}")
    if not PROTOCOL.is_file() or not WORK_ORDER.is_file():
        raise FileNotFoundError("freeze ranker protocol and second-stage work order first")
    protocol = PROTOCOL.read_text(encoding="utf-8")
    for marker in ("## 8. 第二阶段 ranker", "## 9. churn、100 点退化门", "中位数 ≥500",
                   "≥0.6"):
        if marker not in protocol:
            raise AssertionError(f"ranker gate missing before pilot: {marker}")
    started = perf_counter()
    feasibility = json.loads(FEASIBILITY.read_text(encoding="utf-8"))
    locked_points = feasibility["sample_and_candidate_pools"]["decision_points"]
    if len(locked_points) != 5000 or not feasibility["all_gates_passed"]:
        raise AssertionError("first-stage decision points or gates changed")
    chosen = random.Random(SEED).sample(locked_points, 100)
    selected_by_uid = defaultdict(dict)
    for row in chosen:
        selected_by_uid[row["student_id"]][row["sequence_index"]] = row
    selected_uids = set(selected_by_uid)
    claims = _aliases()
    catalog_started = perf_counter()
    items = _question_items(claims, feasibility["catalog"])
    catalog_seconds = perf_counter() - catalog_started
    outer = _outer_params(selected_uids, feasibility)
    points = []
    state_update_seconds = ranker_seconds = 0.0
    stream_started = perf_counter()
    seen = set()
    for uid, source in groupby(iter_xes_events(
            TRAIN_FILE, student_ids=selected_uids, folds={2, 3}),
            key=lambda event: event.student_id):
        if uid in seen:
            raise ValueError(f"noncontiguous selected student {uid}")
        seen.add(uid)
        outer_fold, params = outer[uid]
        states = {}
        answered = set()
        index = 0
        for event in source:
            if event.event_id in claims:
                continue
            selected = selected_by_uid[uid].get(index)
            if selected is not None:
                if selected["event_id"] != event.event_id:
                    raise AssertionError(f"locked decision event changed: {uid}/{index}")
                t0 = perf_counter()
                points.append(_record_at_point(
                    uid, index, event.event_id, states, answered, items, params,
                    outer_fold, selected["candidate_pool_after"]))
                ranker_seconds += perf_counter() - t0
                print(f"Ranker pilot {len(points)}/100", flush=True)
            t0 = perf_counter()
            for observation in KCObservation.from_learning_event(event):
                kc = observation.knowledge_point_id
                prior = states.get(kc) or KnowledgeState(uid, kc, params.initial_mastery)
                states[kc] = update(observation, prior, params).state
            state_update_seconds += perf_counter() - t0
            answered.add(event.question_id)
            index += 1
    stream_seconds = perf_counter() - stream_started
    if seen != selected_uids or len(points) != 100:
        raise AssertionError("pilot did not cover every locked selected decision point")
    tie_values = sorted(row["near_fifth_not_selected_T_d"] for row in points)
    pseudo_values = sorted(row["pseudo_churn"] for row in points)
    kc_values = [row["top5_distinct_kc_count"] for row in points]
    common_count = sum(row["top5_has_common_kc"] for row in points)
    a_median = median(tie_values)
    b_median = median(pseudo_values)
    gate_a = {"T_d_median": a_median,
              "T_d_p90_nearest_rank": tie_values[89],
              "threshold": 500,
              "triggered": a_median >= 500,
              "passed": a_median < 500}
    gate_b = {"pseudo_churn_median": b_median,
              "threshold": 0.6,
              "triggered": b_median >= 0.6,
              "passed": b_median < 0.6,
              "probe_actual_delta_below_1e_4_count": sum(
                  row["probe_actual_mastery_increase"] < 1e-4 - 1e-15
                  for row in points),
              "probe_actual_delta_min": min(
                  row["probe_actual_mastery_increase"] for row in points),
              "probe_actual_delta_median": median(
                  row["probe_actual_mastery_increase"] for row in points)}
    observation = {"distinct_kc_count_median": median(kc_values),
                   "distinct_kc_count_mean": mean(kc_values),
                   "distinct_kc_count_min": min(kc_values),
                   "distinct_kc_count_distribution": dict(sorted(Counter(kc_values).items())),
                   "top5_common_kc_count": common_count,
                   "top5_common_kc_rate": common_count / len(points),
                   "cap_may_be_considered": common_count / len(points) > 0.30,
                   "default_cap": None}
    elapsed = perf_counter() - started
    report = {
        "task": "Module ⑤ second-stage pre-churn 100-point refit ranker pilot",
        "protocol": str(PROTOCOL), "protocol_sha256": _sha256(PROTOCOL),
        "work_order": str(WORK_ORDER), "work_order_sha256": _sha256(WORK_ORDER),
        "feasibility_file": str(FEASIBILITY),
        "feasibility_sha256": _sha256(FEASIBILITY),
        "refit_file": str(REFIT), "refit_sha256": _sha256(REFIT),
        "split_file": str(SPLITS), "split_sha256": _sha256(SPLITS),
        "seed": SEED,
        "folds": [2, 3],
        "ranker": "primary score=-abs(mean KC BKT predict - 0.7); exact ties by abs(training difficulty - 0.7), then item_id",
        "sample_count": len(points),
        "sampled_point_ids": [{"student_id": row["student_id"],
                               "sequence_index": row["sequence_index"],
                               "event_id": row["event_id"]} for row in chosen],
        "sampled_student_count": len(selected_uids),
        "gate_A": gate_a, "gate_B": gate_b,
        "kc_concentration_observation": observation,
        "timing": {"hundred_point_end_to_end_seconds": elapsed,
                   "catalog_build_seconds": catalog_seconds,
                   "selected_student_stream_seconds": stream_seconds,
                   "state_update_seconds_within_stream": state_update_seconds,
                   "ranker_and_pseudo_sort_seconds_within_stream": ranker_seconds,
                   "naive_refit_5000_seconds": elapsed * 50,
                   "four_provider_5000_seconds_conservative": elapsed * 50 * 4,
                   "first_stage_estimate_superseded": True,
                   "limitation": "Only refit was executed; E prefix replay and other providers were not timed."},
        "pilot_points": points,
        "real_correct_zero_injections_executed": 0,
        "main_churn_executed": False,
        "stop_before_main_churn": gate_a["triggered"] or gate_b["triggered"],
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 模块⑤ ranker 100 点退化试点", "",
             "按 `WORK_ORDER_RECOMMENDATION.md` §§1—§3；只用 Fold 2—3 折外 full refit，"
             "不运行真实 `correct=0` 注入或 5,000 点主 churn。", "",
             f"试点：{len(points)} 点、{len(selected_uids)} 名学生；"
             f"训练题库 {len(items):,} 题；每点候选池与第一阶段锁定记录一致。", "",
             "| 门 | 统计值 | 触发阈值 | 结果 |", "| --- | --- | --- | --- |",
             f"| A 近分并列 | `T_d` 中位 {a_median:g}，P90 {tie_values[89]} | "
             f"中位 ≥500 | {'触发，停机' if gate_a['triggered'] else '通过'} |",
             f"| B 1e-4 伪扰动 | churn 中位 {b_median:g} | "
             f"中位 ≥0.6 | {'触发，停机' if gate_b['triggered'] else '通过'} |", "",
             f"门 B 探针实际掌握率增加低于 1e-4 的点："
             f"{gate_b['probe_actual_delta_below_1e_4_count']}/100；"
             f"最小 {gate_b['probe_actual_delta_min']:.12g}，"
             f"中位 {gate_b['probe_actual_delta_median']:.12g}。", "",
             "## KC 集中度观察项", "",
             f"top-5 不同 KC 数：中位 {observation['distinct_kc_count_median']:g}，"
             f"均值 {observation['distinct_kc_count_mean']:.4f}，"
             f"最小 {observation['distinct_kc_count_min']}；"
             f"五题共同 KC {common_count}/100 = {common_count / 100:.2%}。",
             f"是否达到允许讨论每 KC 上限的 >30% 条件："
             f"{'是' if observation['cap_may_be_considered'] else '否'}；"
             "本试点未改变默认无上限配方。", "",
             "## 实测耗时", "",
             f"100 点端到端 {elapsed:.3f}s；题库构建 {catalog_seconds:.3f}s，"
             f"所选学生数据流 {stream_seconds:.3f}s，"
             f"其中状态更新 {state_update_seconds:.3f}s、ranker 与伪扰动排序 "
             f"{ranker_seconds:.3f}s。",
             f"朴素线性外推 refit 5,000 点 {elapsed * 50:.3f}s；"
             f"四档按 4 倍保守外推 {elapsed * 200:.3f}s。"
             "仅 refit 实测，E 前缀重放未实测。第一阶段代理估算由此替代，"
             "不能把该外推称为主实验真实耗时。", "",
             "若任一退化门触发，先修改并冻结 ranker，再重跑两门；"
             "不得直接运行真实 churn。", ""]
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"sample_count": len(points), "students": len(selected_uids),
                      "gate_A": gate_a, "gate_B": gate_b,
                      "kc_observation": observation,
                      "timing_seconds": elapsed,
                      "stop_before_main_churn": report["stop_before_main_churn"]},
                     ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
