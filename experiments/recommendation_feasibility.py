"""Read-only Module ⑤ catalog and decision-pool feasibility audit.

Run with ``python -m experiments.recommendation_feasibility``.  This module
does not construct a state, rank a question, or run a recommendation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import random
import sys
from collections import Counter, defaultdict
from itertools import groupby
from pathlib import Path
from statistics import median
from time import perf_counter

from src.data.xes_loader import iter_xes_events
from src.paths import PROJECT_ROOT, TRAIN_FILE


SEED = 20261128
TRAIN_FOLDS = {0, 1}
EVALUATION_FOLDS = {2, 3}
OUTPUT = PROJECT_ROOT / "experiments/results/recommendation/feasibility"
BOUNDARY_AUDIT = PROJECT_ROOT / "experiments/results/evidence_v1/boundary_audit.json"
PROTOCOL = PROJECT_ROOT / "PROTOCOL_RECOMMENDATION.md"
SPLITS = PROJECT_ROOT / "experiments/results/splits/folds.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _quantile(values: list[int], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    left = int(position)
    return ordered[left] + (ordered[min(left + 1, len(ordered) - 1)] - ordered[left]) * (position - left)


def _distribution(values: list[int]) -> dict:
    if not values:
        raise ValueError("cannot summarize empty candidate pool")
    return {"minimum": min(values), "p05": _quantile(values, 0.05),
            "p25": _quantile(values, 0.25), "median": median(values),
            "p75": _quantile(values, 0.75), "p95": _quantile(values, 0.95),
            "maximum": max(values), "below_5": sum(value < 5 for value in values),
            "below_50": sum(value < 50 for value in values)}


def _alias_claims() -> dict[str, str]:
    audit = json.loads(BOUNDARY_AUDIT.read_text(encoding="utf-8"))
    claims = {row["alias_position_id"]: row["logical_event_id"]
              for row in audit["aliases"]}
    if len(claims) != audit["counts"]["boundary_aliases"]:
        raise AssertionError("frozen boundary alias audit contains duplicate physical IDs")
    return claims


def _catalog(claims: dict[str, str]) -> tuple[dict, dict]:
    start = perf_counter()
    question_kc_sets: dict[int, Counter] = defaultdict(Counter)
    q_count = Counter()
    q_correct = Counter()
    kc_count = Counter()
    kc_correct = Counter()
    physical = logical = aliases = 0
    student_ids = set()
    for event in iter_xes_events(TRAIN_FILE, folds=TRAIN_FOLDS):
        physical += 1
        student_ids.add(event.student_id)
        if event.event_id in claims:
            aliases += 1
            continue
        logical += 1
        kc_set = tuple(sorted(event.knowledge_point_ids))
        question_kc_sets[event.question_id][kc_set] += 1
        q_count[event.question_id] += 1
        q_correct[event.question_id] += event.correct
        for kc in event.knowledge_point_ids:
            kc_count[kc] += 1
            kc_correct[kc] += event.correct
    if aliases != 65:
        raise AssertionError(f"Fold 0-1 alias count changed: {aliases}")
    if not q_count:
        raise ValueError("no Fold 0-1 training questions")
    mapping = {}
    conflict_questions = []
    conflicting_observations = 0
    for qid, sets in question_kc_sets.items():
        chosen = min(sets, key=lambda item: (-sets[item], item))
        mapping[qid] = chosen
        if len(sets) > 1:
            conflict_questions.append(qid)
            conflicting_observations += sum(sets.values()) - sets[chosen]
    difficulties = {}
    fallback = []
    for qid, count in q_count.items():
        if count >= 20:
            difficulties[qid] = q_correct[qid] / count
        else:
            fallback.append(qid)
            difficulties[qid] = sum(kc_correct[kc] / kc_count[kc]
                                    for kc in mapping[qid]) / len(mapping[qid])
    bins = [0] * 10
    for value in difficulties.values():
        if not 0 <= value <= 1:
            raise AssertionError("training difficulty escaped [0,1]")
        bins[min(9, int(value * 10))] += 1
    catalog_kcs = {kc for group in mapping.values() for kc in group}
    result = {
        "training_folds": [0, 1], "training_students": len(student_ids),
        "physical_events": physical, "logical_events_after_valid_alias_folding": logical,
        "valid_boundary_aliases_folded": aliases,
        "questions": len(mapping), "mapped_kcs": len(catalog_kcs),
        "mapped_kc_ids": sorted(catalog_kcs),
        "questions_with_multiple_kc_sets": len(conflict_questions),
        "conflict_question_ids": sorted(conflict_questions),
        "observations_disagreeing_with_modal_kc_set": conflicting_observations,
        "questions_with_at_least_20_training_observations": sum(n >= 20 for n in q_count.values()),
        "questions_using_kc_difficulty_fallback": len(fallback),
        "difficulty_fallback_question_ids": sorted(fallback),
        "training_question_observation_count": _distribution(list(q_count.values())),
        "difficulty_bins": [{"interval": f"[{i / 10:.1f},{(i + 1) / 10:.1f}{']' if i == 9 else ')'}",
                             "questions": bins[i], "fraction": bins[i] / len(mapping)}
                            for i in range(10)],
        "build_seconds": perf_counter() - start,
    }
    if sum(bins) != len(mapping):
        raise AssertionError("difficulty bin counts do not reconstruct catalog")
    return result, mapping


def _evaluation_frame(claims: dict[str, str], catalog_kcs: set[int]) -> tuple[dict, list[tuple[int, int]]]:
    start = perf_counter()
    physical = logical = aliases = 0
    eval_kcs = set()
    kc_observations = covered_kc_observations = 0
    eligible = []
    student_count = 0
    seen_students = set()
    for uid, source in groupby(iter_xes_events(TRAIN_FILE, folds=EVALUATION_FOLDS),
                               key=lambda event: event.student_id):
        if uid in seen_students:
            raise ValueError(f"noncontiguous Fold 2-3 student {uid}")
        seen_students.add(uid)
        student_count += 1
        length = 0
        for event in source:
            physical += 1
            if event.event_id in claims:
                aliases += 1
                continue
            logical += 1
            length += 1
            eval_kcs.update(event.knowledge_point_ids)
            kc_observations += len(event.knowledge_point_ids)
            covered_kc_observations += sum(kc in catalog_kcs
                                           for kc in event.knowledge_point_ids)
        if length - 200 >= 25:
            eligible.append((uid, length))
    if aliases != 56:
        raise AssertionError(f"Fold 2-3 alias count changed: {aliases}")
    missing = sorted(eval_kcs - catalog_kcs)
    frame = {
        "evaluation_folds": [2, 3], "students": student_count,
        "physical_events": physical,
        "logical_events_after_valid_alias_folding": logical,
        "valid_boundary_aliases_folded": aliases,
        "distinct_historical_kcs": len(eval_kcs),
        "historical_kc_ids": sorted(eval_kcs),
        "covered_historical_kcs": len(eval_kcs & catalog_kcs),
        "missing_historical_kc_ids": missing,
        "unique_kc_coverage": len(eval_kcs & catalog_kcs) / len(eval_kcs),
        "kc_observation_count": kc_observations,
        "covered_kc_observation_count": covered_kc_observations,
        "event_weighted_kc_coverage_supplement": covered_kc_observations / kc_observations,
        "students_with_at_least_25_positions_at_or_after_200": len(eligible),
        "eligible_position_count": sum(length - 200 for _, length in eligible),
        "parse_seconds": perf_counter() - start,
    }
    return frame, eligible


def _sample_pools(claims: dict[str, str], mapping: dict,
                  eligible: list[tuple[int, int]]) -> dict:
    if len(eligible) < 200:
        return {"passed_sampling": False, "reason": "fewer than 200 eligible students",
                "selected_students": [], "decision_points": [],
                "candidate_filter_seconds": None}
    rng = random.Random(SEED)
    lengths = dict(eligible)
    selected_uids = sorted(rng.sample([uid for uid, _ in eligible], 200))
    selected_positions = {uid: set(rng.sample(range(200, lengths[uid]), 25))
                          for uid in selected_uids}
    catalog_questions = sorted(mapping)
    points = []
    filter_seconds = 0.0
    seen = set()
    for uid, source in groupby(iter_xes_events(
            TRAIN_FILE, student_ids=set(selected_uids), folds=EVALUATION_FOLDS),
            key=lambda event: event.student_id):
        if uid in seen:
            raise ValueError(f"noncontiguous selected evaluation student {uid}")
        seen.add(uid)
        answered = set()
        index = 0
        for event in source:
            if event.event_id in claims:
                continue
            if index in selected_positions[uid]:
                start = perf_counter()
                candidate_count = len([qid for qid in catalog_questions
                                       if qid not in answered])
                filter_seconds += perf_counter() - start
                points.append({"student_id": uid, "sequence_index": index,
                               "event_id": event.event_id,
                               "question_id_at_probe": event.question_id,
                               "candidate_pool_before": len(catalog_questions),
                               "already_answered_catalog_questions":
                                   len(catalog_questions) - candidate_count,
                               "candidate_pool_after": candidate_count})
            answered.add(event.question_id)
            index += 1
        if index != lengths[uid]:
            raise AssertionError(f"selected student logical sequence changed: {uid}")
    if seen != set(selected_uids) or len(points) != 5_000:
        raise AssertionError("locked 200 x 25 decision point sample incomplete")
    if len({(row["student_id"], row["event_id"]) for row in points}) != 5_000:
        raise AssertionError("duplicate decision point sampled")
    after = [row["candidate_pool_after"] for row in points]
    excluded = [row["already_answered_catalog_questions"] for row in points]
    return {"passed_sampling": True,
            "seed": SEED,
            "selected_students": selected_uids,
            "selected_student_count": len(selected_uids),
            "points_per_student": 25,
            "decision_point_count": len(points),
            "decision_points": points,
            "candidate_pool_before_distribution": _distribution(
                [len(catalog_questions)] * len(points)),
            "already_answered_catalog_questions_distribution": _distribution(excluded),
            "candidate_pool_after_distribution": _distribution(after),
            "candidate_filter_seconds": filter_seconds,
            "candidate_filter_seconds_per_point": filter_seconds / len(points)}


def _predicate_audit() -> dict:
    """Human-reviewed executable thresholds, recorded as a manifest."""
    checks = {
        "student_sample": "eligible_students>=200; sample exactly 200 without replacement",
        "positions_per_student": "eligible_positions>=25; sample exactly 25 each",
        "total_decision_points": "unique (student_id,event_id) count == 5000",
        "warmup_position": "zero-based cumulative logical index >= 200",
        "catalog_difficulty_fallback": "n_q < 20 uses mean training KC correct rate",
        "top_k": "candidate count >= 5; select exactly 5",
        "ability_band": "0.6 <= predicted correct <= 0.8",
        "weak_kcs": "three lowest prior mastery KCs or all if fewer than three",
        "difficulty_target": "sort by abs(training difficulty - 0.7)",
        "eight_methods": "four state providers plus four independent baselines",
        "main_relative_churn": "R >= 0.10 and student-cluster CI lower > 0",
        "ability_noninferiority": "upper 95% CI for D < 0.02",
        "random_control": "E-minus-C churn 95% CI contains zero triggers fixed explanation",
        "no_value_stop": "R < 0.05 or denominator zero closes Module ⑤",
        "kc_coverage": "unique Fold 2-3 KC coverage >= 0.95",
        "candidate_median": "median candidate pool after prior-question exclusion >= 50",
        "minimum_pool": "all candidate pools >= 5",
        "runtime": "T_train + 8*T_eval + 320*T_filter <= 7200 seconds",
        "cluster_bootstrap": "10000 whole-student resamples; seed 20261128",
    }
    protocol = PROTOCOL.read_text(encoding="utf-8")
    required_literals = ["R≥0.10", "D", "0.02", "R<0.05", "0.95",
                         "median(|C_d|)≥50", "T̂≤7200", "10,000", "20261128"]
    missing = [literal for literal in required_literals if literal not in protocol]
    return {"reviewed_predicate_count": len(checks), "predicates": checks,
            "required_literals_missing": missing,
            "ambiguous_thresholds": [],
            "passed": not missing}


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing feasibility result preserved: {output}")
    if not PROTOCOL.is_file():
        raise FileNotFoundError("freeze PROTOCOL_RECOMMENDATION.md before feasibility")
    claims = _alias_claims()
    catalog, mapping = _catalog(claims)
    evaluation, eligible = _evaluation_frame(claims, set(catalog["mapped_kc_ids"]))
    pools = _sample_pools(claims, mapping, eligible)
    t_train = catalog["build_seconds"]
    t_eval = evaluation["parse_seconds"]
    t_filter = pools["candidate_filter_seconds"]
    estimate = (t_train + 8 * t_eval + 320 * t_filter
                if t_filter is not None else None)
    predicates = _predicate_audit()
    pool_distribution = pools.get("candidate_pool_after_distribution")
    filter_text = f"{t_filter:.3f}s" if t_filter is not None else "不可估"
    estimate_text = f"{estimate:.3f}s" if estimate is not None else "不可估"
    estimate_minutes = f"{estimate / 60:.2f} 分钟" if estimate is not None else "不可估"
    gates = {
        "1_unique_kc_coverage": {
            "passed": evaluation["unique_kc_coverage"] >= 0.95,
            "observed": evaluation["unique_kc_coverage"],
            "threshold": 0.95,
            "missing_kc_ids": evaluation["missing_historical_kc_ids"]},
        "2_candidate_pool": {
            "passed": bool(pool_distribution and pools["passed_sampling"] and
                           pool_distribution["median"] >= 50 and
                           pool_distribution["minimum"] >= 5),
            "median": pool_distribution["median"] if pool_distribution else None,
            "minimum": pool_distribution["minimum"] if pool_distribution else None,
            "median_threshold": 50, "top_k_minimum": 5,
            "selected_decision_points": pools.get("decision_point_count", 0)},
        "3_runtime_estimate": {
            "passed": estimate is not None and estimate <= 7200,
            "estimate_seconds": estimate, "threshold_seconds": 7200,
            "method_decision_combinations": 5_000 * 8,
            "before_after_list_constructions": 5_000 * 8 * 2,
            "train_catalog_build_seconds": t_train,
            "evaluation_stream_parse_seconds": t_eval,
            "five_thousand_candidate_traversals_seconds": t_filter,
            "formula": "T_train + 8*T_eval + 16*20*T_filter",
            "headroom_multiplier": 20,
            "conditional_limit": "No ranker or state replay was run; estimate is not measured recommendation runtime."},
        "4_executable_thresholds": predicates,
    }
    report = {
        "task": "Module ⑤ first-stage protocol feasibility only",
        "protocol": str(PROTOCOL), "protocol_sha256": _sha256(PROTOCOL),
        "source_file": str(TRAIN_FILE),
        "source_sha256": _sha256(TRAIN_FILE),
        "split_file": str(SPLITS), "split_sha256": _sha256(SPLITS),
        "boundary_audit": str(BOUNDARY_AUDIT),
        "boundary_audit_sha256": _sha256(BOUNDARY_AUDIT),
        "seed": SEED,
        "catalog": catalog,
        "evaluation": evaluation,
        "sample_and_candidate_pools": pools,
        "runtime_environment": {"python": sys.version, "platform": platform.platform(),
                                "logical_cpu_count": os.cpu_count()},
        "gates": gates,
        "all_gates_passed": all(row["passed"] for row in gates.values()),
        "recommendations_executed": 0,
        "ranker_implemented": False,
        "scoring_function_implemented": False,
        "test_fold_used": False,
    }
    output.mkdir(parents=True)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    missing = evaluation["missing_historical_kc_ids"]
    difficulty = catalog["difficulty_bins"]
    lines = ["# 模块⑤第一阶段：协议可行性", "",
             "只构建 Fold 0—1 训练题库与难度，Fold 2—3 仅供覆盖和决策点核查；"
             "没有构建状态、ranker、打分函数或推荐。", "",
             "## 题库与 KC", "",
             f"训练学生 {catalog['training_students']:,}，逻辑题目事件 "
             f"{catalog['logical_events_after_valid_alias_folding']:,}；"
             f"题目 {catalog['questions']:,}，映射 KC {catalog['mapped_kcs']:,}。",
             f"训练内多 KC 集合映射冲突题 {catalog['questions_with_multiple_kc_sets']:,}；"
             f"低于 20 次而使用 KC 均值回退的题 {catalog['questions_using_kc_difficulty_fallback']:,}。",
             f"Fold 2—3 历史 KC {evaluation['distinct_historical_kcs']:,}，"
             f"覆盖 {evaluation['covered_historical_kcs']:,}，"
             f"覆盖率 {evaluation['unique_kc_coverage']:.6%}；"
             f"未覆盖 KC：{missing if missing else '无'}。", "",
             "## 候选池", "",
             f"符合预热和每人 25 点的学生 {len(eligible):,}；"
             f"抽中 {pools.get('selected_student_count', 0):,} 名、"
             f"{pools.get('decision_point_count', 0):,} 点。"]
    if pool_distribution:
        lines.extend([
            f"排除前每点 {catalog['questions']:,} 题；排除后中位 "
            f"{pool_distribution['median']:g}，最小 {pool_distribution['minimum']}，"
            f"P5 {pool_distribution['p05']:g}、P25 {pool_distribution['p25']:g}、"
            f"P75 {pool_distribution['p75']:g}、P95 {pool_distribution['p95']:g}、"
            f"最大 {pool_distribution['maximum']}；"
            f"少于 5 题 {pool_distribution['below_5']} 点、"
            f"少于 50 题 {pool_distribution['below_50']} 点。"])
    lines.extend(["", "## 题目难度分布", "",
                  "难度代理为训练题目经验正确率；题目观察不足 20 时用所属 KC 训练均值。",
                  "", "| 正确率区间 | 题目数 | 占题库 |", "| --- | ---: | ---: |"])
    for row in difficulty:
        lines.append(f"| {row['interval']} | {row['questions']:,} | {row['fraction']:.4%} |")
    lines.extend(["", "## 5,000 点 × 8 组合的条件性运行时估算", "",
                  "8 组合＝四档状态方法加四项独立基线；每组扰动前后各需一次列表，"
                  "总计 40,000 点×方案、80,000 次候选遍历/排序。",
                  f"实测 T_train={t_train:.3f}s，T_eval={t_eval:.3f}s，"
                  f"T_filter={filter_text}。",
                  f"按先验冻结的 T̂=T_train+8×T_eval+16×20×T_filter，"
                  f"估算 {estimate_text}（{estimate_minutes}）。",
                  "该式含 20 倍状态更新、逐 KC 访问、打分与排序余量；"
                  "本阶段未执行 ranker，故不是实际推荐耗时保证。", "",
                  "## 四道可行性门", "",
                  "| 门 | 实测 / 核查 | 判据 | 结果 |", "| --- | --- | --- | --- |",
                  f"| 1 KC 覆盖 | {evaluation['covered_historical_kcs']}/"
                  f"{evaluation['distinct_historical_kcs']} = "
                  f"{evaluation['unique_kc_coverage']:.6%} | ≥95%，逐个列缺失 KC | "
                  f"{'通过' if gates['1_unique_kc_coverage']['passed'] else '未通过'} |",
                  f"| 2 候选池 | 中位 {pool_distribution['median'] if pool_distribution else '不可估'}；"
                  f"最小 {pool_distribution['minimum'] if pool_distribution else '不可估'} | "
                  f"中位 ≥50 且每点 ≥5 | "
                  f"{'通过' if gates['2_candidate_pool']['passed'] else '未通过'} |",
                  f"| 3 时间 | {estimate_text} | ≤7200s | "
                  f"{'通过' if gates['3_runtime_estimate']['passed'] else '未通过'} |",
                  f"| 4 协议 | 人工核对 {predicates['reviewed_predicate_count']} 条判据；"
                  f"脚本字面一致性缺失 {len(predicates['required_literals_missing'])} | "
                  f"每个阈值可执行、无“视情况” | "
                  f"{'通过' if gates['4_executable_thresholds']['passed'] else '未通过'} |",
                  "", "若任何门未通过，本阶段只报告并停下；不改 k、样本量或阈值，"
                  "不启动推荐。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"catalog_questions": catalog["questions"],
                      "catalog_kcs": catalog["mapped_kcs"],
                      "evaluation_kc_coverage": evaluation["unique_kc_coverage"],
                      "candidate_pool_after": pool_distribution,
                      "runtime_estimate_seconds": estimate,
                      "gates": {key: value["passed"] for key, value in gates.items()}},
                     ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
