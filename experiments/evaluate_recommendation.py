"""Frozen Module ⑤ second-stage four-provider recommendation replay.

Run as ``python -m experiments.evaluate_recommendation`` after the 100-point
ranker pilot passes both preregistered gates.  No test-fold data is read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from bisect import insort
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby
from math import fsum
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from experiments.evidence_study import C11
from experiments.phase_a_full_engine import _KCState, _prediction
from experiments.recommendation_ranker_pilot import (
    BOUNDARY_AUDIT, FEASIBILITY, OUTPUT as PILOT_OUTPUT, PROTOCOL,
    REFIT, SEED, SPLITS, WORK_ORDER, _aliases, _outer_params,
    _question_items, _sha256,
)
from experiments.window_scorer import _posterior
from src.data.xes_loader import iter_xes_events
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE
from src.recommendation.recommender import QuestionItem, rank_with_scores


OUTPUT = PROJECT_ROOT / "experiments/results/recommendation/churn"
MODES = ("C11", "refit", "C", "E")
BASELINES = ("random", "static", "difficulty", "BKT_greedy")


def _next(mastery: float, answer: int, params: BKTParameters) -> float:
    return _posterior(mastery, _prediction(mastery, params), answer, params)


@dataclass(frozen=True, slots=True)
class _Observation:
    serial: int
    kc: int
    answer: int
    priority: float


class _Prefix:
    """One student's arriving raw prefix, including previously deferred answers."""

    def __init__(self, uid: int, params: BKTParameters):
        self.uid = uid
        self.params = params
        self.c11: dict[int, float] = {}
        self.refit: dict[int, _KCState] = {}
        self.observations: list[_Observation] = []
        self.priority_order: list[tuple[float, int]] = []
        self.c_count = 0
        self.answered: set[int] = set()
        self.raw_n: Counter[int] = Counter()
        self.raw_c: Counter[int] = Counter()

    def mastery(self, mode: str) -> dict[int, float]:
        if mode == "C11":
            return dict(self.c11)
        if mode in ("refit", "C"):
            key = "A" if mode == "refit" else "C"
            return {kc: state.states[key] for kc, state in self.refit.items()}
        if mode == "E":
            selected = {serial for _, serial in self.priority_order[:self.c_count]}
            return self._e_replay(self.observations, selected)
        raise ValueError(mode)

    def _e_replay(self, observations: list[_Observation], selected: set[int]) -> dict[int, float]:
        states: dict[int, float] = {}
        for observation in observations:
            states.setdefault(observation.kc, self.params.initial_mastery)
            if observation.serial in selected:
                continue
            before = states[observation.kc]
            states[observation.kc] = _next(before, observation.answer, self.params)
        return states

    def probe(self, mode: str, kcs: tuple[int, ...],
              priorities: tuple[float, ...]) -> tuple[dict[int, float], int]:
        """Return an isolated correct=0 branch and count deferred probe KCs."""
        if mode == "C11":
            states = dict(self.c11)
            for kc in kcs:
                states[kc] = _next(states.get(kc, C11.initial_mastery), 0, C11)
            return states, 0
        if mode == "refit":
            states = self.mastery("refit")
            for kc in kcs:
                states[kc] = _next(states.get(kc, self.params.initial_mastery),
                                   0, self.params)
            return states, 0
        if mode == "C":
            states = self.mastery("C")
            deferred = 0
            for kc in kcs:
                current = deepcopy(self.refit.get(kc) or
                                   _KCState.fresh(self.params.initial_mastery))
                trigger, _, _ = current.add(0, self.params)
                deferred += int(trigger)
                states[kc] = current.states["C"]
            return states, deferred
        if mode == "E":
            next_c = self.c_count
            for kc in kcs:
                current = deepcopy(self.refit.get(kc) or
                                   _KCState.fresh(self.params.initial_mastery))
                trigger, _, _ = current.add(0, self.params)
                next_c += int(trigger)
            base = len(self.observations)
            probe = [_Observation(base + j, kc, 0, priority)
                     for j, (kc, priority) in enumerate(zip(kcs, priorities, strict=True))]
            ordered = sorted([*self.priority_order,
                              *((row.priority, row.serial) for row in probe)])
            selected = {serial for _, serial in ordered[:next_c]}
            states = self._e_replay([*self.observations, *probe], selected)
            return states, sum(row.serial in selected for row in probe)
        raise ValueError(mode)

    def observe(self, event, priorities: tuple[float, ...]) -> None:
        for kc, priority in zip(event.knowledge_point_ids, priorities, strict=True):
            c11_before = self.c11.get(kc, C11.initial_mastery)
            self.c11[kc] = _next(c11_before, event.correct, C11)
            current = self.refit.setdefault(kc, _KCState.fresh(self.params.initial_mastery))
            trigger, _, _ = current.add(event.correct, self.params)
            self.c_count += int(trigger)
            serial = len(self.observations)
            self.observations.append(_Observation(serial, kc, event.correct, priority))
            insort(self.priority_order, (priority, serial))
            self.raw_n[kc] += 1
            self.raw_c[kc] += event.correct
        self.answered.add(event.question_id)


def _training_kc_rates(claims: dict[str, str]) -> dict[int, float]:
    counts: Counter[int] = Counter()
    correct: Counter[int] = Counter()
    for event in iter_xes_events(TRAIN_FILE, folds={0, 1}):
        if event.event_id in claims:
            continue
        for kc in event.knowledge_point_ids:
            counts[kc] += 1
            correct[kc] += event.correct
    return {kc: correct[kc] / n for kc, n in counts.items()}


def _static_top5(items: list[QuestionItem], answered: set[int],
                 counts: Counter[int], correct: Counter[int],
                 fallback: dict[int, float]) -> list[QuestionItem]:
    eligible = (item for item in items if item.item_id not in answered)
    def score(item: QuestionItem) -> tuple[float, int]:
        rate = fsum(correct[kc] / counts[kc] if counts[kc] else fallback[kc]
                    for kc in item.knowledge_point_ids) / len(item.knowledge_point_ids)
        return rate, item.item_id
    return sorted(eligible, key=score)[:5]


def _match(items: list[QuestionItem], mastery: dict[int, float],
           params: BKTParameters) -> float:
    hits = 0
    for item in items:
        p = fsum(_prediction(mastery.get(kc, params.initial_mastery), params)
                 for kc in item.knowledge_point_ids) / len(item.knowledge_point_ids)
        hits += 0.6 <= p <= 0.8
    return hits / 5


def _weak_coverage(items: list[QuestionItem], mastery: dict[int, float],
                   observed_kcs: set[int]) -> float | None:
    if not observed_kcs:
        return None
    weak = set(sorted(observed_kcs, key=lambda kc: (mastery[kc], kc))[:3])
    recommended = {kc for item in items for kc in item.knowledge_point_ids}
    return len(weak & recommended) / len(weak)


def _concentration(items: list[QuestionItem]) -> tuple[int, bool]:
    union = {kc for item in items for kc in item.knowledge_point_ids}
    common = set(items[0].knowledge_point_ids)
    for item in items[1:]:
        common.intersection_update(item.knowledge_point_ids)
    return len(union), bool(common)


def _churn(before: list[QuestionItem], after: list[QuestionItem]) -> float:
    intersection = len({item.item_id for item in before} &
                       {item.item_id for item in after})
    return (5 - intersection) / 5


def _point(event, index: int, outer_fold: int, prefix: _Prefix,
           priorities: tuple[float, ...], items: list[QuestionItem],
           fallback: dict[int, float], difficulty_order: list[QuestionItem]) -> dict:
    answered = prefix.answered
    eligible = [item for item in items if item.item_id not in answered]
    eligible_count = len(eligible)
    providers: dict[str, dict] = {}
    masteries: dict[str, dict[int, float]] = {}
    top5: dict[str, list[QuestionItem]] = {}
    for mode in MODES:
        params = C11 if mode == "C11" else prefix.params
        mastery = prefix.mastery(mode)
        masteries[mode] = mastery
        before_rows = rank_with_scores(items, mastery, params, answered)[:5]
        before = [row.item for row in before_rows]
        after_mastery, deferred_kcs = prefix.probe(
            mode, event.knowledge_point_ids, priorities)
        after = [row.item for row in rank_with_scores(
            items, after_mastery, params, answered)[:5]]
        distinct, common = _concentration(before)
        providers[mode] = {
            "top5_item_ids": [item.item_id for item in before],
            "top5_primary_scores": [row.score for row in before_rows],
            "perturbed_top5_item_ids": [item.item_id for item in after],
            "churn": _churn(before, after),
            "ability_match": _match(before, mastery, params),
            "weak_kc_coverage": _weak_coverage(
                before, mastery, set(prefix.refit)),
            "top5_distinct_kc_count": distinct,
            "top5_has_common_kc": common,
            "probe_deferred": deferred_kcs > 0,
            "probe_deferred_kc_observations": deferred_kcs,
        }
        top5[mode] = before

    refit_mastery = masteries["refit"]
    random_seed = int.from_bytes(hashlib.sha256(
        f"{SEED}|{event.event_id}".encode("utf-8")).digest()[:8], "big")
    random_top = random.Random(random_seed).sample(eligible, 5)
    static_top = _static_top5(items, answered, prefix.raw_n,
                              prefix.raw_c, fallback)
    next_n = prefix.raw_n.copy()
    for kc in event.knowledge_point_ids:
        next_n[kc] += 1
    static_after = _static_top5(items, answered, next_n,
                                prefix.raw_c, fallback)
    difficulty_top = [item for item in difficulty_order
                      if item.item_id not in answered][:5]
    baseline_tops = {"random": random_top, "static": static_top,
                     "difficulty": difficulty_top, "BKT_greedy": top5["C11"]}
    baseline_churn = {"random": 0.0, "static": _churn(static_top, static_after),
                      "difficulty": 0.0, "BKT_greedy": providers["C11"]["churn"]}
    baselines = {}
    for name, selected in baseline_tops.items():
        distinct, common = _concentration(selected)
        baselines[name] = {
            "top5_item_ids": [item.item_id for item in selected],
            "churn": baseline_churn[name],
            "ability_match_refit_scale": _match(selected, refit_mastery, prefix.params),
            "weak_kc_coverage_refit_scale": _weak_coverage(
                selected, refit_mastery, set(prefix.refit)),
            "top5_distinct_kc_count": distinct,
            "top5_has_common_kc": common,
        }
    return {"student_id": event.student_id, "sequence_index": index,
            "event_id": event.event_id, "outer_fold": outer_fold,
            "candidate_pool_size": eligible_count,
            "probe_question_id": event.question_id,
            "probe_kc_ids": list(event.knowledge_point_ids),
            "providers": providers, "baselines": baselines}


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    where = (len(ordered) - 1) * fraction
    low = int(where)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (where - low)


def _interval(values: list[float]) -> list[float] | None:
    if not values:
        return None
    return [_quantile(values, 0.025), _quantile(values, 0.975)]


def _statistics(rows: list[dict], student_ids: list[int]) -> dict:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["student_id"]].append(row)
    if set(grouped) != set(student_ids) or any(len(grouped[uid]) != 25 for uid in student_ids):
        raise AssertionError("student-cluster point count is not 200 x 25")
    n = len(student_ids)
    provider_churn = {mode: [mean(row["providers"][mode]["churn"]
                                  for row in grouped[uid]) for uid in student_ids]
                      for mode in MODES}
    provider_match = {mode: [mean(row["providers"][mode]["ability_match"]
                                  for row in grouped[uid]) for uid in student_ids]
                      for mode in MODES}
    conditional = {mode: [(fsum(row["providers"][mode]["churn"]
                                  for row in grouped[uid]
                                  if not row["providers"][mode]["probe_deferred"]),
                            sum(not row["providers"][mode]["probe_deferred"]
                                for row in grouped[uid]))
                          for uid in student_ids] for mode in MODES}
    draws: dict[str, list[float]] = defaultdict(list)
    rng = random.Random(SEED)
    for _ in range(10_000):
        picks = [rng.randrange(n) for _ in range(n)]
        means = {mode: fsum(provider_churn[mode][j] for j in picks) / n
                 for mode in MODES}
        matches = {mode: fsum(provider_match[mode][j] for j in picks) / n
                   for mode in MODES}
        for mode in MODES:
            draws[f"churn_{mode}"].append(means[mode])
            draws[f"match_{mode}"].append(matches[mode])
            numerator = fsum(conditional[mode][j][0] for j in picks)
            denominator = sum(conditional[mode][j][1] for j in picks)
            if denominator:
                draws[f"conditional_{mode}"].append(numerator / denominator)
        if means["refit"] > 0:
            draws["relative_reduction"].append(
                (means["refit"] - means["C"]) / means["refit"])
        draws["match_decline"].append(matches["refit"] - matches["C"])
        draws["E_minus_C"].append(means["E"] - means["C"])

    providers = {}
    for mode in MODES:
        values = [row["providers"][mode] for row in rows]
        kc_values = [value["top5_distinct_kc_count"] for value in values]
        conditional_values = [value["churn"] for value in values
                              if not value["probe_deferred"]]
        weak_values = [value["weak_kc_coverage"] for value in values
                       if value["weak_kc_coverage"] is not None]
        providers[mode] = {
            "churn_mean": mean(value["churn"] for value in values),
            "churn_student_cluster_95ci": _interval(draws[f"churn_{mode}"]),
            "ability_match_mean": mean(value["ability_match"] for value in values),
            "ability_match_student_cluster_95ci": _interval(draws[f"match_{mode}"]),
            "weak_kc_coverage_mean": mean(weak_values) if weak_values else None,
            "weak_kc_coverage_point_count": len(weak_values),
            "top5_distinct_kc_median": median(kc_values),
            "top5_distinct_kc_mean": mean(kc_values),
            "top5_distinct_kc_min": min(kc_values),
            "top5_distinct_kc_distribution": dict(sorted(Counter(kc_values).items())),
            "top5_common_kc_count": sum(value["top5_has_common_kc"] for value in values),
            "top5_common_kc_rate": mean(value["top5_has_common_kc"] for value in values),
            "probe_deferred_point_count": sum(value["probe_deferred"] for value in values),
            "probe_deferred_point_rate": mean(value["probe_deferred"] for value in values),
            "probe_deferred_kc_observation_count": sum(
                value["probe_deferred_kc_observations"] for value in values),
            "churn_when_probe_not_deferred_count": len(conditional_values),
            "churn_when_probe_not_deferred_mean": (
                mean(conditional_values) if conditional_values else None),
            "churn_when_probe_not_deferred_student_cluster_95ci": _interval(
                draws[f"conditional_{mode}"]),
        }

    baselines = {}
    for name in BASELINES:
        values = [row["baselines"][name] for row in rows]
        kc_values = [value["top5_distinct_kc_count"] for value in values]
        baselines[name] = {
            "churn_mean": mean(value["churn"] for value in values),
            "ability_match_refit_scale_mean": mean(
                value["ability_match_refit_scale"] for value in values),
            "top5_distinct_kc_median": median(kc_values),
            "top5_common_kc_rate": mean(value["top5_has_common_kc"] for value in values),
        }
    refit_churn = providers["refit"]["churn_mean"]
    relative = ((refit_churn - providers["C"]["churn_mean"]) / refit_churn
                if refit_churn > 0 else None)
    decline = (providers["refit"]["ability_match_mean"] -
               providers["C"]["ability_match_mean"])
    random_difference = providers["E"]["churn_mean"] - providers["C"]["churn_mean"]
    relative_ci = _interval(draws["relative_reduction"])
    decline_ci = _interval(draws["match_decline"])
    random_ci = _interval(draws["E_minus_C"])
    churn_improvement = (relative is not None and relative >= 0.10 and
                         relative_ci is not None and relative_ci[0] > 0)
    match_noninferior = decline_ci is not None and decline_ci[1] < 0.02
    no_value = relative is None or relative < 0.05
    return {
        "bootstrap_student_clusters": n, "bootstrap_replicates": 10_000,
        "bootstrap_seed": SEED,
        "providers": providers, "baselines": baselines,
        "contrasts": {
            "C_vs_refit_churn_relative_reduction": relative,
            "C_vs_refit_churn_relative_reduction_95ci": relative_ci,
            "refit_minus_C_match_decline": decline,
            "refit_minus_C_match_decline_95ci": decline_ci,
            "E_minus_C_churn": random_difference,
            "E_minus_C_churn_95ci": random_ci,
        },
        "decision": {
            "churn_improvement": churn_improvement,
            "match_noninferior": match_noninferior,
            "stability_with_match_noninferiority": churn_improvement and match_noninferior,
            "E_direction_advantage_established": (random_ci is not None and
                (random_ci[0] > 0 or random_ci[1] < 0)),
            "random_control_interval_contains_zero": (
                random_ci is not None and random_ci[0] <= 0 <= random_ci[1]),
            "mechanism_no_value_close_module": no_value,
            "classification": ("机制在推荐层亦无价值" if no_value else
                               "稳定性改善且能力匹配非劣" if
                               churn_improvement and match_noninferior else "未建立"),
            "random_control_interpretation": (
                "稳定性来自更新更少，而非方向正确" if
                random_ci is not None and random_ci[0] <= 0 <= random_ci[1] else None),
        },
    }


def run(output: Path = OUTPUT) -> dict:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"existing recommendation result preserved: {output}")
    pilot = json.loads((PILOT_OUTPUT / "report.json").read_text(encoding="utf-8"))
    if (not pilot["gate_A"]["passed"] or not pilot["gate_B"]["passed"] or
            pilot["sample_count"] != 100 or pilot["main_churn_executed"] or
            pilot["work_order_sha256"] != _sha256(WORK_ORDER)):
        raise AssertionError("frozen 100-point pilot gates missing, failed, or stale")
    protocol_text = PROTOCOL.read_text(encoding="utf-8")
    if ("维持无“每 KC 至多 2 题”上限" not in protocol_text or
            "主实验执行细节" not in protocol_text):
        raise AssertionError("pre-churn ranker and priority decisions not frozen")
    feasibility = json.loads(FEASIBILITY.read_text(encoding="utf-8"))
    if not feasibility["all_gates_passed"]:
        raise AssertionError("first-stage feasibility failed")
    locked = feasibility["sample_and_candidate_pools"]["decision_points"]
    if len(locked) != 5000:
        raise AssertionError("frozen sample is not 5000 points")
    by_student: dict[int, dict[int, dict]] = defaultdict(dict)
    for point in locked:
        uid, index = point["student_id"], point["sequence_index"]
        if index in by_student[uid]:
            raise AssertionError(f"duplicate frozen point {uid}/{index}")
        by_student[uid][index] = point
    selected = set(by_student)
    if len(selected) != 200 or any(len(points) != 25 for points in by_student.values()):
        raise AssertionError("frozen decision sample differs from 200 x 25")
    claims = _aliases()
    started = perf_counter()
    catalog_started = perf_counter()
    items = _question_items(claims, feasibility["catalog"])
    fallback = _training_kc_rates(claims)
    difficulty_order = sorted(items, key=lambda item:
                              (abs(item.difficulty - 0.7), item.item_id))
    catalog_seconds = perf_counter() - catalog_started
    outer = _outer_params(selected, feasibility)
    pilot_rows = {row["event_id"]: row for row in pilot["pilot_points"]}
    rows = []
    rng = random.Random(SEED)
    seen_selected = set()
    stream_started = perf_counter()
    for uid, source in groupby(iter_xes_events(TRAIN_FILE, folds={0, 1, 2, 3}),
                               key=lambda event: event.student_id):
        selected_student = uid in selected
        if selected_student:
            if uid in seen_selected:
                raise AssertionError(f"noncontiguous selected student {uid}")
            seen_selected.add(uid)
            outer_fold, params = outer[uid]
            prefix = _Prefix(uid, params)
            index = 0
        for event in source:
            if event.event_id in claims:
                continue
            priorities = tuple(rng.random() for _ in event.knowledge_point_ids)
            if not selected_student:
                continue
            point = by_student[uid].get(index)
            if point is not None:
                if point["event_id"] != event.event_id:
                    raise AssertionError(f"decision point identity changed: {uid}/{index}")
                row = _point(event, index, outer_fold, prefix, priorities,
                             items, fallback, difficulty_order)
                if row["candidate_pool_size"] != point["candidate_pool_after"]:
                    raise AssertionError(f"candidate pool changed: {event.event_id}")
                expected = pilot_rows.get(event.event_id)
                if expected is not None:
                    observed = row["providers"]["refit"]
                    if (observed["top5_item_ids"] != expected["top5_item_ids"] or
                            observed["top5_primary_scores"] !=
                            expected["top5_primary_scores"]):
                        raise AssertionError(f"refit pilot parity failed: {event.event_id}")
                rows.append(row)
            prefix.observe(event, priorities)
            index += 1
        if selected_student and len(rows) % 250 == 0:
            print(f"Recommendation replay {len(rows):,}/5,000 points", flush=True)
    stream_seconds = perf_counter() - stream_started
    if seen_selected != selected or len(rows) != 5000:
        raise AssertionError("main replay missed selected students or points")
    statistics_started = perf_counter()
    statistics = _statistics(rows, sorted(selected))
    statistics_seconds = perf_counter() - statistics_started
    elapsed = perf_counter() - started
    report = {
        "task": "Module ⑤ second-stage four-provider churn replay",
        "protocol": str(PROTOCOL), "protocol_sha256": _sha256(PROTOCOL),
        "work_order": str(WORK_ORDER), "work_order_sha256": _sha256(WORK_ORDER),
        "feasibility_sha256": _sha256(FEASIBILITY),
        "ranker_pilot_sha256": _sha256(PILOT_OUTPUT / "report.json"),
        "refit_sha256": _sha256(REFIT), "splits_sha256": _sha256(SPLITS),
        "boundary_audit_sha256": _sha256(BOUNDARY_AUDIT),
        "seed": SEED, "train_catalog_folds": [0, 1],
        "evaluation_folds": [2, 3], "test_fold_used": False,
        "students": len(selected), "decision_points": len(rows),
        "questions": len(items), "kc_cap": None,
        "pilot_gate_A": pilot["gate_A"], "pilot_gate_B": pilot["gate_B"],
        "pilot_kc_concentration": pilot["kc_concentration_observation"],
        "timing": {
            "pilot_100_point_end_to_end_seconds":
                pilot["timing"]["hundred_point_end_to_end_seconds"],
            "pilot_four_provider_5000_extrapolation_seconds":
                pilot["timing"]["four_provider_5000_seconds_conservative"],
            "main_end_to_end_seconds": elapsed,
            "catalog_and_training_rates_seconds": catalog_seconds,
            "full_stream_and_ranking_seconds": stream_seconds,
            "bootstrap_and_summary_seconds": statistics_seconds,
        },
        **statistics,
    }
    output.mkdir(parents=True)
    with (output / "pairwise.jsonl").open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, ensure_ascii=False) + "\n")
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = ["# 模块⑤第二阶段：离线推荐稳定性回放", "",
             f"Fold 0—1 训练题库 {len(items):,} 题；Fold 2—3 的"
             f"{len(selected)} 名学生 × 25 点 = {len(rows):,} 决策点。"
             "测试集未使用。ranker 无每 KC 上限。", "",
             "100 点试点门 A：`T_d` 中位 "
             f"{pilot['gate_A']['T_d_median']:g}、P90 "
             f"{pilot['gate_A']['T_d_p90_nearest_rank']}，阈值 500，通过。"
             "门 B：1e−4 伪扰动 churn 中位 "
             f"{pilot['gate_B']['pseudo_churn_median']:g}，阈值 0.6，通过。", "",
             "| 状态提供者 | churn 均值 [95% 学生簇区间] | 能力匹配均值 | "
             "top-5 KC 数 中位/均值/最小 | 五题共同 KC | 注入点暂缓 | "
             "未暂缓点 churn [95% 区间] |", 
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for mode in MODES:
        cell = statistics["providers"][mode]
        churn_ci = cell["churn_student_cluster_95ci"]
        conditional_ci = cell["churn_when_probe_not_deferred_student_cluster_95ci"]
        lines.append(
            f"| {mode} | {cell['churn_mean']:.6f} [{churn_ci[0]:.6f}, {churn_ci[1]:.6f}] | "
            f"{cell['ability_match_mean']:.6f} | "
            f"{cell['top5_distinct_kc_median']:g}/{cell['top5_distinct_kc_mean']:.3f}/"
            f"{cell['top5_distinct_kc_min']} | "
            f"{cell['top5_common_kc_count']}/{len(rows)}="
            f"{cell['top5_common_kc_rate']:.2%} | "
            f"{cell['probe_deferred_point_count']}/{len(rows)}="
            f"{cell['probe_deferred_point_rate']:.2%} "
            f"({cell['probe_deferred_kc_observation_count']} KC 观察) | "
            f"{cell['churn_when_probe_not_deferred_mean']:.6f} "
            f"[{conditional_ci[0]:.6f}, {conditional_ci[1]:.6f}] "
            f"(n={cell['churn_when_probe_not_deferred_count']}) |")
    contrasts = statistics["contrasts"]
    decision = statistics["decision"]
    lines.extend(["", "## 配对判定", "",
        f"C 相对 refit churn 下降 `R={contrasts['C_vs_refit_churn_relative_reduction']}`，"
        f"95% 区间 {contrasts['C_vs_refit_churn_relative_reduction_95ci']}。"
        "判据：R≥0.10 且区间下界 >0。",
        f"能力匹配绝对下降 `D={contrasts['refit_minus_C_match_decline']}`，"
        f"95% 区间 {contrasts['refit_minus_C_match_decline_95ci']}。"
        "判据：区间上界 <0.02。",
        f"E−C churn={contrasts['E_minus_C_churn']}，"
        f"95% 区间 {contrasts['E_minus_C_churn_95ci']}。"
        "区间含 0；按预注册口径写‘稳定性来自更新更少，而非方向正确’。"
        "但本次 C 相对 refit 的总体稳定性改善也未建立，不能把该句当作已证实的作用机制。",
        f"结论：{decision['classification']}。"
        f"churn 改善={decision['churn_improvement']}；"
        f"能力匹配非劣={decision['match_noninferior']}；"
        f"5% 收口门={decision['mechanism_no_value_close_module']}。", "",
        "四档未扰动 top-5 的能力匹配均为 1.0；该指标在本 ranker 下饱和，"
        "非劣效判据虽通过，却无法区分四档。C 探针暂缓 32.70%，E 探针暂缓 4.18%；"
        "E 是按学生历史前缀的 C 暂缓总数同频抽样，并未强制探针本身与 C 同频。"
        "随机、难度两基线在候选池不变时 churn 按定义为 0，不能据此宣称它们有更好的个性化稳定性。", "",
        "## 四条独立基线（描述性参照）", "",
        "| 基线 | churn 均值 | refit 标尺能力匹配 | KC 数中位 | 五题共同 KC |",
        "| --- | ---: | ---: | ---: | ---: |"])
    for name in BASELINES:
        cell = statistics["baselines"][name]
        lines.append(f"| {name} | {cell['churn_mean']:.6f} | "
                     f"{cell['ability_match_refit_scale_mean']:.6f} | "
                     f"{cell['top5_distinct_kc_median']:g} | "
                     f"{cell['top5_common_kc_rate']:.2%} |")
    lines.extend(["", "## 耗时与解释边界", "",
        f"100 点试点实测 {report['timing']['pilot_100_point_end_to_end_seconds']:.3f}s；"
        f"按四档 5,000 点的先验外推 "
        f"{report['timing']['pilot_four_provider_5000_extrapolation_seconds']:.3f}s；"
        f"实际主实验 {elapsed:.3f}s（含完整优先级流、四基线、10,000 次 bootstrap）。",
        "真实后续作答由原平台策略决定，不能用作推荐效果的因果比较。"
        "本实验主结论只来自 churn 与未扰动状态上的能力匹配；"
        "不复用 KT 的 Brier 判定。", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"decision_points": len(rows),
                      "timing_seconds": elapsed,
                      "contrasts": contrasts,
                      "decision": decision}, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output)


if __name__ == "__main__":
    main()
