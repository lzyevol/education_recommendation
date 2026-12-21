"""隔离的潜在状态突变评价；隐藏标签只在本脚本中使用。"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.evidence_study import C11, Engine, OUTPUT
from src.data.learning_event import LearningEvent


def describe_delays(delays: list[int | None]) -> dict:
    found = [value for value in delays if value is not None]
    return {
        "count": len(delays), "detected": len(found), "censored": len(delays) - len(found),
        "detection_rate": len(found) / len(delays) if delays else None,
        "mean_detected": mean(found) if found else None,
        "median_detected": median(found) if found else None,
        "p10_detected": float(np.quantile(found, 0.1)) if found else None,
        "p90_detected": float(np.quantile(found, 0.9)) if found else None,
    }


def event(uid: int, index: int, response: int) -> LearningEvent:
    # 来源仅表示观测行；潜在状态、切换时点和条件不进入模型输入。
    return LearningEvent(
        event_id=f"synthetic:{uid}:{index}", student_id=uid, question_id=index,
        knowledge_point_ids=(1,), correct=response, timestamp_ms=1000 + index,
        fold=0, selectmask=1, source_file="synthetic/observations.csv",
        source_row=uid, position=index,
    )


def generate(condition: int, run: int) -> tuple[int, ...]:
    rng = random.Random(20261126 + 100000 * condition + run)
    before, after = ((1, 0) if condition == 0 else (0, 1))
    return tuple(int(rng.random() < (1 - C11.slip if state else C11.guess))
                 for state in (before, before, *([after] * 10)))


def run_synthetic(per_condition: int = 1000) -> dict:
    if per_condition < 1:
        raise ValueError("每条件序列数必须为正数")
    rows = []
    for condition in (0, 1):
        for run in range(per_condition):
            uid = condition * per_condition + run
            responses = generate(condition, run)
            engines = {mode: Engine.create(mode, uid) for mode in ("bkt", "per_kc")}
            for index in (0, 1):
                current = event(uid, index, responses[index])
                for engine in engines.values():
                    engine.apply(current)
            before = {
                "bkt": engines["bkt"].tracker.states[(uid, 1)].mastery_probability,
                "per_kc": engines["per_kc"].memory.get_state(1).mastery_probability,
            }
            if abs(before["bkt"] - before["per_kc"]) > 1e-12:
                raise AssertionError("切换前两方法应使用相同估计状态")
            eligible = before["bkt"] > 0.5 if condition == 0 else before["bkt"] < 0.5
            consistent = responses[0] == responses[1]
            delays = {mode: None for mode in engines}
            first_trigger = False
            for index in range(2, 12):
                current = event(uid, index, responses[index])
                for mode, engine in engines.items():
                    _, details = engine.apply(current)
                    if mode == "per_kc" and index == 2:
                        first_trigger = details[0]["phase"] == "first"
                    mastery = details[0]["next"]
                    detected = mastery < 0.5 if condition == 0 else mastery > 0.5
                    if eligible and delays[mode] is None and detected:
                        delays[mode] = index - 1  # 首个切换后答案记延迟 1
            rows.append({
                "condition": condition, "eligible": eligible,
                "history_consistent": consistent, "first_trigger": first_trigger,
                "pre_switch_mastery": before["bkt"], "first_post_answer": responses[2],
                "bkt_delay": delays["bkt"], "per_kc_delay": delays["per_kc"],
            })

    report = {
        "configuration": {
            "per_condition": per_condition, "switch_before_response_index": 2,
            "pre_responses": 2, "post_responses": 10,
            "seed_formula": "20261126 + 100000 * condition + r; r=0,...,N-1",
            "generation_order": "two pre-switch responses, then ten post-switch responses",
            "parameters": {"initial_mastery": C11.initial_mastery, "transition": C11.transition,
                           "guess": C11.guess, "slip": C11.slip},
            "note": "人工瞬时切换不是完整无遗忘 BKT 转移；潜在标签不进入评估器。",
        },
        "conditions": {},
    }
    for condition in (0, 1):
        group = [row for row in rows if row["condition"] == condition]
        eligible = [row for row in group if row["eligible"]]
        subgroups = {}
        for label, predicate in (
            ("first_trigger", lambda row: row["first_trigger"]),
            ("first_not_trigger", lambda row: not row["first_trigger"]),
            ("history_consistent", lambda row: row["history_consistent"]),
            ("history_inconsistent", lambda row: not row["history_consistent"]),
        ):
            selected = [row for row in eligible if predicate(row)]
            subgroups[label] = {
                "count": len(selected), "proportion_of_eligible": len(selected) / len(eligible) if eligible else None,
                "bkt": describe_delays([row["bkt_delay"] for row in selected]),
                "per_kc": describe_delays([row["per_kc_delay"] for row in selected]),
            }
        paired = Counter(
            (row["bkt_delay"] is not None, row["per_kc_delay"] is not None)
            for row in eligible
        )
        report["conditions"][str(condition)] = {
            "generated": len(group), "eligible": len(eligible),
            "ineligible": len(group) - len(eligible),
            "history_inconsistent_eligible": subgroups["history_inconsistent"]["count"],
            "bkt": describe_delays([row["bkt_delay"] for row in eligible]),
            "per_kc": describe_delays([row["per_kc_delay"] for row in eligible]),
            "subgroups": subgroups,
            "paired_detection": {f"bkt_{int(a)}_per_kc_{int(b)}": count for (a, b), count in paired.items()},
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-condition", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=OUTPUT / "synthetic_report.json")
    args = parser.parse_args()
    report = run_synthetic(args.per_condition)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: {"eligible": value["eligible"],
                            "bkt": value["bkt"]["detection_rate"],
                            "per_kc": value["per_kc"]["detection_rate"]}
                      for key, value in report["conditions"].items()}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
