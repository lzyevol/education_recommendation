"""从同口径回放日志计算校准、局部跳变和恢复；逐 KC 窗口为首次冲突及后五次。"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from experiments.evidence_study import OUTPUT


MODES = ("bkt", "per_kc", "whole_question")
FIELDS = {"bkt": "bkt_kc_decisions", "per_kc": "kc_decisions",
          "whole_question": "whole_question_kc_decisions"}
TOLERANCES = (0.05, 0.03, 0.10)


def classify(states: list[float], reference: float, tolerance: float, complete: bool) -> tuple[str, int | None]:
    outside = [abs(state - reference) > tolerance for state in states]
    if not any(outside):
        return ("never_deviated", None) if complete else ("censored", None)
    first_out = outside.index(True)
    for index in range(first_out + 1, len(outside)):
        if not outside[index]:
            return "recovered", index  # 首次冲突后同 KC 作答次数
    return ("unrecovered", None) if complete else ("censored", None)


def summarize_episodes(path: Path, output: Path) -> dict:
    active = defaultdict(list)
    summary = {mode: {str(tol): Counter() for tol in TOLERANCES} for mode in MODES}
    jumps = {mode: defaultdict(list) for mode in MODES}
    reference_differences = {mode: [] for mode in ("per_kc", "whole_question")}
    recovery_delays = {mode: {str(tol): [] for tol in TOLERANCES} for mode in MODES}
    completed = 0
    censored = 0
    output.parent.mkdir(parents=True, exist_ok=True)

    def finalize(episode: dict, destination):
        nonlocal completed, censored
        observations = episode["observations"]
        full = len(observations) == 6
        completed += full
        censored += not full
        result = {"student_id": episode["student_id"], "knowledge_point_id": episode["kc"],
                  "first_event_id": episode["first_event_id"], "length": len(observations),
                  "complete": full, "methods": {}}
        base_reference = observations[0]["bkt"]["prior"]
        for mode in MODES:
            series = [item[mode] for item in observations]
            reference = series[0]["prior"]  # 本方法自身首次冲突答案进入前状态
            j_values = [item["jump"] for item in series]
            if mode == "per_kc" and j_values[0] != 0:
                raise AssertionError("首次冲突暂缓的 J_t 必须为 0")
            classifications = {}
            for tolerance in TOLERANCES:
                category, delay = classify([item["next"] for item in series], reference,
                                           tolerance, full)
                classifications[str(tolerance)] = {"category": category, "delay": delay}
                summary[mode][str(tolerance)][category] += 1
                if delay is not None:
                    recovery_delays[mode][str(tolerance)].append(delay)
            second_opposite = (len(observations) > 1 and
                               observations[1]["answer"] == observations[0]["answer"])
            entry = {
                "reference_pre_mastery": reference,
                "jump_sum": sum(j_values), "jump_max": max(j_values),
                "end_abs_from_reference": abs(series[-1]["next"] - reference),
                "second_opposite_jump": j_values[1] if second_opposite else None,
                "classifications": classifications,
            }
            result["methods"][mode] = entry
            if mode in reference_differences:
                entry["pre_conflict_abs_difference_from_bkt"] = abs(reference - base_reference)
                reference_differences[mode].append(entry["pre_conflict_abs_difference_from_bkt"])
            if full:
                jumps[mode]["sum"].append(entry["jump_sum"])
                jumps[mode]["max"].append(entry["jump_max"])
                jumps[mode]["end_abs"].append(entry["end_abs_from_reference"])
                if entry["second_opposite_jump"] is not None:
                    jumps[mode]["second_opposite"].append(entry["second_opposite_jump"])
        destination.write(json.dumps(result, ensure_ascii=False) + "\n")

    with output.open("w", encoding="utf-8") as destination, path.open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["is_alias"] or not row["kc_decisions"]:
                continue
            by_mode = {mode: {item["kc"]: item for item in row[field]}
                       for mode, field in FIELDS.items()}
            for item in row["kc_decisions"]:
                kc = item["kc"]
                key = (row["student_id"], kc)
                observation = {"answer": row["correct"], "event_id": row["event_id"]}
                observation.update({mode: by_mode[mode][kc] for mode in MODES})
                for episode in active[key]:
                    episode["observations"].append(observation)
                ready = [episode for episode in active[key] if len(episode["observations"]) == 6]
                for episode in ready:
                    finalize(episode, destination)
                    active[key].remove(episode)
                if item["phase"] == "first":
                    active[key].append({"student_id": row["student_id"], "kc": kc,
                                        "first_event_id": row["event_id"],
                                        "observations": [observation]})
        for episodes in active.values():
            for episode in episodes:
                finalize(episode, destination)

    return {
        "episode_count": completed + censored, "complete_six_event_windows": completed,
        "incomplete_windows": censored, "window_definition": "first conflict and next five same-KC events",
        "jump_definition": "abs(post_decision_mastery - pre_answer_mastery)",
        "recovery_reference": "each method's own pre-answer mastery at first conflict",
        "tolerances": list(TOLERANCES),
        "classifications": {mode: {tol: dict(counts) for tol, counts in group.items()}
                            for mode, group in summary.items()},
        "recovery_delay": {mode: {tol: {"count": len(values),
                                          "mean": mean(values) if values else None,
                                          "median": median(values) if values else None}
                                   for tol, values in group.items()}
                           for mode, group in recovery_delays.items()},
        "pre_conflict_abs_difference_from_bkt": {
            mode: {"count": len(values), "mean": mean(values) if values else None,
                   "median": median(values) if values else None}
            for mode, values in reference_differences.items()},
        "complete_window_means": {
            mode: {name: (mean(values) if values else None) for name, values in group.items()}
            for mode, group in jumps.items()
        },
        "episode_file": str(output),
    }


def calibration_and_plot(path: Path, output: Path) -> dict:
    counts = {mode: [[0, 0.0, 0.0] for _ in range(10)] for mode in (
        "bkt", "logged_w1", "per_kc", "whole_question", "keep_boundary")}
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if not row["target_scored"]:
                continue
            for mode, probability in row["predictions"].items():
                bucket = min(9, int(probability * 10))
                item = counts[mode][bucket]
                item[0] += 1
                item[1] += probability
                item[2] += row["correct"]
    report = {mode: [
        {"bin": index, "count": n, "mean_prediction": pred / n if n else None,
         "observed_rate": actual / n if n else None}
        for index, (n, pred, actual) in enumerate(bins)] for mode, bins in counts.items()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
    for mode in ("bkt", "per_kc", "whole_question"):
        points = [item for item in report[mode] if item["count"]]
        ax.plot([item["mean_prediction"] for item in points],
                [item["observed_rate"] for item in points], marker="o", label=mode)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed correct rate",
           title="Question-level calibration", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)
    return {"bins": report, "figure": str(output)}


def deferral_strata(path: Path) -> dict:
    """逻辑 KC 历史长度由完整回放重建，暂缓答案同样推进历史计数。"""
    history_count = Counter()
    groups = {mode: {"history_length": defaultdict(lambda: [0, 0]),
                     "time_gap": defaultdict(lambda: [0, 0]),
                     "student": defaultdict(lambda: [0, 0]),
                     "question": defaultdict(lambda: [0, 0]),
                     "question_event": defaultdict(lambda: [0, 0])}
              for mode in ("per_kc", "whole_question")}
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["is_alias"] or not row["kc_decisions"]:
                continue
            uid, qid = row["student_id"], row["question_id"]
            for mode, field in (("per_kc", "kc_decisions"),
                                ("whole_question", "whole_question_kc_decisions")):
                items = row[field]
                for item in items:
                    n = history_count[(uid, item["kc"])]
                    bucket = "0" if n == 0 else "1" if n == 1 else "2-4" if n < 5 else "5+"
                    gap = item.get("gap_ms")
                    gap_bucket = ("no_prior" if gap is None else "same_timestamp" if gap == 0
                                  else "under_1_day" if gap < 86_400_000
                                  else "1_to_7_days" if gap < 7 * 86_400_000 else "7_plus_days")
                    for group, key in (("history_length", bucket), ("student", str(uid)),
                                       ("question", str(qid)), ("time_gap", gap_bucket)):
                        groups[mode][group][key][0] += 1
                        groups[mode][group][key][1] += item["w"] == 0
                groups[mode]["question_event"]["all"][0] += 1
                groups[mode]["question_event"]["all"][1] += any(item["w"] == 0 for item in items)
            for item in row["kc_decisions"]:
                history_count[(uid, item["kc"])] += 1
    return {mode: {group: {key: {"total": value[0], "deferred": value[1],
                                  "rate": value[1] / value[0] if value[0] else None}
                            for key, value in rows.items()}
                   for group, rows in mode_groups.items()}
            for mode, mode_groups in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=OUTPUT / "fold4" / "decision_log.jsonl")
    parser.add_argument("--output", type=Path, default=OUTPUT / "fold4" / "process_report.json")
    args = parser.parse_args()
    episodes = summarize_episodes(args.log, args.output.with_name("recovery_episodes.jsonl"))
    calibration = calibration_and_plot(args.log, args.output.with_name("calibration.png"))
    report = {"episodes": episodes, "calibration": calibration,
              "deferral_strata": deferral_strata(args.log)}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("完整六事件窗口:", episodes["complete_six_event_windows"], "不足:", episodes["incomplete_windows"])


if __name__ == "__main__":
    main()
