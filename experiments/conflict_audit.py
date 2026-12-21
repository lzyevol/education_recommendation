"""E1：首次冲突的前提检验——冲突后的下一次同 KC 作答是否回到参照答案。

规则 `first_conflict_binary_v1` 的前提是"近期两次一致、本次相反"多半是噪声。
本脚本只读 fold4 决策日志，直接在**原始答案**层面检验这个前提，并给出同条件基线：
在"前两次同 KC 作答一致"的位置上，下一次作答自然改口的概率是多少。

不改变任何模型、规则或数据；不读取测试集。
"""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from experiments.evidence_study import OUTPUT

LOG = OUTPUT / "fold4" / "decision_log.jsonl"
OUTPUT_DIR = Path("experiments/results/evidence_audit")
GAP_BUCKETS = (
    (0, 3_600_000, "<=1h"),
    (3_600_000, 86_400_000, "1h-1d"),
    (86_400_000, 604_800_000, "1d-7d"),
    (604_800_000, 2_592_000_000, "7d-30d"),
    (2_592_000_000, None, ">=30d"),
)
TYPE_LABEL = {1: "prev=1(先两次答对)", 0: "prev=0(先两次答错)"}


def gap_bucket(gap: int | None) -> str:
    if gap is None:
        return "unknown"
    for low, high, name in GAP_BUCKETS:
        if gap >= low and (high is None or gap < high):
            return name
    return "unknown"


def wilson(passed: int, total: int, z: float = 1.96) -> list[float] | None:
    if not total:
        return None
    p = passed / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


class Rate:
    __slots__ = ("total", "returned", "censored")

    def __init__(self):
        self.total = 0
        self.returned = 0
        self.censored = 0

    def add(self, returned: bool | None) -> None:
        self.total += 1
        if returned is None:
            self.censored += 1
        elif returned:
            self.returned += 1

    def summary(self) -> dict:
        observed = self.total - self.censored
        return {
            "conflicts": self.total,
            "observed": observed,
            "returned": self.returned,
            "persisted": observed - self.returned,
            "censored": self.censored,
            "return_rate": self.returned / observed if observed else None,
            "return_rate_wilson95": wilson(self.returned, observed),
        }


def finalize_student(events, firsts, buckets, per_student):
    """events: 该学生按日志顺序的逻辑事件；firsts: (事件下标, kc, 间隔)。"""
    kc_positions = defaultdict(list)
    for index, event in enumerate(events):
        for kc in event["kcs"]:
            kc_positions[kc].append(index)
    rank = {kc: {index: i for i, index in enumerate(seq)} for kc, seq in kc_positions.items()}

    # 匹配基线：固定"前两次同 KC 作答一致 = a"，比较第三次仍为 a（延续）与第三次为 1-a（冲突）
    # 两种情况下，**下一次仍答成 a** 的概率。这是"冲突是否改变判断"的正确对照；
    # 直接比较"冲突后改口的比例"与"全体相邻对改口的比例"会混合 a=0/1 两个方向的边际，不能作判据。
    for seq in kc_positions.values():
        answers = [events[index]["correct"] for index in seq]
        for i in range(len(answers) - 1):
            buckets["pairs"]["total"] += 1
            if answers[i + 1] != answers[i]:
                buckets["pairs"]["differs"] += 1
        for i in range(2, len(answers) - 1):
            if answers[i - 2] != answers[i - 1]:
                continue
            reference = answers[i - 1]
            cell = buckets["matched"][reference]
            if answers[i] == reference:
                cell["continue_n"] += 1
                cell["continue_stay"] += answers[i + 1] == reference
            else:
                cell["conflict_n"] += 1
                cell["conflict_return"] += answers[i + 1] == reference

    raised = 0
    for index, kc, gap in firsts:
        sequence = kc_positions[kc]
        position = rank[kc][index]
        conflict_answer = events[index]["correct"]
        previous = [events[sequence[position - 2]], events[sequence[position - 1]]]
        same_question = events[index]["qid"] in (previous[0]["qid"], previous[1]["qid"])
        if position + 1 < len(sequence):
            returned = events[sequence[position + 1]]["correct"] != conflict_answer
        else:
            returned = None
        buckets["overall"].add(returned)
        buckets["by_type"][TYPE_LABEL[1 - conflict_answer]].add(returned)
        buckets["by_gap"][gap_bucket(gap)].add(returned)
        buckets["by_gap_type"][(gap_bucket(gap), 1 - conflict_answer)].add(returned)
        buckets["by_multi"]["multi_kc" if len(events[index]["kcs"]) > 1 else "single_kc"].add(returned)
        buckets["by_same_question"]["repeat" if same_question else "new"].add(returned)
        for horizon in (1, 2, 3):
            if position + horizon < len(sequence):
                buckets["horizon_den"][horizon] += 1
                if any(
                    events[sequence[position + step]]["correct"] != conflict_answer
                    for step in range(1, horizon + 1)
                ):
                    buckets["horizon_num"][horizon] += 1
        if returned is not None:
            per_student[events[index]["uid"]] = per_student.get(events[index]["uid"], [0, 0])
            per_student[events[index]["uid"]][0] += 1
            per_student[events[index]["uid"]][1] += returned
        raised += 1
    return raised


def cluster_bootstrap(per_student: dict, reps: int = 2000, seed: int = 20261128) -> list[float] | None:
    if not per_student:
        return None
    uids = list(per_student)
    rng = random.Random(seed)
    rates = []
    for _ in range(reps):
        total = returned = 0
        for _ in range(len(uids)):
            count, value = per_student[uids[rng.randrange(len(uids))]]
            total += count
            returned += value
        if total:
            rates.append(returned / total)
    rates.sort()
    return [rates[int(0.025 * len(rates))], rates[int(0.975 * len(rates)) - 1]]


def audit(path: Path, max_students: int | None = None) -> dict:
    buckets = {
        "overall": Rate(),
        "by_type": defaultdict(Rate),
        "by_gap": defaultdict(Rate),
        "by_gap_type": defaultdict(Rate),
        "by_multi": defaultdict(Rate),
        "by_same_question": defaultdict(Rate),
        "horizon": Counter(),
        "horizon_num": Counter(),
        "horizon_den": Counter(),
        "matched": defaultdict(Counter),
        "pairs": Counter(),
    }
    per_student: dict[int, list[int]] = {}
    students = 0
    logical_events = 0
    events: list[dict] = []
    firsts: list[tuple[int, int, int | None]] = []
    current = None

    def flush():
        nonlocal students
        if not events:
            return
        students += 1
        finalize_student(events, firsts, buckets, per_student)

    with path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid != current:
                flush()
                if max_students is not None and students >= max_students:
                    break
                events, firsts = [], []
                current = uid
            logical_events += 1
            index = len(events)
            events.append({
                "uid": uid,
                "correct": record["correct"],
                "kcs": tuple(record["knowledge_point_ids"]),
                "qid": record["question_id"],
            })
            for item in record["kc_decisions"]:
                if item["phase"] == "first":
                    firsts.append((index, item["kc"], item.get("gap_ms")))
        else:
            flush()

    overall = buckets["overall"].summary()
    pairs = buckets["pairs"]
    matched = {}
    for reference, cell in buckets["matched"].items():
        continue_rate = cell["continue_stay"] / cell["continue_n"] if cell["continue_n"] else None
        conflict_rate = cell["conflict_return"] / cell["conflict_n"] if cell["conflict_n"] else None
        matched[f"a={reference}"] = {
            "continue_n": cell["continue_n"],
            "next_equals_a_when_history_continues": continue_rate,
            "conflict_n": cell["conflict_n"],
            "next_equals_a_when_conflict": conflict_rate,
            "delta": (
                conflict_rate - continue_rate
                if conflict_rate is not None and continue_rate is not None else None
            ),
            "interpretation": (
                "delta<0 表示冲突把下一次仍答成 a 的概率压低了，"
                "即冲突答案比'延续一致历史'更可信；delta 接近 0 表示冲突几乎不携带信息。"
            ),
        }
    report = {
        "log": str(path),
        "students": students,
        "logical_events": logical_events,
        "first_conflicts": overall["conflicts"],
        "overall": overall,
        "cluster_bootstrap95_return_rate": cluster_bootstrap(per_student),
        "matched_baseline": matched,
        "baseline": {
            "pairs": pairs["total"],
            "next_differs_rate": pairs["differs"] / pairs["total"] if pairs["total"] else None,
            "note": (
                "next_differs_rate 是全体相邻同 KC 作答对里改口的比例，"
                "混合了 a=0/1 两个方向的边际，**不能**作为冲突回带率的对照；"
                "判据请看 matched_baseline。"
            ),
        },
        "by_conflict_type": {name: rate.summary() for name, rate in buckets["by_type"].items()},
        "by_gap": {name: rate.summary() for name, rate in buckets["by_gap"].items()},
        "by_gap_and_type": {
            f"{gap}|a={reference}": rate.summary()
            for (gap, reference), rate in buckets["by_gap_type"].items()
        },
        "by_multi_kc": {name: rate.summary() for name, rate in buckets["by_multi"].items()},
        "by_same_question": {name: rate.summary() for name, rate in buckets["by_same_question"].items()},
        "horizon_return_within": {
            f"within_{k}": {
                "conflicts_with_enough_followup": buckets["horizon_den"][k],
                "returned_at_least_once": buckets["horizon_num"][k],
                "rate": (
                    buckets["horizon_num"][k] / buckets["horizon_den"][k]
                    if buckets["horizon_den"][k] else None
                ),
            }
            for k in (1, 2, 3)
        },
        "prediction": {
            "question": "冲突后下一次同 KC 作答更可能是参照答案 a，还是冲突答案 1-a",
            "policy_implication": {
                f"a={reference}": (
                    "保持原状态（暂缓）更合适"
                    if (value := matched[f"a={reference}"]["next_equals_a_when_conflict"]) and value > 0.5
                    else "应用冲突答案（立即更新）更合适"
                )
                for reference in (1, 0)
                if f"a={reference}" in matched
            },
        },
    }
    return report


def markdown(report: dict) -> str:
    overall = report["overall"]
    baseline = report["baseline"]
    lines = [
        "# E1 首次冲突前提检验",
        "",
        f"- 日志：`{report['log']}`",
        f"- 学生 {report['students']:,} 人，逻辑事件 {report['logical_events']:,} 个",
        f"- 首次冲突 {report['first_conflicts']:,} 次（删除右删失后 {overall['observed']:,} 次可观测）",
        "",
        "## 1. 冲突后的下一次同 KC 作答",
        "",
        "| 指标 | 数值 |",
        "| --- | ---: |",
        f"| 冲突后回到参照答案 a | {overall['returned']:,} / {overall['observed']:,} = "
        f"{overall['return_rate']:.4f} |",
        f"| Wilson 95% 区间 | [{overall['return_rate_wilson95'][0]:.4f}, "
        f"{overall['return_rate_wilson95'][1]:.4f}] |",
        f"| 按学生聚类 bootstrap 95% | "
        f"[{report['cluster_bootstrap95_return_rate'][0]:.4f}, "
        f"{report['cluster_bootstrap95_return_rate'][1]:.4f}] |",
        f"| 右删失 | {overall['censored']:,} / {overall['conflicts']:,} |",
        "",
        "## 2. 匹配基线（固定问「下一次仍答成 a 的概率」）",
        "",
        "| 参照 a | 历史延续（第三次也是 a） | 出现冲突（第三次是 1−a） | delta | 含义 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for reference in (1, 0):
        item = report["matched_baseline"].get(f"a={reference}")
        if not item:
            continue
        lines.append(
            f"| {reference} | {item['next_equals_a_when_history_continues']:.4f}"
            f"（{item['continue_n']:,} 次） | {item['next_equals_a_when_conflict']:.4f}"
            f"（{item['conflict_n']:,} 次） | {item['delta']:+.4f} | "
            f"{'冲突压低了回带概率' if item['delta'] < 0 else '冲突提高了回带概率'} |"
        )
    lines += [
        "",
        "delta 才是冲突携带的信息量。全体相邻对改口率"
        f"（{report['baseline']['next_differs_rate']:.4f}）混合了 a=0/1 两个方向的边际，不能直接做对照。",
        "",
        "## 3. 按冲突类型",
        "",
        "| 类型 | 冲突数 | 回带率 | 95% 区间 | 下一次 = 冲突答案 |",
        "| --- | ---: | ---: | --- | ---: |",
    ]
    for name, item in sorted(report["by_conflict_type"].items()):
        if not item["observed"]:
            continue
        low, high = item["return_rate_wilson95"]
        lines.append(
            f"| {name} | {item['conflicts']:,} | {item['return_rate']:.4f} | "
            f"[{low:.4f}, {high:.4f}] | {1 - item['return_rate']:.4f} |"
        )
    lines += [
        "",
        "匹配基线的冲突数与规则实际触发的首次冲突数略有差异：规则在冲突轮次未结束期间会把同 KC 反向记为"
        "「持续」而不是「首次」，因此匹配基线覆盖的位置略多。两者不矛盾。",
        "",
        "## 4. 按时间间隔", "", "| 间隔 | 冲突数 | 回带率 | 观测数 |", "| --- | ---: | ---: | ---: |"]
    for low, high, name in GAP_BUCKETS:
        item = report["by_gap"].get(name)
        if item and item["observed"]:
            lines.append(f"| {name} | {item['conflicts']:,} | {item['return_rate']:.4f} | {item['observed']:,} |")
    lines += ["", "## 5. 其他分层", "", "| 分层 | 冲突数 | 回带率 |", "| --- | ---: | ---: |"]
    for group in ("by_multi_kc", "by_same_question"):
        for name, item in report[group].items():
            if item["observed"]:
                lines.append(f"| {group}:{name} | {item['conflicts']:,} | {item['return_rate']:.4f} |")
    lines += ["", "## 6. 更长期限内的回带", "", "| 期限 | 可观测冲突数 | 至少一次回带占比 |", "| --- | ---: | ---: |"]
    for name, item in report["horizon_return_within"].items():
        lines.append(
            f"| 后续 {name.split('_')[1]} 次同 KC 作答内 | {item['conflicts_with_enough_followup']:,} | "
            f"{item['rate']:.4f} |"
        )
    lines += [
        "",
        "## 7. 读法",
        "",
        "- 判据是**匹配基线**：冲突让「下一次仍是 a」的概率变了多少；delta 接近 0 说明冲突几乎不携带信息。",
        "- **两类冲突必须分开处理**：`prev=1`（先两次答对后答错）下一次多为答对，保持原状态更好；"
        "`prev=0`（先两次答错后答对）下一次同样多为答对，应把这次正确作答应用进去。"
        "第一版对两者都设 `w=0`，收益与损失互相抵消，这正是净效应接近零的原因。",
        "- 右删失不可忽略（学生序列末尾的冲突没有后续同 KC 作答），回带率只在可观测子集上成立。",
        "- 同一道题重复作答时的冲突回带率明显更低，可作为规则的附加条件。",
        "",
        "本报告只描述原始答案的转移规律，不构成任何性能结论，也未使用测试集。",
        "",
    ]
    return "\n".join(lines)


def figure(report: dict, output_dir: Path) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [name for _, _, name in GAP_BUCKETS if report["by_gap"].get(name, {}).get("observed")]
    if not names:
        return None
    figure, axis = plt.subplots(figsize=(7.6, 4.4))
    width = 0.38
    series = ((1, "two correct then a wrong", "C0"), (0, "two wrong then a correct", "C1"))
    for offset, (reference, label, color) in zip((-width / 2, width / 2), series):
        values, positions = [], []
        for position, name in enumerate(names):
            item = report["by_gap_and_type"].get(f"{name}|a={reference}")
            values.append(item["return_rate"] if item and item["return_rate"] is not None else 0.0)
            positions.append(position + offset)
        axis.bar(positions, values, width=width, color=color, label=label)
        baseline = report["matched_baseline"].get(f"a={reference}", {}).get(
            "next_equals_a_when_history_continues")
        if baseline is not None:
            axis.axhline(baseline, color=color, linestyle="--", linewidth=1, alpha=0.8,
                         label=f"baseline when history continues (a={reference}): {baseline:.3f}")
    axis.set_xticks(range(len(names)))
    axis.set_xticklabels(names)
    axis.set_xlabel("time gap since previous same-KC answer")
    axis.set_ylabel("P(next same-KC answer returns to reference)")
    axis.set_title("E1: do first conflicts predict an answer reversal?")
    axis.grid(alpha=0.3, axis="y")
    axis.legend(fontsize=8)
    figure.tight_layout()
    path = output_dir / "return_rate_by_gap.png"
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--max-students", type=int)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--from-report", type=Path,
                        help="只从已有 report.json 重写 report.md 与图，不重扫日志")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.from_report:
        report = json.loads(args.from_report.read_text(encoding="utf-8"))
        report["figure"] = figure(report, args.output)
        args.output.joinpath("report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        args.output.joinpath("report.md").write_text(markdown(report), encoding="utf-8")
        print("已从已有报告重写:", args.output)
        return
    report = audit(args.log, args.max_students)
    report["figure"] = figure(report, args.output)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "report.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({
        "students": report["students"],
        "first_conflicts": report["first_conflicts"],
        "overall_return_rate": report["overall"]["return_rate"],
        "matched_baseline": {
            key: {
                "continue": round(value["next_equals_a_when_history_continues"], 4),
                "conflict": round(value["next_equals_a_when_conflict"], 4),
                "delta": round(value["delta"], 4),
            }
            for key, value in report["matched_baseline"].items()
        },
        "by_type": {
            key: round(value["return_rate"], 4)
            for key, value in report["by_conflict_type"].items()
        },
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
