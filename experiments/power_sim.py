"""功效模拟：用 Fold 4 已有的配对预测估计学生级差值的离散度与最小可检出 ΔB。

目的：在主比较开始前回答"2,890 名学生够不够检出 0.002 量级的 Brier 改善"。
只用已有日志，不重跑模型；不作任何性能结论。

配对方式：同一目标位置上，原 BKT 与逐 KC 方法的题目级预测之差。
这是目前唯一可得的配对数据，其离散度用于估计"换一种更新规则"这类比较的
学生级差值标准差，属于近似而非精确预测。
"""

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from experiments.evidence_study import OUTPUT

LOG = OUTPUT / "fold4" / "decision_log.jsonl"
OUTPUT_DIR = Path("experiments/results/power")
Z = 2.8016  # 双侧 5%、80% 功效的近似系数 (1.959964 + 0.841621)


def summarize(per_student: dict[int, list[float]], label: str) -> dict:
    """per_student: uid -> [目标数, SSE_基线, SSE_新方法]。"""
    deltas = {}
    total_n = total_diff = 0
    for uid, (count, sse_base, sse_new) in per_student.items():
        if not count:
            continue
        total_n += count
        total_diff += sse_base - sse_new
        deltas[uid] = (sse_base - sse_new) / count
    students = len(deltas)
    if not students:
        return {"label": label, "students": 0}
    values = list(deltas.values())
    mean_delta = total_diff / total_n
    sd = statistics.stdev(values) if students > 1 else 0.0
    standard_error = sd / (students ** 0.5)
    # 学生级不等簇 bootstrap：每次重抽整名学生，按目标数加权合并。
    rng = random.Random(20261128)
    rates = []
    uids = list(deltas)
    sizes = sorted((per_student[uid][0] for uid in uids), reverse=True)
    total_size = sum(sizes)
    for _ in range(2000):
        numerator = denominator = 0
        for _ in range(students):
            uid = uids[rng.randrange(students)]
            count = per_student[uid][0]
            numerator += (per_student[uid][1] - per_student[uid][2])
            denominator += count
        if denominator:
            rates.append(numerator / denominator)
    rates.sort()
    bootstrap_se = statistics.stdev(rates) if len(rates) > 1 else standard_error
    return {
        "label": label,
        "students": students,
        "targets": total_n,
        "paired_delta_brier": mean_delta,
        "student_level_sd": sd,
        "student_level_se": standard_error,
        "bootstrap_se": bootstrap_se,
        "bootstrap95": [rates[int(0.025 * len(rates))], rates[int(0.975 * len(rates)) - 1]],
        "min_detectable_delta_80pct_power": Z * bootstrap_se,
        "cluster_size": {
            "median": statistics.median(sizes),
            "max": sizes[0],
            "top10_share_of_targets": sum(sizes[:10]) / total_size if total_size else None,
            "students_with_1_target": sum(1 for size in sizes if size == 1),
        },
    }


def run(path: Path, warm_min_history: int, max_records: int | None = None) -> dict:
    """历史长度按原 BKT 口径重建：该 KC 在本题之前已应用（w=1）的观察数。

    注意：`bkt_kc_decisions` 是 tracker 路径产生的，**没有 `applied_count` 字段**，
    因此不能像逐 KC 方法那样直接读；必须按日志顺序自行累加。
    """
    warm: dict[int, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    full: dict[int, list[float]] = defaultdict(lambda: [0, 0.0, 0.0])
    applied: dict[int, int] = defaultdict(int)
    current = None
    targets = 0
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            uid = record["student_id"]
            if uid != current:
                applied.clear()
                current = uid
            if record["is_alias"]:
                continue
            kcs = record["knowledge_point_ids"]
            if record.get("target_scored"):
                targets += 1
                if max_records is not None and targets > max_records:
                    break
                if targets % 200_000 == 0:
                    print(f"已读 {targets:,} 个目标", flush=True)
                base = record["bkt_kc_decisions"]
                new = record["kc_decisions"]
                if base and len(base) == len(new):
                    correct = record["correct"]
                    p_base = sum(item["predicted"] for item in base) / len(base)
                    p_new = sum(item["predicted"] for item in new) / len(new)
                    error_base = (p_base - correct) ** 2
                    error_new = (p_new - correct) ** 2
                    cell = full[uid]
                    cell[0] += 1
                    cell[1] += error_base
                    cell[2] += error_new
                    if min(applied[kc] for kc in kcs) >= warm_min_history:
                        cell = warm[uid]
                        cell[0] += 1
                        cell[1] += error_base
                        cell[2] += error_new
            # 原 BKT 对每个逻辑事件都完整应用一次（w 恒为 1）。
            for kc in kcs:
                applied[kc] += 1
    return {
        "log": str(path),
        "warm_definition": f"题目所有 KC 在本题之前的原 BKT 已应用观察数最小值 >= {warm_min_history}",
        "pairing": "原 BKT 与逐 KC 暂缓（第一版规则）的题目级概率，同一目标位置",
        "warm": summarize(warm, "warm"),
        "all_targets": summarize(full, "all"),
        "note": (
            "配对数据来自第一版对称规则，其学生级差值标准差用于近似'换更新规则'类比较的离散度；"
            "非对称规则的实际离散度可能不同。最小可检出量 = 2.8016 × 学生级 bootstrap 标准误，"
            "对应双侧 5%、80% 功效。历史长度按原 BKT 口径自行累加，因为 `bkt_kc_decisions` 无 "
            "`applied_count` 字段。"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=LOG)
    parser.add_argument("--warm-min-history", type=int, default=2)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = run(args.log, args.warm_min_history, args.max_records)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for key in ("warm", "all_targets"):
        item = report[key]
        if not item.get("students"):
            continue
        print(f"\n[{item['label']}] 学生 {item['students']:,}，目标 {item['targets']:,}")
        print(f"  配对 ΔB（BKT−逐KC）      {item['paired_delta_brier']:+.6f}")
        print(f"  学生级差值标准差         {item['student_level_sd']:.4f}")
        print(f"  bootstrap 标准误         {item['bootstrap_se']:.6f}")
        print(f"  最小可检出 ΔB(80% 功效)  {item['min_detectable_delta_80pct_power']:.6f}")
        print(f"  簇大小 中位/最大         {item['cluster_size']['median']:.0f} / "
              f"{item['cluster_size']['max']:,}")
        print(f"  前 10 名学生占目标比例   {item['cluster_size']['top10_share_of_targets']:.2%}")
        print(f"  仅有 1 个目标的学生      {item['cluster_size']['students_with_1_target']:,}")
    print("\n报告:", args.output / "report.json")


if __name__ == "__main__":
    main()
