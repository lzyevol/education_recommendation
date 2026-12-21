"""One-command Markdown delivery, with a freshly measured fixed 108-request benchmark."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import platform
from pathlib import Path

from experiments.feasibility.repair import (
    add_source_arguments, default_revision, evidence_rows, load_events,
    parameters, parse_revision, run_repair,
)


ROOT = Path(__file__).resolve().parents[2]


def report_path(path):
    """Allocate a fresh Markdown/JSON pair, including on repeated demo runs."""
    path = path.resolve()
    if path.suffix.lower() != ".md":
        raise ValueError("--out must be a Markdown (.md) file")
    for protected in (ROOT / "data", ROOT / "research", ROOT / "src"):
        if path.is_relative_to(protected):
            raise ValueError(f"output cannot be inside {protected}")
    results = ROOT / "experiments" / "results"
    if path.is_relative_to(results) and not path.is_relative_to(results / "demo"):
        raise ValueError("write this delivery under experiments/results/demo, not frozen result directories")
    candidate = path
    number = 1
    while candidate.exists() or candidate.with_suffix(".json").exists():
        number += 1
        candidate = path.with_name(f"{path.stem}-{number}.md")
    return candidate


def kc_label(kc, names):
    name = names.get(kc)
    if not name:
        return str(kc)
    label = " ".join(name.split()).replace("|", r"\|")
    return f"{label} ({kc})"


def state_table(states, names):
    """Group identical END states on the page. Preserve every evidence locator."""
    groups = defaultdict(list)
    for state in states:
        groups[state["observation_count"], state["mastery"]].append(state)
    files = {row["last_evidence_id"].rsplit(":", 4)[0]
             for row in states if row["last_evidence_id"]}
    prefix = next(iter(files)) + ":" if len(files) == 1 else ""
    lines = [f"共 {len(states)} 个 KC。掌握概率和观察数相同的 KC 合并列示。"
             "观察数为 0 时沿用先验，窗口内没有最后证据。"]
    if prefix:
        lines.append(f"最后证据 ID 共用前缀 `{prefix}`，表内列出其余完整部分 `行:位置:kc:知识点`。")
    lines += ["", "| 掌握概率 | 观察数 | 知识点与最后证据 ID |",
              "| ---: | ---: | --- |"]
    for (count, mastery), rows in sorted(groups.items()):
        entries = []
        for row in rows:
            label = kc_label(row["kc"], names)
            evidence = row["last_evidence_id"]
            entries.append(f"{label} `{evidence.removeprefix(prefix)}`" if evidence else label)
        lines.append(f"| {mastery:.10f} | {count} | {'、'.join(entries)} |")
    return lines


def render_report(source_name, student, sample, recent, benchmark, faults, command, names):
    b = benchmark
    # Only the fixed workload's request x state denominator appears in this report.
    lines = [
        f"# 作答修订报告 · 学生 {student} · {source_name}", "",
        f"这次修订改变了 **{sample['affected_states']:,} 个状态格**，"
        f"其中 **{sum(row['end_changed'] for row in sample['impact_preview'])} 个 KC** 的当前掌握概率发生变化。"
        f"下表采用 Phase 0 的窗口规则，最多取前 199 条作答。", "",
        "## 1. 当前状态（修订前 END）", "",
        *state_table(sample["current_states"], names),
    ]
    lines += ["", "## 2. 最近 10 条作答的证据链", "",
              "行、窗口和位置均从 0 开始。把任一完整证据 ID 复制给 `--revise`，修订会覆盖所属题目的全部 KC。", "",
              "| 答案 | 来源行 / 窗口 / 位置 | 知识点与完整证据 ID |",
              "| ---: | --- | --- |"]
    for row in recent:
        ids = "、".join(f"{kc_label(int(value.rsplit(':kc:', 1)[1]), names)} `{value}`"
                       for value in row["evidence_ids"])
        lines.append(f"| {row['correct']} | {row['source_row']} / {row['window_index']} / {row['position']} | {ids} |")
    revision = sample["revision"]
    revise = f"{revision['kind']}:{revision['event_id']}"
    if revision["kind"] == "modify":
        revise += f":{revision['new_correct']}"
    fault_flag = f" --faults {','.join(faults)}" if faults else ""
    change = (f"答案由 {sample['original_answer']} 改为 {revision['new_correct']}"
              if revision["kind"] == "modify" else f"撤销原答案为 {sample['original_answer']} 的作答")
    lines += ["", "## 3. 影响预览", "",
              f"{change}。记忆版本 **{sample['previous_version']} → {sample['version']}**，"
              f"一次提交 {len(sample['correction_chain']['kc_corrections'])} 条 KC 重放链。", "",
              "```powershell",
              f'python -m experiments.feasibility.repair --source {source_name} --student {student}{fault_flag} --revise "{revise}"',
              "```", "",
              "按 KC 列出受影响的状态格。首个变化位置使用学生原序列下标，END 表示当前状态。", "",
              "| 受影响 KC | 状态格数 | 首个变化位置 | 该处改前 → 改后 | END 改前 → 改后 |",
              "| --- | ---: | ---: | --- | --- |"]
    changed = [row for row in sample["impact_preview"] if row["affected_in_state_domain"]]
    for row in changed:
        first = row["first_change"]
        end_change = f"{row['before']:.10f} → {row['after']:.10f}" if row["end_changed"] else "未变"
        lines.append(f"| {kc_label(row['kc'], names)} | {row['changed_cells']} | {first['target_position']} | "
                     f"{first['before']:.10f} → {first['after']:.10f} | {end_change} |")
    if not changed:
        lines.append("| 无 | 0 | — | — | 未变 |")
    lines += ["", f"个案与全量重放最大差为 `{sample['max_abs_difference']:.3g}`。"
              f"B1 全量重放 {sample['b1_replay_ops']:,} 次，B4 局部重放 {sample['b4_replay_ops']:,} 次。"
              "同名 JSON 的 `sample.correction_chain.kc_corrections` 保留每个 KC 的版本重放链。", "",
              "## 4. 固定 108 次修订的复现结果", "",
              "每次从开发原表 Fold 0—3 重跑 18 名学生 × 3 个位置 × 改答或撤销。切换展示个案的数据源不改变这组负载。", "",
              "| 指标 | 结果 | 口径 |", "| --- | ---: | --- |",
              f"| 一致性最大差 | {b['max_abs_difference']:.3g} | ≤1e-12：{'通过' if b['max_abs_difference'] <= 1e-12 else '失败'} |",
              f"| 受影响请求 × 状态格 | {b['affected_states']:,} / {b['total_states']:,} = {100*b['affected_ratio']:.4f}% | Phase 0：0.2728% |",
              "| 事件级修复 | **p95 15—21 ms** | 含原子版本与逐 KC 证据链开销，跨两次独立运行 |", "",
              "每个请求计入幸存历史目标和 END 的全部观测 KC，撤销的目标除外。相同状态跨请求重复计数。掌握概率绝对差 >1e-9 才计为受影响。", "",
              "每请求热身后测 5 次取中位数，再跨请求取 median 和 p95。区间按整毫秒概述 WO-A 两次独立验收结果。"
              "本次运行的精确分位数和逐次计时保存在同名 JSON 的 `benchmark` 中。", "",
              f"本个案的合成注入为 `{','.join(faults) if faults else '无'}`。人工修订及合成故障仅用于演示与自检，不能据此推算平台错误率。", "",
              "复跑整页报告", "", f"```powershell\n{command}\n```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_source_arguments(parser)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        directory = ROOT / "experiments/results/demo"
        if args.source == "synthetic":
            directory = directory / args.source
        out = report_path(args.out or directory / "report.md")
        sidecar = out.with_suffix(".json")
        faults = tuple(filter(None, args.faults.split(",")))
        source, events = load_events(args.source, args.student, faults=faults)
        revision = parse_revision(args.revise, events) if args.revise else default_revision(events)
        sample = run_repair(events, revision, parameters(args.source, args.student))
        from experiments.feasibility.demo_workload import run_workload
        benchmark = run_workload()
        recent = evidence_rows(events)
        command = f'python -m experiments.feasibility.demo --source {args.source} --student {args.student}'
        if faults:
            command += f" --faults {','.join(faults)}"
        if args.revise:
            command += f' --revise "{args.revise}"'
        report = render_report(args.source, args.student, sample, recent, benchmark, faults, command,
                               source.kc_names())
        if not (sample["consistency_pass"] and benchmark["consistency_pass"]
                and benchmark["affected_states_match"] and benchmark["max_abs_difference"] <= 1e-12):
            raise AssertionError("consistency gate failed; no report published")
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"source": args.source, "student": args.student,
                   "field_mapping": source.describe(), "sample": sample,
                   "recent_evidence": recent, "benchmark": benchmark,
                   "fault_ledger": [row for row in getattr(source, "fault_ledger", ())
                                    if row["student_id"] == args.student],
                   "environment": {"python": platform.python_version(), "platform": platform.platform()}}
        with sidecar.open("x", encoding="utf-8") as file:
            json.dump(payload, file, ensure_ascii=False, indent=2)
            file.write("\n")
        with out.open("x", encoding="utf-8") as file:
            file.write(report)
        print(json.dumps({"report": str(out), "audit": str(sidecar),
                          "requests": benchmark["request_count"],
                          "max_abs_difference": benchmark["max_abs_difference"],
                          "affected_states": benchmark["affected_states"],
                          "total_states": benchmark["total_states"],
                          "repair_ms_median": benchmark["repair_ms_median"],
                          "repair_ms_p95": benchmark["repair_ms_p95"]}))
    except (ValueError, FileExistsError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
