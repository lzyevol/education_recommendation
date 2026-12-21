"""从已完成的 25 人 C11 日志提取事后案例，补原始时间戳和局部曲线。"""

import csv
import json
from collections import defaultdict
from pathlib import Path

from experiments.evidence_study import OUTPUT, same_logical_interaction
from src.data.xes_loader import iter_xes_events
from src.paths import PROJECT_ROOT, TRAIN_FILE


PILOT = PROJECT_ROOT / "experiments" / "results" / "pilot_25_c11"


def extract_cases(output: Path = OUTPUT / "cases") -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pilot = json.loads((PILOT / "report.json").read_text(encoding="utf-8"))
    selected = set(pilot["student_ids"])
    timestamps = {}
    alias_ids = set()
    previous = {}
    for event in iter_xes_events(TRAIN_FILE, student_ids=selected):
        old = previous.get(event.student_id)
        if old is not None and same_logical_interaction(old, event):
            alias_ids.add(event.event_id)
        timestamps[event.event_id] = event.timestamp_ms
        previous[event.student_id] = event

    sequences = defaultdict(list)
    multi_kc = defaultdict(set)
    with (PILOT / "kc_log.csv").open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if row["event_id"] in alias_ids:
                continue
            record = {
                "student_id": int(row["student_id"]),
                "knowledge_point_id": int(row["knowledge_point_id"]),
                "question_id": int(row["question_id"]),
                "answer": int(row["actual_response"]),
                "pre_prediction": float(row["predicted_probability"]),
                "pre_mastery": float(row["mastery_before"]),
                "post_mastery": float(row["mastery_after"]),
                "event_id": row["event_id"], "source_row": int(row["source_row"]),
                "position": int(row["position"]),
                "timestamp_ms": timestamps[row["event_id"]],
            }
            sequences[(record["student_id"], record["knowledge_point_id"])].append(record)
            multi_kc[row["event_id"]].add(record["knowledge_point_id"])

    cases = {key: [] for key in ("correct_run", "wrong_run", "first_reverse",
                                 "sustained_reverse", "alternating", "multi_kc")}
    for (uid, kc), records in sorted(sequences.items()):
        for index in range(len(records)):
            def add(kind, start, length):
                if len(cases[kind]) < 20:
                    cases[kind].append({"student_id": uid, "knowledge_point_id": kc,
                                        "events": records[start:start + length]})
            if index + 3 <= len(records) and all(x["answer"] == 1 for x in records[index:index + 3]):
                add("correct_run", index, 3)
            if index + 3 <= len(records) and all(x["answer"] == 0 for x in records[index:index + 3]):
                add("wrong_run", index, 3)
            if index + 3 <= len(records) and records[index]["answer"] == records[index + 1]["answer"] != records[index + 2]["answer"]:
                add("first_reverse", index, min(6, len(records) - index))
                if index + 4 <= len(records) and records[index + 3]["answer"] == records[index + 2]["answer"]:
                    add("sustained_reverse", index, min(6, len(records) - index))
            if index + 4 <= len(records) and all(records[j]["answer"] != records[j + 1]["answer"] for j in range(index, index + 3)):
                add("alternating", index, 4)
    for (uid, kc), records in sorted(sequences.items()):
        if len(cases["multi_kc"]) >= 20:
            break
        for record in records:
            if len(multi_kc[record["event_id"]]) > 1:
                cases["multi_kc"].append({"student_id": uid, "knowledge_point_id": kc,
                                          "event": record, "kc_count": len(multi_kc[record["event_id"]])})
                break

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figures = []
    for case in cases["first_reverse"][:5]:
        rows = case["events"]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        x = list(range(len(rows)))
        ax.plot(x, [item["post_mastery"] for item in rows], marker="o")
        ax.scatter(x, [item["pre_mastery"] for item in rows], marker="x", label="pre-answer mastery")
        ax.set(xlabel="Same-KC response index", ylabel="Mastery probability", ylim=(0, 1),
               title=f"Student {case['student_id']} / KC {case['knowledge_point_id']}")
        ax.set_xticks(x, [str(item["answer"]) for item in rows])
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        path = output / f"case_{case['student_id']}_{case['knowledge_point_id']}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        figures.append(str(path))

    named = None
    sequence = sequences.get((5628, 99), [])
    for index in range(len(sequence) - 4):
        if [item["answer"] for item in sequence[index:index + 5]] == [1, 1, 0, 1, 1]:
            named = {"student_id": 5628, "knowledge_point_id": 99,
                     "events": sequence[index:index + 5],
                     "note": "事后说明案例；处理第三次答案时不得使用后两次作答。"}
            break
    report = {"source": str(PILOT), "student_count": len(selected),
              "window_alias_positions_excluded": len(alias_ids),
              "case_counts": {kind: len(rows) for kind, rows in cases.items()},
              "cases": cases, "named_5628_kc99": named, "local_curves": figures,
              "note": "案例仅供规则提出和流程检查；后续答案不可作为当前决策输入。"}
    (output / "case_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    report = extract_cases()
    print(report["case_counts"])
