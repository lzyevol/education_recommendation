"""全训练验证题目级相邻窗口边界审计；仅报告逻辑别名，不删除原始位置。"""

import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from experiments.evidence_study import OUTPUT, same_logical_interaction
from src.data.xes_loader import iter_xes_events
from src.paths import TRAIN_FILE


def audit(path: Path = OUTPUT / "boundary_audit.json") -> dict:
    counts = Counter()
    entries = []
    for previous, current in pairwise(iter_xes_events(TRAIN_FILE)):
        counts["physical_events"] += 1
        counts["physical_targets"] += previous.selectmask == 1
        if not same_logical_interaction(previous, current):
            continue
        counts["boundary_aliases"] += 1
        counts[f"alias_role_{current.position_role}"] += 1
        counts[f"alias_fold_{current.fold}"] += 1
        entries.append({
            "logical_event_id": previous.event_id, "alias_position_id": current.event_id,
            "student_id": current.student_id, "question_id": current.question_id,
            "knowledge_point_ids": current.knowledge_point_ids,
            "correct": current.correct, "timestamp_ms": current.timestamp_ms,
            "original_source_row": previous.source_row, "original_position": previous.position,
            "alias_source_row": current.source_row, "alias_position": current.position,
            "original_role": previous.position_role, "alias_role": current.position_role,
        })
    counts["physical_events"] += 1
    counts["physical_targets"] += current.selectmask == 1
    report = {"source_file": str(TRAIN_FILE), "counts": dict(counts), "aliases": entries,
              "rule": "same student, adjacent windows, first/last event, question, KC set, answer and timestamp"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(audit()["counts"])
