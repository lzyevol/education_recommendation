"""分别流式转换题目级与原生 KC 级的训练验证、原始测试数据。"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from src.data.event_store import iter_records
from src.data.xes_loader import PaddingPosition
from src.paths import DATASET_ROOT, PROCESSED_DIR


DATASETS = {
    "train_valid_question": (
        DATASET_ROOT / "question_level" / "train_valid_sequences_quelevel.csv",
        "question", "events_train_valid_question.jsonl", 4_446_374,
    ),
    "train_valid_kc": (
        DATASET_ROOT / "kc_level" / "train_valid_sequences.csv",
        "kc", "observations_train_valid_kc.jsonl", 5_139_044,
    ),
    "test_question": (
        DATASET_ROOT / "question_level" / "test_quelevel.csv",
        "question", "events_test_question.jsonl", None,
    ),
    "test_kc": (
        DATASET_ROOT / "kc_level" / "test.csv",
        "kc", "observations_test_kc.jsonl", None,
    ),
}


def write_json_atomic(path: Path, value: dict):
    tmp = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def convert(name: str, output_dir: Path, max_rows: int | None = None) -> dict:
    source, level, filename, expected = DATASETS[name]
    output = output_dir / filename
    tmp = output.with_name(f"{output.name}.{uuid4().hex}.tmp")
    count = 0
    padding = 0
    padding_field_anomalies = 0
    roles = Counter()
    folds = Counter()
    masks = Counter()
    students = set()
    max_source_row = -1
    last_position = (-1, -1)
    sha = hashlib.sha256()
    start = time.monotonic()
    try:
        with tmp.open("w", encoding="utf-8", newline="\n") as file:
            for record in iter_records(
                source, level=level, format="csv", max_rows=max_rows, include_padding=True
            ):
                current_position = (record.source_row, record.position)
                if current_position <= last_position:
                    raise ValueError(f"{name} 来源行位置未严格递增: {current_position}")
                last_position = current_position
                max_source_row = max(max_source_row, record.source_row)
                students.add(record.student_id)
                folds[str(record.fold)] += 1
                masks[str(record.selectmask)] += 1
                roles[record.position_role] += 1
                if isinstance(record, PaddingPosition):
                    padding += 1
                    padding_field_anomalies += not record.padding_fields_valid
                    continue
                line = json.dumps(asdict(record), ensure_ascii=False, separators=(",", ":")) + "\n"
                file.write(line)
                sha.update(line.encode("utf-8"))
                count += 1
        if expected is not None and max_rows is None and count != expected:
            raise ValueError(f"{name} 有效位置 {count} 与期望 {expected} 不一致")
        if count == 0:
            raise ValueError(f"{name} 没有有效事件")
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()

    result = {
        "source": str(source), "level": level, "output": str(output),
        "expected_valid_positions": expected if max_rows is None else None,
        "valid_positions": count, "padding_positions": padding,
        "padding_field_anomalies": padding_field_anomalies,
        "student_count": len(students), "sequence_rows": max_source_row + 1,
        "position_role_counts": dict(roles), "position_fold_counts": dict(folds),
        "position_mask_counts": dict(masks), "sha256": sha.hexdigest(),
        "output_bytes": output.stat().st_size,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "max_rows": max_rows,
    }
    print(
        f"{name}: valid={count}, padding={padding}, students={len(students)}, "
        f"bytes={result['output_bytes']}, seconds={result['elapsed_seconds']}",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", *DATASETS], default="all")
    parser.add_argument("--max-rows", type=int, default=None, help="只供快速检查，不用于正式全量报告")
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    if args.max_rows is not None and args.max_rows < 0:
        parser.error("--max-rows 必须为非负整数")
    if args.max_rows is not None and args.output_dir.resolve() == PROCESSED_DIR.resolve():
        args.output_dir = PROCESSED_DIR / "smoke"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    names = list(DATASETS) if args.only == "all" else [args.only]
    results = {name: convert(name, args.output_dir, args.max_rows) for name in names}
    report = args.output_dir / ("standardization_report.json" if args.max_rows is None else "standardization_smoke_report.json")
    write_json_atomic(report, results)
    print("报告:", report)


if __name__ == "__main__":
    main()
