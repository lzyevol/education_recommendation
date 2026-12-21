"""把四份标准化 JSONL 与各自原始 CSV 逐条对账，不跨粒度比较数量。"""

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

from src.data.event_store import iter_jsonl_events, iter_records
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


def validate(name: str, input_dir: Path, max_rows: int | None) -> dict:
    source, level, filename, expected = DATASETS[name]
    path = input_dir / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    standardized = iter(iter_jsonl_events(path, level))
    count = 0
    padding = 0
    padding_field_anomalies = 0
    padding_anomaly_examples = []
    roles = Counter()
    masks = Counter()
    folds = Counter()
    student_folds = defaultdict(set)
    last_location = (-1, -1)
    start = time.monotonic()
    for record in iter_records(
        source, level=level, format="csv", max_rows=max_rows, include_padding=True
    ):
        location = (record.source_row, record.position)
        if location <= last_location:
            raise ValueError(f"{name} 原始窗口顺序异常: {location}")
        last_location = location
        student_folds[record.student_id].add(record.fold)
        if name.startswith("test_") and (record.fold != -1 or record.selectmask is not None):
            raise ValueError(f"{name} 原始测试记录的 fold/mask 与预期不一致")
        if name.startswith("train_valid_") and record.fold not in range(5):
            raise ValueError(f"{name} 训练验证 fold 超出 0—4")
        roles[record.position_role] += 1
        masks[str(record.selectmask)] += 1
        folds[str(record.fold)] += 1
        if isinstance(record, PaddingPosition):
            padding += 1
            if not record.padding_fields_valid:
                padding_field_anomalies += 1
                if len(padding_anomaly_examples) < 5:
                    padding_anomaly_examples.append(
                        {"source_row": record.source_row, "position": record.position}
                    )
            continue
        try:
            stored = next(standardized)
        except StopIteration as error:
            raise ValueError(f"{name} JSONL 在事件 {count} 之前结束") from error
        if stored != record:
            raise ValueError(
                f"{name} 第 {count} 条不一致: "
                f"CSV={record.source_row}:{record.position}, "
                f"JSONL={stored.source_row}:{stored.position}"
            )
        count += 1
    if next(standardized, None) is not None:
        raise ValueError(f"{name} JSONL 有多余事件")
    if expected is not None and max_rows is None and count != expected:
        raise ValueError(f"{name} 实际 {count} 与统计期望 {expected} 不符")
    if count == 0:
        raise ValueError(f"{name} 没有有效事件")
    cross_fold_students = sum(len(values) > 1 for values in student_folds.values())
    if cross_fold_students:
        raise ValueError(f"{name} 有 {cross_fold_students} 名学生跨 fold")
    result = {
        "source": str(source), "jsonl": str(path), "level": level,
        "valid_positions": count, "padding_positions": padding,
        "padding_field_anomalies": padding_field_anomalies,
        "padding_anomaly_examples": padding_anomaly_examples,
        "student_count": len(student_folds),
        "cross_fold_student_count": cross_fold_students,
        "expected_valid_positions": expected if max_rows is None else None,
        "position_role_counts": dict(roles), "position_mask_counts": dict(masks),
        "position_fold_counts": dict(folds), "source_match": True,
        "elapsed_seconds": round(time.monotonic() - start, 2),
        "max_rows": max_rows,
    }
    print(f"{name}: {count} 有效位置、{padding} 填充位置，逐条对账通过", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", *DATASETS], default="all")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--input-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args()
    if args.max_rows is not None and args.max_rows < 0:
        parser.error("--max-rows 必须为非负整数")
    if args.max_rows is not None and args.input_dir.resolve() == PROCESSED_DIR.resolve():
        args.input_dir = PROCESSED_DIR / "smoke"
    names = list(DATASETS) if args.only == "all" else [args.only]
    results = {name: validate(name, args.input_dir, args.max_rows) for name in names}
    filename = "standardization_validation.json" if args.max_rows is None else "standardization_smoke_validation.json"
    report = args.input_dir / filename
    tmp = report.with_name(f"{report.name}.{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, report)
    finally:
        if tmp.exists():
            tmp.unlink()
    print("验证报告:", report)


if __name__ == "__main__":
    main()
