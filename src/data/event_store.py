"""统一的 Question/KC 原始 CSV 与标准化 JSONL 流式读取接口。"""

import json
from dataclasses import fields
from pathlib import Path
from typing import Iterator, Literal

from src.data.kc_observation import KCObservation
from src.data.learning_event import LearningEvent
from src.data.xes_loader import PaddingPosition, iter_xes_events, iter_xes_kc_observations


Level = Literal["question", "kc"]
Format = Literal["csv", "jsonl"]
Record = LearningEvent | KCObservation


def iter_jsonl_events(path: Path, level: Level = "question") -> Iterator[Record]:
    """读取完整标准化文件，也兼容旧版题目级样本 JSONL。"""
    if level not in ("question", "kc"):
        raise ValueError("level 必须为 question 或 kc")
    record_type = LearningEvent if level == "question" else KCObservation
    field_names = {field.name for field in fields(record_type)}
    required = field_names - {"window_index", "position_role"}
    with Path(path).open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                raise ValueError(f"{path} 第 {line_number} 行为空")
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("JSON 须为对象")
                missing = required - data.keys()
                extra = data.keys() - field_names
                if missing or extra:
                    raise ValueError(f"字段不匹配，缺失={sorted(missing)}，多余={sorted(extra)}")
                if level == "question":
                    if not isinstance(data["knowledge_point_ids"], list):
                        raise ValueError("knowledge_point_ids 须为 JSON 数组")
                    data["knowledge_point_ids"] = tuple(data["knowledge_point_ids"])
                yield record_type(**data)
            except (json.JSONDecodeError, TypeError, ValueError) as error:
                raise ValueError(f"{path} 第 {line_number} 行: {error}") from error


def iter_records(
    path: Path,
    *,
    level: Level,
    format: Format,
    student_ids: set[int] | None = None,
    folds: set[int] | None = None,
    max_rows: int | None = None,
    include_padding: bool = False,
) -> Iterator[Record | PaddingPosition]:
    """按文件原顺序迭代；过滤学生不改变原始来源位置。"""
    if level not in ("question", "kc") or format not in ("csv", "jsonl"):
        raise ValueError("level 和 format 必须显式指定为支持的值")
    if format == "jsonl":
        if max_rows is not None or include_padding:
            raise ValueError("JSONL 不包含填充位置；max_rows 只适用于原始 CSV")
        records = iter_jsonl_events(path, level)
    elif level == "question":
        records = iter_xes_events(
            path, max_rows=max_rows, include_padding=include_padding,
            student_ids=student_ids, folds=folds,
        )
    else:
        records = iter_xes_kc_observations(
            path, max_rows=max_rows, include_padding=include_padding,
            student_ids=student_ids, folds=folds,
        )
    for record in records:
        if (student_ids is None or record.student_id in student_ids) and (
            folds is None or record.fold in folds
        ):
            yield record
