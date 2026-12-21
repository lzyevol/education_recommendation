"""按原始 CSV 行和窗口位置流式读取两种粒度的 XES3G5M 数据。"""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal

from src.data.kc_observation import KCObservation
from src.data.learning_event import LearningEvent
from src.paths import DATASET_ROOT


Level = Literal["question", "kc"]
BASE_FIELDS = ("questions", "concepts", "responses", "timestamps")
NO_MASK_FILES = {"test_quelevel.csv", "test.csv"}


@dataclass(frozen=True)
class PaddingPosition:
    """原 CSV 的填充位置；只用于数据质量统计，不当作作答。"""

    student_id: int
    fold: int
    selectmask: int | None
    source_file: str
    source_row: int
    window_index: int
    position: int
    position_role: str = "padding"
    padding_fields_valid: bool = True


def _source_name(csv_path: Path) -> str:
    try:
        return csv_path.resolve().relative_to(DATASET_ROOT.resolve()).as_posix()
    except ValueError:
        return csv_path.name


def _iter_positions(
    csv_path: Path,
    level: Level,
    max_rows: int | None,
    include_padding: bool,
    student_ids: set[int] | None,
    folds: set[int] | None,
) -> Iterator[LearningEvent | KCObservation | PaddingPosition]:
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if max_rows is not None and (type(max_rows) is not int or max_rows < 0):
        raise ValueError("max_rows 必须为非负整数或 None")
    source_file = _source_name(path)
    window_counts: Counter[int] = Counter()

    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"fold", "uid", *BASE_FIELDS}
        if level == "kc":
            required.add("is_repeat")
        if path.name not in NO_MASK_FILES:
            required.add("selectmasks")
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} 缺少字段: {sorted(missing)}")
        has_mask = "selectmasks" in (reader.fieldnames or ())

        for row_idx, row in enumerate(reader):
            if max_rows is not None and row_idx >= max_rows:
                break
            try:
                uid = int(row["uid"])
                fold = int(row["fold"])
                window_index = window_counts[uid]
                window_counts[uid] += 1
                if (student_ids is not None and uid not in student_ids) or (
                    folds is not None and fold not in folds
                ):
                    continue
                fields = BASE_FIELDS + (("selectmasks",) if has_mask else ())
                if level == "kc":
                    fields += ("is_repeat",)
                seq = {name: row[name].split(",") for name in fields}
                lengths = {name: len(values) for name, values in seq.items()}
                if len(set(lengths.values())) != 1:
                    raise ValueError(f"序列长度不一致: {lengths}")

                for pos in range(lengths["questions"]):
                    q = seq["questions"][pos].strip()
                    mask = int(seq["selectmasks"][pos].strip()) if has_mask else None
                    if q == "-1":
                        if mask == 1:
                            raise ValueError("填充位置不能标为评价目标")
                        if include_padding:
                            padding_fields_valid = all(
                                seq[name][pos].strip() == "-1" for name in fields
                            )
                            yield PaddingPosition(
                                uid, fold, mask, source_file, row_idx, window_index,
                                pos, padding_fields_valid=padding_fields_valid,
                            )
                        continue

                    common = dict(
                        student_id=uid,
                        question_id=int(q),
                        correct=int(seq["responses"][pos].strip()),
                        timestamp_ms=int(seq["timestamps"][pos].strip()),
                        fold=fold,
                        selectmask=mask,
                        source_file=source_file,
                        source_row=row_idx,
                        window_index=window_index,
                        position=pos,
                    )
                    if level == "question":
                        kcs = tuple(int(kc) for kc in seq["concepts"][pos].strip().split("_"))
                        yield LearningEvent(
                            event_id=f"xes3g5m:{source_file}:{row_idx}:{pos}",
                            knowledge_point_ids=kcs,
                            **common,
                        )
                    else:
                        yield KCObservation(
                            knowledge_point_id=int(seq["concepts"][pos].strip()),
                            is_repeat=int(seq["is_repeat"][pos].strip()),
                            **common,
                        )
            except (TypeError, ValueError) as error:
                raise ValueError(f"{source_file} CSV 数据行 {row_idx}: {error}") from error


def iter_xes_events(
    csv_path: Path, max_rows: int | None = None, *,
    include_padding: bool = False,
    student_ids: set[int] | None = None,
    folds: set[int] | None = None,
) -> Iterator[LearningEvent | PaddingPosition]:
    """Question Level 读取器；无 mask 的原始测试记录角色为 unspecified。"""
    yield from _iter_positions(csv_path, "question", max_rows, include_padding, student_ids, folds)


def iter_xes_kc_observations(
    csv_path: Path, max_rows: int | None = None, *,
    include_padding: bool = False,
    student_ids: set[int] | None = None,
    folds: set[int] | None = None,
) -> Iterator[KCObservation | PaddingPosition]:
    """原生 KC Level 读取器；保留原始 is_repeat 和 KC 窗口位置。"""
    yield from _iter_positions(csv_path, "kc", max_rows, include_padding, student_ids, folds)
