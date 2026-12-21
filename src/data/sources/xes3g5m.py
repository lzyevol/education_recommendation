"""Development-only adapter around the existing question-level parser."""

import json
from pathlib import Path

from src.data.sources.base import Source, validate_filters
from src.data.xes_loader import iter_xes_events
from src.paths import TRAIN_FILE


class XESSource(Source):
    def __init__(self, csv_path: Path | str | None = None):
        self.csv_path = Path(csv_path) if csv_path is not None else TRAIN_FILE
        if self.csv_path.name.lower().startswith("test"):
            raise ValueError("test files are outside the demo source boundary")

    def describe(self) -> dict[str, str]:
        return {
            "student_id": "uid", "question_id": "questions",
            "knowledge_point_ids": "concepts", "correct": "responses",
            "timestamp_ms": "timestamps", "fold": "fold",
            "position_role": "selectmasks",
        }

    def kc_names(self) -> dict[int, str]:
        path = self.csv_path.parent.parent / "metadata" / "kc_routes_map.json"
        if not path.is_file():
            return {}
        names = json.loads(path.read_text(encoding="utf-8-sig"))
        return {int(kc): name.strip() for kc, name in names.items()
                if kc.isdecimal() and isinstance(name, str) and name.strip()}

    def iter_events(self, *, student_ids=None, folds=None, max_rows=None):
        student_ids, folds, max_rows = validate_filters(student_ids, folds, max_rows)
        yield from iter_xes_events(
            self.csv_path, max_rows=max_rows, student_ids=student_ids,
            folds=folds, include_padding=False,
        )


XES3G5MSource = XESSource
