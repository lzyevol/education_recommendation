"""Deterministic flat table; injected defects are demonstration fixtures only.

Ten students have 300 physical rows each and five skills. Alias claims remain
in a separate ledger: no record is silently folded or removed by the adapter.
"""

import random

from src.data.learning_event import LearningEvent
from src.data.sources.base import Source, validate_filters


FAULTS = ("answer", "duplicate", "timestamp", "alias")


class SyntheticSource(Source):
    student_count = 10
    events_per_student = 300
    kc_count = 5

    def __init__(self, *, seed: int = 20261214, faults=()):
        if type(seed) is not int:
            raise TypeError("seed must be an integer")
        if isinstance(faults, str):
            faults = tuple(item.strip() for item in faults.split(",") if item.strip())
        self.faults = tuple(dict.fromkeys(faults))
        if set(self.faults) - set(FAULTS):
            raise ValueError(f"faults must be drawn from {FAULTS}")
        self.seed = seed
        self.source_file = f"synthetic/seed-{seed}.csv"
        self._rows, self._ledger = self._generate()

    def describe(self) -> dict[str, str]:
        return {
            "student_id": "user", "question_id": "item",
            "knowledge_point_ids": "skill", "correct": "score",
            "timestamp_ms": "ts", "fold": "partition",
        }

    def _event_id(self, user, sequence):
        return f"synthetic:{self.seed}:u{user}:e{sequence}"

    def _generate(self):
        rng = random.Random(self.seed)
        rows, ledger = [], []
        for user in range(1, self.student_count + 1):
            student_rows = []
            for sequence in range(self.events_per_student):
                student_rows.append({
                    "user": user, "item": user * 1000 + sequence,
                    "skill": sequence % self.kc_count + 1,
                    "score": int(rng.random() < .6 + .04 * (sequence % self.kc_count)),
                    "ts": 1700000000000 + user * 1000000 + sequence * 1000,
                    "partition": (user - 1) % 4,
                })
            for kind, sequence in (("answer", 30), ("duplicate", 61),
                                   ("timestamp", 92), ("alias", 123)):
                if kind not in self.faults:
                    continue
                row = student_rows[sequence]
                before = dict(row)
                alias_of = None
                if kind == "answer":
                    row["score"] = 1 - row["score"]
                elif kind == "duplicate":
                    # Same logical content, separate physical row and ID.
                    row.update(student_rows[sequence - 1])
                elif kind == "timestamp":
                    # Regress across adjacent different skills, while remaining
                    # later than the previous observation of this skill.
                    row["ts"] -= 1500
                else:
                    # False alias claim: contents differ and both rows survive.
                    alias_of = self._event_id(user, sequence - 1)
                source_row = (user - 1) * self.events_per_student + sequence
                ledger.append({
                    "kind": kind, "student_id": user,
                    "event_id": self._event_id(user, sequence),
                    "evidence_id": f"{self.source_file}:{source_row}:{sequence % 200}:kc:{row['skill']}",
                    "source_row": source_row, "sequence": sequence,
                    "before": before, "after": dict(row), "alias_of": alias_of,
                    "purpose": "injected demonstration/self-check only; not a platform error rate",
                })
            rows.extend(student_rows)
        return rows, ledger

    @property
    def fault_ledger(self):
        """Independent audit of all requested injections; callers get copies."""
        return tuple({**item, "before": dict(item["before"]),
                      "after": dict(item["after"])} for item in self._ledger)

    def iter_rows(self, *, student_ids=None, folds=None, max_rows=None):
        """Expose the flat raw table; filters never change physical row IDs."""
        student_ids, folds, max_rows = validate_filters(student_ids, folds, max_rows)
        for index, row in enumerate(self._rows):
            if max_rows is not None and index >= max_rows:
                break
            if (student_ids is None or row["user"] in student_ids) and row["partition"] in folds:
                yield dict(row)

    def iter_events(self, *, student_ids=None, folds=None, max_rows=None):
        student_ids, folds, max_rows = validate_filters(student_ids, folds, max_rows)
        for source_row, row in enumerate(self._rows):
            if max_rows is not None and source_row >= max_rows:
                break
            if (student_ids is not None and row["user"] not in student_ids) or row["partition"] not in folds:
                continue
            sequence = source_row % self.events_per_student
            yield LearningEvent(
                event_id=self._event_id(row["user"], sequence),
                student_id=row["user"], question_id=row["item"],
                knowledge_point_ids=(row["skill"],), correct=row["score"],
                timestamp_ms=row["ts"], fold=row["partition"], selectmask=1,
                source_file=self.source_file, source_row=source_row,
                position=sequence % 200, window_index=sequence // 200,
            )
