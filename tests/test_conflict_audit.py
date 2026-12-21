"""E1 前提检验的口径测试：用合成日志固定回带与匹配基线的定义。"""

import json
import tempfile
import unittest
from pathlib import Path

from experiments.conflict_audit import audit


def record(uid, correct, kc=10, qid=100, phase=None, gap=None):
    return {
        "student_id": uid,
        "question_id": qid,
        "knowledge_point_ids": [kc],
        "correct": correct,
        "kc_decisions": (
            [] if phase is None else
            [{"kc": kc, "phase": phase, "w": 0, "gap_ms": gap}]
        ),
    }


class ConflictAuditTests(unittest.TestCase):
    def run_audit(self, records):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.jsonl"
            path.write_text(
                "\n".join(json.dumps(item, ensure_ascii=False) for item in records) + "\n",
                encoding="utf-8",
            )
            return audit(path)

    def test_return_after_two_correct_then_wrong(self):
        report = self.run_audit([
            record(1, 1), record(1, 1), record(1, 0, phase="first", gap=1000), record(1, 1),
        ])
        self.assertEqual(report["first_conflicts"], 1)
        self.assertEqual(report["overall"]["observed"], 1)
        self.assertEqual(report["by_conflict_type"]["prev=1(先两次答对)"]["return_rate"], 1.0)
        self.assertIsNone(report["by_conflict_type"].get("prev=0(先两次答错)"))

    def test_sustained_after_two_wrong_then_correct(self):
        report = self.run_audit([
            record(1, 0), record(1, 0), record(1, 1, phase="first"), record(1, 0),
        ])
        item = report["by_conflict_type"]["prev=0(先两次答错)"]
        self.assertEqual(item["conflicts"], 1)
        self.assertEqual(item["return_rate"], 1.0)

    def test_censored_when_no_following_same_kc(self):
        report = self.run_audit([
            record(1, 1), record(1, 1), record(1, 0, phase="first"),
        ])
        overall = report["overall"]
        self.assertEqual(overall["conflicts"], 1)
        self.assertEqual(overall["censored"], 1)
        self.assertEqual(overall["observed"], 0)
        self.assertIsNone(overall["return_rate"])

    def test_matched_baseline_shares_one_definition(self):
        # 两段序列：一段延续正确，一段先两对后错；匹配基线必须把两者放进不同列。
        report = self.run_audit([
            record(1, 1, kc=10), record(1, 1, kc=10), record(1, 1, kc=10), record(1, 1, kc=10),
            record(1, 1, kc=11), record(1, 1, kc=11), record(1, 0, kc=11, phase="first"), record(1, 1, kc=11),
        ])
        cell = report["matched_baseline"]["a=1"]
        self.assertEqual(cell["continue_n"], 1)
        self.assertEqual(cell["next_equals_a_when_history_continues"], 1.0)
        self.assertEqual(cell["conflict_n"], 1)
        self.assertEqual(cell["next_equals_a_when_conflict"], 1.0)
        self.assertEqual(cell["delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
