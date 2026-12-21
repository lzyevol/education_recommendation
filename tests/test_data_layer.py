import csv
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from src.data.event_store import iter_jsonl_events, iter_records
from src.data.xes_loader import PaddingPosition, iter_xes_events, iter_xes_kc_observations
from src.paths import EVENTS_SAMPLE_FILE


class DataLayerTests(unittest.TestCase):
    def setUp(self):
        test_root = Path(__file__).resolve().parent
        self.temp = tempfile.TemporaryDirectory(dir=test_root)
        self.root = Path(self.temp.name)
        if not self.root.resolve().is_relative_to(test_root):
            raise RuntimeError("临时测试路径超出项目 tests 目录")
        self.addCleanup(self.temp.cleanup)

    def write_csv(self, filename, fieldnames, rows):
        path = self.root / filename
        with path.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_question_roles_padding_and_window_order(self):
        fields = ["fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"]
        path = self.write_csv("train_valid_sequences_quelevel.csv", fields, [
            dict(fold=0, uid=7, questions="11,-1,12", concepts="2_3,-1,4", responses="1,-1,0", timestamps="1000,-1,1001", selectmasks="1,-1,-1"),
            dict(fold=0, uid=7, questions="13", concepts="5", responses="1", timestamps="1002", selectmasks="0"),
        ])
        positions = list(iter_xes_events(path, include_padding=True))
        self.assertEqual([p.position_role for p in positions], ["target", "padding", "history", "history"])
        self.assertIsInstance(positions[1], PaddingPosition)
        self.assertTrue(positions[1].padding_fields_valid)
        valid = [p for p in positions if not isinstance(p, PaddingPosition)]
        self.assertEqual([p.window_index for p in valid], [0, 0, 1])
        self.assertEqual([p.source_row for p in valid], [0, 0, 1])
        self.assertEqual(valid[0].knowledge_point_ids, (2, 3))
        self.assertEqual(len(list(iter_records(path, level="question", format="csv"))), 3)

    def test_test_original_has_no_mask_and_native_kc_repeat(self):
        question = self.write_csv("test_quelevel.csv", ["fold", "uid", "questions", "concepts", "responses", "timestamps"], [
            dict(fold=-1, uid=8, questions="13", concepts="4_5", responses="0", timestamps="2000")
        ])
        event = next(iter_xes_events(question))
        self.assertIsNone(event.selectmask)
        self.assertEqual(event.position_role, "unspecified")
        self.assertEqual(event.fold, -1)

        kc = self.write_csv("test.csv", ["fold", "uid", "questions", "concepts", "responses", "timestamps", "is_repeat", "cidxs"], [
            dict(fold=-1, uid=8, questions="13,13", concepts="4,5", responses="0,0", timestamps="2000,2000", is_repeat="0,1", cidxs="0,1")
        ])
        observations = list(iter_xes_kc_observations(kc))
        self.assertEqual([o.is_repeat for o in observations], [0, 1])
        self.assertEqual([o.position for o in observations], [0, 1])
        self.assertEqual([o.position_role for o in observations], ["unspecified"] * 2)

    def test_jsonl_roundtrip_and_old_sample(self):
        source = self.write_csv("test_quelevel.csv", ["fold", "uid", "questions", "concepts", "responses", "timestamps"], [
            dict(fold=-1, uid=8, questions="13", concepts="4_5", responses="0", timestamps="2000")
        ])
        event = next(iter_xes_events(source))
        jsonl = self.root / "events.jsonl"
        jsonl.write_text(json.dumps(asdict(event)) + "\n", encoding="utf-8")
        self.assertEqual(list(iter_jsonl_events(jsonl, "question")), [event])
        with EVENTS_SAMPLE_FILE.open(encoding="utf-8") as file:
            old = json.loads(next(file))
        old_path = self.root / "old.jsonl"
        old_path.write_text(json.dumps(old) + "\n", encoding="utf-8")
        restored = next(iter_jsonl_events(old_path, "question"))
        self.assertIsNone(restored.window_index)
        self.assertEqual(restored.position_role, "target")

    def test_missing_mask_rejected_for_train(self):
        path = self.write_csv("train_valid_sequences_quelevel.csv", ["fold", "uid", "questions", "concepts", "responses", "timestamps"], [
            dict(fold=0, uid=7, questions="1", concepts="2", responses="1", timestamps="1000")
        ])
        with self.assertRaises(ValueError):
            list(iter_xes_events(path))

    def test_row_filters_keep_original_window_index_and_padding_anomaly(self):
        fields = ["fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"]
        path = self.write_csv("train_valid_sequences_quelevel.csv", fields, [
            dict(fold=0, uid=7, questions="1,-1", concepts="2,99", responses="1,-1", timestamps="1000,-1", selectmasks="1,-1"),
            dict(fold=1, uid=7, questions="2", concepts="2", responses="0", timestamps="1001", selectmasks="1"),
            dict(fold=0, uid=7, questions="3", concepts="2", responses="1", timestamps="1002", selectmasks="1"),
            dict(fold=0, uid=8, questions="4", concepts="2", responses="1", timestamps="1003", selectmasks="1"),
        ])
        selected = list(iter_xes_events(path, student_ids={7}, folds={0}, include_padding=True))
        self.assertEqual([r.window_index for r in selected], [0, 0, 2])
        self.assertFalse(selected[1].padding_fields_valid)
        self.assertEqual([r.source_row for r in selected], [0, 0, 2])


if __name__ == "__main__":
    unittest.main()
