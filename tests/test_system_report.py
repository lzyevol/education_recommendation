"""Read-only rendering from in-memory teaching examples."""

import unittest
from copy import deepcopy
from dataclasses import asdict

from src.data.knowledge_state import KnowledgeState
from src.knowledge.estimator import BKTParameters
from src.system.model import Model
from src.system.report import render_report


def _snapshot():
    model = Model(BKTParameters(0.91, 0.05, 0.2, 0.15), {3: 0.65}, 1, "c" * 64)
    event = "fixture:attempt:221"
    ids = ["practice_log.csv:1:21:kc:3", "practice_log.csv:1:21:kc:8"]
    return {
        "source": "xes3g5m", "student_id": 7, "version": 223, "view": "capped",
        "model": model.describe(), "faults": [],
        "states": [asdict(KnowledgeState(7, 3, 0.6512345678901234, 2, 2300, ids[0])),
                   asdict(KnowledgeState(7, 8, 0.91))],
        "recent": [{"event_id": event, "correct": 0, "evidence_ids": ids,
                    "source_row": 1, "window_index": None, "position": 21}],
        "revision": {"version": 223, "event_id": event, "action": "modify", "value": 0,
                     "reason": "重核原作答", "kcs": [3, 8],
                     "changes": [{"kc_id": 3, "before": 0.81, "after": 0.6512345678901234}]},
    }


class SystemReportTests(unittest.TestCase):
    def test_selected_view_matches_revision_and_preserves_precision_and_ids(self):
        snapshot = _snapshot()
        original = deepcopy(snapshot)
        text = render_report(snapshot, {3: "排列问题", 8: "  "})
        self.assertEqual(snapshot, original)
        self.assertEqual(text, render_report(snapshot, {3: "排列问题"}))
        self.assertIn("学生 7 · capped END · 版本 223", text)
        self.assertNotIn("累计", text)
        self.assertIn("整题改答为 0", text)
        self.assertIn("重核原作答", text)
        self.assertIn("| 排列问题 (3) | 0.81 | 0.6512345678901234 |", text)
        self.assertIn("| 8 | 0.91 | 0 | — |", text)
        self.assertIn("| 1 / — / 21 | 0 |", text)
        for identifier in snapshot["recent"][0]["evidence_ids"]:
            self.assertIn(f"`{identifier}`", text)
        for field in ("外层评价折 1", "α=5", "L0=0.91", "G=0.20", "T=0.05", "S=0.15",
                      "逐 KC 初值", "c" * 64):
            self.assertIn(field, text)

    def test_revoke_retains_committed_version_when_no_probability_changed(self):
        snapshot = _snapshot()
        snapshot.update(view="cumulative", source="synthetic", faults=["duplicate"],
                        model=Model(BKTParameters(0.91, 0.05, 0.2, 0.15), {}, None, "d" * 64).describe())
        snapshot["revision"].update(action="revoke", value="revoked", changes=[])
        text = render_report(snapshot, {})
        self.assertIn("累计 · 版本 223", text)
        self.assertNotIn("capped END", text)
        self.assertIn("整题撤销", text)
        self.assertIn("掌握概率未发生变化", text)
        self.assertIn("故障注入为 duplicate", text)
        self.assertIn("不能据此估计真实平台错误率", text)
        self.assertIn("回退冻结外折 0 的 L0", text)
        self.assertNotIn("α=", text)

    def test_pasted_markdown_and_html_are_inert(self):
        snapshot = _snapshot()
        snapshot["revision"]["reason"] = "核对\n# 伪造标题\n![图](bad) |`注入` <img src=x>\u202e"
        text = render_report(snapshot, {3: "组合|应用 *题* </details>"})
        for raw in ("# 伪造标题", "![图](bad)", "`注入`", "<img", "\u202e", "</details>", "*题*"):
            self.assertNotIn(raw, text)
        self.assertIn("核对", text)
        self.assertIn("组合&#124;应用", text)
        self.assertIn("&lt;img", text)

    def test_long_state_table_keeps_all_rows_and_prioritizes_revision(self):
        snapshot = _snapshot()
        snapshot["states"].extend(asdict(KnowledgeState(7, i, 0.87, 1, 4500 + i, f"last-{i}"))
                                  for i in range(10, 24))
        text = render_report(snapshot, {})
        self.assertIn("查看其余 8 个知识点", text)
        self.assertLess(text.index("| 8 | 0.91"), text.index("<details>"))
        for i in range(10, 24):
            self.assertEqual(text.count(f"`last-{i}`"), 1)

    def test_original_version_does_not_invent_revision_and_rejects_mixed_inputs(self):
        snapshot = _snapshot()
        text = render_report(dict(snapshot, version=0, states=[], revision=None, recent=[]), {})
        self.assertNotIn("本版本修订", text)
        self.assertIn("尚无知识点状态", text)
        with self.assertRaises(ValueError):
            render_report(dict(snapshot, version=222), {})
        with self.assertRaises(ValueError):
            render_report(dict(snapshot, student_id=8), {})
