"""第一版可解释证据规则：近期两次同 KC 原始答案一致时暂缓首次反向。"""

from collections import defaultdict, deque
from dataclasses import dataclass

from src.data.learning_event import LearningEvent


RULE_VERSION = "first_conflict_binary_v1"


@dataclass(frozen=True)
class EvidenceDecision:
    event_id: str
    knowledge_point_id: int
    weight: int
    phase: str  # first, sustained, return, ordinary
    reason: str
    history_support: int
    time_gap_ms: int | None
    rule_version: str = RULE_VERSION


class EvidenceEvaluator:
    """历史按去重后的逻辑题目事件写入，包括暂缓的原始答案。"""

    def __init__(self):
        self.history = defaultdict(lambda: deque(maxlen=2))
        self.active_reference: dict[tuple[int, int], int] = {}
        self.committed: dict[str, tuple[LearningEvent, tuple[EvidenceDecision, ...]]] = {}

    def decide(self, event: LearningEvent) -> tuple[EvidenceDecision, ...]:
        if event.event_id in self.committed:
            old_event, old_decisions = self.committed[event.event_id]
            if old_event != event:
                raise ValueError("相同逻辑事件 ID 对应不同内容")
            return old_decisions
        result = []
        for kc in event.knowledge_point_ids:
            key = (event.student_id, kc)
            recent = self.history[key]
            reference = self.active_reference.get(key)
            support = 0
            if reference is not None:
                if event.correct != reference:
                    phase, weight, reason = "sustained", 1, "持续反向，完整更新一次"
                else:
                    phase, weight, reason = "return", 1, "答回原参照，结束冲突轮次"
            elif len(recent) == 2 and recent[0][1] == recent[1][1] and event.correct != recent[1][1]:
                phase, weight, reason = "first", 0, "近期两次原始答案一致，首次反向暂缓"
                support = 2
            else:
                phase, weight, reason = "ordinary", 1, "历史不足或近期不一致，完整更新"
                if len(recent) == 2 and recent[0][1] == recent[1][1]:
                    support = 2
            gap = event.timestamp_ms - recent[-1][2] if recent else None
            result.append(EvidenceDecision(event.event_id, kc, weight, phase, reason, support, gap))
        return tuple(result)

    def commit(self, event: LearningEvent, decisions: tuple[EvidenceDecision, ...]) -> None:
        """仅在记忆原子提交成功后写入原始历史，暂缓答案也写入。"""
        decisions = tuple(decisions)
        if event.event_id in self.committed:
            if self.committed[event.event_id] != (event, decisions):
                raise ValueError("重复逻辑事件的内容或决策不同")
            return
        if tuple(d.knowledge_point_id for d in decisions) != event.knowledge_point_ids:
            raise ValueError("历史写入的逐 KC 决策不匹配")
        for decision in decisions:
            key = (event.student_id, decision.knowledge_point_id)
            if decision.phase == "first":
                self.active_reference[key] = self.history[key][-1][1]
            elif decision.phase == "return":
                self.active_reference.pop(key, None)
            # 即使 weight=0，也必须写入原始作答供持续冲突检测。
            self.history[key].append((event.event_id, event.correct, event.timestamp_ms))
        self.committed[event.event_id] = (event, decisions)
