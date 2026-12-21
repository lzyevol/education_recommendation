"""学生记忆：按题目事件记录证据、状态变化、版本和显式冲突。

KnowledgeState 只描述单个知识点的当前掌握状态；这里管理产生状态的证据
及其决策历史。一个事件的多个 KC 更新被视为同一笔原子提交。
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent
from src.knowledge.estimator import BKTParameters, BKTStep, predict_correct, update
from src.evidence.evaluator import EvidenceDecision


@dataclass(frozen=True)
class KCDecisionRecord:
    observation: KCObservation
    evidence: EvidenceDecision
    prior_state: KnowledgeState
    predicted_correct: float
    next_state: KnowledgeState

    @property
    def jump(self) -> float:
        return abs(self.next_state.mastery_probability - self.prior_state.mastery_probability)


@dataclass(frozen=True)
class MemoryUpdate:
    """一个题目事件对应一个记忆版本，不复制整份记忆。"""

    version: int
    decision: str  # apply 或 defer
    event: LearningEvent
    reason: str | None
    previous_states: tuple[KnowledgeState | None, ...]
    next_states: tuple[KnowledgeState, ...]
    steps: tuple[BKTStep, ...]
    kc_decisions: tuple[KCDecisionRecord, ...] = ()


@dataclass(frozen=True)
class ConflictRecord:
    """显式记录的证据冲突，不触发模型更新。"""

    conflict_id: str
    knowledge_point_id: int
    evidence_ids: tuple[str, ...]
    reason: str
    recorded_at_version: int


@dataclass
class LearnerMemory:
    student_id: int
    knowledge_states: dict[int, KnowledgeState] = field(default_factory=dict)
    evidence_records: dict[str, MemoryUpdate] = field(default_factory=dict)
    memory_version: int = 0
    update_history: list[MemoryUpdate] = field(default_factory=list)
    conflict_records: list[ConflictRecord] = field(default_factory=list)
    last_updated_ms: int | None = None
    initial_mastery_by_kc: Mapping[int, float] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if type(self.student_id) is not int or self.student_id < 0:
            raise ValueError("student_id 必须是非负整数")
        if self.knowledge_states or self.evidence_records or self.update_history or self.memory_version:
            raise ValueError("请通过记忆更新接口建立状态与历史，不要传入预填充记录")
        if self.initial_mastery_by_kc is not None:
            if not isinstance(self.initial_mastery_by_kc, Mapping):
                raise TypeError("逐 KC 初值必须为映射")
            priors = dict(self.initial_mastery_by_kc)
            for kc, value in priors.items():
                if type(kc) is not int or kc < 0:
                    raise ValueError("知识点 ID 必须是非负整数")
                if type(value) not in (int, float) or not 0 <= value <= 1:
                    raise ValueError(f"知识点 {kc} 的初值必须在 [0, 1] 内")
            self.initial_mastery_by_kc = priors

    def initial_mastery(self, kc: int, params: BKTParameters) -> float:
        """首次更新与修订重放共用同一份初值，缺失时沿用全局初值。"""
        if self.initial_mastery_by_kc is None:
            return params.initial_mastery
        return self.initial_mastery_by_kc.get(kc, params.initial_mastery)

    def _check_event(self, event: LearningEvent) -> None:
        if event.student_id != self.student_id:
            raise ValueError("事件的 student_id 与 LearnerMemory 不一致")
        if not isinstance(event.event_id, str) or not event.event_id:
            raise ValueError("event_id 不能为空")
        # 同时验证事件可展开成知识点观察，并保留原始来源字段。
        KCObservation.from_learning_event(event)

    def _existing(self, event: LearningEvent, decision: str, reason: str | None) -> MemoryUpdate | None:
        previous = self.evidence_records.get(event.event_id)
        if previous is None:
            return None
        if previous.event != event:
            raise ValueError("相同 event_id 对应不同的事件内容")
        if previous.decision != decision or previous.reason != reason:
            raise ValueError("该 event_id 已作出不同决策，不能隐式改写")
        return previous

    def process_event(
        self, event: LearningEvent, params: BKTParameters
    ) -> tuple[BKTStep, ...]:
        """先产生整题所有 KC 的事前预测，再一次提交状态和版本。"""
        self._check_event(event)
        existing = self._existing(event, "apply", None)
        if existing is not None:
            return existing.steps

        observations = KCObservation.from_learning_event(event)
        before: list[KnowledgeState | None] = []
        after: list[KnowledgeState] = []
        steps: list[BKTStep] = []
        # 计算阶段不修改记忆；任何 KC 失败时，整题没有部分提交。
        for observation in observations:
            prior_state = self.knowledge_states.get(observation.knowledge_point_id)
            current_state = prior_state or KnowledgeState(
                student_id=self.student_id,
                knowledge_point_id=observation.knowledge_point_id,
                mastery_probability=self.initial_mastery(observation.knowledge_point_id, params),
            )
            step = update(observation, current_state, params)
            before.append(prior_state)
            after.append(step.state)
            steps.append(step)

        record = MemoryUpdate(
            version=self.memory_version + 1,
            decision="apply",
            event=event,
            reason=None,
            previous_states=tuple(before),
            next_states=tuple(after),
            steps=tuple(steps),
        )
        for state in after:
            self.knowledge_states[state.knowledge_point_id] = state
        self._commit(record)
        return record.steps

    def process_decisions(
        self, event: LearningEvent, params: BKTParameters,
        decisions: tuple[EvidenceDecision, ...],
    ) -> MemoryUpdate:
        """一题内逐 KC 应用/暂缓，全部校验成功后只提交一个版本。"""
        self._check_event(event)
        observations = KCObservation.from_learning_event(event)
        decisions = tuple(decisions)
        if len(decisions) != len(observations):
            raise ValueError("逐 KC 决策数与题目关联知识点数不一致")
        for observation, decision in zip(observations, decisions):
            if decision.knowledge_point_id != observation.knowledge_point_id or decision.event_id != event.event_id:
                raise ValueError("逐 KC 决策与题目事件不匹配")
            if decision.weight not in (0, 1):
                raise ValueError("第一版只支持权重 0 或 1")

        existing = self.evidence_records.get(event.event_id)
        if existing is not None:
            if existing.event != event or tuple(item.evidence for item in existing.kc_decisions) != decisions:
                raise ValueError("相同事件 ID 携带不同内容或逐 KC 决策")
            return existing

        before: list[KnowledgeState | None] = []
        after: list[KnowledgeState] = []
        steps: list[BKTStep] = []
        records: list[KCDecisionRecord] = []
        for observation, decision in zip(observations, decisions):
            kc = observation.knowledge_point_id
            previous = self.knowledge_states.get(kc)
            current = previous or KnowledgeState(self.student_id, kc, self.initial_mastery(kc, params))
            prediction = predict_correct(current, params)
            step = update(observation, current, params) if decision.weight == 1 else None
            next_state = step.state if step is not None else current
            before.append(previous)
            after.append(next_state)
            if step is not None:
                steps.append(step)
            records.append(KCDecisionRecord(observation, decision, current, prediction, next_state))

        weights = {decision.weight for decision in decisions}
        name = "mixed" if len(weights) > 1 else ("apply" if 1 in weights else "defer")
        record = MemoryUpdate(self.memory_version + 1, name, event, None, tuple(before),
                              tuple(after), tuple(steps), tuple(records))
        for item in records:
            if item.evidence.weight == 1:
                self.knowledge_states[item.observation.knowledge_point_id] = item.next_state
        self._commit(record)
        return record

    def defer_event(self, event: LearningEvent, reason: str) -> MemoryUpdate:
        """保存证据和暂缓原因，增加版本，但不改变任何 KC 概率。"""
        self._check_event(event)
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("暂缓原因不能为空")
        existing = self._existing(event, "defer", reason)
        if existing is not None:
            return existing
        record = MemoryUpdate(
            version=self.memory_version + 1,
            decision="defer",
            event=event,
            reason=reason,
            previous_states=(),
            next_states=(),
            steps=(),
        )
        self._commit(record)
        return record

    def _commit(self, record: MemoryUpdate) -> None:
        self.memory_version = record.version
        self.evidence_records[record.event.event_id] = record
        self.update_history.append(record)
        timestamp = record.event.timestamp_ms
        self.last_updated_ms = max(self.last_updated_ms or timestamp, timestamp)

    def record_conflict(
        self, knowledge_point_id: int, evidence_ids: tuple[str, ...], reason: str
    ) -> ConflictRecord:
        """人工/外部机制显式标记冲突，当前不自动判定可靠性或改概率。"""
        if type(knowledge_point_id) is not int or knowledge_point_id < 0:
            raise ValueError("knowledge_point_id 必须是非负整数")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("冲突原因不能为空")
        evidence_ids = tuple(evidence_ids)
        if len(evidence_ids) < 2 or len(set(evidence_ids)) != len(evidence_ids):
            raise ValueError("冲突至少需要两条不同证据")
        for evidence_id in evidence_ids:
            record = self.trace_evidence(evidence_id)
            if knowledge_point_id not in record.event.knowledge_point_ids:
                raise ValueError("冲突证据不属于指定知识点")
        conflict = ConflictRecord(
            conflict_id=f"conflict:{self.student_id}:{len(self.conflict_records) + 1}",
            knowledge_point_id=knowledge_point_id,
            evidence_ids=evidence_ids,
            reason=reason,
            recorded_at_version=self.memory_version,
        )
        self.conflict_records.append(conflict)
        return conflict

    def get_state(self, knowledge_point_id: int) -> KnowledgeState | None:
        return self.knowledge_states.get(knowledge_point_id)

    def get_history(self) -> tuple[MemoryUpdate, ...]:
        return tuple(self.update_history)

    def trace_evidence(self, event_id: str) -> MemoryUpdate:
        return self.evidence_records[event_id]

    def state_at(self, version: int, knowledge_point_id: int) -> KnowledgeState | None:
        """从变化日志追溯指定版本的 KC 状态；版本 0 尚未观察。"""
        if type(version) is not int or not 0 <= version <= self.memory_version:
            raise ValueError("version 超出已有记忆版本")
        for record in reversed(self.update_history[:version]):
            for state in record.next_states:
                if state.knowledge_point_id == knowledge_point_id:
                    return state
        return None
