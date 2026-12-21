"""学生在一个知识点上的 BKT 掌握状态。"""

from dataclasses import dataclass


@dataclass(frozen=True)
class KnowledgeState:
    student_id: int
    knowledge_point_id: int
    mastery_probability: float
    observation_count: int = 0
    last_updated_ms: int | None = None
    last_evidence_id: str | None = None

    def __post_init__(self):
        if not 0 <= self.mastery_probability <= 1:
            raise ValueError("掌握概率必须在 [0, 1] 内")
        if self.observation_count < 0:
            raise ValueError("观察次数不能为负数")
        if self.last_updated_ms is not None and self.last_updated_ms <= 0:
            raise ValueError("更新时间戳必须为正数")
