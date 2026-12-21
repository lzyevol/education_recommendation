"""单个知识点的作答观察，始终保留所属题目及原始窗口位置。"""

from dataclasses import dataclass

from src.data.learning_event import LearningEvent
from src.data.learning_event import role_from_mask


@dataclass(frozen=True)
class KCObservation:
    student_id: int
    question_id: int
    knowledge_point_id: int
    correct: int
    timestamp_ms: int
    fold: int
    selectmask: int | None
    is_repeat: int
    source_file: str
    source_row: int  # 从 0 开始的 CSV 数据行，不含表头
    position: int  # 从 0 开始的窗口内位置
    window_index: int | None = None
    position_role: str | None = None

    def __post_init__(self):
        for name in (
            "student_id", "question_id", "knowledge_point_id", "timestamp_ms",
            "fold", "source_row", "position",
        ):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} 必须是整数")
        if min(self.student_id, self.question_id, self.knowledge_point_id) < 0:
            raise ValueError("学生、题目和知识点 ID 不能为负数")
        if self.timestamp_ms <= 0 or self.source_row < 0 or self.position < 0:
            raise ValueError("时间戳须为正数，来源行和位置不能为负数")
        if self.fold not in (-1, 0, 1, 2, 3, 4):
            raise ValueError("fold 必须为测试集 -1 或五折编号 0—4")
        if type(self.correct) is not int or self.correct not in (0, 1):
            raise ValueError("correct 必须为 0 或 1")
        if type(self.is_repeat) is not int or self.is_repeat not in (0, 1):
            raise ValueError("is_repeat 必须为 0 或 1")
        if not isinstance(self.source_file, str) or not self.source_file:
            raise ValueError("source_file 不能为空")
        if type(self.selectmask) is not int and self.selectmask is not None:
            raise TypeError("selectmask 必须是整数或 None")
        role = role_from_mask(self.selectmask)
        if self.position_role is None:
            object.__setattr__(self, "position_role", role)
        elif self.position_role != role:
            raise ValueError("position_role 与 selectmask 不一致")
        if self.window_index is not None and (type(self.window_index) is not int or self.window_index < 0):
            raise ValueError("window_index 必须是非负整数或 None")

    @property
    def evidence_id(self) -> str:
        return (
            f"{self.source_file}:{self.source_row}:{self.position}:"
            f"kc:{self.knowledge_point_id}"
        )

    @classmethod
    def from_learning_event(cls, event: LearningEvent) -> tuple["KCObservation", ...]:
        """将一次题目级作答展开为多个 KC 观察；repeat 是此处展开标记。"""
        if not event.knowledge_point_ids:
            raise ValueError("题目作答没有知识点")
        if len(set(event.knowledge_point_ids)) != len(event.knowledge_point_ids):
            raise ValueError("同一题目作答中有重复知识点")
        return tuple(
            cls(
                student_id=event.student_id,
                question_id=event.question_id,
                knowledge_point_id=kc_id,
                correct=event.correct,
                timestamp_ms=event.timestamp_ms,
                fold=event.fold,
                selectmask=event.selectmask,
                is_repeat=int(index > 0),
                source_file=event.source_file,
                source_row=event.source_row,
                position=event.position,
                window_index=event.window_index,
                position_role=event.position_role,
            )
            for index, kc_id in enumerate(event.knowledge_point_ids)
        )
