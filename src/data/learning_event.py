"""题目级真实作答；知识点保留为完整集合，不假装是原生 KC 记录。"""

from dataclasses import dataclass


def role_from_mask(selectmask: int | None) -> str:
    """填充由原始题目 ID=-1 判断，不会构造成作答事件。"""
    if selectmask == 1:
        return "target"
    if selectmask in (-1, 0):
        return "history"
    if selectmask is None:
        return "unspecified"
    raise ValueError("selectmask 必须为 -1、0、1 或 None")


@dataclass(frozen=True)
class LearningEvent:
    """一次标准化的学生作答事件。"""

    event_id: str
    student_id: int
    question_id: int
    knowledge_point_ids: tuple[int, ...]
    correct: int
    timestamp_ms: int

    # 数据来源信息
    fold: int
    selectmask: int | None
    source_file: str
    source_row: int
    position: int
    window_index: int | None = None
    position_role: str | None = None

    def __post_init__(self):
        for name in ("student_id", "question_id", "correct", "timestamp_ms", "fold", "source_row", "position"):
            if type(getattr(self, name)) is not int:
                raise TypeError(f"{name} 必须是整数")
        if self.student_id < 0 or self.question_id < 0 or self.source_row < 0 or self.position < 0:
            raise ValueError("ID、来源行和位置不能为负数")
        if self.correct not in (0, 1) or self.timestamp_ms <= 0:
            raise ValueError("作答必须为 0/1 且时间戳必须为正数")
        if self.fold not in (-1, 0, 1, 2, 3, 4):
            raise ValueError("fold 必须为测试集 -1 或五折编号 0—4")
        if type(self.selectmask) is not int and self.selectmask is not None:
            raise TypeError("selectmask 必须为整数或 None")
        role = role_from_mask(self.selectmask)
        if self.position_role is None:
            object.__setattr__(self, "position_role", role)
        elif self.position_role != role:
            raise ValueError("position_role 与 selectmask 不一致")
        if not isinstance(self.knowledge_point_ids, tuple) or not self.knowledge_point_ids:
            raise ValueError("knowledge_point_ids 必须是非空元组")
        if any(type(kc) is not int or kc < 0 for kc in self.knowledge_point_ids):
            raise ValueError("知识点 ID 必须是非负整数")
        if len(set(self.knowledge_point_ids)) != len(self.knowledge_point_ids):
            raise ValueError("同一道题中的知识点不能重复")
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("event_id 不能为空")
        if not isinstance(self.source_file, str) or not self.source_file:
            raise ValueError("source_file 不能为空")
        if self.window_index is not None and (type(self.window_index) is not int or self.window_index < 0):
            raise ValueError("window_index 必须是非负整数或 None")

    @property
    def selected_for_evaluation(self) -> bool:
        """是否被原数据集标记为评价目标。"""
        return self.position_role == "target"
