"""固定参数经典 BKT：先预测当前作答，再按真实答案更新。"""

from dataclasses import dataclass, replace

from src.data.kc_observation import KCObservation
from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent


@dataclass(frozen=True)
class BKTParameters:
    initial_mastery: float = 0.2  # P(L0)
    transition: float = 0.1  # P(T)
    guess: float = 0.2  # P(G)
    slip: float = 0.1  # P(S)

    def __post_init__(self):
        for name in ("initial_mastery", "transition", "guess", "slip"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} 必须在 [0, 1] 内")


@dataclass(frozen=True)
class BKTStep:
    observation: KCObservation
    predicted_correct: float  # 当前真实答案进入模型之前的预测
    posterior_mastery: float  # 看到当前答案之后、学习转移之前
    state: KnowledgeState  # 学习转移后的状态，用于预测下一次作答
    prior_mastery: float  # 当前答案进入模型之前的掌握概率


@dataclass(frozen=True)
class BKTPrediction:
    """只使用历史状态的预测，可用于严格封存的测试目标。"""

    observation: KCObservation
    predicted_correct: float
    prior_mastery: float


def predict_correct(state: KnowledgeState, params: BKTParameters) -> float:
    p = state.mastery_probability
    return p * (1 - params.slip) + (1 - p) * params.guess


def update(
    observation: KCObservation, state: KnowledgeState, params: BKTParameters
) -> BKTStep:
    if (observation.student_id, observation.knowledge_point_id) != (
        state.student_id, state.knowledge_point_id
    ):
        raise ValueError("观察与知识状态的学生或知识点不匹配")
    if state.last_updated_ms is not None and observation.timestamp_ms < state.last_updated_ms:
        raise ValueError("观察时间早于当前知识状态，请按窗口顺序处理")

    prior = state.mastery_probability
    prediction = predict_correct(state, params)
    if observation.correct:
        likelihood = prediction
        numerator = prior * (1 - params.slip)
    else:
        likelihood = 1 - prediction
        numerator = prior * params.slip
    if likelihood == 0:
        raise ValueError("当前参数赋予真实作答零概率，无法执行贝叶斯更新")

    posterior = numerator / likelihood
    next_mastery = posterior + (1 - posterior) * params.transition
    next_state = replace(
        state,
        mastery_probability=next_mastery,
        observation_count=state.observation_count + 1,
        last_updated_ms=observation.timestamp_ms,
        last_evidence_id=observation.evidence_id,
    )
    return BKTStep(observation, prediction, posterior, next_state, prior)


class BKTTracker:
    """按学生和知识点分别维护状态；一次题目作答只计一次事件。"""

    def __init__(self, params: BKTParameters | None = None):
        self.params = params or BKTParameters()
        self.states: dict[tuple[int, int], KnowledgeState] = {}
        self.question_event_count = 0
        self.kc_observation_count = 0

    def predict_event(self, event: LearningEvent) -> tuple[BKTPrediction, ...]:
        """对一道题的所有 KC 做事前预测，不读取答案、不改变状态。"""
        observations = KCObservation.from_learning_event(event)
        result = []
        for observation in observations:
            key = (observation.student_id, observation.knowledge_point_id)
            state = self.states.get(key) or KnowledgeState(
                observation.student_id,
                observation.knowledge_point_id,
                self.params.initial_mastery,
            )
            result.append(
                BKTPrediction(
                    observation=observation,
                    predicted_correct=predict_correct(state, self.params),
                    prior_mastery=state.mastery_probability,
                )
            )
        return tuple(result)

    def process_event(self, event: LearningEvent) -> tuple[BKTStep, ...]:
        observations = KCObservation.from_learning_event(event)
        # 先取得整道题所有 KC 的事前状态，再计算更新。
        prior_states = {}
        for observation in observations:
            key = (observation.student_id, observation.knowledge_point_id)
            prior_states[key] = self.states.get(key) or KnowledgeState(
                observation.student_id,
                observation.knowledge_point_id,
                self.params.initial_mastery,
            )
        steps = []
        pending = {}
        for observation in observations:
            key = (observation.student_id, observation.knowledge_point_id)
            step = update(observation, prior_states[key], self.params)
            pending[key] = step.state
            steps.append(step)
        self.states.update(pending)
        self.question_event_count += 1
        self.kc_observation_count += len(steps)
        return tuple(steps)
