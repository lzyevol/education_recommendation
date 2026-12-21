"""用合成作答演示一次历史纠错如何影响累计记忆和 Top-5 推荐。"""

from itertools import combinations, islice

from src.data.learner_memory import LearnerMemory
from src.data.sources import SyntheticSource
from src.knowledge.estimator import BKTParameters
from src.memory.updater import EvidenceCorrection, correct_event
from src.recommendation.recommender import QuestionItem, rank_with_scores


def main():
    source = SyntheticSource(seed=20261214, faults=("answer",))
    memory = LearnerMemory(student_id=1)
    events = list(islice(source.iter_events(student_ids={memory.student_id}), 36))
    # 演示用固定参数。候选题覆盖 5 个单知识点和 10 种双知识点组合。
    params = BKTParameters(initial_mastery=0.5, transition=0.05, guess=0.2, slip=0.15)
    skills = range(1, 6)
    groups = [(kc,) for kc in skills] + list(combinations(skills, 2))
    catalog = [QuestionItem(i, group, 0.7) for i, group in enumerate(groups, start=1)]
    answered = {event.question_id for event in events}
    for event in events:
        memory.process_event(event, params)

    # 合成源记录了故意翻转的答案。真实场景需要人工确认更正内容。
    fault = next(row for row in source.fault_ledger if row["student_id"] == memory.student_id)
    kc = fault["before"]["skill"]
    answer = fault["before"]["score"]

    def show_version():
        mastery = {k: state.mastery_probability for k, state in memory.knowledge_states.items()}
        ranked = rank_with_scores(catalog, mastery, params, answered)
        print(f"版本 {memory.memory_version} | 知识点 {kc} 掌握概率 {mastery[kc]:.4f} "
              f"| 推荐题号 {[row.item.item_id for row in ranked[:5]]}")

    print(f"合成学生 {memory.student_id}，共 {len(events)} 次作答，按预测答对率接近 70% 排序")
    show_version()
    change = correct_event(memory, fault["event_id"],
                           EvidenceCorrection("answer", answer, "恢复合成源中被翻转的答案"),
                           params)
    print(f"第 {fault['sequence'] + 1} 次作答从 {fault['after']['score']} 改为 {answer}，"
          f"重放该知识点的 {len(change.replay_chains[kc])} 条观察")
    show_version()


if __name__ == "__main__":
    main()
