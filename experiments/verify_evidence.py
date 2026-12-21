"""用相同逻辑事件与别名表独立重放，检查追溯、版本、幂等和目标数。"""

import json
import random
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from experiments.evidence_study import C11, Comparison, OUTPUT
from src.data.learner_memory import LearnerMemory
from src.data.xes_loader import iter_xes_events
from src.evidence.evaluator import EvidenceEvaluator, RULE_VERSION
from src.paths import PROJECT_ROOT, TRAIN_FILE


def replay(events, limit=None):
    memory = LearnerMemory(events[0].student_id)
    evaluator = EvidenceEvaluator()
    for event in events[:limit]:
        decisions = evaluator.decide(event)
        memory.process_decisions(event, C11, decisions)
        evaluator.commit(event, decisions)
    return memory, evaluator


def state_tuple(state):
    if state is None:
        return (C11.initial_mastery, 0, None)
    return (state.mastery_probability, state.observation_count, state.last_evidence_id)


def verify(output: Path = OUTPUT / "verification") -> dict:
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    pilot = json.loads((PROJECT_ROOT / "experiments" / "results" / "pilot_25_c11" / "report.json").read_text(encoding="utf-8"))
    selected = set(pilot["student_ids"])
    # 25 人样本没有边界别名；加入 Fold 4 实际出现别名的学生，避免空集合验收。
    alias_students = set()
    with (OUTPUT / "fold4" / "decision_log.jsonl").open("r", encoding="utf-8") as source:
        for line in source:
            if '"is_alias": true' in line:
                alias_students.add(json.loads(line)["student_id"])
    selected.update(alias_students)
    comparison = Comparison(output, write_log=False)
    physical = defaultdict(list)
    try:
        for event in iter_xes_events(TRAIN_FILE, student_ids=selected):
            physical[event.student_id].append(event)
            comparison.feed(event)
        compared = comparison.report()
    finally:
        comparison.close()
    logical = {uid: [event for event in events if event.event_id not in comparison.aliases]
               for uid, events in physical.items()}
    # 别名表出自与在线回放完全一致的折叠器，评分资格由 comparison 独立核对。
    alias_check = sum(original in {e.event_id for e in logical[uid]}
                      for uid, events in physical.items() for e in events
                      if (original := comparison.aliases.get(e.event_id)) is not None)
    full = {uid: replay(events)[0] for uid, events in logical.items()}
    trace_total = trace_ok = 0
    pairs = []
    for uid, events in logical.items():
        memory = full[uid]
        if memory.memory_version != len(events):
            raise AssertionError("逻辑事件数与记忆版本不一致")
        for version, event in enumerate(events, 1):
            record = memory.trace_evidence(event.event_id)
            for kc_index, item in enumerate(record.kc_decisions):
                trace_total += 1
                if (record.version == version and item.observation.source_row == event.source_row
                        and item.observation.position == event.position
                        and item.observation.source_file == event.source_file
                        and item.observation.fold == event.fold
                        and item.observation.selectmask == event.selectmask
                        and item.observation.window_index == event.window_index
                        and item.observation.student_id == event.student_id
                        and item.observation.question_id == event.question_id
                        and item.observation.timestamp_ms == event.timestamp_ms
                        and item.observation.is_repeat == int(kc_index > 0)
                        and item.observation.correct == event.correct
                        and item.evidence.rule_version == RULE_VERSION
                        and item.evidence.phase in ("ordinary", "first", "sustained", "return")
                        and item.evidence.weight in (0, 1)
                        and 0 <= item.predicted_correct <= 1
                        and item.prior_state is not None and item.next_state is not None):
                    trace_ok += 1
                pairs.append((uid, version, item.observation.knowledge_point_id))
    rng = random.Random(20261126)
    alias_pairs = [pair for pair in pairs if pair[0] in alias_students]
    chosen = rng.sample(alias_pairs, min(20, len(alias_pairs)))
    chosen_set = set(chosen)
    remaining = [pair for pair in pairs if pair not in chosen_set]
    chosen += rng.sample(remaining, min(100 - len(chosen), len(remaining)))
    version_passed = 0
    for uid, version, kc in chosen:
        independent, _ = replay(logical[uid], version)
        expected = state_tuple(independent.get_state(kc))
        actual = state_tuple(full[uid].state_at(version, kc))
        if (abs(expected[0] - actual[0]) <= 1e-12 and expected[1:] == actual[1:]):
            version_passed += 1
    idempotence_checked = idempotence_passed = 0
    for uid, events in logical.items():
        memory = full[uid]
        for event in events[:4]:
            original = memory.trace_evidence(event.event_id)
            before = (memory.memory_version, len(memory.update_history), dict(memory.knowledge_states))
            decision_tuple = tuple(item.evidence for item in original.kc_decisions)
            same = memory.process_decisions(event, C11, decision_tuple)
            idempotence_checked += 1
            if same is original and before == (memory.memory_version, len(memory.update_history), dict(memory.knowledge_states)):
                idempotence_passed += 1
            changed = replace(event, correct=1 - event.correct)
            try:
                memory.process_decisions(changed, C11, decision_tuple)
            except ValueError:
                idempotence_passed += 1
            idempotence_checked += 1
            changed_decisions = (replace(decision_tuple[0], weight=1 - decision_tuple[0].weight),
                                 *decision_tuple[1:])
            try:
                memory.process_decisions(event, C11, changed_decisions)
            except ValueError:
                idempotence_passed += 1
            idempotence_checked += 1
    report = {
        "selected_students": len(selected), "alias_students": sorted(alias_students),
        "physical_events": sum(map(len, physical.values())),
        "logical_events": sum(map(len, logical.values())),
        "alias_count": len(comparison.aliases), "alias_trace_success": alias_check,
        "physical_targets": compared["physical_target_positions"],
        "scored_targets": compared["methods"]["per_kc"]["scored_target_positions"],
        "trace_checked": trace_total, "trace_complete": trace_ok,
        "version_pairs_checked": len(chosen), "version_pairs_passed": version_passed,
        "idempotence_checks": idempotence_checked, "idempotence_passed": idempotence_passed,
        "bkt_logged_w1_equal_checks": compared["bkt_logged_w1_equal_checks"],
        "note": "独立重放与在线回放使用同一原始顺序、逻辑别名表和目标保留规则。",
    }
    if (alias_check != len(comparison.aliases) or trace_total != trace_ok or
            version_passed != len(chosen) or idempotence_passed != idempotence_checked or
            report["physical_targets"] != report["scored_targets"]):
        raise AssertionError("验收检查未全部通过")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(verify(), ensure_ascii=False, indent=2))
