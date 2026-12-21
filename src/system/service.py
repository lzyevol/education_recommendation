"""One model per student for ingestion, historical reads, preview and commit."""

import hashlib
import json
from dataclasses import asdict, replace
from itertools import groupby
from operator import attrgetter

from src.data.kc_observation import KCObservation
from src.data.learner_memory import LearnerMemory
from src.data.sources import create_source
from src.memory.trace import trace_event_version
from src.memory.updater import EventCorrectionUpdate, EvidenceCorrection, correct_event
from src.system.model import FrozenModels
from src.system.store import Dataset, Delta, Edit, Journal, Store
from src.system.window import capped_states


def source_for(dataset):
    options = ({"seed": dataset.seed, "faults": dataset.faults}
               if dataset.source == "synthetic" else {})
    return create_source(dataset.source, **options)


def _digest(events):
    # Hash normalized immutable input including order and physical provenance.
    raw = json.dumps([vars(e) for e in events], ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _changes(record):
    if isinstance(record, EventCorrectionUpdate):
        weights = [item.replay[0].recorded_weight for item in record.kc_corrections]
    else:
        # Frozen refit applies each original observation, with no new weighting rule.
        weights = [1] * len(record.steps)
    return tuple(sorted((Delta(s, w) for s, w in zip(record.next_states, weights, strict=True)),
                        key=lambda d: d.state.knowledge_point_id))


def _restore(uid, log, model, version):
    """Reconstruct via the original public methods, checking every saved delta."""
    expected = log.state_at(version)
    memory = LearnerMemory(uid, initial_mastery_by_kc=model.priors)
    for v in range(1, version + 1):
        if v <= len(log.events):
            memory.process_event(log.events[v - 1], model.params)
        else:
            edit = log.edits[v - len(log.events) - 1]
            correct_event(memory, edit.event_id, edit.correction, model.params)
        actual = _changes(memory.update_history[-1])
        if actual != log.deltas[v - 1] or memory.memory_version != v:
            raise ValueError(f"学生 {uid} 版本 {v} 的权重或状态与重放不一致")
    if memory.knowledge_states != expected or (version == log.version and expected != log.current):
        raise ValueError(f"学生 {uid} 版本 {version} 的累计状态校验失败")
    return memory


def effective_events(log, version):
    """Preserve original order and evidence IDs. A correction is not a new answer."""
    events = log.events[:version]
    edits = {e.event_id: e.correction for e in log.edits[:max(0, version - len(events))]}
    return tuple(e if e.event_id not in edits else replace(e, correct=edits[e.event_id].value)
                 for e in events if e.event_id not in edits or edits[e.event_id].kind != "duplicate")


def _view(log, version, view, model, uid):
    cumulative = log.state_at(version)
    if view == "cumulative":
        return cumulative
    if view != "capped":
        raise ValueError("请选择 capped 或 cumulative")
    return capped_states(effective_events(log, version), model.params, model.priors,
                         kc_ids=cumulative.keys(), student_id=uid)


def _recent(log, version, limit):
    if limit < 1:
        raise ValueError("证据条数必须为正整数")
    return [dict(event_id=e.event_id, correct=e.correct, question_id=e.question_id,
                 source_row=e.source_row, position=e.position, window_index=e.window_index,
                 evidence_ids=[o.evidence_id for o in KCObservation.from_learning_event(e)])
            for e in effective_events(log, version)[-limit:]]


def _revision(log, version, view, model, uid, after):
    if version <= len(log.events):
        return None
    edit = log.edits[version - len(log.events) - 1]
    c = edit.correction
    before = _view(log, version - 1, view, model, uid)
    changes = [dict(kc_id=kc, before=before[kc].mastery_probability,
                    after=after[kc].mastery_probability)
               for kc in sorted(after) if before[kc].mastery_probability != after[kc].mastery_probability]
    return dict(event_id=edit.event_id, action="modify" if c.kind == "answer" else "revoke",
                value=c.value if c.kind == "answer" else "revoked", reason=c.reason,
                version=version, kcs=[d.state.knowledge_point_id for d in log.deltas[version - 1]],
                changes=changes)


class LearningSystem:
    def __init__(self, store: Store, models=None):
        self.store = store
        self.models = models or FrozenModels()

    def dataset(self):
        ds = self.store.dataset()
        if ds is None:
            raise ValueError("空库，请先 ingest")
        if ds.model_hash != self.models.fingerprint:
            raise ValueError("数据库与冻结模型不一致")
        return ds

    def ingest(self, source, *, student_ids=None, faults=(), seed=20261214):
        if source != "synthetic" and faults:
            raise ValueError("仅合成源允许注入")
        ds = Dataset(source, seed if source == "synthetic" else None,
                     tuple(sorted(set(faults))), self.models.fingerprint)
        if self.store.dataset() not in (None, ds):
            raise ValueError("来源、种子、注入配置或模型不同，请使用新库")
        ids = set(student_ids) if student_ids is not None else None
        if source == "xes3g5m" and ids is not None and not ids <= self.models.assignment.keys():
            raise ValueError("所选学生不在冻结开发划分中")
        adapter = source_for(ds)
        if source == "synthetic" and ids is not None and not ids <= set(range(1, adapter.student_count + 1)):
            raise ValueError("所选学生不在合成源中")
        seen = set()
        inserted = scanned = 0
        stream = adapter.iter_events(student_ids=ids, folds={0, 1, 2, 3})
        for uid, group in groupby(stream, key=attrgetter("student_id")):
            if uid in seen:
                raise ValueError(f"学生 {uid} 的来源行不连续")
            seen.add(uid)
            events = tuple(group)
            scanned += len(events)
            digest = _digest(events)
            stored = self.store.digest(uid)
            if stored is not None:
                if stored != digest:
                    raise ValueError(f"学生 {uid} 的原始输入已变化，请使用独立空库")
                continue
            model = self.models.student(source, uid)
            memory = LearnerMemory(uid, initial_mastery_by_kc=model.priors)
            for event in events:
                memory.process_event(event, model.params)
            if len(events) != memory.memory_version:
                raise ValueError("原始事件 ID 重复")
            log = Journal(events, (), tuple(map(_changes, memory.get_history())), memory.knowledge_states)
            self.store.insert(ds, uid, digest, log)
            inserted += len(events)
        if ids is None:
            if source == "xes3g5m":
                ids = self.models.assignment.keys()
                if scanned != self.models.development_events:
                    raise ValueError("开发数据事件数与冻结范围不符，不能标记全量导入完成")
            else:
                ids = set(range(1, adapter.student_count + 1))
        if not seen or seen != ids:
            raise ValueError("未找到所选学生的完整事件")
        return dict(source=source, inserted=inserted, **self.store.counts())

    def _load(self, uid, version=None):
        ds = self.dataset()
        log = self.store.load(uid)
        if _digest(log.events) != self.store.digest(uid):
            raise ValueError(f"学生 {uid} 的原始事件摘要校验失败")
        model = self.models.student(ds.source, uid)
        v = log.version if version is None else version
        memory = _restore(uid, log, model, v)
        return ds, log, model, memory

    def state(self, uid, *, version=None, view="capped", limit=10):
        ds, log, model, memory = self._load(uid, version)
        v = memory.memory_version
        states = _view(log, v, view, model, uid)
        return dict(source=ds.source, faults=list(ds.faults), student_id=uid, version=v, view=view,
                    model=model.describe(), states=[asdict(states[k]) for k in sorted(states)],
                    recent=_recent(log, v, limit), revision=_revision(log, v, view, model, uid, states))

    def trace(self, uid, version):
        ds, _, model, memory = self._load(uid, version)
        record = trace_event_version(memory, version)
        return dict(source=ds.source, student_id=uid, version=version, view="cumulative",
                    model=model.describe(), event_id=record.target_event_id,
                    correction=asdict(record.correction),
                    replay_chains={kc: [asdict(r) for r in chain]
                                   for kc, chain in record.replay_chains.items()})

    def correct(self, evidence_id, action, value, reason, *, preview=False, view="capped",
                expected_version=None):
        if action == "modify" and value in ("0", "1"):
            correction = EvidenceCorrection("answer", int(value), reason.strip())
        elif action == "revoke" and value == "revoked":
            correction = EvidenceCorrection("duplicate", None, reason.strip())
        else:
            raise ValueError("改答须用 --action modify --to 0 或 1，撤销须用 --action revoke --to revoked")
        uid, event_id = self.store.locate(evidence_id)
        ds, log, model, memory = self._load(uid)
        # Always compute on an isolated reconstruction, never on a stored object.
        record = correct_event(memory, event_id, correction, model.params)
        v = record.version
        repeated = v <= log.version
        if not repeated:
            if expected_version is not None and expected_version != log.version:
                raise ValueError("预览版本已变化，请重新查看")
            edit = Edit(event_id, correction)
            delta = _changes(record)
            log = replace(log, edits=(*log.edits, edit), deltas=(*log.deltas, delta),
                          current=memory.knowledge_states)
        after = _view(log, v, view, model, uid)
        result = dict(source=ds.source, student_id=uid, view=view, version=v, previous_version=v-1,
                      model=model.describe(), preview=preview, repeated=repeated,
                      revision=_revision(log, v, view, model, uid, after),
                      states=[asdict(after[k]) for k in sorted(after)])
        if not repeated and not preview:
            self.store.append(uid, v - 1, edit, delta)
        return result
