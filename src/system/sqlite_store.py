"""SQLite implementation. No SQL or database objects cross the Store interface."""

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

from src.data.knowledge_state import KnowledgeState
from src.data.learning_event import LearningEvent
from src.memory.updater import EvidenceCorrection
from src.system.store import Dataset, Delta, Edit, Journal


SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE dataset (id INTEGER PRIMARY KEY CHECK(id=1), settings TEXT NOT NULL);
CREATE TABLE students (
    uid INTEGER PRIMARY KEY, digest TEXT NOT NULL, events INTEGER NOT NULL,
    version INTEGER NOT NULL CHECK(version>=events)
);
CREATE TABLE events (
    uid INTEGER NOT NULL REFERENCES students(uid), version INTEGER NOT NULL,
    event_id TEXT NOT NULL UNIQUE, question_id INTEGER NOT NULL, kcs TEXT NOT NULL,
    answer INTEGER NOT NULL, ts INTEGER NOT NULL, fold INTEGER NOT NULL, mask INTEGER,
    source_file TEXT NOT NULL, source_row INTEGER NOT NULL, position INTEGER NOT NULL,
    window_index INTEGER, PRIMARY KEY(uid,version)
) WITHOUT ROWID;
CREATE TABLE revisions (
    uid INTEGER NOT NULL REFERENCES students(uid), version INTEGER NOT NULL,
    target TEXT NOT NULL UNIQUE REFERENCES events(event_id),
    kind TEXT NOT NULL, value INTEGER, reason TEXT NOT NULL, PRIMARY KEY(uid,version)
) WITHOUT ROWID;
CREATE TABLE deltas (
    uid INTEGER NOT NULL REFERENCES students(uid), version INTEGER NOT NULL, kc INTEGER NOT NULL,
    w INTEGER NOT NULL CHECK(w IN (0,1)), mastery REAL NOT NULL,
    observations INTEGER NOT NULL, ts INTEGER, last_evidence TEXT,
    PRIMARY KEY(uid,version,kc)
) WITHOUT ROWID;
CREATE INDEX evidence ON deltas(last_evidence);
CREATE TABLE current_states (
    uid INTEGER NOT NULL, kc INTEGER NOT NULL, version INTEGER NOT NULL,
    PRIMARY KEY(uid,kc), FOREIGN KEY(uid,version,kc) REFERENCES deltas(uid,version,kc)
) WITHOUT ROWID;
PRAGMA application_id=1396264241;
PRAGMA user_version=1;
COMMIT;
"""


def _delta_row(uid, version, change):
    s = change.state
    if s.student_id != uid:
        raise ValueError("增量属于其他学生")
    return (uid, version, s.knowledge_point_id, change.weight, s.mastery_probability,
            s.observation_count, s.last_updated_ms, s.last_evidence_id)


class SQLiteStore:
    def __init__(self, path: Path, *, create=False):
        path = Path(path)
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise ValueError("未找到数据库，请先 ingest")
        self.db = sqlite3.connect(path, timeout=30)
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA cache_size=-32768")
            if create and not self.db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                self.db.executescript(SCHEMA)
            if (self.db.execute("PRAGMA application_id").fetchone()[0] != 1396264241
                    or self.db.execute("PRAGMA user_version").fetchone()[0] != 1):
                raise ValueError("不是本系统支持的数据库，请使用独立空库")
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def dataset(self):
        row = self.db.execute("SELECT settings FROM dataset WHERE id=1").fetchone()
        if row is None:
            return None
        fields = json.loads(row[0])
        fields["faults"] = tuple(fields["faults"])
        return Dataset(**fields)

    def digest(self, uid):
        row = self.db.execute("SELECT digest FROM students WHERE uid=?", (uid,)).fetchone()
        return row[0] if row else None

    def _write_changes(self, uid, start, groups):
        latest = {}
        def rows():
            for v, group in enumerate(groups, start):
                for delta in group:
                    latest[delta.state.knowledge_point_id] = v
                    yield _delta_row(uid, v, delta)

        self.db.executemany("INSERT INTO deltas VALUES (?,?,?,?,?,?,?,?)", rows())
        # The current row points to the exact, unrounded immutable state.
        self.db.executemany(
            "INSERT INTO current_states VALUES (?,?,?) "
            "ON CONFLICT(uid,kc) DO UPDATE SET version=excluded.version",
            ((uid, kc, v) for kc, v in latest.items()))

    def insert(self, dataset, uid, digest, log):
        if not log.events or log.edits or len(log.events) != log.version:
            raise ValueError("初次导入仅接受完整的原始事件流")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            self.db.execute("INSERT OR IGNORE INTO dataset VALUES (1,?)",
                            (json.dumps(asdict(dataset), sort_keys=True),))
            if self.dataset() != dataset:
                raise ValueError("来源配置或冻结模型不一致，请使用独立空库")
            existing = self.digest(uid)
            if existing == digest:
                return
            if existing is not None:
                raise ValueError("同一学生的原始输入已变更")
            self.db.execute("INSERT INTO students VALUES (?,?,?,?)",
                            (uid, digest, len(log.events), log.version))
            self.db.executemany(
                "INSERT INTO events VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                ((e.student_id, v, e.event_id, e.question_id, json.dumps(e.knowledge_point_ids),
                  e.correct, e.timestamp_ms, e.fold, e.selectmask, e.source_file,
                  e.source_row, e.position, e.window_index)
                 for v, e in enumerate(log.events, 1)))
            self._write_changes(uid, 1, log.deltas)

    def append(self, uid, expected_version, edit, changes):
        if not changes:
            raise ValueError("不能提交空修订")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            cur = self.db.execute("UPDATE students SET version=version+1 WHERE uid=? AND version=?",
                                  (uid, expected_version))
            if cur.rowcount != 1:
                raise ValueError("学生版本已变化，请重新查看后再提交")
            new = expected_version + 1
            c = edit.correction
            self.db.execute("INSERT INTO revisions VALUES (?,?,?,?,?,?)",
                            (uid, new, edit.event_id, c.kind, c.value, c.reason))
            self._write_changes(uid, new, (changes,))

    def load(self, uid):
        with self.db:
            self.db.execute("BEGIN")
            head = self.db.execute("SELECT events,version FROM students WHERE uid=?", (uid,)).fetchone()
            if head is None:
                raise ValueError(f"学生 {uid} 尚未导入")
            originals, version = head
            events = []
            for row in self.db.execute("SELECT * FROM events WHERE uid=? ORDER BY version", (uid,)):
                student, v, eid, question, kcs, *fields = row
                if v != len(events) + 1:
                    raise ValueError("原始版本不连续")
                events.append(LearningEvent(eid, student, question, tuple(json.loads(kcs)), *fields))
            edits = []
            for row in self.db.execute("SELECT * FROM revisions WHERE uid=? ORDER BY version", (uid,)):
                _, v, target, kind, value, reason = row
                if v != originals + len(edits) + 1:
                    raise ValueError("修订版本不连续")
                edits.append(Edit(target, EvidenceCorrection(kind, value, reason)))
            if len(events) != originals or originals + len(edits) != version:
                raise ValueError("事件与版本总数不符")
            groups = [[] for _ in range(version)]
            current = {}
            for v, kc, w, p, n, ts, last, active in self.db.execute(
                    "SELECT d.version,d.kc,d.w,d.mastery,d.observations,d.ts,d.last_evidence,c.version "
                    "FROM deltas d LEFT JOIN current_states c USING(uid,version,kc) "
                    "WHERE d.uid=? ORDER BY d.version,d.kc", (uid,)):
                s = KnowledgeState(uid, kc, p, n, ts, last)
                groups[v - 1].append(Delta(s, w))
                if active is not None:
                    current[kc] = s
            if any(not g for g in groups):
                raise ValueError("版本缺少逐 KC 增量")
            return Journal(tuple(events), tuple(edits), tuple(map(tuple, groups)), current)

    def locate(self, evidence_id):
        # Corrections may retain an older last_evidence; only original versions
        # have a matching row in events. Never parse a source-specific ID.
        matches = self.db.execute(
            "SELECT e.uid,e.event_id FROM deltas d JOIN events e USING(uid,version) "
            "WHERE d.last_evidence=? LIMIT 2", (evidence_id,)).fetchall()
        if len(matches) != 1:
            raise ValueError("证据 ID 不存在或不唯一，请从 evidence 命令复制完整 ID")
        return matches[0]

    def counts(self):
        counts = self.db.execute("SELECT COUNT(*),COALESCE(SUM(events),0),"
                                 "COALESCE(SUM(version),0) FROM students").fetchone()
        return dict(zip(("students", "events", "versions"), counts))
