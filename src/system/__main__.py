"""Local teacher tools. Each invocation opens and closes the selected database."""

import argparse
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from src.system.model import ROOT, SYSTEM
from src.system.service import LearningSystem, source_for
from src.system.sqlite_store import SQLiteStore


def _destination(path, suffixes):
    path = path.resolve()
    temporary = Path(tempfile.gettempdir()).resolve()
    if path.suffix.lower() not in suffixes or not (
            path.is_relative_to(SYSTEM) or
            (path.is_relative_to(temporary) and not path.is_relative_to(ROOT))):
        raise ValueError(f"请选择 experiments/results/system/ 下的 {', '.join(suffixes)} 文件")
    return path


def parser():
    main = argparse.ArgumentParser(description="本地作答记录与教师修订，默认展示 capped END")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=argparse.SUPPRESS,
                        help="系统数据库，默认 experiments/results/system/learning.sqlite")
    main.add_argument("--db", type=Path, default=SYSTEM / "learning.sqlite")
    sub = main.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", parents=[common], help="按学生导入一个来源")
    ingest.add_argument("--source", required=True, choices=["xes3g5m", "synthetic"])
    ingest.add_argument("--student", type=int, nargs="+", help="留空导入全部开发学生")
    ingest.add_argument("--faults", default="", help="仅合成源，逗号分隔的演示注入")
    ingest.add_argument("--seed", type=int, default=20261214, help="合成源种子")

    read = argparse.ArgumentParser(add_help=False, parents=[common])
    read.add_argument("--student", type=int, required=True)
    read.add_argument("--version", type=int, help="历史版本，默认最新")
    view = argparse.ArgumentParser(add_help=False)
    view.add_argument("--view", choices=["capped", "cumulative"], default="capped",
                      help="capped 为窗口 END，cumulative 为累计记忆")
    sub.add_parser("state", parents=[read, view], help="查看指定版本的逐 KC 状态")
    evidence = sub.add_parser("evidence", parents=[read], help="复制最近作答的完整证据 ID")
    evidence.add_argument("--limit", type=int, default=10)
    trace = sub.add_parser("trace", parents=[common], help="从修订版本重建累计重放链")
    trace.add_argument("--student", type=int, required=True)
    trace.add_argument("--version", type=int, required=True)
    edit = sub.add_parser("correct", parents=[common, view], help="明确改答或撤销整题")
    edit.add_argument("--evidence", required=True)
    edit.add_argument("--action", choices=["modify", "revoke"], required=True)
    edit.add_argument("--to", choices=["0", "1", "revoked"], required=True)
    edit.add_argument("--reason", required=True)
    edit.add_argument("--preview", action="store_true", help="只预览，不写入")
    edit.add_argument("--expected-version", type=int, help="只在此基准版本上提交新修订")
    report = sub.add_parser("report", parents=[read, view], help="只读导出教师报告")
    report.add_argument("--out", type=Path, help="新 Markdown 文件，省略时打印报告")
    return main


def execute(system, args):
    if args.command == "ingest":
        faults = [f.strip() for f in args.faults.split(",") if f.strip()]
        return system.ingest(args.source, student_ids=args.student, faults=faults, seed=args.seed)
    if args.command == "trace":
        return system.trace(args.student, args.version)
    if args.command == "correct":
        return system.correct(args.evidence, args.action, args.to, args.reason, preview=args.preview,
                              view=args.view, expected_version=args.expected_version)
    if args.command == "evidence":
        data = system.state(args.student, version=args.version, limit=args.limit)
        return {k: data[k] for k in ("source", "student_id", "version", "recent")}
    snapshot = system.state(args.student, version=args.version, view=args.view)
    if args.command == "state":
        return snapshot
    from src.system.report import render_report
    try:
        names = source_for(system.dataset()).kc_names()
    except FileNotFoundError:
        names = {}
    report = render_report(snapshot, names)
    if not args.out:
        return report
    path = _destination(args.out, (".md",))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as file:
        file.write(report)
    return dict(report=str(path), student_id=args.student, view=args.view, version=snapshot["version"])


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        path = _destination(args.db, (".sqlite", ".sqlite3", ".db"))
        with closing(SQLiteStore(path, create=args.command == "ingest")) as store:
            result = execute(LearningSystem(store), args)
        print(result if isinstance(result, str) else json.dumps(result, ensure_ascii=False))
    except (ValueError, KeyError, OSError, sqlite3.Error) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
