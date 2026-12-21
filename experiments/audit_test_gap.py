"""核对原生 KC 原始测试位置与题目滑窗目标数的差额。"""

import argparse
import csv
import json
from pathlib import Path

from src.paths import DATASET_ROOT, PROJECT_ROOT


ORIGINAL_KC_TEST = DATASET_ROOT / "kc_level" / "test.csv"
DEFAULT_BASELINE_REPORT = PROJECT_ROOT / "experiments" / "results" / "bkt_baseline" / "report.json"


def audit_first_question_gap(original_csv: Path, baseline_report: Path) -> dict:
    """原生 KC 题目滑窗跳过每名学生的首题；不需要重读 5.8 GB 窗口文件。"""
    students = 0
    raw_positions = 0
    first_question_positions = 0
    with Path(original_csv).open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        missing = {"uid", "questions", "is_repeat"} - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"原始 KC 测试文件缺少字段: {sorted(missing)}")
        for row_idx, row in enumerate(reader):
            questions = row["questions"].split(",")
            repeats = row["is_repeat"].split(",")
            if not questions or len(questions) != len(repeats):
                raise ValueError(f"CSV 数据行 {row_idx} 长度不一致")
            if any(q.strip() == "-1" for q in questions):
                raise ValueError(f"CSV 数据行 {row_idx} 含填充，需修改计数规则")
            if repeats[0].strip() != "0":
                raise ValueError(f"CSV 数据行 {row_idx} 首位置不是新题")
            first_end = next(
                (index for index, flag in enumerate(repeats[1:], start=1)
                 if flag.strip() == "0"),
                len(repeats),
            )
            students += 1
            raw_positions += len(questions)
            first_question_positions += first_end

    report = json.loads(Path(baseline_report).read_text(encoding="utf-8"))
    native_test = report.get("independent_native_kc_test")
    if not native_test:
        raise ValueError("Baseline 报告中没有原生 KC 测试结果")
    window_targets = native_test["kc_native"]["count"]
    after_first_question = raw_positions - first_question_positions
    result = {
        "original_kc_test_file": str(original_csv),
        "baseline_report": str(baseline_report),
        "student_sequences": students,
        "raw_kc_positions": raw_positions,
        "first_question_kc_positions": first_question_positions,
        "after_first_question_kc_positions": after_first_question,
        "window_target_kc_positions": window_targets,
        "matches_exactly": after_first_question == window_targets,
        "protocol_explanation": (
            "pyKT generate_question_sequences 跳过首题尚无历史的目标；"
            "原始KC位置减去每名学生首题涉及的KC数，等于题目测试滑窗目标位置数。"
        ),
        "protocol_source": (
            "https://pykt.org/pykt-team.github.io_old/docs/_modules/"
            "pykt/preprocess/split_datasets.html"
        ),
    }
    if not result["matches_exactly"]:
        raise AssertionError(f"原生 KC 测试位置差额未解释: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-csv", type=Path, default=ORIGINAL_KC_TEST)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE_REPORT)
    parser.add_argument("--output", type=Path,
                        default=DEFAULT_BASELINE_REPORT.parent / "native_kc_target_gap_audit.json")
    args = parser.parse_args()
    result = audit_first_question_gap(args.original_csv, args.baseline_report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
