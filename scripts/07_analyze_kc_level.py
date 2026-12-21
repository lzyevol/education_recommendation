
import csv
import json
from collections import Counter

from src.paths import DATASET_ROOT, PROCESSED_DIR


KC_FILE = (
    DATASET_ROOT
    / "kc_level"
    / "train_valid_sequences.csv"
)


def analyze_kc_level():

    stats = Counter()

    students = set()
    questions = set()
    concepts = set()

    fold_counts = Counter()
    mask_counts = Counter()
    repeat_counts = Counter()

    with KC_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        required = {
            "fold",
            "uid",
            "questions",
            "concepts",
            "responses",
            "timestamps",
            "selectmasks",
            "is_repeat",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"缺少字段：{sorted(missing)}"
            )

        for row_idx, row in enumerate(reader):

            stats["sequence_count"] += 1

            students.add(int(row["uid"]))
            fold_counts[row["fold"]] += 1

            fields = [
                "questions",
                "concepts",
                "responses",
                "timestamps",
                "selectmasks",
                "is_repeat",
            ]

            seq = {
                name: row[name].split(",")
                for name in fields
            }

            lengths = {
                name: len(values)
                for name, values in seq.items()
            }

            if len(set(lengths.values())) != 1:
                stats["length_errors"] += 1
                continue

            previous = None

            for i in range(len(seq["questions"])):

                q = seq["questions"][i].strip()
                kc = seq["concepts"][i].strip()
                response = seq["responses"][i].strip()
                timestamp = seq["timestamps"][i].strip()
                mask = seq["selectmasks"][i].strip()
                repeat = seq["is_repeat"][i].strip()

                # 填充位置
                if q == "-1":
                    stats["padding_count"] += 1
                    continue

                try:
                    qid = int(q)
                    kc_id = int(kc)
                    ts = int(timestamp)
                    correct = int(response)
                    mask_value = int(mask)
                    repeat_value = int(repeat)

                except ValueError:
                    stats["invalid_events"] += 1
                    continue

                if (
                    kc_id < 0
                    or ts <= 0
                    or correct not in (0, 1)
                    or repeat_value not in (0, 1)
                ):
                    stats["invalid_events"] += 1
                    continue

                stats["valid_positions"] += 1

                questions.add(qid)
                concepts.add(kc_id)

                stats["correct"] += correct
                stats["wrong"] += 1 - correct

                mask_counts[str(mask_value)] += 1
                repeat_counts[str(repeat_value)] += 1

                if repeat_value == 1:
                    stats["repeat_positions"] += 1

                    # 检查是否与前一个位置属于同一道题
                    if previous is None:
                        stats["boundary_repeat"] += 1
                    elif previous["question"] == qid:
                        stats["repeat_consistent"] += 1
                    else:
                        stats["repeat_question_mismatch"] += 1

                else:
                    stats["new_question_positions"] += 1

                if previous is not None:
                    if previous["timestamp"] == ts:
                        stats["same_timestamp"] += 1

                previous = {
                    "question": qid,
                    "timestamp": ts,
                }

    total = stats["valid_positions"]

    print("\n===== KC Level 全量数据分析 =====")

    print("序列窗口数:", stats["sequence_count"])
    print("学生数量:", len(students))
    print("题目数量:", len(questions))
    print("知识点数量:", len(concepts))

    print("有效知识点级记录:", total)

    print("正确作答记录:", stats["correct"])
    print("错误作答记录:", stats["wrong"])

    print("\n===== is_repeat 分布 =====")

    print("is_repeat=0:", repeat_counts["0"])
    print("is_repeat=1:", repeat_counts["1"])

    if total:
        print(
            "展开记录比例:",
            f"{stats['repeat_positions'] / total:.2%}"
        )

    print("\n===== 展开关系检查 =====")

    print("可验证的同题连续记录:", stats["repeat_consistent"])
    print("窗口首位置的repeat记录:", stats["boundary_repeat"])
    print("同题关系不一致:", stats["repeat_question_mismatch"])

    print("\n===== 数据质量 =====")

    print("填充位置:", stats["padding_count"])
    print("字段长度异常:", stats["length_errors"])
    print("无效记录:", stats["invalid_events"])
    print("相邻相同时间戳:", stats["same_timestamp"])

    print("\n===== 掩码分布 =====")

    for key, value in sorted(mask_counts.items()):
        print(f"mask={key}: {value}")

    print("\n===== Fold分布 =====")

    for key, value in sorted(fold_counts.items()):
        print(f"Fold {key}: {value}")

    report = {
        "source_file": str(KC_FILE),
        "sequence_count": stats["sequence_count"],
        "student_count": len(students),
        "question_count": len(questions),
        "knowledge_point_count": len(concepts),
        "valid_kc_positions": total,
        "repeat_counts": dict(repeat_counts),
        "mask_counts": dict(mask_counts),
        "fold_counts": dict(fold_counts),
        "quality_statistics": dict(stats),
        "note": (
            "统计的是KC级窗口位置。"
            "由于知识点展开及窗口截断，"
            "不能直接将其视为去重后的原始作答次数。"
        ),
    }

    output = PROCESSED_DIR / "kc_level_profile.json"

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n分析报告已保存:", output)


if __name__ == "__main__":
    analyze_kc_level()
