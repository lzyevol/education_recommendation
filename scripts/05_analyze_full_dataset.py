import csv
import json
from collections import Counter
from datetime import datetime, timezone
from statistics import median

from src.paths import TRAIN_FILE, PROCESSED_DIR


def analyze_dataset():

    stats = Counter()
    fold_counts = Counter()
    mask_counts = Counter()
    student_counts = Counter()

    student_ids = set()
    question_ids = set()
    knowledge_ids = set()

    min_time = None
    max_time = None

    fields = [
        "questions",
        "concepts",
        "responses",
        "timestamps",
        "selectmasks",
    ]

    with TRAIN_FILE.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        for row_idx, row in enumerate(reader):

            stats["sequence_count"] += 1

            uid = int(row["uid"])
            student_ids.add(uid)
            fold_counts[row["fold"]] += 1

            seq = {
                field: row[field].split(",")
                for field in fields
            }

            lengths = [len(seq[x]) for x in fields]

            if len(set(lengths)) != 1:
                stats["length_errors"] += 1
                continue

            previous_time = None

            for i in range(lengths[0]):

                q = seq["questions"][i].strip()
                c = seq["concepts"][i].strip()
                r = seq["responses"][i].strip()
                t = seq["timestamps"][i].strip()
                mask = seq["selectmasks"][i].strip()

                if q == "-1":
                    stats["padding_count"] += 1
                    continue

                if (
                    r not in ("0", "1")
                    or c in ("", "-1")
                    or t in ("", "-1")
                ):
                    stats["invalid_events"] += 1
                    continue

                try:
                    question = int(q)
                    timestamp = int(t)
                    concepts = [
                        int(x) for x in c.split("_")
                    ]
                except ValueError:
                    stats["invalid_events"] += 1
                    continue

                if timestamp <= 0 or not concepts:
                    stats["invalid_events"] += 1
                    continue

                stats["valid_events"] += 1
                stats["correct_events"] += int(r)

                question_ids.add(question)
                knowledge_ids.update(concepts)

                student_counts[uid] += 1
                mask_counts[mask] += 1

                if len(concepts) > 1:
                    stats["multi_concept"] += 1

                if previous_time is not None:
                    if timestamp < previous_time:
                        stats["reverse_time"] += 1
                    elif timestamp == previous_time:
                        stats["same_timestamp"] += 1

                previous_time = timestamp

                if min_time is None or timestamp < min_time:
                    min_time = timestamp

                if max_time is None or timestamp > max_time:
                    max_time = timestamp

    total = stats["valid_events"]
    wrong = total - stats["correct_events"]

    print("\n===== XES3G5M 全量数据分析 =====")
    print("序列窗口数:", stats["sequence_count"])
    print("学生数:", len(student_ids))
    print("题目数:", len(question_ids))
    print("知识点数:", len(knowledge_ids))
    print("有效序列位置数:", total)
    print("正确作答位置数:", stats["correct_events"])
    print("错误作答位置数:", wrong)

    if total:
        print(
            "正确率:",
            f"{stats['correct_events'] / total:.2%}"
        )
        print(
            "多知识点比例:",
            f"{stats['multi_concept'] / total:.2%}"
        )

    if student_counts:
        counts = list(student_counts.values())
        print("每名学生平均事件位置数:", round(total / len(counts), 2))
        print("每名学生事件位置中位数:", median(counts))
        print("单名学生最多事件位置数:", max(counts))

    print("\n===== 数据质量 =====")
    print("填充位置:", stats["padding_count"])
    print("字段长度异常:", stats["length_errors"])
    print("无效事件:", stats["invalid_events"])
    print("时间逆序:", stats["reverse_time"])
    print("相邻相同时间戳:", stats["same_timestamp"])

    print("\n===== 原始掩码分布 =====")
    for key, value in sorted(mask_counts.items()):
        print(key, value)

    print("\n===== Fold分布（序列窗口数） =====")
    for key, value in sorted(fold_counts.items()):
        print(key, value)

    def format_time(timestamp):
        if timestamp is None:
            return None
        return datetime.fromtimestamp(
            timestamp / 1000,
            timezone.utc
        ).isoformat()

    start_time = format_time(min_time)
    end_time = format_time(max_time)

    print("\n最早时间:", start_time)
    print("最晚时间:", end_time)

    # 保存统计结果，方便后续论文实验复现
    report = {
        "source_file": str(TRAIN_FILE),
        "sequence_count": stats["sequence_count"],
        "student_count": len(student_ids),
        "question_count": len(question_ids),
        "knowledge_point_count": len(knowledge_ids),
        "valid_sequence_positions": total,
        "correct_positions": stats["correct_events"],
        "wrong_positions": wrong,
        "multi_concept_positions": stats["multi_concept"],
        "quality_statistics": dict(stats),
        "fold_counts": dict(fold_counts),
        "mask_counts": dict(mask_counts),
        "earliest_time_utc": start_time,
        "latest_time_utc": end_time,
        "note": (
            "统计的是发布数据中的序列位置，"
            "可能包含跨窗口复用的历史交互，"
            "尚未进行原始交互去重。"
        ),
    }

    output = (
        PROCESSED_DIR
        / "xes_dataset_profile.json"
    )

    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\n分析报告已保存:", output)


if __name__ == "__main__":
    analyze_dataset()
