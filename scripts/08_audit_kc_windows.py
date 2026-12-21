"""审计 KC 级序列窗口，不修改原始 CSV。"""

import csv
from collections import Counter, defaultdict

from src.paths import DATASET_ROOT


KC_FILE = DATASET_ROOT / "kc_level" / "train_valid_sequences.csv"
FIELDS = ("questions", "concepts", "responses", "timestamps", "is_repeat")


def audit_windows():
    student_rows = Counter()
    student_folds = defaultdict(set)

    with KC_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            uid = int(row["uid"])
            student_rows[uid] += 1
            student_folds[uid].add(row["fold"])

    if not student_rows:
        raise ValueError("KC 文件没有数据行")

    print("===== 学生窗口统计 =====")
    print("学生数量:", len(student_rows))
    print("窗口数量:", sum(student_rows.values()))
    print("每名学生平均窗口数:", round(sum(student_rows.values()) / len(student_rows), 2))
    print("拥有多个窗口的学生:", sum(count > 1 for count in student_rows.values()))
    print("跨 Fold 学生数量:", sum(len(folds) > 1 for folds in student_folds.values()))

    # 保留原有的前 30 名抽样，并确保交接文档指定的学生 7601 在审计范围内。
    targets = {uid for uid, count in student_rows.most_common(30) if count > 1}
    if student_rows[7601] > 1:
        targets.add(7601)

    samples = defaultdict(lambda: {"windows": [], "occurrences": defaultdict(list)})
    with KC_FILE.open("r", encoding="utf-8-sig", newline="") as file:
        for row_idx, row in enumerate(csv.DictReader(file)):
            uid = int(row["uid"])
            if uid not in targets:
                continue

            seq = {field: row[field].split(",") for field in FIELDS}
            lengths = {field: len(values) for field, values in seq.items()}
            if len(set(lengths.values())) != 1:
                raise ValueError(f"CSV 数据行 {row_idx} 序列长度不一致: {lengths}")

            timestamps = []
            count = 0
            for position in range(lengths["questions"]):
                if seq["questions"][position].strip() == "-1":
                    continue
                question_id, knowledge_point_id, correct, timestamp_ms, is_repeat = (
                    int(seq[field][position].strip()) for field in FIELDS
                )
                signature = (question_id, knowledge_point_id, correct, timestamp_ms)
                samples[uid]["occurrences"][signature].append(
                    (row_idx, position, is_repeat)
                )
                timestamps.append(timestamp_ms)
                count += 1

            if timestamps:
                samples[uid]["windows"].append(
                    (row_idx, row["fold"], count, min(timestamps), max(timestamps))
                )

    print("\n===== 重点学生跨窗口检查 =====")
    for uid in sorted(targets):
        data = samples[uid]
        duplicated = [
            (signature, locations)
            for signature, locations in data["occurrences"].items()
            if len({row_idx for row_idx, _, _ in locations}) > 1
        ]
        print(f"\n学生ID: {uid}")
        print("窗口数量:", len(data["windows"]))
        print("Fold:", sorted(student_folds[uid]))
        print("跨窗口相同事件组合数量:", len(duplicated))
        for row_idx, fold, count, start, end in data["windows"]:
            print(
                f"窗口数据行={row_idx}, CSV物理行={row_idx + 2}, Fold={fold}, "
                f"事件数={count}, 时间范围={start}~{end}"
            )
        for signature, locations in duplicated:
            question_id, knowledge_point_id, correct, timestamp_ms = signature
            print(
                "重复候选: "
                f"question_id={question_id}, knowledge_point_id={knowledge_point_id}, "
                f"correct={correct}, timestamp_ms={timestamp_ms}"
            )
            for row_idx, position, is_repeat in locations:
                print(
                    f"  CSV数据行={row_idx}, CSV物理行={row_idx + 2}, "
                    f"窗口位置={position}, is_repeat={is_repeat}"
                )


if __name__ == "__main__":
    audit_windows()
