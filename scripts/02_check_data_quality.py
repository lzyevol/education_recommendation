from pathlib import Path
import pandas as pd
from collections import Counter

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "XES3G5M"
FILE = ROOT / "question_level" / "train_valid_sequences_quelevel.csv"

df = pd.read_csv(FILE, nrows=1000)

fields = [
    "questions", "concepts", "responses",
    "timestamps", "selectmasks"
]

stats = Counter()
students = set()
questions = set()

for row in df.itertuples(index=False):
    stats["total_sequences"] += 1
    students.add(row.uid)

    seq = {
        f: str(getattr(row, f)).split(",")
        for f in fields
    }

    # 检查字段长度
    lengths = [len(seq[f]) for f in fields]

    if len(set(lengths)) != 1:
        stats["length_errors"] += 1
        continue

    timestamps = []

    for i in range(len(seq["questions"])):
        q = seq["questions"][i]
        c = seq["concepts"][i]
        r = seq["responses"][i]
        t = seq["timestamps"][i]

        # 填充位置
        if q == "-1":
            stats["padding_positions"] += 1
            continue

        # 检查有效事件
        if r not in ("0", "1") or t == "-1":
            stats["invalid_events"] += 1
            continue

        stats["valid_events"] += 1
        questions.add(q)

        if "_" in c:
            stats["multi_concept_events"] += 1

        timestamps.append(int(t))

    # 相邻事件的时间顺序
    for a, b in zip(timestamps, timestamps[1:]):
        if a > b:
            stats["time_order_errors"] += 1
        elif a == b:
            stats["same_timestamp_pairs"] += 1

print("===== 数据质量检查结果 =====")
print("分析序列数：", stats["total_sequences"])
print("涉及学生数：", len(students))
print("涉及题目数：", len(questions))
print("有效作答事件数：", stats["valid_events"])
print("填充位置数：", stats["padding_positions"])
print("无效事件数：", stats["invalid_events"])
print("字段长度异常序列数：", stats["length_errors"])
print("多知识点作答数：", stats["multi_concept_events"])
print("时间逆序次数：", stats["time_order_errors"])
print("相邻时间戳相同次数：", stats["same_timestamp_pairs"])
