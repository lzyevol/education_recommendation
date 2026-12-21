from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1] / "data" / "raw" / "XES3G5M"

# 1. 检查目录
if not ROOT.exists():
    raise FileNotFoundError(f"找不到数据集目录：{ROOT}")

print("===== 数据集文件结构 =====")

for folder in ["question_level", "kc_level", "metadata"]:
    path = ROOT / folder
    print(f"\n[{folder}]")

    if path.exists():
        for item in sorted(path.iterdir()):
            print("  ", item.name)
    else:
        print("  未找到该目录")

# 2. 查看习题级CSV
csv_path = (
    ROOT / "question_level"
    / "train_valid_sequences_quelevel.csv"
)

if csv_path.exists():
    df = pd.read_csv(csv_path, nrows=5)

    print("\n===== CSV字段 =====")
    print(df.columns.tolist())

    print("\n===== 前5行 =====")
    print(df.to_string())

    print("\n===== 字段类型 =====")
    print(df.dtypes)

    # 3. 拆开第一段学习序列
    row = df.iloc[0]

    print("\n===== 第一段学习序列 =====")

    for field in [
        "uid", "questions", "concepts",
        "responses", "timestamps", "selectmasks"
    ]:
        if field in df.columns:
            print(field, ":", str(row[field])[:250])

    print("\n===== 序列长度检查 =====")

    for field in [
        "questions", "concepts",
        "responses", "timestamps"
    ]:
        if field in df.columns:
            values = str(row[field]).split(",")
            print(field, "长度:", len(values))

# 4. 查看题目元数据
json_path = ROOT / "metadata" / "questions.json"

if json_path.exists():
    with open(json_path, "r", encoding="utf-8") as f:
        questions = json.load(f)

    print("\n===== 题目元信息 =====")
    print("题目总数:", len(questions))

    first_id = next(iter(questions))
    first_question = questions[first_id]

    print("示例题目ID:", first_id)
    print("包含字段:", list(first_question.keys()))

    for key, value in first_question.items():
        print(key, ":", str(value)[:300])
