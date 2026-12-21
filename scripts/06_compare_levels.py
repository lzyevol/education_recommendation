import csv
from pathlib import Path

from src.paths import DATASET_ROOT


FILES = {
    "question_level": (
        DATASET_ROOT
        / "question_level"
        / "train_valid_sequences_quelevel.csv"
    ),
    "kc_level": (
        DATASET_ROOT
        / "kc_level"
        / "train_valid_sequences.csv"
    ),
}


def inspect_file(name, path):

    print("\n" + "=" * 60)
    print(f"正在分析：{name}")
    print("=" * 60)

    if not path.exists():
        print("文件不存在：", path)
        return

    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as f:

        reader = csv.DictReader(f)

        print("\n字段名称：")
        print(reader.fieldnames)

        row = next(reader, None)

        if row is None:
            print("文件为空")
            return

        print("\n学生ID：", row["uid"])
        print("Fold：", row["fold"])

        fields = [
            "questions",
            "concepts",
            "responses",
            "timestamps",
            "selectmasks",
            "is_repeat",
        ]

        sequences = {}

        for field in fields:
            if field in row:
                sequences[field] = row[field].split(",")

                print(
                    f"{field}长度：",
                    len(sequences[field])
                )

        print("\n前15个位置的记录：")

        for i in range(min(15, len(sequences["questions"]))):

            item = {
                key: values[i]
                for key, values in sequences.items()
            }

            print(f"位置{i}: {item}")


if __name__ == "__main__":

    for name, path in FILES.items():
        inspect_file(name, path)
