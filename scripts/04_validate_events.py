import json
from collections import Counter

from src.paths import EVENTS_SAMPLE_FILE

stats = Counter()
seen_ids = set()
first_event = None

with EVENTS_SAMPLE_FILE.open(
    "r", encoding="utf-8"
) as f:

    for line in f:
        if not line.strip():
            continue

        event = json.loads(line)

        if first_event is None:
            first_event = event

        stats["total"] += 1

        # 检查事件ID唯一性
        event_id = event["event_id"]

        if event_id in seen_ids:
            stats["duplicate_ids"] += 1
        else:
            seen_ids.add(event_id)

        # 统计正误
        stats["correct"] += event["correct"] == 1
        stats["wrong"] += event["correct"] == 0

        # 统计多知识点事件
        if len(event["knowledge_point_ids"]) > 1:
            stats["multi_concept"] += 1

        # 统计原始掩码
        stats[f"mask_{event['selectmask']}"] += 1

        # 检查时间戳
        if event["timestamp_ms"] <= 0:
            stats["invalid_timestamp"] += 1

print("===== JSONL数据验证 =====")
print("总事件数：", stats["total"])
print("正确作答：", stats["correct"])
print("错误作答：", stats["wrong"])
print("多知识点事件：", stats["multi_concept"])
print("重复事件ID：", stats["duplicate_ids"])
print("异常时间戳：", stats["invalid_timestamp"])

print("\n===== 掩码分布 =====")
for key, value in sorted(stats.items()):
    if key.startswith("mask_"):
        print(key, value)

print("\n===== 第一条事件 =====")
print(json.dumps(first_event, ensure_ascii=False, indent=2))

assert stats["total"] > 0
assert stats["duplicate_ids"] == 0
assert stats["invalid_timestamp"] == 0
assert stats["correct"] + stats["wrong"] == stats["total"]

print("\n数据验证通过！")