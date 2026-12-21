import json
from dataclasses import asdict

from src.data.xes_loader import iter_xes_events
from src.paths import TRAIN_FILE, EVENTS_SAMPLE_FILE


def main():
    total = 0
    selected = 0

    EVENTS_SAMPLE_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with EVENTS_SAMPLE_FILE.open(
        "w", encoding="utf-8"
    ) as output:

        for event in iter_xes_events(
            TRAIN_FILE,
            max_rows=1000,
        ):
            output.write(
                json.dumps(
                    asdict(event),
                    ensure_ascii=False,
                ) + "\n"
            )

            total += 1

            if event.selected_for_evaluation:
                selected += 1

    print("===== 学习事件转换完成 =====")
    print("总事件数：", total)
    print("原始掩码选中数：", selected)
    print("输出文件：", EVENTS_SAMPLE_FILE)


if __name__ == "__main__":
    main()
