"""封存测试的题目级十箱校准曲线；只读已经生成的事前预测。"""

import json
from pathlib import Path

from experiments.evidence_study import OUTPUT


def run(path: Path = OUTPUT / "test" / "test_predictions.jsonl") -> dict:
    modes = ("bkt", "per_kc", "whole_question")
    bins = {mode: [[0, 0.0, 0.0] for _ in range(10)] for mode in modes}
    with path.open("r", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            for mode in modes:
                probability = row["predictions"][mode]
                bucket = min(9, int(probability * 10))
                item = bins[mode][bucket]
                item[0] += 1
                item[1] += probability
                item[2] += row["correct"]
    report = {mode: [{"bin": index, "count": n,
                      "mean_prediction": pred / n if n else None,
                      "observed_rate": actual / n if n else None}
                     for index, (n, pred, actual) in enumerate(rows)]
              for mode, rows in bins.items()}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="perfect calibration")
    for mode in modes:
        points = [item for item in report[mode] if item["count"]]
        ax.plot([item["mean_prediction"] for item in points],
                [item["observed_rate"] for item in points], marker="o", label=mode)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed correct rate",
           title="Sealed test: question-level calibration", xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    figure = path.parent / "calibration.png"
    fig.savefig(figure, dpi=150)
    plt.close(fig)
    result = {"bins": report, "figure": str(figure), "source": str(path)}
    (path.parent / "calibration.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print({mode: sum(x["count"] for x in rows) for mode, rows in run()["bins"].items()})
