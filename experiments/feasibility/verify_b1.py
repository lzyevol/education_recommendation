"""Check B1 KC predictions against the frozen capped scorer on one dev student."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from experiments.feasibility.revision_baselines import (
    full_replay,
    load_development_student,
)
from experiments.reset_protocol import score_sequence, stream_interactions


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / "data" / "raw" / "XES3G5M" / "question_level" /
          "train_valid_sequences_quelevel.csv")


def verify(student_id: int) -> dict:
    events, outer_fold, params = load_development_student(student_id)
    snapshot = full_replay(events, student_id=student_id, params=params)
    compared = 0
    maximum = 0.0
    original_scores = score_sequence(
        stream_interactions(SOURCE, test_windows=False, student_ids={student_id}),
        params, history_mode="capped",
    )
    for score, target in zip(original_scores, snapshot.targets, strict=True):
        if score["event_id"] != target.event_id:
            raise AssertionError("target IDs diverged")
        for kc, expected in zip(score["knowledge_point_ids"],
                                score["kc_predictions"], strict=True):
            mastery = snapshot.state(target.event_id, kc)
            actual = mastery * (1 - params.slip) + (1 - mastery) * params.guess
            maximum = max(maximum, abs(actual - expected))
            compared += 1
    return {
        "source_student_id": student_id,
        "source_folds": [0, 1, 2, 3],
        "outer_fold": outer_fold,
        "parameters": asdict(params),
        "event_count": len(events),
        "kc_count": len(snapshot.kcs),
        "state_count": (len(snapshot.targets) + 1) * len(snapshot.kcs),
        "target_kc_predictions_compared": compared,
        "max_prediction_abs_diff_vs_frozen_score_sequence": maximum,
        "b1_cost": asdict(snapshot.cost),
        "split_sha256": sha256((ROOT / "experiments/results/splits/folds.json").read_bytes()).hexdigest(),
        "refit_report_sha256": sha256((ROOT / "experiments/results/bkt_refit/report.json").read_bytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-id", type=int, default=0)
    parser.add_argument("--verify-log", type=Path)
    args = parser.parse_args()
    result = verify(args.student_id)
    if args.verify_log is not None:
        prior = json.loads(args.verify_log.read_text(encoding="utf-8"))
        for key, value in result.items():
            if key == "b1_cost":
                value = {k: v for k, v in value.items() if k != "elapsed_ns"}
                expected = {k: v for k, v in prior[key].items() if k != "elapsed_ns"}
            else:
                expected = prior[key]
            if value != expected:
                raise AssertionError(f"validation log differs at {key}")
    print(json.dumps({"status": "PASS", **result}, ensure_ascii=False))


if __name__ == "__main__":
    main()
