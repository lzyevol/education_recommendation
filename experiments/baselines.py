"""全局参数 BKT Baseline：fold 0—3 选择，fold 4 验证，窗口级封存测试。"""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from experiments.metrics import BinaryMetrics
from experiments.window_scorer import score_window_csv
from src.data.knowledge_state import KnowledgeState
from src.data.xes_loader import iter_xes_events, iter_xes_kc_observations
from src.knowledge.estimator import BKTParameters, BKTTracker, predict_correct, update
from src.paths import DATASET_ROOT, PROJECT_ROOT, TRAIN_FILE


# 实验开始前固定的完整候选列表，按 (P(L0), P(T), P(G), P(S)) 顺序。
# C00 为原固定参数参照；其余是 2×2×2×2 的小网格。
PARAMETER_CANDIDATES = (
    BKTParameters(0.20, 0.10, 0.20, 0.10),
    BKTParameters(0.10, 0.05, 0.10, 0.05),
    BKTParameters(0.10, 0.05, 0.10, 0.15),
    BKTParameters(0.10, 0.05, 0.20, 0.05),
    BKTParameters(0.10, 0.05, 0.20, 0.15),
    BKTParameters(0.10, 0.15, 0.10, 0.05),
    BKTParameters(0.10, 0.15, 0.10, 0.15),
    BKTParameters(0.10, 0.15, 0.20, 0.05),
    BKTParameters(0.10, 0.15, 0.20, 0.15),
    BKTParameters(0.30, 0.05, 0.10, 0.05),
    BKTParameters(0.30, 0.05, 0.10, 0.15),
    BKTParameters(0.30, 0.05, 0.20, 0.05),
    BKTParameters(0.30, 0.05, 0.20, 0.15),
    BKTParameters(0.30, 0.15, 0.10, 0.05),
    BKTParameters(0.30, 0.15, 0.10, 0.15),
    BKTParameters(0.30, 0.15, 0.20, 0.05),
    BKTParameters(0.30, 0.15, 0.20, 0.15),
)

TEST_WINDOW_FILE = DATASET_ROOT / "question_level" / "test_window_sequences_quelevel.csv"
KC_TRAIN_FILE = DATASET_ROOT / "kc_level" / "train_valid_sequences.csv"
KC_TEST_WINDOW_FILE = DATASET_ROOT / "kc_level" / "test_question_window_sequences.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "experiments" / "results" / "bkt_baseline"


def _atomic_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def _prediction_record(event, predictions, protocol: str) -> dict:
    kc = [
        {
            "knowledge_point_id": item.observation.knowledge_point_id,
            "predicted_probability": item.predicted_correct,
            "mastery_before": item.prior_mastery,
        }
        for item in predictions
    ]
    return {
        "protocol": protocol,
        "event_id": event.event_id,
        "student_id": event.student_id,
        "question_id": event.question_id,
        "predicted_probability": sum(item["predicted_probability"] for item in kc) / len(kc),
        "actual_response": event.correct,
        "kc_predictions": kc,
        "fold": event.fold,
        "selectmask": event.selectmask,
        "source_file": event.source_file,
        "source_row": event.source_row,
        "window_index": event.window_index,
        "position": event.position,
    }


def _add_scores(question_metrics: BinaryMetrics, kc_metrics: BinaryMetrics,
                event, predictions) -> None:
    # 题目级一题一票；等权均值只是第一版简化聚合，不代表联合答题概率。
    question_probability = sum(item.predicted_correct for item in predictions) / len(predictions)
    question_metrics.add(question_probability, event.correct)
    for item in predictions:
        kc_metrics.add(item.predicted_correct, event.correct)


def score_train_valid(params: BKTParameters, folds: set[int],
                      max_rows: int | None = None,
                      prediction_path: Path | None = None) -> dict:
    """按 CSV 行及位置顺序逐题预测再更新；只记录 mask=1 的评分。"""
    question_metrics = BinaryMetrics()
    kc_metrics = BinaryMetrics()
    active_uid = None
    tracker = None
    seen_students = set()
    temporary = prediction_path.with_name(prediction_path.name + ".tmp") if prediction_path else None
    if temporary:
        temporary.parent.mkdir(parents=True, exist_ok=True)
    output = temporary.open("w", encoding="utf-8") if temporary else None
    processed = 0
    try:
        for event in iter_xes_events(TRAIN_FILE, max_rows=max_rows, folds=folds):
            if event.fold not in folds:
                continue
            if event.student_id != active_uid:
                if event.student_id in seen_students:
                    raise ValueError("同一学生的窗口不连续，不能直接按文件顺序回放")
                seen_students.add(event.student_id)
                active_uid = event.student_id
                tracker = BKTTracker(params)
            # BKTStep.predicted_correct 在当前答案用于更新前计算。
            steps = tracker.process_event(event)
            processed += 1
            if processed % 500_000 == 0:
                print(f"Fold {sorted(folds)} 已处理 {processed:,} 道题", flush=True)
            if event.selectmask == 1:
                _add_scores(question_metrics, kc_metrics, event, steps)
                if output:
                    output.write(json.dumps(
                        _prediction_record(event, steps, "train_valid_prequential"),
                        ensure_ascii=False,
                    ) + "\n")
            elif event.selectmask not in (-1, 0):
                raise ValueError(f"无效 selectmask：{event.selectmask}")
    except BaseException:
        if output:
            output.close()
            temporary.unlink(missing_ok=True)
        raise
    if output:
        output.close()
        temporary.replace(prediction_path)
    return {"question": question_metrics.summarize(),
            "kc_from_question": kc_metrics.summarize(),
            "students": len(seen_students), "folds": sorted(folds)}


def score_strict_sealed_test(params: BKTParameters,
                             prediction_path: Path,
                             max_rows: int | None = None) -> dict:
    """每窗口独立；真实历史更新状态，目标只预测并评分，绝不更新。"""
    question_metrics = BinaryMetrics()
    kc_metrics = BinaryMetrics()
    history_count = 0
    windows = 0
    current_row = None
    tracker = None
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = prediction_path.with_name(prediction_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for event in iter_xes_events(TEST_WINDOW_FILE, max_rows=max_rows):
                if event.fold != -1:
                    raise ValueError("测试窗口的 fold 应为 -1")
                if event.source_row != current_row:
                    tracker = BKTTracker(params)
                    current_row = event.source_row
                    windows += 1
                    if windows % 10_000 == 0:
                        print(f"Question 测试已处理 {windows:,} 个窗口", flush=True)
                if event.selectmask in (-1, 0):
                    # 有效题目且掩码=-1/0 是允许提供的历史；填充已由 loader 跳过。
                    tracker.process_event(event)
                    history_count += 1
                elif event.selectmask == 1:
                    predictions = tracker.predict_event(event)
                    _add_scores(question_metrics, kc_metrics, event, predictions)
                    output.write(json.dumps(
                    _prediction_record(event, predictions, "window_level_sealed"),
                        ensure_ascii=False,
                    ) + "\n")
                    # 测试目标真实答案仅写入评分输出，不更新 tracker。
                else:
                    raise ValueError(f"无效测试掩码：{event.selectmask}")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(prediction_path)
    return {
        "protocol": "window_level_sealed",
        "note": (
            "每窗口重建状态；当前窗口 mask=1 目标只评分、不更新，mask=-1 的真实历史可更新。"
            "同一交互在后续窗口可能作为历史出现，因此不是全局永久封存；"
            "与 pyKT 逐题测试协议不等同。"
        ),
        "window_count": windows,
        "history_position_count": history_count,
        "question": question_metrics.summarize(),
        "kc_from_question": kc_metrics.summarize(),
    }


def score_native_kc_fold(params: BKTParameters, folds: set[int],
                         max_rows: int | None = None) -> dict:
    """原生 KC CSV 的独立位置指标；不与 Question 衍生 KC 数量对账。"""
    metrics = BinaryMetrics()
    active_uid = None
    states = {}
    seen_students = set()
    processed = 0
    for observation in iter_xes_kc_observations(KC_TRAIN_FILE, max_rows=max_rows, folds=folds):
        if observation.fold not in folds:
            continue
        if observation.student_id != active_uid:
            if observation.student_id in seen_students:
                raise ValueError("原生 KC 数据中同一学生的窗口不连续")
            seen_students.add(observation.student_id)
            active_uid = observation.student_id
            states = {}
        kc_id = observation.knowledge_point_id
        state = states.get(kc_id) or KnowledgeState(
            observation.student_id, kc_id, params.initial_mastery
        )
        step = update(observation, state, params)
        states[kc_id] = step.state
        processed += 1
        if processed % 500_000 == 0:
            print(f"原生 KC Fold {sorted(folds)} 已处理 {processed:,} 条", flush=True)
        if observation.selectmask == 1:
            metrics.add(step.predicted_correct, observation.correct)
        elif observation.selectmask not in (-1, 0):
            raise ValueError(f"无效原生 KC selectmask：{observation.selectmask}")
    return {"kc_native": metrics.summarize(), "students": len(seen_students),
            "folds": sorted(folds), "source_file": str(KC_TRAIN_FILE)}


def score_native_kc_strict_test(params: BKTParameters, prediction_path: Path,
                                max_rows: int | None = None) -> dict:
    """原生 KC 测试窗口按相同 strict_sealed 规则独立评分。"""
    metrics = BinaryMetrics()
    current_row = None
    states = {}
    windows = 0
    history_count = 0
    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = prediction_path.with_name(prediction_path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            for observation in iter_xes_kc_observations(KC_TEST_WINDOW_FILE, max_rows=max_rows):
                if observation.fold != -1:
                    raise ValueError("原生 KC 测试窗口的 fold 应为 -1")
                if observation.source_row != current_row:
                    current_row = observation.source_row
                    states = {}
                    windows += 1
                    if windows % 10_000 == 0:
                        print(f"原生 KC 测试已处理 {windows:,} 个窗口", flush=True)
                kc_id = observation.knowledge_point_id
                state = states.get(kc_id) or KnowledgeState(
                    observation.student_id, kc_id, params.initial_mastery
                )
                if observation.selectmask in (-1, 0):
                    states[kc_id] = update(observation, state, params).state
                    history_count += 1
                elif observation.selectmask == 1:
                    probability = predict_correct(state, params)
                    metrics.add(probability, observation.correct)
                    output.write(json.dumps({
                        "protocol": "window_level_sealed",
                        "granularity": "kc_native",
                        "student_id": observation.student_id,
                        "question_id": observation.question_id,
                        "knowledge_point_id": kc_id,
                        "predicted_probability": probability,
                        "actual_response": observation.correct,
                        "is_repeat": observation.is_repeat,
                        "source_file": observation.source_file,
                        "source_row": observation.source_row,
                        "window_index": observation.window_index,
                        "position": observation.position,
                    }, ensure_ascii=False) + "\n")
                    # 严格封存：目标答案不更新本窗口状态。
                else:
                    raise ValueError(f"无效原生 KC 测试掩码：{observation.selectmask}")
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    temporary.replace(prediction_path)
    return {"protocol": "window_level_sealed", "window_count": windows,
            "history_position_count": history_count,
            "kc_native": metrics.summarize(), "source_file": str(KC_TEST_WINDOW_FILE)}


def _ranking_key(metrics: dict) -> tuple[float, float, float]:
    question = metrics["question"]
    auc = question["auc"]
    return (auc if auc is not None else -1.0,
            -(question["brier"] if question["brier"] is not None else 1.0),
            question["acc"] if question["acc"] is not None else -1.0)


def score_all_candidates(max_rows: int | None = None) -> list[dict]:
    """单次读取训练折，逐题计算全部 17 个候选的事前题目概率。"""
    metrics = [BinaryMetrics() for _ in PARAMETER_CANDIDATES]
    states = [dict() for _ in PARAMETER_CANDIDATES]
    active_uid = None
    seen_students = set()
    processed = 0
    for event in iter_xes_events(
        TRAIN_FILE, max_rows=max_rows, folds={0, 1, 2, 3}
    ):
        if event.student_id != active_uid:
            if event.student_id in seen_students:
                raise ValueError("同一学生的窗口不连续，不能直接按文件顺序回放")
            seen_students.add(event.student_id)
            active_uid = event.student_id
            states = [dict() for _ in PARAMETER_CANDIDATES]
        if event.selectmask not in (-1, 0, 1):
            raise ValueError(f"无效 selectmask：{event.selectmask}")
        for index, params in enumerate(PARAMETER_CANDIDATES):
            student_states = states[index]
            priors = [
                student_states.get(kc_id, params.initial_mastery)
                for kc_id in event.knowledge_point_ids
            ]
            predictions = [
                prior * (1 - params.slip) + (1 - prior) * params.guess
                for prior in priors
            ]
            if event.selectmask == 1:
                metrics[index].add(sum(predictions) / len(predictions), event.correct)
            # 所有 KC 的事前预测已经产生；此后才读取当前答案更新。
            for kc_id, prior, prediction in zip(
                event.knowledge_point_ids, priors, predictions
            ):
                if event.correct == 1:
                    posterior = prior * (1 - params.slip) / prediction
                else:
                    posterior = prior * params.slip / (1 - prediction)
                student_states[kc_id] = posterior + (1 - posterior) * params.transition
        processed += 1
        if processed % 500_000 == 0:
            print(f"参数筛选已处理 {processed:,} 道题", flush=True)
    return [
        {"question": accumulator.summarize(), "students": len(seen_students),
         "folds": [0, 1, 2, 3]}
        for accumulator in metrics
    ]


def run_baseline(output_dir: Path = DEFAULT_OUTPUT,
                 max_train_rows: int | None = None,
                 max_test_rows: int | None = None,
                 skip_test: bool = False,
                 skip_native_test: bool = False) -> dict:
    """保存每个候选及最终结果；只有完整运行才可称正式 Baseline。"""
    output_dir = Path(output_dir)
    candidates = []
    selection_scores = score_all_candidates(max_rows=max_train_rows)
    for index, (params, metrics) in enumerate(zip(PARAMETER_CANDIDATES, selection_scores)):
        candidates.append({"id": f"C{index:02d}", "parameters": asdict(params),
                           "selection_metrics": metrics})
        print(f"C{index:02d}: AUC={metrics['question']['auc']}, "
              f"Brier={metrics['question']['brier']}, ACC={metrics['question']['acc']}",
              flush=True)
    winner = max(candidates, key=lambda item: _ranking_key(item["selection_metrics"]))
    chosen = PARAMETER_CANDIDATES[int(winner["id"][1:])]
    checkpoint = {
        "status": "selection_complete",
        "selection_folds": [0, 1, 2, 3],
        "candidate_ranking": ["question_auc_desc", "question_brier_asc",
                              "question_acc_desc", "candidate_order_asc"],
        "candidates": candidates,
        "selected_candidate": winner["id"],
        "selected_parameters": asdict(chosen),
        "max_train_rows": max_train_rows,
    }
    _atomic_json(output_dir / "selection_report.json", checkpoint)
    validation = score_train_valid(
        chosen, {4}, max_rows=max_train_rows,
        prediction_path=output_dir / "fold4_predictions.jsonl",
    )
    native_validation = score_native_kc_fold(chosen, {4}, max_rows=max_train_rows)
    _atomic_json(output_dir / "validation_report.json", {
        **checkpoint,
        "status": "validation_complete",
        "fold4_validation": validation,
        "fold4_native_kc_validation": native_validation,
    })
    test = None
    native_test = None
    if not skip_test:
        test = score_window_csv(
            TEST_WINDOW_FILE, output_dir / "test_predictions.jsonl", chosen,
            level="question", max_rows=max_test_rows,
        )
        _atomic_json(output_dir / "question_test_report.json", test)
        if not skip_native_test:
            native_test = score_window_csv(
                KC_TEST_WINDOW_FILE, output_dir / "test_native_kc_predictions.jsonl", chosen,
                level="kc", max_rows=max_test_rows,
            )
            _atomic_json(output_dir / "native_kc_test_report.json", native_test)
    report = {
        "status": "smoke" if max_train_rows is not None or max_test_rows is not None
                  or skip_test or skip_native_test else "full",
        "model": "global_shared_classic_bkt",
        "selection_folds": [0, 1, 2, 3],
        "validation_fold": 4,
        "test_source": str(TEST_WINDOW_FILE),
        "test_protocol": "window_level_sealed",
        "test_protocol_limitation": (
            "测试窗口首窗可能全为 mask=1，这些目标均从初始先验预测。"
            "同一交互在后续窗口可能作为 mask=-1 历史出现；"
            "封存仅针对当前窗口目标，不是全局永久封存，"
            "不可与 pyKT 逐题更新测试协议直接比较。"
        ),
        "candidate_ranking": ["question_auc_desc", "question_brier_asc",
                              "question_acc_desc", "candidate_order_asc"],
        "question_aggregation": "equal_weight_mean_of_pre_answer_kc_probabilities; heuristic",
        "acc_threshold": 0.5,
        "max_train_rows": max_train_rows,
        "max_test_rows": max_test_rows,
        "native_kc_source": str(KC_TRAIN_FILE),
        "native_kc_test_source": str(KC_TEST_WINDOW_FILE),
        "kc_metric_distinction": "kc_from_question 与 kc_native 来自不同 CSV，不要求数量一致",
        "candidates": candidates,
        "selected_candidate": winner["id"],
        "selected_parameters": asdict(chosen),
        "fold4_validation": validation,
        "fold4_native_kc_validation": native_validation,
        "independent_test": test,
        "independent_native_kc_test": native_test,
    }
    _atomic_json(output_dir / "report.json", report)
    return report


def resume_tests_from_validation(output_dir: Path = DEFAULT_OUTPUT,
                                 max_test_rows: int | None = None,
                                 skip_native_test: bool = False) -> dict:
    """从已完成的筛选与 Fold4 验证检查点继续测试，避免重复遍历训练数据。"""
    output_dir = Path(output_dir)
    checkpoint_path = output_dir / "validation_report.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("status") != "validation_complete":
        raise ValueError("缺少已完成的验证检查点")
    chosen = BKTParameters(**checkpoint["selected_parameters"])
    test = score_window_csv(
        TEST_WINDOW_FILE, output_dir / "test_predictions.jsonl", chosen,
        level="question", max_rows=max_test_rows,
    )
    _atomic_json(output_dir / "question_test_report.json", test)
    native_test = None
    if not skip_native_test:
        native_test = score_window_csv(
            KC_TEST_WINDOW_FILE, output_dir / "test_native_kc_predictions.jsonl", chosen,
            level="kc", max_rows=max_test_rows,
        )
        _atomic_json(output_dir / "native_kc_test_report.json", native_test)
    report = {
        "status": "full" if checkpoint.get("max_train_rows") is None
                  and max_test_rows is None and not skip_native_test else "smoke",
        "model": "global_shared_classic_bkt",
        "selection_folds": [0, 1, 2, 3],
        "validation_fold": 4,
        "test_source": str(TEST_WINDOW_FILE),
        "native_kc_source": str(KC_TRAIN_FILE),
        "native_kc_test_source": str(KC_TEST_WINDOW_FILE),
        "test_protocol": "window_level_sealed",
        "test_protocol_limitation": (
            "测试窗口首窗可能全为 mask=1，目标均从初始先验预测；"
            "同一交互在后续窗口可能作为 mask=-1 历史出现。"
            "不可与 pyKT 逐题协议直接比较。"
        ),
        "candidate_ranking": checkpoint["candidate_ranking"],
        "question_aggregation": "equal_weight_mean_of_pre_answer_kc_probabilities; heuristic",
        "acc_threshold": 0.5,
        "kc_metric_distinction": "kc_from_question 与 kc_native 来自不同 CSV，不要求数量一致",
        "max_train_rows": checkpoint.get("max_train_rows"),
        "max_test_rows": max_test_rows,
        "candidates": checkpoint["candidates"],
        "selected_candidate": checkpoint["selected_candidate"],
        "selected_parameters": checkpoint["selected_parameters"],
        "fold4_validation": checkpoint["fold4_validation"],
        "fold4_native_kc_validation": checkpoint["fold4_native_kc_validation"],
        "independent_test": test,
        "independent_native_kc_test": native_test,
    }
    _atomic_json(output_dir / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-train-rows", type=int)
    parser.add_argument("--max-test-rows", type=int)
    parser.add_argument("--skip-test", action="store_true")
    parser.add_argument("--skip-native-test", action="store_true")
    parser.add_argument("--resume-validation", action="store_true",
                        help="使用 validation_report.json 跳过已完成的筛选和验证")
    args = parser.parse_args()
    if args.resume_validation:
        if args.skip_test or args.max_train_rows is not None:
            raise ValueError("恢复测试时不能指定 --skip-test 或 --max-train-rows")
        report = resume_tests_from_validation(args.output_dir, args.max_test_rows,
                                              args.skip_native_test)
    else:
        report = run_baseline(args.output_dir, args.max_train_rows,
                              args.max_test_rows, args.skip_test, args.skip_native_test)
    print("已选参数:", report["selected_candidate"], report["selected_parameters"])
    print("Fold 4:", report["fold4_validation"]["question"])
    print("独立测试:", report["independent_test"]["question"]
          if report["independent_test"] else "跳过")


if __name__ == "__main__":
    main()
