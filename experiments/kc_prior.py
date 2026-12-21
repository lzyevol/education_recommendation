"""WO-C: nested KC initial mastery estimates on the frozen capped replay."""

import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from math import fsum
from operator import attrgetter
from pathlib import Path

from experiments.constant_strata import LAYERS, history_bucket
from experiments.kc_prior_stats import REPLICATES, SEED, frozen_baselines, paired_intervals
from experiments.reset_protocol import score_sequence, stream_interactions
from experiments.select_params_reset import G, T, OUTPUT as REFIT, SAMPLE_SIZE, anchored_l0
from experiments.student_splits import OUTPUT as SPLITS
from src.knowledge.estimator import BKTParameters
from src.paths import PROJECT_ROOT, TRAIN_FILE


OUTPUT = PROJECT_ROOT / "experiments/results/priors"
ALPHAS = (5, 20, 50, 100, 200)
SLIP = 0.15
STOP_BELOW = 0.001
FROZEN_REFIT = "af4f3b154dbe06f9eb87b7b72d670f0c16fceea36c1e3341244f5519fd3e95b3"


def validate_partition(folds, population):
    """Each student validates once and trains only in complementary folds."""
    seen = set()
    for fold in folds:
        train = set(fold["train_student_ids"])
        valid = set(fold["eval_student_ids"])
        if (not valid or not train or train & valid or seen & valid
                or train | valid != population
                or len(train) != len(fold["train_student_ids"])
                or len(valid) != len(fold["eval_student_ids"])):
            raise ValueError("invalid or overlapping training/evaluation students")
        seen.update(valid)
    if seen != population:
        raise ValueError("incomplete validation coverage")


def frozen_design():
    raw = (REFIT / "report.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != FROZEN_REFIT:
        raise ValueError("capped refit report has changed")
    refit = json.loads(raw)
    raw = SPLITS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != refit["split_sha256"]:
        raise ValueError("student splits differ from capped refit")
    splits = json.loads(raw)
    if (refit["protocol"] != "sliding_200_capped" or splits["source_folds"] != [0, 1, 2, 3]
            or (G, T, SAMPLE_SIZE) != (0.20, 0.05, 600)):
        raise ValueError("unexpected replay design")
    folds = splits["outer_folds"]
    population = {uid for fold in folds for uid in fold["eval_student_ids"]}
    validate_partition(folds, population)
    if len(population) != splits["student_count"] or len(folds) != 5:
        raise ValueError("unexpected development coverage")
    for fold, params in zip(folds, refit["outer_parameters"], strict=True):
        if (fold["fold"] != params["outer_fold"] or params["selected_slip"] != SLIP
                or len(fold["inner_folds"]) != 3):
            raise ValueError("unexpected outer parameters")
        validate_partition(fold["inner_folds"], set(fold["train_student_ids"]))
        for inner, record in zip(fold["inner_folds"], params["inner_folds"], strict=True):
            sample = set(record["sample_student_ids"])
            if (inner["fold"] != record["inner_fold"] or len(sample) != SAMPLE_SIZE
                    or not sample.issubset(inner["eval_student_ids"])):
                raise ValueError("invalid frozen inner sample")
    return folds, refit


@dataclass
class Counts:
    targets: int = 0
    positive: int = 0
    n: Counter = field(default_factory=Counter)
    c: Counter = field(default_factory=Counter)

    @property
    def rate(self):
        return self.positive / self.targets


def count_student(events):
    counts = Counts()
    for event in events:
        counts.targets += 1
        counts.positive += event.correct
        counts.n.update(event.kcs)
        if event.correct:
            counts.c.update(event.kcs)
    return counts


def training_counts(by_student, train_ids):
    # Never derive training totals by subtracting held-out labels.
    totals = Counts()
    for uid in train_ids:
        counts = by_student[uid]
        totals.targets += counts.targets
        totals.positive += counts.positive
        totals.n.update(counts.n)
        totals.c.update(counts.c)
    return totals


def prior_table(counts, alpha):
    """Map response probability to the same mastery scale and bounds as refit."""
    if alpha not in ALPHAS:
        raise ValueError("alpha outside the WO-C grid")
    rate = counts.rate
    table = {}
    for kc, n in counts.n.items():
        p = (counts.c[kc] + alpha * rate) / (n + alpha)
        table[kc] = (p, anchored_l0(p, SLIP)[0])
    # score_sequence defaults absent KCs to params.initial_mastery (global L0).
    return table


def students(ids=None):
    events = stream_interactions(TRAIN_FILE, test_windows=False, student_ids=ids)
    return groupby(events, key=attrgetter("student_id"))


def pooled_choice(losses, targets):
    curve = {a: fsum(losses[a]) / targets for a in ALPHAS}
    return min(ALPHAS, key=lambda a: (curve[a], a)), curve


def select_alphas(folds, refit, by_student):
    """Use the exact WO-06 inner samples, scoring only the five allowed priors."""
    jobs = defaultdict(list)
    records = []
    for outer, params in zip(folds, refit["outer_parameters"], strict=True):
        group = []
        for inner, sample in zip(outer["inner_folds"], params["inner_folds"], strict=True):
            train = training_counts(by_student, inner["train_student_ids"])
            if train.rate != sample["train_correct_rate"]:
                raise ValueError("inner training rate differs from the frozen anchor")
            model = BKTParameters(anchored_l0(train.rate, SLIP)[0], T, G, SLIP)
            priors = {a: {k: m for k, (_, m) in prior_table(train, a).items()} for a in ALPHAS}
            record = dict(inner_fold=inner["fold"], train_students=len(inner["train_student_ids"]),
                          train_targets=train.targets, train_correct_rate=train.rate,
                          validation_students=len(sample["sample_student_ids"]),
                          validation_targets=0, losses={a: [] for a in ALPHAS})
            group.append(record)
            for uid in sample["sample_student_ids"]:
                jobs[uid].append((model, priors, record))
        records.append(group)

    # One pass over the union of the frozen samples. Each job has its own inner
    # training counts, even if this student validates in several outer designs.
    for uid, group in students(set(jobs)):
        events = list(group)
        for model, priors, record in jobs[uid]:
            record["validation_targets"] += len(events)
            for a, prior in priors.items():
                scores = score_sequence(events, model, history_mode="capped", prior=prior)
                record["losses"][a].append(fsum((s["prediction"] - s["correct"]) ** 2 for s in scores))

    selections = []
    for group, params in zip(records, refit["outer_parameters"], strict=True):
        totals = {a: [] for a in ALPHAS}
        targets = 0
        for record, sample in zip(group, params["inner_folds"], strict=True):
            n = record["validation_targets"]
            losses = record.pop("losses")
            if n != sample["sample_targets"] or any(len(v) != SAMPLE_SIZE for v in losses.values()):
                raise ValueError("incomplete inner scoring")
            targets += n
            record["brier_by_alpha"] = {}
            for a in ALPHAS:
                value = fsum(losses[a])
                totals[a].append(value)
                record["brier_by_alpha"][a] = value / n
        alpha, curve = pooled_choice(totals, targets)
        selections.append(dict(outer_fold=params["outer_fold"], selected_alpha=alpha,
                               inner_pooled_brier=curve, inner_folds=group))
    return selections


def score_student(events, model, priors):
    cells = {key: {"count": 0, "positive": 0, "squared_error_sum": 0.0}
             for key in ("overall", *LAYERS)}
    for row in score_sequence(events, model, history_mode="capped", prior=priors):
        error = (row["prediction"] - row["correct"]) ** 2
        for key in ("overall", history_bucket(row["min_history"])):
            cell = cells[key]
            cell["count"] += 1
            cell["positive"] += row["correct"]
            cell["squared_error_sum"] += error
    return cells


def evaluate(folds, refit, by_student, selections):
    membership = {}
    models = {}
    rows = []
    for fold, frozen, info in zip(folds, refit["outer_parameters"], selections, strict=True):
        index = fold["fold"]
        train = training_counts(by_student, fold["train_student_ids"])
        l0 = frozen["selected_l0"]
        if train.rate != frozen["outer_train_correct_rate"] or anchored_l0(train.rate, SLIP)[0] != l0:
            raise ValueError("outer train counts do not reproduce frozen L0")
        alpha = info["selected_alpha"]
        table = prior_table(train, alpha)
        model = BKTParameters(l0, T, G, SLIP)
        models[index] = (model, {kc: m for kc, (_, m) in table.items()})
        # Held-out support is only used for reporting fallback exposure.
        support = Counter()
        for uid in fold["eval_student_ids"]:
            membership[uid] = index
            support.update(by_student[uid].n)
        missing = sorted(support.keys() - table.keys())
        info.update(train_students=len(fold["train_student_ids"]), train_targets=train.targets,
                    train_correct_rate=train.rate, frozen_l0=l0, train_kcs=len(table),
                    eval_students=len(fold["eval_student_ids"]), eval_kcs=len(support),
                    fallback_kcs=missing, fallback_observations=sum(support[k] for k in missing))
        for kc in sorted(table.keys() | support.keys()):
            p, m0 = table.get(kc, (train.rate, l0))
            rows.append(dict(outer_fold=index, kc_id=kc, n=train.n[kc], c=train.c[kc],
                             alpha=alpha, global_rate=train.rate, p_kc=p, global_l0=l0,
                             m0=m0, eval_observations=support[kc], fallback=int(kc not in table)))
    results = {}
    for uid, events in students():
        index = membership[uid]
        results[uid] = dict(outer_fold=index, layers=score_student(events, *models[index]))
    if results.keys() != membership.keys():
        raise ValueError("incomplete outer predictions")
    return results, rows


def gate(improvement):
    stop = improvement < STOP_BELOW
    return dict(threshold=STOP_BELOW, stop=stop,
                verdict="收益可忽略" if stop else "整体改善达到工单门槛")


def run():
    folds, refit = frozen_design()
    print("WO-C: checking capped baselines and counting development students", flush=True)
    baselines = frozen_baselines()
    by_student = {uid: count_student(events) for uid, events in students()}
    if by_student.keys() != baselines.keys():
        raise ValueError("student population differs from frozen baselines")
    print("WO-C: frozen inner validation samples, alpha =", ALPHAS, flush=True)
    selections = select_alphas(folds, refit, by_student)
    print("WO-C: outer evaluation, selected =", [s["selected_alpha"] for s in selections], flush=True)
    stats, rows = evaluate(folds, refit, by_student, selections)
    print("WO-C: paired student bootstrap", REPLICATES, flush=True)
    metrics = paired_intervals(baselines, stats)
    for layer, cell in metrics.items():
        expected = refit["bootstrap"]["vs_constant"][layer]["refit_brier_95"]
        if max(abs(a - b) for a, b in zip(cell["refit"]["ci95"], expected, strict=True)) > 1e-12:
            raise ValueError(f"student bootstrap does not reproduce frozen refit in {layer}")
    fallback_ids = sorted({kc for s in selections for kc in s["fallback_kcs"]})
    report = dict(
        task="WO-C", protocol=refit["protocol"], source_folds=[0, 1, 2, 3],
        split_sha256=refit["split_sha256"], refit_sha256=FROZEN_REFIT,
        students=len(stats), guess=G, transition=T, slip=SLIP, alpha_grid=ALPHAS,
        selection="Minimum pooled question Brier on three frozen inner samples, smaller alpha on ties",
        prior="p=(c+alpha*train_question_rate)/(n+alpha); m0=clip((p-G)/(1-S-G),0.50,0.95)",
        fallback=dict(rule="eval KC with n=0 among outer training students",
                      distinct_kcs=len(fallback_ids), kc_ids=fallback_ids,
                      distinct_eval_kcs=len({r["kc_id"] for r in rows if r["eval_observations"]}),
                      fold_kcs=sum(len(s["fallback_kcs"]) for s in selections),
                      eval_fold_kcs=sum(s["eval_kcs"] for s in selections),
                      observations=sum(s["fallback_observations"] for s in selections)),
        bootstrap=dict(unit="student", replicates=REPLICATES, seed=SEED,
                       interval="paired percentile 95%", frozen_refit_ci_checked=True),
        folds=selections, metrics=metrics, improvement_definition="refit - kc_prior",
        gate=gate(metrics["overall"]["improvement"]))
    return report, rows, stats


def save(report, rows, stats, output: Path = OUTPUT):
    from experiments.kc_prior_report import render

    csv_text = io.StringIO()
    writer = csv.DictWriter(csv_text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files = {
        "report.json": json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        "prior_table.csv": csv_text.getvalue(),
        "student_sufficient_stats.jsonl": "".join(
            json.dumps({"student_id": uid, **record}) + "\n" for uid, record in stats.items()),
        "ladder.md": render(report),
    }
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = output / name
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise ValueError(f"{path} differs, preserving the existing result")
        else:
            with path.open("x", encoding="utf-8", newline="") as dest:
                dest.write(content)


if __name__ == "__main__":
    report, rows, stats = run()
    save(report, rows, stats)
    print(json.dumps(report["metrics"]["overall"]))
    print((OUTPUT / "ladder.md").relative_to(PROJECT_ROOT))
