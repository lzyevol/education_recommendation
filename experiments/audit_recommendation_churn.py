"""WO-B post-processing of the frozen top-5 log. No ranking or data replay."""

from collections import Counter
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median


ROOT = Path(__file__).resolve().parents[1] / "experiments/results/recommendation"
GROUPS = ("all_deferred", "partial", "none")
K = 5


def _slots(value):
    """Convert a logged fraction back to an exact count, rejecting rounding."""
    count = Fraction(str(value)) * K
    if count.denominator != 1 or not 0 <= count <= K:
        raise ValueError(f"invalid top-{K} fraction: {value}")
    return int(count)


def summarize_provider(rows, mode):
    """Compare logged overall churn with independently reconstructed set changes."""
    groups = {key: Counter() for key in GROUPS}
    logged = 0
    changed_when_all = []
    for line, row in enumerate(rows, 1):
        cell = row["providers"][mode]
        kcs = row["probe_kc_ids"]
        d = cell["probe_deferred_kc_observations"]
        if (not kcs or len(kcs) != len(set(kcs)) or type(d) is not int
                or not 0 <= d <= len(kcs) or cell["probe_deferred"] != (d > 0)):
            raise ValueError(f"inconsistent probe at line {line} for {mode}")
        key = "none" if d == 0 else "all_deferred" if d == len(kcs) else "partial"
        before, after = cell["top5_item_ids"], cell["perturbed_top5_item_ids"]
        if any(len(items) != K or len(set(items)) != K for items in (before, after)):
            raise ValueError(f"invalid top-5 at line {line} for {mode}")
        removed = len(set(before) - set(after))
        count = _slots(cell["churn"])
        if count != removed:
            raise ValueError(f"churn disagrees with item IDs at line {line} for {mode}")
        logged += count
        groups[key].update(points=1, probe_kcs=len(kcs), deferred_kcs=d,
                           changed_points=int(removed > 0), replaced_slots=removed)
        if key == "all_deferred" and removed:
            changed_when_all.append(line)

    total = len(rows)
    overall = Fraction(logged, total * K)
    group_rows = {}
    contributions = {}
    for key, group in groups.items():
        n = group["points"]
        average = Fraction(group["replaced_slots"], K * n) if n else None
        contributions[key] = n * average if n else 0
        group_rows[key] = {
            "points": n, "probe_kcs": group["probe_kcs"],
            "deferred_kcs": group["deferred_kcs"], "changed_points": group["changed_points"],
            "replaced_slots": group["replaced_slots"],
            "churn": float(average) if n else None,
        }
    two = (contributions["partial"] + contributions["none"]) / total
    full = sum(contributions.values()) / total
    if full != overall or (mode == "C" and two != overall):
        raise AssertionError(f"weighted churn failed for {mode}")
    return {
        "groups": group_rows, "overall_churn": float(overall),
        "two_term_churn": float(two), "two_term_abs_error": float(abs(overall - two)),
        "three_term_churn": float(full), "three_term_abs_error": float(abs(overall - full)),
        "all_deferred_changed_log_lines": changed_when_all,
    }


def audit(rows, report):
    points = Counter(row["student_id"] for row in rows)
    if (report["test_fold_used"] or report["evaluation_folds"] != [2, 3]
            or len(rows) != report["decision_points"] or len(rows) != 5000
            or len({row["event_id"] for row in rows}) != len(rows)
            or len(points) != report["students"] or len(points) != 200
            or set(points.values()) != {25}):
        raise ValueError("expected the frozen 200 x 25 development points")
    providers = {}
    for mode in ("C11", "refit", "C", "E"):
        summary = summarize_provider(rows, mode)
        groups = summary["groups"]
        expected = report["providers"][mode]
        cells = [row["providers"][mode] for row in rows]
        # Reproduce the frozen float aggregation only for this input check.
        # The identities above use integer slot counts and exact fractions.
        if (mean(v["churn"] for v in cells) != expected["churn_mean"]
                or groups["none"]["points"] != expected["churn_when_probe_not_deferred_count"]
                or len(rows) - groups["none"]["points"] != expected["probe_deferred_point_count"]
                or sum(g["deferred_kcs"] for g in groups.values())
                != expected["probe_deferred_kc_observation_count"]):
            raise AssertionError(f"frozen counts disagree for {mode}")
        distances = [-score for v in cells for score in v["top5_primary_scores"]]
        if (any(v["ability_match"] != 1 or len(v["top5_primary_scores"]) != K for v in cells)
                or min(distances) < 0 or max(distances) > 0.1):
            raise AssertionError(f"check ability-match saturation for {mode}")
        summary["selected_abs_distance_from_0_7"] = {
            "median": median(distances), "maximum": max(distances),
            "within_0_01_count": sum(d <= 0.01 for d in distances)}
        providers[mode] = summary

    # Protocol §4: providers are self-scored, independent baselines use refit.
    # BKT_greedy reuses the C11 list. Check every list before using its score.
    for row in rows:
        if row["providers"]["C11"]["top5_item_ids"] != row["baselines"]["BKT_greedy"]["top5_item_ids"]:
            raise AssertionError("C11 and BKT_greedy lists differ")
    slots = K * len(rows)
    hits = {"refit": sum(_slots(r["providers"]["refit"]["ability_match"]) for r in rows)}
    for name in ("BKT_greedy", "difficulty", "static", "random"):
        count = sum(_slots(r["baselines"][name]["ability_match_refit_scale"]) for r in rows)
        if count / slots != report["baselines"][name]["ability_match_refit_scale_mean"]:
            raise AssertionError(f"refit-scale counts disagree for {name}")
        hits["C11" if name == "BKT_greedy" else name] = count
    return {
        "points": len(rows), "students": len(points), "providers": providers,
        "refit_scale": {"slots": slots, "hits_in_0_6_to_0_8": hits,
                        "rates": {k: v / slots for k, v in hits.items()},
                        "refit_to_C11_match_ratio": hits["refit"] / hits["C11"]},
    }


def main():
    folder = ROOT / "churn"
    raw = (folder / "pairwise.jsonl").read_bytes()
    frozen = (folder / "report.json").read_bytes()
    result = audit([json.loads(line) for line in raw.splitlines()], json.loads(frozen))
    result["input_sha256"] = {"pairwise.jsonl": sha256(raw).hexdigest(),
                              "report.json": sha256(frozen).hexdigest()}
    out = ROOT / "wo_b" / "churn_audit.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({m: {k: v[k] for k in ("overall_churn", "two_term_abs_error",
                                             "three_term_abs_error")}
                      for m, v in result["providers"].items()}))
    print(json.dumps(result["refit_scale"]))


if __name__ == "__main__":
    main()
