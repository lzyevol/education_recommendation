import unittest

from experiments.feasibility.demo_workload import (
    EXPECTED_AFFECTED, EXPECTED_TOTAL, load_workload_inputs, summarize_requests,
)
from experiments.feasibility.repair import replay_events
from experiments.feasibility.revision_scenarios import load_selected


def fixture_rows():
    rows = []
    for index in range(108):
        changed = EXPECTED_AFFECTED // 108 + (index < EXPECTED_AFFECTED % 108)
        total = EXPECTED_TOTAL // 108 + (index < EXPECTED_TOTAL % 108)
        # A large isolated trial must not affect the request median. Across
        # requests the medians are exactly 0..107.
        samples = [float(index)] * 4 + [100000.0]
        rows.append({
            "affected_states": changed, "total_states": total,
            "independent_affected_states": changed, "independent_total_states": total,
            "max_abs_difference": 0.0, "consistency_pass": True,
            "repair_ms_samples": samples,
            "b4_projection_ms_samples": [value / 2 for value in samples],
            "event_version_ms_samples": [value / 2 for value in samples],
        })
    return rows


class DemoWorkloadTests(unittest.TestCase):
    def test_adapter_exactly_matches_frozen_development_request_inputs(self):
        plan, normalized, hashes = load_workload_inputs()
        original = load_selected(plan)
        self.assertEqual(len(normalized), 18)
        for student_id in original:
            self.assertEqual(replay_events(normalized[student_id]), original[student_id])
        self.assertEqual(len(hashes["normalized_selected_events"]), 64)

    def test_request_medians_are_aggregated_before_quantiles(self):
        rows = fixture_rows()
        result = summarize_requests(rows, 18, {})
        self.assertEqual(result["request_count"], 108)
        self.assertEqual(result["affected_states"], 12690)
        self.assertEqual(result["total_states"], 4651146)
        self.assertEqual(result["repair_ms_median"], 53.5)
        self.assertAlmostEqual(result["repair_ms_p95"], 101.65)
        self.assertAlmostEqual(result["b4_projection_ms_p95"], 50.825)
        self.assertEqual(result["requests"], rows)

    def test_missing_request_or_changed_denominator_cannot_claim_reproduction(self):
        rows = fixture_rows()
        with self.assertRaisesRegex(AssertionError, "reproduction differs"):
            summarize_requests(rows[:-1], 18, {})
        rows[0]["total_states"] += 1
        with self.assertRaisesRegex(AssertionError, "reproduction differs"):
            summarize_requests(rows, 18, {})

    def test_five_independent_trials_required_per_request(self):
        rows = fixture_rows()
        rows[0]["repair_ms_samples"] = [1.0]
        with self.assertRaisesRegex(AssertionError, "exactly five"):
            summarize_requests(rows, 18, {})


if __name__ == "__main__":
    unittest.main()
