"""Synthetic scoring only. No task execution, torch, model or network required."""
import unittest

from audit_credit import analyze


def pair(task, state, student, oracle, placebo, n=1):
    def arm(margin):
        return {"preferred": [-4.0 + margin] * n, "alternative": [-4.0]}

    return {
        "task_id": task, "state_id": state,
        "oracle_context_tokens": 12, "placebo_context_tokens": 12,
        "target_ids": {"preferred": [23] * n, "alternative": [17]},
        "student": arm(student), "oracle": arm(oracle), "placebo": arm(placebo),
    }


class AuditMetrics(unittest.TestCase):
    def test_positive_lift_but_all_three_still_wrong(self):
        out = analyze([pair("csv", "1", -2, -1, -3)])
        self.assertEqual(out["oracle_lift_ranking"], 1)
        self.assertEqual(out["placebo_lift_ranking"], 0)
        self.assertEqual(out["oracle_minus_placebo_lift_ranking"], 1)
        self.assertEqual(out["oracle_vs_placebo_margin_win_rate"], 1)
        for arm in ("student", "oracle", "placebo"):
            self.assertEqual(out[f"{arm}_ranking"], 0)
        self.assertEqual(out["oracle_minus_placebo_ranking"], 0)
        self.assertEqual(out["oracle_fix_share"], 0)
        self.assertIsNone(out["oracle_minus_placebo_ranking_95_interval"])

    def test_weight_tasks_not_states_and_keep_paired_intervals(self):
        rows = [
            pair("a", "1", -1, 1, -1), pair("a", "2", -1, 1, -1),
            pair("b", "1", 1, -1, 1, n=2),
        ]
        out = analyze(rows, resamples=100)
        self.assertEqual(out, analyze(reversed(rows), resamples=100))
        self.assertEqual(out["oracle_fix_share"], .5)
        self.assertEqual(out["oracle_regression_share"], .5)
        self.assertEqual(out["oracle_minus_student_ranking"], 0)
        self.assertEqual(out["oracle_minus_placebo_ranking_95_interval"], [-1., 1.])
        subset = out["equal_action_length"]
        self.assertEqual((subset["tasks"], subset["paired_states"]), (1, 2))
        self.assertEqual(subset["oracle_minus_placebo_ranking"], 1)
        self.assertIsNone(subset["oracle_minus_placebo_ranking_95_interval"])

    def test_ties_do_not_count_as_fix_or_regression(self):
        out = analyze([pair("a", "1", 0, 1, -1, n=2)])
        self.assertEqual(out["student_ranking"], .5)
        self.assertEqual(out["oracle_fix_share"], 0)
        self.assertEqual(out["placebo_regression_share"], 0)
        self.assertIsNone(out["equal_action_length"])

    def test_invalid_placebo_budget_not_equal_to_one_token(self):
        row = pair("a", "1", 1, 1, 1)
        row.update(oracle_context_tokens=1, placebo_context_tokens=True)
        with self.assertRaisesRegex(ValueError, "budgets"):
            analyze([row])
