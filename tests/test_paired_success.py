from itertools import product
import unittest

from paired_success import compare


def grid():
    return [dict(train_seed=s, task_id=t, eval_seed=e, checkpoint=20, success=0)
            for s, t, e in product(range(5), ["csv", "chart"], range(8))]


class TestPairedSuccess(unittest.TestCase):
    def test_one_sign_per_seed_not_per_rollout(self):
        base = grid()
        changed = [dict(r, success=int(r["task_id"] == "csv")) for r in reversed(base)]
        out = compare(base, changed, 20)
        self.assertEqual(out["paired_rows"], 80)
        self.assertEqual(out["delta_pp"], 50)
        self.assertEqual(out["two_sided_seed_flip_p"], 2 / 32)
        self.assertEqual(out["per_seed"][0]["fixed"], 8)
        self.assertEqual(compare(changed, base, 20)["per_seed"][0]["broken"], 8)
        self.assertEqual(compare(base, base, 20)["two_sided_seed_flip_p"], 1)

    def test_reject_bad_pairs(self):
        a = grid()
        for b in (a[1:], a + a[:1], [dict(a[0], checkpoint=19)] + a[1:],
                  [dict(a[0], success=2)] + a[1:]):
            with self.assertRaises(ValueError):
                compare(a, b, 20)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            compare(a[1:], a[1:], 20)
