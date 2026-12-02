"""Regression oracles for the combined integration preview."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import batch_integrate  # noqa: E402

BASE = "1" * 40
HEAD = "2" * 40


class BatchIntegrationTests(unittest.TestCase):
    def check_subset(self, numbers, passing_sets, expected):
        candidates = [{"number": n} for n in numbers]
        calls = []

        def oracle(prs, base_sha):
            self.assertEqual(base_sha, BASE)
            key = tuple(pr["number"] for pr in prs)
            calls.append(key)
            return key in passing_sets, "synthetic integration failure"

        with patch.object(batch_integrate, "test_subset", side_effect=oracle):
            with redirect_stdout(StringIO()):
                result = batch_integrate.isolate_passing_subset(candidates, BASE)
        actual = tuple(pr["number"] for pr in result)
        self.assertEqual(actual, expected)
        if actual:
            self.assertIn(actual, passing_sets)
            self.assertIn(actual, calls)
        return calls

    def test_combined_failure_is_not_reclassified_when_both_halves_pass(self):
        calls = self.check_subset((1, 2), {(1,), (2,)}, (1,))
        self.assertEqual(calls.count((1, 2)), 1)

    def test_recombines_only_after_smaller_combined_oracle_passes(self):
        calls = self.check_subset((1, 2, 3), {(1,), (3,), (1, 3)}, (1, 3))
        self.assertIn((1, 3), calls)
        self.check_subset((1, 2, 3), {(1,), (3,)}, (1,))

    def test_preserves_verified_right_when_left_fails(self):
        self.check_subset((1, 2), {(2,)}, (2,))

    def test_empty_or_fully_failed_batch(self):
        self.assertEqual(self.check_subset((), set(), ()), [])
        self.check_subset((1, 2), set(), ())

    def test_successful_full_batch(self):
        self.assertEqual(self.check_subset((1, 2), {(1, 2)}, (1, 2)), [(1, 2)])

    def test_integrates_the_checked_commit_not_a_mutable_ref(self):
        pr = {"number": 1, "headRefOid": HEAD}
        calls = []

        def git(cmd, check=True):
            calls.append(cmd)
            stdout = HEAD + "\n" if cmd == ["git", "rev-parse", "refs/batch/pr-1"] else ""
            return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

        with patch.object(batch_integrate, "run", side_effect=git):
            self.assertEqual(batch_integrate.test_subset([pr], BASE), (True, "ok"))
        self.assertEqual(calls[0], ["git", "checkout", "-B", "agent-batch-integration", BASE])
        self.assertIn(["git", "merge", "--no-ff", "--no-edit", HEAD], calls)

    def test_main_status_reports_combined_failure(self):
        prs = [{"number": 1, "headRefOid": HEAD}, {"number": 2, "headRefOid": "3" * 40}]
        for combined_passes in (False, True):
            with self.subTest(combined_passes=combined_passes):
                def oracle(candidate, base_sha):
                    self.assertEqual(base_sha, BASE)
                    return len(candidate) == 1 or combined_passes, "combined CI failure"

                def git(cmd):
                    if cmd == ["git", "rev-parse", "--verify", "origin/main^{commit}"]:
                        return SimpleNamespace(stdout=BASE + "\n")
                    return SimpleNamespace(stdout="")
                out = StringIO()
                with (
                    patch("sys.argv", ["batch_integrate.py", "--goal-label", "goal:test", "--dry-run"]),
                    patch.object(batch_integrate, "run", side_effect=git),
                    patch.object(batch_integrate, "fetch_eligible_prs", return_value=prs),
                    patch.object(batch_integrate, "test_subset", side_effect=oracle),
                    redirect_stdout(out),
                ):
                    status = batch_integrate.main()
                self.assertEqual(status, 0 if combined_passes else 1)
                self.assertIn(f"on {BASE}", out.getvalue())
                expected = "[1, 2]" if combined_passes else "[1]"
                self.assertIn(f"verified passing subset = {expected}", out.getvalue())
                self.assertIn(f"PR #1: {HEAD}", out.getvalue())


if __name__ == "__main__":
    unittest.main()
