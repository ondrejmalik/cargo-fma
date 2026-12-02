#!/usr/bin/env python3
"""Unit tests for the lease-based ClaimBot (grant, renewal, lazy expiry, takeover, unclaim, scope conflict)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gh_ci import claim_command, config as cfg_mod  # noqa: E402

REPO = "owner/repo"


class FakeGitHub:
    def __init__(self) -> None:
        self.now = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)
        self.items: dict[int, dict] = {
            1: {
                "number": 1,
                "state": "open",
                "title": "Roadmap: v0.2",
                "body": "**Stage Gate:** `active`",
                "milestone": {"number": 1, "state": "open"},
                "labels": [{"name": "roadmap"}, {"name": "stage:active"}],
            },
            10: {
                "number": 10,
                "state": "open",
                "title": "Win32 topology",
                "body": "Touch Scope: `crates/zen2top-platform/src/win32/topology.rs`",
                "milestone": {"number": 1},
                "labels": [{"name": "ready"}, {"name": "scope:approved"}],
            },
            11: {
                "number": 11,
                "state": "open",
                "title": "Overlapping Win32 topology",
                "body": "Touch Scope: `crates/zen2top-platform/src/win32/`",
                "milestone": {"number": 1},
                "labels": [{"name": "ready"}, {"name": "scope:approved"}],
            },
            20: {
                "number": 20,
                "state": "open",
                "title": "PR for #10",
                "body": "Closes #10\nSession: impl-1111",
                "pull_request": {},
                "draft": False,
                "head": {"sha": "a" * 40},
                "base": {"ref": "main"},
                "labels": [{"name": "needs-review"}],
            },
        }
        self.comments: dict[int, list[dict]] = {1: [], 10: [], 11: [], 20: []}
        self.open_prs: list[dict] = []
        self.pr_files: dict[int, list[dict]] = {}
        self.next_id = 100
        self.permissions = {"owner": "admin", "other": "write"}

    def comment(self, number, body, actor="owner", association="OWNER"):
        self.next_id += 1
        timestamp = cfg_mod.fmt_iso(self.now)
        entry = {
            "id": self.next_id,
            "user": {"login": actor},
            "author_association": association,
            "body": body,
            "created_at": timestamp,
            "updated_at": timestamp,
            "issue_url": f"https://api.github.com/repos/{REPO}/issues/{number}",
        }
        self.comments.setdefault(number, []).append(entry)
        return entry

    def api(self, repo: str, path: str, *, method: str = "GET", fields=None):
        if method == "GET":
            if path.startswith("collaborators/"):
                return {"permission": self.permissions.get(path.split("/")[1], "read")}
            if path.startswith("issues/"):
                return self.items[int(path.split("/")[1])]
            if path.startswith("pulls/"):
                return self.items[int(path.split("/")[1])]
        elif method == "POST":
            parts = path.split("/")
            num = int(parts[1])
            if parts[2] == "comments":
                return self.comment(num, fields["body"], actor="github-actions[bot]", association="NONE")
            if parts[2] == "labels":
                for lbl in fields["labels"]:
                    if all(existing["name"] != lbl for existing in self.items[num]["labels"]):
                        self.items[num]["labels"].append({"name": lbl})
                return self.items[num]["labels"]
        elif method == "DELETE":
            parts = path.split("/")
            num = int(parts[1])
            lbl = parts[3]
            self.items[num]["labels"] = [x for x in self.items[num]["labels"] if x["name"] != lbl]
            return None
        raise AssertionError(f"Unexpected API call: {method} {path}")

    def pages(self, repo: str, path: str):
        if path.startswith("issues/comments?"):
            return [c for comments in self.comments.values() for c in comments]
        if path.startswith("issues?"):
            if "roadmap" in path:
                return [self.items[1]]
            if "in-progress" in path:
                return [
                    it for it in self.items.values()
                    if "pull_request" not in it and any(l["name"] == "in-progress" for l in it["labels"])
                ]
            if "stage-gate" in path:
                return [it for it in self.items.values() if it["state"] == "open" and
                        "stage-gate" in cfg_mod.label_names(it)]
            return list(self.items.values())
        if path == "pulls?state=open":
            return self.open_prs
        if path.endswith("/comments"):
            return self.comments.get(int(path.split("/")[1]), [])
        if path.endswith("/files"):
            return self.pr_files.get(int(path.split("/")[1]), [])
        return []


class ClaimLeaseTests(unittest.TestCase):
    def _run(self, gh: FakeGitHub, num: int, body: str, actor: str = "owner", assoc: str = "OWNER") -> None:
        with patch.object(cfg_mod, "api", side_effect=gh.api), \
             patch.object(cfg_mod, "pages", side_effect=gh.pages), \
             patch.object(cfg_mod, "utc_now", side_effect=lambda: gh.now):
            rc = claim_command.handle_event(REPO, num, actor, assoc, body, sync_after=False)
            self.assertEqual(rc, 0)

    def _sweep(self, gh: FakeGitHub, api=None) -> None:
        with patch.object(cfg_mod, "api", side_effect=api or gh.api), \
             patch.object(cfg_mod, "pages", side_effect=gh.pages), \
             patch.object(cfg_mod, "utc_now", side_effect=lambda: gh.now), \
             patch.object(claim_command.roadmap_sync, "sync_roadmap"):
            self.assertEqual(claim_command.sweep_commands(REPO), 0)

    def test_sweep_recovers_label_write_before_receipt_and_deduplicates(self) -> None:
        gh = FakeGitHub()
        first = gh.comment(10, "🤖 Agent: /claim sess-aaaa")
        second = gh.comment(11, "🤖 Agent: /claim sess-bbbb")

        def fail_final_reply(repo, path, *, method="GET", fields=None):
            if method == "POST" and "agent-command-receipt" in fields.get("body", ""):
                raise RuntimeError("interrupted after label write")
            return gh.api(repo, path, method=method, fields=fields)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self._sweep(gh, fail_final_reply)
        self.assertIn("in-progress", cfg_mod.label_names(gh.items[10]))
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[11]))
        self._sweep(gh)
        self.assertIn(f"agent-command-receipt:{first['id']}", gh.comments[10][-1]["body"])
        self.assertIn("Claim granted", gh.comments[10][-1]["body"])
        self.assertIn(f"agent-command-receipt:{second['id']}", gh.comments[11][-1]["body"])
        self.assertIn("Touch Scope overlaps", gh.comments[11][-1]["body"])
        count = sum(map(len, gh.comments.values()))
        self._sweep(gh)
        self.assertEqual(sum(map(len, gh.comments.values())), count)

    def test_deleted_pending_command_does_not_leave_provisional_label(self) -> None:
        gh = FakeGitHub()
        command = gh.comment(10, "🤖 Agent: /claim sess-aaaa")

        def fail_final_reply(repo, path, *, method="GET", fields=None):
            if method == "POST" and "agent-command-receipt" in fields.get("body", ""):
                raise RuntimeError("interrupted")
            return gh.api(repo, path, method=method, fields=fields)

        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self._sweep(gh, fail_final_reply)
        gh.comments[10].remove(command)
        self._sweep(gh)
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[10]))
        self.assertIn("Pending command cancelled", gh.comments[10][-1]["body"])
        self.assertIn(f"agent-command-receipt:{command['id']}", gh.comments[10][-1]["body"])

    def test_stage_scope_permission_and_review_eligibility_fail_closed(self) -> None:
        for mutation in (
            lambda gh: gh.items[1].update(body="missing gate"),
            lambda gh: gh.items[10].update(milestone={"number": 2}),
            lambda gh: gh.items[10].update(labels=[{"name": "ready"}]),
            lambda gh: gh.items[10].update(body="missing scope"),
            lambda gh: gh.items[10]["labels"].append({"name": "in-progress"}),
        ):
            gh = FakeGitHub()
            mutation(gh)
            self._run(gh, 10, "🤖 Agent: /claim sess-aaaa")
            self.assertIn("Claim denied", gh.comments[10][-1]["body"])
        gh = FakeGitHub()
        command = gh.comment(10, "🤖 Agent: /claim sess-aaaa")
        gh.permissions["owner"] = "read"
        self._sweep(gh)
        self.assertIn(f"agent-command-receipt:{command['id']}", gh.comments[10][-1]["body"])
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[10]))
        gh.permissions["owner"] = "admin"
        self._sweep(gh)
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[10]))
        self._run(gh, 20, "🤖 Agent: /claim-review impl-1111")
        self.assertIn("independent", gh.comments[20][-1]["body"])
        self._run(gh, 20, "🤖 Agent: /claim-review rev-1111")
        self.assertIn("agent-claim-head:" + "a" * 40, gh.comments[20][-1]["body"])
        gh.items[20]["head"]["sha"] = "b" * 40
        self._run(gh, 20, "🤖 Agent: /claim-review rev-1111")
        self.assertIn("head changed", gh.comments[20][-1]["body"])

    def test_grant_reject_active_and_lazy_takeover_after_expiry(self) -> None:
        gh = FakeGitHub()
        # 1. Agent A claims issue #10 (2h lease)
        self._run(gh, 10, "🤖 Agent: /claim sess-aaaa")
        self.assertIn("Claim granted for `sess-aaaa`", gh.comments[10][-1]["body"])
        self.assertIn("in-progress", cfg_mod.label_names(gh.items[10]))

        # 2. Agent B denied while lease is active (30 min later)
        gh.now += timedelta(minutes=30)
        self._run(gh, 10, "🤖 Agent: /claim sess-bbbb")
        self.assertIn("Claim denied for `sess-bbbb`", gh.comments[10][-1]["body"])

        # 3. Agent A renews lease (extends another 2h from 10:30 -> 12:30)
        self._run(gh, 10, "🤖 Agent: /claim sess-aaaa")
        self.assertIn("Renewed `implement` lease for `sess-aaaa`", gh.comments[10][-1]["body"])

        # 4. Agent A dies; 2h1m later (12:31), Agent B automatically takes over expired lease!
        gh.now += timedelta(minutes=121)
        self._run(gh, 10, "🤖 Agent: /claim sess-bbbb")
        self.assertIn("Claim granted for `sess-bbbb`", gh.comments[10][-1]["body"])
        self.assertIn("auto-expired stale lease `sess-aaaa`", gh.comments[10][-1]["body"])

    def test_touch_scope_conflict_blocks_parallel_overlap_but_ignores_expired(self) -> None:
        gh = FakeGitHub()
        self._run(gh, 10, "🤖 Agent: /claim sess-aaaa")
        # Issue #11 overlaps #10's Touch Scope
        self._run(gh, 11, "🤖 Agent: /claim sess-bbbb")
        self.assertIn("Touch Scope overlaps active issue #10", gh.comments[11][-1]["body"])

        # Once #10's lease expires with no open PR, #11 is unblocked
        gh.now += timedelta(minutes=125)
        self._run(gh, 11, "🤖 Agent: /claim sess-bbbb")
        self.assertIn("Claim granted for `sess-bbbb`", gh.comments[11][-1]["body"])

    def test_unclaim_and_force_unclaim_and_linked_pr_guard(self) -> None:
        gh = FakeGitHub()
        self._run(gh, 20, "🤖 Agent: /claim-review rev-1111")
        self.assertIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        # Wrong token cannot unclaim
        self._run(gh, 20, "🤖 Agent: /unclaim wrong-tok")
        self.assertIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        # Matching token releases
        self._run(gh, 20, "🤖 Agent: /unclaim rev-1111")
        self.assertNotIn("review-in-progress", cfg_mod.label_names(gh.items[20]))

        # Owner force-unclaim clears active claim
        self._run(gh, 10, "🤖 Agent: /claim sess-aaaa")
        self._run(gh, 10, "🤖 Agent: /force-unclaim")
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[10]))

        # Linked open PR blocks re-claiming issue #10
        gh.open_prs.append(gh.items[20])
        self._run(gh, 10, "🤖 Agent: /claim sess-cccc")
        self.assertIn("linked open PR #20 already exists", gh.comments[10][-1]["body"])

    def test_open_dependency_blocks_claim_until_closed(self) -> None:
        gh = FakeGitHub()
        gh.items[12] = {
            "number": 12,
            "state": "open",
            "title": "Dependent issue",
            "body": "Touch Scope: `crates/zen2top-platform/src/other.rs`\nDepends On: #10",
            "milestone": {"number": 1},
            "labels": [{"name": "ready"}, {"name": "scope:approved"}],
        }
        gh.comments[12] = []
        self._run(gh, 12, "🤖 Agent: /claim sess-dep1")
        self.assertIn("dependency #10", gh.comments[12][-1]["body"])
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[12]))

        gh.items[10]["state"] = "closed"
        gh.items[10]["state_reason"] = "completed"
        self._run(gh, 12, "🤖 Agent: /claim sess-dep1")
        self.assertIn("Claim granted for `sess-dep1`", gh.comments[12][-1]["body"])

    def test_matching_release_after_merge_preserves_closed_claim_guard(self) -> None:
        gh = FakeGitHub()
        self._run(gh, 20, "🤖 Agent: /claim-review rev-1111")
        gh.items[20]["state"] = "closed"
        self._run(gh, 20, "🤖 Agent: /unclaim rev-1111", actor="other", assoc="COLLABORATOR")
        self.assertIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        self._run(gh, 20, "🤖 Agent: /unclaim wrong-tok")
        self.assertIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        self._run(gh, 20, "🤖 Agent: /unclaim rev-1111")
        self.assertNotIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        self.assertIn("Released `review` claim", gh.comments[20][-1]["body"])
        self._run(gh, 20, "🤖 Agent: /claim-review rev-2222")
        self.assertNotIn("review-in-progress", cfg_mod.label_names(gh.items[20]))
        self.assertIn("is closed", gh.comments[20][-1]["body"])


if __name__ == "__main__":
    unittest.main()
