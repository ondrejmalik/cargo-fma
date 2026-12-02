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
                "labels": [{"name": "roadmap"}, {"name": "stage:active"}],
            },
            10: {
                "number": 10,
                "state": "open",
                "title": "Win32 topology",
                "body": "Touch Scope: `crates/zen2top-platform/src/win32/topology.rs`",
                "labels": [{"name": "ready"}, {"name": "scope:approved"}],
            },
            11: {
                "number": 11,
                "state": "open",
                "title": "Overlapping Win32 topology",
                "body": "Touch Scope: `crates/zen2top-platform/src/win32/`",
                "labels": [{"name": "ready"}, {"name": "scope:approved"}],
            },
            20: {
                "number": 20,
                "state": "open",
                "title": "PR for #10",
                "body": "Closes #10",
                "pull_request": {},
                "draft": False,
                "labels": [{"name": "needs-review"}],
            },
        }
        self.comments: dict[int, list[dict]] = {1: [], 10: [], 11: [], 20: []}
        self.open_prs: list[dict] = []
        self.pr_files: dict[int, list[dict]] = {}

    def api(self, repo: str, path: str, *, method: str = "GET", fields=None):
        if method == "GET":
            if path.startswith("issues/"):
                return self.items[int(path.split("/")[1])]
            if path.startswith("pulls/"):
                return self.items[int(path.split("/")[1])]
        elif method == "POST":
            parts = path.split("/")
            num = int(parts[1])
            if parts[2] == "comments":
                self.comments.setdefault(num, []).append(
                    {"id": len(self.comments[num]) + 1, "user": {"login": "github-actions[bot]"}, "body": fields["body"]}
                )
                return self.comments[num][-1]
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
        if path.startswith("issues?"):
            if "roadmap" in path:
                return [self.items[1]]
            if "in-progress" in path:
                return [
                    it for it in self.items.values()
                    if "pull_request" not in it and any(l["name"] == "in-progress" for l in it["labels"])
                ]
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
            "labels": [{"name": "ready"}, {"name": "scope:approved"}],
        }
        gh.comments[12] = []
        self._run(gh, 12, "🤖 Agent: /claim sess-dep1")
        self.assertIn("blocked by open dependency #10", gh.comments[12][-1]["body"])
        self.assertNotIn("in-progress", cfg_mod.label_names(gh.items[12]))

        gh.items[10]["state"] = "closed"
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
