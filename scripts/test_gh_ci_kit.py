#!/usr/bin/env python3
"""Unit tests for the portable Governance Kit (roadmap_sync, auto_merge, issue_lint, stage_advance)."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.gh_ci import auto_merge, config as cfg_mod, issue_lint, roadmap_sync, stage_advance  # noqa: E402

REPO = "owner/repo"
HEAD = "a" * 40
NEW_HEAD = "b" * 40
OWNER_ID = 113083306


class AutoMergeTests(unittest.TestCase):
    def _base_pr(self, **overrides):
        pr = {
            "number": 42,
            "state": "open",
            "draft": False,
            "title": "feature(platform): add Win32 topology",
            "body": "## Summary\nCloses #10\nSession: impl-1111\nGoal: G-07\n",
            "labels": [{"name": "agent-verified"}],
            "head": {"sha": HEAD, "ref": "feat/issue-10-topology"},
            "base": {"ref": "main"},
            "mergeable": True,
            "mergeable_state": "clean",
        }
        pr.update(overrides)
        return pr

    def _grant(self, role="review", head=HEAD, session="verif-2222",
               actor="owner", minute=0):
        created = f"2026-12-02T12:{minute:02d}:00Z"
        expires = "2026-12-02T13:00:00Z"
        return {
            "user": {"login": "github-actions[bot]", "id": 41898282},
            "created_at": created, "updated_at": created,
            "body": (
                f"🤖 Agent: ClaimBot | Claim granted for `{session}` ({role}) to @{actor} until `{expires}`.\n\n"
                f"<!-- agent-claim:role={role} token={session} actor={actor} expires={expires} -->\n"
                f"<!-- agent-claim-head:{head} -->\n"
                "<!-- agent-command-receipt:100 -->"
            ),
        }

    def _pass_comment(self, head: str = HEAD, session: str = "verif-2222", minute=1):
        created = f"2026-12-02T12:{minute:02d}:00Z"
        return {
            "user": {"login": "owner", "id": OWNER_ID},
            "author_association": "OWNER",
            "created_at": created, "updated_at": created,
            "body": (
                "🤖 Agent: Peer Verifier | Gemini via CLI: looks good.\n"
                "Verification: PASS\n"
                f"Head: {head}\n"
                f"Session: {session}\n"
            ),
        }

    def _review_comments(self, head=HEAD, session="verif-2222"):
        return [self._grant(head=head, session=session), self._pass_comment(head, session)]

    def _check(self, name, **overrides):
        return {
            "id": 1 if name == "verify" else 2, "name": name,
            "status": "completed", "conclusion": "success", "head_sha": HEAD,
            "app": {"id": 15368, "slug": "github-actions"}, **overrides,
        }

    def test_self_verification_is_rejected(self) -> None:
        ok, msg = auto_merge.check_independent_pass(
            "Session: same-uuid", self._review_comments(session="same-uuid"), HEAD
        )
        self.assertFalse(ok)
        self.assertIn("self-verification rejected", msg)

    def test_sync_marker_cannot_carry_verification_to_new_head(self) -> None:
        comments = self._review_comments() + [
            {
                "user": {"login": "github-actions[bot]"},
                "body": f"Updated.\n<!-- auto-merge-sync:verified_head={HEAD} updated_head={NEW_HEAD} -->",
            },
        ]
        ok, _ = auto_merge.check_independent_pass("Session: impl-1111", comments, NEW_HEAD)
        self.assertFalse(ok)
        self.assertTrue(auto_merge.check_independent_pass(
            "Session: impl-1111", comments + [
                self._grant(head=NEW_HEAD, minute=2), self._pass_comment(head=NEW_HEAD, minute=3)
            ], NEW_HEAD
        )[0])

    def test_verdict_requires_matching_trusted_review_grant(self):
        grant, verdict = self._review_comments()
        for comments in (
            [verdict],
            [dict(grant, user={"login": "github-actions[bot]", "id": 99}), verdict],
            [self._grant(role="fix"), verdict],
            [self._grant(actor="someone-else"), verdict],
            [self._grant(session="wrong-uuid"), verdict],
            [self._grant(head=NEW_HEAD), verdict],
            [dict(grant, body=grant["body"].split("<!-- agent-command-receipt:")[0]), verdict],
            [grant, dict(verdict, author_association="NONE")],
            [grant, dict(verdict, user={"login": "owner", "id": 999})],
            [grant, dict(verdict, updated_at="2026-12-02T12:02:00Z")],
            [grant, dict(verdict, created_at="2026-12-02T13:00:00Z",
                         updated_at="2026-12-02T13:00:00Z")],
            [verdict, grant],
        ):
            with self.subTest(comments=comments):
                self.assertFalse(auto_merge.check_independent_pass("Session: impl-1111", comments, HEAD)[0])

    def test_release_and_takeover_invalidate_only_future_verdicts(self):
        grant, verdict = self._review_comments()
        release = {
            "user": {"login": "github-actions[bot]", "id": 41898282},
            "body": "🤖 Agent: ClaimBot | Released `review` claim for `verif-2222`.\n\n<!-- agent-command-receipt:101 -->",
        }
        self.assertTrue(auto_merge.check_independent_pass("Session: impl-1111", [grant, verdict, release], HEAD)[0])
        self.assertFalse(auto_merge.check_independent_pass("Session: impl-1111", [grant, release, verdict], HEAD)[0])
        self.assertFalse(auto_merge.check_independent_pass(
            "Session: impl-1111", [grant, self._grant(session="new-review"), verdict], HEAD
        )[0])

    def test_untrusted_comments_cannot_invalidate_or_supply_verification(self):
        comments = self._review_comments()
        foreign = dict(self._pass_comment(), author_association="NONE")
        foreign["body"] = foreign["body"].replace("PASS", "CHANGES_REQUESTED") + "\nFix session: verif-2222"
        comments.append(foreign)
        self.assertTrue(auto_merge.check_independent_pass("Session: impl-1111", comments, HEAD)[0])
        ok, _, selected = auto_merge.verification_evidence("Session: impl-1111", comments, HEAD)
        self.assertTrue(ok)
        self.assertEqual(selected, comments[1])

    def test_fix_grant_reserves_session_and_invalidates_earlier_pass(self):
        comments = self._review_comments()
        comments.append(self._grant(role="fix", session="fix-3333", minute=2))
        fix = self._pass_comment(NEW_HEAD, "fix-3333", minute=3)
        fix["body"] = f"Fix session: fix-3333\nHead: {NEW_HEAD}"
        comments.append(fix)
        self.assertFalse(auto_merge.check_independent_pass("Session: impl-1111", comments, HEAD)[0])
        comments.extend([self._grant(head=NEW_HEAD, session="fix-3333", minute=4),
                         self._pass_comment(NEW_HEAD, "fix-3333", minute=5)])
        self.assertIn("self-verification rejected", auto_merge.check_independent_pass(
            "Session: impl-1111", comments, NEW_HEAD
        )[1])
        comments.extend([self._grant(head=NEW_HEAD, session="fresh-review", minute=6),
                         self._pass_comment(NEW_HEAD, "fresh-review", minute=7)])
        self.assertTrue(auto_merge.check_independent_pass("Session: impl-1111", comments, NEW_HEAD)[0])

    def test_codeowners_paths_all_protected_and_renames_pause(self):
        cfg = cfg_mod.load_config()
        for line in (ROOT / ".github" / "CODEOWNERS").read_text(encoding="utf-8").splitlines():
            if line and not line.startswith("#"):
                path = line.split()[0].lstrip("/")
                if path.endswith("/"):
                    path += "example"
                self.assertTrue(cfg_mod.is_protected_path(path, cfg["protected_paths"]), path)
        with patch.object(cfg_mod, "api", return_value=self._base_pr()), \
             patch.object(cfg_mod, "pages", return_value=[{"filename": "other.toml", "previous_filename": "Cargo.toml"}]):
            self.assertEqual(auto_merge.process_pr(REPO, 42, cfg, dry_run=True), "paused:protected(Cargo.toml)")

    def test_check_runs_require_trusted_producer_and_current_head(self):
        for invalid in (
            self._check("verify", app={"id": 999, "slug": "github-actions"}),
            self._check("verify", app={"id": 15368, "slug": "other"}),
            self._check("verify", head_sha=NEW_HEAD),
        ):
            with patch.object(cfg_mod, "api", return_value={"check_runs": [invalid, self._check("pr-check")]}):
                self.assertFalse(auto_merge.required_checks_green(REPO, HEAD, ["verify", "pr-check"])[0])

    def test_non_main_pr_never_enters_merge_gates(self):
        with patch.object(cfg_mod, "api", return_value=self._base_pr(base={"ref": "release"})), \
             patch.object(cfg_mod, "pages") as pages:
            self.assertEqual(auto_merge.process_pr(REPO, 42, cfg_mod.load_config()), "skip:non-main-base")
            pages.assert_not_called()

    def test_protected_path_pauses_with_needs_human(self) -> None:
        pr = self._base_pr()
        calls = []

        def fake_api(repo, path, *, method="GET", fields=None):
            calls.append((method, path, fields))
            if path == "pulls/42":
                return pr
            return {}

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", return_value=[{"filename": ".github/workflows/ci.yml"}]), \
             patch.object(auto_merge.roadmap_sync, "sync_roadmap") as sync:
            outcome = auto_merge.process_pr(REPO, 42, cfg_mod.load_config())
        self.assertTrue(outcome.startswith("paused:protected"))
        self.assertTrue(any(m == "POST" and p == "issues/42/labels" and fields == {"labels": ["needs-human"]} for m, p, fields in calls))
        sync.assert_called_once()

    def test_behind_main_requeues_without_bot_push_or_waiting_for_ci(self) -> None:
        pr = self._base_pr(mergeable_state="behind")
        calls = []

        def fake_api(repo, path, *, method="GET", fields=None):
            calls.append((method, path, fields))
            if method == "GET" and path == "pulls/42":
                return pr
            if path.startswith("compare/"):
                return {"behind_by": 2}
            if method == "POST" and path in {"issues/42/comments", "issues/42/labels"}:
                return {}
            if method == "DELETE" and path == "issues/42/labels/agent-verified":
                return {}
            raise AssertionError((method, path))

        def fake_pages(repo, path):
            if path == "pulls/42/files":
                return [{"filename": "crates/zen2top-platform/src/win32/topology.rs"}]
            if path == "issues/42/comments":
                return self._review_comments()
            return []

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(auto_merge.roadmap_sync, "sync_roadmap") as sync:
            outcome = auto_merge.process_pr(REPO, 42, cfg_mod.load_config())
        self.assertEqual(outcome, "requeued:behind-main")
        writes = [call for call in calls if call[0] != "GET"]
        self.assertIn("pr-ready", writes[0][2]["body"])
        self.assertEqual(writes[1:], [
            ("POST", "issues/42/labels", {"labels": ["changes-requested"]}),
            ("DELETE", "issues/42/labels/agent-verified", None),
        ])
        sync.assert_called_once()

    def test_stale_head_requeues_and_dry_run_does_not_mutate(self) -> None:
        pr = self._base_pr(head={"sha": NEW_HEAD})
        calls = []

        def fake_api(repo, path, *, method="GET", fields=None):
            calls.append((method, path, fields))
            if method == "GET" and path == "pulls/42":
                return pr
            if method in {"POST", "DELETE"}:
                return {}
            raise AssertionError((method, path))

        def fake_pages(repo, path):
            if path == "pulls/42/files":
                return [{"filename": "crates/zen2top-platform/src/win32/topology.rs"}]
            return self._review_comments()

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(auto_merge.roadmap_sync, "sync_roadmap") as sync:
            cfg = cfg_mod.load_config()
            self.assertTrue(auto_merge.process_pr(REPO, 42, cfg, dry_run=True).startswith("requeued:verification"))
            self.assertTrue(all(call[0] == "GET" for call in calls))
            sync.assert_not_called()
            self.assertTrue(auto_merge.process_pr(REPO, 42, cfg).startswith("requeued:verification"))
        self.assertIn(("POST", "issues/42/labels", {"labels": ["changes-requested"]}), calls)
        self.assertIn(("DELETE", "issues/42/labels/agent-verified", None), calls)
        sync.assert_called_once()

    def test_missing_or_failed_ci_requeues_only_when_no_required_workflow_is_pending(self) -> None:
        pr = self._base_pr()
        for check_runs, workflow_runs, expected in (
            ([], [], "requeued:ci"),
            ([], [{"id": 2, "name": "checks", "status": "in_progress"}], "wait:ci"),
            ([self._check("verify", status="queued", conclusion=None)], [], "wait:ci"),
            ([self._check("verify", conclusion="failure")],
             [{"id": 3, "name": "checks", "status": "completed"},
              {"id": 2, "name": "checks", "status": "in_progress"}], "requeued:ci"),
        ):
            with self.subTest(expected=expected, check_runs=check_runs, workflow_runs=workflow_runs):
                def fake_api(repo, path, *, method="GET", fields=None):
                    if path == "pulls/42":
                        return pr
                    if path.startswith("compare/"):
                        return {"behind_by": 0}
                    if path.startswith("commits/"):
                        return {"check_runs": check_runs}
                    if path.startswith("actions/runs?"):
                        return {"workflow_runs": workflow_runs}
                    raise AssertionError((method, path))

                def fake_pages(repo, path):
                    if path == "pulls/42/files":
                        return [{"filename": "crates/zen2top-platform/src/win32/topology.rs"}]
                    return self._review_comments()

                with patch.object(cfg_mod, "api", side_effect=fake_api), \
                     patch.object(cfg_mod, "pages", side_effect=fake_pages), \
                     patch.object(auto_merge, "requeue_for_fix") as requeue:
                    outcome = auto_merge.process_pr(REPO, 42, cfg_mod.load_config())
                self.assertTrue(outcome.startswith(expected), outcome)
                self.assertEqual(requeue.call_count, int(expected == "requeued:ci"))

    def test_happy_path_merges_clean_verified_pr(self) -> None:
        pr = self._base_pr()
        merged_cmds = []

        closed_issues = []

        def fake_api(repo, path, *, method="GET", fields=None):
            if path == "pulls/42":
                return pr
            if path == "issues/10" and method == "GET":
                return {"number": 10, "state": "open"}
            if path == "issues/10" and method == "PATCH":
                closed_issues.append(fields)
                return {}
            if path.startswith("commits/"):
                return {"check_runs": [
                    self._check("verify"),
                    self._check("pr-check"),
                ]}
            if path.startswith("compare/"):
                return {"behind_by": 0}
            raise AssertionError((method, path))

        def fake_pages(repo, path):
            if path == "pulls/42/files":
                return [{"filename": "crates/zen2top-platform/src/win32/topology.rs"}]
            if path == "issues/42/comments":
                return self._review_comments()
            return []

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "gh", side_effect=lambda *a, **kw: merged_cmds.append(a) or ""), \
             patch.object(auto_merge.roadmap_sync, "sync_roadmap", return_value=0) as mock_sync:
            outcome = auto_merge.process_pr(REPO, 42, cfg_mod.load_config())
        self.assertEqual(outcome, "merged")
        self.assertEqual(merged_cmds[0], ("pr", "merge", "42", "-R", REPO, "--squash", "--delete-branch", "--match-head-commit", HEAD))
        self.assertEqual(closed_issues, [{"state": "closed", "state_reason": "completed"}])
        mock_sync.assert_called_once()
        _, kwargs = mock_sync.call_args
        self.assertEqual(kwargs.get("exclude_issues"), {10})
        self.assertEqual(kwargs.get("exclude_prs"), {42})

    def test_merge_excludes_already_closed_linked_issue_for_stale_list_sync(self) -> None:
        pr = self._base_pr(body="## Summary\nCloses: #10\nSession: impl-1111\n")

        def fake_api(repo, path, *, method="GET", fields=None):
            if path == "pulls/42":
                return pr
            if path == "issues/10" and method == "GET":
                return {"number": 10, "state": "closed"}
            if path.startswith("commits/"):
                return {"check_runs": [
                    self._check("verify"),
                    self._check("pr-check"),
                ]}
            if path.startswith("compare/"):
                return {"behind_by": 0}
            raise AssertionError((method, path))

        def fake_pages(repo, path):
            if path == "pulls/42/files":
                return [{"filename": "crates/zen2top-platform/src/win32/topology.rs"}]
            if path == "issues/42/comments":
                return self._review_comments()
            return []

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "gh", return_value=""), \
             patch.object(auto_merge.roadmap_sync, "sync_roadmap", return_value=0) as mock_sync:
            outcome = auto_merge.process_pr(REPO, 42, cfg_mod.load_config())
        self.assertEqual(outcome, "merged")
        mock_sync.assert_called_once()
        _, kwargs = mock_sync.call_args
        self.assertEqual(kwargs.get("exclude_issues"), {10})
        self.assertEqual(kwargs.get("exclude_prs"), {42})

    def test_targeted_merge_rechecks_remaining_queue_without_push_event(self) -> None:
        prs = [self._base_pr(number=42), self._base_pr(number=44), self._base_pr(number=43)]
        with patch.object(cfg_mod, "pages", return_value=prs), \
             patch.object(auto_merge, "process_pr", side_effect=["merged", "requeued:behind-main", "wait:ci"]) as process:
            auto_merge.run(REPO, 42, cfg=cfg_mod.load_config())
        self.assertEqual([call.args[1] for call in process.call_args_list], [42, 43, 44])

    def test_non_blocking_notes_collected_into_single_backlog_tracker(self) -> None:
        comments = [
            {
                "user": {"login": "owner"},
                "body": (
                    "Verification: PASS\n"
                    f"Head: {HEAD}\n"
                    "Session: verif-2222\n"
                    "- Non-blocking notes: Optional core-affinity pinning once #80 lands.\n"
                ),
            }
        ]
        notes = auto_merge.extract_non_blocking_notes(comments)
        self.assertEqual(notes, ["Optional core-affinity pinning once #80 lands."])

        # Empty/None notes are ignored
        self.assertEqual(
            auto_merge.extract_non_blocking_notes([{"body": "Verification: PASS\n- Non-blocking notes: None."}]),
            [],
        )
        # Common LLM Markdown variants (bold, singular, heading + bullets) are all captured
        self.assertEqual(
            auto_merge.extract_non_blocking_notes([{"body": "Verification: PASS\n**Non-blocking note:** Add jitter test later."}]),
            ["Add jitter test later."],
        )
        self.assertEqual(
            auto_merge.extract_non_blocking_notes([{"body": "Verification: PASS\n### Non-blocking notes\n- First polish\n- Second polish\n"}]),
            ["First polish", "Second polish"],
        )
        self.assertEqual(
            auto_merge.extract_non_blocking_notes([{"body": "Verification: PASS\n- Non-blocking notes: Only this.\n- Checked: do not capture sibling.\n"}]),
            ["Only this."],
        )

        tracker = {
            "number": 102,
            "body": "# Backlog\n\n## Verifier Non-Blocking Notes\n",
        }
        patches = []

        def fake_api(repo, path, *, method="GET", fields=None):
            if method == "PATCH" and path == "issues/102":
                patches.append(fields["body"])
                tracker["body"] = fields["body"]
                return {}
            raise AssertionError((method, path))

        with patch.object(cfg_mod, "pages", return_value=[tracker]), \
             patch.object(cfg_mod, "api", side_effect=fake_api):
            auto_merge.append_backlog_notes(REPO, 101, "Closes #86", notes, cfg_mod.load_config())
            # Second call for same PR is deduplicated
            auto_merge.append_backlog_notes(REPO, 101, "Closes #86", notes, cfg_mod.load_config())

        self.assertEqual(len(patches), 1)
        self.assertIn("- [ ] PR #101 (#86): Optional core-affinity pinning once #80 lands.", patches[0])


class IssueLintAndQuarantineTests(unittest.TestCase):
    def test_unapproved_issue_quarantined_to_backlog(self) -> None:
        issue = {
            "number": 99,
            "state": "open",
            "title": "nice-to-have edge case",
            "body": "Maybe add extra check",
            "labels": [{"name": "ready"}, {"name": "bug"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        actions = []

        def fake_api(repo, path, *, method="GET", fields=None):
            actions.append((method, path, fields))
            return issue if method == "GET" else {}

        with patch.object(cfg_mod, "api", side_effect=fake_api):
            res = issue_lint.lint_issue(REPO, 99, cfg_mod.load_config())
        self.assertEqual(res, "quarantined:backlog")
        self.assertTrue(any(m == "POST" and p == "issues/99/labels" and fields == {"labels": ["backlog"]} for m, p, fields in actions))
        self.assertTrue(any(m == "DELETE" and p == "issues/99/labels/ready" for m, p, _ in actions))
        self.assertTrue(any(m == "PATCH" and p == "issues/99" and fields == {"milestone": None} for m, p, fields in actions))

    def test_approved_issue_with_touch_scope_passes(self) -> None:
        issue = {
            "number": 100,
            "state": "open",
            "title": "feature(platform): topology",
            "body": "Touch Scope: `crates/zen2top-platform/src/win32/topology.rs`",
            "labels": [{"name": "ready"}, {"name": "scope:approved"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        with patch.object(cfg_mod, "api", return_value=issue):
            self.assertEqual(issue_lint.lint_issue(REPO, 100, cfg_mod.load_config()), "ok")


class RoadmapAndStageAdvanceTests(unittest.TestCase):
    def test_roadmap_preserves_human_notes_flags_expired_and_opens_stage_gate(self) -> None:
        now = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
        roadmap_issue = {
            "number": 80,
            "state": "open",
            "title": "Roadmap: v0.2-platform-win32-pmu",
            "body": "Human note kept intact.",
            "labels": [{"name": "roadmap"}, {"name": "stage:active"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        created_issues = []
        patched_bodies = []

        def fake_api(repo, path, *, method="GET", fields=None):
            if method == "POST" and path == "issues":
                created_issues.append(fields)
                return {"number": 95}
            if method == "PATCH" and path == "issues/80":
                patched_bodies.append(fields["body"])
                return {}
            raise AssertionError((method, path))

        def fake_pages(repo, path):
            if "roadmap" in path:
                return [roadmap_issue]
            if path == "issues?state=open&milestone=2":
                return [roadmap_issue]  # 0 open work issues -> stage complete!
            if path == "pulls?state=open":
                return []
            if path == "milestones?state=open":
                return [
                    {"number": 2, "title": "v0.2-platform-win32-pmu"},
                    {"number": 3, "title": "v0.3-tui-live"},
                ]
            if path == "issues?state=open&milestone=3":
                return [{"number": 90, "title": "TUI shell", "labels": [{"name": "planned"}]}]
            return []

        with patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "utc_now", return_value=now):
            self.assertEqual(roadmap_sync.sync_roadmap(REPO, cfg_mod.load_config()), 0)

        self.assertEqual(len(created_issues), 1)
        self.assertEqual(created_issues[0]["title"], "[Stage Review] v0.2-platform-win32-pmu")
        self.assertIn("stage_advance --from v0.2-platform-win32-pmu --to v0.3-tui-live", created_issues[0]["body"])
        self.assertIn("Human note kept intact.", patched_bodies[0])
        self.assertIn("**Stage Gate:** `awaiting-human-review`", patched_bodies[0])
        self.assertIn("| `v0.3-tui-live` | 1 planned |", patched_bodies[0])

    def test_stage_advance_promotes_planned_to_ready(self) -> None:
        calls = []

        def fake_pages(repo, path):
            if path == "milestones?state=all":
                return [
                    {"number": 2, "title": "v0.2-platform-win32-pmu", "state": "open"},
                    {"number": 3, "title": "v0.3-tui-live", "state": "open"},
                ]
            if path == "issues?state=open&milestone=2":
                return [
                    {"number": 80, "title": "Roadmap: v0.2", "labels": [{"name": "roadmap"}, {"name": "stage:active"}]},
                    {"number": 95, "title": "[Stage Review] v0.2", "labels": [{"name": "stage-gate"}]},
                ]
            if path == "issues?state=open&milestone=3":
                return [
                    {"number": 90, "title": "TUI shell", "labels": [{"name": "planned"}, {"name": "scope:approved"}]},
                ]
            return []

        def fake_api(repo, path, *, method="GET", fields=None):
            calls.append((method, path, fields))
            return {"number": 99}

        with patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(roadmap_sync, "sync_roadmap", return_value=0):
            self.assertEqual(stage_advance.advance_stage(REPO, "v0.2-platform-win32-pmu", "v0.3-tui-live"), 0)

        self.assertTrue(any(m == "PATCH" and p == "milestones/2" and f == {"state": "closed"} for m, p, f in calls))
        self.assertTrue(any(m == "PATCH" and p == "issues/95" and f == {"state": "closed"} for m, p, f in calls))
        self.assertTrue(any(m == "DELETE" and p == "issues/90/labels/planned" for m, p, _ in calls))
        self.assertTrue(any(m == "POST" and p == "issues/90/labels" and f == {"labels": ["ready"]} for m, p, f in calls))
        # Pinned Roadmap #80 is repurposed in-place instead of closed & recreated
        self.assertTrue(any(m == "PATCH" and p == "issues/80" and f == {"title": "Roadmap: v0.3-tui-live", "milestone": 3} for m, p, f in calls))
        self.assertFalse(any(m == "PATCH" and p == "issues/80" and f == {"state": "closed"} for m, p, f in calls))

    def test_roadmap_marks_blocked_dependencies_and_lists_claimable_summary(self) -> None:
        now = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
        roadmap_issue = {
            "number": 100,
            "state": "open",
            "title": "Roadmap: v0.2-platform-win32-pmu",
            "body": "",
            "labels": [{"name": "roadmap"}, {"name": "stage:active"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        issue_84 = {
            "number": 84,
            "state": "open",
            "title": "Win32 modules",
            "body": "Touch Scope: `crates/zen2top-platform/src/win32/modules.rs`\nDepends On: #80",
            "labels": [{"name": "ready"}],
        }
        issue_87 = {
            "number": 87,
            "state": "open",
            "title": "Live allocator",
            "body": "Touch Scope: `crates/zen2top-platform/src/allocator/tier0.rs`\nDepends On: #80, #84",
            "labels": [{"name": "ready"}],
        }
        patched = []

        def fake_pages(repo, path):
            if "roadmap" in path:
                return [roadmap_issue]
            if path == "issues?state=open&milestone=2":
                return [roadmap_issue, issue_84, issue_87]
            return []

        def fake_api(repo, path, *, method="GET", fields=None):
            if method == "PATCH" and path == "issues/100":
                patched.append(fields["body"])
                return {}
            raise AssertionError((method, path))

        with patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "utc_now", return_value=now):
            self.assertEqual(roadmap_sync.sync_roadmap(REPO, cfg_mod.load_config()), 0)

        body = patched[0]
        self.assertIn("**Claimable Right Now:** 1 implement (#84)", body)
        self.assertIn("| #84 | Win32 modules | `crates/zen2top-platform/src/win32/modules.rs` | unclaimed |", body)
        self.assertIn("| #87 | Live allocator | `crates/zen2top-platform/src/allocator/tier0.rs` | blocked by #84 |", body)

    def test_roadmap_excludes_just_closed_issues_and_merged_prs_despite_stale_list_api(self) -> None:
        now = datetime(2026, 12, 1, 11, 53, 0, tzinfo=timezone.utc)
        roadmap_issue = {
            "number": 100,
            "state": "open",
            "title": "Roadmap: v0.2-platform-win32-pmu",
            "body": "",
            "labels": [{"name": "roadmap"}, {"name": "stage:active"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        stale_issue_85 = {
            "number": 85,
            "state": "open",
            "title": "Live AMDuProfPcm PMU worker",
            "body": "Touch Scope: `crates/zen2top-platform/src/pmu/uprof.rs`",
            "labels": [{"name": "ready"}],
        }
        issue_87 = {
            "number": 87,
            "state": "open",
            "title": "Live allocator",
            "body": "Touch Scope: `crates/zen2top-platform/src/allocator/tier0.rs`",
            "labels": [{"name": "ready"}],
        }
        issue_88 = {
            "number": 88,
            "state": "open",
            "title": "CLI wiring",
            "body": "Touch Scope: `crates/zen2top-cli/src/main.rs`\nDepends On: #85, #87",
            "labels": [{"name": "ready"}],
        }
        stale_pr_108 = {
            "number": 108,
            "draft": False,
            "title": "feat(platform): live AMD uProf PMU backend",
            "body": "Closes #85\nSession: impl-1111",
            "head": {"ref": "feat/issue-85-uprof"},
            "labels": [{"name": "needs-review"}],
            "milestone": {"number": 2, "title": "v0.2-platform-win32-pmu"},
        }
        patched = []

        def fake_pages(repo, path):
            if "roadmap" in path:
                return [roadmap_issue]
            if path == "issues?state=open&milestone=2":
                return [roadmap_issue, stale_issue_85, issue_87, issue_88]
            if path == "pulls?state=open":
                return [stale_pr_108]
            return []

        def fake_api(repo, path, *, method="GET", fields=None):
            if method == "PATCH" and path == "issues/100":
                patched.append(fields["body"])
                return {}
            raise AssertionError((method, path))

        with patch.object(cfg_mod, "pages", side_effect=fake_pages), \
             patch.object(cfg_mod, "api", side_effect=fake_api), \
             patch.object(cfg_mod, "utc_now", return_value=now):
            self.assertEqual(
                roadmap_sync.sync_roadmap(
                    REPO,
                    cfg_mod.load_config(),
                    exclude_issues={85},
                    exclude_prs={108},
                ),
                0,
            )

        body = patched[0]
        self.assertNotIn("#85", body)
        self.assertNotIn("#108", body)
        self.assertIn("**Claimable Right Now:** 1 implement (#87)", body)
        self.assertIn("| #88 | CLI wiring | `crates/zen2top-cli/src/main.rs` | blocked by #87 |", body)


if __name__ == "__main__":
    unittest.main()
