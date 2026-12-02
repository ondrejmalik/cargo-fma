#!/usr/bin/env python3
"""Event-driven private-repo auto-merge queue with session & evergreen-main gates."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
import re
import sys
from typing import Any
from urllib.parse import quote

if __package__:
    from . import config as cfg_mod
    from . import roadmap_sync
else:
    sys.path.insert(0, os.path.dirname(__file__))
    import config as cfg_mod  # type: ignore
    import roadmap_sync  # type: ignore

IMPL_SESSION_RE = re.compile(r"(?im)^(?:Implementation\s+)?Session:\s*`?([A-Za-z0-9_.:-]{4,80})`?")
FIX_SESSION_RE = re.compile(r"(?im)^Fix\s+session:\s*`?([A-Za-z0-9_.:-]{4,80})`?")
VERIFY_VERDICT_RE = re.compile(r"(?im)^Verification:\s*(PASS|CHANGES_REQUESTED)\s*$")
VERIFY_HEAD_RE = re.compile(r"(?im)^Head:\s*`?([0-9a-f]{40})`?\s*$")
VERIFY_SESSION_RE = re.compile(r"(?im)^Session:\s*`?([A-Za-z0-9_.:-]{4,80})`?\s*$")
NON_BLOCKING_RE = re.compile(
    r"(?im)^\s*(?:#{1,6}\s+|[-*]\s+)?(?:\*\*|__)?Non-blocking\s+notes?(?:\*\*|__)?\s*:?(?:\*\*|__)?\s*(.*)$"
)
EMPTY_NOTE_RE = re.compile(r"^(?:none|n/?a|-|\*|\.\.\.)\.?$", re.IGNORECASE)
NOTES_HEADING = "## Verifier Non-Blocking Notes"
CLAIMBOT_ID = 41898282
GITHUB_ACTIONS_APP_ID = 15368
CLAIMBOT_PREFIX = "🤖 Agent: ClaimBot | "
CLAIM_HEAD_RE = re.compile(r"(?m)^<!-- agent-claim-head:([0-9a-f]{40}) -->$")
COMMAND_RECEIPT_RE = re.compile(r"(?m)^<!-- agent-command-receipt:([1-9][0-9]*) -->$")
RELEASE_RE = re.compile(r"^Released `(review|fix)` claim for `([^\x60]+)`\.")
TRUSTED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}


def extract_non_blocking_notes(comments: list[dict[str, Any]]) -> list[str]:
    """Extract non-empty Non-blocking notes from the latest Verification: PASS comment."""
    for comment in reversed(comments):
        body = comment.get("body") or ""
        verdict = VERIFY_VERDICT_RE.search(body)
        if not verdict:
            continue
        if verdict.group(1).upper() != "PASS":
            return []
        notes: list[str] = []
        lines = body.splitlines()
        for idx, line in enumerate(lines):
            m = NON_BLOCKING_RE.match(line)
            if not m:
                continue
            inline = m.group(1).strip().strip("*_").strip()
            has_inline = bool(inline and not EMPTY_NOTE_RE.match(inline))
            if has_inline:
                notes.append(inline)
            # If inline text was already on a bullet line, only grab indented sub-bullets;
            # under a heading or empty header line, grab top-level or indented bullets.
            bullet_re = r"^\s{2,}[-*]\s+\S" if (has_inline and re.match(r"^\s*[-*]\s+", line)) else r"^\s*[-*]\s+\S"
            for sub in lines[idx + 1:]:
                if re.match(bullet_re, sub):
                    text = sub.strip().lstrip("-* ").strip()
                    if text and not EMPTY_NOTE_RE.match(text):
                        notes.append(text)
                elif not sub.strip():
                    if notes:
                        break
                    continue
                else:
                    break
        return notes
    return []


def append_backlog_notes(
    repo: str,
    pr_num: int,
    pr_body: str,
    notes: list[str],
    cfg: dict[str, Any],
) -> None:
    if not notes:
        return
    tracker_labels = list(cfg.get("backlog_tracker_labels", ["backlog", "tracker", "not claimable"]))
    labels_q = quote(",".join(tracker_labels), safe=",")
    trackers = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&labels={labels_q}")
        if "pull_request" not in i
    ]
    if trackers:
        tracker = trackers[0]
        body = tracker.get("body") or ""
        tracker_num = int(tracker["number"])
    else:
        body = f"# Backlog: Deferred Polish & Verifier Notes\n\n{NOTES_HEADING}\n"
        created = cfg_mod.api(
            repo,
            "issues",
            method="POST",
            fields={
                "title": "Backlog: Deferred Polish & Verifier Notes",
                "body": body,
                "labels": tracker_labels,
            },
        )
        tracker_num = int(created["number"])

    if f"PR #{pr_num} " in body or f"PR #{pr_num}:" in body:
        return

    linked = [f"#{m.group(1)}" for m in cfg_mod.CLOSING_ISSUE_RE.finditer(pr_body or "")]
    ref = f"PR #{pr_num} ({', '.join(linked)})" if linked else f"PR #{pr_num}"
    entries = "\n".join(f"- [ ] {ref}: {note}" for note in notes)
    if NOTES_HEADING in body:
        new_body = body.rstrip() + "\n" + entries + "\n"
    else:
        new_body = body.rstrip() + f"\n\n{NOTES_HEADING}\n{entries}\n"
    cfg_mod.api(repo, f"issues/{tracker_num}", method="PATCH", fields={"body": new_body})


def trusted_reviewer_ids() -> set[int]:
    """The base-branch allowlist controls who can publish a verification."""
    path = cfg_mod.ROOT / ".github" / "trusted-reviewers.txt"
    ids: set[int] = set()
    if not path.is_file():
        return ids
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() == "paused":
            return set()
        key = line.split()[0]
        if not key.isascii() or not key.isdecimal():
            return set()
        ids.add(int(key))
    return ids


def immutable_comment_time(comment: dict[str, Any]) -> datetime | None:
    """Reject edited or undated evidence; it could postdate a released lease."""
    created = comment.get("created_at")
    if not created or created != comment.get("updated_at"):
        return None
    try:
        timestamp = cfg_mod.parse_iso(created)
        return timestamp if timestamp.utcoffset() is not None else None
    except (TypeError, ValueError, AttributeError):
        return None


def is_claimbot(comment: dict[str, Any]) -> bool:
    user = comment.get("user") or {}
    return user.get("login") == "github-actions[bot]" and user.get("id") == CLAIMBOT_ID


def claim_evidence(
    comments: list[dict[str, Any]],
    reviewer_ids: set[int],
) -> tuple[set[str], list[dict[str, Any]], int]:
    """Replay ClaimBot receipts in comment order and accept evidence only in its lease.

    A later release or expiration does not invalidate evidence posted during a
    live lease. A new fix grant does invalidate earlier review evidence.
    """
    active: dict[str, Any] | None = None
    fix_sessions: set[str] = set()
    verdicts: list[dict[str, Any]] = []
    latest_fix = -1
    for index, comment in enumerate(comments):
        body = comment.get("body") or ""
        timestamp = immutable_comment_time(comment)
        if is_claimbot(comment) and body.startswith(CLAIMBOT_PREFIX):
            message = body[len(CLAIMBOT_PREFIX):]
            if not COMMAND_RECEIPT_RE.search(body):
                continue
            release = RELEASE_RE.match(message)
            if message.startswith("Owner force-unclaimed ("):
                active = None
                continue
            if release:
                if active and (active["role"], active["token"]) == release.groups():
                    active = None
                continue
            if not message.startswith(("Claim granted for `", "Renewed `")):
                continue
            # A new claim supersedes prior evidence of an active reservation.
            active = None
            marker = cfg_mod.CLAIM_MARKER_RE.search(body)
            head = CLAIM_HEAD_RE.search(body)
            if not marker or not head or timestamp is None:
                continue
            role, token, actor, expires_raw = marker.groups()
            if role not in {"review", "fix"}:
                continue
            grant = f"Claim granted for `{token}` ({role}) to @{actor} until `{expires_raw}`"
            renewal = f"Renewed `{role}` lease for `{token}` until `{expires_raw}`."
            if not message.startswith((grant, renewal)):
                continue
            try:
                expires = cfg_mod.parse_iso(expires_raw)
                if expires.utcoffset() is None or expires <= timestamp:
                    continue
            except (TypeError, ValueError):
                continue
            active = {
                "role": role, "token": token, "actor": actor.lower(),
                "head": head.group(1).lower(), "start": timestamp, "expires": expires,
            }
            if role == "fix":
                fix_sessions.add(token.lower())
                latest_fix = index
            continue

        user = comment.get("user") or {}
        if (
            not active or timestamp is None
            or not active["start"] <= timestamp < active["expires"]
            or comment.get("author_association") not in TRUSTED_ASSOCIATIONS
            or (user.get("login") or "").lower() != active["actor"]
        ):
            continue
        if active["role"] == "fix":
            fix = FIX_SESSION_RE.search(body)
            if fix and fix.group(1) == active["token"] and VERIFY_HEAD_RE.search(body):
                fix_sessions.add(fix.group(1).lower())
                latest_fix = index
        elif user.get("id") in reviewer_ids:
            session = VERIFY_SESSION_RE.search(body)
            verdict = VERIFY_VERDICT_RE.search(body)
            head = VERIFY_HEAD_RE.search(body)
            if (
                session and verdict and head
                and session.group(1) == active["token"]
                and head.group(1).lower() == active["head"]
            ):
                verdicts.append({"comment": comment, "index": index})
    return fix_sessions, verdicts, latest_fix


def verification_evidence(
    pr_body: str,
    comments: list[dict[str, Any]],
    current_head: str,
) -> tuple[bool, str, dict[str, Any] | None]:
    author_sessions = {m.group(1).lower() for m in IMPL_SESSION_RE.finditer(pr_body or "")}
    if not author_sessions:
        return False, "PR body missing `Session: <uuid>` (author identity required).", None

    fix_sessions, verdicts, latest_fix = claim_evidence(comments, trusted_reviewer_ids())
    author_sessions |= fix_sessions
    if not verdicts:
        return False, "No trusted verification backed by an active ClaimBot review lease.", None
    latest = verdicts[-1]
    comment = latest["comment"]
    body = comment["body"]
    verdict = VERIFY_VERDICT_RE.search(body)
    head = VERIFY_HEAD_RE.search(body)
    session = VERIFY_SESSION_RE.search(body)
    if latest["index"] <= latest_fix:
        return False, "A later fix claim invalidates previous verification.", None
    if verdict.group(1).upper() != "PASS":
        return False, "latest verification verdict is CHANGES_REQUESTED.", None
    if head.group(1).lower() != current_head.lower():
        return False, f"Verification PASS head `{head.group(1)[:12]}` does not match PR head `{current_head[:12]}`.", None
    if session.group(1).lower() in author_sessions:
        return False, f"self-verification rejected (`Session` matches author/fix session `{session.group(1)}`).", None
    return True, f"PASS by independent session `{session.group(1)[:8]}`", comment


def check_independent_pass(
    pr_body: str,
    comments: list[dict[str, Any]],
    current_head: str,
) -> tuple[bool, str]:
    ok, reason, _ = verification_evidence(pr_body, comments, current_head)
    return ok, reason


def requeue_for_fix(repo: str, pr_num: int, cfg: dict[str, Any], reason: str) -> None:
    """Make invalidated evidence actionable; never synthesize evidence for a new head."""
    cfg_mod.api(
        repo,
        f"issues/{pr_num}/comments",
        method="POST",
        fields={"body": (
            f"🤖 Agent: AutoMerge | {reason}\n\n"
            "Claim with `/claim-fix`, synchronize with current main and push any updated head "
            "using a worker credential so GitHub runs CI. If the synchronized head has no PR CI, "
            "push an empty commit to trigger it. Regenerate the clean-head pr-ready "
            "receipt in the PR body, record the fix session, and return to `needs-review` "
            "for independent verification of the resulting head."
        )},
    )
    # Block merging before dropping approval, and explicitly publish the queue
    # because GITHUB_TOKEN label changes do not trigger another workflow.
    cfg_mod.api(repo, f"issues/{pr_num}/labels", method="POST", fields={"labels": [cfg["changes_requested_label"]]})
    cfg_mod.api(repo, f"issues/{pr_num}/labels/{quote(cfg['verified_label'], safe='')}", method="DELETE")
    roadmap_sync.sync_roadmap(repo, cfg)


def required_checks_green(repo: str, head_sha: str, required: list[str]) -> tuple[bool, str, bool]:
    data = cfg_mod.api(repo, f"commits/{head_sha}/check-runs?per_page=100")
    runs = data.get("check_runs", []) if isinstance(data, dict) else []
    latest_by_name: dict[str, dict[str, Any]] = {}
    for run in runs:
        app = run.get("app") or {}
        if (
            run.get("head_sha") != head_sha
            or app.get("id") != GITHUB_ACTIONS_APP_ID
            or app.get("slug") != "github-actions"
        ):
            continue
        name = run.get("name", "")
        prev = latest_by_name.get(name)
        if not prev or int(run.get("id", 0)) > int(prev.get("id", 0)):
            latest_by_name[name] = run
    missing_or_bad: list[str] = []
    pending = False
    for req in required:
        run = latest_by_name.get(req)
        if not run:
            missing_or_bad.append(f"{req}=missing")
        elif run.get("status") != "completed" or run.get("conclusion") != "success":
            missing_or_bad.append(f"{req}={run.get('conclusion') or run.get('status')}")
            pending |= run.get("status") != "completed"
    if missing_or_bad:
        return False, ", ".join(missing_or_bad), pending
    return True, "all green", False


def ci_workflows_pending(repo: str, head_sha: str) -> bool:
    """The aggregate check may not exist yet while its workflow is running."""
    data = cfg_mod.api(repo, f"actions/runs?head_sha={head_sha}&event=pull_request&per_page=100")
    latest: dict[str, dict[str, Any]] = {}
    for run in data["workflow_runs"]:
        name = run.get("name")
        if name not in {"checks", "pr-check"}:
            continue
        if name not in latest or int(run["id"]) > int(latest[name]["id"]):
            latest[name] = run
    return any(run.get("status") != "completed" for run in latest.values())


def process_pr(repo: str, pr_num: int, cfg: dict[str, Any], *, dry_run: bool = False) -> str:
    pr = cfg_mod.api(repo, f"pulls/{pr_num}")
    if pr.get("state") != "open" or pr.get("draft"):
        return "skip:closed-or-draft"
    if pr["base"]["ref"] != "main":
        return "skip:non-main-base"

    labels = cfg_mod.label_names(pr)
    if cfg["verified_label"] not in labels:
        return "skip:not-verified"
    if cfg["changes_requested_label"] in labels or cfg["human_review_label"] in labels or cfg["backlog_label"] in labels:
        return "skip:blocked-label"

    head_sha = pr["head"]["sha"]
    base_ref = pr["base"]["ref"]

    # 1. Protected paths gate
    files = {
        path
        for file in cfg_mod.pages(repo, f"pulls/{pr_num}/files")
        for path in (file["filename"], file.get("previous_filename"))
        if path
    }
    protected = sorted(f for f in files if cfg_mod.is_protected_path(f, cfg["protected_paths"]))
    if protected:
        if not dry_run:
            cfg_mod.api(repo, f"issues/{pr_num}/labels", method="POST", fields={"labels": [cfg["human_review_label"]]})
            cfg_mod.api(
                repo,
                f"issues/{pr_num}/comments",
                method="POST",
                fields={
                    "body": (
                        "🤖 Agent: AutoMerge | Paused for human merge (`needs-human`): "
                        f"touches protected path(s): {', '.join(f'`{p}`' for p in protected)}."
                    )
                },
            )
            roadmap_sync.sync_roadmap(repo, cfg)
        return f"paused:protected({','.join(protected)})"

    # 2. Independent verification gate
    comments = cfg_mod.pages(repo, f"issues/{pr_num}/comments")
    ok_verify, verify_msg, verified_comment = verification_evidence(pr.get("body") or "", comments, head_sha)
    if not ok_verify:
        if not dry_run:
            requeue_for_fix(repo, pr_num, cfg, verify_msg)
        return f"requeued:verification({verify_msg})"

    # 3. Evergreen main check (conflict / behind / clean). Do this before
    # waiting for CI: a stale branch may never receive current-head checks.
    mergeable_state = (pr.get("mergeable_state") or "").lower()
    if mergeable_state == "dirty":
        if not dry_run:
            requeue_for_fix(repo, pr_num, cfg, "Merge conflict with main; resolve before refreshing evidence.")
        return "blocked:conflict"

    compare = cfg_mod.api(repo, f"compare/{base_ref}...{head_sha}")
    behind_by = int(compare.get("behind_by", 0)) if isinstance(compare, dict) else 0
    if mergeable_state == "behind" or behind_by > 0:
        if not cfg.get("requeue_behind_branch", True):
            return "wait:behind-main"
        if not dry_run:
            requeue_for_fix(repo, pr_num, cfg, f"Branch is behind {base_ref}; existing approval cannot cover the combined tree.")
        return "requeued:behind-main"

    # 4. Required CI checks on exact current head
    ok_ci, ci_msg, ci_pending = required_checks_green(repo, head_sha, cfg["required_checks"])
    if not ok_ci:
        if ci_pending or ci_workflows_pending(repo, head_sha):
            return f"wait:ci({ci_msg})"
        if not dry_run:
            requeue_for_fix(repo, pr_num, cfg, f"Required CI is missing or unsuccessful: {ci_msg}.")
        return f"requeued:ci({ci_msg})"

    if pr.get("mergeable") is False:
        return f"wait:not-mergeable({mergeable_state})"

    if not cfg.get("auto_merge_enabled", True):
        return "ready:auto-merge-disabled"

    if not dry_run:
        cfg_mod.gh("pr", "merge", str(pr_num), "-R", repo, "--squash", "--delete-branch", "--match-head-commit", head_sha)
        # GITHUB_TOKEN merges suppress cascading workflow triggers and can skip auto-closing linked issues.
        closed_issues: set[int] = set()
        for m in cfg_mod.CLOSING_ISSUE_RE.finditer(pr.get("body") or ""):
            issue_num = int(m.group(1))
            if issue_num in closed_issues:
                continue
            try:
                linked = cfg_mod.api(repo, f"issues/{issue_num}")
                if linked and "pull_request" not in linked:
                    if linked.get("state") == "open":
                        cfg_mod.api(
                            repo,
                            f"issues/{issue_num}",
                            method="PATCH",
                            fields={"state": "closed", "state_reason": "completed"},
                        )
                    closed_issues.add(issue_num)
            except RuntimeError:
                pass
        append_backlog_notes(repo, pr_num, pr.get("body") or "", extract_non_blocking_notes([verified_comment]), cfg)
        roadmap_sync.sync_roadmap(
            repo,
            cfg,
            exclude_issues=closed_issues,
            exclude_prs={pr_num},
        )
    return "merged"


def run(repo: str, pr_number: int | None = None, *, dry_run: bool = False, cfg: dict[str, Any] | None = None) -> int:
    cfg = cfg or cfg_mod.load_config()
    if pr_number is not None:
        outcome = process_pr(repo, pr_number, cfg, dry_run=dry_run)
        print(f"auto_merge: PR #{pr_number} -> {outcome}")
        if outcome != "merged" or dry_run:
            return 0

    prs = [
        p for p in cfg_mod.pages(repo, "pulls?state=open")
        if not p.get("draft") and cfg["verified_label"] in cfg_mod.label_names(p)
        and int(p["number"]) != pr_number
    ]
    for pr in sorted(prs, key=lambda p: p["number"]):
        outcome = process_pr(repo, int(pr["number"]), cfg, dry_run=dry_run)
        print(f"auto_merge: PR #{pr['number']} -> {outcome}")
        # A GITHUB_TOKEN merge does not reliably trigger another workflow.
        # Re-evaluate the remaining queue against live main after each merge.
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--pr", type=int, default=int(os.environ["PR_NUMBER"]) if os.environ.get("PR_NUMBER") else None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.repo:
        print("auto_merge: --repo or GITHUB_REPOSITORY required.", file=sys.stderr)
        return 2
    return run(args.repo, args.pr, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
