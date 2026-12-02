#!/usr/bin/env python3
"""Issue linter and anti-ballooning backlog quarantine."""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any
from urllib.parse import quote

if __package__:
    from . import config as cfg_mod
else:
    sys.path.insert(0, os.path.dirname(__file__))
    import config as cfg_mod  # type: ignore


def lint_issue(repo: str, number: int, cfg: dict[str, Any] | None = None, *, dry_run: bool = False) -> str:
    cfg = cfg or cfg_mod.load_config()
    issue = cfg_mod.api(repo, f"issues/{number}")
    if "pull_request" in issue or issue.get("state") != "open":
        return "skip:not-open-issue"

    labels = cfg_mod.label_names(issue)
    meta_labels = set(cfg["roadmap_labels"]) | {cfg["stage_gate_label"], "tracker"}
    if labels & meta_labels:
        return "skip:meta-issue"

    approved_lbl = cfg["scope_approved_label"]
    backlog_lbl = cfg["backlog_label"]
    ready_lbl = cfg["ready_label"]
    planned_lbl = cfg["planned_label"]

    # Mechanical Backlog Quarantine: prevent scope ballooning during an active sprint.
    if cfg.get("freeze_milestone_scope", True):
        is_unapproved = approved_lbl not in labels
        is_tooling_in_milestone = "tooling" in labels and issue.get("milestone") is not None and approved_lbl not in labels
        if is_unapproved or is_tooling_in_milestone:
            needs_quarantine = (
                backlog_lbl not in labels
                or ready_lbl in labels
                or planned_lbl in labels
                or issue.get("milestone") is not None
            )
            if needs_quarantine and not dry_run:
                if backlog_lbl not in labels:
                    cfg_mod.api(repo, f"issues/{number}/labels", method="POST", fields={"labels": [backlog_lbl]})
                for drop in (ready_lbl, planned_lbl):
                    if drop in labels:
                        try:
                            cfg_mod.api(repo, f"issues/{number}/labels/{quote(drop, safe='')}", method="DELETE")
                        except RuntimeError:
                            pass
                if issue.get("milestone") is not None:
                    cfg_mod.api(repo, f"issues/{number}", method="PATCH", fields={"milestone": None})
                cfg_mod.api(
                    repo,
                    f"issues/{number}/comments",
                    method="POST",
                    fields={
                        "body": (
                            f"🤖 Agent: IssueLint | Quarantined to `{backlog_lbl}` (missing `{approved_lbl}`). "
                            "Active milestone scope is frozen until Stage Review."
                        )
                    },
                )
            return "quarantined:backlog"

    # For approved ready issues, verify Touch Scope is explicit.
    if ready_lbl in labels:
        scope = cfg_mod.parse_touch_scope(issue.get("body") or "")
        if not scope:
            if not dry_run:
                cfg_mod.api(
                    repo,
                    f"issues/{number}/comments",
                    method="POST",
                    fields={
                        "body": (
                            "🤖 Agent: IssueLint | Missing explicit `Touch Scope` with backticked file/dir paths. "
                            "Add `Touch Scope: path/to/file.rs` so parallel workers avoid conflicts."
                        )
                    },
                )
            return "warn:missing-touch-scope"

    return "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--issue", type=int, default=int(os.environ["ISSUE"]) if os.environ.get("ISSUE") else None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.repo or args.issue is None:
        print("issue_lint: --repo and --issue required.", file=sys.stderr)
        return 2
    result = lint_issue(args.repo, args.issue, dry_run=args.dry_run)
    print(f"issue_lint: #{args.issue} -> {result}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
