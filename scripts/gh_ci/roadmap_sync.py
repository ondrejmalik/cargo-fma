#!/usr/bin/env python3
"""Deterministic, zero-LLM Roadmap & Stage Gate synchronizer."""
from __future__ import annotations

import argparse
import os
import re
import sys
from typing import Any
from urllib.parse import quote

if __package__:
    from . import config as cfg_mod
else:
    sys.path.insert(0, os.path.dirname(__file__))
    import config as cfg_mod  # type: ignore

START_MARKER = "<!-- agent-roadmap:start -->"
END_MARKER = "<!-- agent-roadmap:end -->"
SESSION_RE = re.compile(r"(?im)^(?:Implementation\s+)?Session:\s*`?([A-Za-z0-9_.:-]{4,80})`?")


def claim_status(repo: str, item: dict[str, Any], role: str, cfg: dict[str, Any]) -> str:
    label = cfg["claim_labels"][role]
    if label not in cfg_mod.label_names(item):
        return "unclaimed"
    comments = cfg_mod.pages(repo, f"issues/{item['number']}/comments")
    try:
        marker = cfg_mod.latest_claim_marker(
            [c for c in comments if (c.get("body") or "").startswith("🤖 Agent: ClaimBot | ")], role
        )
    except (ValueError, TypeError):
        marker = None
    if not marker or marker["expires"].tzinfo is None:
        return "**UNPROVEN lease — owner release required**"
    if cfg_mod.utc_now() >= marker["expires"]:
        return f"**EXPIRED (`{marker['token'][:8]}`) — reclaimable**"
    return f"`{marker['token'][:8]}` until `{cfg_mod.fmt_iso(marker['expires'])[11:16]}Z`"


def extract_author_session(pr: dict[str, Any]) -> str:
    match = SESSION_RE.search(pr.get("body") or "")
    return f"`{match.group(1)[:8]}`" if match else "-"


def render_generated_block(
    milestone_title: str,
    gate_state: str,
    gate_ref: str,
    claimable_summary: str,
    review_rows: list[str],
    fix_rows: list[str],
    issue_rows: list[str],
    human_rows: list[str],
    upcoming_rows: list[str],
) -> str:
    now = cfg_mod.fmt_iso(cfg_mod.utc_now())
    lines = [
        START_MARKER,
        f"**Active Milestone:** `{milestone_title}`",
        f"**Stage Gate:** `{gate_state}`",
        f"**Claimable Right Now:** {claimable_summary}",
        f"**Stage Review:** {gate_ref}",
        f"**Last Sync (UTC):** `{now}`",
        "",
        "## 1. PRs Pending Peer Verification (Priority 1)",
        "| PR | Title | Branch | Author Session | Claim |",
        "|---|---|---|---|---|",
        *(review_rows or ["| *(none)* | | | | |"]),
        "",
        "## 2. PRs Needing Fixes (Priority 2)",
        "| PR | Title | Branch | Claim |",
        "|---|---|---|---|",
        *(fix_rows or ["| *(none)* | | | |"]),
        "",
        "## 3. Ready Issues in Milestone (Priority 3)",
        "| Issue | Title | Touch Scope | Status / Claim |",
        "|---|---|---|---|",
        *(issue_rows or ["| *(none — milestone work complete)* | | | |"]),
        "",
        "## 4. Waiting on Human",
        "| PR | Title | Reason |",
        "|---|---|---|",
        *(human_rows or ["| *(none)* | | |"]),
        "",
        "## Upcoming Pre-Seeded Stages (`planned` — Do Not Claim)",
        "| Milestone | Planned Issues |",
        "|---|---|",
        *(upcoming_rows or ["| *(none)* | |"]),
        END_MARKER,
    ]
    return "\n".join(lines)


def merge_body(existing: str, generated: str) -> str:
    if START_MARKER in existing and END_MARKER in existing:
        pattern = re.compile(re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.DOTALL)
        return pattern.sub(generated, existing, count=1)
    prefix = existing.strip()
    return f"{generated}\n\n{prefix}\n" if prefix else f"{generated}\n"


def sync_roadmap(
    repo: str,
    cfg: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
    exclude_issues: set[int] | None = None,
    exclude_prs: set[int] | None = None,
) -> int:
    cfg = cfg or cfg_mod.load_config()
    excluded_issues = set(exclude_issues or ())
    excluded_prs = set(exclude_prs or ())
    labels_q = quote(",".join(cfg["roadmap_labels"]), safe=",")
    boards = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&labels={labels_q}")
        if "pull_request" not in i
    ]
    if len(boards) != 1:
        print(f"roadmap_sync: expected 1 active Roadmap issue, found {len(boards)}; skipping.")
        return 0

    board = boards[0]
    milestone = board.get("milestone")
    if not milestone:
        print(f"roadmap_sync: Roadmap #{board['number']} has no milestone; skipping.")
        return 0
    ms_num = milestone["number"]
    ms_title = milestone["title"]

    meta_labels = set(cfg["roadmap_labels"]) | {
        cfg["stage_gate_label"],
        cfg["backlog_label"],
        cfg["planned_label"],
        "tracker",
        "not claimable",
    }
    raw_issues = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&milestone={ms_num}")
        if "pull_request" not in i and int(i["number"]) not in excluded_issues
    ]
    open_prs = [
        p for p in cfg_mod.pages(repo, "pulls?state=open")
        if not p.get("draft") and int(p["number"]) not in excluded_prs
    ]

    # Map linked issues so issues with an open PR aren't listed as claimable
    issues_with_pr: set[int] = set()
    for pr in open_prs:
        for m in cfg_mod.CLOSING_ISSUE_RE.finditer(pr.get("body") or ""):
            issues_with_pr.add(int(m.group(1)))

    work_issues = [
        i for i in raw_issues
        if not (cfg_mod.label_names(i) & meta_labels)
        and cfg["ready_label"] in cfg_mod.label_names(i)
    ]

    # Classify open PRs (only PRs belonging to this milestone or un-milestoned active work, excluding backlog)
    review_rows: list[str] = []
    fix_rows: list[str] = []
    human_rows: list[str] = []
    claimable_reviews: list[str] = []
    claimable_fixes: list[str] = []
    active_pr_count = 0
    for pr in sorted(open_prs, key=lambda p: p["number"]):
        lbls = cfg_mod.label_names(pr)
        if cfg["backlog_label"] in lbls:
            continue
        pr_ms = (pr.get("milestone") or {}).get("number")
        if pr_ms is not None and pr_ms != ms_num:
            continue
        active_pr_count += 1
        title = pr["title"].replace("|", "\\|")
        branch = pr["head"]["ref"]
        if cfg["human_review_label"] in lbls:
            human_rows.append(f"| #{pr['number']} | {title} | `{cfg['human_review_label']}` |")
        elif cfg["changes_requested_label"] in lbls:
            status = claim_status(repo, pr, "fix", cfg)
            if status == "unclaimed" or "reclaimable" in status:
                claimable_fixes.append(f"#{pr['number']}")
            fix_rows.append(f"| #{pr['number']} | {title} | `{branch}` | {status} |")
        elif cfg["verified_label"] not in lbls:
            status = claim_status(repo, pr, "review", cfg)
            if status == "unclaimed" or "reclaimable" in status:
                claimable_reviews.append(f"#{pr['number']}")
            review_rows.append(
                f"| #{pr['number']} | {title} | `{branch}` | {extract_author_session(pr)} | {status} |"
            )

    open_issue_nums = {int(i["number"]) for i in raw_issues}
    issue_rows: list[str] = []
    claimable_issues: list[str] = []
    for issue in sorted(work_issues, key=lambda i: i["number"]):
        num = int(issue["number"])
        title = issue["title"].replace("|", "\\|")
        body = issue.get("body") or ""
        scope = ", ".join(f"`{p}`" for p in sorted(cfg_mod.parse_touch_scope(body))) or "-"
        unmet_deps = [d for d in cfg_mod.parse_dependencies(body) if d in open_issue_nums and d != num]
        if num in issues_with_pr:
            status = "open PR"
        elif unmet_deps:
            status = "blocked by " + ", ".join(f"#{d}" for d in unmet_deps)
        else:
            status = claim_status(repo, issue, "implement", cfg)
            if status == "unclaimed" or "reclaimable" in status:
                claimable_issues.append(f"#{num}")
        issue_rows.append(f"| #{num} | {title} | {scope} | {status} |")

    summary_parts: list[str] = []
    if claimable_reviews:
        summary_parts.append(f"{len(claimable_reviews)} review ({', '.join(claimable_reviews)})")
    if claimable_fixes:
        summary_parts.append(f"{len(claimable_fixes)} fix ({', '.join(claimable_fixes)})")
    if claimable_issues:
        summary_parts.append(f"{len(claimable_issues)} implement ({', '.join(claimable_issues)})")
    claimable_summary = "; ".join(summary_parts) if summary_parts else "none"

    # Upcoming pre-seeded milestones preview
    milestones = cfg_mod.pages(repo, "milestones?state=open")
    upcoming_rows: list[str] = []
    next_ms_issues: list[dict[str, Any]] = []
    next_ms_title: str | None = None
    for ms in sorted(milestones, key=lambda m: m["number"]):
        if ms["number"] == ms_num:
            continue
        ms_planned = [
            i for i in cfg_mod.pages(repo, f"issues?state=open&milestone={ms['number']}")
            if "pull_request" not in i and cfg["planned_label"] in cfg_mod.label_names(i)
        ]
        if ms_planned:
            upcoming_rows.append(f"| `{ms['title']}` | {len(ms_planned)} planned |")
            if next_ms_title is None:
                next_ms_title = ms["title"]
                next_ms_issues = ms_planned

    # Stage gate check
    gate_issues = [
        i for i in raw_issues
        if cfg["stage_gate_label"] in cfg_mod.label_names(i)
    ]
    stage_done = (len(work_issues) == 0 and active_pr_count == 0)
    gate_state = "awaiting-human-review" if (stage_done or gate_issues) else "active"
    gate_ref = f"#{gate_issues[0]['number']}" if gate_issues else "TBD"

    if stage_done and not gate_issues and not dry_run:
        next_lines = [
            f"- #{i['number']} {i['title']}" for i in sorted(next_ms_issues, key=lambda x: x["number"])
        ] or ["- *(no pre-seeded next milestone issues found)*"]
        next_cmd = (
            f"python -m scripts.gh_ci.stage_advance --from {ms_title} --to {next_ms_title}"
            if next_ms_title
            else "# All milestones complete"
        )
        gate_body = "\n".join([
            f"All `ready` issues and PRs in **{ms_title}** are closed.",
            "",
            "### Human Smoke-Check",
            "- [ ] Pull `main` and run `python scripts/ci.py all` + quick manual check.",
            "- [ ] Optional delta-reconcile: edit pre-seeded next-stage issues ONLY if APIs/paths changed.",
            f"- [ ] Advance stage: `{next_cmd}`",
            "",
            f"### Pre-Seeded Next Stage (`{next_ms_title or 'none'}`)",
            *next_lines,
        ])
        created = cfg_mod.api(
            repo,
            "issues",
            method="POST",
            fields={
                "title": f"[Stage Review] {ms_title}",
                "body": gate_body,
                "labels": [cfg["stage_gate_label"], cfg["human_review_label"]],
                "milestone": ms_num,
            },
        )
        gate_ref = f"#{created['number']}"

    generated = render_generated_block(
        ms_title, gate_state, gate_ref, claimable_summary, review_rows, fix_rows, issue_rows, human_rows, upcoming_rows
    )
    new_body = merge_body(board.get("body") or "", generated)
    if dry_run:
        print(new_body)
        return 0
    if new_body != (board.get("body") or ""):
        cfg_mod.api(repo, f"issues/{board['number']}", method="PATCH", fields={"body": new_body})
    print(f"roadmap_sync: updated #{board['number']} ({ms_title}, gate={gate_state}).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.repo:
        print("roadmap_sync: --repo or GITHUB_REPOSITORY required.", file=sys.stderr)
        return 2
    return sync_roadmap(args.repo, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
