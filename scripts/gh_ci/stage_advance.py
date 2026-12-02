#!/usr/bin/env python3
"""One-command stage transition: close completed milestone & repurpose pinned Roadmap for next stage."""
from __future__ import annotations

import argparse
import os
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


def find_milestone(repo: str, title: str) -> dict[str, Any]:
    for ms in cfg_mod.pages(repo, "milestones?state=all"):
        if ms["title"] == title:
            return ms
    raise SystemExit(f"stage_advance: milestone `{title}` not found in {repo}.")


def advance_stage(
    repo: str,
    from_title: str,
    to_title: str,
    *,
    dry_run: bool = False,
    cfg: dict[str, Any] | None = None,
) -> int:
    cfg = cfg or cfg_mod.load_config()
    old_ms = find_milestone(repo, from_title)
    new_ms = find_milestone(repo, to_title)

    # 1. Close old Stage Review issues, locate existing pinned Roadmap to repurpose, and close old milestone.
    old_issues = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&milestone={old_ms['number']}")
        if "pull_request" not in i
    ]
    existing_roadmap: dict[str, Any] | None = None
    for issue in old_issues:
        lbls = cfg_mod.label_names(issue)
        if set(cfg["roadmap_labels"]).issubset(lbls):
            existing_roadmap = issue
        elif cfg["stage_gate_label"] in lbls:
            print(f"{'[dry-run] ' if dry_run else ''}Closing #{issue['number']} ({issue['title']})")
            if not dry_run:
                cfg_mod.api(repo, f"issues/{issue['number']}", method="PATCH", fields={"state": "closed"})

    # 2. Promote pre-seeded `planned` issues in next milestone -> `ready`.
    new_issues = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&milestone={new_ms['number']}")
        if "pull_request" not in i
    ]
    promoted = 0
    for issue in sorted(new_issues, key=lambda x: x["number"]):
        lbls = cfg_mod.label_names(issue)
        if cfg["planned_label"] in lbls:
            print(f"{'[dry-run] ' if dry_run else ''}Promoting #{issue['number']} ({issue['title']}) planned -> ready")
            promoted += 1
            if not dry_run:
                try:
                    cfg_mod.api(repo, f"issues/{issue['number']}/labels/{quote(cfg['planned_label'], safe='')}", method="DELETE")
                except RuntimeError:
                    pass
                add = [cfg["ready_label"]]
                if cfg["scope_approved_label"] not in lbls:
                    add.append(cfg["scope_approved_label"])
                cfg_mod.api(repo, f"issues/{issue['number']}/labels", method="POST", fields={"labels": add})

    # 3. Repurpose the existing pinned Roadmap issue in-place (keeps pin & URL permanent!).
    if existing_roadmap is not None:
        rm_num = existing_roadmap["number"]
        print(f"{'[dry-run] ' if dry_run else ''}Repurposing pinned Roadmap #{rm_num} -> `{to_title}`")
        if not dry_run:
            cfg_mod.api(
                repo,
                f"issues/{rm_num}",
                method="PATCH",
                fields={"title": f"Roadmap: {to_title}", "milestone": new_ms["number"]},
            )
            cfg_mod.api(
                repo,
                f"issues/{rm_num}/comments",
                method="POST",
                fields={"body": f"Stage transition: completed `{from_title}` -> activated `{to_title}` ({promoted} issues promoted)."},
            )
    else:
        existing_new_rm = [
            i for i in new_issues
            if set(cfg["roadmap_labels"]).issubset(cfg_mod.label_names(i))
        ]
        if not existing_new_rm:
            print(f"{'[dry-run] ' if dry_run else ''}Creating active Roadmap issue for `{to_title}`")
            if not dry_run:
                cfg_mod.api(
                    repo,
                    "issues",
                    method="POST",
                    fields={
                        "title": f"Roadmap: {to_title}",
                        "body": f"# Roadmap: {to_title}\n",
                        "labels": list(cfg["roadmap_labels"]) + ["not claimable"],
                        "milestone": new_ms["number"],
                    },
                )

    # 4. Close the completed milestone and refresh the repurposed Roadmap body.
    if old_ms["state"] != "closed":
        print(f"{'[dry-run] ' if dry_run else ''}Closing milestone `{from_title}` (#{old_ms['number']})")
        if not dry_run:
            cfg_mod.api(repo, f"milestones/{old_ms['number']}", method="PATCH", fields={"state": "closed"})

    if not dry_run:
        roadmap_sync.sync_roadmap(repo, cfg)
    print(f"stage_advance: `{from_title}` -> `{to_title}` complete (promoted {promoted} issues).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY"))
    parser.add_argument("--from", dest="from_ms", required=True, help="Completed milestone title")
    parser.add_argument("--to", dest="to_ms", required=True, help="Next pre-seeded milestone title")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.repo:
        print("stage_advance: --repo or GITHUB_REPOSITORY required.", file=sys.stderr)
        return 2
    return advance_stage(args.repo, args.from_ms, args.to_ms, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
