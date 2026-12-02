#!/usr/bin/env python3
"""Lease-based ClaimBot with automatic lazy expiry on takeover."""
from __future__ import annotations

from datetime import timedelta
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

CMD_RE = re.compile(
    r"(?im)^\s*🤖\s*Agent:\s*/(claim|claim-review|claim-fix|unclaim|force-unclaim)(?:\s+([A-Za-z0-9_.:-]{4,80}))?\s*$"
)
ROLE_BY_CMD = {
    "claim": "implement",
    "claim-review": "review",
    "claim-fix": "fix",
}
ALLOWED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}


def parse_command(body: str) -> tuple[str, str | None] | None:
    match = CMD_RE.search(body or "")
    if not match:
        return None
    cmd, token = match.group(1).lower(), match.group(2)
    if cmd != "force-unclaim" and not token:
        return None
    return cmd, token


def linked_open_pr(repo: str, issue_num: int) -> int | None:
    for pr in cfg_mod.pages(repo, "pulls?state=open"):
        body = pr.get("body") or ""
        for m in cfg_mod.CLOSING_ISSUE_RE.finditer(body):
            if int(m.group(1)) == issue_num:
                return int(pr["number"])
    return None


def post_reply(repo: str, number: int, message: str) -> None:
    cfg_mod.api(repo, f"issues/{number}/comments", method="POST", fields={"body": f"🤖 Agent: ClaimBot | {message}"})


def add_label(repo: str, number: int, label: str) -> None:
    cfg_mod.api(repo, f"issues/{number}/labels", method="POST", fields={"labels": [label]})


def remove_label(repo: str, number: int, label: str) -> None:
    try:
        cfg_mod.api(repo, f"issues/{number}/labels/{quote(label, safe='')}", method="DELETE")
    except RuntimeError:
        pass


def active_roadmap_gate(repo: str, cfg: dict[str, Any]) -> str | None:
    labels_q = quote(",".join(cfg["roadmap_labels"]), safe=",")
    boards = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&labels={labels_q}")
        if "pull_request" not in i
    ]
    if len(boards) != 1:
        return None
    m = re.search(r"(?m)^\*\*Stage Gate:\*\*\s*`([^`]+)`", boards[0].get("body") or "")
    return m.group(1) if m else "active"


def scope_conflict(repo: str, issue_num: int, scope: set[str], cfg: dict[str, Any]) -> str | None:
    if not scope:
        return None
    now = cfg_mod.utc_now()
    impl_label = cfg["claim_labels"]["implement"]
    # Check active non-expired claimed issues
    for other in cfg_mod.pages(repo, f"issues?state=open&labels={quote(impl_label, safe='')}"):
        if "pull_request" in other or int(other["number"]) == issue_num:
            continue
        comments = cfg_mod.pages(repo, f"issues/{other['number']}/comments")
        marker = cfg_mod.latest_claim_marker(comments, "implement")
        if marker and now >= marker["expires"] and linked_open_pr(repo, int(other["number"])) is None:
            continue
        other_scope = cfg_mod.parse_touch_scope(other.get("body") or "")
        overlap = cfg_mod.scopes_overlap(scope, other_scope)
        if overlap:
            return f"Touch Scope overlaps active issue #{other['number']} ({', '.join(sorted(overlap))})"
    # Check open PRs
    for pr in cfg_mod.pages(repo, "pulls?state=open"):
        files = {f["filename"] for f in cfg_mod.pages(repo, f"pulls/{pr['number']}/files")}
        overlap = cfg_mod.scopes_overlap(scope, files)
        if overlap:
            return f"Touch Scope overlaps open PR #{pr['number']} ({', '.join(sorted(overlap))})"
    return None


def handle_event(
    repo: str,
    number: int,
    author: str,
    association: str,
    comment_body: str,
    cfg: dict[str, Any] | None = None,
    *,
    sync_after: bool = True,
) -> int:
    cfg = cfg or cfg_mod.load_config()
    if association not in ALLOWED_ASSOCIATIONS:
        return 0
    parsed = parse_command(comment_body)
    if not parsed:
        return 0
    cmd, token = parsed
    item = cfg_mod.api(repo, f"issues/{number}")
    if item.get("state") != "open" and cmd not in {"unclaim", "force-unclaim"}:
        post_reply(repo, number, f"Ignored `/{cmd}`: item #{number} is closed.")
        return 0

    labels = cfg_mod.label_names(item)
    comments = cfg_mod.pages(repo, f"issues/{number}/comments")
    claim_labels: dict[str, str] = cfg["claim_labels"]
    now = cfg_mod.utc_now()

    if cmd == "force-unclaim":
        if association != "OWNER":
            post_reply(repo, number, "Denied `/force-unclaim`: repository owner only.")
            return 0
        removed = []
        for role, lbl in claim_labels.items():
            if lbl in labels:
                remove_label(repo, number, lbl)
                removed.append(lbl)
        post_reply(repo, number, f"Owner force-unclaimed ({', '.join(removed) or 'no active label'}).")
        if sync_after:
            roadmap_sync.sync_roadmap(repo, cfg)
        return 0

    if cmd == "unclaim":
        released = False
        for role, lbl in claim_labels.items():
            if lbl not in labels:
                continue
            marker = cfg_mod.latest_claim_marker(comments, role)
            if marker and marker["token"] == token and marker["actor"].lower() == author.lower():
                remove_label(repo, number, lbl)
                post_reply(repo, number, f"Released `{role}` claim for `{token}`.")
                released = True
        if not released:
            post_reply(repo, number, f"Unclaim ignored for `{token}`: no matching active claim.")
        elif sync_after:
            roadmap_sync.sync_roadmap(repo, cfg)
        return 0

    role = ROLE_BY_CMD[cmd]
    target_label = claim_labels[role]
    is_pr = "pull_request" in item
    if is_pr != (role != "implement"):
        post_reply(repo, number, f"Claim denied for `{token}`: `/{cmd}` does not match item type.")
        return 0

    blocked = {cfg["human_review_label"], cfg["stage_gate_label"], cfg["backlog_label"], cfg["planned_label"], "blocked", "not claimable"}
    if labels & blocked:
        post_reply(repo, number, f"Claim denied for `{token}`: item has blocking label(s).")
        return 0

    gate = active_roadmap_gate(repo, cfg)
    if gate != "active":
        post_reply(repo, number, f"Claim denied for `{token}`: Roadmap stage gate is `{gate or 'missing'}`.")
        return 0

    # Role-specific preconditions
    if role == "implement":
        if cfg["ready_label"] not in labels:
            post_reply(repo, number, f"Claim denied for `{token}`: issue is not labeled `{cfg['ready_label']}`.")
            return 0
        if (open_pr := linked_open_pr(repo, number)) is not None:
            post_reply(repo, number, f"Claim denied for `{token}`: linked open PR #{open_pr} already exists.")
            return 0
        unmet = []
        for dep in cfg_mod.parse_dependencies(item.get("body") or ""):
            if dep == number:
                continue
            dep_item = cfg_mod.api(repo, f"issues/{dep}")
            if dep_item and dep_item.get("state") == "open":
                unmet.append(f"#{dep}")
        if unmet:
            post_reply(repo, number, f"Claim denied for `{token}`: blocked by open dependency {', '.join(unmet)}.")
            return 0
    else:
        pr = cfg_mod.api(repo, f"pulls/{number}")
        if pr.get("draft"):
            post_reply(repo, number, f"Claim denied for `{token}`: PR is draft.")
            return 0
        needed = cfg["review_label"] if role == "review" else cfg["changes_requested_label"]
        if needed not in labels:
            post_reply(repo, number, f"Claim denied for `{token}`: PR is not labeled `{needed}`.")
            return 0

    # Check if another role holds a non-expired claim
    for other_role, other_lbl in claim_labels.items():
        if other_role == role or other_lbl not in labels:
            continue
        other_marker = cfg_mod.latest_claim_marker(comments, other_role)
        if other_marker and now < other_marker["expires"]:
            post_reply(repo, number, f"Claim denied for `{token}`: active `{other_role}` lease until `{cfg_mod.fmt_iso(other_marker['expires'])}`.")
            return 0
        remove_label(repo, number, other_lbl)

    # Check existing claim for this role: renewal vs active conflict vs lazy lease expiry
    takeover_note = ""
    if target_label in labels:
        marker = cfg_mod.latest_claim_marker(comments, role)
        if marker and marker["token"] == token and marker["actor"].lower() == author.lower():
            ttl = int(cfg["lease_minutes"][role])
            expires = now + timedelta(minutes=ttl)
            post_reply(
                repo,
                number,
                f"Renewed `{role}` lease for `{token}` until `{cfg_mod.fmt_iso(expires)}`.\n\n"
                f"<!-- agent-claim:role={role} token={token} actor={author} expires={cfg_mod.fmt_iso(expires)} -->",
            )
            return 0
        if marker and now < marker["expires"]:
            post_reply(
                repo,
                number,
                f"Claim denied for `{token}`: `{marker['token']}` holds active `{role}` lease until `{cfg_mod.fmt_iso(marker['expires'])}`.",
            )
            return 0
        old_tok = marker["token"] if marker else "legacy"
        takeover_note = f" (auto-expired stale lease `{old_tok}`)"

    if role == "implement":
        scope = cfg_mod.parse_touch_scope(item.get("body") or "")
        if conflict := scope_conflict(repo, number, scope, cfg):
            post_reply(repo, number, f"Claim denied for `{token}`: {conflict}.")
            return 0

    ttl = int(cfg["lease_minutes"][role])
    expires = now + timedelta(minutes=ttl)
    if target_label not in labels:
        add_label(repo, number, target_label)
    post_reply(
        repo,
        number,
        f"Claim granted for `{token}` ({role}) to @{author} until `{cfg_mod.fmt_iso(expires)}`{takeover_note}.\n\n"
        f"<!-- agent-claim:role={role} token={token} actor={author} expires={cfg_mod.fmt_iso(expires)} -->",
    )
    if sync_after:
        roadmap_sync.sync_roadmap(repo, cfg)
    return 0


def main() -> int:
    repo = os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY")
    number = os.environ.get("ISSUE")
    author = os.environ.get("AUTHOR", "")
    assoc = os.environ.get("ASSOCIATION", "")
    body = os.environ.get("COMMENT_BODY", "")
    if not repo or not number:
        print("claim_command: REPO and ISSUE env vars required.", file=sys.stderr)
        return 2
    return handle_event(repo, int(number), author, assoc, body)


if __name__ == "__main__":
    raise SystemExit(main())
