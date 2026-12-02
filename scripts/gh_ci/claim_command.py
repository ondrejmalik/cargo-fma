#!/usr/bin/env python3
"""Lease-based ClaimBot with automatic lazy expiry on takeover."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
from datetime import timedelta
import json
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
BOT = "github-actions[bot]"
PREFIX = "🤖 Agent: ClaimBot | "
RECEIPT_RE = re.compile(r"\n<!-- agent-command-receipt:(\d+) -->$")
INTENT_RE = re.compile(r"\n<!-- agent-command-intent:(\d+):([A-Za-z0-9+/=]+) -->$")
SESSION_RE = re.compile(r"(?im)^(?:Implementation\s+|Fix\s+)?Session:\s*`?([A-Za-z0-9_.:-]{4,80})`?\s*$")
FIX_SESSION_RE = re.compile(r"(?im)^Fix\s+Session:\s*`?([A-Za-z0-9_.:-]{4,80})`?\s*$")


@dataclass
class ClaimPlan:
    add: list[str] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)
    reply: list[str] = field(default_factory=list)
    author: str = ""
    command_body: str = ""


def trusted_reply(comment: dict[str, Any]) -> bool:
    return (
        (comment.get("user") or {}).get("login") == BOT
        and (comment.get("body") or "").startswith(PREFIX)
    )


def current_marker(comments: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    """Malformed or missing receipts cannot authorize takeover or release."""
    for comment in sorted(comments, key=lambda value: value.get("id", 0), reverse=True):
        if not trusted_reply(comment):
            continue
        body = comment["body"]
        if body.startswith(PREFIX + "Owner force-unclaimed") or f"Released `{role}` claim" in body:
            return None
        try:
            marker = cfg_mod.latest_claim_marker([comment], role)
        except (ValueError, TypeError):
            return None
        if marker:
            if marker["expires"].tzinfo is None:
                return None
            match = re.search(r"(?m)^<!-- agent-claim-head:([0-9a-f]{40}) -->$", body)
            marker["head"] = match[1] if match else None
            return marker
    return None


def parse_command(body: str) -> tuple[str, str | None] | None:
    matches = list(CMD_RE.finditer(body or ""))
    if len(matches) != 1:
        return None
    match = matches[0]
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
    cfg_mod.api(repo, f"issues/{number}/comments", method="POST", fields={"body": PREFIX + message})


def add_label(repo: str, number: int, label: str) -> None:
    cfg_mod.api(repo, f"issues/{number}/labels", method="POST", fields={"labels": [label]})


def remove_label(repo: str, number: int, label: str) -> None:
    if label in cfg_mod.label_names(cfg_mod.api(repo, f"issues/{number}")):
        cfg_mod.api(repo, f"issues/{number}/labels/{quote(label, safe='')}", method="DELETE")


def active_roadmap(repo: str, cfg: dict[str, Any]) -> tuple[str | None, int | None]:
    labels_q = quote(",".join(cfg["roadmap_labels"]), safe=",")
    boards = [
        i for i in cfg_mod.pages(repo, f"issues?state=open&labels={labels_q}")
        if "pull_request" not in i
    ]
    if len(boards) != 1:
        return None, None
    matches = re.findall(r"(?m)^\*\*Stage Gate:\*\*\s*`([^`]+)`\s*$", boards[0].get("body") or "")
    milestone_data = boards[0].get("milestone") or {}
    milestone = milestone_data.get("number")
    if len(matches) != 1 or not isinstance(milestone, int) or milestone_data.get("state") != "open":
        return None, None
    if cfg_mod.pages(repo, f"issues?state=open&milestone={milestone}&labels={quote(cfg['stage_gate_label'], safe='')}"):
        return "awaiting-human-review", milestone
    return matches[0], milestone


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
        marker = current_marker(comments, "implement")
        if marker and now >= marker["expires"] and linked_open_pr(repo, int(other["number"])) is None:
            continue
        other_scope = cfg_mod.parse_touch_scope(other.get("body") or "")
        if not other_scope:
            return f"Active issue #{other['number']} has no valid Touch Scope"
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


def plan_event(
    repo: str,
    number: int,
    author: str,
    association: str,
    comment_body: str,
    cfg: dict[str, Any],
    plan: ClaimPlan,
    *,
    provisional_labels: set[str] | None = None,
) -> int:
    def post_reply(_repo: str, _number: int, message: str) -> None:
        plan.reply.append(message)

    def add_label(_repo: str, _number: int, label: str) -> None:
        plan.add.append(label)

    def remove_label(_repo: str, _number: int, label: str) -> None:
        plan.remove.append(label)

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

    labels = cfg_mod.label_names(item) - (provisional_labels or set())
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
        return 0

    if cmd == "unclaim":
        released = False
        for role, lbl in claim_labels.items():
            if lbl not in labels:
                continue
            marker = current_marker(comments, role)
            if marker and marker["token"] == token and marker["actor"].lower() == author.lower():
                remove_label(repo, number, lbl)
                post_reply(repo, number, f"Released `{role}` claim for `{token}`.")
                released = True
        if not released:
            post_reply(repo, number, f"Unclaim ignored for `{token}`: no matching active claim.")
        return 0

    role = ROLE_BY_CMD[cmd]
    target_label = claim_labels[role]
    is_pr = "pull_request" in item
    if is_pr != (role != "implement"):
        post_reply(repo, number, f"Claim denied for `{token}`: `/{cmd}` does not match item type.")
        return 0

    blocked = {cfg["human_review_label"], cfg["stage_gate_label"], cfg["backlog_label"], cfg["planned_label"], "blocked", "not claimable", "tracker"} | set(cfg["roadmap_labels"])
    if labels & blocked:
        post_reply(repo, number, f"Claim denied for `{token}`: item has blocking label(s).")
        return 0

    gate, milestone = active_roadmap(repo, cfg)
    if gate != "active":
        post_reply(repo, number, f"Claim denied for `{token}`: Roadmap stage gate is `{gate or 'missing'}`.")
        return 0

    # Role-specific preconditions
    if role == "implement":
        if ((item.get("milestone") or {}).get("number") != milestone
                or cfg["scope_approved_label"] not in labels
                or not cfg_mod.parse_touch_scope(item.get("body") or "")):
            post_reply(repo, number, f"Claim denied for `{token}`: missing active milestone, approved scope or valid Touch Scope.")
            return 0
        if cfg["ready_label"] not in labels:
            post_reply(repo, number, f"Claim denied for `{token}`: issue is not labeled `{cfg['ready_label']}`.")
            return 0
        if (open_pr := linked_open_pr(repo, number)) is not None:
            post_reply(repo, number, f"Claim denied for `{token}`: linked open PR #{open_pr} already exists.")
            return 0
        unmet = []
        for dep in cfg_mod.parse_dependencies(item.get("body") or ""):
            if dep == number:
                unmet.append(f"#{dep}")
                continue
            dep_item = cfg_mod.api(repo, f"issues/{dep}")
            if not dep_item or dep_item.get("state") != "closed" or dep_item.get("state_reason") != "completed":
                unmet.append(f"#{dep}")
        if unmet:
            post_reply(repo, number, f"Claim denied for `{token}`: blocked by open dependency or non-completed dependency {', '.join(unmet)}.")
            return 0
    else:
        pr = cfg_mod.api(repo, f"pulls/{number}")
        if (pr.get("state") != "open" or pr.get("draft") is not False
                or (pr.get("base") or {}).get("ref") != "main"):
            post_reply(repo, number, f"Claim denied for `{token}`: PR is not an open non-draft PR targeting main.")
            return 0
        needed = cfg["review_label"] if role == "review" else cfg["changes_requested_label"]
        if needed not in labels:
            post_reply(repo, number, f"Claim denied for `{token}`: PR is not labeled `{needed}`.")
            return 0
        linked = {int(m.group(1)) for m in cfg_mod.CLOSING_ISSUE_RE.finditer(pr.get("body") or "")}
        if len(linked) != 1:
            post_reply(repo, number, f"Claim denied for `{token}`: PR must link exactly one active issue.")
            return 0
        linked_item = cfg_mod.api(repo, f"issues/{next(iter(linked))}")
        if (not linked_item or linked_item.get("state") != "open"
                or "pull_request" in linked_item
                or (linked_item.get("milestone") or {}).get("number") != milestone
                or cfg["scope_approved_label"] not in cfg_mod.label_names(linked_item)
                or cfg["ready_label"] not in cfg_mod.label_names(linked_item)
                or bool(blocked & cfg_mod.label_names(linked_item))
                or ((item.get("milestone") or {}).get("number") not in {None, milestone})):
            post_reply(repo, number, f"Claim denied for `{token}`: linked issue is not approved active milestone work.")
            return 0
        head = (pr.get("head") or {}).get("sha", "")
        if not re.fullmatch(r"[0-9a-f]{40}", head):
            post_reply(repo, number, f"Claim denied for `{token}`: PR head is unavailable.")
            return 0
        sessions = SESSION_RE.findall(pr.get("body") or "")
        if role == "review":
            if not sessions:
                post_reply(repo, number, f"Claim denied for `{token}`: PR author session is unavailable.")
                return 0
            for comment in comments:
                sessions.extend(FIX_SESSION_RE.findall(comment.get("body") or ""))
            if token.lower() in {session.lower() for session in sessions}:
                post_reply(repo, number, f"Claim denied for `{token}`: review session must be independent.")
                return 0

    head_marker = f"\n<!-- agent-claim-head:{head} -->" if is_pr else ""

    if role == "implement":
        scope = cfg_mod.parse_touch_scope(item.get("body") or "")
        if conflict := scope_conflict(repo, number, scope, cfg):
            post_reply(repo, number, f"Claim denied for `{token}`: {conflict}.")
            return 0

    # Check if another role holds a non-expired claim
    expired_labels = []
    for other_role, other_lbl in claim_labels.items():
        if other_role == role or other_lbl not in labels:
            continue
        other_marker = current_marker(comments, other_role)
        if not other_marker or now < other_marker["expires"]:
            post_reply(repo, number, f"Claim denied for `{token}`: active or unproven `{other_role}` lease.")
            return 0
        expired_labels.append(other_lbl)

    # Check existing claim for this role: renewal vs active conflict vs lazy lease expiry
    takeover_note = ""
    if target_label in labels:
        marker = current_marker(comments, role)
        if not marker:
            post_reply(repo, number, f"Claim denied for `{token}`: existing lease has no trusted receipt; owner must release it.")
            return 0
        if marker and marker["token"] == token and marker["actor"].lower() == author.lower():
            if is_pr and marker.get("head") != head:
                post_reply(repo, number, f"Claim denied for `{token}`: PR head changed; release the old lease before claiming the new head.")
                return 0
            ttl = int(cfg["lease_minutes"][role])
            expires = now + timedelta(minutes=ttl)
            post_reply(
                repo,
                number,
                f"Renewed `{role}` lease for `{token}` until `{cfg_mod.fmt_iso(expires)}`.\n\n"
                f"<!-- agent-claim:role={role} token={token} actor={author} expires={cfg_mod.fmt_iso(expires)} -->{head_marker}",
            )
            return 0
        if marker and now < marker["expires"]:
            post_reply(
                repo,
                number,
                f"Claim denied for `{token}`: `{marker['token']}` holds active `{role}` lease until `{cfg_mod.fmt_iso(marker['expires'])}`.",
            )
            return 0
        old_tok = marker["token"]
        takeover_note = f" (auto-expired stale lease `{old_tok}`)"

    ttl = int(cfg["lease_minutes"][role])
    expires = now + timedelta(minutes=ttl)
    for label in expired_labels:
        remove_label(repo, number, label)
    if target_label not in labels:
        add_label(repo, number, target_label)
    post_reply(
        repo,
        number,
        f"Claim granted for `{token}` ({role}) to @{author} until `{cfg_mod.fmt_iso(expires)}`{takeover_note}.\n\n"
        f"<!-- agent-claim:role={role} token={token} actor={author} expires={cfg_mod.fmt_iso(expires)} -->{head_marker}",
    )
    return 0


def handle_event(
    repo: str,
    number: int,
    author: str,
    association: str,
    comment_body: str,
    cfg: dict[str, Any] | None = None,
    *,
    sync_after: bool = True,
    command_id: int | None = None,
) -> int:
    """Journal intended label changes before applying them; replay only unfinished intents."""
    cfg = cfg or cfg_mod.load_config()
    plan = ClaimPlan()
    existing = None
    if command_id is not None:
        for comment in cfg_mod.pages(repo, f"issues/{number}/comments"):
            if not trusted_reply(comment):
                continue
            body = comment["body"]
            receipt = RECEIPT_RE.search(body)
            if receipt and int(receipt[1]) == command_id:
                return 0
            intent = INTENT_RE.search(body)
            if intent and int(intent[1]) == command_id:
                existing = ClaimPlan(**json.loads(base64.b64decode(intent[2], validate=True)))
    if existing is not None:
        plan = existing
        # A pending grant may have added its label just before a runner died.
        # Revalidate against live state, excluding that provisional label. An
        # edited/deleted command or revoked actor cannot acquire a lease.
        parsed = parse_command(comment_body)
        if (existing.author != author or existing.command_body != comment_body
                or association not in ALLOWED_ASSOCIATIONS or not parsed):
            plan = ClaimPlan(remove=existing.add, reply=["Pending command cancelled: original request is no longer authorized."])
        elif parsed[0] in ROLE_BY_CMD:
            fresh = ClaimPlan()
            plan_event(repo, number, author, association, comment_body, cfg, fresh,
                       provisional_labels=set(existing.add))
            old_head = re.search(r"(?m)^<!-- agent-claim-head:([0-9a-f]{40}) -->$", "\n".join(existing.reply))
            new_head = re.search(r"(?m)^<!-- agent-claim-head:([0-9a-f]{40}) -->$", "\n".join(fresh.reply))
            if old_head and (not new_head or new_head[1] != old_head[1]):
                plan = ClaimPlan(remove=existing.add, reply=["Pending claim denied: PR head or eligibility changed; submit a new command."])
            elif not any("<!-- agent-claim:" in reply for reply in fresh.reply):
                plan = ClaimPlan(remove=existing.add, reply=fresh.reply)
            else:
                plan = fresh
        elif parsed[0] == "force-unclaim" and association != "OWNER":
            plan = ClaimPlan(reply=["Pending force-unclaim cancelled: repository owner only."])
    else:
        plan_event(repo, number, author, association, comment_body, cfg, plan)
        if not plan.reply:
            return 0
        if command_id is not None and (plan.add or plan.remove):
            plan.author = author
            plan.command_body = comment_body
            payload = base64.b64encode(json.dumps(vars(plan)).encode()).decode("ascii")
            post_reply(repo, number, f"Pending command {command_id}.\n<!-- agent-command-intent:{command_id}:{payload} -->")
    for label in plan.remove:
        remove_label(repo, number, label)
    for label in plan.add:
        add_label(repo, number, label)
    reply = "\n\n".join(plan.reply)
    if command_id is not None:
        reply += f"\n<!-- agent-command-receipt:{command_id} -->"
    post_reply(repo, number, reply)
    if sync_after:
        roadmap_sync.sync_roadmap(repo, cfg)
    return 0


def sweep_commands(repo: str, cfg: dict[str, Any] | None = None) -> int:
    """Drain commands in immutable comment-ID order, including closed issues and PRs."""
    cfg = cfg or cfg_mod.load_config()
    comments = cfg_mod.pages(repo, "issues/comments?sort=created&direction=asc")
    completed = set()
    pending = {}
    requests = {}
    for comment in comments:
        if trusted_reply(comment):
            if match := RECEIPT_RE.search(comment["body"]):
                completed.add(int(match[1]))
            elif match := INTENT_RE.search(comment["body"]):
                pending[int(match[1])] = comment
        elif parse_command(comment.get("body") or ""):
            requests[comment["id"]] = comment
    for command_id in sorted((set(requests) | set(pending)) - completed):
        comment = requests.get(command_id)
        # Pending intents survive even if the original command was deleted.
        source = comment or pending[command_id]
        url = source.get("issue_url", "")
        match = re.fullmatch(r"https://api\.github\.com/repos/" + re.escape(repo) + r"/issues/(\d+)", url, re.I)
        if not match:
            raise RuntimeError(f"Claim command {command_id} has invalid issue URL")
        number = int(match[1])
        if comment is None:
            handle_event(repo, number, "", "", "", cfg, sync_after=False, command_id=command_id)
            continue
        author = (comment.get("user") or {}).get("login", "")
        association = comment.get("author_association", "")
        authorized = association in ALLOWED_ASSOCIATIONS and bool(re.fullmatch(r"[A-Za-z0-9-]+", author))
        if not authorized and command_id not in pending:
            continue
        if not comment.get("created_at") or comment["created_at"] != comment.get("updated_at"):
            authorized = False
        # author_association reflects historical context; check current write authority.
        if authorized:
            try:
                access = cfg_mod.api(repo, f"collaborators/{quote(author, safe='')}/permission")
            except RuntimeError as error:
                if "HTTP 404" not in str(error):
                    raise
                access = None
            authorized = bool(access and access.get("permission") in {"write", "maintain", "admin"})
            if association == "OWNER" and authorized and access.get("permission") != "admin":
                association = "COLLABORATOR"
        if not authorized and command_id not in pending:
            post_reply(repo, number, f"Command denied: edited request or no current write permission.\n<!-- agent-command-receipt:{command_id} -->")
            continue
        handle_event(repo, number, author, association if authorized else "", comment["body"], cfg,
                     sync_after=False, command_id=command_id)
    # Even if the previous sweep died after posting its last receipt, refresh the board.
    roadmap_sync.sync_roadmap(repo, cfg)
    return 0


def main() -> int:
    repo = os.environ.get("REPO") or os.environ.get("GITHUB_REPOSITORY")
    if not repo:
        print("claim_command: REPO env var required.", file=sys.stderr)
        return 2
    return sweep_commands(repo)


if __name__ == "__main__":
    raise SystemExit(main())
