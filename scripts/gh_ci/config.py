#!/usr/bin/env python3
"""Portable config loader, GitHub CLI JSON helpers, and state-marker parsers."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any
from urllib.parse import parse_qs

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / ".github" / "agent-governance.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "roadmap_labels": ["roadmap", "stage:active"],
    "stage_gate_label": "stage-gate",
    "human_review_label": "needs-human",
    "ready_label": "ready",
    "planned_label": "planned",
    "backlog_label": "backlog",
    "backlog_tracker_labels": ["backlog", "tracker", "not claimable"],
    "scope_approved_label": "scope:approved",
    "verified_label": "agent-verified",
    "review_label": "needs-review",
    "changes_requested_label": "changes-requested",
    "claim_labels": {
        "implement": "in-progress",
        "review": "review-in-progress",
        "fix": "fix-in-progress",
    },
    "lease_minutes": {
        "implement": 120,
        "review": 45,
        "fix": 120,
    },
    "required_checks": ["verify", "pr-check"],
    "protected_paths": [
        ".github/",
        "AGENTS.md",
        "GOALS.md",
        "Jenkinsfile",
        "rust-toolchain.toml",
        "scripts/",
        "tests/data/ratchet-baseline.json",
        "Cargo.toml",
        "docs/ARCHITECTURE_RULES.md",
        "docs/GOVERNANCE.md",
        "CONTRIBUTING.md",
    ],
    "freeze_milestone_scope": True,
    "requeue_behind_branch": True,
    "auto_merge_enabled": True,
}

CLAIM_MARKER_RE = re.compile(
    r"<!--\s*agent-claim:role=(\w+)\s+token=(\S+)\s+actor=(\S+)\s+expires=(\S+)\s*-->"
)
TOUCH_SCOPE_HEADING_RE = re.compile(r"(?im)^#{2,3}\s*Touch Scope\b")
DEPENDS_HEADING_RE = re.compile(r"(?im)^#{2,3}\s*Depends On\b")
DEPENDS_INLINE_RE = re.compile(r"(?im)^(?:\*\*|-\s*)?Depends On(?:\*\*)?:\s*(.+)$")
CLOSING_ISSUE_RE = re.compile(r"(?i)\b(?:close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+#(\d+)\b")


def load_config(path: Path | None = None) -> dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    target = path or CONFIG_PATH
    if target.is_file():
        loaded = json.loads(target.read_text(encoding="utf-8"))
        for key, value in loaded.items():
            if isinstance(value, dict) and isinstance(cfg.get(key), dict):
                cfg[key].update(value)
            else:
                cfg[key] = value
    return cfg


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def fmt_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def gh(*args: str, check: bool = True) -> str:
    res = subprocess.run(
        ["gh", *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and res.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed ({res.returncode}): {res.stderr.strip()}")
    return res.stdout


def api(repo: str, path: str, *, method: str = "GET", fields: dict[str, Any] | None = None) -> Any:
    cmd = ["api", "--method", method, f"repos/{repo}/{path.lstrip('/')}"]
    for key, val in (fields or {}).items():
        if isinstance(val, bool):
            cmd.extend(["-F", f"{key}={'true' if val else 'false'}"])
        elif isinstance(val, int):
            cmd.extend(["-F", f"{key}={val}"])
        elif isinstance(val, list):
            for item in val:
                cmd.extend(["-f", f"{key}[]={item}"])
        elif val is None:
            cmd.extend(["-F", f"{key}=null"])
        else:
            cmd.extend(["-f", f"{key}={val}"])
    raw = gh(*cmd)
    return json.loads(raw) if raw.strip() else None


def issue_pages(repo: str, query_string: str) -> list[dict[str, Any]]:
    """List repository issues through GraphQL; filter labels and milestones locally.

    REST issue collections can omit live issues that are visible individually.
    Never let a malformed or incomplete GraphQL response mean an empty queue.
    """
    filters = parse_qs(query_string, keep_blank_values=True, strict_parsing=True)
    if set(filters) - {"state", "labels", "milestone"} or any(len(v) != 1 for v in filters.values()):
        raise ValueError(f"Unsupported issue collection filters: {query_string}")
    state = filters.get("state", ["open"])[0]
    if state not in {"open", "closed", "all"}:
        raise ValueError(f"Unsupported issue state: {state}")
    labels = set(filters["labels"][0].split(",")) if "labels" in filters else set()
    if "" in labels:
        raise ValueError("Empty issue label filter")
    milestone = int(filters["milestone"][0]) if "milestone" in filters else None
    owner, name = repo.split("/")
    states = "OPEN,CLOSED" if state == "all" else state.upper()
    query = (
        "query($owner:String!,$name:String!,$cursor:String){"
        "repository(owner:$owner,name:$name){"
        f"issues(first:100,after:$cursor,states:[{states}],orderBy:{{field:CREATED_AT,direction:ASC}}){{"
        "totalCount pageInfo{hasNextPage endCursor} "
        "nodes{number title body state milestone{number title state} "
        "labels(first:100){totalCount pageInfo{hasNextPage} nodes{name}}}}}}"
    )
    cursor: str | None = None
    seen_cursors: set[str] = set()
    seen_numbers: set[int] = set()
    expected_count: int | None = None
    result: list[dict[str, Any]] = []
    while True:
        cmd = ["api", "graphql", "-f", f"query={query}", "-f", f"owner={owner}", "-f", f"name={name}"]
        if cursor is not None:
            cmd.extend(["-f", f"cursor={cursor}"])
        response = json.loads(gh(*cmd))
        if response.get("errors"):
            raise RuntimeError("GraphQL issue listing returned errors")
        try:
            connection = response["data"]["repository"]["issues"]
            count = connection["totalCount"]
            page = connection["pageInfo"]
            nodes = connection["nodes"]
            if type(count) is not int or count < 0 or not isinstance(nodes, list):
                raise ValueError("invalid issue connection")
            if expected_count is None:
                expected_count = count
            if count != expected_count or type(page["hasNextPage"]) is not bool:
                raise ValueError("issue connection changed during pagination")
            for node in nodes:
                number = node["number"]
                if type(number) is not int or number <= 0 or number in seen_numbers:
                    raise ValueError("invalid or duplicate issue number")
                seen_numbers.add(number)
                node_state = node["state"].lower()
                if node_state not in {"open", "closed"} or (state != "all" and node_state != state):
                    raise ValueError("unexpected issue state")
                label_connection = node["labels"]
                names = [entry["name"] for entry in label_connection["nodes"]]
                if (label_connection["pageInfo"]["hasNextPage"] is not False
                        or label_connection["totalCount"] != len(names)
                        or any(not isinstance(n, str) or not n for n in names)
                        or len(set(names)) != len(names)):
                    raise ValueError("incomplete issue labels")
                ms = node["milestone"]
                if ms is not None:
                    ms = {"number": ms["number"], "title": ms["title"], "state": ms["state"].lower()}
                    if type(ms["number"]) is not int or ms["state"] not in {"open", "closed"}:
                        raise ValueError("invalid milestone")
                if not isinstance(node["title"], str) or not isinstance(node["body"], str):
                    raise ValueError("invalid issue text")
                if labels <= set(names) and (milestone is None or (ms and ms["number"] == milestone)):
                    result.append({"number": number, "title": node["title"], "body": node["body"],
                                   "state": node_state, "milestone": ms,
                                   "labels": [{"name": n} for n in names]})
            if not page["hasNextPage"]:
                if len(seen_numbers) != expected_count:
                    raise ValueError("incomplete issue connection")
                return result
            cursor = page["endCursor"]
            if not isinstance(cursor, str) or not cursor or cursor in seen_cursors or not nodes:
                raise ValueError("invalid pagination cursor")
            seen_cursors.add(cursor)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise RuntimeError(f"Incomplete GraphQL issue listing: {error}") from error


def pages(repo: str, path: str) -> list[dict[str, Any]]:
    if path.lstrip("/").startswith("issues?"):
        return issue_pages(repo, path.lstrip("/").split("?", 1)[1])
    sep = "&" if "?" in path else "?"
    raw = gh("api", "--paginate", "--slurp", f"repos/{repo}/{path.lstrip('/')}{sep}per_page=100")
    data = json.loads(raw) if raw.strip() else []
    out: list[dict[str, Any]] = []
    for chunk in data:
        if isinstance(chunk, list):
            out.extend(chunk)
        elif isinstance(chunk, dict):
            out.append(chunk)
    return out


def label_names(item: dict[str, Any]) -> set[str]:
    return {lbl["name"] for lbl in item.get("labels") or []}


def parse_touch_scope(body: str) -> set[str]:
    lines = (body or "").splitlines()
    in_section = False
    paths: set[str] = set()
    for line in lines:
        if TOUCH_SCOPE_HEADING_RE.match(line.strip()):
            in_section = True
            continue
        if in_section:
            if line.strip().startswith("#"):
                break
            for token in re.findall(r"`([^`]+)`", line):
                norm = token.strip().replace("\\", "/").lstrip("./")
                if "/" in norm or "." in norm:
                    paths.add(norm)
    # Also support single-line `Touch Scope: `path1`, `path2`` format
    if not paths:
        for m in re.finditer(r"(?im)^(?:\*\*|-\s*)?Touch Scope(?:\*\*)?:\s*(.+)$", body or ""):
            for token in re.findall(r"`([^`]+)`", m.group(1)):
                norm = token.strip().replace("\\", "/").lstrip("./")
                if "/" in norm or "." in norm:
                    paths.add(norm)
    return paths


def parse_dependencies(body: str) -> list[int]:
    """Parse `Depends On: #80, #84` or `### Depends On` issue references."""
    deps: list[int] = []
    seen: set[int] = set()

    def add_from(text: str) -> None:
        for m in re.finditer(r"#(\d+)\b", text):
            num = int(m.group(1))
            if num not in seen:
                seen.add(num)
                deps.append(num)

    for m in DEPENDS_INLINE_RE.finditer(body or ""):
        add_from(m.group(1))

    in_section = False
    for line in (body or "").splitlines():
        if DEPENDS_HEADING_RE.match(line.strip()):
            in_section = True
            continue
        if in_section:
            if line.strip().startswith("#"):
                break
            add_from(line)
    return deps


def scopes_overlap(a: set[str], b: set[str]) -> set[str]:
    hits: set[str] = set()
    for pa in a:
        pa_dir = pa.rstrip("/") + "/"
        for pb in b:
            pb_dir = pb.rstrip("/") + "/"
            if pa == pb or pa.startswith(pb_dir) or pb.startswith(pa_dir):
                hits.add(pa if len(pa) >= len(pb) else pb)
    return hits


def latest_claim_marker(comments: list[dict[str, Any]], role: str) -> dict[str, Any] | None:
    for comment in reversed(comments):
        user = (comment.get("user") or {}).get("login", "")
        if user != "github-actions[bot]":
            continue
        match = CLAIM_MARKER_RE.search(comment.get("body") or "")
        if match and match.group(1) == role:
            return {
                "role": match.group(1),
                "token": match.group(2),
                "actor": match.group(3),
                "expires": parse_iso(match.group(4)),
                "comment_id": comment.get("id"),
            }
    return None


def is_protected_path(path: str, protected_paths: list[str]) -> bool:
    norm = path.replace("\\", "/").lstrip("./")
    for pattern in protected_paths:
        pat = pattern.replace("\\", "/").lstrip("./")
        if pat.endswith("/"):
            if norm.startswith(pat):
                return True
        elif norm == pat:
            return True
    return False
