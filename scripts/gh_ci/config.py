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
        "scripts/gh_ci/",
        "scripts/ci.py",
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


def pages(repo: str, path: str) -> list[dict[str, Any]]:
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
