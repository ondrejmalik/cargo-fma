#!/usr/bin/env python3
"""Enforce architectural layer dependency rules across workspace crates with a live negative control."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]


def discover_rust_graph(root: Path = ROOT) -> tuple[set[str], list[tuple[str, str]]]:
    """Use Cargo's actual workspace graph, including target-specific/build dependencies."""
    res = subprocess.run(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1",
         "--manifest-path", str(root / "Cargo.toml")],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    meta = json.loads(res.stdout)
    members = set(meta["workspace_members"])
    ws_pkgs = [p for p in meta["packages"] if p["id"] in members]
    ws_names = {p["name"] for p in ws_pkgs}
    if not members or len(ws_names) != len(members):
        raise ValueError("Incomplete Cargo workspace metadata")
    edges: set[tuple[str, str]] = set()
    for pkg in ws_pkgs:
        src = pkg["name"]
        for dep in pkg["dependencies"]:
            if dep["kind"] == "dev":
                continue
            dst = dep["name"]
            if dst in ws_names and dst != src:
                edges.add((src, dst))
    return ws_names, sorted(edges)


def validate_graph(config: dict, edges: list[tuple[str, str]], members: set[str] | None = None) -> list[str]:
    pkg_layer: dict[str, str] = config.get("packages", {})
    rules: dict[str, list[str]] = config.get("rules", {})
    exceptions = {tuple(x) for x in config.get("allowed_exceptions", [])}
    errors: list[str] = []

    for package in sorted(members or set()):
        if package not in pkg_layer or pkg_layer[package] not in rules:
            errors.append(f"unclassified package '{package}' missing valid layer in scripts/layers.json")

    for src, dst in edges:
        if src == dst or (src, dst) in exceptions:
            continue
        if src not in pkg_layer:
            errors.append(f"unclassified package '{src}' missing from scripts/layers.json")
            continue
        if dst not in pkg_layer:
            errors.append(f"unclassified dependency '{dst}' missing from scripts/layers.json")
            continue
        src_layer = pkg_layer[src]
        dst_layer = pkg_layer[dst]
        if dst_layer == "tool" and src_layer != "tool":
            errors.append(f"shipped package '{src}' ({src_layer}) must not depend on tool package '{dst}'")
        elif dst_layer not in rules.get(src_layer, []):
            errors.append(
                f"layer violation: '{src}' ({src_layer}) -> '{dst}' ({dst_layer}); "
                f"'{src_layer}' may only depend on {rules.get(src_layer, [])}"
            )
    return errors


def negative_control() -> bool:
    sample_cfg = {
        "rules": {
            "core": ["core"],
            "platform": ["core", "platform"],
            "product": ["platform", "product"],
            "tool": ["core", "platform", "product", "tool"],
        },
        "packages": {"c": "core", "p": "platform", "app": "product", "t": "tool"},
        "allowed_exceptions": [],
    }
    bad_edges = [("c", "p"), ("app", "c"), ("p", "t")]
    return len(validate_graph(sample_cfg, bad_edges)) == 3


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "scripts/layers.json")
    parser.add_argument("--base", default=None)
    args = parser.parse_args()

    if not negative_control():
        print("check_layers: negative_control() failed to detect synthetic violations!", file=sys.stderr)
        return 1

    if not args.config.exists():
        print("check_layers: required layer configuration is missing.", file=sys.stderr)
        return 1

    try:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        declared = [tuple(e) for e in config.get("declared_edges", [])]
        members, discovered = discover_rust_graph(ROOT)
        edges = sorted(set(declared) | set(discovered))
        errors = validate_graph(config, edges, members)
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        print(f"check_layers: cannot verify workspace graph: {exc}", file=sys.stderr)
        return 1
    for err in errors:
        print(f"check_layers: {err}", file=sys.stderr)
    print(f"check_layers: {len(errors)} violation(s) across {len(edges)} edge(s); negative control passed.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
