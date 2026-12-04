#!/usr/bin/env python3
"""Universal commit-bound B A A B interleaved block benchmark runner and Hodges-Lehmann / Wilcoxon evaluator.

Usage:
    # Run built-in statistical and state-reset verification suite:
    python scripts/bench_baab.py --self-test

    # Compare baseline command A vs candidate command B (8 pairs = 16 blocks in B A A B order):
    python scripts/bench_baab.py \
        --name "csv_parse_1000" \
        --mode stdout --unit ns \
        --profile release \
        --cmd-a "./.local/bench-target-a/release/bench_probe" \
        --cmd-b "./.local/bench-target-b/release/bench_probe" \
        --pairs 8 --samples-per-block 30 --warmup-samples 5 \
        --out benchmarks/latest-baab.json
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import datetime
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import statistics
import subprocess
import sys
import time

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
FENCE = "`" * 3
EVIDENCE_FORMAT = "baab v3"
MAX_ABS_FLOOR_MS = 0.05
MAX_REL_FLOOR = 0.05
NEGLIGIBLE_REL_FLOOR = 0.02
MAX_PAIRS = 100


@dataclass
class AbResult:
    metric: str
    mode: str
    unit: str
    pairs: int
    a_median: float
    b_median: float
    diff: float
    diff_pct: float | None
    ci95: list[float] | None
    confidence: float | None
    noise: float
    first_block_outside_range: bool
    verdict: str
    abs_floor: float
    rel_floor: float
    blocks: list[tuple[str, float]]


def finite(value: float, description: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"nonfinite or invalid {description}")
    return value


def observation(value: float) -> float:
    value = finite(value, "benchmark observation")
    if value < 0:
        raise ValueError("benchmark costs must be nonnegative")
    return value


def validate_measurement(mode: str, unit: str) -> None:
    if mode not in ("stdout", "wall"):
        raise ValueError("measurement mode must be stdout or wall")
    if not isinstance(unit, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9/_.-]*", unit):
        raise ValueError("measurement unit must be an explicit unit token")
    if mode == "wall" and unit != "ms":
        raise ValueError("wall measurement requires unit ms")


def evidence_blocks(res: AbResult) -> list[dict]:
    return [{"arm": arm, "value": value, "mode": res.mode, "unit": res.unit}
            for arm, value in res.blocks]


def decode_blocks(blocks: list[dict], mode: str, unit: str) -> list[tuple[str, float]]:
    validate_measurement(mode, unit)
    if not isinstance(blocks, list) or not 12 <= len(blocks) <= MAX_PAIRS * 2:
        raise ValueError("invalid benchmark blocks")
    result = []
    for block in blocks:
        if not isinstance(block, dict) or set(block) != {"arm", "value", "mode", "unit"}:
            raise ValueError("invalid benchmark block shape")
        if block["mode"] != mode or block["unit"] != unit:
            raise ValueError("benchmark block measurement mode or unit mismatch")
        result.append((block["arm"], observation(block["value"])))
    return result


def validate_floors(unit: str, abs_floor: float | None, rel_floor: float) -> tuple[float, float]:
    maximum_abs = MAX_ABS_FLOOR_MS if unit == "ms" else 0.0
    if abs_floor is None:
        abs_floor = maximum_abs
    if not 0 <= finite(abs_floor, "absolute floor") <= maximum_abs:
        raise ValueError(f"absolute floor must be between 0 and {maximum_abs} for unit {unit}")
    if not 0 <= finite(rel_floor, "relative floor") <= MAX_REL_FLOOR:
        raise ValueError(f"relative floor must be between 0 and {MAX_REL_FLOOR}")
    return abs_floor, rel_floor


def git_meta(base_ref: str = "origin/main") -> tuple[str, str, bool]:
    """Bind evidence to the requested base and actual head; never substitute another ref."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()

    head = git("rev-parse", "HEAD")
    base = git("rev-parse", "--verify", f"{base_ref}^{{commit}}")
    return head, git("merge-base", base, head), bool(git("status", "--porcelain"))


def env_string(profile: str) -> str:
    return f"{platform.system().lower()}-{platform.machine().lower()}-cpu{os.cpu_count() or 0}-{profile}"


def wilcoxon_k_and_confidence(n: int, alpha_two_sided: float = 0.05) -> tuple[int, float] | None:
    """Exact Wilcoxon signed-rank critical rank k (1-indexed) and confidence level for N pairs."""
    if n < 6:
        return None
    max_t = n * (n + 1) // 2
    dp = [0] * (max_t + 1)
    dp[0] = 1
    for rank in range(1, n + 1):
        for s in range(max_t, rank - 1, -1):
            dp[s] += dp[s - rank]
    total = 1 << n
    target_tail = alpha_two_sided / 2.0
    cum = 0
    best_k = 0
    best_tail = 0.0
    for t_val in range(max_t + 1):
        cum += dp[t_val]
        tail = cum / total
        if tail <= target_tail:
            best_k = t_val + 1
            best_tail = tail
        else:
            break
    if best_k == 0:
        return 1, 1.0 - 2.0 * (dp[0] / total)
    return best_k, round(1.0 - 2.0 * best_tail, 4)


def evaluate_baab(
    blocks: list[tuple[str, float]],
    metric: str = "latency",
    unit: str = "ms",
    abs_floor: float | None = None,
    rel_floor: float = MAX_REL_FLOOR,
    *,
    mode: str,
) -> AbResult:
    """Evaluate a sequence of [('B', val), ('A', val), ('A', val), ('B', val), ...] blocks."""
    if not blocks or len(blocks) % 2 != 0:
        raise ValueError("blocks must contain a nonempty sequence of complete pairs")
    validate_measurement(mode, unit)
    abs_floor, rel_floor = validate_floors(unit, abs_floor, rel_floor)
    pairs = len(blocks) // 2
    if pairs > MAX_PAIRS:
        raise ValueError(f"benchmark cannot exceed {MAX_PAIRS} pairs")
    a_vals: list[float] = []
    b_vals: list[float] = []
    pair_diffs: list[float] = []

    for p in range(pairs):
        arm0, v0 = blocks[2 * p]
        arm1, v1 = blocks[2 * p + 1]
        expected = ("B", "A") if p % 2 == 0 else ("A", "B")
        if (arm0, arm1) != expected:
            raise ValueError(f"Pair {p} must follow B A A B order, got {arm0}, {arm1}")
        observation(v0)
        observation(v1)
        a_v = v0 if arm0 == "A" else v1
        b_v = v0 if arm0 == "B" else v1
        a_vals.append(a_v)
        b_vals.append(b_v)
        pair_diffs.append(finite(b_v - a_v, "paired difference"))

    a_med = finite(statistics.median(a_vals), "baseline median")
    b_med = finite(statistics.median(b_vals), "candidate median")

    walsh = sorted(
        finite(pair_diffs[i] + pair_diffs[j], "Walsh sum") / 2.0
        for i in range(pairs)
        for j in range(i, pairs)
    )
    hl_diff = finite(statistics.median(walsh), "Hodges-Lehmann median")
    diff_pct = finite(hl_diff / a_med * 100.0, "percentage difference") if a_med != 0 else None

    same_arm_dists = [
        abs(blocks[i + 1][1] - blocks[i][1])
        for i in range(1, len(blocks) - 1, 2)
        if blocks[i][0] == blocks[i + 1][0]
    ]
    noise = finite(statistics.median(same_arm_dists), "same-arm noise") if same_arm_dists else 0.0

    first_b = blocks[0][1] if blocks[0][0] == "B" else b_vals[0]
    later_b = b_vals[1:]
    first_outside = bool(later_b and (first_b < min(later_b) or first_b > max(later_b)))

    wk = wilcoxon_k_and_confidence(pairs)
    if wk is None:
        return AbResult(
            metric=metric,
            mode=mode,
            unit=unit,
            pairs=pairs,
            a_median=a_med,
            b_median=b_med,
            diff=hl_diff,
            diff_pct=diff_pct,
            ci95=None,
            confidence=None,
            noise=noise,
            first_block_outside_range=first_outside,
            verdict="too_few_pairs",
            abs_floor=abs_floor,
            rel_floor=rel_floor,
            blocks=blocks,
        )

    k, conf = wk
    m = len(walsh)
    ci_low, ci_high = walsh[k - 1], walsh[m - k]

    # Keep negligible distinct from the maintainer's regression margin.
    # A fixed millisecond floor alone could hide a huge relative regression
    # for a fast operation; require both bounds for negligible ms changes.
    relative_tolerance = rel_floor * abs(a_med)
    negligible_relative = min(rel_floor, NEGLIGIBLE_REL_FLOOR) * abs(a_med)
    tolerance = min(abs_floor, negligible_relative) if unit == "ms" else negligible_relative
    interval_extent = max(abs(ci_low), abs(ci_high))
    if interval_extent == 0.0 or interval_extent < tolerance:
        verdict = "negligible"
    elif ci_high < 0.0:
        verdict = "faster"
    elif ci_high <= relative_tolerance:
        # Non-inferiority: the entire confidence interval excludes costs
        # above the allowed relative regression, regardless of time unit.
        verdict = "within-margin"
    elif ci_low > relative_tolerance:
        verdict = "slower"
    else:
        # Uncertainty around the actual policy boundary is not a pass.
        verdict = "inconclusive"

    return AbResult(
        metric=metric,
        mode=mode,
        unit=unit,
        pairs=pairs,
        a_median=a_med,
        b_median=b_med,
        diff=hl_diff,
        diff_pct=diff_pct,
        ci95=[ci_low, ci_high],
        confidence=conf,
        noise=noise,
        first_block_outside_range=first_outside,
        verdict=verdict,
        abs_floor=abs_floor,
        rel_floor=rel_floor,
        blocks=blocks,
    )


def strict_json(text: str):
    def unique_fields(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate measurement field: {key}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"invalid JSON constant: {value}")

    return json.loads(text, object_pairs_hook=unique_fields, parse_constant=invalid_constant)


def measure_one_sample(cmd: str, *, mode: str, unit: str) -> float:
    """Measure only the selected source; stdout requires a final JSON value and unit."""
    validate_measurement(mode, unit)
    args = shlex.split(cmd, posix=(sys.platform != "win32"))
    if mode == "wall":
        t0 = time.perf_counter()
        subprocess.run(args, capture_output=True, check=True)
        return observation((time.perf_counter() - t0) * 1000.0)
    res = subprocess.run(args, capture_output=True, text=True, check=True)
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError("missing benchmark stdout measurement")
    data = strict_json(lines[-1])
    if not isinstance(data, dict) or "value" not in data or data.get("unit") != unit:
        raise ValueError("benchmark stdout requires a numeric value and matching unit")
    return observation(data["value"])


def run_baab_schedule(
    cmd_a: str,
    cmd_b: str,
    pairs: int = 8,
    samples_per_block: int = 15,
    warmup_samples: int = 3,
    *,
    mode: str,
    unit: str,
) -> list[tuple[str, float]]:
    validate_measurement(mode, unit)
    blocks: list[tuple[str, float]] = []
    for p in range(pairs):
        order = ("B", "A") if p % 2 == 0 else ("A", "B")
        for arm in order:
            cmd = cmd_a if arm == "A" else cmd_b
            for _ in range(warmup_samples):
                observation(measure_one_sample(cmd, mode=mode, unit=unit))
            samples = [observation(measure_one_sample(cmd, mode=mode, unit=unit))
                       for _ in range(samples_per_block)]
            blocks.append((arm, finite(statistics.median(samples), "block median")))
    return blocks


def format_markdown_report(
    name: str,
    res: AbResult,
    head_sha: str,
    base_sha: str,
    dirty: bool,
    profile: str,
) -> str:
    ci_str = f"[{res.ci95[0]:+.4f}, {res.ci95[1]:+.4f}]" if res.ci95 else "N/A"
    pct_str = f"{res.diff_pct:+.2f}%" if res.diff_pct is not None else "N/A"
    reset_note = " (WARN: `first_block_outside_range=true`)" if res.first_block_outside_range else ""
    lines = [
        f"### `B A A B` Benchmark Report: `{name}`",
        "",
        "| Metric | Pairs | Baseline `A` (median) | Candidate `B` (median) | Hodges-Lehmann `diff` (`B - A`) | 95% Wilcoxon CI | Same-Arm Noise | Verdict |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | :--- |",
        f"| `{res.metric}` ({res.unit}) | {res.pairs} | `{res.a_median:.4f}` | `{res.b_median:.4f}` | `{res.diff:+.4f}` ({pct_str}) | `{ci_str}` | `{res.noise:.4f}` | **`{res.verdict}`**{reset_note} |",
        "",
        f"{FENCE}baab",
        f"format: {EVIDENCE_FORMAT}",
        f"name: {name}",
        f"base_sha: {base_sha}",
        f"head_sha: {head_sha}",
        f"dirty: {'true' if dirty else 'false'}",
        f"env: {env_string(profile)}",
        f"pairs: {res.pairs}",
        f"metric: {res.metric}",
        f"mode: {res.mode}",
        f"unit: {res.unit}",
        f"abs_floor: {res.abs_floor!r}",
        f"rel_floor: {res.rel_floor!r}",
        f"blocks: {json.dumps(evidence_blocks(res), allow_nan=False, separators=(',', ':'))}",
        f"diff: {res.diff!r} {res.unit}",
        f"ci95: {json.dumps(res.ci95, allow_nan=False)}",
        f"verdict: {res.verdict}",
        FENCE,
    ]
    return "\n".join(lines)


def self_test() -> int:
    drift_blocks: list[tuple[str, float]] = []
    for p in range(8):
        order = ("B", "A") if p % 2 == 0 else ("A", "B")
        for idx, arm in enumerate(order):
            t = 2 * p + idx
            drift_blocks.append((arm, 10.0 + 0.1 * t))
    r_drift = evaluate_baab(drift_blocks, mode="wall")
    assert abs(r_drift.diff) < 1e-9, f"Expected drift cancellation diff=0, got {r_drift.diff}"
    assert r_drift.verdict == "within-margin", f"Expected within-margin, got {r_drift.verdict}"

    reg_blocks: list[tuple[str, float]] = []
    for p in range(8):
        order = ("B", "A") if p % 2 == 0 else ("A", "B")
        for arm in order:
            reg_blocks.append((arm, 10.0 if arm == "A" else 11.5))
    r_reg = evaluate_baab(reg_blocks, mode="wall")
    assert r_reg.verdict == "slower", f"Expected slower, got {r_reg.verdict}"
    assert math.isclose(r_reg.diff, 1.5, abs_tol=1e-6)

    fast_blocks = [(arm, 10.0 if arm == "A" else 8.8) for arm, _ in reg_blocks]
    fast_blocks[0] = ("B", 7.2)
    r_fast = evaluate_baab(fast_blocks, mode="wall")
    assert r_fast.verdict == "faster", f"Expected faster, got {r_fast.verdict}"
    assert r_fast.first_block_outside_range is True

    tiny_regression = [(arm, 0.001 if arm == "A" else 0.002) for arm, _ in reg_blocks]
    assert evaluate_baab(tiny_regression, mode="wall").verdict == "slower"
    bounded = [(arm, 10.0 if arm == "A" else 10.5) for arm, _ in reg_blocks]
    assert evaluate_baab(bounded, mode="wall").verdict == "within-margin"
    try:
        evaluate_baab(reg_blocks, rel_floor=1.0, mode="wall")
    except ValueError:
        pass
    else:
        raise AssertionError("relaxed threshold incorrectly accepted")
    print("bench_baab: self-test passed (drift cancellation, Wilcoxon CI, slower/faster verdicts, state-reset check, threshold guard).")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run built-in statistical verification")
    parser.add_argument("--name", default="hot_path")
    parser.add_argument("--metric", default="latency")
    parser.add_argument("--mode", choices=("stdout", "wall"), help="Shared measurement source for both arms")
    parser.add_argument("--unit", help="Shared unit; wall requires ms; stdout JSON must declare this unit")
    parser.add_argument("--profile", default="release", help="Build profile used for both arms (e.g. release)")
    parser.add_argument("--base", default="origin/main", help="Git ref for baseline arm A")
    parser.add_argument("--cmd-a", help="Baseline A command")
    parser.add_argument("--cmd-b", help="Candidate B command")
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--samples-per-block", type=int, default=15)
    parser.add_argument("--warmup-samples", type=int, default=3)
    parser.add_argument("--abs-floor", type=float, default=None, help="Tighten negligible absolute tolerance (max 0.05 ms; zero for other units)")
    parser.add_argument("--rel-floor", type=float, default=MAX_REL_FLOOR, help="Tighten relative regression margin (max 0.05)")
    parser.add_argument("--allow-slower", action="store_true", help="Set only when perf-override-approved is present")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if not args.cmd_a or not args.cmd_b:
        parser.error("--cmd-a and --cmd-b are required unless --self-test is used")
    if not 6 <= args.pairs <= MAX_PAIRS or args.samples_per_block < 1 or args.warmup_samples < 0:
        parser.error("Require at least six pairs, a positive block size, and nonnegative warmup")
    try:
        validate_measurement(args.mode, args.unit)
        args.abs_floor, args.rel_floor = validate_floors(args.unit, args.abs_floor, args.rel_floor)
    except ValueError as error:
        parser.error(str(error))

    head_sha, base_sha, dirty = git_meta(args.base)
    try:
        blocks = run_baab_schedule(
            args.cmd_a,
            args.cmd_b,
            pairs=args.pairs,
            samples_per_block=args.samples_per_block,
            warmup_samples=args.warmup_samples,
            mode=args.mode,
            unit=args.unit,
        )
    except (ValueError, OverflowError, subprocess.SubprocessError, OSError) as error:
        print(f"Benchmark measurement failed: {error}", file=sys.stderr)
        return 1
    res = evaluate_baab(
        blocks,
        metric=args.metric,
        unit=args.unit,
        abs_floor=args.abs_floor,
        rel_floor=args.rel_floor,
        mode=args.mode,
    )
    final_head, final_base, final_dirty = git_meta(args.base)
    dirty = dirty or final_dirty or final_head != head_sha or final_base != base_sha
    md = format_markdown_report(
        args.name, res, head_sha=head_sha, base_sha=base_sha, dirty=dirty, profile=args.profile
    )
    print(md)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "agent-baab-benchmark-report",
            "version": 4,
            "name": args.name,
            "base_sha": base_sha,
            "head_sha": head_sha,
            "dirty": dirty,
            "profile": args.profile,
            "mode": res.mode,
            "unit": res.unit,
            "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "hardware": {
                "os": platform.system().lower(),
                "arch": platform.machine(),
                "cpu_count": os.cpu_count(),
                "env": env_string(args.profile),
            },
            "blocks": evidence_blocks(res),
            "ab": asdict(res),
        }
        args.out.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    if dirty:
        print("Benchmark evidence invalid: dirty tree or revision changed during measurement.", file=sys.stderr)
        return 1
    if res.verdict == "inconclusive":
        print("Benchmark inconclusive: collect additional representative evidence; no performance pass.", file=sys.stderr)
        return 1
    if res.verdict == "slower" and not args.allow_slower:
        print(
            "\n::error::B A A B benchmark detected a statistically significant regression beyond the allowed margin (verdict: slower). "
            "Optimize the hot path or follow the Intentional Overhead Protocol and obtain 'perf-override-approved'.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
