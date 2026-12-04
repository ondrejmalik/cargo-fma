#!/usr/bin/env python3
"""Unit tests and negative controls for PR, layer, overlap, and ratchet governance scripts."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.check_layers import negative_control as layers_negative_control  # noqa: E402
from scripts.gh_ci import claim_command, diff_size  # noqa: E402
from scripts.gh_ci.diff_size import DiffSize  # noqa: E402
from scripts.gh_ci.overlap_note import extract_modified_functions  # noqa: E402
from scripts.gh_ci.pr_check import FENCE, PrContext, validate_pr  # noqa: E402
from scripts.gh_ci.pr_labels import parse_checked_kinds  # noqa: E402
from scripts.ratchet_gate import count_unsafe_in_source, negative_control as ratchet_negative_control  # noqa: E402
from scripts.pr_ready import needs_flake_reruns  # noqa: E402
from scripts import pr_ready  # noqa: E402
from scripts.batch_integrate import required_checks_pass, touches_protected  # noqa: E402
from scripts import bench_baab, check_layers  # noqa: E402

HEAD = "1234567890abcdef1234567890abcdef12345678"


def make_valid_body(
    commit: str = HEAD,
    dirty: str = "false",
    net_loc: int = 240,
    other_loc: int = 18,
    not_tested: str = "Live AMDuProf hardware counters were not run on this runner.",
    extra: str = "",
) -> str:
    return f"""
## Summary
Closes #42
Session: worker-session-01
Goal: G-07

- Implements deterministic Zen 2 pack bin-packing validation.

## Verification
- Ran: `python scripts/pr_ready.py` (48 passed, 0 failed, 0 skipped).
- Not tested: {not_tested}

## Evidence
{FENCE}pr-ready
format: pr-ready v3
commit: {commit}
base: abcdef1234567890abcdef1234567890abcdef12
dirty: {dirty}
env: windows-amd64-py3.13-cpu12
files_changed: 3
net_prod_loc: {net_loc}
non_prod_loc: {other_loc}
moved_loc: 0
lockfile: PASS
hygiene: PASS
layers: PASS
lint: PASS
tests: PASS
headless: PASS
ratchet: PASS
flake_3x: PASS
overall: PASS
{FENCE}
{extra}

## AI use
🤖 Agent: Worker | Gemini 4 Neon via CLI: implemented pack bin-packer and unit tests.
"""


class PrCheckTests(unittest.TestCase):
    def test_valid_standard_pr_passes(self) -> None:
        ctx = PrContext(
            body=make_valid_body(),
            head_sha=HEAD,
            changed_files=["crates/zen2top-core/src/packs.rs"],
            labels={"goal:v0.1-foundation"},
            diff=DiffSize(240, 18, 0, (), ()),
        )
        self.assertEqual(validate_pr(ctx), [])

    def test_rejects_stale_commit_sha(self) -> None:
        ctx = PrContext(
            body=make_valid_body(commit="deadbeef" * 5),
            head_sha=HEAD,
            changed_files=["crates/zen2top-core/src/packs.rs"],
            labels=set(),
            diff=DiffSize(240, 18, 0, (), ()),
        )
        errs = validate_pr(ctx)
        self.assertTrue(any("does not match PR head SHA" in e for e in errs))

    def test_rejects_dirty_working_tree(self) -> None:
        ctx = PrContext(
            body=make_valid_body(dirty="true"),
            head_sha=HEAD,
            changed_files=["crates/zen2top-core/src/packs.rs"],
            labels=set(),
            diff=DiffSize(240, 18, 0, (), ()),
        )
        errs = validate_pr(ctx)
        self.assertTrue(any("dirty working tree" in e for e in errs))

    def test_rejects_placeholder_not_tested(self) -> None:
        ctx = PrContext(
            body=make_valid_body(not_tested="N/A"),
            head_sha=HEAD,
            changed_files=["crates/zen2top-core/src/packs.rs"],
            labels=set(),
            diff=DiffSize(240, 18, 0, (), ()),
        )
        errs = validate_pr(ctx)
        self.assertTrue(any("Not tested" in e for e in errs))

    def test_large_coherent_diff_needs_no_waiver(self) -> None:
        for loc in (600, 901, 8000):
            with self.subTest(loc=loc):
                ctx = PrContext(make_valid_body(net_loc=loc, other_loc=4000),
                                HEAD, [], set(), DiffSize(loc, 4000, 0, (), ()))
                self.assertEqual(validate_pr(ctx), [])

    def test_partial_delivery_link(self) -> None:
        body = make_valid_body().replace("Closes #42", "Part of #42")
        self.assertEqual(validate_pr(PrContext(body, HEAD, [], set(), DiffSize(240, 18, 0, (), ()))), [])

    def test_legacy_evidence_cannot_downgrade_policy(self) -> None:
        for version in ("v1", "v2"):
            with self.subTest(version=version):
                body = make_valid_body().replace("pr-ready v3", f"pr-ready {version}")
                ctx = PrContext(body, HEAD, ["src/lib.rs"], set(), DiffSize(240, 18, 0, (), ()))
                self.assertTrue(any("Current policy requires pr-ready v3" in e for e in validate_pr(ctx)))
                ctx.body = body.replace("flake_3x: PASS", "flake_3x: FAIL").replace("Session: worker-session-01", "")
                errors = validate_pr(ctx)
                self.assertTrue(any("Session:" in e for e in errors))
                self.assertTrue(any("flake_3x" in e or "reruns" in e for e in errors))

    def test_duplicate_and_malformed_evidence_is_rejected(self) -> None:
        body = make_valid_body()
        block = FENCE + "pr-ready" + body.split(FENCE + "pr-ready", 1)[1].split(FENCE, 1)[0] + FENCE
        variants = (
            body + "\n" + block,
            body + "\n" + "\n".join("  " + line for line in block.splitlines()),
            body + "\n" + block.replace(FENCE, "~~~"),
            body + "\n" + block.replace(FENCE, FENCE + "`"),
            body.replace("dirty: false", "dirty: true\ndirty: false"),
            body.replace("dirty: false", "malformed\ndirty: false"),
            body + "\n## Self-check\n" + block,
            body + "\n" + FENCE + "pr-ready\n",
        )
        for value in variants:
            with self.subTest(value=value[-90:]):
                self.assertTrue(validate_pr(PrContext(value, HEAD, [], set(), DiffSize(240, 18, 0, (), ()))))

    def test_wrong_base_other_loc_and_abbreviated_sha(self) -> None:
        ctx = PrContext(make_valid_body(commit=HEAD[:8], other_loc=999),
                        HEAD, [], set(), DiffSize(240, 18, 0, (), ()),
                        base_sha="f" * 40)
        errors = validate_pr(ctx)
        self.assertTrue(any("head SHA" in e for e in errors))
        self.assertTrue(any("merge-base SHA" in e for e in errors))
        self.assertTrue(any("non_prod_loc" in e for e in errors))

    def test_flake_status_for_production_changes(self) -> None:
        self.assertTrue(needs_flake_reruns(("crates/core/src/lib.rs",)))
        self.assertTrue(needs_flake_reruns(("tests/data/sample.csv",)))
        self.assertTrue(needs_flake_reruns(("Cargo.toml",)))
        self.assertFalse(needs_flake_reruns(("README.md",)))
        body = make_valid_body().replace("flake_3x: PASS", "flake_3x: NOT_APPLICABLE")
        ctx = PrContext(body, HEAD, ["crates/core/src/lib.rs"], set(), DiffSize(240, 18, 0, (), ()))
        self.assertTrue(any("flake_3x" in e for e in validate_pr(ctx)))
        ctx.changed_files = ["README.md"]
        self.assertEqual(validate_pr(ctx), [])

    def test_production_count_is_checked_against_commit_diff(self) -> None:
        ctx = PrContext(make_valid_body(), HEAD, [], set(), DiffSize(241, 18, 0, (), ()))
        self.assertTrue(any("CI measured 241" in e for e in validate_pr(ctx)))

    def test_forbids_worker_edits_to_handoff_md(self) -> None:
        ctx = PrContext(body=make_valid_body(), head_sha=HEAD, changed_files=["HANDOFF.md"], labels=set(),
                        diff=DiffSize(240, 18, 0, (), ()))
        self.assertTrue(any("HANDOFF.md" in e for e in validate_pr(ctx)))

    def test_rejects_slower_baab_without_override_label(self) -> None:
        blocks = [(arm, 10.0 if arm == "A" else 11.0) for i in range(6)
                  for arm in (("B", "A") if i % 2 == 0 else ("A", "B"))]
        result = bench_baab.evaluate_baab(blocks, mode="wall")
        baab = "\n" + bench_baab.format_markdown_report("parser", result, HEAD, "a" * 40, False, "release") + "\n"
        ctx = PrContext(
            body=make_valid_body(extra=baab),
            head_sha=HEAD,
            changed_files=["crates/zen2top-core/src/csv_parser.rs"],
            labels=set(),
            diff=DiffSize(240, 18, 0, (), ()),
        )
        self.assertTrue(any("perf-override-approved" in e for e in validate_pr(ctx)))
        ctx.labels.add("perf-override-approved")
        self.assertEqual(validate_pr(ctx), [])
        for invalid in ("unknown", "too_few_pairs", ""):
            ctx.body = make_valid_body(extra=baab.replace("verdict: slower", f"verdict: {invalid}"))
            self.assertTrue(any("BAAB verdict" in e for e in validate_pr(ctx)))
        ctx.body = make_valid_body(extra=baab.replace("pairs: 6", "pairs: 5"))
        self.assertTrue(any("valid pairs" in e for e in validate_pr(ctx)))
        ctx.body = make_valid_body(extra=baab + baab.replace("verdict: slower", "verdict: bogus"))
        self.assertTrue(any("BAAB verdict" in e for e in validate_pr(ctx)))
        ctx.body = make_valid_body(extra=baab.replace("ci95: [1.0, 1.0]", "ci95: [-1.5, -0.5]"))
        self.assertTrue(any("contradicts" in e for e in validate_pr(ctx)))
        ctx.body = make_valid_body(extra=baab.replace("diff: 1.0 ms", "diff: NaN ms"))
        self.assertTrue(any("BAAB validation failed" in e for e in validate_pr(ctx)))


class BaabRegressionTests(unittest.TestCase):
    @staticmethod
    def blocks(baseline, differences):
        return [(arm, baseline if arm == "A" else baseline + difference)
                for i, difference in enumerate(differences)
                for arm in (("B", "A") if i % 2 == 0 else ("A", "B"))]

    def test_negligible_requires_bounded_confidence_interval_and_relative_cost(self):
        self.assertEqual(bench_baab.evaluate_baab(self.blocks(10.0, [0.01] * 8), mode="wall").verdict, "negligible")
        wide = bench_baab.evaluate_baab(self.blocks(10.0, [0.01] * 6 + [0.5] * 2), mode="wall")
        self.assertLess(wide.diff, 0.05)
        self.assertGreater(wide.ci95[1], 0.05)
        self.assertEqual(wide.verdict, "within-margin")
        self.assertEqual(bench_baab.evaluate_baab(self.blocks(0.001, [0.001] * 8), mode="wall").verdict, "slower")
        for kwargs in ({"abs_floor": 100.0}, {"rel_floor": 1.0}, {"rel_floor": 0.050001}, {"unit": "ns", "abs_floor": 0.05},
                       {"abs_floor": float("inf")}, {"rel_floor": float("nan")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                bench_baab.evaluate_baab(self.blocks(10.0, [1.0] * 8), mode="stdout", **kwargs)

    def test_nonfinite_raw_samples_cannot_disappear_in_block_median(self):
        for value in (float("nan"), float("inf"), -1.0, True):
            for warmup in (0, 1):
                with self.subTest(value=value, warmup=warmup):
                    with patch.object(bench_baab, "measure_one_sample", side_effect=[value, 1.0, 1.0]):
                        with self.assertRaises(ValueError):
                            bench_baab.run_baab_schedule("a", "b", pairs=1, samples_per_block=3,
                                                         warmup_samples=warmup, mode="stdout", unit="ns")
        for stdout in ("NaN", "inf", "1e999", '{"value": NaN, "unit": "ns"}',
                       '{"value": "bad", "unit": "ns"}', '{"other": 10, "unit": "ns"}', "{bad",
                       '{"value": 1e999, "unit": "ns"}', '{"value": true, "unit": "ns"}',
                       '{"value": -1, "unit": "ns"}'):
            with self.subTest(stdout=stdout), patch.object(
                bench_baab.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=stdout)
            ):
                with self.assertRaises(ValueError):
                    bench_baab.measure_one_sample("benchmark", mode="stdout", unit="ns")

    def test_explicit_measurement_never_substitutes_wall_time_for_stdout(self):
        for malformed in ("", "diagnostic only", "100", '{"value": 100}', '{"value": 1, "unit": "ms"}',
                          '{"value": 1, "unit": "ns", "unit": "ms"}'):
            for invalid_arm in ("a", "b"):
                def probe(args, **kwargs):
                    stdout = malformed if args[0] == invalid_arm else '{"value": 100, "unit": "ns"}'
                    return subprocess.CompletedProcess(args, 0, stdout=stdout)

                with self.subTest(stdout=malformed, arm=invalid_arm), patch.object(
                    bench_baab.subprocess, "run", side_effect=probe
                ), patch.object(bench_baab.time, "perf_counter", side_effect=[0.0, 0.001] * 2):
                    # A malformed B previously fell back to 1 ms and could
                    # appear faster than a correctly parsed 100 ns A.
                    with self.assertRaises(ValueError):
                        bench_baab.run_baab_schedule("a", "b", pairs=1, samples_per_block=1,
                                                     warmup_samples=0, mode="stdout", unit="ns")

        with patch.object(bench_baab.subprocess, "run", return_value=subprocess.CompletedProcess(
            [], 0, stdout='log\n{"value": 100, "unit": "ns"}\n'
        )), patch.object(bench_baab.time, "perf_counter", side_effect=[0.0, 0.001] * 2):
            self.assertEqual(bench_baab.measure_one_sample("benchmark", mode="stdout", unit="ns"), 100)
            self.assertEqual(bench_baab.measure_one_sample("benchmark", mode="wall", unit="ms"), 1)
            with self.assertRaises(ValueError):
                bench_baab.measure_one_sample("benchmark", mode="wall", unit="ns")

    def test_stdout_schedule_uses_one_contract_for_both_arms_and_warmups(self):
        def probe(args, **kwargs):
            value = 100 if args[0] == "a" else 90
            return subprocess.CompletedProcess(args, 0, stdout=f'{{"value": {value}, "unit": "ns"}}')

        with patch.object(bench_baab.subprocess, "run", side_effect=probe) as run:
            blocks = bench_baab.run_baab_schedule("a", "b", pairs=6, samples_per_block=2,
                                                 warmup_samples=1, mode="stdout", unit="ns")
        self.assertEqual(run.call_count, 36)
        self.assertEqual(blocks, self.blocks(100, [-10] * 6))
        result = bench_baab.evaluate_baab(blocks, mode="stdout", unit="ns")
        self.assertEqual(result.verdict, "faster")
        report = bench_baab.format_markdown_report("probe", result, HEAD, "a" * 40, False, "release")
        ctx = PrContext(make_valid_body(extra="\n" + report), HEAD, [], set(), DiffSize(240, 18, 0, (), ()))
        self.assertEqual(validate_pr(ctx), [])

    def test_uncertainty_is_not_equivalence(self):
        for differences, verdict in (
            ([-0.01, 0.01] * 4, "negligible"),
            ([0.0] * 8, "negligible"),
            ([-1.0, 1.0] * 4, "inconclusive"),
            ([0.5] * 8, "within-margin"),
            ([0.6] * 8, "slower"),
            ([-0.5] * 8, "faster"),
        ):
            with self.subTest(differences=differences):
                result = bench_baab.evaluate_baab(self.blocks(10.0, differences), mode="wall")
                self.assertEqual(result.verdict, verdict)
                report = bench_baab.format_markdown_report("probe", result, HEAD, "a" * 40, False, "release")
                ctx = PrContext(make_valid_body(extra="\n" + report), HEAD, [],
                                {"perf-override-approved"}, DiffSize(240, 18, 0, (), ()))
                errors = validate_pr(ctx)
                if verdict == "inconclusive":
                    self.assertTrue(any("inconclusive" in e for e in errors))
                    ctx.body = ctx.body.replace("verdict: inconclusive", "verdict: negligible")
                    self.assertTrue(any("contradicts recomputation" in e for e in validate_pr(ctx)))
                else:
                    self.assertEqual(errors, [])

    def test_cli_requires_measurement_contract_and_preserves_inconclusive_evidence(self):
        argv = ["bench_baab.py", "--cmd-a", "a", "--cmd-b", "b"]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exit_code:
            bench_baab.main()
        self.assertEqual(exit_code.exception.code, 2)
        blocks = self.blocks(10.0, [-1.0, 1.0] * 4)
        with tempfile.TemporaryDirectory() as scratch:
            output = Path(scratch) / "report.json"
            args = argv + ["--mode", "wall", "--unit", "ms", "--allow-slower", "--out", str(output)]
            with patch.object(sys, "argv", args), patch.object(
                bench_baab, "git_meta", return_value=(HEAD, "a" * 40, False)
            ), patch.object(bench_baab, "run_baab_schedule", return_value=blocks), \
                 redirect_stdout(StringIO()) as report, redirect_stderr(StringIO()):
                self.assertEqual(bench_baab.main(), 1)
            self.assertIn("verdict: inconclusive", report.getvalue())
            payload = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual((payload["version"], payload["mode"], payload["unit"]), (4, "wall", "ms"))
            self.assertEqual(payload["ab"]["verdict"], "inconclusive")
            self.assertEqual(bench_baab.decode_blocks(payload["blocks"], "wall", "ms"), blocks)

    def test_intermediate_overflow_is_rejected(self):
        for blocks in (
            self.blocks(1e308, [0.0] * 6),   # even-sized arm median
            self.blocks(0.0, [1e308] * 7),   # Walsh sums
            self.blocks(1e-308, [1e308] * 7), # Walsh sums and percentage
            self.blocks(1e-308, [1e100] * 7), # percentage alone
        ):
            with self.subTest(blocks=blocks), self.assertRaises(ValueError):
                bench_baab.evaluate_baab(blocks, mode="wall")
        with patch.object(bench_baab, "measure_one_sample", return_value=1e308):
            with self.assertRaises(ValueError):
                bench_baab.run_baab_schedule("a", "b", pairs=1, samples_per_block=2, warmup_samples=0,
                                             mode="wall", unit="ms")

    def test_pr_gate_recomputes_exact_evidence_and_rejects_threshold_tampering(self):
        blocks = self.blocks(0.001, [0.001] * 8)
        result = bench_baab.evaluate_baab(blocks, mode="wall")
        report = "\n" + bench_baab.format_markdown_report("probe", result, HEAD, "a" * 40, False, "release")
        def validate(evidence, approved=False):
            labels = {"perf-override-approved"} if approved else set()
            return validate_pr(PrContext(make_valid_body(extra=evidence), HEAD, [], labels,
                                         DiffSize(240, 18, 0, (), ())))
        self.assertTrue(validate(report))
        self.assertEqual(validate(report, approved=True), [])
        for before, after in (
            ("verdict: slower", "verdict: negligible"),
            ("rel_floor: 0.05", "rel_floor: 100"),
            ("abs_floor: 0.05", "abs_floor: 100"),
            ("format: baab v3", "format: baab v2"),
            ("mode: wall", "mode: stdout"),
            ("mode: wall", "mode: auto"),
            ("unit: ms", "unit: ns"),
            ("diff: 0.001 ms", "diff: 0.002 ms"),
            ("ci95: [0.001, 0.001]", "ci95: [0.0, 0.001]"),
            ('"value":0.002', '"value":NaN'),
            ('"unit":"ms"', '"unit":"ns"'),
            ('"mode":"wall"', '"mode":"stdout"'),
            ('"unit":"ms"', '"unit":"ms","unit":"ns"'),
        ):
            with self.subTest(before=before):
                self.assertIn(before, report)
                self.assertTrue(validate(report.replace(before, after), approved=True))

    def test_five_percent_margin_is_inclusive_and_recomputed(self):
        for mode, unit in (("wall", "ms"), ("stdout", "ms"), ("stdout", "ns")):
            for differences, verdict in (
                ([3.0] * 8, "within-margin"),
                ([5.0] * 8, "within-margin"),
                ([5.01] * 8, "slower"),
                ([4.0, 6.0] * 4, "inconclusive"),
                ([-1.0, 4.0] * 4, "within-margin"),
                ([-7.0] * 8, "faster"),
            ):
                with self.subTest(mode=mode, unit=unit, differences=differences):
                    result = bench_baab.evaluate_baab(self.blocks(100.0, differences), mode=mode, unit=unit)
                    self.assertEqual(result.verdict, verdict)
                    report = bench_baab.format_markdown_report("margin", result, HEAD, "a" * 40, False, "release")
                    ctx = PrContext(make_valid_body(extra="\n" + report), HEAD, [], set(), DiffSize(240, 18, 0, (), ()))
                    self.assertEqual(bool(validate_pr(ctx)), verdict in {"slower", "inconclusive"})
                    if verdict == "slower":
                        ctx.body = ctx.body.replace("verdict: slower", "verdict: within-margin")
                        self.assertTrue(any("contradicts recomputation" in e for e in validate_pr(ctx)))
        self.assertEqual(bench_baab.evaluate_baab(self.blocks(0.0, [0.0] * 8), mode="wall").verdict, "negligible")
        self.assertEqual(bench_baab.evaluate_baab(self.blocks(0.0, [0.001] * 8), mode="wall").verdict, "slower")
        self.assertEqual(bench_baab.evaluate_baab(self.blocks(100.0, [3.0] * 8), mode="wall", rel_floor=0.02).verdict, "slower")


class GovernanceHelpersTests(unittest.TestCase):
    def test_exact_head_policy_pathspec_requires_branch_update(self) -> None:
        # Execute the actual workflow's pathspec guard against divergent commits.
        workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        command = next(line.strip() for line in workflow.splitlines()
                       if line.strip().startswith("git diff --quiet $mergeBase $env:BASE_SHA -- "))
        paths = shlex.split(command)[6:]
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            def git(*args: str, check: bool = True):
                return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                      text=True, check=check)
            git("init", "-q")
            git("config", "user.name", "Gate Test")
            git("config", "user.email", "test@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("commit", "-qm", "common ancestor", "--allow-empty")
            ancestor = git("rev-parse", "HEAD").stdout.strip()
            for relative in ("crates/core/src/lib.rs", "scripts/ci.py"):
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("changed\n", encoding="utf-8")
                git("add", relative)
                git("commit", "-qm", relative)
                self.assertEqual(git("diff", "--quiet", ancestor, "HEAD", "--", *paths,
                                     check=False).returncode, 0 if relative.endswith("lib.rs") else 1)
            # A branch incorporating the current policy can test a protected
            # change, but human review is separately required.
            self.assertEqual(git("diff", "--quiet", "HEAD", "HEAD", "--", *paths,
                                 check=False).returncode, 0)

    def test_baab_rejects_invalid_observations_and_revision_mutation(self) -> None:
        with self.assertRaises(ValueError):
            bench_baab.evaluate_baab([("B", float("nan")), ("A", 1.0)], mode="wall")
        with self.assertRaises(ValueError):
            bench_baab.evaluate_baab([("A", 1.0), ("B", 1.0)], mode="wall")
        blocks = [(arm, 1.0) for i in range(6)
                  for arm in (("B", "A") if i % 2 == 0 else ("A", "B"))]
        with patch.object(bench_baab, "git_meta", side_effect=[(HEAD, "a" * 40, False),
                                                               ("f" * 40, "a" * 40, False)]), \
             patch.object(bench_baab, "run_baab_schedule", return_value=blocks), \
             patch.object(sys, "argv", ["bench_baab.py", "--cmd-a", "a", "--cmd-b", "b", "--mode", "wall", "--unit", "ms"]), \
             redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            self.assertEqual(bench_baab.main(), 1)
            self.assertIn("dirty: true", output.getvalue())

    def test_batch_requires_completed_named_checks(self) -> None:
        verify = {"__typename": "CheckRun", "workflowName": "checks", "name": "verify",
                  "status": "COMPLETED", "conclusion": "SUCCESS"}
        pr_check = dict(verify, workflowName="pr-check", name="pr-check")
        self.assertTrue(required_checks_pass([verify, pr_check]))
        self.assertFalse(required_checks_pass([verify]))
        self.assertFalse(required_checks_pass([verify, dict(pr_check, conclusion="SKIPPED")]))
        self.assertFalse(required_checks_pass([verify, dict(pr_check, status="IN_PROGRESS")]))
        self.assertFalse(required_checks_pass([dict(verify, workflowName="unrelated"), pr_check]))

    def test_layers_fail_without_workspace_metadata_or_classification(self) -> None:
        config = {"rules": {"core": ["core"]}, "packages": {"known": "core"}}
        self.assertTrue(check_layers.validate_graph(config, [], {"known", "unclassified"}))
        with patch.object(check_layers.subprocess, "run", side_effect=subprocess.CalledProcessError(1, ["cargo"])), \
             patch.object(sys, "argv", ["check_layers.py"]), redirect_stderr(StringIO()):
            self.assertEqual(check_layers.main(), 1)

    def test_oracles_require_human_review(self) -> None:
        paths = ["scripts/check_warnings.py", "scripts/headless_e2e.py",
                 "scripts/bench_baab.py", "scripts/test_pr_check.py",
                 "tests/data/ratchet-baseline.json", ".github/workflows/ci.yml"]
        self.assertEqual(touches_protected(paths + ["crates/core/src/lib.rs"]), paths)

    def test_pr_ready_fails_if_checks_mutate_revision(self) -> None:
        for dirty_after, head_after in ((True, HEAD), (False, "f" * 40)):
            with self.subTest(dirty=dirty_after, head=head_after), \
                 patch.object(pr_ready, "resolve_base", return_value="a" * 40), \
                 patch.object(pr_ready, "git", side_effect=[HEAD, "a" * 40, head_after]), \
                 patch.object(pr_ready, "is_working_tree_dirty", side_effect=[False, dirty_after]), \
                 patch.object(pr_ready, "measure_diff", return_value=DiffSize(0, 0, 0, ("README.md",), ())), \
                 patch.object(pr_ready, "run_step", return_value=("PASS", 0.0, "ok")), \
                 patch.object(sys, "argv", ["pr_ready.py"]), \
                 redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
                self.assertEqual(pr_ready.main(), 1)
                self.assertIn("dirty: true", output.getvalue())
                self.assertIn("overall: FAIL", output.getvalue())

    def test_layers_and_ratchet_negative_controls_pass(self) -> None:
        self.assertTrue(layers_negative_control())
        self.assertTrue(ratchet_negative_control())

    def test_safety_comment_detection_on_platform_unsafe(self) -> None:
        src = (
            "// SAFETY: valid handle obtained from OpenProcess.\n"
            "unsafe { CloseHandle(h) };\n"
            "unsafe { raw_call() };\n"
        )
        self.assertEqual(count_unsafe_in_source(src), (2, 1))

    def test_overlap_note_extracts_rust_function_hunk(self) -> None:
        diff = (
            "diff --git a/crates/zen2top-core/src/packs.rs b/crates/zen2top-core/src/packs.rs\n"
            "+++ b/crates/zen2top-core/src/packs.rs\n"
            "@@ -10,3 +10,3 @@ pub fn pack_events(selected: &[Pack]) -> Vec<Bin> {\n"
            "-    let cap = 6;\n"
            "+    let cap = 6usize;\n"
        )
        self.assertEqual(
            extract_modified_functions(diff),
            {("crates/zen2top-core/src/packs.rs", "pack_events")},
        )

    def test_pr_labels_parses_checked_kind(self) -> None:
        body = "- [ ] bug: crash\n- [x] feature: new pack\n- [X] perf: fast parser\n"
        self.assertEqual(parse_checked_kinds(body), ["feature", "perf"])



class DiffSizeTests(unittest.TestCase):
    def test_moves_count_only_contiguous_blocks(self) -> None:
        block = ["first();", "second();", "third();"]
        self.assertEqual(diff_size.moved_line_count(block, block), 6)
        self.assertEqual(diff_size.moved_line_count(block, [block[0], None, *block[1:]]), 0)

    def test_git_diff_classifies_paths_and_checks_added_source(self) -> None:
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)

            def git(*args: str) -> str:
                return subprocess.run(
                    ["git", "--literal-pathspecs", *args], cwd=root,
                    capture_output=True, check=True, encoding="utf-8",
                ).stdout

            git("init", "-q")
            git("config", "user.name", "Gate Test")
            git("config", "user.email", "test@example.invalid")
            git("config", "commit.gpgsign", "false")
            git("commit", "-qm", "base", "--allow-empty")
            source = {
                "crates/core/src/lib.rs": (
                    'const EXAMPLE: &str = r#"macro_rules! fake; foo; bar;"#;\n'
                    '/* macro_rules! also_fake; a; b; */\n'
                    'macro_rules! real { () => {} }\n'
                    'fn work() { first(); second(); }\n'
                    'fn array() { let a = [0; 4]; }\n'
                ),
                "crates/core/src/internal/tests/fixtures.rs": "// fixture\n" * 611,
                "crates/core/tests/suite.rs": "// test\n" * 1200,
                "prototype/src/demo.rs": "// prototype\n",
                "docs/design.md": "# Design\n",
                "Cargo.lock": "# Lock\n",
            }
            for name, contents in source.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(contents, encoding="utf-8")
            git("add", ".")
            git("commit", "-qm", "head")
            with patch.object(diff_size, "git", side_effect=git):
                diff = diff_size.measure_diff("HEAD^")
            self.assertEqual((diff.production, diff.other), (5, 1814))
            self.assertEqual(len(diff.warnings), 2)
            self.assertIn("lib.rs:3: inspect new macro_rules!", diff.warnings[0])
            self.assertIn("lib.rs:4: inspect multiple semicolons", diff.warnings[1])


if __name__ == "__main__":
    unittest.main()
