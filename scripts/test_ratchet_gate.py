#!/usr/bin/env python3
"""Regression tests for immutable safety limits and baseline updates."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import ratchet_gate


def baseline(lint=0):
    return {
        "version": 1,
        "min_metrics": {},
        "max_metrics": {
            "safe_core_unsafe_blocks": 0,
            "ffi_undocumented_unsafe": 0,
            "lint_suppressions": lint,
        },
    }


def current(core=0, platform=0, lint=0, tests=0):
    return {
        "test_functions": tests,
        "safe_core_unsafe_blocks": core,
        "ffi_undocumented_unsafe": platform,
        "lint_suppressions": lint,
    }


class RatchetPolicyTests(unittest.TestCase):
    def test_unsafe_keywords_are_counted_across_comments_and_lines(self):
        for source in (
            'unsafe extern "system" { fn call(); }',
            "unsafe /* comment */ { call(); }",
            "unsafe /* nested /* comment */ outer */\n { call(); }",
            "unsafe\nfn call() {}",
            "#[unsafe(no_mangle)] fn call() {}",
        ):
            with self.subTest(source=source):
                self.assertEqual(ratchet_gate.count_unsafe_in_source(source), (1, 1))
        self.assertEqual(
            ratchet_gate.count_unsafe_in_source(
                '// SAFETY: the signature matches the ABI.\n#[link(name = "kernel32")]\nunsafe extern "system" {}'
            ),
            (1, 0),
        )
        self.assertEqual(ratchet_gate.count_unsafe_in_source("unsafe {} unsafe {}"), (2, 2))

    def test_lint_suppressions_include_inner_and_conditional_attributes(self):
        source = (
            "#![allow(dead_code)]\n"
            "#[cfg_attr(test, allow(unused), cfg_attr(windows, allow(dead_code)))]\n"
            "#[ /* comment */ allow\n (unused_variables)]\n"
            "#[cfg_attr(test, doc = \"allow(unused)\")]\n"
        )
        self.assertEqual(ratchet_gate.count_non_test_suppressions(source), 4)

    def test_literals_and_comments_do_not_hide_code_or_fake_safety(self):
        source = (
            'let text = "https://example.invalid/unsafe { }"; unsafe {};\n'
            'let raw = r##"unsafe {} // SAFETY: fake #[allow(dead_code)] "quoted""##;\n'
            'let bytes = br#"unsafe {} // SAFETY: fake"#;\n'
            "let c = '\"'; let escaped = '\\'';\n"
            '/* unsafe { } /* nested comment */ #[allow(unused)] */\n'
            '// unsafe {} #[allow(unused)]\n'
            'let fake = "// SAFETY: not a comment"; unsafe {};\n'
            "fn lifetime<'a>(_: &'a str) { unsafe {} }\n"
            '#![allow(dead_code)]\n'
        )
        self.assertEqual(ratchet_gate.count_unsafe_in_source(source), (3, 3))
        self.assertEqual(ratchet_gate.count_non_test_suppressions(source), 1)

    def test_hard_ceiling_cannot_be_relaxed_or_omitted(self):
        for key in ("safe_core_unsafe_blocks", "ffi_undocumented_unsafe"):
            for change in ("raised", "missing"):
                with self.subTest(key=key, change=change):
                    policy = baseline()
                    if change == "raised":
                        policy["max_metrics"][key] = 100
                    else:
                        del policy["max_metrics"][key]
                    measured = current()
                    measured[key] = 1
                    errors = ratchet_gate.evaluate_ratchet(policy, measured)
                    self.assertTrue(any(key in error and "immutable ceiling 0" in error for error in errors))
                    self.assertTrue(ratchet_gate.evaluate_ratchet(policy, current()))

    def test_missing_lint_ceiling_and_invalid_schema_fail_closed(self):
        invalid = [
            None, [], {}, {"version": 1},
            {**baseline(), "version": True},
            {**baseline(), "version": 1.0},
            {**baseline(), "version": 2},
            {**baseline(), "min_metrics": []},
            {**baseline(), "max_metrics": None},
            {**baseline(), "max_metrics": {"safe_core_unsafe_blocks": 0, "ffi_undocumented_unsafe": 0}},
            {**baseline(), "min_metrics": {"misspelled": 1}},
            {**baseline(), "min_metrics": {"test_functions": -1}},
            {**baseline(), "min_metrics": {"safe_core_unsafe_blocks": 1}},
            {**baseline(), "unexpected": 0},
        ]
        invalid.extend(baseline(value) for value in (-1, 0.0, False, None, "0", float("nan")))
        for policy in invalid:
            with self.subTest(policy=policy):
                self.assertTrue(ratchet_gate.evaluate_ratchet(policy, current()))

    def test_missing_or_invalid_measurement_cannot_pass(self):
        for key in current():
            measured = current()
            del measured[key]
            self.assertTrue(ratchet_gate.evaluate_ratchet(baseline(), measured))
            measured[key] = False
            self.assertTrue(ratchet_gate.evaluate_ratchet(baseline(), measured))

    def test_test_count_remains_informational(self):
        policy = baseline(2)
        policy["min_metrics"]["test_functions"] = 100
        self.assertEqual(ratchet_gate.evaluate_ratchet(policy, current(lint=1)), [])
        self.assertTrue(ratchet_gate.evaluate_ratchet(policy, current(lint=3)))


class RatchetUpdateTests(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.path = Path(self.scratch.name) / "ratchet.json"

    def run_gate(self, measured, update=False):
        args = ["ratchet_gate.py", "--baseline", str(self.path)]
        if update:
            args.append("--update-baseline")
        with patch.object(sys, "argv", args), \
             patch.object(ratchet_gate, "measure_metrics", return_value=measured), \
             redirect_stderr(StringIO()) as stderr, redirect_stdout(StringIO()):
            code = ratchet_gate.main()
        return code, stderr.getvalue()

    def test_invalid_or_missing_baseline_cannot_be_replaced(self):
        for raw in (None, b"{", b"[]", b"{}", b'{"version":1,"version":1,"min_metrics":{},"max_metrics":{"safe_core_unsafe_blocks":0,"ffi_undocumented_unsafe":0,"lint_suppressions":0}}'):
            with self.subTest(raw=raw):
                if raw is not None:
                    self.path.write_bytes(raw)
                for update in (False, True):
                    code, error = self.run_gate(current(), update)
                    self.assertEqual(code, 1)
                    self.assertIn("ratchet", error)
                    if raw is None:
                        self.assertFalse(self.path.exists())
                    else:
                        self.assertEqual(self.path.read_bytes(), raw)

    def test_update_cannot_ratchet_up_or_legalize_unsafe(self):
        original = json.dumps(baseline(1)).encode()
        self.path.write_bytes(original)
        for measured in (current(core=1), current(platform=1), current(lint=2)):
            with self.subTest(measured=measured):
                code, error = self.run_gate(measured, update=True)
                self.assertEqual(code, 1)
                self.assertIn("regression", error)
                self.assertEqual(self.path.read_bytes(), original)

    def test_update_tightens_lint_limit_and_preserves_policy(self):
        policy = baseline(3)
        policy["min_metrics"]["test_functions"] = 100
        self.path.write_text(json.dumps(policy), encoding="utf-8")
        self.assertEqual(self.run_gate(current(lint=1), update=True)[0], 0)
        policy["max_metrics"]["lint_suppressions"] = 1
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), policy)
        self.assertEqual(self.run_gate(current(lint=2))[0], 1)
        self.assertEqual(self.run_gate(current(lint=1))[0], 0)

    def test_failed_atomic_replace_preserves_original_and_cleans_scratch(self):
        original = json.dumps(baseline(3)).encode()
        self.path.write_bytes(original)
        with patch.object(ratchet_gate.os, "replace", side_effect=OSError("write failed")):
            code, error = self.run_gate(current(lint=1), update=True)
        self.assertEqual(code, 1)
        self.assertIn("cannot update baseline", error)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == "__main__":
    unittest.main()
