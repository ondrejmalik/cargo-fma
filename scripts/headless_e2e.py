#!/usr/bin/env python3
"""Headless E2E verification harness for cargo-fma in an isolated scratch environment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

if os.name == "nt":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import repository helpers only in the full repository run.


def build_cargo_fma() -> Path:
    build_env = os.environ.copy()
    build_env.pop("RUSTFLAGS", None)
    build_env.pop("CARGO_ENCODED_RUSTFLAGS", None)
    res = subprocess.run(
        ["cargo", "build", "--locked", "--bin", "cargo-fma"],
        cwd=ROOT,
        env=build_env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        sys.stderr.write(res.stdout + "\n" + res.stderr)
        raise SystemExit(res.returncode)
    exe_name = "cargo-fma.exe" if os.name == "nt" else "cargo-fma"
    target_dir = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target"))
    binary = target_dir / "debug" / exe_name
    if not binary.exists():
        raise SystemExit(f"headless_e2e: expected binary not found at {binary}")
    return binary


def run_and_capture(cmd: list[str], timeout_s: float = 30.0) -> tuple[int, str, str]:
    from scripts.test_env import isolated_run

    with isolated_run(cmd, prefix="CARGO_FMA") as (sup, _scratch):
        out, err = sup.proc.communicate(timeout=timeout_s)
        return sup.proc.returncode, out, err


def verify_smoke_project(binary: Path) -> None:
    """Build a minimal dot-product crate with `fast` and `nuclear` and audit the output."""
    with tempfile.TemporaryDirectory(prefix="cargo-fma-e2e-") as tmp:
        proj = Path(tmp) / "fma_smoke"
        (proj / "src").mkdir(parents=True)
        (proj / "Cargo.toml").write_text(
            '[package]\nname = "fma_smoke"\nversion = "0.1.0"\nedition = "2024"\n'
            '[profile.release]\ndebug = 2\n',
            encoding="utf-8",
        )
        (proj / "src" / "main.rs").write_text(
            "use std::hint::black_box;\n"
            "#[inline(never)]\n"
            "fn dot(a: &[f32], b: &[f32]) -> f32 {\n"
            "    a.iter().zip(b).map(|(x, y)| x * y).sum()\n"
            "}\n"
            "fn main() {\n"
            "    let a = black_box([1.25f32; 512]);\n"
            "    let b = black_box([2.5f32; 512]);\n"
            "    println!(\"{}\", dot(&a, &b));\n"
            "}\n",
            encoding="utf-8",
        )

        env = os.environ.copy()
        env.pop("RUSTFLAGS", None)
        env.pop("CARGO_ENCODED_RUSTFLAGS", None)
        env["PYTHONUTF8"] = "1"
        env["CARGO_TARGET_DIR"] = str(proj / "target")
        bin_rel = Path("target/release") / ("fma_smoke.exe" if os.name == "nt" else "fma_smoke")
        bin_abs = proj / bin_rel

        # 1. `cargo-fma fast --audit <bin>`; preserve its binary for the diff.
        r_fast = subprocess.run(
            [str(binary), "fast", "--audit", str(bin_rel), "--audit-top", "2"],
            cwd=proj,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if r_fast.returncode != 0:
            raise SystemExit(
                f"headless_e2e: `cargo-fma fast --audit` failed ({r_fast.returncode}):\n"
                f"{r_fast.stdout}\n{r_fast.stderr}"
            )
        if not bin_abs.is_file():
            raise SystemExit(f"headless_e2e: expected built binary at {bin_abs}")
        if "| iced-x86 | " not in r_fast.stdout or "Top 2 Functions:" not in r_fast.stdout:
            raise SystemExit(f"headless_e2e: fast audit missing iced-x86 header:\n{r_fast.stdout}")

        run_fast = subprocess.run([str(bin_abs)], cwd=proj, capture_output=True, text=True, timeout=30)
        if run_fast.returncode != 0 or run_fast.stdout.strip() != "1600":
            raise SystemExit(f"headless_e2e: fast smoke binary output unexpected: {run_fast.stdout!r}")

        # Contract shares the Fat-LTO linker wrapper; verify its audit handoff too.
        # Cargo does not fingerprint wrapper environment flags, so contract and
        # nuclear must not share build artifacts or one can reuse the other's IR.
        contract_env = env.copy()
        contract_env["CARGO_TARGET_DIR"] = str(proj / "contract-target")
        contract_bin = Path("contract-target/release") / bin_rel.name
        r_contract = subprocess.run(
            [str(binary), "contract", "--keep-debug", "--audit", str(contract_bin), "--audit-top", "3"],
            cwd=proj, env=contract_env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=180,
        )
        if (r_contract.returncode != 0 or "| iced-x86 | " not in r_contract.stdout
                or "Top 3 Functions:" not in r_contract.stdout):
            raise SystemExit(f"headless_e2e: contract audit failed:\n{r_contract.stdout}\n{r_contract.stderr}")
        run_contract = subprocess.run([str(proj / contract_bin)], cwd=proj, capture_output=True, text=True, timeout=30)
        if run_contract.returncode != 0 or run_contract.stdout.strip() != "1600":
            raise SystemExit(f"headless_e2e: contract smoke binary output unexpected: {run_contract.stdout!r}")

        # 2. `cargo-fma nuclear --audit <bin>`
        fast_bin = bin_abs
        nuclear_env = env.copy()
        nuclear_env["CARGO_TARGET_DIR"] = str(proj / "nuclear-target")
        bin_rel = Path("nuclear-target/release") / bin_rel.name
        bin_abs = proj / bin_rel
        nuclear_cmd = [str(binary), "nuclear", "--keep-debug", "--audit", str(bin_rel), "--audit-top", "1"]
        r_nuc = subprocess.run(
            nuclear_cmd,
            cwd=proj,
            env=nuclear_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
        )
        if r_nuc.returncode != 0:
            raise SystemExit(
                f"headless_e2e: `cargo-fma nuclear --audit` failed ({r_nuc.returncode}):\n"
                f"{r_nuc.stdout}\n{r_nuc.stderr}"
            )

        run_nuc = subprocess.run([str(bin_abs)], cwd=proj, capture_output=True, text=True, timeout=30)
        if run_nuc.returncode != 0 or run_nuc.stdout.strip() != "1600":
            raise SystemExit(f"headless_e2e: nuclear smoke binary output unexpected: {run_nuc.stdout!r}")

        audit_out = r_nuc.stdout
        if not re.search(r"FMA \(w=8\)\s*:\s*[1-9][0-9,]* fused", audit_out):
            raise SystemExit(f"headless_e2e: nuclear audit reported 0 FMA3 instructions:\n{audit_out}")
        for required_label in (
            "| iced-x86 | ", "Binary     :", "ISA        :", "SIMD Widths",
            "Scalar", "128-bit", "256-bit", "FP Math    :", "Precision  :",
            "FMA (w=8)  :", "Spills     :", "Hazards    :", "Top 1 Functions:",
        ):
            if required_label not in audit_out:
                raise SystemExit(f"headless_e2e: nuclear audit missing `{required_label}`:\n{audit_out}")

        # MCA is optional: require successful forwarding when the tool is
        # installed, and an explicit failure when it is absent. Never skip
        # the ordinary audit or the native diff on either host.
        sysroot = Path(subprocess.check_output(
            ["rustc", "--print", "sysroot"], cwd=proj, env=nuclear_env, text=True, timeout=30,
        ).strip())
        host = next(line.removeprefix("host: ").strip() for line in subprocess.check_output(
            ["rustc", "-vV"], cwd=proj, env=nuclear_env, text=True, timeout=30,
        ).splitlines() if line.startswith("host: "))
        tool = "llvm-mca.exe" if os.name == "nt" else "llvm-mca"
        candidates = [sysroot / "lib" / "rustlib" / host / "bin" / tool]
        candidates.extend(proj / directory / tool for directory in nuclear_env.get("PATH", "").split(os.pathsep))
        has_mca = any(p.is_file() and (os.name == "nt" or os.access(p, os.X_OK)) for p in candidates)
        r_mca = subprocess.run(
            [*nuclear_cmd, "--audit-mca"], cwd=proj, env=nuclear_env, capture_output=True,
            text=True, encoding="utf-8", errors="replace", timeout=180,
        )
        if has_mca:
            if r_mca.returncode != 0 or any(label not in r_mca.stdout for label in (
                "| iced-x86 | ", "Top 1 Functions:", "IPC | RThru | Bottleneck",
            )):
                raise SystemExit(f"headless_e2e: MCA audit failed:\n{r_mca.stdout}\n{r_mca.stderr}")
            print("headless_e2e: real post-build MCA forwarding passed")
        else:
            if (r_mca.returncode != 1
                    or "llvm-mca not found in the Rust sysroot or PATH" not in r_mca.stderr
                    or "| iced-x86 | " in r_mca.stdout):
                raise SystemExit(f"headless_e2e: missing MCA tool did not fail explicitly:\n{r_mca.stdout}\n{r_mca.stderr}")
            print("headless_e2e: llvm-mca absent; verified explicit failure of post-build MCA forwarding")

        # 3. Direct standalone `cargo-fma audit <bin>`
        r_aud = subprocess.run(
            [str(binary), "audit", str(bin_abs)],
            cwd=proj,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if r_aud.returncode != 0 or not re.search(r"FMA \(w=8\)\s*:\s*[1-9][0-9,]* fused", r_aud.stdout):
            raise SystemExit(f"headless_e2e: standalone audit failed:\n{r_aud.stdout}\n{r_aud.stderr}")

        r_filter = subprocess.run(
            [str(binary), "audit", str(bin_abs), "--fp", "--arith", "--no-zero",
             "--matrix", "width,op", "--fma-window", "4"],
            cwd=proj, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60,
        )
        if r_filter.returncode != 0:
            raise SystemExit(f"headless_e2e: filtered audit failed:\n{r_filter.stdout}\n{r_filter.stderr}")
        for label in ("| iced-x86 | ", "Filter     :", "%Filt", "%All",
                      "Whole-binary diagnostics (independent of active filters):",
                      "2D Cross-Tab Matrix (width,op)", "FMA (w=4)  :"):
            if label not in r_filter.stdout:
                raise SystemExit(f"headless_e2e: filtered audit missing {label}:\n{r_filter.stdout}")
        matched = re.search(r"-> ([0-9,]+) matched", r_filter.stdout)
        matrix = r_filter.stdout.split("2D Cross-Tab Matrix", 1)[1]
        rows = [line.split("|") for line in matrix.splitlines() if "|" in line and "TOTAL" not in line]
        matched_count = int(matched[1].replace(",", "")) if matched else 0
        if not matched or matched_count <= 0 or not rows:
            raise SystemExit(f"headless_e2e: empty filtered arithmetic matrix:\n{r_filter.stdout}")
        if any(sum(map(int, row[1].split())) != int(row[2]) for row in rows) or sum(int(row[2]) for row in rows) != matched_count:
            raise SystemExit(f"headless_e2e: inconsistent filtered matrix totals:\n{r_filter.stdout}")

        def audit_json(*args: str, expected_rc: int = 0) -> tuple[dict, str]:
            result = subprocess.run(
                [str(binary), "audit", *args, "--json"], cwd=proj, env=env,
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60,
            )
            if result.returncode != expected_rc:
                raise SystemExit(f"headless_e2e: audit {args} failed: {result.returncode}\n{result.stdout}\n{result.stderr}")
            return json.loads(result.stdout), result.stderr

        diff, _ = audit_json("--diff", str(fast_bin), str(bin_abs), "--top", "5")
        fma = diff["summary"]["fma"]
        dot_pairs = [pair for pair in diff["pairs"]
                     if all(re.search(r"(?:^|::)dot(?:$|::)", pair[side]["short_name"])
                            for side in ("baseline", "candidate"))]
        if fma["delta"] <= 0 or fma["delta"] != fma["candidate"] - fma["baseline"] or not dot_pairs:
            raise SystemExit(f"headless_e2e: expected positive FMA delta and matched dot: {fma}, {dot_pairs}")

        print(f"headless_e2e: native diff FMA {fma}, matched dot ({len(dot_pairs)} pair(s))")

        # Test an actual native binary at its measured budget; its compiler is
        # free to fuse every pair, so it need not have a nonzero unfused count.
        baseline, _ = audit_json(str(fast_bin))
        budget = baseline["unfused_windowed_total"]
        passed, _ = audit_json(str(fast_bin), "--fail-on-unfused", str(budget))
        if passed["unfused_windowed_total"] != budget:
            raise SystemExit("headless_e2e: native audit gate count changed")

        # Known machine bytes guarantee a dependency-linked unfused pair on
        # both hosts, independent of rustc optimizations. Never execute them.
        unfused = proj / "unfused.asm"
        unfused.write_text(
            "; Assembly listing for method Smoke:Unfused() (FullOpts)\n"
            "G_M000_IG02: ;; offset=0x0000\n"
            "       C5F859C1 vmulps xmm0, xmm0, xmm1\n"
            "       C5F858C2 vaddps xmm0, xmm0, xmm2\n"
            "       C3 ret\n"
            "; Total bytes of code 9\n", encoding="utf-8",
        )
        passed, _ = audit_json(str(unfused), "--fail-on-unfused", "1")
        failed, stderr = audit_json(str(unfused), "--fail-on-unfused", "0", expected_rc=1)
        if (passed["unfused_windowed_total"] != 1 or failed["unfused_windowed_total"] != 1
                or "--fail-on-unfused: observed 1, maximum 0" not in stderr):
            raise SystemExit("headless_e2e: unfused gate did not report the actual violating count")

        print(f"headless_e2e: native unfused budget {budget} passed; fixed-byte gate passed at 1 and failed at 0")

        report, _ = audit_json(str(bin_abs), "--top", "5", "--pressure", "--by-crate", "--matrix", "width,op")
        stats = report["stats"]
        if (report["schema_version"] != 1 or len(report["tensor_axes"]) != 4
                or len(stats["simd"]["tensor"]) != 5
                or sum(stats["isa"]["counts"]) != report["total_instructions"]
                or report["fma3_total"] != fma["candidate"]
                or len(report["top_functions"]) != 5
                or any(not isinstance(fn["pressure"], dict) for fn in report["top_functions"])):
            raise SystemExit("headless_e2e: inconsistent structured audit JSON")


def verify_jit_audit(binary: Path) -> None:
    # Machine bytes represent a four-lane FP32 FMA and a scalar add. No JIT
    # runtime or external disassembler is needed to audit the saved listing.
    with tempfile.TemporaryDirectory(prefix="cargo-fma-jit-") as tmp:
        listing = Path(tmp) / "jit.asm"
        listing.write_text(
            "; Assembly listing for method Game.Transform:Update() (FullOpts)\n"
            "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n"
            "G_M000_IG02: ;; offset=0x0000\n"
            "       C4E279A8C1 vfmadd213ps xmm0, xmm0, xmm1\n"
            "       C5FA58C1 vaddss xmm0, xmm0, xmm1\n"
            "       C3 ret\n"
            "; Total bytes of code 10\n"
            "; Assembly listing for method Other.Type:Update() (FullOpts)\n"
            "       C3 ret\n"
            "; Total bytes of code 1\n",
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["PATH"] = ""
        result = subprocess.run(
            [str(binary.resolve()), "audit", str(listing), "--sym", "Update",
             "--crate", "Game", "--fp", "--matrix", "width,enc"],
            env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        for label in ("| iced-x86 | RyuJIT", "Selected   : 1 func", "-> 2 matched",
                      "Packed:Scalar 1:1 (1.00:1) | 5 lanes", "2D Cross-Tab Matrix (width,enc)"):
            if result.returncode != 0 or label not in result.stdout:
                raise SystemExit(f"headless_e2e: JIT audit missing {label}:\n{result.stdout}\n{result.stderr}")


def main() -> int:
    binary = build_cargo_fma()

    rc, out, err = run_and_capture([str(binary), "--version"])
    if rc != 0 or not out.strip().startswith("cargo-fma "):
        raise SystemExit(f"headless_e2e: --version failed (rc={rc}): {out!r} {err!r}")

    rc, out, err = run_and_capture([str(binary), "--help"])
    if rc != 0 or any(flag not in out for flag in ("SUBCOMMANDS:", "--audit-top", "--audit-mca")):
        raise SystemExit(f"headless_e2e: --help failed (rc={rc}): {err!r}")

    rc, out, err = run_and_capture([str(binary), "audit", "--help"])
    controls = ("Up/Down: one line", "wheel: three lines", "PageUp/PageDown: page",
                "Home/End: boundaries", "Tab/Shift-Tab: select action", ": opens command prompt",
                "y: copy full report", "c: copy/print exact replay command",
                "Native Windows clipboard", "CARGO_FMA_OSC52=1", "CARGO_FMA_CLIPBOARD=0")
    if rc != 0 or any(control not in out for control in controls):
        raise SystemExit(f"headless_e2e: audit help controls stale (rc={rc}): {out!r} {err!r}")

    for args, message in ((["--audit-top", "0"], "positive integer"),
                          (["--audit-top"], "positive integer"),
                          (["--audit-top", "2"], "require --audit"),
                          (["--audit-mca"], "require --audit")):
        rc, _, err = run_and_capture([str(binary), "fast", *args])
        if rc == 0 or message not in err:
            raise SystemExit(f"headless_e2e: invalid build audit options {args} returned {rc}: {err}")

    rc, _, err = run_and_capture([str(binary), "audit", "does_not_exist_12345.exe"])
    if rc == 0 or "binary not found" not in err.lower():
        raise SystemExit(f"headless_e2e: missing binary returned rc={rc}: {err!r}")

    rc, _, err = run_and_capture([str(binary), "audit"])
    if rc == 0 or "usage:" not in err.lower():
        raise SystemExit(f"headless_e2e: bare audit returned rc={rc}: {err!r}")

    if shutil.which("rustc") and shutil.which("cargo"):
        verify_smoke_project(binary)
    else:
        raise SystemExit("headless_e2e: rustc/cargo required on PATH")

    verify_jit_audit(binary)
    verify_cli_parity(binary)
    print("headless_e2e: PASS (fast + contract + nuclear, audit pass-throughs, FMA3 > 0, filters/matrix, native/RyuJIT, diff/JSON and CI gate).")
    return 0


import argparse
import codecs
import time
import unicodedata

if os.name == "nt":
    import ctypes as C
    from ctypes import wintypes as W
    import msvcrt
    import queue
    import threading
elif os.name == "posix":
    import errno
    import fcntl
    import pty
    import select
    import signal
    import struct
    import termios

class Screen:
    """Incremental VT cell model; unknown cursor-affecting sequences fail closed."""
    def __init__(self, cols, rows, send=None):
        self.cols, self.rows = cols, rows
        self.grid = [self.blank() for _ in range(rows)]
        self.x = self.y = 0
        self.top, self.bottom = 0, rows - 1
        self.saved = (0, 0)
        self.wrap = True
        self.wrap_pending = False
        self.visible = True
        self.modes = set()
        self.pending = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("strict")
        self.send = send
        self.history = []
        self.last = " "

    def blank(self):
        return [" "] * self.cols

    def snapshot(self):
        return tuple("".join(row).rstrip() for row in self.grid)

    def resize(self, cols, rows):
        if (cols, rows) == (self.cols, self.rows):
            return
        old = self.grid
        self.cols, self.rows = cols, rows
        self.grid = [(row[:cols] + [" "] * cols)[:cols] for row in old[:rows]]
        self.grid += [self.blank() for _ in range(rows - len(self.grid))]
        self.x, self.y = min(self.x, cols - 1), min(self.y, rows - 1)
        self.top, self.bottom = 0, rows - 1
        self.wrap_pending = False

    def scroll(self, count=1, reverse=False):
        for _ in range(min(count, self.bottom - self.top + 1)):
            if reverse:
                del self.grid[self.bottom]
                self.grid.insert(self.top, self.blank())
            else:
                removed = self.grid.pop(self.top)
                if self.top == 0:
                    self.history.append("".join(removed).rstrip())
                self.grid.insert(self.bottom, self.blank())

    def lf(self):
        self.wrap_pending = False
        if self.y == self.bottom:
            self.scroll()
        else:
            self.y = min(self.y + 1, self.rows - 1)

    def put(self, char):
        if unicodedata.combining(char):
            if self.x:
                self.grid[self.y][self.x - 1] += char
            return
        width = 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
        if self.wrap_pending or self.x + width > self.cols:
            if self.wrap:
                self.x = 0
                self.lf()
            self.wrap_pending = False
        self.grid[self.y][self.x] = char
        if width == 2 and self.x + 1 < self.cols:
            self.grid[self.y][self.x + 1] = " "
        self.last = char
        if self.x + width >= self.cols:
            self.x = self.cols - 1
            self.wrap_pending = self.wrap
        else:
            self.x += width

    def csi(self, raw, final):
        private = raw.startswith(("?", ">", "!", "="))
        param = raw[1:] if private else raw
        # Intermediates are accepted only for known non-positioning commands.
        if final == "q" and param.endswith(" "):
            return
        if final == "m":
            return
        if ":" in param:
            raise AssertionError(f"unknown CSI {raw}{final}")
        if param and not all(c in "0123456789;" for c in param):
            raise AssertionError(f"unknown CSI {raw}{final}")
        args = [int(x) if x else 0 for x in param.split(";")] if param else [0]
        n = args[0] or 1
        if final in "hl":
            for mode in args:
                key = (raw[:1] if private else "", mode)
                if final == "h":
                    self.modes.add(key)
                else:
                    self.modes.discard(key)
                if key == ("?", 7):
                    self.wrap = final == "h"
                if key == ("?", 25):
                    self.visible = final == "h"
                if key in (("?", 47), ("?", 1047), ("?", 1049)):
                    raise AssertionError("unexpected alternate screen")
            return
        if final == "t":
            if args[0] == 8 and len(args) == 3:
                self.resize(args[2], args[1])
            return
        if final == "n":
            if args[0] == 6 and self.send:
                self.send(f"\x1b[{self.y+1};{self.x+1}R".encode())
            return
        if final in "c":
            return
        if private:
            raise AssertionError(f"unknown private CSI {raw}{final}")
        self.wrap_pending = False
        if final in "Hf":
            self.y = min((args[0] or 1) - 1, self.rows - 1)
            self.x = min(((args[1] if len(args) > 1 else 0) or 1) - 1, self.cols - 1)
        elif final in "G\u0060":
            self.x = min(n - 1, self.cols - 1)
        elif final == "d":
            self.y = min(n - 1, self.rows - 1)
        elif final == "A":
            self.y = max(0, self.y - n)
        elif final in "Be":
            self.y = min(self.rows - 1, self.y + n)
        elif final in "Ca":
            self.x = min(self.cols - 1, self.x + n)
        elif final == "D":
            self.x = max(0, self.x - n)
        elif final == "E":
            self.y = min(self.rows - 1, self.y + n)
            self.x = 0
        elif final == "F":
            self.y = max(0, self.y - n)
            self.x = 0
        elif final == "J":
            if args[0] in (2, 3):
                if args[0] == 2:
                    self.grid = [self.blank() for _ in range(self.rows)]
            elif args[0] == 0:
                self.grid[self.y][self.x:] = [" "] * (self.cols - self.x)
                for i in range(self.y + 1, self.rows):
                    self.grid[i] = self.blank()
            elif args[0] == 1:
                for i in range(self.y):
                    self.grid[i] = self.blank()
                self.grid[self.y][:self.x+1] = [" "] * (self.x+1)
            else:
                raise AssertionError(f"unknown erase display {raw}")
        elif final == "K":
            if args[0] == 0:
                self.grid[self.y][self.x:] = [" "] * (self.cols-self.x)
            elif args[0] == 1:
                self.grid[self.y][:self.x+1] = [" "] * (self.x+1)
            elif args[0] == 2:
                self.grid[self.y] = self.blank()
            else:
                raise AssertionError(f"unknown erase line {raw}")
        elif final == "X":
            end = min(self.cols, self.x+n)
            self.grid[self.y][self.x:end] = [" "] * (end-self.x)
        elif final == "P":
            row = self.grid[self.y]
            del row[self.x:self.x+n]
            row.extend([" "] * (self.cols-len(row)))
        elif final == "@":
            row = self.grid[self.y]
            row[self.x:self.x] = [" "] * min(n, self.cols)
            del row[self.cols:]
        elif final in "LM":
            if self.top <= self.y <= self.bottom:
                for _ in range(min(n, self.bottom-self.y+1)):
                    if final == "L":
                        self.grid.pop(self.bottom)
                        self.grid.insert(self.y, self.blank())
                    else:
                        self.grid.pop(self.y)
                        self.grid.insert(self.bottom, self.blank())
        elif final == "S":
            self.scroll(n)
        elif final == "T":
            self.scroll(n, True)
        elif final == "r":
            self.top = n-1
            self.bottom = (args[1] if len(args)>1 and args[1] else self.rows)-1
            assert 0 <= self.top <= self.bottom < self.rows
            self.x = self.y = 0
        elif final == "s":
            self.saved = (self.x, self.y)
        elif final == "u":
            self.x, self.y = self.saved
        elif final == "b":
            for _ in range(n):
                self.put(self.last)
        else:
            raise AssertionError(f"unknown CSI {raw}{final}")

    def feed(self, data):
        s = self.pending + self.decoder.decode(data)
        self.pending = ""
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == "\x1b":
                if i+1 == len(s):
                    break
                kind = s[i+1]
                if kind == "[":
                    match = re.match(r"\x1b\[([0-?]*[ -/]*)([@-~])", s[i:])
                    if not match:
                        break
                    self.csi(*match.groups())
                    i += match.end()
                    continue
                if kind in "]P_^":
                    # OSC and DCS terminate with BEL (OSC) or ST.
                    end = re.search(r"\x1b\\|\x07", s[i+2:])
                    if not end:
                        break
                    i += 2+end.end()
                    continue
                if kind in "()":
                    if i+2 >= len(s):
                        break
                    i += 3
                    continue
                if kind == "7":
                    self.saved = (self.x, self.y)
                elif kind == "8":
                    self.x, self.y = self.saved
                elif kind == "D":
                    self.lf()
                elif kind == "E":
                    self.x = 0
                    self.lf()
                elif kind == "M":
                    if self.y == self.top:
                        self.scroll(reverse=True)
                    else:
                        self.y -= 1
                elif kind not in "=>":
                    raise AssertionError(f"unknown ESC {kind!r}")
                i += 2
                continue
            if ch == "\r":
                self.x, self.wrap_pending = 0, False
            elif ch == "\n":
                self.lf()
            elif ch == "\b":
                self.x, self.wrap_pending = max(0, self.x-1), False
            elif ch == "\t":
                self.x = min(self.cols-1, (self.x//8+1)*8)
            elif ord(ch) >= 32 and ch != "\x7f":
                self.put(ch)
            i += 1
        self.pending = s[i:]
        if len(self.pending) > 65536:
            raise AssertionError("unterminated VT escape")


if os.name == 'nt':
    K = C.WinDLL("kernel32", use_last_error=True)
    H, P, D, B, SZ = W.HANDLE, C.c_void_p, W.DWORD, W.BOOL, C.c_size_t

    class Coord(C.Structure):
        _fields_ = [("X", C.c_short), ("Y", C.c_short)]

    class StartupInfo(C.Structure):
        _fields_ = [("cb", D), ("lpReserved", W.LPWSTR), ("lpDesktop", W.LPWSTR),
                    ("lpTitle", W.LPWSTR)] + [(n, D) for n in
                    ("dwX", "dwY", "dwXSize", "dwYSize", "dwXCountChars",
                     "dwYCountChars", "dwFillAttribute", "dwFlags")] + [
                    ("wShowWindow", W.WORD), ("cbReserved2", W.WORD),
                    ("lpReserved2", P), ("hStdInput", H), ("hStdOutput", H), ("hStdError", H)]

    class StartupInfoEx(C.Structure):
        _fields_ = [("StartupInfo", StartupInfo), ("lpAttributeList", P)]

    class ProcessInfo(C.Structure):
        _fields_ = [("hProcess", H), ("hThread", H), ("dwProcessId", D), ("dwThreadId", D)]

    class CursorInfo(C.Structure):
        _fields_ = [("size", D), ("visible", B)]

    class BasicJobLimits(C.Structure):
        _fields_ = [("per_process_time", C.c_int64), ("per_job_time", C.c_int64),
                    ("flags", D), ("min_ws", SZ), ("max_ws", SZ),
                    ("active_processes", D), ("affinity", SZ), ("priority", D), ("scheduling", D)]

    class IoCounters(C.Structure):
        _fields_ = [(name, C.c_uint64) for name in
                    ("read_ops", "write_ops", "other_ops", "read_bytes", "write_bytes", "other_bytes")]

    class ExtendedJobLimits(C.Structure):
        _fields_ = [("basic", BasicJobLimits), ("io", IoCounters),
                    ("process_mem", SZ), ("job_mem", SZ), ("peak_process_mem", SZ), ("peak_job_mem", SZ)]

    def bind(name, args, result):
        fn = getattr(K, name)
        fn.argtypes, fn.restype = args, result

    for name, args, result in [
        ("CreatePipe", [C.POINTER(H), C.POINTER(H), P, D], B),
        ("CreatePseudoConsole", [Coord, H, H, D, C.POINTER(H)], C.c_long),
        ("ResizePseudoConsole", [H, Coord], C.c_long),
        ("ClosePseudoConsole", [H], None),
        ("CloseHandle", [H], B),
        ("InitializeProcThreadAttributeList", [P, D, D, C.POINTER(SZ)], B),
        ("UpdateProcThreadAttribute", [P, D, SZ, P, SZ, P, P], B),
        ("DeleteProcThreadAttributeList", [P], None),
        ("CreateProcessW", [W.LPCWSTR, W.LPWSTR, P, P, B, D, P, W.LPCWSTR,
                            C.POINTER(StartupInfoEx), C.POINTER(ProcessInfo)], B),
        ("GetStdHandle", [D], H), ("SetStdHandle", [D, H], B),
        ("GetConsoleMode", [H, C.POINTER(D)], B),
        ("GetConsoleCursorInfo", [H, C.POINTER(CursorInfo)], B),
        ("WaitForSingleObject", [H, D], D),
        ("GetExitCodeProcess", [H, C.POINTER(D)], B),
        ("TerminateProcess", [H, W.UINT], B),
        ("CreateJobObjectW", [P, W.LPCWSTR], H),
        ("SetInformationJobObject", [H, C.c_int, P, D], B),
        ("AssignProcessToJobObject", [H, H], B),
        ("TerminateJobObject", [H, W.UINT], B),
        ("ResumeThread", [H], D),
    ]:
        bind(name, args, result)

    def check(ok):
        if not ok:
            raise C.WinError(C.get_last_error())

    def hresult(hr):
        if hr != 0:
            raise RuntimeError(f"ConPTY HRESULT {hr & 0xffffffff:#x}")

    def modes():
        values = []
        for index in (-10, -11):
            value = D()
            check(K.GetConsoleMode(K.GetStdHandle(index), C.byref(value)))
            values.append(value.value)
        cursor = CursorInfo()
        check(K.GetConsoleCursorInfo(K.GetStdHandle(-11), C.byref(cursor)))
        return {"input": values[0], "output": values[1],
                "cursor_size": cursor.size, "cursor_visible": bool(cursor.visible)}

    def wrapper(state_path, argv):
        """Remain attached after the real child exits, to verify restoration."""
        before = modes()
        assert sys.stdin.isatty() and sys.stdout.isatty(), "wrapper not attached"
        # No shell; subprocess inherits the actual ConPTY console.
        result = subprocess.run(argv, check=False)
        after = modes()
        Path(state_path).write_text(json.dumps({"before": before, "after": after,
                                               "exit": result.returncode}), encoding="utf-8")
        print(f"\nWRAPPER_EXIT {result.returncode} RESTORED {before == after}", flush=True)
        return 0 if result.returncode == 0 and before == after else 1


    class ConPTY:
        def __init__(self, argv, cwd, cols=160, rows=32, env=None):
            self.pc = H()
            self.pi = ProcessInfo()
            self.job = None
            self.fd_in = self.fd_out = None
            self.reader = None
            self.chunks = queue.Queue()
            self.transcript = bytearray()
            self.screen = Screen(cols, rows, self.send)
            self.last_output = time.monotonic()
            self.expect_output_after = None
            self.closed = False
            ir, iw, rr, rw = H(), H(), H(), H()
            attrs = None
            initialized = False
            try:
                check(K.CreatePipe(C.byref(ir), C.byref(iw), None, 65536))
                check(K.CreatePipe(C.byref(rr), C.byref(rw), None, 65536))
                hresult(K.CreatePseudoConsole(Coord(cols, rows), ir, rw, 0, C.byref(self.pc)))
                K.CloseHandle(ir); ir = H()
                K.CloseHandle(rw); rw = H()
                size = SZ()
                K.InitializeProcThreadAttributeList(None, 1, 0, C.byref(size))
                attrs = C.create_string_buffer(size.value)
                check(K.InitializeProcThreadAttributeList(attrs, 1, 0, C.byref(size)))
                initialized = True
                check(K.UpdateProcThreadAttribute(attrs, 0, 0x20016, self.pc, C.sizeof(self.pc), None, None))
                si = StartupInfoEx()
                si.StartupInfo.cb = C.sizeof(si)
                si.lpAttributeList = C.cast(attrs, P)
                cmd = C.create_unicode_buffer(subprocess.list2cmdline(argv))
                # SetEnvironmentVariableW/CRT environment updates can turn an
                # empty value into a missing variable. Pass an explicit Unicode
                # environment block when testing environment precedence.
                if env is None:
                    env = os.environ.copy()
                    env.pop("CARGO_FMA_OSC52", None)
                    env["CARGO_FMA_CLIPBOARD"] = "0"
                environment = None
                creation_flags = 0x80000 | 0x4
                if env is not None:
                    entries = sorted(env.items(), key=lambda item: item[0].upper())
                    block = "\0".join(f"{key}={value}" for key, value in entries) + "\0"
                    environment = C.create_unicode_buffer(block)
                    creation_flags |= 0x400  # CREATE_UNICODE_ENVIRONMENT
                # The CoS parent uses redirected pipes. Temporarily clear Win32
                # standard handles so the child attaches to the pseudoconsole.
                saved = [(n, K.GetStdHandle(n)) for n in (-10, -11, -12)]
                try:
                    for n, _ in saved:
                        check(K.SetStdHandle(n, None))
                    check(K.CreateProcessW(argv[0], cmd, None, None, False,
                                           creation_flags, environment, str(cwd), C.byref(si), C.byref(self.pi)))
                finally:
                    for n, handle in saved:
                        check(K.SetStdHandle(n, handle))
                self.job = K.CreateJobObjectW(None, None)
                check(self.job)
                limits = ExtendedJobLimits()
                limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
                check(K.SetInformationJobObject(self.job, 9, C.byref(limits), C.sizeof(limits)))
                check(K.AssignProcessToJobObject(self.job, self.pi.hProcess))
                self.fd_in = msvcrt.open_osfhandle(iw.value, os.O_BINARY); iw = H()
                self.fd_out = msvcrt.open_osfhandle(rr.value, os.O_BINARY); rr = H()
                def reader():
                    try:
                        while True:
                            block = os.read(self.fd_out, 8192)
                            if not block:
                                break
                            self.chunks.put(block)
                    except OSError:
                        pass
                    finally:
                        self.chunks.put(None)
                self.reader = threading.Thread(target=reader, daemon=True)
                self.reader.start()
                if K.ResumeThread(self.pi.hThread) == 0xffffffff:
                    raise C.WinError(C.get_last_error())
            except BaseException:
                self.close()
                raise
            finally:
                if initialized:
                    K.DeleteProcThreadAttributeList(attrs)
                for handle in (ir, iw, rr, rw):
                    if handle:
                        K.CloseHandle(handle)

        def send(self, data):
            assert self.fd_in is not None
            assert len(data) < 4096
            self.expect_output_after = len(self.transcript)
            if os.write(self.fd_in, data) != len(data):
                raise OSError("short ConPTY input write")

        def mouse(self, x, y, down):
            assert 0 <= x < self.screen.cols and 0 <= y < self.screen.rows
            self.send(f"\x1b[<0;{x+1};{y+1}{'M' if down else 'm'}".encode())

        def click(self, x, y):
            assert 0 <= x < self.screen.cols and 0 <= y < self.screen.rows
            self.send(f"\x1b[<0;{x+1};{y+1}M\x1b[<0;{x+1};{y+1}m".encode())

        def resize(self, cols, rows):
            self.pump()
            self.expect_output_after = len(self.transcript)
            hresult(K.ResizePseudoConsole(self.pc, Coord(cols, rows)))
            # Modern ConPTY also emits CSI 8;rows;cols t. Keep a fallback
            # for builds that do not emit that sequence.
            self.screen.resize(cols, rows)

        def pump(self):
            while True:
                try:
                    block = self.chunks.get_nowait()
                except queue.Empty:
                    break
                if block is None:
                    continue
                self.transcript.extend(block)
                if len(self.transcript) > 8 * 1024 * 1024:
                    raise AssertionError("ConPTY output budget exceeded")
                self.screen.feed(block)
                self.last_output = time.monotonic()

        def wait(self, predicate, label, timeout=15):
            deadline = time.monotonic()+timeout
            while time.monotonic() < deadline:
                self.pump()
                lines = self.screen.snapshot()
                fresh = self.expect_output_after is None or len(self.transcript) > self.expect_output_after
                if fresh and predicate(lines) and time.monotonic()-self.last_output >= .15:
                    self.expect_output_after = None
                    return lines
                if K.WaitForSingleObject(self.pi.hProcess, 0) == 0:
                    self.pump()
                    if predicate(self.screen.snapshot()):
                        return self.screen.snapshot()
                    raise AssertionError(f"child exited before {label}\n{self.dump()}")
                time.sleep(.025)
            raise AssertionError(f"timeout waiting for {label}\n{self.dump()}")

        def frame(self, predicate=lambda lines: True, label="report", timeout=15):
            return self.wait(lambda lines: lines[-1].startswith("audit>")
                             and predicate(lines), label, timeout)

        def unchanged(self, before, label):
            deadline = time.monotonic()+.5
            while time.monotonic() < deadline:
                self.pump()
                assert self.screen.snapshot() == before, f"{label} changed the visible frame\n{self.dump()}"
                time.sleep(.025)
            self.expect_output_after = None

        def dump(self):
            return "\n".join(f"{i:02} {line}" for i, line in enumerate(self.screen.snapshot()))

        def exit(self, timeout=10):
            deadline = time.monotonic()+timeout
            while time.monotonic()<deadline:
                self.pump()
                if K.WaitForSingleObject(self.pi.hProcess, 0)==0:
                    self.pump()
                    result = D()
                    check(K.GetExitCodeProcess(self.pi.hProcess, C.byref(result)))
                    return result.value
                time.sleep(.025)
            raise AssertionError("child did not exit within deadline")

        def close(self):
            if self.closed:
                return
            self.closed = True
            if self.pi.hProcess and K.WaitForSingleObject(self.pi.hProcess, 0)!=0:
                if self.job:
                    K.TerminateJobObject(self.job, 1)
                K.TerminateProcess(self.pi.hProcess, 1)
                K.WaitForSingleObject(self.pi.hProcess, 2000)
            if self.job:
                K.CloseHandle(self.job)
                self.job = None
            if self.fd_in is not None:
                os.close(self.fd_in)
                self.fd_in = None
            if self.pc:
                # Close can wait for output consumption on some Windows builds.
                # The dedicated reader remains active until the console closes.
                handle = self.pc
                self.pc = H()
                closer = threading.Thread(target=K.ClosePseudoConsole, args=(handle,), daemon=True)
                closer.start()
                closer.join(5)
                if closer.is_alive():
                    raise RuntimeError("ClosePseudoConsole exceeded cleanup deadline")
            if self.reader:
                self.reader.join(3)
            if self.fd_out is not None:
                os.close(self.fd_out)
                self.fd_out = None
            for handle in (self.pi.hProcess, self.pi.hThread):
                if handle:
                    K.CloseHandle(handle)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()


elif os.name == 'posix':
    def wrapper(state_path, argv):
        before = termios.tcgetattr(0)
        result = subprocess.run(argv, check=False)
        after = termios.tcgetattr(0)
        # Control-character arrays may contain bytes; compare complete termios
        # structures before serializing rather than losing information.
        Path(state_path).write_text(json.dumps({
            "exit": result.returncode, "before": repr(before), "after": repr(after)
        }), encoding="utf-8")
        return result.returncode

    class ConPTY:
        """Linux PTY with the same test interface as the Windows transport."""
        def __init__(self, argv, cwd, cols=160, rows=32, env=None):
            self.master, self.slave = pty.openpty()
            self.closed = False
            self.proc = None
            self.transcript = bytearray()
            self.last_output = time.monotonic()
            self.expect_output_after = None
            self.screen = Screen(cols, rows, self._reply)
            try:
                self._setsize(cols, rows)
                os.set_blocking(self.master, False)
                def controlling_tty():
                    os.setsid()
                    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
                if env is None:
                    env = os.environ.copy()
                    env.pop("CARGO_FMA_OSC52", None)
                    env["CARGO_FMA_CLIPBOARD"] = "0"
                else:
                    env = env.copy()
                self.proc = subprocess.Popen(
                    argv, cwd=cwd, stdin=self.slave, stdout=self.slave,
                    stderr=self.slave, preexec_fn=controlling_tty, env=env,
                    close_fds=True)
                os.close(self.slave)
                self.slave = None
            except BaseException:
                self.close()
                raise

        def _setsize(self, cols, rows):
            fcntl.ioctl(self.master, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

        def _reply(self, data):
            # Cursor-position report in response to the actual emitted DSR.
            # Do not reset the freshness watermark for a terminal-generated reply.
            deadline = time.monotonic() + 2
            while data:
                if time.monotonic() >= deadline:
                    raise TimeoutError("PTY write deadline")
                if select.select([], [self.master], [], .05)[1]:
                    try:
                        data = data[os.write(self.master, data):]
                    except BlockingIOError:
                        pass

        def send(self, data):
            self.expect_output_after = len(self.transcript)
            self._reply(data)

        def mouse(self, x, y, down):
            assert 0 <= x < self.screen.cols and 0 <= y < self.screen.rows
            self.send(f"\x1b[<0;{x+1};{y+1}{'M' if down else 'm'}".encode())

        def click(self, x, y):
            assert 0 <= x < self.screen.cols and 0 <= y < self.screen.rows
            self.send(f"\x1b[<0;{x+1};{y+1}M\x1b[<0;{x+1};{y+1}m".encode())

        def resize(self, cols, rows):
            self.pump()
            self.expect_output_after = len(self.transcript)
            self.screen.resize(cols, rows)
            self._setsize(cols, rows)

        def pump(self):
            for _ in range(1024):
                try:
                    block = os.read(self.master, 8192)
                except BlockingIOError:
                    break
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not block:
                    break
                self.transcript.extend(block)
                if len(self.transcript) > 8 * 1024 * 1024:
                    raise AssertionError("PTY output budget exceeded")
                self.screen.feed(block)
                self.last_output = time.monotonic()

        def wait(self, predicate, label, timeout=15):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.pump()
                lines = self.screen.snapshot()
                fresh = self.expect_output_after is None or len(self.transcript) > self.expect_output_after
                if fresh and predicate(lines) and time.monotonic() - self.last_output >= .15:
                    self.expect_output_after = None
                    return lines
                if self.proc.poll() is not None:
                    raise AssertionError(f"child exited before {label}\n{self.dump()}")
                select.select([self.master], [], [], .025)
            raise AssertionError(f"timeout waiting for {label}\n{self.dump()}")

        def frame(self, predicate=lambda lines: True, label="report", timeout=15):
            return self.wait(lambda lines: lines[-1].startswith("audit>") and predicate(lines), label, timeout)

        def unchanged(self, before, label):
            deadline = time.monotonic() + .5
            while time.monotonic() < deadline:
                self.pump()
                assert self.screen.snapshot() == before, f"{label} changed frame\n{self.dump()}"
                time.sleep(.025)
            self.expect_output_after = None

        def dump(self):
            return "\n".join(f"{i:02} {line}" for i, line in enumerate(self.screen.snapshot()))

        def exit(self, timeout=10):
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                self.pump()
                result = self.proc.poll()
                if result is not None:
                    self.pump()
                    assert not any(("?", mode) in self.screen.modes for mode in (1000, 1002, 1003, 1006)), self.screen.modes
                    return result
                time.sleep(.025)
            raise AssertionError("child did not exit within deadline")

        def close(self):
            if self.closed:
                return
            self.closed = True
            if self.proc is not None and self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.proc.wait(timeout=5)
            for fd in (self.master, self.slave):
                if fd is not None:
                    os.close(fd)


def contains(lines, needle):
    return any(needle in line for line in lines)

def locate(lines, needle, row_test=lambda line: True):
    matches = [(line.index(needle), y) for y, line in enumerate(lines)
               if needle in line and row_test(line)]
    assert len(matches) == 1, (needle, matches, lines)
    return matches[0]

def rank_row(lines, rank):
    pattern = re.compile(rf"#%d(?:\s|$)" % rank)
    return locate(lines, f"#{rank}", lambda line: bool(pattern.search(line)) and "|" in line)

def prompt(pty, text):
    pty.send(b":")
    pty.wait(lambda lines: lines[-1] == ":" or lines[-1].startswith(": "), "command prompt")
    pty.send(text.encode("utf-8") + b"\r")

def search(pty, text, predicate):
    pty.send(b"/")
    pty.wait(lambda lines: lines[-1] == "/" or lines[-1].startswith("/ "), "search prompt")
    pty.send(text.encode("ascii") + b"\r")
    return pty.frame(predicate, "search result")

def page_marker(lines):
    return next((line for line in lines if line.startswith("-- lines ")), "")

def page_bounds(lines):
    match = re.fullmatch(r"-- lines (\d+)-(\d+) of (\d+) --", page_marker(lines))
    assert match, lines
    return tuple(map(int, match.groups()))


def test_scroll(terminal, lines):
    first, last, total = page_bounds(lines)
    capacity = last - first + 1
    assert first == 1 and total >= capacity + 3, (first, last, total)

    def move(event, start, label):
        terminal.send(event)
        expected = f"-- lines {start}-{min(start + capacity - 1, total)} of {total} --"
        return terminal.frame(lambda s: page_marker(s) == expected, label)

    move(b"\x1b[B", 2, "Down scrolls exactly one line")
    move(b"\x1b[A", 1, "Up scrolls exactly one line")
    # SGR wheel events go through the terminal's real mouse input transport.
    move(b"\x1b[<65;2;3M", 4, "wheel down scrolls exactly three lines")
    move(b"\x1b[<64;2;3M", 1, "wheel up scrolls exactly three lines")
    move(b"\x1b[6~", min(capacity + 1, total - capacity + 1), "PageDown scrolls one page or reaches end")
    move(b"\x1b[5~", 1, "PageUp scrolls one page")
    move(b"\x1b[F", total - capacity + 1, "End reaches last full page")
    return move(b"\x1b[H", 1, "Home reaches first page")

def make_fixture(path):
    # Both functions share an exact name and are modelable by LLVM. The
    # second has more instructions; explicit insns sort makes it rank #1.
    path.write_text(
        "; Assembly listing for method Game.Duplicate:Kernel() (FullOpts)\n"
        "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n"
        "0F58C1 addps xmm0,xmm1\nC3 ret\n; Total bytes of code 4\n"
        "; Assembly listing for method Game.Duplicate:Kernel() (FullOpts)\n"
        "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n"
        "0F59C2 mulps xmm0,xmm2\n0F58C3 addps xmm0,xmm3\nC3 ret\n"
        "; Total bytes of code 7\n", encoding="ascii")

def one_shot(exe, cwd, args):
    result = subprocess.run([str(exe), "audit", *args], cwd=cwd,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=30, check=False, encoding="utf-8")
    assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
    return result.stdout

def test_real(exe, llvm, root):
    fixture = root / "duplicate methods.asm"
    make_fixture(fixture)
    flags = [fixture.name, "--top", "2", "--sort", "insns"]
    if llvm is not None:
        flags.extend(["--mca", "--mcpu", "znver2", "--llvm-mca", str(llvm)])
    report = json.loads(one_shot(exe, root, [*flags, "--json"]))
    top = report["top_functions"]
    assert len(top) == 2 and top[0]["raw_name"] == top[1]["raw_name"], top
    rvas = [f["start_va"] - report["image_base"] for f in top]
    assert rvas == [0x10, 0x0], rvas
    assert all((f["mca"] is not None) == (llvm is not None) for f in top), top
    print("JSON oracle: duplicate-name ranks", rvas, flush=True)
    if llvm is not None:
        print("LLVM IPC oracle:", [f["mca"]["ipc"] for f in top], flush=True)
    else:
        print("SKIP only actual IPC/MCA actions: llvm-mca unavailable", flush=True)

    def launch(label, cols=160, rows=18):
        state = root / (label + ".json")
        argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--wrapper", str(state),
                str(exe), "audit", *flags, "--interactive", "--color=always"]
        return ConPTY(argv, root, cols, rows), state

    def restored(pty, state):
        result = pty.exit()
        data = json.loads(state.read_text(encoding="utf-8"))
        assert data["exit"] == 0 and data["before"] == data["after"] and result == 0, data
        print("restored:", data, flush=True)

    pty, state = launch("quit")
    try:
        lines = pty.frame(label="initial interactive frame", timeout=30)
        test_scroll(pty, lines)
        lines = search(pty, "#1", lambda s: contains(s, "#1") and contains(s, "#2"))
        # Native keyboard selection traverses the actual visible actions.
        assert contains(lines, "Selected: Inspect 0x10"), lines
        pty.send(b"\t")
        next_selection = "Selected: MCA 0x10 (znver2)" if llvm is not None else "Selected: Inspect 0x0"
        pty.frame(lambda s: contains(s, next_selection), "Tab selects next action")
        pty.send(b"\x1b[Z")
        lines = pty.frame(lambda s: contains(s, "Selected: Inspect 0x10"), "Shift-Tab selects inspect")
        x, y = rank_row(lines, 1)
        pty.click(0, y)  # Gutter is not an actionable cell.
        pty.unchanged(lines, "non-action gutter click")
        pty.mouse(x, y, True)
        pty.unchanged(lines, "rank press without release")
        pty.mouse(x, y, False)
        lines = pty.frame(lambda s: contains(s, "rva=0x000010"), "rank click")
        assert contains(lines, "mulps") and contains(lines, "addps"), lines
        assert not contains(lines, "rva=0x000000"), lines
        # Deliberately deliver release only after the new page is visible.
        pty.mouse(x, y, False)
        pty.unchanged(lines, "left-button release")
        pty.send(b"b")
        pty.frame(lambda s: not contains(s, "audit --inspect:"), "back")
        lines = search(pty, "#1", lambda s: contains(s, "#2"))
        # Click the visible duplicate name on the second row, not a rank.
        _, y = rank_row(lines, 2)
        match = re.search(r"#2\s+(\S+)", lines[y])
        assert match, lines[y]
        pty.click(match.start(1), y)
        lines = pty.frame(lambda s: contains(s, "rva=0x000000"), "name click")
        assert contains(lines, "addps") and not contains(lines, "mulps"), lines
        pty.send(b"b")
        pty.frame(lambda s: not contains(s, "audit --inspect:"), "back from second")
        lines = search(pty, "#1", lambda s: contains(s, "#1") and contains(s, "#2"))
        if llvm is not None:
            # Find actual IPC cell by pipe columns; table row has Insns/PkdFP/Unfus
            # followed by IPC/RThru/Bottleneck. Match the value against JSON.
            _, y = rank_row(lines, 1)
            cells = list(re.finditer(r"[^|]+", lines[y]))
            assert len(cells) >= 7, lines[y]
            ipc = cells[-3]
            assert ipc.group().strip() == f"{top[0]['mca']['ipc']:.2f}", lines[y]
            pty.click(ipc.start()+len(ipc.group())-len(ipc.group().lstrip()), y)
            lines = pty.frame(lambda s: contains(s, "llvm-mca -mcpu=znver2"), "IPC click")
            assert contains(lines, "rva=0x10") and contains(lines, "IPC:"), lines
        # Select the same address through the keyboard, whether returning
        # from a modeled detail or staying on the unmodeled function table.
        assert contains(lines, "Selected: Inspect 0x10"), lines
        pty.send(b"c")
        lines = pty.wait(lambda s: contains(s, "Replay command") and contains(s, "--inspect 0x10"),
                         "copyable replay")
        pty.send(b"\r")
        pty.frame(lambda s: contains(s, "Selected: Inspect 0x10"), "return from replay")
        pty.send(b"\r")
        lines = pty.frame(lambda s: contains(s, "rva=0x000010"), "keyboard exact inspect")
        assert contains(lines, "mulps"), lines
        pty.resize(112, 25)
        lines = pty.frame(lambda s: contains(s, "rva=0x000010"), "resized inspection")
        assert len(lines) == 25
        pty.send(b"b")
        if llvm is not None:
            pty.frame(lambda s: contains(s, "llvm-mca -mcpu=znver2"), "back to cached detail")
            pty.send(b"b")
        pty.frame(lambda s: not contains(s, "llvm-mca -mcpu=znver2"), "back to report")
        lines = search(pty, "#1", lambda s: contains(s, "#1"))
        x, y = rank_row(lines, 1)
        pty.click(x, y)
        pty.frame(lambda s: contains(s, "rva=0x000010"), "rank click after resize")
        pty.send(b"b")
        pty.frame(lambda s: not contains(s, "audit --inspect:"), "back after resize")
        # Prompt commands and completion are actual keyboard bytes.
        pty.send(b":")
        pty.wait(lambda s: s[-1] == ":" or s[-1].startswith(": "), "prompt")
        pty.send(b"au\t")
        pty.wait(lambda s: contains(s, ": audit"), "Tab completion")
        pty.send(b"\x1b")
        pty.frame(label="escape prompt")
        prompt(pty, "inspect 0x0")
        pty.frame(lambda s: contains(s, "rva=0x000000"), "prompt exact inspect")
        pty.send(b"q")
        restored(pty, state)
        print("PASS rank/name clicks; keyboard/replay; back; paging/search/resize; Tab; q cleanup", flush=True)
        if llvm is not None:
            print("PASS IPC click, exact MCA detail and back navigation", flush=True)
    except BaseException:
        print(pty.dump(), file=sys.stderr)
        raise
    finally:
        (root / "quit.vt").write_bytes(pty.transcript)
        pty.close()

    pty, state = launch("interrupt")
    try:
        pty.frame(timeout=30)
        pty.send(b"\x03")
        restored(pty, state)
        print("PASS Ctrl-C cleanup", flush=True)
    finally:
        (root / "interrupt.vt").write_bytes(pty.transcript)
        pty.close()

def self_test():
    screen = Screen(12, 4)
    for block in (b"abc\r\n", b"\x1b[2;4H", b"xyz", b"\x1b[", b"2K",
                  b"\x1b[3;1H", b"\x1b[31mred\x1b[0m", b"\x1b[?1003;1006h"):
        screen.feed(block)
    assert screen.snapshot() == ("abc", "", "red", ""), screen.snapshot()
    assert ("?", 1006) in screen.modes
    screen.feed(b"\x1b[4;1Hbottom\r\n")
    assert screen.snapshot() == ("", "red", "bottom", ""), screen.snapshot()
    screen.feed(b"\x1b[8;5;16t\x1b[5;1Hnew")
    assert screen.rows == 5 and screen.cols == 16 and screen.snapshot()[-1] == "new"
    print("PASS incremental VT screen self-test")


def run(argv, cwd, env=None, timeout=90):
    result = subprocess.run([str(x) for x in argv], cwd=cwd, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=timeout, encoding="utf-8", errors="replace")
    if result.returncode:
        raise AssertionError(f"{argv!r}: rc={result.returncode}\n{result.stdout}\n{result.stderr}")
    return result

def audit(exe, root, *args):
    return run([exe, "audit", *args], root)

def tool(name):
    found = find_tool(name)
    if not found:
        raise RuntimeError(f"required tool unavailable: {name}")
    return found

def actual_jit(exe, root):
    root.mkdir()
    dotnet = tool("dotnet")
    sdks = run([dotnet, "--list-sdks"], root).stdout
    majors = [int(x) for x in re.findall(r"^(\d+)\.\d+\.", sdks, re.M)]
    assert majors, sdks
    major = 8 if 8 in majors else max(majors)
    (root / "Fixture.csproj").write_text(
        f'<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        f'<TargetFramework>net{major}.0</TargetFramework><Optimize>true</Optimize>'
        '<ImplicitUsings>enable</ImplicitUsings></PropertyGroup></Project>', encoding="utf-8")
    (root / "Program.cs").write_text(r'''
using System;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
namespace Fixture;
static class A {
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static Vector128<float> Kernel(Vector128<float> a, Vector128<float> b) => a * b + a;
}
static class B {
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static Vector128<float> Kernel(Vector128<float> a, Vector128<float> b) => a + b;
}
static class Program {
    public static void Main() {
        var a = Vector128.Create(2f);
        var b = Vector128.Create(3f);
        Console.WriteLine(A.Kernel(a,b).GetElement(0) + B.Kernel(a,b).GetElement(0));
    }
}
''', encoding="utf-8")
    env = dict(os.environ, DOTNET_CLI_TELEMETRY_OPTOUT="1", DOTNET_NOLOGO="1")
    run([dotnet, "build", "Fixture.csproj", "-c", "Release", "--ignore-failed-sources"], root, env, timeout=180)
    listing = root / "actual jit.asm"
    env.update(DOTNET_JitDisasm="*Kernel*", DOTNET_JitDisasmWithCodeBytes="1",
               DOTNET_TieredCompilation="0", DOTNET_ReadyToRun="0",
               DOTNET_JitStdOutFile=str(listing))
    result = run([dotnet, root / "bin" / "Release" / f"net{major}.0" / "Fixture.dll"], root, env)
    assert result.stdout.strip() == "13", result.stdout
    listing_text = listing.read_text(encoding="utf-8")
    for needle in ("Fixture.A:Kernel", "Fixture.B:Kernel", "Total bytes of code"):
        assert needle in listing_text, listing_text
    assert re.search(r"^\s+[0-9A-Fa-f]{4,}\s+\w+", listing_text, re.M), listing_text
    data = json.loads(audit(exe, root, listing, "--json", "--top", "2", "--sym", "Fixture").stdout)
    top = data["top_functions"]
    assert len(top) == 2, data
    assert all("Kernel" in f["raw_name"] for f in top), top
    rvas = [f["start_va"] - data["image_base"] for f in top]
    assert len(set(rvas)) == 2, rvas
    for rva in rvas:
        report = audit(exe, root, listing, "--inspect", hex(rva), "--color=never").stdout
        assert "Kernel" in report and f"rva=0x{rva:06x}" in report.lower(), report
    print("PASS actual RyuJIT output, two unique RVA inspections:", rvas, flush=True)

def native_pe(exe, root):
    root.mkdir()
    clang, lld, readobj = map(tool, ("clang", "lld-link", "llvm-readobj"))
    (root / "fixture.cpp").write_text(r'''
__declspec(noinline) int hidden_step(int x) {
    volatile int v = x + 7;
    return v * 3;
}
extern "C" __declspec(dllexport) __declspec(noinline) int native_export(int x) {
    volatile int v = hidden_step(x);
    return v + 1;
}
extern "C" int entry() { return native_export(3); }
''', encoding="ascii")
    run([clang, "--target=x86_64-pc-windows-msvc", "-O2", "-c", "fixture.cpp", "-o", "fixture.obj"], root)
    run([lld, "/entry:entry", "/subsystem:console", "/nodefaultlib", "/out:fixture.exe", "fixture.obj"], root)
    pe = root / "fixture.exe"
    hdr = run([readobj, "--file-headers", "--sections", pe], root).stdout
    assert "IMAGE_FILE_MACHINE_AMD64" in hdr and "SymbolCount: 0" in hdr and ".pdata" in hdr, hdr
    assert not list(root.glob("*.pdb")), "unexpected PDB"
    data = json.loads(audit(exe, root, pe, "--json", "--top", "20", "--sort", "insns").stdout)
    top = data["top_functions"]
    synthetic = next((f for f in top if f["raw_name"].startswith("sub_")), None)
    assert synthetic is not None, top
    rva = synthetic["start_va"] - data["image_base"]
    output = audit(exe, root, pe, "--inspect", hex(rva), "--color=never").stdout
    assert f"rva=0x{rva:06x}" in output.lower(), output
    print("PASS actual stripped PE static inspection", hex(rva), flush=True)
    if os.name == "nt":
        provider = Path(os.environ["SystemRoot"]) / "System32" / "dbghelp.dll"
        assert provider.is_file()
        for flags, mode in [([], "mapped"), (["--dbghelp-no-map"], "no-map")]:
            result = audit(exe, root, pe, "--dbghelp", provider, "--top", "20", *flags)
            diagnostics = result.stdout + result.stderr
            assert "provider=" in diagnostics and "dbghelp.dll" in diagnostics.lower(), diagnostics
            assert f"mode={mode}" in diagnostics, diagnostics
            assert "queried=" in diagnostics and "resolved=" in diagnostics, diagnostics
        print("PASS explicit trusted System32 provider mapped/no-map diagnostics", flush=True)

def shell_checks(exe, root, shell):
    root.mkdir()
    candidate = root / "O'Brien input.asm"
    candidate.write_text("; Assembly listing for method Fixture:Kernel() (FullOpts)\nC3 ret\n; Total bytes of code 1\n", encoding="ascii")
    env = dict(os.environ)
    env["PATH"] = str(exe.parent) + os.pathsep + env["PATH"]
    assert exe.name.lower() in ("cargo-fma", "cargo-fma.exe")
    if shell == 'bash':
        bash = tool("bash")
        if os.name == "nt" and "WindowsApps" in bash:
            bash = r"C:\Program Files\Git\bin\bash.exe"
        (root / "complete.bash").write_text(run([exe, "completions", "bash"], root).stdout, encoding="utf-8")
        (root / "probe.bash").write_text(r'''
    set -e
    source ./complete.bash
    check() {
        local expected=$1
        shift
        COMP_WORDS=("$@")
        COMP_CWORD=$(($#-1))
        _cargo_fma_complete
        printf '%s\n' "${COMPREPLY[@]}" | grep -Fx -- "$expected"
    }
    check --interactive cargo-fma audit --inter
    check --interactive cargo fma audit --inter
    check always cargo-fma audit --color = a
    check never cargo-fma audit --color n
    check 10 cargo-fma audit --top 1
    check 80 cargo-fma audit --width 8
    check unfused cargo-fma audit --top 5 --sort un
    check unfused cargo fma audit --top 5 --sort un
    check --interactive cargo-fma audit --width 80 --inter
    check --interactive cargo fma audit --width 80 --inter
    check "O'Brien input.asm" cargo-fma audit "O'B"
    ''', encoding="utf-8")
        result = run([bash, "--noprofile", "--norc", "./probe.bash"], root, env)
        print("PASS Bash generated completion:", result.stdout.strip(), flush=True)
        return
    pwsh = tool("pwsh")
    (root / "complete.ps1").write_text(run([exe, "completions", "powershell"], root).stdout, encoding="utf-8")
    (root / "probe.ps1").write_text(r'''
$ErrorActionPreference = 'Stop'
. ./complete.ps1
function Check([string]$line, [string]$expected) {
    $values = @([System.Management.Automation.CommandCompletion]::CompleteInput(
        $line, $line.Length, $null).CompletionMatches | ForEach-Object ListItemText)
    if ($expected -notin $values) { throw "missing [$expected] from [$line]: $values" }
    Write-Output $expected
}
Check 'cargo-fma audit --inter' '--interactive'
Check 'cargo fma audit --inter' '--interactive'
Check 'cargo-fma audit --color a' 'always'
Check 'cargo-fma audit --color=a' '--color=always'
Check 'cargo-fma audit --top 1' '10'
Check 'cargo-fma audit --width 8' '80'
Check 'cargo-fma audit --top 5 --sort un' 'unfused'
Check 'cargo fma audit --top 5 --sort un' 'unfused'
Check 'cargo-fma audit --width 80 --inter' '--interactive'
Check 'cargo fma audit --width 80 --inter' '--interactive'
Check "cargo-fma audit 'O''B" "O'Brien input.asm"
''', encoding="utf-8")
    result = run([pwsh, "-NoProfile", "-File", "probe.ps1"], root, env)
    print("PASS PowerShell generated completion:", result.stdout.strip(), flush=True)


def clean_env(**overrides):
    env = os.environ.copy()
    for key in ("NO_COLOR", "TERM", "COLUMNS", "CARGO_FMA_OSC52"):
        env.pop(key, None)
    # Never write the real host clipboard in automated terminal tests.
    env["CARGO_FMA_CLIPBOARD"] = "0"
    env.update(overrides)
    return env


def ranking_fixture(path):
    # Same raw symbol name, different code and ranking under insns vs FP.
    path.write_text(
        "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n"
        "B801000000 mov eax,1\n83C001 add eax,1\n83C002 add eax,2\n83C003 add eax,3\nC3 ret\n"
        "; Total bytes of code 15\n"
        "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n"
        "0F59C2 mulps xmm0,xmm2\n0F58C3 addps xmm0,xmm3\nC3 ret\n"
        "; Total bytes of code 7\n", encoding="ascii")


def json_oracle(exe, root, fixture, *flags):
    obj = json.loads(audit(exe, root, fixture, "--json", "--top", "2", *flags).stdout)
    return obj, [f["start_va"] - obj["image_base"] for f in obj["top_functions"]]


def pipe_policy(exe, root, fixture):
    flags = [exe, "audit", fixture, "--top", "2"]
    ansi = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
    for mode, extras, expected in (
        ("auto", {}, False),
        ("auto", {"NO_COLOR": ""}, False),
        ("auto", {"NO_COLOR": "1"}, False),
        ("always", {"NO_COLOR": "1", "TERM": "dumb"}, True),
        ("never", {"TERM": "xterm-256color"}, False),
    ):
        result = run([*flags, "--color", mode], root, clean_env(**extras))
        assert bool(ansi.search(result.stdout)) == expected, (mode, extras, result.stdout)
    def report(mode, env):
        result = run([*flags, "--json", "--color", mode], root, env)
        assert not ansi.search(result.stdout), result.stdout
        data = json.loads(result.stdout)
        # Timings are intentionally non-deterministic; the data schema and
        # analysis metrics must be identical.
        data.pop("decode_ms")
        return data
    assert report("always", clean_env(NO_COLOR="1")) == report("never", clean_env())
    gate = subprocess.run([*map(str, flags), "--json", "--color=always",
                           "--fail-on-unfused", "0"], cwd=root,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          encoding="utf-8", timeout=30)
    assert gate.returncode != 0 and not ansi.search(gate.stdout), gate
    data = json.loads(gate.stdout)
    assert data["unfused_windowed_total"] > 0 and "observed" in gate.stderr, gate
    narrow = run([*flags, "--width", "42", "--print-asm-cmds"], root,
                 clean_env(COLUMNS="120")).stdout
    wide = run([*flags, "--width", "120", "--print-asm-cmds"], root,
               clean_env(COLUMNS="42")).stdout
    implicit = run([*flags, "--print-asm-cmds"], root, clean_env(COLUMNS="42")).stdout
    assert narrow.count("\n") > wide.count("\n"), (narrow, wide)
    def without_timing(text):
        return re.sub(r"\d+(?:\.\d+)?ms", "TIMING", text)
    assert without_timing(narrow) == without_timing(implicit), (narrow, implicit)
    for selector in ("0x0", "0x10"):
        assert f"--inspect {selector}" in narrow and f"--inspect {selector}" in wide
    # Untrusted controls in a parsed method name cannot produce terminal
    # escape sequences or introduce fake rows.
    bad = root / "controls.asm"
    bad.write_text("; Assembly listing for method Fixture.Bad\x1b[2J\x07:Kernel() (FullOpts)\n"
                   "C3 ret\n; Total bytes of code 1\n", encoding="ascii")
    plain = audit(exe, root, bad, "--top", "1", "--expanded", "--color=never").stdout
    assert "Fixture.Bad" in plain and "\x1b" not in plain and "\x07" not in plain, plain
    rejected = subprocess.run([*map(str, flags), "--interactive"], cwd=root,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              encoding="utf-8", timeout=15)
    assert rejected.returncode != 0 and "terminal" in rejected.stderr.lower(), rejected
    print("PASS pipe color precedence, JSON/gate, width, controls, interactive pipe rejection", flush=True)


def tty_policy(exe, root, fixture):
    # Capture actual ANSI from a pseudoterminal; do not infer TTY state from
    # the process return code or call renderer internals.
    colors = re.compile(rb"\x1b\[[0-9;:]*?(?:3[1-7]|9[1-7]|38(?:;[0-9;:]+)?)(?:;[0-9;:]*)?m")
    cases = (
        ("auto", {}, True),
        ("auto", {"NO_COLOR": ""}, True),
        ("auto", {"NO_COLOR": "1"}, False),
        ("auto", {"TERM": "dumb"}, False),
        ("always", {"TERM": "dumb", "NO_COLOR": "1"}, True),
        ("never", {}, False),
    )
    for mode, extras, expected in cases:
        env = clean_env(TERM="xterm-256color")
        env.update(extras)
        if extras.get("NO_COLOR") == "":
            # Confirm the real terminal child sees a present empty value,
            # rather than silently testing the unset case for a second time.
            probe = ConPTY([sys.executable, "-c",
                            "import os; assert 'NO_COLOR' in os.environ and os.environ['NO_COLOR'] == ''; print('EMPTY_NO_COLOR_OK')"],
                           root, 120, 40, env=env)
            try:
                assert probe.exit(timeout=20) == 0, probe.dump()
                assert b"EMPTY_NO_COLOR_OK" in probe.transcript, probe.dump()
            finally:
                probe.close()
        terminal = ConPTY([str(exe), "audit", str(fixture), "--top", "2",
                           "--color", mode], root, 120, 40, env=env)
        try:
            assert terminal.exit(timeout=20) == 0, terminal.dump()
            transcript = bytes(terminal.transcript)
            assert b"Top 2 Functions" in transcript, terminal.dump()
            assert bool(colors.search(transcript)) == expected, (
                mode, extras, expected, repr(transcript[:3000]))
        finally:
            terminal.close()
    print("PASS TTY color precedence (actual PTY output)", flush=True)


def test_navigation(exe, root, fixture):
    data, insn = json_oracle(exe, root, fixture, "--sort", "insns")
    _, packed = json_oracle(exe, root, fixture, "--sort", "packed-fp")
    assert insn == [0, 0x10] and packed == [0x10, 0], (insn, packed)
    assert len({f["raw_name"] for f in data["top_functions"]}) == 1, data
    state = root / "navigation.json"
    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--wrapper", str(state),
            str(exe), "audit", fixture.name, "--top", "2", "--sort", "insns",
            "--interactive", "--color=never"]
    terminal = ConPTY(argv, root, 200, 40)
    try:
        terminal.frame(timeout=30)
        lines = search(terminal, "#1", lambda s: contains(s, "#1") and contains(s, "#2"))
        assert contains(lines, "Selected: Inspect 0x0"), lines
        x, y = rank_row(lines, 1)
        # Every probe uses rendered screen coordinates and passes through the
        # platform's actual terminal input path, including the POSIX PTY.
        terminal.mouse(x, y, False)
        terminal.unchanged(lines, "unmatched release")
        terminal.click(0, y)
        terminal.unchanged(lines, "gutter click")
        space = re.search(r"#1(\s+)\S", lines[y])
        assert space, lines[y]
        terminal.click(space.start(1), y)
        terminal.unchanged(lines, "whitespace between rank and name")
        terminal.mouse(x, y, True)
        terminal.unchanged(lines, "drag press without release")
        # SGR 32 is a left-button motion event. Return to the original
        # cell before release so merely comparing endpoints cannot pass.
        terminal.send(f"\x1b[<32;{x+2};{y+1}M\x1b[<32;{x+1};{y+1}M".encode())
        terminal.unchanged(lines, "drag away and back")
        terminal.mouse(x, y, False)
        terminal.unchanged(lines, "release after drag")
        terminal.mouse(x, y, True)
        terminal.unchanged(lines, "press before keyboard redraw")
        terminal.send(b"\t")
        terminal.frame(lambda s: contains(s, "Selected: Inspect 0x10"), "redraw while pressed")
        terminal.send(b"\x1b[Z")
        lines = terminal.frame(lambda s: contains(s, "Selected: Inspect 0x0"), "restore first selection")
        assert rank_row(lines, 1) == (x, y), lines
        terminal.mouse(x, y, False)
        terminal.unchanged(lines, "stale release after keyboard redraw")
        terminal.mouse(x, y, True)
        terminal.unchanged(lines, "press before resize")
        terminal.resize(180, 41)
        lines = terminal.frame(lambda s: len(s) == 41 and contains(s, "Selected: Inspect 0x0"), "resize while pressed")
        if not any("#1" in line and "|" in line for line in lines):
            lines = search(terminal, "#1", lambda s: contains(s, "#1") and contains(s, "#2"))
        x, y = rank_row(lines, 1)
        terminal.mouse(x, y, False)
        terminal.unchanged(lines, "stale release after resize")
        terminal.mouse(x, y, True)
        terminal.unchanged(lines, "rank press without release")
        terminal.mouse(x, y, False)
        terminal.frame(lambda s: contains(s, "rva=0x000000"), "initial rank exact")
        terminal.send(b"b")
        terminal.frame(lambda s: not contains(s, "--inspect:"), "back")
        prompt(terminal, "--sort packed-fp")
        terminal.frame(lambda s: contains(s, "Sort: packed-fp"), "changed sort")
        lines = search(terminal, "#1", lambda s: contains(s, "#1") and contains(s, "#2"))
        assert contains(lines, "Selected: Inspect 0x10"), lines
        terminal.send(b"c")
        lines = terminal.wait(lambda s: contains(s, "Replay command") and contains(s, "--inspect 0x10"), "exact replay")
        replay = next(line.strip() for line in lines if "--inspect 0x10" in line)
        # Only replay the controlled fixture; execute the actual parsed
        # arguments without invoking a shell or interpreting shell code.
        import shlex
        args = shlex.split(replay)
        assert args[:3] == ["cargo", "fma", "audit"], args
        assert (root / args[3]).resolve() == fixture.resolve(), args
        assert args[-2:] == ["--inspect", "0x10"], args
        assert "mulps" in run([exe, *args[2:]], root).stdout
        terminal.send(b"\r")
        terminal.frame(lambda s: contains(s, "Selected: Inspect 0x10"), "return from replay")
        terminal.send(b"\r")
        lines = terminal.frame(lambda s: contains(s, "rva=0x000010"), "keyboard after re-sort")
        assert contains(lines, "mulps"), lines
        terminal.send(b"b")
        terminal.frame(lambda s: not contains(s, "--inspect:"), "back from second")
        prompt(terminal, "preset matrix")
        terminal.frame(lambda s: contains(s, "2D Cross-Tab Matrix"), "matrix preset")
        prompt(terminal, "preset pressure")
        terminal.frame(lambda s: contains(s, "Top 2 Functions") or contains(s, "Pressure"), "pressure preset")
        terminal.send(b"q")
        assert terminal.exit() == 0, terminal.dump()
        result = json.loads(state.read_text(encoding="utf-8"))
        assert result["before"] == result["after"] and result["exit"] == 0, result
        print("PASS rendered rank, unmatched release/whitespace/drag, redraw/resize interrupted press, re-sort exact keyboard/replay, presets, terminal restoration", flush=True)
    finally:
        terminal.close()


def test_report_copy(exe, root, fixture):
    import base64

    # Keep the physical terminal wider than the explicit logical report width
    # so screen capture is unambiguous. The report still spans several pages.
    controlled = root / "copy-controls.asm"
    controlled.write_text(fixture.read_text(encoding="ascii").replace(
        "Fixture.Duplicate", "Fixture.Duplicate\x1b[2J\x07"), encoding="ascii")
    flags = [controlled.name, "--top", "2", "--sort", "insns", "--expanded", "--width", "100"]
    expected = one_shot(exe, root, [*flags, "--color=never"])

    def normalize(report):
        # Decode timing is the only expected nondeterministic report field.
        return re.sub(r"\d+(?:\.\d+)?ms", "TIMING", "\n".join(
            line.rstrip() for line in report.splitlines()).strip("\n"))

    assert "Fixture.Duplicate" in expected and "\x1b" not in expected and "\x07" not in expected, expected
    assert len(expected.splitlines()) > 18, expected
    assert all(len(line) < 198 for line in expected.splitlines()), expected
    osc52 = re.compile(rb"\x1b\]52;[^;]*;([A-Za-z0-9+/=]+)(?:\x07|\x1b\\)")
    for opt_in in (False, True):
        env = clean_env(TERM="xterm-256color")
        if opt_in:
            env.pop("CARGO_FMA_CLIPBOARD")
            env["CARGO_FMA_OSC52"] = "1"
        state = root / f"copy-{opt_in}.json"
        argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--wrapper", str(state),
                str(exe), "audit", *flags, "--interactive", "--color=always"]
        terminal = ConPTY(argv, root, 200, 18, env=env)
        try:
            lines = terminal.frame(timeout=30)
            assert page_bounds(lines)[0] == 1, lines
            terminal.send(b"\x1b[F")
            lines = terminal.frame(lambda s: page_marker(s) and page_bounds(s)[0] > 1,
                                   "last page before full report copy")
            last_marker = page_marker(lines)
            offset = len(terminal.transcript)
            terminal.send(b"y")
            terminal.wait(lambda s: contains(s, "End of report.") and
                          contains(s, "Enter/Esc: return to report"), "report copy acknowledgement")
            # Scrollback plus the current VT screen reconstructs the complete
            # fallback, including text scrolled out of the visible viewport.
            captured = [*terminal.screen.history, *terminal.screen.snapshot()]
            start = max(i for i, line in enumerate(captured) if line == "Report (plain text):")
            end = next(i for i in range(start + 1, len(captured)) if captured[i] == "End of report.")
            plain = "\n".join(captured[start + 1:end])
            assert normalize(plain) == normalize(expected), (plain, expected)
            matches = osc52.findall(bytes(terminal.transcript[offset:]))
            if opt_in:
                assert len(matches) == 1, repr(bytes(terminal.transcript[offset:]))
                payload = base64.b64decode(matches[0], validate=True).decode("utf-8")
                assert not any(ord(ch) < 32 and ch not in "\r\n" for ch in payload), repr(payload)
                assert normalize(payload) == normalize(expected), (payload, expected)
                assert normalize(payload) == normalize(plain), (payload, plain)
            else:
                assert not matches, matches
            terminal.send(b"\x1b" if opt_in else b"\r")
            terminal.frame(lambda s: page_marker(s) == last_marker, "return from full report copy")
            terminal.send(b"q")
            assert terminal.exit() == 0, terminal.dump()
            restored = json.loads(state.read_text(encoding="utf-8"))
            assert restored["before"] == restored["after"] and restored["exit"] == 0, restored
        finally:
            terminal.close()
    print("PASS full sanitized report fallback and opt-in OSC52 payload, acknowledgement and restoration", flush=True)


def test_diff_navigation(exe, root):
    # Native exports provide a deterministic authoritative pair. Both
    # files are analyzed statically and are never launched.
    base = root / "fixture.exe"
    candidate = root / "candidate.exe"
    source = (root / "fixture.cpp").read_text(encoding="ascii")
    assert "return v + 1;" in source
    (root / "candidate.cpp").write_text(source.replace("return v + 1;", "return v + 7;"), encoding="ascii")
    run([tool("clang"), "--target=x86_64-pc-windows-msvc", "-O2", "-c", "candidate.cpp", "-o", "candidate.obj"], root)
    run([tool("lld-link"), "/entry:entry", "/subsystem:console", "/nodefaultlib", "/out:candidate.exe", "candidate.obj"], root)
    report = json.loads(audit(exe, root, "--diff", base.name, candidate.name, "--json").stdout)
    pair = next(pair for pair in report["pairs"] if pair["candidate"]["raw_name"] == "native_export")
    old_rva = pair["baseline"]["start_va"] - report["baseline"]["image_base"]
    rva = pair["candidate"]["start_va"] - report["candidate"]["image_base"]
    old = audit(exe, root, base.name, "--inspect", hex(old_rva), "--width", "200", "--color=never").stdout
    new = audit(exe, root, candidate.name, "--inspect", hex(rva), "--width", "200", "--color=never").stdout
    # Derive the changed instruction bytes from the actual compiler output;
    # the particular add/lea encoding can vary with LLVM version.
    def machine_bytes(report):
        return {" ".join(m.group(1).split()) for m in re.finditer(
            r"^\s*0x[0-9a-fA-F]+\s+((?:[0-9a-fA-F]{2}\s+)+)\w+", report, re.M)}
    new_only = machine_bytes(new) - machine_bytes(old)
    assert new_only, (old, new)
    state = root / "diff-terminal.json"
    argv = [sys.executable, "-B", str(Path(__file__).resolve()), "--wrapper", str(state),
            str(exe), "audit", base.name, "--top", "5", "--interactive", "--color=never"]
    terminal = ConPTY(argv, root, 200, 40)
    try:
        terminal.frame(timeout=30)
        prompt(terminal, f"preset diff {base.name} {candidate.name}")
        lines = terminal.frame(lambda s: contains(s, "audit --diff:"), "diff preset")
        if not any("native_export" in line and "|" in line for line in lines):
            lines = search(terminal, "native_export", lambda s: contains(s, "native_export"))
        x, y = locate(lines, "native_export", lambda line: "|" in line)
        terminal.mouse(x, y, True)
        terminal.unchanged(lines, "diff name press")
        terminal.mouse(x, y, False)
        lines = terminal.frame(lambda s: contains(s, f"rva=0x{rva:06x}"), "diff candidate target")
        assert contains(lines, f"--inspect: {candidate.name}"), lines
        assert any(contains(lines, sequence) for sequence in new_only), (new_only, lines)
        terminal.send(b"q")
        assert terminal.exit() == 0, terminal.dump()
        restored = json.loads(state.read_text(encoding="utf-8"))
        assert restored["before"] == restored["after"] and restored["exit"] == 0, restored
        print("PASS rendered diff candidate name selects exact candidate RVA and machine bytes", hex(rva), flush=True)
    finally:
        terminal.close()


def find_tool(name):
    path = shutil.which(name)
    if name == "bash" and os.name == "nt" and (not path or "WindowsApps" in path):
        # WindowsApps bash is often a nonfunctional WSL alias, not Git Bash.
        git_bash = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git" / "bin" / "bash.exe"
        return str(git_bash) if git_bash.is_file() else None
    if path:
        # LLVM multicall drivers select their mode from argv[0]. Do not
        # resolve lld-link (or another named alias) to the generic lld binary.
        return str(Path(path).absolute())
    if name not in ("llvm-mca", "llvm-readobj", "clang", "lld-link"):
        return None
    rustc = shutil.which("rustc")
    if rustc:
        info = subprocess.run([rustc, "--print", "sysroot"], capture_output=True,
                              text=True, timeout=15, check=True).stdout.strip()
        exe = name + (".exe" if os.name == "nt" else "")
        matches = list((Path(info) / "lib" / "rustlib").glob(f"*/bin/{exe}"))
        if matches:
            return str(matches[0].absolute())
    for version in range(24, 13, -1):
        path = shutil.which(f"{name}-{version}")
        if path:
            return str(Path(path).absolute())
    return None


def test_tool_alias(root):
    # POSIX packages commonly symlink lld-link to the multicall lld driver.
    if os.name == "posix":
        from unittest.mock import patch
        driver = root / "lld"
        driver.touch()
        alias = root / "lld-link"
        alias.symlink_to(driver)
        with patch("shutil.which", return_value=str(alias)):
            assert find_tool("lld-link") == str(alias.absolute())
        alias.unlink()
        driver.unlink()
        print("PASS tool discovery preserves multicall alias", flush=True)


def verify_cli_parity(binary):
    binary = binary.resolve(strict=True)
    if os.name not in ("nt", "posix"):
        raise RuntimeError(f"unsupported test platform {os.name}")
    # The protected headless script is invoked from CI and must not silently
    # skip core terminal behavior, even if optional external tools are absent.
    with tempfile.TemporaryDirectory(prefix="cargo-fma-parity-") as tmp:
        root = Path(tmp)
        test_tool_alias(root)
        fixture = root / "ranking.asm"
        ranking_fixture(fixture)
        pipe_policy(binary, root, fixture)
        tty_policy(binary, root, fixture)
        self_test()
        os.environ["TERM"] = "xterm-256color"
        os.environ.pop("NO_COLOR", None)
        os.environ.pop("CARGO_FMA_OSC52", None)
        test_navigation(binary, root, fixture)
        test_report_copy(binary, root, fixture)
        llvm = find_tool("llvm-mca")
        test_real(binary, llvm, root)
        dotnet = find_tool("dotnet")
        if dotnet and run([dotnet, "--list-sdks"], root).stdout.strip():
            actual_jit(binary, root / "jit")
        else:
            print("SKIP actual RyuJIT output: dotnet SDK unavailable")
        if all(find_tool(x) for x in ("clang", "lld-link", "llvm-readobj")):
            native_pe(binary, root / "pe")
            test_diff_navigation(binary, root / "pe")
        else:
            print("SKIP native stripped PE and native diff target: clang/lld-link/llvm-readobj unavailable")
        for shell in ("bash", "pwsh"):
            if find_tool(shell):
                shell_checks(binary, root / shell, shell)
            else:
                print(f"SKIP {shell} generated completion: executable unavailable")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--wrapper":
        raise SystemExit(wrapper(sys.argv[2], sys.argv[3:]))
    if len(sys.argv) > 1 and sys.argv[1] == "--parity-exe":
        parser = argparse.ArgumentParser()
        parser.add_argument("--parity-exe", type=Path, required=True)
        args = parser.parse_args()
        verify_cli_parity(args.parity_exe)
        raise SystemExit(0)
    raise SystemExit(main())
