#!/usr/bin/env python3
"""Headless E2E verification harness for cargo-fma in an isolated scratch environment."""
from __future__ import annotations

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

from scripts.test_env import isolated_run  # noqa: E402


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
    with isolated_run(cmd, prefix="CARGO_FMA") as (sup, _scratch):
        out, err = sup.proc.communicate(timeout=timeout_s)
        return sup.proc.returncode, out, err


def verify_smoke_project(binary: Path) -> None:
    """Build a minimal dot-product crate with `fast` and `nuclear` and audit the output."""
    with tempfile.TemporaryDirectory(prefix="cargo-fma-e2e-") as tmp:
        proj = Path(tmp) / "fma_smoke"
        (proj / "src").mkdir(parents=True)
        (proj / "Cargo.toml").write_text(
            '[package]\nname = "fma_smoke"\nversion = "0.1.0"\nedition = "2024"\n',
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
        bin_rel = Path("target/release") / ("fma_smoke.exe" if os.name == "nt" else "fma_smoke")
        bin_abs = proj / bin_rel

        # 1. `cargo-fma fast --audit <bin>`
        r_fast = subprocess.run(
            [str(binary), "fast", "--audit", str(bin_rel)],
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
        if "via iced-x86 | " not in r_fast.stdout:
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
            [str(binary), "contract", "--audit", str(contract_bin)],
            cwd=proj, env=contract_env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=180,
        )
        if r_contract.returncode != 0 or "via iced-x86 | " not in r_contract.stdout:
            raise SystemExit(f"headless_e2e: contract audit failed:\n{r_contract.stdout}\n{r_contract.stderr}")
        run_contract = subprocess.run([str(proj / contract_bin)], cwd=proj, capture_output=True, text=True, timeout=30)
        if run_contract.returncode != 0 or run_contract.stdout.strip() != "1600":
            raise SystemExit(f"headless_e2e: contract smoke binary output unexpected: {run_contract.stdout!r}")

        # 2. `cargo-fma nuclear --audit <bin>`
        r_nuc = subprocess.run(
            [str(binary), "nuclear", "--audit", str(bin_rel)],
            cwd=proj,
            env=env,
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
        if not re.search(r"FMA3 TOTAL\s*:\s*[1-9][0-9]*\s", audit_out):
            raise SystemExit(f"headless_e2e: nuclear audit reported 0 FMA3 instructions:\n{audit_out}")
        for required_label in (
            "via iced-x86 | ", "Scalar FP (ss/sd)", "128-bit (xmm)", "256-bit (ymm)",
            "True FP Compute", "ISA Generations", "Unfused (win=8)", "Spills & Hazards",
        ):
            if required_label not in audit_out:
                raise SystemExit(f"headless_e2e: nuclear audit missing `{required_label}`:\n{audit_out}")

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
        if r_aud.returncode != 0 or not re.search(r"FMA3 TOTAL\s*:\s*[1-9][0-9]*\s", r_aud.stdout):
            raise SystemExit(f"headless_e2e: standalone audit failed:\n{r_aud.stdout}\n{r_aud.stderr}")

        r_filter = subprocess.run(
            [str(binary), "audit", str(bin_abs), "--fp", "--arith", "--no-zero",
             "--matrix", "width,op", "--fma-window", "4"],
            cwd=proj, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=60,
        )
        if r_filter.returncode != 0:
            raise SystemExit(f"headless_e2e: filtered audit failed:\n{r_filter.stdout}\n{r_filter.stderr}")
        for label in ("via iced-x86 | ", "Active filter", "% of filt", "% of all",
                      "2D Cross-Tab Matrix (width,op)", "Unfused (win=4)"):
            if label not in r_filter.stdout:
                raise SystemExit(f"headless_e2e: filtered audit missing {label}:\n{r_filter.stdout}")
        matched = re.search(r"-> matched (\d+)", r_filter.stdout)
        matrix = r_filter.stdout.split("2D Cross-Tab Matrix", 1)[1]
        rows = [line.split("|") for line in matrix.splitlines() if "|" in line and "TOTAL" not in line]
        if not matched or int(matched[1]) <= 0 or not rows:
            raise SystemExit(f"headless_e2e: empty filtered arithmetic matrix:\n{r_filter.stdout}")
        if any(sum(map(int, row[1].split())) != int(row[2]) for row in rows) or sum(int(row[2]) for row in rows) != int(matched[1]):
            raise SystemExit(f"headless_e2e: inconsistent filtered matrix totals:\n{r_filter.stdout}")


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
        for label in ("via iced-x86 | RyuJIT", "Selected functions : 1", "matched 2",
                      "Packed:Scalar = 1:1 (1.00:1) | lane-weighted ops=5", "2D Cross-Tab Matrix (width,enc)"):
            if result.returncode != 0 or label not in result.stdout:
                raise SystemExit(f"headless_e2e: JIT audit missing {label}:\n{result.stdout}\n{result.stderr}")


def main() -> int:
    binary = build_cargo_fma()

    rc, out, err = run_and_capture([str(binary), "--version"])
    if rc != 0 or not out.strip().startswith("cargo-fma "):
        raise SystemExit(f"headless_e2e: --version failed (rc={rc}): {out!r} {err!r}")

    rc, out, err = run_and_capture([str(binary), "--help"])
    if rc != 0 or "SUBCOMMANDS:" not in out:
        raise SystemExit(f"headless_e2e: --help failed (rc={rc}): {err!r}")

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
    print("headless_e2e: PASS (fast + contract + nuclear, FMA3 > 0, filters/matrix, standalone native and RyuJIT audit).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
