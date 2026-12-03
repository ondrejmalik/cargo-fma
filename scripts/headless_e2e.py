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
        if "via iced-x86 | " not in r_fast.stdout or "Top 2 Functions:" not in r_fast.stdout:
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
        if (r_contract.returncode != 0 or "via iced-x86 | " not in r_contract.stdout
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
        if not re.search(r"FMA3 TOTAL\s*:\s*[1-9][0-9]*\s", audit_out):
            raise SystemExit(f"headless_e2e: nuclear audit reported 0 FMA3 instructions:\n{audit_out}")
        for required_label in (
            "via iced-x86 | ", "Scalar FP (ss/sd)", "128-bit (xmm)", "256-bit (ymm)",
            "True FP Compute", "ISA Generations", "Unfused (win=8)", "Spills & Hazards",
            "Top 1 Functions:",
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
                "via iced-x86 | ", "Top 1 Functions:", "IPC | RThru | Bottleneck",
            )):
                raise SystemExit(f"headless_e2e: MCA audit failed:\n{r_mca.stdout}\n{r_mca.stderr}")
            print("headless_e2e: real post-build MCA forwarding passed")
        else:
            if (r_mca.returncode != 1
                    or "llvm-mca not found in the Rust sysroot or PATH" not in r_mca.stderr
                    or "via iced-x86 | " in r_mca.stdout):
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
    if rc != 0 or any(flag not in out for flag in ("SUBCOMMANDS:", "--audit-top", "--audit-mca")):
        raise SystemExit(f"headless_e2e: --help failed (rc={rc}): {err!r}")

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
    print("headless_e2e: PASS (fast + contract + nuclear, audit pass-throughs, FMA3 > 0, filters/matrix, native/RyuJIT, diff/JSON and CI gate).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
