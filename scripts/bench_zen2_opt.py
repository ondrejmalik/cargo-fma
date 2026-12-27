#!/usr/bin/env python3
"""Reproducible physical AMD Zen 2 PE64 benchmark corpus + B A A B harness.

Subcommands:
    build         Compile all 7 standalone C kernels into target/bench-fixtures/
                  and verify deterministic 64-bit FNV-1a checksums.
    verify-corpus Build all fixtures and inspect emitted x86-64 instruction /
                  target pattern counts with llvm-objdump.
    run           Optimize each fixture with cargo-fma, assert bit-identical
                  checksums (or record FP contraction diffs in contract mode),
                  and run scripts/bench_baab.py --mode stdout --unit ns.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
KERNELS_DIR = ROOT / "scripts" / "bench_kernels"
FIXTURES_DIR = ROOT / "target" / "bench-fixtures"
BAAB_SCRIPT = ROOT / "scripts" / "bench_baab.py"
MANIFEST_PATH = FIXTURES_DIR / "manifest.json"
RESULTS_PATH = FIXTURES_DIR / "results.json"

DEFAULT_ABLATION_PASSES = [
    "sse-to-vex",
    "copy-elim",
    "zeroing",
    "rdata-zero-idiom",
    "dead-write",
    "addressing",
    "redundant-test",
    "macro-fusion",
    "memory-fold",
    "spill-elim",
    "vzeroupper-elim",
    "fma-contract",
    "schedule",
    "superopt",
]


@dataclass(frozen=True)
class KernelSpec:
    name: str
    source: str
    cflags: tuple[str, ...]
    hot_symbols: tuple[str, ...]
    target_desc: str
    expected_patterns: tuple[str, ...]


KERNELS: tuple[KernelSpec, ...] = (
    KernelSpec(
        name="sse_vec_physics",
        source="sse_vec_physics.c",
        cflags=("-O2", "-mno-avx", "-fno-slp-vectorize"),
        hot_symbols=("sse_particle_step",),
        target_desc="Legacy SSE2 3D particle update (copies, add/sub/mul, zeroing)",
        expected_patterns=("legacy_sse_arith", "sse_reg_copy"),
    ),
    KernelSpec(
        name="avx2_dot_vhadd",
        source="avx2_dot_vhadd.c",
        cflags=("-O2", "-mavx2"),
        hot_symbols=("avx2_vhadd_lighting",),
        target_desc="AVX2 dot-product & lighting reductions with microcoded vhaddps",
        expected_patterns=("vhaddps",),
    ),
    KernelSpec(
        name="avx2_unfused_fma",
        source="avx2_unfused_fma.c",
        cflags=("-O2", "-mavx2", "-mno-fma", "-ffp-contract=off"),
        hot_symbols=("avx2_unfused_muladd",),
        target_desc="AVX2 vmulps+vaddps pairs (--mode contract FMA contraction)",
        expected_patterns=("vmulps_vaddps_pair",),
    ),
    KernelSpec(
        name="spill_heavy_kernel",
        source="spill_heavy_kernel.c",
        cflags=("-O1", "-mavx2"),
        hot_symbols=("spill_heavy_compute",),
        target_desc="High live YMM register pressure with stack spills & reloads",
        expected_patterns=("stack_spill_store", "stack_spill_load"),
    ),
    KernelSpec(
        name="address_macro_fusion",
        source="address_macro_fusion.c",
        cflags=("-O1",),
        hot_symbols=("addr_macro_step", "addr_macro_loop"),
        target_desc="mov+shl+add, imul 3/5/9, cmp r,0;jcc, separated cmp+jcc, redundant test",
        expected_patterns=("imul_359", "cmp_zero", "redundant_test", "macro_fusion_gap"),
    ),
    KernelSpec(
        name="vzeroupper_hazard",
        source="vzeroupper_hazard.c",
        cflags=("-O2", "-mavx2"),
        hot_symbols=("vzeroupper_hazard_loop", "sse_boundary_helper"),
        target_desc="Mixed AVX2/SSE boundary, redundant vzeroupper, .rdata zero loads",
        expected_patterns=("vzeroupper", "rip_rel_zero_load", "legacy_sse_arith"),
    ),
    KernelSpec(
        name="agu_sched_loop",
        source="agu_sched_loop.c",
        cflags=("-O2", "-mavx2"),
        hot_symbols=("agu_sched_kernel",),
        target_desc="Multi-pointer load/vaddps/store loop (sub_025af9f0 AGU-bound model)",
        expected_patterns=("vex_mem_load", "vex_mem_store", "vaddps"),
    ),
)

LEGACY_SSE_RE = re.compile(
    r"^\s*(?:addps|subps|mulps|divps|addpd|subpd|mulpd|divpd|xorps|xorpd|pxor|andps|orps|movaps|movups|movdqa|movdqu|haddps)\b"
)
SSE_COPY_RE = re.compile(r"^\s*(?:movaps|movups|movdqa|movdqu)\s+(xmm\d+),\s*(xmm\d+)\b")
VHADD_RE = re.compile(r"^\s*(?:v?haddps|v?hsubps)\b")
VMULPS_RE = re.compile(r"^\s*vmulps\b")
VADDPS_RE = re.compile(r"^\s*vaddps\b")
VFMA_RE = re.compile(r"^\s*vfmadd\w*\b")
VZEROUPPER_RE = re.compile(r"^\s*vzeroupper\b")
STACK_STORE_RE = re.compile(r"^\s*v?mov[au]ps\s+(?:ymmword|xmmword)\s+ptr\s+\[(?:rsp|rbp)[^\]]*\],")
STACK_LOAD_RE = re.compile(r"^\s*v?(?:mov[au]ps|addps|subps|mulps)\s+[xy]mm\d+,\s*(?:[xy]mm\d+,\s*)?(?:ymmword|xmmword)\s+ptr\s+\[(?:rsp|rbp)[^\]]*\]")
VEX_LOAD_RE = re.compile(r"^\s*vmov[au]ps\s+[xy]mm\d+,\s*(?:ymmword|xmmword)\s+ptr\s+\[")
VEX_STORE_RE = re.compile(r"^\s*vmov[au]ps\s+(?:ymmword|xmmword)\s+ptr\s+\[")
RIP_LOAD_RE = re.compile(r"^\s*v?mov[au]ps\s+[xy]mm\d+,\s*(?:ymmword|xmmword)\s+ptr\s+\[rip(?:\s*[+-][^\]]*)?\]")
IMUL_359_RE = re.compile(r"^\s*imul\s+\w+,\s*\w+,\s*(?:3|5|9|0x3|0x5|0x9)\b")
CMP_ZERO_RE = re.compile(r"^\s*cmp\s+(\w+),\s*(?:0|0x0)\b")
FLAG_SETTER_RE = re.compile(r"^\s*(?:and|sub|add|xor|or)\s+([a-z0-9]+),")
TEST_SELF_RE = re.compile(r"^\s*test\s+([a-z0-9]+),\s*\1\b")
CMP_TEST_RE = re.compile(r"^\s*(?:cmp|test)\b")
JCC_RE = re.compile(r"^\s*j(?:e|ne|z|nz|a|ae|b|be|g|ge|l|le|s|ns|o|no|p|np)\b")
MOV_RE = re.compile(r"^\s*mov\s+([a-z0-9]+),")
SHL_RE = re.compile(r"^\s*shl\s+([a-z0-9]+),")
ADD_REG_RE = re.compile(r"^\s*add\s+([a-z0-9]+),\s*([a-z0-9]+)\b")


def find_tool(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    candidates = [
        Path(r"C:\Program Files\LLVM\bin") / f"{name}.exe",
        Path(r"C:\Program Files\LLVM\bin") / name,
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    raise RuntimeError(f"Required tool not found on PATH: {name}")


def parse_kernel_stdout(exe_path: Path) -> dict[str, Any]:
    res = subprocess.run([str(exe_path)], capture_output=True, text=True, check=True)
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    if not lines:
        raise ValueError(f"{exe_path.name}: missing stdout JSON output")
    data = json.loads(lines[-1])
    if not isinstance(data, dict) or "value" not in data or data.get("unit") != "ns" or "checksum" not in data:
        raise ValueError(f"{exe_path.name}: invalid stdout JSON payload: {lines[-1]!r}")
    return data


def compile_kernel(clang: str, spec: KernelSpec, out_dir: Path) -> Path:
    src = KERNELS_DIR / spec.source
    if not src.exists():
        raise FileNotFoundError(f"Missing kernel source: {src}")
    exe = out_dir / f"{spec.name}.exe"
    cmd = [
        clang,
        *spec.cflags,
        "-Wall",
        "-Wextra",
        "-Wno-unused-function",
        "-o",
        str(exe),
        str(src),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"clang failed for {spec.name}:\nCMD: {' '.join(cmd)}\nSTDERR:\n{res.stderr}"
        )
    return exe


def cmd_build(_args: argparse.Namespace) -> int:
    clang = find_tool("clang")
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"kernels": {}, "clang": clang}

    print(f"Building {len(KERNELS)} Zen 2 benchmark fixtures into {FIXTURES_DIR} ...")
    print()
    print(f"{'Kernel':<24} {'Size (B)':>10} {'Baseline (ns)':>14} {'Checksum':<20} {'Det?'}")
    print("-" * 78)

    for spec in KERNELS:
        exe = compile_kernel(clang, spec, FIXTURES_DIR)
        run1 = parse_kernel_stdout(exe)
        run2 = parse_kernel_stdout(exe)
        deterministic = run1["checksum"] == run2["checksum"]
        if not deterministic:
            raise RuntimeError(
                f"Non-deterministic checksum for {spec.name}: {run1['checksum']} vs {run2['checksum']}"
            )
        size_b = exe.stat().st_size
        baseline_ns = min(float(run1["value"]), float(run2["value"]))
        manifest["kernels"][spec.name] = {
            "exe": str(exe),
            "source": spec.source,
            "cflags": list(spec.cflags),
            "size_bytes": size_b,
            "checksum": run1["checksum"],
            "baseline_ns": baseline_ns,
            "target_desc": spec.target_desc,
        }
        print(
            f"{spec.name:<24} {size_b:>10} {baseline_ns:>14.1f} {run1['checksum']:<20} {'OK'}"
        )

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print()
    print(f"Saved manifest: {MANIFEST_PATH}")
    return 0


def disassemble_hot_symbols(
    clang: str,
    objdump: str,
    spec: KernelSpec,
    tmp_dir: Path,
) -> list[str]:
    """Compile kernel to a temp COFF .obj and disassemble only its hot symbols (zero CRT noise)."""
    src = KERNELS_DIR / spec.source
    obj = tmp_dir / f"{spec.name}.obj"
    subprocess.run(
        [clang, "-c", *spec.cflags, "-o", str(obj), str(src)],
        check=True,
        capture_output=True,
        text=True,
    )
    insns: list[str] = []
    line_re = re.compile(r"^\s*[0-9a-fA-F]+:\s+(?:[0-9a-fA-F]{2}\s+)+\t?(.*)$")
    for sym in spec.hot_symbols:
        res = subprocess.run(
            [objdump, "-d", "-M", "intel", f"--disassemble-symbols={sym}", str(obj)],
            capture_output=True,
            text=True,
            check=True,
        )
        for raw in res.stdout.splitlines():
            lm = line_re.match(raw)
            if lm:
                text = lm.group(1).split("#", 1)[0].strip()
                if text:
                    insns.append(text)
    return insns


def count_patterns(insns: list[str]) -> dict[str, int]:
    counts = {
        "total_insns": len(insns),
        "legacy_sse_arith": 0,
        "sse_reg_copy": 0,
        "vhaddps": 0,
        "vmulps": 0,
        "vaddps": 0,
        "vmulps_vaddps_pair": 0,
        "vfmadd": 0,
        "vzeroupper": 0,
        "stack_spill_store": 0,
        "stack_spill_load": 0,
        "vex_mem_load": 0,
        "vex_mem_store": 0,
        "rip_rel_zero_load": 0,
        "imul_359": 0,
        "mov_shl_add": 0,
        "cmp_zero": 0,
        "redundant_test": 0,
        "macro_fusion_gap": 0,
    }

    for i, insn in enumerate(insns):
        if LEGACY_SSE_RE.match(insn):
            counts["legacy_sse_arith"] += 1
        if SSE_COPY_RE.match(insn):
            counts["sse_reg_copy"] += 1
        if VHADD_RE.match(insn):
            counts["vhaddps"] += 1
        if VMULPS_RE.match(insn):
            counts["vmulps"] += 1
            if i + 1 < len(insns) and VADDPS_RE.match(insns[i + 1]):
                counts["vmulps_vaddps_pair"] += 1
            elif i + 2 < len(insns) and VADDPS_RE.match(insns[i + 2]):
                counts["vmulps_vaddps_pair"] += 1
        if VADDPS_RE.match(insn):
            counts["vaddps"] += 1
        if VFMA_RE.match(insn):
            counts["vfmadd"] += 1
        if VZEROUPPER_RE.match(insn):
            counts["vzeroupper"] += 1
        if STACK_STORE_RE.match(insn):
            counts["stack_spill_store"] += 1
        if STACK_LOAD_RE.match(insn):
            counts["stack_spill_load"] += 1
        if VEX_LOAD_RE.match(insn):
            counts["vex_mem_load"] += 1
        if VEX_STORE_RE.match(insn):
            counts["vex_mem_store"] += 1
        if RIP_LOAD_RE.match(insn):
            counts["rip_rel_zero_load"] += 1
        if IMUL_359_RE.match(insn):
            counts["imul_359"] += 1
        if CMP_ZERO_RE.match(insn):
            counts["cmp_zero"] += 1
        if i + 1 < len(insns):
            fm = FLAG_SETTER_RE.match(insn)
            tm = TEST_SELF_RE.match(insns[i + 1])
            if fm and tm and fm.group(1) == tm.group(1):
                counts["redundant_test"] += 1
        if i + 2 < len(insns):
            if CMP_TEST_RE.match(insn) and not JCC_RE.match(insns[i + 1]) and JCC_RE.match(insns[i + 2]):
                counts["macro_fusion_gap"] += 1
            mm = MOV_RE.match(insn)
            sm = SHL_RE.match(insns[i + 1])
            am = ADD_REG_RE.match(insns[i + 2])
            if mm and sm and am and mm.group(1) == sm.group(1) == am.group(1):
                counts["mov_shl_add"] += 1

    return counts


def cmd_verify_corpus(args: argparse.Namespace) -> int:
    rc = cmd_build(args)
    if rc != 0:
        return rc
    clang = find_tool("clang")
    objdump = find_tool("llvm-objdump")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    print()
    print("=== Corpus Pattern Verification (hot symbols via llvm-objdump) ===")
    all_ok = True
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        for spec in KERNELS:
            exe = Path(manifest["kernels"][spec.name]["exe"])
            insns = disassemble_hot_symbols(clang, objdump, spec, tmp_dir)
            counts = count_patterns(insns)
            missing = [pat for pat in spec.expected_patterns if counts.get(pat, 0) == 0]
            status = "PASS" if not missing else f"MISSING({','.join(missing)})"
            if missing:
                all_ok = False
            manifest["kernels"][spec.name]["patterns"] = counts
            summary = ", ".join(
                f"{k}={v}" for k, v in counts.items() if k != "total_insns" and v > 0
            )
            print(f"  [{status}] {spec.name} (hot symbols: {counts['total_insns']} insns)")
            print(f"         {summary}")

            if args.cargo_fma:
                audit = subprocess.run(
                    [args.cargo_fma, "audit", str(exe), "--json"],
                    capture_output=True,
                    text=True,
                )
                if audit.returncode == 0:
                    print(f"         cargo-fma audit: OK ({len(audit.stdout)} bytes JSON)")
                else:
                    print(f"         cargo-fma audit: exit {audit.returncode}")

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not all_ok:
        print("ERROR: One or more fixtures did not contain their expected target patterns.", file=sys.stderr)
        return 1
    print()
    print("All 7 benchmark fixtures verified with expected target instruction patterns.")
    return 0


def run_optimizer(
    cargo_fma: str,
    input_exe: Path,
    output_exe: Path,
    mode: str,
    passes: str | None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        cargo_fma,
        "optimize",
        str(input_exe),
        "--apply",
        "auto",
        "--mode",
        mode,
        "--cpu",
        "znver2",
        "--output",
        str(output_exe),
    ]
    if passes:
        cmd.extend(["--passes", passes])
    return subprocess.run(cmd, capture_output=True, text=True)


def run_one_baab(
    name: str,
    orig_exe: Path,
    opt_exe: Path,
    pairs: int,
    samples: int,
    warmup: int,
    out_json: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(BAAB_SCRIPT),
        "--name",
        name,
        "--mode",
        "stdout",
        "--unit",
        "ns",
        "--cmd-a",
        str(orig_exe),
        "--cmd-b",
        str(opt_exe),
        "--pairs",
        str(pairs),
        "--samples-per-block",
        str(samples),
        "--warmup-samples",
        str(warmup),
        "--out",
        str(out_json),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if out_json.exists():
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        payload["baab_exit_code"] = proc.returncode
        return payload
    return {
        "name": name,
        "error": proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}",
        "baab_exit_code": proc.returncode,
    }


def run_config_matrix(
    cargo_fma: str,
    manifest: dict[str, Any],
    mode: str,
    passes_label: str,
    passes_csv: str | None,
    pairs: int,
    samples: int,
    warmup: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", passes_label)
    if len(safe_label) > 40:
        import hashlib
        digest = hashlib.sha1(passes_label.encode("utf-8")).hexdigest()[:10]
        safe_label = f"{safe_label[:28]}_{digest}"

    for spec in KERNELS:
        kmeta = manifest["kernels"][spec.name]
        orig_exe = Path(kmeta["exe"])
        ref_checksum = kmeta["checksum"]
        opt_exe = FIXTURES_DIR / f"{spec.name}.{safe_label}.opt.exe"
        baab_json = FIXTURES_DIR / f"{spec.name}.{safe_label}.baab.json"

        opt_proc = run_optimizer(cargo_fma, orig_exe, opt_exe, mode, passes_csv)
        if opt_proc.returncode != 0 or not opt_exe.exists():
            rows.append(
                {
                    "kernel": spec.name,
                    "config": passes_label,
                    "mode": mode,
                    "status": "opt_failed",
                    "error": (opt_proc.stderr or opt_proc.stdout).strip()[:400],
                }
            )
            continue

        opt_meta_path = Path(f"{opt_exe}.opt.json")
        applied_count = None
        if opt_meta_path.exists():
            try:
                opt_meta = json.loads(opt_meta_path.read_text(encoding="utf-8"))
                applied_count = len(opt_meta.get("applied_patches", []))
            except (OSError, ValueError):
                applied_count = None
        if applied_count == 0:
            rows.append(
                {
                    "kernel": spec.name,
                    "config": passes_label,
                    "mode": mode,
                    "status": "no_patches",
                    "applied_patches": 0,
                    "checksum_match": True,
                }
            )
            continue

        orig_run = parse_kernel_stdout(orig_exe)
        opt_run = parse_kernel_stdout(opt_exe)
        checksum_match = orig_run["checksum"] == ref_checksum and opt_run["checksum"] == ref_checksum
        allow_fp_diff = mode == "contract" and (passes_csv is None or "fma-contract" in passes_csv)
        if not checksum_match and not allow_fp_diff:
            rows.append(
                {
                    "kernel": spec.name,
                    "config": passes_label,
                    "mode": mode,
                    "status": "checksum_mismatch",
                    "ref_checksum": ref_checksum,
                    "orig_checksum": orig_run["checksum"],
                    "opt_checksum": opt_run["checksum"],
                }
            )
            continue

        baab = run_one_baab(
            name=f"{spec.name}__{safe_label}",
            orig_exe=orig_exe,
            opt_exe=opt_exe,
            pairs=pairs,
            samples=samples,
            warmup=warmup,
            out_json=baab_json,
        )
        ab = baab.get("ab")
        if not ab:
            rows.append(
                {
                    "kernel": spec.name,
                    "config": passes_label,
                    "mode": mode,
                    "status": "baab_failed",
                    "checksum_match": checksum_match,
                    "error": baab.get("error", "missing ab result"),
                }
            )
            continue

        rows.append(
            {
                "kernel": spec.name,
                "config": passes_label,
                "mode": mode,
                "status": "ok" if checksum_match else "fp_contract_diff",
                "checksum_match": checksum_match,
                "orig_checksum": orig_run["checksum"],
                "opt_checksum": opt_run["checksum"],
                "a_median_ns": ab["a_median"],
                "b_median_ns": ab["b_median"],
                "diff_ns": ab["diff"],
                "diff_pct": ab["diff_pct"],
                "ci95": ab["ci95"],
                "verdict": ab["verdict"],
                "baab_dirty": baab.get("dirty", False),
            }
        )
    return rows


def format_results_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Kernel | Config | Mode | Checksum | A (ns) | B (ns) | Diff (%) | Verdict |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        if r["status"] in ("ok", "fp_contract_diff"):
            ck = "EXACT" if r["checksum_match"] else "FP-DIFF"
            pct = f"{r['diff_pct']:+.2f}%" if r["diff_pct"] is not None else "N/A"
            lines.append(
                f"| `{r['kernel']}` | `{r['config']}` | `{r['mode']}` | {ck} | "
                f"{r['a_median_ns']:.1f} | {r['b_median_ns']:.1f} | {pct} | **{r['verdict']}** |"
            )
        else:
            lines.append(
                f"| `{r['kernel']}` | `{r['config']}` | `{r['mode']}` | {r['status']} | - | - | - | error |"
            )
    return "\n".join(lines)


def cmd_run(args: argparse.Namespace) -> int:
    if not MANIFEST_PATH.exists():
        rc = cmd_build(args)
        if rc != 0:
            return rc
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cargo_fma = args.cargo_fma

    configs: list[tuple[str, str | None]] = []
    if args.ablation:
        pass_list = [p.strip() for p in (args.passes.split(",") if args.passes else DEFAULT_ABLATION_PASSES) if p.strip()]
        for p in pass_list:
            configs.append((p, p))
        configs.append(("all", ",".join(pass_list)))
    else:
        label = args.passes if args.passes else "all"
        configs.append((label, args.passes))

    all_rows: list[dict[str, Any]] = []
    for label, csv_passes in configs:
        print(f"Running config={label} mode={args.mode} (pairs={args.pairs}, samples={args.samples}) ...")
        rows = run_config_matrix(
            cargo_fma=cargo_fma,
            manifest=manifest,
            mode=args.mode,
            passes_label=label,
            passes_csv=csv_passes,
            pairs=args.pairs,
            samples=args.samples,
            warmup=args.warmup,
        )
        all_rows.extend(rows)

    md = format_results_markdown(all_rows)
    print()
    print(md)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(
        json.dumps(
            {
                "mode": args.mode,
                "pairs": args.pairs,
                "samples_per_block": args.samples,
                "warmup_samples": args.warmup,
                "ablation": args.ablation,
                "rows": all_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print()
    print(f"Saved results: {RESULTS_PATH}")

    mismatches = [r for r in all_rows if r["status"] == "checksum_mismatch"]
    return 1 if mismatches else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("build", help="Compile all 7 benchmark kernels into target/bench-fixtures/")

    p_verify = sub.add_parser("verify-corpus", help="Build and verify target instruction patterns")
    p_verify.add_argument("--cargo-fma", default=None, help="Optional cargo-fma binary for audit check")

    p_run = sub.add_parser("run", help="Optimize fixtures, verify checksums, and run B A A B benchmarks")
    p_run.add_argument("--cargo-fma", required=True, help="Path to cargo-fma executable")
    p_run.add_argument("--passes", default=None, help="Comma-separated optimizer pass slugs")
    p_run.add_argument("--mode", choices=("strict", "contract"), default="strict")
    p_run.add_argument("--pairs", type=int, default=8)
    p_run.add_argument("--samples", type=int, default=15)
    p_run.add_argument("--warmup", type=int, default=3)
    p_run.add_argument("--ablation", action="store_true", help="Benchmark each pass individually plus all combined")

    args = parser.parse_args()
    if args.command == "build":
        return cmd_build(args)
    if args.command == "verify-corpus":
        return cmd_verify_corpus(args)
    if args.command == "run":
        return cmd_run(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
