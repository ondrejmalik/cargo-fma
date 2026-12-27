import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target" / "vex-bench"


def run(*cmd):
    return subprocess.check_output(cmd, cwd=OUT, text=True)


def reduce_lanes(lines, mode):
    for suffix, masks in [("dq", [0x50, 0xfa]), ("qdq", [0x44, 0xee])]:
        for i in range(8):
            for dst, half, mask in zip((8, 9), "lh", masks):
                if mode == "original":
                    lines.extend([f"movdqa xmm{dst}, xmm{i}", f"punpck{half}{suffix} xmm{dst}, xmm{i}"])
                else:
                    lines.append(f"pshufd xmm{dst}, xmm{i}, {mask}")
            lines.extend(["paddd xmm8, xmm9", f"movdqa xmm{i}, xmm8"])


def hadamard(lines, mode, regs):
    spare = 8
    for bit in (1, 2, 4):
        for i in range(8):
            if i & bit:
                continue
            j = i + bit
            a, b = regs[i], regs[j]
            if mode == "original":
                lines.extend([f"movdqa xmm{spare}, xmm{a}", f"paddd xmm{spare}, xmm{b}"])
            else:
                lines.append(f"vpaddd xmm{spare}, xmm{a}, xmm{b}")
            lines.append(f"psubd xmm{a}, xmm{b}")
            regs[i], regs[j], spare = spare, a, b


def kernel(mode, args):
    lines = [
        ".intel_syntax noprefix", ".text", ".p2align 6", ".global transform",
        ".type transform,@function", "transform:", ".loop:",
    ]
    if not args.late_clear and not args.reduction:
        lines.append("vzeroupper")
    regs = list(range(8))
    for i in regs:
        lines.append(f"movdqu xmm{i}, [rdi+{16*i}]")
    if args.reduction:
        reduce_lanes(lines, mode)
    else:
        hadamard(lines, mode, regs)
    if args.late_clear:
        lines.append("vzeroupper")
    for i, r in enumerate(regs):
        lines.append(f"movdqu [rsi+{16*i}], xmm{r}")
    lines.extend(["add rdi,128", "add rsi,128", "dec edx", "jnz .loop", "ret",
                  ".size transform,.-transform", '.section .note.GNU-stack,"",@progbits'])
    (OUT / f"{mode}.S").write_text("\n".join(lines) + "\n")
    run("cc", "-c", f"{mode}.S", "-o", f"{mode}.o")
    run("objcopy", "-O", "binary", "-j", ".text", f"{mode}.o", f"{mode}.bin")
    return (OUT / f"{mode}.bin").read_bytes()


def fold_fixture(fn, original, count):
    pairs = fn["candidates"]
    if len(pairs) != count:
        raise ValueError(f"expected {count} folds, got {len(pairs)}")
    if original[-7:-5] != bytes.fromhex("0f85") or original[-1] != 0xc3:
        raise ValueError("unexpected loop terminator")
    if int.from_bytes(original[-5:-1], "little", signed=True) != 1 - len(original):
        raise ValueError("loop branch does not target function entry")
    out = bytearray()
    cursor = 0
    for pair in pairs:
        start = pair["rva"] - fn["rva"]
        before = bytes(pair["original_bytes"])
        if start < cursor or not original.startswith(before, start):
            raise ValueError(f"overlap or original byte mismatch at {start}")
        out.extend(original[cursor:start])
        out.extend(pair["replacement_bytes"])
        cursor = start + len(before)
    out.extend(original[cursor:-5])
    out.extend((-len(out) - 4).to_bytes(4, "little", signed=True))
    out.append(0xc3)
    return bytes(out)


def write_fixture(source, destination, original, folded):
    data = (OUT / source).read_bytes()
    if data.count(original) != 1 or len(folded) >= len(original):
        raise ValueError(f"unexpected transform layout in {source}")
    start = data.index(original)
    fill = bytes([0x90]) * (len(original) - len(folded))
    target = OUT / destination
    target.write_bytes(data[:start] + folded + fill + data[start + len(original):])
    target.chmod((OUT / source).stat().st_mode)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--late-clear", action="store_true")
    variants.add_argument("--reduction", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=ROOT, check=True)
    exe = ROOT / "target/release/cargo-fma"
    original = kernel("original", args)
    count = 32 if args.reduction else 12
    run("objcopy", "-O", "pe-x86-64", "-j", ".text", "original.o", "win.obj")
    rustlib = Path(run("rustc", "--print", "sysroot").strip()) / "lib/rustlib/x86_64-unknown-linux-gnu/bin"
    run(rustlib / "rust-lld", "-flavor", "link", "/entry:transform", "/subsystem:console",
        "/nodefaultlib", "/out:win.exe", "win.obj")
    expected = kernel("expected", args)
    run("cc", "-O3", f"-DREDUCTION={int(args.reduction)}", ROOT / "tests/data/hadamard.c", "original.o", "-o", "original")
    for path, dest in [("win.obj", None), ("win.exe", "win.opt.exe"), ("original", "candidate")]:
        report = json.loads(run(exe, "optimize", path, "--analyze", "--json"))
        fn, = [f for f in report["functions"] if path != "original" or f["name"] == "transform"]
        evidence = "cleared_before_read" if args.late_clear else "zero_before"
        if args.reduction:
            evidence = "preserved"
        if any(c["upper_evidence"] != evidence for c in fn["candidates"]):
            raise ValueError(f"{path} expected {evidence}")
        folded = fold_fixture(fn, original, count)
        if folded != expected:
            raise ValueError(f"{path} emitted code differs from independent assembly")
        if dest:
            write_fixture(path, dest, original, folded)
            after = json.loads(run(exe, "optimize", dest, "--analyze", "--json"))
            if after["totals"]["candidates"] != report["totals"]["candidates"] - count:
                raise ValueError(f"{dest} still contains foldable pairs")
    for arm in ["original", "candidate"]:
        run(f"./{arm}", "check")
    print(f"{count} folds verified against COFF, PE64 and ELF. Kernel {len(original)} -> {len(expected)} bytes.")
    print("Both ELF fixtures matched 327680 scalar results each.", flush=True)
    if args.check:
        return
    core = min(os.sched_getaffinity(0))
    name = "hadamard_late" if args.late_clear else "hadamard_batch"
    if args.reduction:
        name = "reduction"
    out = OUT / f"{name}.json"
    subprocess.run([
        sys.executable, "scripts/bench_baab.py", "--mode", "stdout", "--unit", "ns",
        "--name", name, "--pairs", "12", "--samples-per-block", "7",
        "--warmup-samples", "1", "--cmd-a", f"taskset -c {core} target/vex-bench/original",
        "--cmd-b", f"taskset -c {core} target/vex-bench/candidate", "--out", out,
    ], cwd=ROOT, check=True)
    if json.loads(out.read_text())["ab"]["ci95"][1] >= 0:
        raise SystemExit("No demonstrated improvement")


if __name__ == "__main__":
    main()
