import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "target" / "vex-bench"


def run(*cmd):
    return subprocess.check_output(cmd, cwd=OUT, text=True)


def kernel(mode, pairs=()):
    lines = [
        ".intel_syntax noprefix", ".text", ".p2align 6", ".global transform",
        ".type transform,@function", "transform:", ".loop:", "vzeroupper",
    ]
    regs = list(range(8))
    spare = 8
    for i in regs:
        lines.append(f"movdqu xmm{i}, [rdi+{16*i}]")
    count = 0
    for bit in (1, 2, 4):
        for i in range(8):
            if i & bit:
                continue
            j = i + bit
            a, b = regs[i], regs[j]
            if mode == "original":
                lines.extend([f"movdqa xmm{spare}, xmm{a}", f"paddd xmm{spare}, xmm{b}"])
            elif mode == "expected":
                lines.append(f"vpaddd xmm{spare}, xmm{a}, xmm{b}")
            else:
                code = bytes(pairs[count]["replacement_bytes"])
                lines.append(".byte " + ", ".join(map(str, code)))
            count += 1
            lines.append(f"psubd xmm{a}, xmm{b}")
            regs[i], regs[j], spare = spare, a, b
    for i, r in enumerate(regs):
        lines.append(f"movdqu [rsi+{16*i}], xmm{r}")
    lines.extend(["add rdi,128", "add rsi,128", "dec edx", "jnz .loop", "ret",
                  ".size transform,.-transform", '.section .note.GNU-stack,"",@progbits'])
    (OUT / f"{mode}.S").write_text("\n".join(lines) + "\n")
    run("cc", "-c", f"{mode}.S", "-o", f"{mode}.o")
    run("objcopy", "-O", "binary", "-j", ".text", f"{mode}.o", f"{mode}.bin")
    return (OUT / f"{mode}.bin").read_bytes()


def main():
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("usage: python3 scripts/bench_vex.py [--check]")
    OUT.mkdir(exist_ok=True, parents=True)
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=ROOT, check=True)
    exe = ROOT / "target/release/cargo-fma"
    original = kernel("original")
    run("objcopy", "-O", "pe-x86-64", "-j", ".text", "original.o", "win.obj")
    rustlib = Path(run("rustc", "--print", "sysroot").strip()) / "lib/rustlib/x86_64-unknown-linux-gnu/bin"
    run(rustlib / "rust-lld", "-flavor", "link", "/entry:transform", "/subsystem:console",
        "/nodefaultlib", "/out:win.exe", "win.obj")
    expected = kernel("expected")
    for path in ["original.o", "win.obj", "win.exe"]:
        report = json.loads(run(exe, "optimize", path, "--analyze", "--json"))
        fn, = report["functions"]
        pairs = fn["candidates"]
        if len(pairs) != 12:
            raise ValueError(f"{path} expected 12 candidates")
        for pair in pairs:
            start = pair["rva"] - fn["rva"]
            if not original.startswith(bytes(pair["original_bytes"]), start):
                raise ValueError(f"{path} original byte mismatch at {start}")
        if kernel("candidate", pairs) != expected:
            raise ValueError(f"{path} emitted code differs from independent assembly")
    for arm in ["original", "candidate"]:
        run("cc", "-O3", ROOT / "tests/data/hadamard.c", f"{arm}.o", "-o", arm)
        run(f"./{arm}", "check")
    print("12 folds verified for ELF, COFF and PE64. Both kernels matched 327680 scalar results each.", flush=True)
    if sys.argv[1:] == ["--check"]:
        return
    core = min(os.sched_getaffinity(0))
    out = OUT / "timing.json"
    subprocess.run([
        sys.executable, "scripts/bench_baab.py", "--mode", "stdout", "--unit", "ns",
        "--name", "hadamard_batch", "--pairs", "12", "--samples-per-block", "7",
        "--warmup-samples", "1", "--cmd-a", f"taskset -c {core} target/vex-bench/original",
        "--cmd-b", f"taskset -c {core} target/vex-bench/candidate", "--out", out,
    ], cwd=ROOT, check=True)
    if json.loads(out.read_text())["ab"]["ci95"][1] >= 0:
        raise SystemExit("No demonstrated improvement")


if __name__ == "__main__":
    main()
