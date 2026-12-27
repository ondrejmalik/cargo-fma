# Packed integer copy elimination

## 1. Reproduce the static scan

From the repository root, activate Rust (in this cloud workspace, `. /workspace/cargo-fma-env.sh`). Use the checkout's binary so the installed cargo subcommand cannot mask changes.

```sh
cargo test --locked audit::optimize
cargo build --release --locked
target/release/cargo-fma optimize path/to/image.exe --analyze --cpu znver2 --json
```

The scanner in `src/audit/optimize.rs` uses the audit loader for x86-64 PE, ELF and COFF. It never runs or modifies the input. The CPU option specifies the intended target. There is no measured cycle estimate. Relative addresses in relocatable objects are synthetic. The default top ten functions are ranked by candidate count, with ties broken by RVA. Totals include all spans.

For a full XMM register copy followed immediately by `paddd dst, rhs`, folding the copy into `vpaddd dst, src, rhs` removes one instruction. When rhs aliases dst, both inputs must be src. Arithmetic wraps per 32-bit lane. Both forms leave flags and MXCSR untouched. VEX.128 clears the high bits of the destination, which legacy SSE preserves.

The initial screen requires a local upper-zero fact from a recognized instruction. It resets assumptions at transfers, known entries and uncertain state changes. A direct target inside the pair disqualifies it. Counts are conditional on decoded code boundaries, AVX availability, and absence of hidden entries. Neither indirect targets nor all relocation and exception metadata are resolved. Byte savings assume compaction. These candidates are for analysis only.

## 2. Validate the post-link transform

On Linux x86-64 with AVX, GCC, GNU binutils, taskset and the matching rustup llvm-tools component, run these from a clean checkout with origin/main available.

```sh
python3 scripts/bench_vex.py --check
python3 scripts/bench_vex.py --check --late-clear
python3 scripts/bench_vex.py
python3 scripts/bench_vex.py --late-clear
```

The harness assembles an eight-point integer Hadamard transform on four lanes and builds local fixtures in `target/vex-bench/`. Only the generated ELF programs are run. The PE is a static container for System V machine code and is unsuitable for execution on Windows. The harness requires twelve folds matching the original bytes at their respective offsets, corrects the single loop displacement and checks the entire result against independent assembly before writing a separate output. Padding follows the return. There is no general binary writer.

Each ELF variant must match 327,680 scalar values. The timed workload calls 64 transforms per batch for 80,000 batches. Each run writes raw B A A B samples to `hadamard_batch.json` or `hadamard_late.json` in the fixture directory. The script requires the upper bound of the paired 95% timing interval to be negative. This tests throughput on the machine running the script. It does not predict whole-program performance.

## 3. Check upper lanes

The default fixture clears upper lanes first. The late-clear fixture starts with unknown upper state and places the clear immediately before the stores. For the latter, a backward pass tracks which registers will have their upper lanes overwritten before any possible use. The pass crosses only supported register copies and packed integer operations, stopping at memory, transfers, unknown instructions or possible floating-point exceptions. JSON distinguishes `zero_before` from `cleared_before_read`.

The initial Linux scan of libaom.so.3, libavcodec.so.61, libjpeg.so.62 and libopus.so.0 found 298, 137, 15 and 0 pairs. None passed the forward upper-zero screen. Investigate backward upper-lane use before relaxing any constraints. Unknown upper state must remain a rejection unless the difference is proven unobservable.

## 4. Eliminate duplicate unpacks without AVX

`python3 scripts/bench_vex.py --reduction` exercises a second rule. A full XMM register copy followed by PUNPCKLDQ, PUNPCKHDQ, PUNPCKLQDQ or PUNPCKHQDQ on two copies of the same value becomes one legacy PSHUFD. It preserves upper lanes even if they contain arbitrary data. The selectors are 0x50, 0xfa, 0x44 and 0xee respectively. The harness requires 32 matching folds and compares all four lanes with a scalar wrapping sum. Raw results go to `reduction.json`.

A static scan on this Linux VM found 457 such candidates across 11 libraries with 1,509 potential instruction bytes saved before padding. The counts were libaom 91, libavcodec 2, libopus 6, libdav1d 14, libvpx 290, libwebp 5, libx264 1 and libx265 48. Libjpeg, libswscale and libtheora had none. All 1,109 copy-plus-add pairs in the same scan still lacked upper-lane evidence. These figures say nothing about execution frequency.
