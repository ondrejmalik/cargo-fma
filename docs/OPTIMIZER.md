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

## 2. Next performance check

Compare emitted bytes with an independently assembled four-lane, eight-point integer Hadamard transform. Check the output against a scalar reference before timing. Use the repository B A A B runner on a clean commit. Keep the one-transform latency experiment separate from batched throughput.

The initial Linux scan of libaom.so.3, libavcodec.so.61, libjpeg.so.62 and libopus.so.0 found 298, 137, 15 and 0 pairs. None passed the forward upper-zero screen. Investigate backward upper-lane use before relaxing any constraints. Unknown upper state must remain a rejection unless the difference is proven unobservable.
