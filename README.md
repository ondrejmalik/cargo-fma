# cargo-fma

[![CI](https://github.com/ondrejmalik/cargo-fma/actions/workflows/ci.yml/badge.svg)](https://github.com/ondrejmalik/cargo-fma/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

A zero-dependency Cargo subcommand (in the spirit of [`cargo-pgo`](https://github.com/Kobzol/cargo-pgo)) that enables **global FMA3 contraction and LLVM IR-level fast-math (`contract` / `reassoc contract`)** across an entire Rust crate graph — including dependencies — **without modifying source code**, plus a built-in ISA/FMA3 binary auditor.

## Why?

Unlike Clang (`-ffp-contract=fast`), `rustc` preserves strict IEEE-754 floating-point semantics by default and never attaches LLVM IR `contract` or `reassoc` flags to `a * b + c` or reduction loops. Even with `-C target-cpu=x86-64-v3` or `native` and Fat LTO, a large Rust game or engine binary typically emits almost **zero** FMA3 instructions unless every call site manually uses `.mul_add()`.

`cargo-fma` gives you three progressive levels of FMA optimization plus an `audit` command to verify the exact machine code produced:

| Subcommand | Mechanism | What it unlocks |
|---|---|---|
| `cargo fma fast` | Injects `-C target-cpu=<cpu> -C llvm-args=-fp-contract=fast` via `CARGO_ENCODED_RUSTFLAGS` | Backend `SelectionDAG` fusion of adjacent `fmul + fadd/fsub` across all crates (never silently dropped by `--target` or `.cargo/config.toml`). |
| `cargo fma contract` | Forces Fat LTO + wraps the linker, rewrites merged pre-LTO bitcode to add IR `contract` on every `fadd`/`fsub`/`fmul`/`fdiv`, re-runs `opt -passes=lto<O3>` + `llc -O3`, and links natively | Middle-end + backend FMA contraction across inlined boundaries without reordering reductions. |
| `cargo fma nuclear` | Same transparent Fat-LTO bitcode pipeline, injecting **`reassoc contract`** (or full `fast` with `--fast-math`) | Full FMA contraction **plus** reassociated/vectorized 128-bit (`xmm`) & 256-bit (`ymm`) FMA reduction loops (e.g., dot products, sums, noise/DSP). |
| `cargo fma audit <bin>` | Streams `llvm-objdump` over any `.exe`/ELF/`.o` | Prints Legacy SSE, VEX 128-bit and 256-bit, all EVEX-encoded AVX-512 instructions, FMA3 scalar/128b/256b counts, **Packed:Scalar FMA ratio**, and remaining unfused `vmul+vadd` pairs. |

## How `nuclear` & `contract` Work (Without Hardcoding Linker Flags)

Instead of trying to reconstruct Cargo's linker arguments manually, `cargo-fma` passes `-C save-temps -C linker=<path-to-cargo-fma>` to the final Fat-LTO crate:

1. Cargo builds the entire dependency graph with Fat LTO + `codegen-units=1` and `-C target-cpu=<cpu>`.
2. `rustc` emits the merged Fat-LTO bitcode (`*.lto.after-restriction.bc`) alongside its `.o` file and invokes `cargo-fma` as the linker with the **exact native linker arguments** (including Windows UTF-16LE/UTF-8 `@response` files, native `.lib`/`.a` archives, resources, and SDK paths).
3. `cargo-fma` intercepts the Fat-LTO `.o`, uses rustup's **exact matching** `llvm-tools` (`opt --strip-debug` → `llvm-dis` → streaming Rust IR patcher → `opt -passes=lto<O3>` → `llc -O3 -filetype=obj`) to produce `*.fma.o`, swaps it into the linker arguments, and forwards to the real linker (`rust-lld` on Windows MSVC, `cc` on Unix).

Zero C++ LLVM plugin ABI issues, zero version mismatches with `rustc`'s LLVM, and works out of the box on any Rust project.

## Requirements

- Rust toolchain (`rustc` / `cargo`)
- For `contract`, `nuclear`, and `audit`, install rustup's matching `llvm-tools` component once:
  ```bash
  rustup component add llvm-tools
  ```

## Installation

```bash
cargo install --git https://github.com/ondrejmalik/cargo-fma
```

Or from a local checkout:
```bash
cargo install --path .
```

## Usage

```bash
# Method 1: Fast backend FMA contraction (x86-64-v3 by default)
cargo fma fast -- --bin my_app

# Method 2a: Fat-LTO IR `contract` injection (safer rounding, no reassociation)
cargo fma contract -- --bin my_app

# Method 2b: Fat-LTO IR `reassoc contract` injection (max FMA + vectorized reductions)
cargo fma nuclear --cpu native -- --bin my_app

# Custom profile + automatic post-build ISA/FMA audit
cargo fma nuclear --profile extreme --audit target/extreme/my_app.exe -- -p my-crate --bin my_app

# Audit any compiled binary or object file
cargo fma audit target/release/my_app.exe
```

### Options

| Flag | Description |
|---|---|
| `--cpu <CPU>` | Target CPU passed to `rustc`, `opt`, and `llc` (default: `x86-64-v3`; supports `native`, `znver2`, `x86-64-v4`, etc.) |
| `--profile <PROF>` | Cargo profile to build (default: `release`) |
| `--fast-math` | (`nuclear` only) Inject LLVM's full `fast` flag instead of `reassoc contract` |
| `--linker <PATH>` | Override the real linker forwarded to by the wrapper (default: bundled `rust-lld` on Windows MSVC, `cc` on Unix) |
| `--keep-debug` | Skip `opt --strip-debug` before IR disassembly (slower & larger intermediates, preserves DWARF/CodeView debug info) |
| `--keep-temps` | Keep intermediate `.ll` / `.bc` files for inspection |
| `--audit <PATH>` | Run `cargo fma audit <PATH>` automatically once the build succeeds |

## Real-World Example

Measured on a 40-crate Rust Vulkan game client (`x86-64-v3`, `opt-level=3`, `lto="fat"`, `codegen-units=1`, Ryzen 5 3600X):

| Build | Total Insns | FMA3 Total | Scalar FMA | 128-bit FMA | 256-bit FMA | 4-Biome Mean FPS | 1% Low FPS |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`rustc` default `v3`) | 11,810,050 | **15** | 15 | 0 | 0 | 892.2 | 295.4 |
| `cargo fma fast` | 10,795,448 | **12,599** | 7,947 | 4,357 | 295 | 865.8 | 298.7 |
| `cargo fma nuclear` (`reassoc contract`) | 11,787,678 | **16,159** | 11,216 | 4,483 | 460 | **931.4 (+4.4%)** | **328.5 (+11.2%)** |

On a tight slice dot-product loop (`a.iter().zip(b).map(|(x, y)| x * y).sum()`), `cargo fma nuclear` turns 8 scalar FMA instructions (`Packed:Scalar = 0.12:1`) into a 4×-unrolled 256-bit `ymm` FMA loop (`vfmadd132ps` / `vfmadd231ps`, `Packed:Scalar = inf:1`).

## Caveats & Trade-Offs

- **Floating-point precision / reproducibility:** FMA performs `a * b + c` with a single rounding step instead of two (usually *more* accurate), and `reassoc` allows reordering additions. This applies globally — including dependencies — and can break code that relies on strict IEEE-754 rounding error behavior (e.g., Kahan/Neumaier summation, double-double arithmetic, exact geometric predicates like `robust`, or bit-exact deterministic replays/worldgen). Use `contract` if you need contraction without reassociation, and always run your numeric/parity tests.
- **Build time:** `contract` and `nuclear` run a second `opt -passes=lto<O3>` + `llc -O3` pass over the merged Fat-LTO bitcode, so expect roughly 1.5–2× Fat-LTO link time on very large binaries.
- **Note on `cargo fma fast` in future LLVM versions:** Recent LLVM releases are deprecating the backend `-fp-contract=fast` CLI option in favor of IR fast-math flags (`contract`), which is why `cargo fma contract` and `cargo fma nuclear` rewrite the IR directly.

## License

Dual-licensed under either of:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
