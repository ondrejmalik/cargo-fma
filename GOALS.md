# Project Goals, Non-Goals & Anti-Goals (`GOALS.md`)

> Every PR must advance an active Goal (`G-*`) and never violate an Anti-Goal (`AG-*`). Changes to `GOALS.md` pause for human merge (`needs-human`). Full technical spec: [docs/ARCHITECTURE_RULES.md](docs/ARCHITECTURE_RULES.md). Reference prototype & design: [prototype.html](prototype.html) and [brainstorming.md](brainstorming.md).

## Active Milestone: `v0.4-mca-inspect`

- **Exit Criteria:** All `G-08`..`G-10` merged, `python scripts/ci.py all` green on Windows and Linux, built-in `llvm-mca` runner (innermost natural loop extraction, `GasFormatter` + `0(%rip)` sanitizer, batched `-json` summary mode, and `-bottleneck-analysis -timeline` detail mode), Option A `cargo-show-asm` (`cargo asm --file`) bridge + `--print-asm-cmds` / `--fast-mode-hint` + annotated `iced-x86` Intel disassembler fallback, and full CLI/render integration (`--mca`, `--mca-detail`, `--mcpu`, `--llvm-mca`, `--inspect`/`--asm`, `--fma-obj`, `--print-asm-cmds`).
- **Active Label:** `goal:v0.4-mca-inspect`

### Active Goals (`G-08`..`G-10`)
- **`G-08` — Built-in `llvm-mca` Runner (`product`):** Implement `src/audit/mca.rs` with tool discovery (`--llvm-mca` -> `ir::find_llvm_tool` -> `PATH`), innermost natural loop extraction, `GasFormatter` + `0(%rip)` sanitizer, batched `-json` summary mode, and `-bottleneck-analysis -timeline` detail mode (`#9`).
- **`G-09` — Option A `cargo-show-asm` Bridge & Annotated `iced-x86` Fallback (`product`):** Implement `src/audit/inspect.rs` for `cargo asm --file` on `Native`/`Pdb` symbols, `--print-asm-cmds` / `--fast-mode-hint`, and automatic annotated `iced-x86` Intel disassembler fallback for stripped/`DbgHelp`/`Synthetic`/`RyuJit` functions (`#10`).
- **`G-10` — CLI & Renderer Integration for MCA & Inspect (`product`):** Wire `--mca`, `--mca-detail`, `--mcpu`, `--llvm-mca`, `--inspect`/`--asm`, `--fma-obj`, `--print-asm-cmds`, and `--fast-mode-hint` into `AuditConfig`, `src/audit/{mod,render}.rs`, and `src/main.rs` (`#11`).

## Completed & Pre-Seeded Milestones
- **Completed:**
  - `v0.1-baseline`: `cargo fma fast`, `contract`, `nuclear` Fat-LTO IR rewrite & transparent linker wrapper, and legacy `llvm-objdump` auditor.
  - `v0.2-core-engine-filters` (`G-01`..`G-04`, `#2`–`#5`, `#24`): Pure-Rust `iced-x86` + `object` + `gimli` engine replacing `llvm-objdump`, 4D `SimdTensor` + per-ISA `SimdAggregate`, composable filter algebra, multi-format loader (PE64/ELF/COFF/RyuJIT), ISA generation histogram + runtime dispatch heuristic, windowed unfused FMA & SSE↔AVX hazards, dual-denominator summary + 2D `--matrix` view, and graceful native inline `.text` data handling.
  - `v0.3-pressure-symbols` (`G-05`..`G-07`, `#6`–`#8`, `#30`, `#34`): Intra-function CFG & natural loop backward `u64` register-pressure analysis with Win64/SysV callee-save exclusion (including `movdqa`/`RBP`/`__chkstk` prologues) and direct vs. folded stack spills, pluggable 4-tier symbol resolver (`Native > Pdb > Windows --dbghelp proxy > Synthetic`, preserving `RyuJit`) + universal Rust/MSVC/Itanium/.NET demangling and namespace rollup, and per-function `--top N` / `--sort` / `--pressure` / `--by-crate` views.
- **Pre-Seeded (`planned`) — `v0.5-diff-ci-gates` (`G-11`..`G-13`, `#12`–`#14`):**
  - `G-11` (`#12`): 3-tier stripped-safe cross-binary function matcher (`[T1:name]` -> `[T2:anchor]` `.rdata`/IAT Jaccard -> `[T3:cfg+const]` FP constant pool + CFG shape) and `--diff <BASE> <NEW>` binary + per-function delta engine.
  - `G-12` (`#13`): Structured `--json` schema export (tensor, ISA gens, functions, pressure, MCA, diffs) and CI threshold gates (`--fail-on-unfused <MAX>`, `--fail-on-hazards <MAX>`).
  - `G-13` (`#14`): End-to-end `fast` vs `nuclear` `--diff` verification in `scripts/headless_e2e.py`, `--audit` build pass-throughs, and full `README.md` CLI/feature documentation.

## Non-Goals (`NG-*`)
- `NG-01` Heavy external CLI parser frameworks (`clap`, `structopt`); preserve `cargo-fma`'s lightweight manual CLI argument parsing and fast compile times.
- `NG-02` Interactive full-screen TUI or web server/GUI frontend (the HTML prototype is a specification mock for CLI output; `cargo-fma` stays a fast, pipe-friendly CLI tool).
- `NG-03` Executing target binaries or dynamic instrumentation/profiling (all `cargo fma audit` analysis is strictly static; `LoadLibraryExW` uses data/resource image mapping only and never runs `DllMain`).
- `NG-04` ARM64/RISC-V instruction decoding in this roadmap (x86-64 PE/ELF/COFF/RyuJIT only for `v0.2`–`v0.5`).
- `NG-05` Modifying `cargo fma fast`/`contract`/`nuclear` LLVM IR semantics unless explicitly scoped by a bug fix.

## Anti-Goals (`AG-*` — Hard Reject)
- `AG-01` Silent fallbacks masking errors or faking passing gates (e.g., swallowing `llvm-mca` failures, fabricating MCA numbers, or returning exit 0 on broken binaries).
- `AG-02` Executing untrusted target code during static auditing (never call `LoadLibraryW` without `LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES`; never run `DllMain` or target binaries during `audit`).
- `AG-03` Breaking `cargo fma fast`, `contract`, or `nuclear` builds, Fat-LTO linker wrapping, or Linux/Windows cross-platform compilation.
- `AG-04` Unjustified `B A A B` performance regressions on decoding/analysis hot paths (target `<100ms` on 553k-instruction binaries) without `perf-override-approved`.
- `AG-05` Scope creep outside the issue's Touch Scope or editing `HANDOFF.md` directly.
- `AG-06` String-heuristic instruction classification or `llvm-objdump` spawning once `iced-x86` lands (use exact `iced-x86` `Mnemonic`, `EncodingKind`, `Register`, `CpuidFeature`, and `InstructionInfo`).
- `AG-07` Conflating `ZeroIdiom`, `Shuffle`, `Move`, and `FpArith` counts, or misrepresenting inferred `~` `DbgHelp` symbol names as authoritative PDB/Native symbols.
- `AG-08` `unsafe` outside the isolated Windows FFI boundary (`src/audit/symbols.rs`), any `unsafe` without a `// SAFETY:` comment, or leaking Win32/DbgHelp handles (`SymCleanup`/`FreeLibrary` must be RAII-guarded).
- `AG-09` Panicking on stripped binaries, missing PDBs, missing `llvm-mca`, missing `cargo-show-asm`, malformed PE/ELF sections, or non-x86 inputs (always return structured `Err(String)` or degrade gracefully).
