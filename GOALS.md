# Project Goals, Non-Goals & Anti-Goals (`GOALS.md`)

> Every PR must advance an active Goal (`G-*`) and never violate an Anti-Goal (`AG-*`). Changes to `GOALS.md` pause for human merge (`needs-human`). Full technical spec: [docs/ARCHITECTURE_RULES.md](docs/ARCHITECTURE_RULES.md). Reference prototype & design: [prototype.html](prototype.html) and [brainstorming.md](brainstorming.md).

## Active Milestone: `v0.3-pressure-symbols`

- **Exit Criteria:** All `G-05`..`G-07` merged, `python scripts/ci.py all` green on Windows and Linux, intra-function CFG & natural loop backward `u64` register-pressure analysis with Win64/SysV callee-save exclusion and direct vs. folded stack spills, pluggable 4-tier symbol resolver (`Native > Pdb > Windows --dbghelp proxy > Synthetic`, preserving `RyuJit`) + universal Rust/MSVC/Itanium demangling, and per-function `--top N` / `--sort` / `--pressure` / `--by-crate` views.
- **Active Label:** `goal:v0.3-pressure-symbols`

### Active Goals (`G-05`..`G-07`)
- **`G-05` — Intra-Function CFG, Natural Loops, Backward Register Pressure & Direct/Folded Spills (`product`):** Build intra-function `BasicBlock` CFG and natural loops, detect Win64/SysV prologue/epilogue callee-saves (`nv_gpr_used`, `nv_xmm_used`), run fixed-point backward `u64` bitmask liveness (`peak_vec`, `loop_peak_vec`, `peak_gpr`, `loop_peak_gpr`, `peak_mask`), and separate direct vs. folded stack spills (`#6`).
- **`G-06` — Pluggable 4-Tier Symbol Resolver & Universal Demangling (`product`):** Implement `src/audit/symbols.rs` resolving `Native > Pdb > DbgHelp > Synthetic` (preserving `RyuJit`), pure-Rust `pdb` CodeView RSDS auto-locate + `--pdb`, Windows `--dbghelp [PATH]` (`CWD -> bin dir -> PATH -> System32`, `LoadLibraryExW` mapped image reads, `--dbghelp-no-map`, `--dbghelp-fuzzy`, RAII guards, `~` prefix), and universal Rust/MSVC/Itanium demangling (`#7`).
- **`G-07` — Per-Function `--top N`, `--sort`, `--pressure` & `--by-crate` Views (`product`):** Wire symbol resolution, register pressure, and CLI options (`--top`, `--sort`, `--pressure`, `--by-crate`, `--pdb`, `--dbghelp*`) into `AuditConfig`, `src/audit/{mod,render}.rs`, and `src/main.rs` (`#8`).

## Completed & Pre-Seeded Milestones
- **Completed:**
  - `v0.1-baseline`: `cargo fma fast`, `contract`, `nuclear` Fat-LTO IR rewrite & transparent linker wrapper, and legacy `llvm-objdump` auditor.
  - `v0.2-core-engine-filters` (`G-01`..`G-04`, `#2`–`#5`, `#24`): Pure-Rust `iced-x86` + `object` + `gimli` engine replacing `llvm-objdump`, 4D `SimdTensor` + per-ISA `SimdAggregate`, composable filter algebra, multi-format loader (PE64/ELF/COFF/RyuJIT), ISA generation histogram + runtime dispatch heuristic, windowed unfused FMA & SSE↔AVX hazards, dual-denominator summary + 2D `--matrix` view, and graceful native inline `.text` data handling.
- **Pre-Seeded (`planned`) — `v0.4-mca-inspect` (`G-08`..`G-10`, `#9`–`#11`):**
  - `G-08` (`#9`): Built-in `llvm-mca` runner with innermost natural loop extraction, `GasFormatter` + `0(%rip)` sanitizer, batched `-json` summary mode, and `-bottleneck-analysis -timeline` detail mode.
  - `G-09` (`#10`): Option A `cargo-show-asm` (`cargo asm --file`) bridge for `Native`/`Pdb` symbols, `--print-asm-cmds` / `--fast-mode-hint`, and automatic annotated `iced-x86` Intel disassembler fallback for stripped/`DbgHelp`/`Synthetic`/RyuJIT functions.
  - `G-10` (`#11`): Wire `--mca`, `--mca-detail`, `--mcpu`, `--llvm-mca`, `--inspect`/`--asm`, `--fma-obj`, and `--print-asm-cmds` into CLI and `--top` table rendering.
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
