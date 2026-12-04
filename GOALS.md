# Project Goals, Non-Goals & Anti-Goals (`GOALS.md`)

> Every PR must advance an active Goal (`G-*`) and never violate an Anti-Goal (`AG-*`). Changes to `GOALS.md` pause for human merge (`needs-human`). Full technical spec: [docs/ARCHITECTURE_RULES.md](docs/ARCHITECTURE_RULES.md). Reference prototype & design: [prototype.html](prototype.html) and [brainstorming.md](brainstorming.md).

## Active Milestone — `v0.6-cli-usability-parity`

- Merge `G-14` through `G-17` and pass `python scripts/ci.py all` on Windows and Linux. Verify the supported terminal mouse and keyboard paths, exact-RVA replay, plain and JSON output, static native PE coverage, and the existing decode and analysis performance gates.
- Active label `goal:v0.6-cli-usability-parity`. Issues #57–#63 implement and verify the milestone contract in [issue #56](https://github.com/ondrejmalik/cargo-fma/issues/56) using the [architecture rules](docs/ARCHITECTURE_RULES.md#7-stage-5-specification--v06-cli-usability-parity) and [prototype](prototype.html).

### Active Goals (`G-14`..`G-17`)

- **`G-14` — Semantic terminal rendering (`product`, #57).** Add width-aware audit views and standard ANSI colors with a consistent TTY, environment, and `--color` policy. Preserve readable plain output, use text for every meaningful state, escape untrusted names, and keep JSON free of terminal controls.
- **`G-15` — Exact inspection, symbol diagnostics, and analysis correctness (`product`, #58–#60).** Carry exact RVAs from report rows through inspection and replay. Make DbgHelp provider selection, resolution, and provenance diagnosable while keeping PE audits static. Verify that summary and annotated views agree on analysis results.
- **`G-16` — MCA and interactive navigation (`product`, #61–#62).** Show real `llvm-mca` results for the selected function and region. Add an opt-in line-oriented session with clickable report text in supported terminals, keyboard activation, copyable exact-RVA commands, prompt completion, shell completions for one-shot CLI invocations, presets, and paging.
- **`G-17` — End-to-end verification and README (`product`, #63).** Exercise terminal styling and interaction, exact inspection and MCA replay, and static native PE in the existing verification pipeline. Document supported terminals, commands, fallbacks, and optional tool requirements.

## Completed Milestones
- **Completed:**
  - `v0.1-baseline`: `cargo fma fast`, `contract`, `nuclear` Fat-LTO IR rewrite & transparent linker wrapper, and legacy `llvm-objdump` auditor.
  - `v0.2-core-engine-filters` (`G-01`..`G-04`, `#2`–`#5`, `#24`): Pure-Rust `iced-x86` + `object` + `gimli` engine replacing `llvm-objdump`, 4D `SimdTensor` + per-ISA `SimdAggregate`, composable filter algebra, multi-format loader (PE64/ELF/COFF/RyuJIT), ISA generation histogram + runtime dispatch heuristic, windowed unfused FMA & SSE↔AVX hazards, dual-denominator summary + 2D `--matrix` view, and graceful native inline `.text` data handling.
  - `v0.3-pressure-symbols` (`G-05`..`G-07`, `#6`–`#8`, `#30`, `#34`): Intra-function CFG & natural loop backward `u64` register-pressure analysis with Win64/SysV callee-save exclusion (including `movdqa`/`RBP`/`__chkstk` prologues) and direct vs. folded stack spills, pluggable 4-tier symbol resolver (`Native > Pdb > Windows --dbghelp proxy > Synthetic`, preserving `RyuJit`) + universal Rust/MSVC/Itanium/.NET demangling and namespace rollup, and per-function `--top N` / `--sort` / `--pressure` / `--by-crate` views.
  - `v0.4-mca-inspect` (`G-08`..`G-10`, `#9`–`#11`, `#39`): Built-in fail-closed `llvm-mca` runner (sysroot/`PATH`/`--llvm-mca` discovery, innermost natural loop extraction, `GasFormatter` `0(%rip)` sanitizer, batched `-json` summary + `-bottleneck-analysis -timeline` detail), Option A `cargo asm --file` bridge with annotated `iced-x86` fallback, RVA-exact `--print-asm-cmds` / `--fast-mode-hint` replay commands, and `--mca` / `--mca-detail` / `--mcpu` / `--inspect` / `--fma-obj` CLI integration.
  - `v0.5-diff-ci-gates` (`G-11`..`G-13`, `#12`–`#14`): 3-tier stripped-safe matching (name, `.rdata`/IAT anchors, CFG/FP constants), `--diff <BASE> <NEW>` binary and per-function deltas, structured `--json` export, `--fail-on-unfused` and `--fail-on-hazards` CI gates, and end-to-end `fast` vs `nuclear` diff verification with `--audit` pass-throughs and README coverage.

## Non-Goals (`NG-*`)
- `NG-01` Heavy external CLI parser frameworks (`clap`, `structopt`); preserve `cargo-fma`'s lightweight manual CLI argument parsing and fast compile times.
- `NG-02` Full-screen TUI, web server, and GUI frontend. The HTML prototype specifies behavior for a pipe-friendly CLI and its opt-in line-oriented session.
- `NG-03` Executing target binaries or dynamic instrumentation/profiling. All `cargo fma audit` analysis is static. Windows target mapping uses data/resource image flags and never runs `DllMain`.
- `NG-04` ARM64/RISC-V instruction decoding in this roadmap. Supported inputs remain x86-64 PE/ELF/COFF/RyuJIT through v0.6.
- `NG-05` Modifying `cargo fma fast`/`contract`/`nuclear` LLVM IR semantics unless explicitly scoped by a bug fix.

## Anti-Goals (`AG-*` — Hard Reject)
- `AG-01` Silent fallbacks masking errors or faking passing gates (e.g., swallowing `llvm-mca` failures, fabricating MCA numbers, or returning exit 0 on broken binaries).
- `AG-02` Executing target code or loading an untrusted DbgHelp provider. When mapping a target PE, use `LoadLibraryExW` with `LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES`. Never run the target binary or its `DllMain` during `audit`.
- `AG-03` Breaking `cargo fma fast`, `contract`, or `nuclear` builds, Fat-LTO linker wrapping, or Linux/Windows cross-platform compilation.
- `AG-04` Unjustified `B A A B` performance regressions on decoding/analysis hot paths (target `<100ms` on 553k-instruction binaries) without `perf-override-approved`.
- `AG-05` Scope creep outside the issue's Touch Scope or editing `HANDOFF.md` directly.
- `AG-06` String-heuristic instruction classification or `llvm-objdump` spawning once `iced-x86` lands (use exact `iced-x86` `Mnemonic`, `EncodingKind`, `Register`, `CpuidFeature`, and `InstructionInfo`).
- `AG-07` Conflating `ZeroIdiom`, `Shuffle`, `Move`, and `FpArith` counts, or misrepresenting inferred `~` `DbgHelp` symbol names as authoritative PDB/Native symbols.
- `AG-08` `unsafe` outside the isolated Windows FFI boundary (`src/audit/symbols.rs`), any `unsafe` without a `// SAFETY:` comment, or leaking Win32/DbgHelp handles (`SymCleanup`/`FreeLibrary` must be RAII-guarded).
- `AG-09` Panicking on stripped binaries, missing PDBs, missing `llvm-mca`, missing `cargo-show-asm`, malformed PE/ELF sections, or non-x86 inputs (always return structured `Err(String)` or degrade gracefully).
