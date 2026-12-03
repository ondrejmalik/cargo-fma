# Handoff Snapshot (`HANDOFF.md`)

> Updated only at milestone transitions (`handoff-sync`). Live queue is always the pinned GitHub `Roadmap` issue.

- **Active Milestone:** `v0.4-mca-inspect` (`goal:v0.4-mca-inspect`, `#9`–`#11`: parallel `#9` & `#10`, followed by `#11`; Roadmap `#16`).
- **Completed:**
  - `v0.1-baseline`: `cargo fma fast` / `contract` / `nuclear` Fat-LTO LLVM IR fast-math rewrite & transparent linker wrapper, plus initial `llvm-objdump`-based `cargo fma audit`.
  - `v0.2-core-engine-filters` (`#2`–`#5`, `#24`): Pure-Rust `iced-x86` + `object` + `gimli` engine, 4D `SimdTensor` + per-ISA `SimdAggregate`, multi-format loader (PE64/ELF/COFF/RyuJIT), ISA generation histogram, windowed FMA & SSE↔AVX hazards, composable CLI filters + 2D `--matrix` view, and graceful native inline `.text` data handling.
  - `v0.3-pressure-symbols` (`#6`–`#8`, `#30`, `#34`): Intra-function CFG & natural loop backward `u64` register-pressure analysis with Win64/SysV callee-save exclusion (`movdqa`/`RBP`/`__chkstk`), direct vs. folded spills, 4-tier symbol resolver (`Native > Pdb > Windows --dbghelp > Synthetic`, preserving `RyuJit`) + universal demangling/namespace rollup, and `--top N` / `--sort` / `--pressure` / `--by-crate` views.
- **Upcoming Pre-Seeded Milestones:**
  - `v0.5-diff-ci-gates` (`G-11`..`G-13`, `#12`–`#14`: 3-tier stripped-safe cross-binary `--diff`, structured `--json` schema, CI `--fail-on-*` gates, E2E & docs).
- **Deferred Polish:** Non-blocking polish items tracked in pinned Backlog `#15` (and `#23`).
- **Verification:** `python scripts/ci.py all` (hygiene, layers, lint, tests, headless E2E, ratchet, bench self-test).
