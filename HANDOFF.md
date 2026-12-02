# Handoff Snapshot (`HANDOFF.md`)

> Updated only at milestone transitions (`handoff-sync`). Live queue is always the pinned GitHub `Roadmap` issue.

- **Active Milestone:** `v0.2-core-engine-filters` (`goal:v0.2-core-engine-filters`, `#2`–`#5`: `#2` unblocks parallel `#3` & `#4`, followed by `#5`; Roadmap `#16`).
- **Completed:**
  - `v0.1-baseline`: `cargo fma fast` / `contract` / `nuclear` Fat-LTO LLVM IR fast-math rewrite & transparent linker wrapper, plus initial `llvm-objdump`-based `cargo fma audit`.
- **Upcoming Pre-Seeded Milestones:**
  - `v0.3-pressure-symbols` (`G-05`..`G-07`, `#6`–`#8`: CFG/loop register pressure, direct/folded spills, Native/PDB/Windows `--dbghelp` symbols, `--top`/`--by-crate`).
  - `v0.4-mca-inspect` (`G-08`..`G-10`, `#9`–`#11`: batched `llvm-mca` loop analyzer & bottleneck timeline, Option A `cargo asm --file` bridge + annotated `iced-x86` disassembler).
  - `v0.5-diff-ci-gates` (`G-11`..`G-13`, `#12`–`#14`: 3-tier stripped-safe cross-binary `--diff`, structured `--json` schema, CI `--fail-on-*` gates, E2E & docs).
- **Deferred Polish:** Non-blocking polish items tracked in pinned Backlog `#15`.
- **Verification:** `python scripts/ci.py all` (hygiene, layers, lint, tests, headless E2E, ratchet, bench self-test).
