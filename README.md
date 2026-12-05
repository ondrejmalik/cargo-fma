# cargo-fma

[![CI](https://github.com/ondrejmalik/cargo-fma/actions/workflows/ci.yml/badge.svg)](https://github.com/ondrejmalik/cargo-fma/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

A lightweight Cargo subcommand (in the spirit of [`cargo-pgo`](https://github.com/Kobzol/cargo-pgo)) that enables **global FMA3 contraction and LLVM IR-level fast-math (`contract` / `reassoc contract`)** across an entire Rust crate graph — including dependencies — **without modifying source code**, plus a built-in ISA/FMA3 binary auditor.

## Why?

Unlike Clang (`-ffp-contract=fast`), `rustc` preserves strict IEEE-754 floating-point semantics by default and never attaches LLVM IR `contract` or `reassoc` flags to `a * b + c` or reduction loops. Even with `-C target-cpu=x86-64-v3` or `native` and Fat LTO, a large Rust game or engine binary typically emits almost **zero** FMA3 instructions unless every call site manually uses `.mul_add()`.

`cargo-fma` gives you three progressive levels of FMA optimization plus an `audit` command to verify the exact machine code produced:

| Subcommand | Mechanism | What it unlocks |
|---|---|---|
| `cargo fma fast` | Injects `-C target-cpu=<cpu> -C llvm-args=-fp-contract=fast` via `CARGO_ENCODED_RUSTFLAGS` | Backend `SelectionDAG` fusion of adjacent `fmul + fadd/fsub` across all crates (never silently dropped by `--target` or `.cargo/config.toml`). |
| `cargo fma contract` | Forces Fat LTO + wraps the linker, rewrites merged pre-LTO bitcode to add IR `contract` on every `fadd`/`fsub`/`fmul`/`fdiv`, re-runs `opt -passes=lto<O3>` + `llc -O3`, and links natively | Middle-end + backend FMA contraction across inlined boundaries without reordering reductions. |
| `cargo fma nuclear` | Same transparent Fat-LTO bitcode pipeline, injecting **`reassoc contract`** (or full `fast` with `--fast-math`) | Full FMA contraction **plus** reassociated/vectorized 128-bit (`xmm`) & 256-bit (`ymm`) FMA reduction loops (e.g., dot products, sums, noise/DSP). |
| `cargo fma audit <bin>` | Pure-Rust static analysis using `iced-x86`, `object` and symbol/debug readers | Exact instruction decoding, composable SIMD/ISA filters, FMA and unfused-pair counts, per-function pressure, cross-binary matching and CI gates. No target execution or external disassembler required. |

## How `nuclear` & `contract` Work (Without Hardcoding Linker Flags)

Instead of trying to reconstruct Cargo's linker arguments manually, `cargo-fma` passes `-C save-temps -C linker=<path-to-cargo-fma>` to the final Fat-LTO crate:

1. Cargo builds the entire dependency graph with Fat LTO + `codegen-units=1` and `-C target-cpu=<cpu>`.
2. `rustc` emits the merged Fat-LTO bitcode (`*.lto.after-restriction.bc`) alongside its `.o` file and invokes `cargo-fma` as the linker with the **exact native linker arguments** (including Windows UTF-16LE/UTF-8 `@response` files, native `.lib`/`.a` archives, resources, and SDK paths).
3. `cargo-fma` intercepts the Fat-LTO `.o`, uses rustup's **exact matching** `llvm-tools` (`opt --strip-debug` → `llvm-dis` → streaming Rust IR patcher → `opt -passes=lto<O3>` → `llc -O3 -filetype=obj`) to produce `*.fma.o`, swaps it into the linker arguments, and forwards to the real linker (`rust-lld` on Windows MSVC, `cc` on Unix).

Zero C++ LLVM plugin ABI issues, zero version mismatches with `rustc`'s LLVM, and works out of the box on any Rust project.

## Requirements

- Rust toolchain (`rustc` / `cargo`)
- For `contract` and `nuclear`, install rustup's matching `llvm-tools` component once:
  ```bash
  rustup component add llvm-tools
  ```

- Plain `audit` requires no LLVM executables or PDB. Optional `--mca` needs `llvm-mca` (Rust sysroot, PATH, or `--llvm-mca <PATH>`); optional assembly interoperability uses `cargo-show-asm` with file disassembly support.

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
| `--audit-top <N>` | Pass `--top N` to the post-build auditor (positive integer; requires `--audit`) |
| `--audit-mca` | Pass `--mca` to the post-build auditor (requires `--audit`; defaults to top 5 if no count is supplied) |

## Static binary audit

Audit x86-64 PE/ELF executables, COFF objects (including the wrapper's `.fma.o`), and saved .NET RyuJIT assembly listings containing machine bytes. The pure-Rust decoder works without symbols; stripped functions have synthetic addresses/names. It never runs the target. It counts instructions in the binary, not dynamic executions or measured CPU cycles.

```bash
cargo fma audit target/release/my_app.exe
cargo fma audit jit.asm --128 --fp --matrix width,op
cargo fma nuclear --audit target/release/my_app.exe --audit-top 5 --audit-mca -- --bin my_app
```

### Composable filters and views

The four-dimensional SIMD tensor keeps exact joint counts; flags OR within an axis and AND across axes. An ISA filter additionally restricts the instruction generation. For example, `--128 --256 --fp --reg --vex` selects 128- or 256-bit floating-point arithmetic with register-only operands and VEX encoding.

| Axis | Flags |
|---|---|
| Width | `--scalar --128 --256 --512 --mask --packed` |
| Operation | `--fp --int --logic --zero --shuffle --mov --cvt --arith --compute --no-zero --no-mov` |
| Operand | `--reg --mem --load --store --spill` |
| Encoding | `--leg --vex --evex` |
| ISA generation | Repeat `--isa v1\|v2\|v3\|v4\|ext` as needed (one value per flag). |

The text report shows counts and both filtered and whole-scope percentages, scalar/packed true FP arithmetic, lane-weighted operations, FMA3 by width, packed:scalar FMA, adjacent and dependency-aware windowed unfused pairs, spills and SSE/AVX transition hazards. Zero idioms, shuffles, moves and conversions are separate from true FP arithmetic. Width is not lane count: 128-bit FP32 has four lanes, FP64 two. The whole-binary ISA generation histogram includes non-SIMD instructions; runtime-dispatch pockets are inferred, not proof of executed paths.

```bash
cargo fma audit app.exe --128 --256 --fp --no-zero --matrix width,op --fma-window 8
cargo fma audit app.exe --isa v3 --isa v4 --matrix enc,mem
cargo fma audit app.exe --sym 'transform|dot' --crate my_crate --top 10 --sort packed-fp --pressure --by-crate
```

`--matrix` takes two distinct axes from `width,op,mem,enc`. `--sym` is a regular expression and `--crate` a namespace prefix. `--sort` supports `insns, filtered, packed-fp, fma, unfused, spills, pressure, vex, legacy, hazards` (one key). Per-function and namespace columns count whole selected functions, independently of SIMD/ISA filters. `--pressure` uses static CFG/liveness analysis for peak vector/GPR registers, loop pressure, ABI nonvolatile use and direct/folded spills; it is not runtime register occupancy.

### Symbols, assembly and microarchitecture

Native symbols and PDBs take precedence over inferred names. Use `--pdb <PATH>` for an explicit PDB, or on Windows `--dbghelp [PATH]` for optional DbgHelp proxy resolution (inferred names marked `~`). `--dbghelp-no-map` disables image mapping; `--dbghelp-fuzzy` permits fuzzy matching. Unresolved functions remain inspectable by RVA.

```bash
cargo fma audit app.exe --dbghelp --top 5 --pressure
cargo fma audit app.exe --top 5 --mca --mcpu znver2
cargo fma audit app.exe --mca-detail 0x1234 --mcpu znver2
cargo fma audit app.exe --mca-detail 0x1234 --mca-loop 0x1260 --mca-dispatch-width 6
cargo fma audit app.exe --mca-detail 0x1234 --mca-all-loops --mca-dispatch-width 6
cargo fma audit app.exe --inspect '#1' --top 5 --print-asm-cmds
cargo fma audit app.exe --inspect 0x1234 --fma-obj app.fma.o
cargo fma audit app.exe --top 5 --print-asm-cmds --fast-mode-hint
cargo asm --file app.fma.o --intel -- my_crate::dot
```

The built-in `llvm-mca` runner models selected loops (or bounded function regions), reporting IPC, reciprocal throughput and bottlenecks for the selected scheduling model (default `znver2`); `--mca-detail` identifies the region and adds a timeline. These are static model estimates, not measured performance. Missing/failed tools are reported rather than inventing results. A failed region is reported as unavailable or `ERR`, without hiding valid results for other functions; a model failure makes the command fail. `--inspect` (alias `--asm`) accepts rank, exact RVA or symbol. Option A uses `cargo asm --file` when a suitable object/binary and unambiguous authoritative symbol identify the selected function; otherwise the annotated `iced-x86` disassembly shows the actual instructions, loop/block structure and FMA/spill/hazard tags, with the fallback reason. `--fma-obj` overrides object selection. Use `--keep-temps` to retain intermediate build objects.

For annotated inspection with MCA, replace `--inspect` with `--mca-detail` using the same selector and remove `--mca`. Summary MCA requires a resolvable `llvm-mca` even when the selection has no modelable region.

`--inspect` lists detected natural-loop header RVAs, including loops outside the supported region bounds. Use `--mca-loop 0xRVA` with `--mca-detail <function>` or with `--mca` (the containing function must be among the selected top rows). The loop RVA is relative to the audited image, not the function. Use `--mca-detail <function> --mca-all-loops` to model every eligible loop in that function; unsupported loops and LLVM failures are identified separately. Without an explicit loop, the default is a static innermost-loop/compute-density heuristic, not a hotness measurement. Multi-block loops are linearized from the actual header; MCA does not model dynamic branch probabilities.

`--mca-dispatch-width N` passes LLVM's `-dispatch=N` to summary and detail, and is retained in MCA replay commands. It defaults to the selected CPU model's width. For example, some LLVM versions model `znver2` at width 4; width 6 is an optional sensitivity experiment. Changing it does not change all other scheduling-model assumptions or establish measured IPC. Summary text and JSON include the actual reported dispatch width and modeled region RVA. Total uOps are LLVM's simulated total across its iterations, not a static instruction count.

`--print-asm-cmds` prints replay commands using the selected binary and its exact `0xRVA`. A rank such as `'#1'` is specific to the current filters and sort order; an RVA identifies the same function after ranking changes, even for duplicate names, synthetic symbols, or inferred DbgHelp names. `--fast-mode-hint` prints a separate source rebuild hint, not an address-exact replacement for inspection.

On Windows, `--dbghelp` explicitly permits loading a symbol-provider DLL. Use it only with a provider and dependencies you trust. Without an explicit path, the first existing `dbghelp.dll` is selected in this order: current directory, audited binary directory, cargo-fma executable directory, PATH, then System32. `--dbghelp <PATH>` selects that file explicitly. The audit reports the actual provider, mapped/no-map and exact/fuzzy mode, queried/resolved counts and failures. Missing exports or failed initialization are reported; unresolved addresses remain available for RVA inspection. Native and identity-checked PDB symbols take precedence, and inferred names are marked `~`. Normal audits do not load a provider. The target image is never executed, and the target itself or a file alias of it cannot serve as the provider. `--dbghelp-fuzzy` allows nonzero displacement; omit it for exact matches.

### Terminal output and navigation

Text reports use semantic ANSI styles, but all labels, counts and diagnostics remain meaningful without color. `--color auto` (default) enables styles only when stdout is a terminal, `TERM` is not `dumb`, and `NO_COLOR` is unset or empty. `--color always` and `--color never` override those environment checks. `--json` always emits plain JSON, including when `--color always` is supplied. `--width <COLUMNS>` overrides report layout; otherwise cargo-fma uses the stdout terminal width, then `COLUMNS`, then 80. `--expanded` adds full names, RVAs and detailed instruction breakdowns. Long replay commands are preserved even at narrow widths.

```bash
cargo fma audit app.exe --top 10 --pressure --expanded --color never
cargo fma audit app.exe --width 42 --print-asm-cmds
cargo fma audit app.exe --top 10 --mca --mcpu znver2 --interactive
```

The last command explicitly starts a line-oriented terminal session on a supported interactive Windows console (including Windows Terminal/ConPTY) or POSIX terminal (including a Linux PTY). Both stdin and stdout must be terminal streams; use one-shot mode for pipes, redirects, JSON, or CI threshold gates. The interactive report appends pages to normal scrollback. No shell is executed by selecting a row.

| Input | Action |
|---|---|
| Left click rank, name or MCA metric | Inspect the exact displayed function or open its MCA detail; click a matched name in a diff to inspect the candidate |
| Up / Down | Scroll one report line, retaining a selected action while it is visible |
| Mouse wheel | Scroll three report lines |
| PageUp / PageDown | Move a whole page |
| Home / End | Jump to the start / end of the report |
| Tab / Shift+Tab, Enter | Select the next / previous exact action (across pages), then open it |
| `/`, `n`, `N` | Search displayed report lines and move between matches |
| `b`, Esc | Return to the preceding report or leave a prompt |
| `:` | Open a command prompt; matching options and values appear above the input as you type |
| Tab / Shift+Tab (inside command prompt) | Insert/cycle the next or previous completion; Enter runs the edited command |
| Up / Down (inside command prompt), Ctrl+P / Ctrl+N | Navigate command history; Down past newest restores your draft |
| `y` | Copy the entire current report as plain text, including lines outside the viewport |
| `c` | Print and copy the selected exact replay command |
| `?`, `q`, Ctrl+C | Help, quit, interrupt |

In the prompt, omit the leading `--` from audit options: for example, `top 10 sort unfused fp 128` or `name 'Transform' crate glam top 20 sort packed-fp`. The latter uses `name` as an alias for `sym`. These commands replace the view flags on the current binary; combine the filters you want in one command. Existing dashed options and pasted full CLI replay commands still work. The standalone CLI still requires its usual flags. Use `inspect 0x1234`, `mca-detail 0x1234`, `audit <PATH> <OPTIONS>`, `preset pressure`, `preset matrix`, `preset mca`, or `preset diff BASE NEW` for more views. Quote paths and values with spaces; prefix a filename identical to a bare option with `./`, or use `--` to terminate options. Use `back`, `help`, and `quit` for navigation. Each active page has its own hit targets, so clicks stay associated with the displayed binary and function after a resize or sort change.

The most recent 500 command entries are saved across sessions, skipping consecutive duplicates. History is local to your user account: `%LOCALAPPDATA%/cargo-fma/history.json` on Windows and `$XDG_STATE_HOME/cargo-fma/history.json` (default `~/.local/state/cargo-fma/history.json`) on POSIX. Commands may contain paths or symbol queries; set `CARGO_FMA_HISTORY=0` to keep history in memory only, or set it to a custom file path. Persistence is best-effort and does not prevent the session from working if the file is unavailable.

On Windows, `y` and `c` write to the native Unicode clipboard; no external clipboard command is launched. The copied report contains the current filtered/sorted view (or inspection/MCA/diff detail), not just the visible page, without selection markers, paging controls, or ANSI styling. On other platforms, or when using a remote terminal, explicitly set `CARGO_FMA_OSC52=1` to request OSC52 clipboard delivery instead. Terminal support and permission determine whether OSC52 actually reaches the clipboard; cargo-fma does not claim delivery succeeded. If native clipboard copying fails, no native backend exists, or OSC52 is used, `y` also prints the complete plain report into scrollback for manual copying. Set `CARGO_FMA_CLIPBOARD=0` to disable both clipboard backends and print only. Press Enter or Esc to return from a copy notice. In mouse-reporting terminals such as Windows Terminal, holding Shift while selecting text bypasses mouse capture; then use the terminal's ordinary copy shortcut (Ctrl+Shift+C in Windows Terminal).

### Shell completion

Generate the definitions from the installed cargo-fma binary (no additional completion package is required). Bash:

```bash
cargo fma completions bash > cargo-fma-completions.bash
source ./cargo-fma-completions.bash
```

PowerShell:

```powershell
cargo fma completions powershell | Set-Content -Encoding utf8 cargo-fma-completions.ps1
. ./cargo-fma-completions.ps1
```

Source the generated file from your shell profile for persistent completion. Both `cargo fma audit` and `cargo-fma audit` support Tab completion for flags, supported values (including sort, color, width, CPU and count candidates), and paths. Completion suggestions are arguments, not executable commands. For example, type `cargo fma audit app.exe --sort ` or `cargo-fma audit --color=a` and press Tab.

### Saved .NET JIT listings

The RyuJIT parser consumes saved disassembly with machine bytes. For a managed program you control, disable tiering and ReadyToRun and select methods of interest, then run that benign managed workload to produce the listing. For example, in PowerShell:

```powershell
$env:DOTNET_JitDisasm = '*Kernel*'
$env:DOTNET_JitDisasmWithCodeBytes = '1'
$env:DOTNET_TieredCompilation = '0'
$env:DOTNET_ReadyToRun = '0'
$env:DOTNET_JitStdOutFile = "$PWD/jit.asm"
dotnet ./bin/Release/net8.0/MyApp.dll
cargo fma audit jit.asm --128 --fp --top 5 --print-asm-cmds
```

The listing contains emitted code for methods that were actually JIT-compiled; it does not prove execution frequency or cover methods that the managed program never compiled. The auditor subsequently reads the listing without running the managed application.

### Diff, JSON and CI gates

Build separate output directories to avoid overwriting the baseline or reusing Fat-LTO artifacts. Preserve symbols with release debug info and `--keep-debug` when needed. Use the platform's executable suffix.

```bash
cargo fma fast -- --target-dir target/fast
cargo fma nuclear -- --target-dir target/nuclear
cargo fma audit --diff target/fast/release/my_app.exe target/nuclear/release/my_app.exe --top 5
cargo fma audit --diff base.exe new.exe --top 5 --sort fma-delta --json
cargo fma audit --diff base.exe new.exe --sym 'shuffles::shuffle_shishua_portable_simd' --mca --mca-dispatch-width 6 --json
cargo fma audit new.exe --top 5 --pressure --by-crate --matrix width,op --json
cargo fma audit new.exe --json --fail-on-unfused 20 --fail-on-hazards 0
```

Diff values are candidate minus baseline. Match tiers are authoritative name (`T1:name`), string/import anchors (`T2:anchor`), and CFG shape plus FP constants (`T3:cfg+const`); the latter two are heuristic, and unmatched functions are reported rather than forced into pairs. The text view reports binary-wide and per-function deltas, including FMA, unfused, spill, packed FP and optional comparable MCA IPC. Delta sort keys: `fma-delta, unfused-delta, packed-fp-delta, spill-delta, insn-delta, pressure-delta`. `--top` limits diff text rows, not JSON pairs. `--sym REGEX` filters matched rows if either identity matches, and filters unmatched functions separately, after global matching and before top-N or MCA selection. Binary-wide summary totals and CI gates remain unchanged. Filtered or expanded text and JSON include direct/folded spills, GPR/vector transfers and comparable MCA uOps/throughput deltas; JSON includes per-side MCA metadata. MCA deltas require the same CPU and dispatch width. Inspect each side's chosen loop when comparing functions with different control flow.

Tier 1 uses Native and PDB symbols. RyuJIT methods may appear as unmatched even when their names agree.

The FMA3 headline and binary diff count three-operand FMA forms. JSON reports their counts in `stats.fma.fma3_by_width` in scalar, 128-bit, 256-bit, and 512-bit order. The existing aggregate FMA fields and per-function FMA deltas include all counted FMA forms.

`--json` writes a structured report to stdout (single-binary schema version 1 includes metadata, total/filtered counts, tensor axes and counts, ISA histogram, FMA3, unfused and hazard counts, and ranked functions with pressure/MCA fields; unavailable optional metrics are null). Diff JSON contains baseline/candidate metadata, signed summary deltas, all matched pairs and unmatched functions. JSON takes precedence over `--matrix` and `--by-crate` text views: it exposes the tensor and ranked function records, not rendered tables. `--by-crate` still requests pressure analysis. Single-binary JSON defaults to five top functions.

Both gates are inclusive budgets for binary-wide windowed unfused pairs or SSE/AVX hazards: exit 0 when the count is at most MAX, nonzero on violation, with observed count and budget on stderr. In diff mode gates check the candidate, not the signed delta. JSON is still emitted when a threshold fails, so CI can retain the report. Choose budgets from a representative baseline rather than assuming zero is always reasonable.

When either threshold gate is enabled, every method in the audited RyuJIT listing (the candidate in diff mode) must have a validated `; Total bytes of code` footer. Footerless listings remain usable for exploratory audits and as diff baselines.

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
