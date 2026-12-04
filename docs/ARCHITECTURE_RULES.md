# `cargo-fma` Engineering Guide & Project Constitution

This document is the authoritative engineering specification for AI coding agents and human contributors working on **`cargo-fma`**: a Cargo subcommand for global FMA3 contraction and LLVM IR fast-math (`fast`, `contract`, `nuclear`) plus a high-speed pure-Rust `iced-x86` static binary auditor supporting Rust, C/C++, stripped binaries, and `.NET` RyuJIT outputs.

> [AGENTS.md](../AGENTS.md) defines contributor operations. Read **only** the sections relevant to your issue's Touch Scope. Reference prototype & design notes: [prototype.html](../prototype.html) and [brainstorming.md](../brainstorming.md).

---

## 1. Project Identity & Core Philosophy

`cargo-fma` pairs global LLVM IR FMA3 optimization (`fast` / `contract` / `nuclear`) with a pure-Rust static binary performance auditor (`cargo fma audit`) that answers **how a binary is actually structured at the instruction level without running it**:

1. **Pure-Rust Speed & Hardware Exactness:** Decode `.text` directly with `object` + `gimli` + `iced-x86` in parallel (`rayon`), targeting `<100 ms` on a 553k-instruction binary and eliminating `llvm-objdump` string-parsing heuristics from `audit`.
2. **Composable Signal Over Raw Noise:** Separate genuine arithmetic (`fp_arith`, `int_arith`) from register-zeroing idioms (`zero_idiom`), lane shuffles (`shuffle`), memory movement (`move`), stack spills (`stack_spill`), and runtime CPU-dispatch pockets.
3. **Works on Any x86-64 Binary (No Rust or PDB Required):** Decouple function boundary discovery (`.pdata`, `.eh_frame`, COFF sections, gap/leaf scan, RyuJIT `.asm`) from symbol resolution (`Native > Pdb > --dbghelp > Synthetic`), so per-function stats, register pressure, `llvm-mca`, `--inspect`, and 3-tier `--diff` work identically on stripped C++/NativeAOT binaries and `.NET` RyuJIT dumps.
4. **Zero Regressions to Existing Build Pipeline:** `cargo fma fast`, `contract`, and `nuclear` (Fat-LTO bitcode rewrite + transparent linker wrapper in `src/ir.rs` & `src/linker.rs`) must remain untouched and green on both Windows and Linux.

---

## 2. Target Module Layout & Dependencies

```text
src/
├── main.rs                 # Manual CLI parsing for fast/contract/nuclear/audit & --diff
├── ir.rs                   # Existing LLVM IR rewrite pipeline (unchanged)
├── linker.rs               # Existing Fat-LTO wrapper (unchanged; retains *.fma.o with --keep-temps)
└── audit/
    ├── mod.rs              # Audit CLI arg parser (AuditConfig, FilterSpec) & orchestration
    ├── model.rs            # 4D SimdTensor, FilterSpec algebra, IsaGen, FunctionReport, JSON schema
    ├── loader.rs           # PE (.pdata/.xdata), ELF (.eh_frame), COFF (.obj), RyuJIT .asm, .rdata/IAT
    ├── symbols.rs          # Native > PDB > Windows --dbghelp proxy > sub_<rva> + universal demangling
    ├── analyze.rs          # iced-x86 decode, 4D tensor, ISA gens, windowed FMA, hazards, CFG & reg pressure
    ├── mca.rs              # Loop extraction, GasFormatter 0(%rip) sanitizer, batched llvm-mca runner
    ├── inspect.rs          # Option A cargo-show-asm (--file) bridge + annotated iced-x86 fallback
    ├── diff.rs             # 3-tier stripped-safe function matcher & A/B delta engine
    └── render.rs           # Dual-denominator summary, 2D matrix, --top/--by-crate, diff, and JSON formatters
```

### Feature-Trimmed `Cargo.toml` Dependencies
Keep dependencies minimal and feature-trimmed (no `clap`, no `nasm`/`masm` formatters):
- `iced-x86 = { version = "1.22", default-features = false, features = ["std", "decoder", "instr_info", "op_code_info", "gas", "intel"] }`
- `object = { version = "0.36", default-features = false, features = ["read_core", "pe", "elf", "coff", "xcoff"] }`
- `gimli = { version = "0.31", default-features = false, features = ["read"] }`
- `pdb = "0.8"`
- `rustc-demangle = "0.1"`, `msvc-demangler = "0.11"`, `cpp_demangle = "0.4"`
- `regex = { version = "1", default-features = false, features = ["std", "perf"] }`
- `serde = { version = "1", features = ["derive"] }`, `serde_json = "1"`
- `rayon = "1"`
- Windows-only (`[target.'cfg(windows)'.dependencies]`):
  - `libloading = "0.8"`
  - `windows-sys = { version = "0.59", features = ["Win32_System_LibraryLoader", "Win32_System_Threading"] }`

For v0.6, use the standard library and existing dependencies where they suffice. At most one new, feature-trimmed terminal crate is allowed if needed for terminal sizing, input, or mouse support. `Cargo.toml` is protected and any change to it requires manual maintainer merge through the existing governance checks.

---

## 3. Stage 1 Specification (`v0.2-core-engine-filters`)

### 3.1 Dense 4D Contingency Tensor & Composable Filter Algebra (`model.rs`)
Replace flat 1D marginal counters with a fixed-size 4D tensor (`5 * 7 * 4 * 3 = 420` `u64` cells = `3,360` bytes, L1d-resident, zero-branch recording):

- **`SimdWidth` (5):** `Scalar = 0`, `W128 = 1`, `W256 = 2`, `W512 = 3`, `Mask = 4`.
- **`OpClass` (7):**
  - `FpArith = 0`: `add/sub/mul/fma/div/sqrt/min/max/rcp/rsqrt/round`
  - `IntArith = 1`: `padd/pmul/pabs/psad/pmadd/aes/sha/gfni/vnni`
  - `Logic = 2`: genuine bitwise ops (`and/or/xor/andn/ptest/pternlog`) excluding zero-idioms
  - `ZeroIdiom = 3`: `xorps/xorpd/pxor/vxor*/vpxor*` where source registers are identical (`op0 == op1` Legacy, `op1 == op2` VEX/EVEX)
  - `Shuffle = 4`: `shuf/perm/unpck/blend/broadcast/insert/extract/align/pack`
  - `Move = 5`: `mov*/pmov*/lddqu/maskmov/gather/scatter/compress/expand`
  - `CmpCvt = 6`: `comi*/ucomi*/cmp*/pcmp*/cvt*`
- **`MemMode` (4):** `RegOnly = 0`, `MemLoad = 1`, `MemStore = 2`, `StackSpill = 3` (`RSP`/`RBP`-based memory operand outside detected prologue/epilogue callee-save runs).
- **`Encoding` (3):** `Legacy = 0`, `Vex = 1`, `Evex = 2`.

**Filter Semantics (`FilterSpec`):**
- Bitmasks per axis: `widths: u8`, `ops: u16`, `negate_ops: u16`, `mem: u8`, `encs: u8`, `isa_gens: u8`.
- **OR within an axis, AND across axes.** An empty (`0`) axis mask defaults to wildcard (all bits set). Apply `& !negate_ops` after resolving `ops`.
- **Presets:**
  - `--packed` -> `W128 | W256 | W512`
  - `--arith` -> `FpArith | IntArith`
  - `--compute` -> `FpArith | IntArith | Logic`
  - `--mem` -> `MemLoad | MemStore | StackSpill`
  - `--no-zero` / `--no-mov` -> set bits in `negate_ops`
- **Dual Denominators:** Whenever any filter is active, every printed row displays both `% of filt` and `% of all` (e.g., `218 (17.36% of filt | 0.039% of all)`).
- **True FP Compute Ratio:** Always print `Packed:Scalar = P:S (ratio) | lane-weighted ops=N (excl. zero/mov)` where lane-weighted counts `1*scalar`, `4*w128_ps`, `2*w128_pd`, `8*w256_ps`, `4*w256_pd`, `16*w512_ps`, `8*w512_pd`, plus FP precision mix (`f16/f32/f64`).

### 3.2 Whole-Binary ISA Generation Histogram
Fold every decoded instruction's `instr.cpuid_features()` (including scalar GPR instructions like `shlx`, `mulx`, `rorx`, `pext`, `popcnt`, `tzcnt`, `lzcnt`, `crc32`, `movbe`) into its maximum bucket:
- `V1` (`x86-64-v1`): Baseline GPR, SSE, SSE2
- `V2` (`x86-64-v2`): SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF/SAHF
- `V3` (`x86-64-v3`): AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT, MOVBE, OSXSAVE
- `V4` (`x86-64-v4`): AVX-512F, BW, CD, DQ, VL
- `Ext`: AES/VAES, PCLMULQDQ/VPCLMULQDQ, SHA, GFNI, AVX-VNNI, AVX-512 FP16/BF16, AMX

Compute **Effective Minimum ISA** and annotate `[likely runtime CPU dispatch]` when `v1+v2 > 90%` and `0 < v3+v4 < 5%` (concentrated in a small fraction of functions).

### 3.3 Multi-Format PDB-Free Binary Loader (`loader.rs`)
Produce a unified `LoadedImage { format, abi, image_base, image_size, text_sections, functions, rdata_strings, rdata_bytes, iat_thunks, native_symbols }`:
- **PE64 (`.exe`/`.dll`/NativeAOT/ReadyToRun):** Parse `IMAGE_DIRECTORY_ENTRY_EXCEPTION` (`.pdata` `RUNTIME_FUNCTION` `{begin, end, unwind}`), merge chained `.xdata` (`UNW_FLAG_CHAININFO`) entries into their parent function, harvest Export Table + COFF symbols into `native_symbols`, and IAT/ILT into `iat_thunks`.
- **ELF:** Parse `.eh_frame` FDEs via `gimli::EhFrame` (`initial_address + len`), union with `.symtab`/`.dynsym` `STT_FUNC` symbols, and map PLT stubs into `iat_thunks`.
- **COFF `.obj`:** Enumerate executable/COMDAT sections and `IMAGE_SYM_DTYPE_FUNCTION` symbols, deriving `end_va` from the next symbol in the same section or section end.
- **Gap & Leaf-Function Recovery:** Scan uncovered executable gaps for direct `call rel32` targets and `>=4`-byte `int3` (`0xCC`)/multi-byte `nop` padding runs; split non-padding gaps into leaf `FunctionSpan`s.
- **`.NET RyuJIT` Text Adapter:** Detect `; Assembly listing for method <Name>` headers when magic bytes are not MZ/`\x7fELF`/COFF, parse emitted hex instruction bytes into synthetic `FunctionSpan` buffers so RyuJIT dumps hit the exact same `iced-x86` pipeline.
- **`.rdata` Indexing:** Map null-terminated ASCII/UTF-16 string VAs to FNV-1a hashes (`rdata_strings`) and retain read-only section slices (`rdata_bytes`) for RIP-relative FP constant resolution.

### 3.4 `iced-x86` Analysis Core, Windowed FMA & Hazards (`analyze.rs`)
- Process functions in parallel with `rayon::par_iter()` using per-thread reusable `InstructionInfoFactory` and `Vec<Instruction>`.
- Skip `Nop`, `Fnop`, `Endbr64`, `Int3` from instruction totals.
- **Windowed Unfused FMA (`--fma-window N`, default `8`):** Maintain `mul_defs: [Option<MulDef>; 32]` indexed by vector register ID (`0..32`), cleared on `FlowControl` transitions (`ConditionalBranch`, `UnconditionalBranch`, `Call`, `IndirectCall`, `Return`, `IndirectBranch`) and register overwrites. On `add*/sub*`, if any read source register holds a matching `(width, precision)` `MulDef` within `<= N` instructions, increment `unfused_windowed` (and `unfused_adjacent` if distance == 1) and clear that slot.
- **AVX-256 ↔ Legacy SSE Hazards:** Track `ymm_dirty` (set on W256/W512 VEX/EVEX, cleared on `Vzeroupper`/`Vzeroall`, propagated across CFG edges); increment `sse_avx_hazards` if a Legacy SSE instruction, `Return`, or external `Call` executes while `ymm_dirty == true`.
- **Expensive & Domain-Crossing Counters:** `div_sqrt`, `gather_scatter`, `horiz_ops` (`vhadd`/`vhsub`/`dpps`/`dppd`), `gpr_vec_cross` (`*movd`/`*movq` with GPR, `*pinsr*`, `*pextr*`, `*cvtsi2*`, `*cvt*2si`), and `fp_int_cross` (per-register last-written domain tracking excluding `ZeroIdiom`).

### 3.5 Views & 2D Matrix (`render.rs`)
- `--matrix <axis1>,<axis2>` where axes are `width`, `op`, `mem`, `enc` (e.g., `--matrix width,op` or `--matrix width,enc`), respecting active `FilterSpec` masks and printing row totals.

---

## 4. Stage 2 Specification (`v0.3-pressure-symbols`)

### 4.1 Intra-Function CFG & Static Register Pressure (`analyze.rs`)
- **CFG & Natural Loops:** Build `BasicBlock`s from `span.start_va`, intra-function `near_branch_target()`, and `next_ip()` after terminators. Detect natural loops via iterative dominators (fallback to backedge `target_va <= branch_va` if `blocks > 512`) and mark `loop_depth`.
- **Prologue/Epilogue Callee-Save Exclusion:** Scan entry block (before first branch/call) for `push <nv_gpr>` and Win64 `movaps/movups [rsp+disp], xmm6..15`, and exit blocks before `ret` for matching restores. Exclude those indices from spill counts while tracking `nv_gpr_used` and `nv_xmm_used` (Win64: `xmm6..15`, max 10).
- **Backward Liveness (`u64` bitmask):** Bits `0..16` GPR (`full_register()`, excluding `RSP` and frame-pointer `RBP`), `16..48` vector (`xmm/ymm/zmm` 0..32), `48..56` opmasks (`k0..k7`). Treat `ZeroIdiom` (and `xor reg, reg` GPR zeroing) as **DEF-only**. Model `Call` as clobbering ABI caller-saved volatile registers. Compute fixed-point `live_out[B] = union(live_in[S])`, `live_in[B] = use[B] | (live_out[B] & !def[B])`, and walk backward per instruction to record `peak_vec`, `loop_peak_vec`, `peak_gpr`, `loop_peak_gpr`, `peak_mask`.
- **Direct vs. Folded Spills:** Outside prologue/epilogue, `RSP`/`RBP` memory operands count as `direct_spills` (`OpClass::Move`) or `folded_spills` (`FpArith`/`IntArith`/`Logic`/`CmpCvt`).

### 4.2 Pluggable Symbol Resolver Chain & `--dbghelp` Proxy (`symbols.rs`)
Resolve each `FunctionSpan` in strict priority order and tag `SymbolOrigin::{Native, Pdb, DbgHelp, Synthetic}`:
1. **`Native`:** `image.native_symbols` (COFF/ELF symtab, PE exports).
2. **`Pdb`:** Pure-Rust `pdb` crate — auto-locate via PE CodeView RSDS path (checking beside binary first) or explicit `--pdb <path>`; read `S_GPROC32`/`S_LPROC32`/`S_PUB32` via `address_map()`.
3. **`DbgHelp` (Windows only, `--dbghelp [PATH]`):**
   - Provider selection and trust follow [the v0.6 DbgHelp rules](#72-exact-inspection-symbol-diagnostics-and-analysis-correctness-g-15).
   - Default mapped mode: map target PE into current process with `LoadLibraryExW(path, 0, LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES)` (never runs `DllMain`), clear low 2 flag bits (`(hmodule as usize) & !0x3`), call `SymInitializeW(GetCurrentProcess(), sym_path, 0)` + `SymLoadModuleExW`, and query `SymFromAddrW` for unresolved spans (requiring `disp == 0` unless `--dbghelp-fuzzy`).
   - Support `--dbghelp-no-map` fallback using synthetic handle `0x1337` + `image.image_base`.
   - Wrap `HMODULE` and DbgHelp session in RAII drop guards (`SymCleanup`, `FreeLibrary`) and document every `unsafe` block with `// SAFETY:`.
   - Prefix inferred names with `~` in terminal output (`~physics::integrate_verlet_batch`).
   - On non-Windows hosts, `--dbghelp` returns a clear diagnostic error instead of panicking.
4. **`Synthetic`:** `sub_{rva:08x}`.

**Universal Demangling:** Try `rustc_demangle` -> `msvc_demangler` -> `cpp_demangle`, storing `raw_name`, `full_name`, `short_name` (stripping trailing `::h[0-9a-f]{16}` for `cargo-show-asm` parity), and `crate_or_ns` (first `::` segment or before `.` for `.NET`).

### 4.3 Per-Function & Per-Crate Views
- `--top <N>` with `--sort <insns|filtered|packed-fp|fma|unfused|spills|pressure|vex|legacy|hazards>`.
- `--pressure` appends `VecPk(Lp) | Spills(F) | NV-XMM` columns to `--top`.
- `--by-crate` aggregates `Insns | PackedFP | VEX | Legacy | Spills` by `crate_or_ns`.
- `--sym <regex>` and `--crate <prefix>` filter functions before aggregation and ranking.

---

## 5. Stage 3 Specification (`v0.4-mca-inspect`)

### 5.1 Built-in `llvm-mca` Runner (`mca.rs`)
- **Tool Discovery:** `--llvm-mca <path>` -> `ir::find_llvm_tool(sysroot, host, "llvm-mca")` -> `llvm-mca` on `PATH`. Return a clear error if missing (`AG-01`).
- **Region Selection:** Prefer innermost natural loop (`loop_depth == max`, highest SIMD/FP density, tie-break by size) with `3..=256` instructions; if loopless, emit prologue/epilogue-trimmed straight-line body (`<=256` instructions).
- **AT&T Emission & Sanitization:** Format with `iced_x86::GasFormatter`, wrapped in `# LLVM-MCA-BEGIN <id>` / `# LLVM-MCA-END`. Skip `ret`, `nop`, `int3`, `ud2`, `endbr64`, and block-boundary control-flow terminators (`jmp`, `jcc`, `call`). Rewrite RIP-relative memory operands to `0(%rip)`.
- **Dual Modes:**
  - `--top N --mca [--mcpu <cpu>]`: single batched `llvm-mca -mcpu=<cpu> -skip-unsupported-instructions=any -json` process parsing `IPC`, `BlockRThroughput`, `TotaluOps`, and top saturated resource unit into `--top` columns (`IPC | RThru | Bottleneck (<mcpu>)`).
  - `--mca-detail <SYM|#N|RVA> [--mcpu <cpu>]`: run `llvm-mca -mcpu=<cpu> -skip-unsupported-instructions=any -bottleneck-analysis -timeline` in text mode and display directly.

### 5.2 Option A `cargo-show-asm` Interoperability (`inspect.rs`)
- **`--inspect <QUERY>` (alias `--asm`):** Accepts `#N` (1-based rank in current sort), `0xRVA`, or symbol substring/regex; supports `--fma-obj` / sibling `*.fma.o`.
- **Primary Path (`Native | Pdb`):** Spawn `cargo asm --file <bin> --intel "<short_name>"` (forwarding `--mca -M -mcpu=<cpu> -M -bottleneck-analysis` if `--mca` is also passed). If `cargo-show-asm` is missing or lacks `--features disasm`, print a 1-line install hint (`cargo install cargo-show-asm --features disasm`) and fall back automatically.
- **Annotated `iced-x86` Fallback (`DbgHelp | Synthetic | RyuJit` or missing `cargo asm --file`):** Format with `iced_x86::IntelFormatter` showing VA, hex bytes, Intel mnemonic/operands, loop depth (`[L1]`), inline tags (`[UNFUSED-FMA]`, `[SPILL]`, `[FOLDED-SPILL]`, `[SSE-AVX-HAZARD]`, `[FMA3]`, `[V3]`, `[EVEX]`, `[ZERO-IDIOM]`, `[DIV/SQRT]`, `[GPR<->VEC]`), and resolved `.rdata` string/FP constant comments.
- **`--print-asm-cmds`:** Print copy-pasteable `cargo asm --file` (for Native/PDB) or `cargo fma audit ... --inspect` (for stripped) commands beneath `--top N`, plus optional `--fast-mode-hint --cpu <cpu>` for `cargo fma fast --rust` inspection.

---

## 6. Stage 4 Specification (`v0.5-diff-ci-gates`)

### 6.1 3-Tier Stripped-Safe Cross-Binary Diff (`diff.rs`)
Compute `MatchFingerprint { rdata_string_hashes, iat_calls, fp_const_hashes, bb_count, loop_count, call_count, insn_count }` per function during analysis:
1. **Tier 1 (`[T1:name]`):** `Native | Pdb` functions matched by `short_name` -> `full_name` -> closest `insn_count`.
2. **Tier 2 (`[T2:anchor]`):** Inverted index on `rdata_string_hashes ∪ iat_calls`; greedy matching by `0.5 * string_jaccard + 0.3 * iat_jaccard + 0.2 * dbghelp_name_eq >= 0.5` with `bb_count` ratio in `0.5..=2.0`.
3. **Tier 3 (`[T3:cfg+const]`):** Pure math kernels matched by `fp_const_hashes` Jaccard + `(bb_count, loop_count, call_count)` shape similarity `>= 0.7`. Report remaining functions as unmatched baseline/candidate.

Render binary-wide deltas (`Δinsns`, `.text Δ%`, ISA gen shifts, `ΔFMA3`, `Δunfused`, `Δspills`, `Δhazards`, `Δpacked_fp`) and per-function `--top N` delta table (`Function | Match | ΔInsns | ΔFMA | ΔUnfus | ΔSpill | ΔVecPk | ΔIPC`) with `--sort fma-delta|unfused-delta|packed-fp-delta|spill-delta|insn-delta|pressure-delta`.

### 6.2 Structured JSON Export & CI Threshold Gates
- `--json`: Serialize `AuditReport` / `DiffReport` (binary metadata, decode_ms, total/filtered counts, 4D tensor, ISA gens, FMA3, unfused adjacent/windowed, hazards, `top_functions` with pressure & MCA, diff pairs) to stdout.
- `--fail-on-unfused <MAX>` and `--fail-on-hazards <MAX>`: Return non-zero exit code with clear stderr summary when windowed unfused FMA or SSE↔AVX hazards exceed `MAX`.

---

## 7. Stage 5 Specification — `v0.6-cli-usability-parity`

[Issue #56](https://github.com/ondrejmalik/cargo-fma/issues/56) defines this stage. Issues #57–#63 carry the implementation and verification scope. [The HTML prototype](../prototype.html) illustrates audit views, function and MCA drill-down, completion, presets, and paging. The production interface is the existing one-shot CLI plus an opt-in line-oriented terminal session. Full-screen TUI, web server, and GUI frontend are out of scope.

### 7.1 Semantic terminal rendering (`G-14`)

- Apply standard ANSI SGR colors to human-readable audit output. Keep headings, textual tags, counts, signed deltas, symbol provenance (including `~`), and warning labels meaningful in plain text. Reset styling at each span boundary where needed to prevent bleed. Use terminal display columns for width-aware tables and annotated views. Trim, wrap, or reflow readable text as needed while preserving exact RVA selectors and copyable commands. Measure visible text without counting styling bytes.
- Evaluate color policy in this order.
  1. `--json` always emits plain JSON on stdout, regardless of terminal state, environment, or color flag. Keep diagnostics on stderr and preserve the JSON schema and CI gate behavior.
  2. Explicit `--color=always` enables color and `--color=never` disables it for text. These modes override TTY and environment checks.
  3. `--color=auto` is the default. Enable color only for a TTY output stream with `TERM` other than `dumb` and with `NO_COLOR` unset or empty. Redirects and pipes are plain in auto mode.
- Escape untrusted symbol text and other input-derived display text before layout and styling, including control characters that could change terminal state or introduce fake rows. Apply the same boundary to external tool output. Keep original values available to symbol resolution and argument handling. Emit terminal controls only from the renderer or the active session.

### 7.2 Exact inspection, symbol diagnostics, and analysis correctness (`G-15`)

- Bind each inspection, MCA detail, and replay action to its audited input and the displayed function's exact start RVA. Carry any options needed to reproduce the selection, including symbol and MCA options where applicable. Diff actions identify the binary side as well as the RVA. Store the target with the row when it is produced. Generated `cargo fma audit` commands use `0xRVA` and shell-appropriate quoting. Never reconstruct a selection from rank, a truncated label, or a name lookup in a new sort or filter. Explicit CLI `#N` queries retain their current meaning within the caller's filtered and sorted list.
- Preserve the selected function through `cargo-show-asm` interoperability, artifact selection, and annotated `iced-x86` fallback. Use the bridge only when the selected function can be identified unambiguously in its artifact. If exact identity cannot be established or the bridge is unavailable, explain the fallback and disassemble the audited function span. Keep exact-RVA replay available for Native, PDB, DbgHelp, Synthetic, and RyuJIT symbols.
- `--dbghelp` is an explicit opt-in to loading a trusted symbol provider; ordinary audits never load it. Bare `--dbghelp` selects the first existing `dbghelp.dll` in CWD, target binary directory, cargo-fma executable directory, PATH, then System32; an explicit path selects that exact provider. Canonicalize the selected path, report it and the lookup coverage, and reject the target itself (including file aliases). Users must trust the opted-in provider and its dependencies; tests never load an unverified third-party DLL. Report the selected provider, mapped or no-map mode, and resolution or failure in diagnostics. Preserve resolver priority, exact displacement by default, explicit fuzzy opt-in, and inferred `DbgHelp` provenance. Keep Windows target mapping static and DbgHelp FFI inside `symbols.rs` under the existing safety and RAII rules.
- Keep report counters, JSON, CI thresholds, pressure/spill metrics, and annotated inspection consistent with the analyzer for the same scope. Use exact decoded instruction and CFG information for FMA3, unfused pairs, spills, and SSE↔AVX hazards. Preserve existing count distinctions and filter denominators.

### 7.3 MCA and opt-in interactive navigation (`G-16`)

- Pair the MCA summary and detail with the exact selected function, analyzed region, and CPU. Identify the actual region in detail output. Use real `llvm-mca` results and surface tool discovery, execution, or parse failures. Preserve batched summary execution and keep missing or unsupported results distinguishable in plain text.
- Enter interactive mode only on explicit request. Use the existing audit parser and analysis paths for a line-oriented audit prompt with completion, composable filter and view presets, and paging for long reports. Provide shell completion scripts or generation for the one-shot audit CLI (at least PowerShell and Bash), using the actual supported options and values; document installation and invocation. Keep one-shot invocations usable with pipes, redirects, and JSON. Require interactive input and output for session controls, and restore terminal state on exit, interruption, or error.
- In a supported active terminal session, rank and function-name text in ranked rows, function-name text in diff rows, and MCA metrics must be actual mouse targets on the visible report text. A click dispatches the corresponding inspection or MCA detail inside the current session using the stored input and exact RVA. This must work after layout and paging changes, with hit testing limited to the currently visible text. OSC 8 links, shell execution, and external URL handlers are excluded as activation mechanisms.
- Provide keyboard selection and activation for the same actions, including in interactive terminals without mouse input. Expose copyable exact-RVA commands for replay from a regular shell, including through `--print-asm-cmds` in one-shot reports. Use the same exact targets for mouse, keyboard, and copied commands.

### 7.4 End-to-end verification and README (`G-17`)

- Cover TTY and redirected output, color precedence (including empty and nonempty `NO_COLOR`), JSON and gate compatibility, narrow terminal widths, and control characters in untrusted text. Verify that clicks on rendered text in a supported terminal session activate the expected RVA and that keyboard and copied-command paths select that same function. Exercise paging, in-session completion, one-shot shell completion in PowerShell and Bash (including flags, values and path candidates), presets, duplicate names, and changes in filter or sort order that move a function's rank.
- Exercise real native x86-64 PE input with static fixtures, including stripped or symbol-poor inspection and a Windows DbgHelp path that uses a trusted provider when available. Build or generate fixtures as needed and audit their files without executing them. Keep existing ELF, COFF, RyuJIT, diff, and build-mode coverage and keep existing verification gates intact.
- Run `python scripts/ci.py all` on Windows and Linux. Preserve existing decode and analysis performance requirements. Keep terminal formatting and action bookkeeping out of decode hot paths and avoid extra decoding or analysis just to render or navigate a report. Check performance under the existing controlled `B A A B` gate.
- Document `--color` precedence, supported terminal environments and ways to opt in and exit, click and keyboard controls, exact-RVA replay, prompt and shell completion setup, presets, paging, trusted DbgHelp selection, and optional `cargo-show-asm` and `llvm-mca` requirements and diagnostics in `README.md`.

---

## 8. Verification & Safety Gates

1. **`python scripts/ci.py all`** must pass 100% locally and in CI:
   - `hygiene`: no truncation markers, no tracked binaries, `HANDOFF.md <= 200` lines, governance unit tests green.
   - `layers`: `scripts/layers.json` verified via `cargo metadata --locked` + negative control.
   - `lint`: `cargo fmt --all -- --check` and zero workspace `cargo clippy --all-targets --locked` warnings.
   - `test`: all unit & integration tests green.
   - `headless`: isolated E2E verification (`scripts/headless_e2e.py`) testing `cargo fma fast`, `nuclear`, and `audit`.
   - `ratchet`: zero `unsafe` outside `src/audit/symbols.rs`, zero undocumented `unsafe` (every `unsafe` must have `// SAFETY:`), and zero non-test `#[allow(...)]` regressions.
   - `bench`: `scripts/bench_baab.py --self-test` green.
2. **Performance target:** Pure-Rust `iced-x86` decoding + 4D tensor analysis must complete in `<100 ms` on a ~553k-instruction binary in release mode.
