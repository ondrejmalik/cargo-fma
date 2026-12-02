Konverzace s Gemini
what would be a good way to extend the audit to get even better picture on how to binary is structured in terms of "instruction generations". I imagine for example it would be good to make it so it prints the stats for say only arithmetic or fp only so I get better picture for the ratios of real uses of vector not just memory zeroing like in this example:



=== cargo-fma audit: transforms.obj (0.1s) ===

Total instructions : 2459

Scalar FP (ss/sd) : 1384 (56.283%) [fp=758, mem=626 | leg=0, vex=1384, evex=0]

128-bit (xmm) : 412 (16.755%) [fp=2, int=0, mem=410 | leg=0, vex=412, evex=0]

256-bit (ymm) : 61 (2.481%) [fp=0 (0.0000%), int=0, mem=61 | vex=61, evex=0]

512-bit (zmm) : 0 (0.000%) [fp=0 (0.0000%), int=0, mem=0 | evex=0]

Opmask (k0-k7) : 0 (0.000%)

Encoding summary : legacy_sse=0 (0.0000%), vex=1857 (75.519%), evex=0 (0.0000%)

FMA3 TOTAL : 0 (0.0000%) [scalar=0, 128b=0, 256b=0, 512b=0]

Packed:Scalar FMA : 0:0

Adjacent unfused : scalar=174, 128b=0, 256b=0, 512b=0

vzeroupper : 9 | vhadd/vhsub: 0



on the other hand this is more optimized native binary where there actually are vector adds multiplies and such:

✦ ❯ cargo fma audit zen2top.exe

=== cargo-fma audit: zen2top.exe (1.2s) ===

Total instructions : 553000

Scalar FP (ss/sd) : 2443 (0.442%) [fp_arith=1038, mov=1405 | reg=761, mem=1682 | leg=2443, vex=0, evex=0]

128-bit (xmm) : 38733 (7.004%) [packed_fp=218 (0.0394%), int=1299, logic=1299, mov=35917 | reg=4769, mem=33964 | leg=38573, vex=160, evex=0]

256-bit (ymm) : 123 (0.022%) [packed_fp=0 (0.0000%), int=45, logic=24, mov=54 | reg=102, mem=21 | vex=123, evex=0]

512-bit (zmm) : 0 (0.000%) [packed_fp=0 (0.0000%), int=0, logic=0, mov=0 | reg=0, mem=0 | evex=0]

Opmask (k0-k7) : 0 (0.000%)

Encoding summary : legacy_sse=41016 (7.4170%), vex=283 (0.051%), evex=0 (0.0000%)

SIMD operands : reg_only=5632 (1.018%), mem_op=35667 (6.450%)

FMA3 TOTAL : 0 (0.0000%) [scalar=0, 128b=0, 256b=0, 512b=0]

Packed:Scalar FMA : 0:0

Adjacent unfused : scalar=1, 128b=0, 256b=0, 512b=0 (reg-dep mul->add/sub)

vzeroupper : 2 | vhadd/vhsub: 0

it would be good if it could show that with flag like --fp --int --mem --reg or filter by leg vex evex and such what would be the best way to implement these filters so that it works well with different combinations and gives me the best picture into how the binary is structured performance wise without having to run it.



while you are at it brainstorm more features for this

1. Composable Filtering Architecture (Joint Contingency Table + Axis Bitmasks)
Right now WidthStats stores 1D marginal counters (fp, int, reg_only, mem_op, legacy, vex, evex), which discards the correlations between dimensions as soon as an instruction is counted. Because of that, you cannot slice the stats arbitrarily (e.g., "VEX + FP arithmetic + register-only") without re-disassembling or multiplying counter structs.
audit.rs

The cleanest fix is to replace the flat fields in WidthStats with a small dense 4D array indexed by (SimdWidth, OpClass, MemMode, Encoding):

Rust
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SimdWidth { Scalar = 0, W128 = 1, W256 = 2, W512 = 3, Mask = 4 }

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpClass {
    FpArith = 0,   // add/sub/mul/fma/div/sqrt/min/max/rcp
    IntArith = 1,  // padd/pmul/pabs/aes/sha/gfni
    Logic = 2,     // genuine bitwise masks (vandps, vpternlogd, etc.)
    ZeroIdiom = 3, // xorps/pxor where src1 == src2 (register zeroing)
    Shuffle = 4,   // shuf/perm/unpck/blend/broadcast/insert/extract
    Move = 5,      // mov*/pmov*/lddqu/gather/scatter
    CmpCvt = 6,    // comi*/cmp*/cvt* (optional, currently falls into Fp)
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MemMode { RegOnly = 0, MemLoad = 1, MemStore = 2 } // or RegOnly / MemOp

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Encoding { Legacy = 0, Vex = 1, Evex = 2 }
The entire table [5][7][3][3] is only 315 * 8 = 2,520 bytes—it lives permanently in L1d cache, records in
O
(
1
)
O(1) with zero branching, and lets you query any slice after ingestion:

Rust
struct FilterSpec {
    widths: u8,    // bitmask over SimdWidth (0 = all)
    ops: u16,      // bitmask over OpClass (0 = all)
    mem: u8,       // bitmask over MemMode (0 = all)
    encodings: u8, // bitmask over Encoding (0 = all)
}
Filter combination semantics:

OR within an axis, AND across axes. An empty axis defaults to wildcard (all bits set).

--fp --int → (FpArith | IntArith) & AnyWidth & AnyMem & AnyEnc

--fp --vex --reg → FpArith & Vex & RegOnly & AnyWidth

--packed --arith --no-zero → (W128 | W256 | W512) & (FpArith | IntArith)

Presets as bitmask sugar: --arith (--fp --int), --compute (--fp --int --logic), --packed (--128 --256 --512), --no-mov, --no-zero.

Dual denominators in output: Right now every percentage divides by self.total (all instructions in the binary), so in zen2top.exe packed FP shows 0.0394% and buries the actual vectorization ratio. When a filter is active (or as a dedicated summary line by default), print both % of filtered and % of binary:
audit.rs

Example (--fp): Scalar: 1038 (82.6% of fp | 0.188% of all) vs 128-bit: 218 (17.4% of fp | 0.039% of all).

Separating ZeroIdiom and Shuffle from Logic/Move: Currently vxorps xmm0, xmm0, xmm0 lands in OpClass::Logic, and vshufps/vpermps/vblendps land in OpClass::Move alongside stack spills and memcpy moves. Splitting out ZeroIdiom (when xorps/xorpd/pxor has src1 == src2) and Shuffle immediately separates compiler zero-init boilerplate, memory movement, and lane-reordering overhead.
audit.rs

2. Extending "Instruction Generations" (x86-64 Feature Levels + Scalar ISA)
Right now audit.rs only tracks Legacy / VEX / EVEX on SIMD registers and explicitly discards non-SIMD VEX instructions like shlx. That misses half the generational story of a binary.
audit.rs

You can track an ISA Generation Histogram across the entire binary (including scalar GPR code):

Generation / Bucket	Key Instructions Captured	What It Tells You
x86-64-v1	Baseline GPR, SSE, SSE2	Lowest-common-denominator code, CRT / unoptimized std
x86-64-v2	SSE3, SSSE3 (pshufb), SSE4.1 (pblend*, round*, pmulld), SSE4.2 (crc32), popcnt	Modern baseline without AVX (e.g., default Rust/C++ builds on older targets)
x86-64-v3	AVX, AVX2, FMA3, F16C, BMI1 (andn, tzcnt, blsi), BMI2 (shlx, mulx, rorx, pext), lzcnt, movbe	Confirms whether -C target-cpu=x86-64-v3 / native actually took effect across both scalar and vector codegen
x86-64-v4	AVX-512F, BW, CD, DQ, VL (EVEX + k0-k7)	512-bit and EVEX-128/256 adoption (like embedded broadcast {1toN} and zero-masking {k1}{z})
Extensions	AES-NI / VAES, PCLMULQDQ, SHA, GFNI, AVX-VNNI, AVX-512 FP16/BF16	Crypto/hashing/ML runtime-dispatched pockets
Printing an "Effective Minimum ISA" (the highest level actually present, alongside a warning if 99% is v1 and 0.05% is v3—the exact signature of runtime CPU dispatch like memchr/blake3/hashbrown inside a baseline binary, as seen in your zen2top.exe output) gives you an instant structural fingerprint.

3. Brainstorm: High-Signal Static Audit Features
A. Replace llvm-objdump Parsing with object + iced-x86
Right now audit.rs spawns llvm-objdump and parses Intel assembly strings with heuristics, taking ~1.2s for 553k instructions. Decoding .text directly in Rust with the object (PE/ELF/COFF) and iced-x86 crates gives you:
audit.rs

~15–30x faster audits (553k instructions decode in ~30–60 ms in pure Rust, and zero dependency on rustup component add llvm-tools for audit).

Exact CpuidFeature arrays on every instruction—no hand-maintained prefix tables for SSE4.1 vs AVX2 vs BMI2 vs AVX-512VL.

Exact operand & register metadata: memory base register (instant stack spill detection), explicit read/write register sets, embedded broadcast ({1to4}/{1to8}), and zero-idiom checks without string splitting.

B. Per-Function & Per-Crate Attribution (--top N, --by-crate, --symbol <regex>)
llvm-objdump already emits symbol headers (<symbol>:) that audit.rs currently skips. Accumulating a lightweight AuditStats per symbol (with rustc-demangle) unlocks:
audit.rs

--top 15 --sort packed-fp (or unfused, vex, spills, legacy): Immediately answers "which functions actually contain the 283 VEX instructions or 174 unfused FMAs?"

--by-crate: Groups demangled paths by root crate (my_crate::*, std::*, glam::*, memchr::*) so you can see whether legacy SSE is coming from your own code or statically linked std/CRT.

--filter-sym <pattern>: Audit only your own crate's functions instead of diluting ratios with 400k instructions of std::fmt and panic machinery.

C. Static Microarchitecture Hazard & Bottleneck Detectors
SSE / AVX-256 Transition Hazards: Flag any function that executes both 256-bit VEX instructions and Legacy SSE instructions without an intervening vzeroupper (and track intra-function transitions). This catches the exact dirty-upper-YMM penalty that happens when AVX code calls into legacy SSE library code.

Windowed Unfused FMA Detection: Currently prev_mul only checks the immediately adjacent instruction (audit.rs resets prev_mul = None on any intervening instruction). LLVM's MachineScheduler routinely interleaves a load or a second unrolled vmulps between vmulps and vaddps. Tracking a small register-liveness map (HashMap<Reg, MulInfo> or [Option<MulInfo>; 32] indexed by reg number) over a 6–8 instruction basic-block window—cleared on branches, calls, or overwrites—catches real unfused FMA chains in unrolled loops without false positives.
audit.rs

Vector Register Spill / Reload Counter: Separate memory operands using rsp/rbp (stack spills/reloads) from heap/data pointers (rax, rdi, rip, etc.). This tells you immediately when aggressive vectorization or nuclear fast-math triggers XMM/YMM spilling.

Expensive & Non-Pipelined Op Breakdown: Dedicated counters for div*/sqrt* (throughput killers), gather/scatter (microcoded on Zen 2 and older Intel), horizontal ops (hadd/hsub/dpps), and GPR↔XMM domain crossings (vmovd, vmovq, vpinsr*, vpextr*), plus FP↔Int SIMD domain crossings (e.g., vpxor/vpand feeding vaddps).

Precision Mix (f16 / f32 / f64): Splitting ss/ps vs sd/pd vs sh/ph under --fp shows whether scalar FP is accidental f64 promotion or intentional single-precision math.

True Vectorization Ratio / Lane Utilization: Report an effective Packed:Scalar Compute Ratio (packed_fp_arith : scalar_fp_arith, and lane-weighted equivalent like 4*w128_ps + 8*w256_ps vs scalar) alongside the existing Packed:Scalar FMA ratio.
audit.rs

D. Workflow & Comparison Features
Diff Mode (cargo fma audit --diff baseline.exe nuclear.exe): Side-by-side table showing exact deltas (+1,420 FMA3, -1,390 unfused, +4.1% .text size, scalar→packed shifts) plus top changed symbols—ideal for validating fast vs contract vs nuclear builds.

Matrix View (--matrix width,enc or --matrix op,width): Since you have the 4D contingency table, printing a compact 2D cross-tab directly in the terminal makes structural patterns jump off the screen:

Plaintext
Width \ Op     |  fp_arith  int_arith  logic  zero  shuffle   move
---------------+--------------------------------------------------
Scalar (ss/sd) |      1038          0      0     0        0   1405
128-bit (xmm)  |       218       1299    410   889     1240  34677
256-bit (ymm)  |         0         45     12    12       30     24
JSON Output (--json) & CI Threshold Gates: Export the full tensor + per-symbol top-N to JSON for plotting/tracking over time, and support exit-code gates like --fail-on-unfused 0 or --fail-on-sse-avx-hazard.

Which part do you want to tackle first—keeping the current llvm-objdump pipeline and adding the 4D tensor + CLI filters right into audit.rs, or prototyping the iced-x86 + object decoder rewrite?

I do like the per funcion things and everything else you mentioned but I worry this wont work all that well on non rust precompiled binaries for example the first example without vectorization was dotnet RyuJit disassembly of jitted functions. Would it be also possible to make all those for non rust no pdb as well? I understand that I might not have all the symbols so the function names will be incorect but I already have DbgHelp proxy that tires to guess the name of the function from body so would it be possible to use that and get all the diffs per function. for now take it as if I wanted everything you just said with the iced-x86 + if possible all that for non rust binaries

The cleanest way to make per-function auditing, filtering, and diffing work identically across Rust, C/C++, stripped third-party binaries, and .NET RyuJIT outputs is to decouple function boundary discovery from function naming, and feed every binary format into a single iced-x86 analysis core.

1. Architecture: Four Decoupled Stages
Instead of tying boundaries to symbol headers from llvm-objdump, split src/audit/ into four stages:
audit.rs

Plaintext
  [1. Loader]          [2. Boundaries]         [3. Naming Chain]         [4. iced-x86 Core]
PE / ELF / COFF  ──▶  .pdata / .eh_frame  ──▶  PDB / SymTab / Exports ──▶  4D Tensor + ISA Gen
R2R / NativeAOT       COFF sections            --dbghelp <proxy.dll>       Windowed FMA & Hazards
RyuJIT .asm dump      call-target + pad scan   sub_<rva> fallback          Per-Fn Stats + Diff
Stage 1 & 2: Reliable Function Boundaries Without a PDB
Even when a binary is completely stripped, x86-64 ABIs leave exact function ranges behind:

PE (.exe, .dll, NativeAOT, ReadyToRun): Parse the IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata) directory. Every non-leaf x64 function is ABI-required to have a RUNTIME_FUNCTION { begin_rva, end_rva, unwind_info_rva } record, giving exact [start, end) spans with zero PDB needed.

ELF (stripped Linux binaries): Parse .eh_frame FDEs (Frame Description Entries) for exact [start, end) function ranges.

COFF .obj (MSVC, Rust, Crossgen2 / RyuJIT object dumps like transforms.obj): Parse section/symbol tables; COMDAT sections and COFF function symbols give exact per-function spans.

Leaf functions & gaps: After collecting .pdata/.eh_frame spans, any non-padding executable bytes sitting in gaps are split at direct call rel32 targets harvested during decoding and at int3/nop alignment runs.

.NET RyuJIT text dumps (optional adapter): If a file starts with ; Assembly listing for method ... (DOTNET_JitDisasm / Disasmo) rather than PE/ELF/COFF magic bytes, parse the method header and hex encoding bytes (or fall back to mnemonic parsing) so JIT dumps hit the exact same reporting and diff pipeline.

Stage 3: Pluggable Symbol Resolver Chain + dbghelp.dll Proxy Integration
Run resolvers in strict priority order and tag each function with a SymbolOrigin (Native, Pdb, DbgHelp, Synthetic) so reports can distinguish authoritative names from inferred ones (e.g., prefixing inferred names with ~):

Embedded / Native symbols: COFF symbol table, ELF .symtab/.dynsym, PE export table.

External PDB (pure Rust): If a matching .pdb exists next to the binary (or via --pdb), read it directly with the pdb crate (0.8.0) without even touching Windows APIs.

Custom dbghelp.dll proxy (--dbghelp <path>): Dynamically load your proxy via libloading and query every still-unnamed function's begin_rva:

Rust
// Offline DbgHelp flow against a custom proxy DLL
let fake_proc: usize = 0x1337; // arbitrary non-zero synthetic handle
SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS);
SymInitializeW(fake_proc, sym_path_or_null, 0 /* fInvadeProcess = FALSE */);
SymLoadModuleExW(fake_proc, 0, wide_bin_path, null(), base_addr, image_size, null(), 0);
// For each FunctionSpan without a native/PDB name:
SymFromAddrW(fake_proc, base_addr + span.rva as u64, &mut disp, &mut sym_info);
Important proxy gotcha: If your dbghelp.dll proxy infers names by reading .rdata strings or function bytes directly from the target process's virtual address space (rather than opening the file on disk from ImageName), passing a synthetic handle + unmapped base_addr won't let it read memory. In that case, map the binary into the auditor's own address space with LoadLibraryExW(path, 0, LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES) (no DllMain executed, sections laid out at true RVA offsets), pass GetCurrentProcess() as the handle and the mapped HMODULE (masked & !0x3) as base_addr to SymLoadModuleExW. That gives your proxy both the file path and live RVA-aligned .text/.rdata bytes.

Universal Demangling: Use demangler (0.2.0)—or combine rustc-demangle + msvc-demangler (0.11.0) + cpp_demangle—so Rust, MSVC C++, Itanium C++, and Go symbols all normalize cleanly for --by-crate / --by-namespace grouping.

2. The iced-x86 Core Engine (1.22.0)
Using iced-x86 = { version = "1.22.0", default-features = false, features = ["std", "decoder", "instr_info", "op_code_info"] } removes the llvm-objdump dependency from audit and gives exact hardware metadata on every decoded instruction.

Exact Classification Without String Heuristics
Encoding & Width: Directly from instr.encoding() (Legacy, VEX, EVEX, XOP, D3NOW) and operand register sizes (Register::is_xmm(), is_ymm(), is_zmm(), is_k()), with scalar FP (ss/sd/sh) distinguished via instr.op_code().op_code_string() or Code matching.

True ZeroIdiom & Shuffle separation:

ZeroIdiom: Mnemonic::Xorps | Xorpd | Pxor | Vxorps | Vxorpd | Vpxor | Vpxord | Vpxorq where instr.op1_register() == instr.op2_register() (VEX/EVEX) or op0 == op1 (Legacy).

MemMode: Split RegOnly, MemLoad, MemStore, and stack spill (instr.memory_base() == Register::RSP || RBP) using InstructionInfoFactory::info(&instr) (used_memory() access flags + used_registers()).

ISA Generation Histogram (including scalar GPR): Every instruction carries instr.cpuid_features() -> &[CpuidFeature]. Map the max feature of each instruction into:

x86-64-v1 (Baseline, SSE, SSE2)

x86-64-v2 (SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B)

x86-64-v3 (AVX, AVX2, FMA, F16C, BMI1, BMI2, LZCNT, MOVBE)

x86-64-v4 (AVX512F, BW, CD, DQ, VL)

Crypto/AI/Misc (AES/VAES, PCLMULQDQ, SHA, GFNI, AVX-VNNI, AVX512_FP16/BF16)

Windowed Unfused FMA & Hazard Tracking (Per-Function):

Maintain [Option<MulDef>; 32] indexed by XMM/YMM/ZMM register number (0..32).

Record MulDef { instr_idx, width, precision } on mul*/vmul*.

Clear the slot whenever that register is overwritten; clear the entire table on FlowControl transitions (ConditionalBranch, UnconditionalBranch, Call, IndirectCall, Return).

On add*/sub*, if any read source register holds a live MulDef of matching width and precision within <= 8 instructions, increment unfused (and optionally separate adjacent vs windowed).

Track AVX-256 ↔ Legacy SSE transitions inside each function: set ymm_dirty = true on any 256-bit VEX/EVEX op, reset on Vzeroupper/Vzeroall, and increment sse_avx_hazards if a Legacy SSE instruction executes while ymm_dirty is true (or if the function returns with ymm_dirty set and no vzeroupper before ret).

3. Composable CLI Filters & Views
Store counts in the 4D contingency array counts: [[[[u64; 3]; 4]; 7]; 5] ([SimdWidth][OpClass][MemMode][Encoding]) per function and roll up into a binary-wide aggregate.

CLI Flag Group	Flags	Behavior
Width	--scalar, --128, --256, --512, --packed	OR within group; omit = all
OpClass	--fp, --int, --logic, --zero, --shuffle, --mov, --cvt, --arith (fp|int), --no-mov, --no-zero	Filters compute vs boilerplate
Memory	--reg, --mem, --load, --store, --spill	Isolates register compute vs stack spills
Encoding / ISA	--leg, --vex, --evex, --isa v1|v2|v3|v4	Slices by instruction generation
Scope	--sym <regex>, --crate <prefix>, --top <N>, --sort <metric>	Focuses on specific functions/modules
Output	--matrix <axis1>,<axis2>, --json, --diff <bin_a> <bin_b>	Cross-tab, machine export, A/B delta
Symbols	--pdb <path>, --dbghelp <dll_path>, --demangle	Non-Rust / stripped binary naming
Whenever any filter flag is set, every row displays both % of filtered and % of total, plus a True Vector Ratio line (e.g., Packed:Scalar FP Arith = 218:1038 (0.21:1) and lane-weighted equivalent).

4. Per-Function Diffs on Stripped / Non-Rust Binaries
Diffing two builds (cargo fma audit --diff baseline.exe optimized.exe) is trivial when both have matching PDBs, and breaks down when binaries are stripped or your dbghelp proxy's inferred names shift slightly between builds. Solve this with a 3-tier function matcher:

Tier 1 — Exact Name Match: Pair functions with identical normalized names from Native/PDB/Export symbols (disambiguated by instruction count if overloaded).

Tier 2 — Anchor Fingerprint Match (Stripped / Inferred Names): For every unmatched function, compute a small invariant signature during decoding:

Set of referenced .rdata string hashes (resolved via RIP-relative instr.ip_relative_memory_address() in iced-x86—strings almost never change across compiler flags or FMA contraction).

Set of imported DLL API targets called by the function (IAT thunk names like memcpy, VirtualAlloc, sinf).

Inferred DbgHelp name (weighted strongly if unique, weakly if generic).
Pair remaining functions by Jaccard similarity on (rdata_strings ∪ iat_calls) gated by similar basic-block/call counts.

Tier 3 — Structural CFG Shape Match: For pure math kernels with no strings and no imports (e.g., transforms.obj or SIMD inner loops), hash (basic_block_count, loop_backedge_count, fp_constant_literals_in_rdata, call_count)—floating-point constants loaded via [rip + disp] (like 0.5f, pi, sign-bit masks 0x80000000) are remarkably stable fingerprints even when vmulps + vaddps turns into vfmadd213ps and code size shrinks by 20%.

The diff report then shows:

Binary-wide delta: Total instructions, .text bytes, ISA generation shifts (v1 → v3), filtered compute deltas, FMA3 gained, unfused eliminated, stack spills delta, and AVX↔SSE hazards delta.

Top changed functions (--top N --sort fma-delta or unfused-delta / spill-delta): Matched pairs showing name [match_tier] | Δinsns | Δfma | Δunfused | Δpacked_fp | Δspills.

Suggested Implementation Order
If you want to build this incrementally inside cargo-fma without breaking existing tests:
audit.rs

Phase 1 (iced-x86 + object + 4D Tensor + CLI Filters + ISA Gen): Replace the llvm-objdump pipe for PE/ELF/COFF binaries, add .pdata/.eh_frame function splitting, the 4D tensor, windowed FMA, spill/hazard counters, --matrix, and all filter flags.

Phase 2 (Symbol Chain + --dbghelp Proxy + --top / --by-crate): Wire in pdb, universal demangling, and dynamic dbghelp.dll loading (supporting mapped image reads for your heuristic proxy).

Phase 3 (--diff + 3-Tier Stripped Matcher + --json): Add cross-binary matching (name → .rdata/IAT fingerprint → FP-constant/CFG shape) and delta reporting.

Does your dbghelp.dll proxy read the target binary's .rdata/.text from disk via ImageName in SymLoadModuleExW, or from in-process memory at BaseOfDll—so we can design the loader integration cleanly from the start?

can you make it show register pressure aswell as showing llvm-mca for some of the functions? can you make it so it works well with cargo-asm?

All three fit cleanly on top of the iced-x86 per-function decoder, and both register pressure and llvm-mca work identically on stripped third-party binaries and RyuJIT dumps—no PDB or Rust source required.

1. Static Register Pressure (Post-RA Liveness + Spill Profile)
Because compiled machine code is already register-allocated, live register counts are capped by the ISA (16 GPR, 16 XMM/YMM, or 32 ZMM). To get a genuinely diagnostic pressure signal without compiler IR, compute a 4-part per-function profile directly from iced-x86's InstructionInfoFactory:

Intra-Function CFG & Backward Liveness (peak_gpr, peak_vec, peak_mask)

Split each function's decoded Vec<Instruction> into basic blocks at direct branch targets (near_branch_target()) and after FlowControl terminators.

For every instruction, build bitmasks use_mask and def_mask over canonical physical register IDs (0..16 for GPRs collapsing al/ax/eax/rax, 0..32 for xmm/ymm/zmm, 0..8 for k0..k7). Treat zeroing idioms (xor eax, eax, vpxor ymm0, ymm0, ymm0) as DEF-only so they don't create false live ranges.

Run a standard fixed-point backward pass (
live_in
=
use
∪
(
live_out
∖
def
)
live_in=use∪(live_out∖def)) over u64 bitmasks—for a 1,000-instruction function this converges in microseconds.

Track both function-wide peak and innermost-loop peak (basic blocks inside a natural backedge target <= pc), since cold setup/panic blocks often mask or skew loop pressure.

Spill & Reload Accounting (Direct + Folded)

Count stack-frame memory operands (memory_base() == RSP || RBP) outside prologue/epilogue callee-save runs.

Separate pure stack moves (vmovaps [rsp+0x20], ymm0) from folded reloads (vfmadd213ps ymm0, ymm1, [rsp+0x20]). LLVM aggressively folds spills straight into arithmetic memory operands—tracking both catches pressure that pure move counters miss.

ABI Callee-Saved Footprint

Track how many callee-saved registers the function had to touch (on Windows x64, touching xmm6..xmm15 forces vector prologue/epilogue stack saves; on SysV/Windows, r12..r15/rbx/rbp). Reaching into callee-saved vector regs on Windows is an immediate indicator that the allocator ran out of the 6 volatile xmm0..xmm5 slots.

Compact Display & Sort Key (--sort pressure / --sort spills)

Plaintext
Function                 | Insns | Peak Vec (Loop) | Peak GPR | Spills (Folded) | Win64 NV-XMM
-------------------------+-------+-----------------+----------+-----------------+-------------
math::transform_batch    |   142 | 15/16 (15/16)   |  9/16    | 14 (6 folded)   | 10/10 [SPILL]
math::dot4_fma           |    38 |  6/16 ( 6/16)   |  4/16    |  0 (0 folded)   |  0/10
2. Built-in llvm-mca Runner (Works on Stripped & Non-Rust Binaries)
Running llvm-mca over an entire binary is useless; running it over selected functions or auto-extracted inner loops from your --top N table turns static instruction counts into real throughput, IPC, and port-pressure numbers.

Why iced-x86 Makes This Reliable Anywhere
Auto-extract hot loops via # LLVM-MCA-BEGIN / # LLVM-MCA-END: llvm-mca simulates straight-line code without branch prediction, so feeding an entire function mixes prologue, cold error paths, and epilogue. Using the CFG from step 1, identify innermost loop bodies (contiguous blocks forming a backedge) and emit each loop wrapped in named regions (# LLVM-MCA-BEGIN fn_name::loop_0x1040 ... # LLVM-MCA-END), analyzing multiple loops/functions in a single llvm-mca process.

Emit AT&T (GAS) syntax, not Intel syntax: Use iced_x86::GasFormatter when feeding llvm-mca stdin. llvm-mca defaults to AT&T syntax, and LLVM's Intel assembly parser has known edge-case rejections on valid x86-64 forms (such as movsx rax, r10d instead of movsxd).

Sanitize control flow & RIP-relative symbols: Before writing each instruction to llvm-mca:

Drop ret, nop, int3, and unconditional/conditional jumps at block boundaries (or keep only the straight-line loop body).

Rewrite RIP-relative addresses (0x14002a310(%rip)) to 0(%rip) so llvm-mca's MCAsmParser never fails on unresolved addresses in stripped binaries.

Pass -skip-unsupported-instructions=any so rare system/CET/unmodeled ops don't abort the whole function analysis.

Dual output modes (-json vs text bottleneck view):

For --top N --mca --mcpu znver2: invoke llvm-mca -mcpu=<cpu> -skip-unsupported-instructions=any -json and parse IPC, Block RThroughput, Total uOps, and top saturated resource port directly into your per-function audit table.

For --mca-detail <sym>: invoke llvm-mca -mcpu=<cpu> -bottleneck-analysis -timeline in raw text mode, because llvm-mca's -json output currently omits bottleneck analysis.

Tool discovery: Check the rustc sysroot first (like find_llvm_tool in ir.rs), then fall back to llvm-mca on PATH or an explicit --llvm-mca <path>, since rustup's llvm-tools component typically omits llvm-mca.

Plaintext
--top 3 --mca --mcpu znver2
Function              | Loop@RVA | Insns | VecPeak | Spills | IPC  | RThru | Bottleneck Port
----------------------+----------+-------+---------+--------+------+-------+----------------
kernel::mat4_mul_vec  | 0x0142a0 |    28 | 14/16   |  4 (2) | 3.12 |  7.50 | Zn2FP0/1 (FMAC)
kernel::quat_slerp    | 0x015110 |    64 | 11/16   |  9 (3) | 1.84 | 18.00 | Zn2AGU0/1 (Mem)
3. Clean Interoperability with cargo-show-asm (cargo asm)
There is a subtle trap when combining cargo-fma with cargo-show-asm (cargo asm): running plain cargo asm my_fn invokes rustc directly—bypassing cargo-fma's Fat-LTO IR rewrite (contract / nuclear)—so you end up inspecting different assembly than what cargo fma nuclear actually linked.

You can make them work together seamlessly in three ways:

A. Disassemble the Actual cargo-fma Output via cargo asm --file
cargo-show-asm (when built with --features disasm) supports --file <PATH> to inspect an existing executable, .rlib, or .o file directly without recompiling.

--inspect <sym> (or --asm <sym>) in cargo fma audit: Spawns cargo asm --file <binary> --intel <sym> (or forwards --mca -M -mcpu=<cpu> -M -bottleneck-analysis) straight onto the audited binary—or onto the kept .fma.o Fat-LTO object when --keep-temps is enabled.

Copy-pasteable hints: In --top N output, normalize Rust names to match cargo-show-asm's default --short-name format (demangled without the ::h<16hex> hash suffix), and add a --print-asm-cmds flag that prints ready-to-run commands:

For contract/nuclear binaries: cargo asm --file target/release/app.exe --intel "crate::mod::func"

For fast mode builds (where you do want interleaved --rust source lines): cargo asm --release --target-cpu=native -C llvm-args=-fp-contract=fast --rust --intel "crate::mod::func"

B. Pipe cargo asm Output Directly Into cargo fma audit -
Allow cargo fma audit - (stdin) to auto-detect assembly text instead of PE/ELF/COFF magic bytes:

Fragment kódu
cargo asm --release --bin app --intel --simplify "my_crate::hot_fn" | cargo fma audit - --fp --pressure
To avoid maintaining two separate instruction classifiers, assemble the piped snippet into raw machine bytes in memory/temp via llvm-mc --assemble --filetype=obj (from llvm-tools or PATH)—stripping source/comment lines and .cfi_* directives first—and feed the resulting .o straight into the exact same iced-x86 decoder, 4D tensor, register-pressure pass, and llvm-mca runner. If llvm-mc isn't available, fall back to the lightweight text parser.

C. Shared JSON Schema for Scripting (--json)
Match cargo-show-asm's composable CLI philosophy (--silent, --json, --short-name/--full-name/--keep-mangled) so you can chain both tools cleanly in Nushell pipelines—e.g., querying cargo fma audit app.exe --json --top 10 --sort unfused and piping the winning symbol names straight into cargo asm --file app.exe --mca.

Recommended Module Layout Inside src/audit/
If we implement this in cargo-fma, splitting audit.rs into a small module tree keeps it maintainable and fast to test:

src/audit/mod.rs — CLI flag parser (FilterSpec, --top, --diff, --mca, --inspect, --json).

src/audit/loader.rs — PE/ELF/COFF loader (object), .pdata/.eh_frame boundary extraction, stdin/RyuJIT text adapter.

src/audit/symbols.rs — Resolver chain (Native → pdb → --dbghelp <dll> → sub_<rva>) + multi-language demangling.

src/audit/analyze.rs — iced-x86 decoder, 4D contingency tensor, ISA generation histogram, CFG + backward register-pressure pass, windowed FMA & SSE/AVX hazard tracker.

src/audit/mca.rs — Loop-body extraction, GasFormatter sanitizer, llvm-mca runner & JSON/text parser, cargo asm --file launcher.

src/audit/diff.rs — 3-tier function matcher (exact name → .rdata/IAT fingerprint → FP-constant/CFG shape) and delta formatter.

Want me to start writing the code for Phase 1 (Cargo.toml deps + loader.rs + analyze.rs with the 4D tensor, ISA generations, register pressure, and CLI filters) so you can drop it straight into your repo?

yes write a comprehensive plan for this with all the implementation details present on how it should be done I like option A for this 3. Clean Interoperability with cargo-show-asm (cargo asm)

1. Target Architecture & Module Layout
Replace the single src/audit.rs file (currently spawning llvm-objdump and parsing text lines) with a pure-Rust src/audit/ module tree driven by object + iced-x86:
audit.rs

Plaintext
src/
├── main.rs                 # Parse `cargo fma audit [FLAGS] <PATH>` and `--diff <A> <B>`
├── ir.rs                   # Existing LLVM IR rewrite pipeline (unchanged)
├── linker.rs               # Existing Fat-LTO wrapper (unchanged; retains `.fma.o` on disk)
└── audit/
    ├── mod.rs              # CLI arg parsing (`AuditConfig`, `FilterSpec`), orchestration
    ├── model.rs            # 4D contingency tensor, ISA gen histogram, FunctionReport, JSON schema
    ├── loader.rs           # PE (.pdata), ELF (.eh_frame), COFF (.obj), RyuJIT .asm, .rdata/IAT maps
    ├── symbols.rs          # Native -> PDB -> --dbghelp proxy -> sub_<rva> + universal demangling
    ├── analyze.rs          # iced-x86 decode, 4D stats, windowed FMA, hazards, CFG & reg pressure
    ├── mca.rs              # Loop extraction, GasFormatter sanitizer, batched llvm-mca runner
    ├── inspect.rs          # Option A cargo-show-asm (`--file`) bridge + iced-x86 fallback disasm
    ├── diff.rs             # 3-tier stripped-safe function matcher & A/B delta engine
    └── render.rs           # Table, matrix, dual-denominator summary, diff, and JSON formatters
Cargo.toml Dependencies
Keep dependencies minimal and feature-trimmed to preserve fast compile times:

Ini, TOML
[dependencies]
iced-x86 = { version = "1.22", default-features = false, features = ["std", "decoder", "instr_info", "op_code_info", "gas", "intel"] }
object = { version = "0.36", default-features = false, features = ["read_core", "pe", "elf", "coff", "xcoff"] }
gimli = { version = "0.31", default-features = false, features = ["read"] } # ELF .eh_frame FDEs
pdb = "0.8"                                                                # Pure-Rust PDB reader
rustc-demangle = "0.1"
msvc-demangler = "0.11"
cpp_demangle = "0.4"
regex = { version = "1", default-features = false, features = ["std", "perf"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
rayon = "1"                                                                # Parallel per-function analysis

[target.'cfg(windows)'.dependencies]
libloading = "0.8"                                                         # Dynamic --dbghelp proxy loader
windows-sys = { version = "0.59", features = ["Win32_System_LibraryLoader", "Win32_System_Threading"] }
(Note: iced-x86's op_code_info automatically enables encoder internally, while disabling nasm/masm/fast_fmt trims unused formatters.)

2. Core Data Model & Composable Filter Algebra (model.rs)
Dense 4D Contingency Tensor
Replace WidthStats's flat fields with a fixed-size 4D array ([SimdWidth][OpClass][MemMode][Encoding]):
audit.rs

Rust
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdWidth { Scalar = 0, W128 = 1, W256 = 2, W512 = 3, Mask = 4 }

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpClass {
    FpArith = 0,    // add/sub/mul/fma/div/sqrt/min/max/rcp/rsqrt/round
    IntArith = 1,   // padd/pmul/pabs/psad/pmadd/aes/sha/gfni/vnni
    Logic = 2,      // genuine bitwise ops (and/or/xor/andn/ptest/pternlog)
    ZeroIdiom = 3,  // xorps/xorpd/pxor/vxor*/vpxor* where src1 == src2
    Shuffle = 4,    // shuf/perm/unpck/blend/broadcast/insert/extract/align/pack
    Move = 5,       // mov*/pmov*/lddqu/maskmov/gather/scatter/compress/expand
    CmpCvt = 6,     // comi*/ucomi*/cmp*/pcmp*/cvt*
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemMode {
    RegOnly = 0,    // No memory operand
    MemLoad = 1,    // Non-stack memory read (or read+write)
    MemStore = 2,   // Non-stack memory write
    StackSpill = 3, // RSP/RBP-based access outside prologue/epilogue callee-saves
}

#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding { Legacy = 0, Vex = 1, Evex = 2 }

// 5 * 7 * 4 * 3 = 420 * 8 = 3,360 bytes (fits in L1d, zero-branch recording)
#[derive(Clone, Debug)]
pub struct SimdTensor(pub [[[[u64; 3]; 4]; 7]; 5]);
Bitmask Filtering Semantics
Rust
#[derive(Clone, Copy, Default, Debug)]
pub struct FilterSpec {
    pub widths: u8,    // bit (1 << w as u8); 0 means wildcard (all)
    pub ops: u16,      // bit (1 << op as u16); 0 means wildcard
    pub mem: u8,       // bit (1 << m as u8); 0 means wildcard
    pub encs: u8,      // bit (1 << e as u8); 0 means wildcard
    pub isa_gens: u8,  // bitmask over IsaGen; 0 means wildcard
    pub negate_ops: u16, // supports --no-mov, --no-zero
}
Evaluation rule: OR within an axis, AND across axes. If an axis mask is 0, treat it as all-ones; apply & !negate_ops after resolving ops.

Presets as flag sugar:

--arith
→
→ FpArith | IntArith

--compute
→
→ FpArith | IntArith | Logic

--packed
→
→ W128 | W256 | W512

--mem
→
→ MemLoad | MemStore | StackSpill

--no-mov / --no-zero
→
→ sets bits in negate_ops

Dual denominators: Whenever any filter is active, every printed row displays both % of filtered and % of total binary instructions (e.g., 218 (17.36% of filtered | 0.0394% of total)).

Whole-Binary ISA Generation Histogram
Tracked across all decoded instructions (including scalar GPR instructions like shlx, mulx, popcnt, tzcnt, crc32):

V1 (x86-64-v1): Baseline GPR, SSE, SSE2

V2 (x86-64-v2): SSE3, SSSE3, SSE4.1, SSE4.2, POPCNT, CMPXCHG16B, LAHF/SAHF

V3 (x86-64-v3): AVX, AVX2, FMA3, F16C, BMI1, BMI2, LZCNT, MOVBE, OSXSAVE

V4 (x86-64-v4): AVX-512F, BW, CD, DQ, VL

Ext: AES/VAES, PCLMULQDQ/VPCLMULQDQ, SHA, GFNI, AVX-VNNI, AVX-512 FP16/BF16, AMX

Also compute Effective Minimum ISA and a Runtime-Dispatch Heuristic Flag: if
>
95
%
>95% of instructions are V1/V2 and
<
5
%
<5% are V3/V4 (and concentrated in
<
2
%
<2% of functions), annotate the ISA line with (likely runtime CPU dispatch).

3. Stage 1 & 2 — Multi-Format Binary Loading & PDB-Free Boundaries (loader.rs)
Produce a unified LoadedImage:

Rust
pub struct LoadedImage {
    pub format: BinaryFormat,               // Pe, Elf, CoffObj, RyuJitAsm
    pub abi: CallAbi,                       // Win64 or SysV
    pub image_base: u64,
    pub image_size: u32,
    pub text_sections: Vec<ExecSection>,    // { va, rva, bytes }
    pub functions: Vec<FunctionSpan>,       // Sorted, non-overlapping [start_va, end_va)
    pub rdata_strings: HashMap<u64, u64>,   // va -> FNV-1a hash of null-terminated ASCII/UTF-16 string
    pub rdata_bytes: Vec<RoSection>,        // For reading RIP-relative FP constants (f32/f64/128b masks)
    pub iat_thunks: HashMap<u64, String>,   // va -> imported symbol name (e.g. "kernel32!VirtualAlloc")
    pub native_symbols: HashMap<u64, String>,
}
Boundary Extraction Per Format
PE (.exe, .dll, NativeAOT, ReadyToRun):

Read IMAGE_DIRECTORY_ENTRY_EXCEPTION (.pdata) via object::read::pe::PeFile64::exception_data().

Every 12-byte RUNTIME_FUNCTION { begin_address, end_address, unwind_info } yields an exact [image_base + begin, image_base + end) span.

Merge chained unwind entries (UNW_FLAG_CHAININFO in .xdata) back into their parent function so cold/hot-split chunks don't appear as separate functions.

Harvest PE Export Table + COFF symbol table (if present) into native_symbols, and PE Import Table (IAT / ILT) into iat_thunks.

ELF (Stripped & Unstripped Linux Binaries):

Parse .eh_frame using gimli::EhFrame (entries() -> FrameDescriptionEntry::initial_address() + len()). This gives exact spans even when strip --strip-all was run.

Union with .symtab / .dynsym STT_FUNC entries (covering leaf functions lacking unwind info) and PLT stub mapping into iat_thunks.

COFF .obj (Rust CGUs, .fma.o, MSVC / Crossgen2 objects):

Enumerate executable sections (.text, .text$mn, COMDAT sections) and COFF function symbols (IMAGE_SYM_DTYPE_FUNCTION), deriving end_va from the next symbol in the same section or section end.

Gap & Leaf-Function Recovery (All Binary Formats):

During a lightweight fast pass over executable gaps not covered by .pdata/.eh_frame, collect all direct call rel32 targets landing inside gaps.

Split gap bytes at those call targets and at >= 4-byte int3 (0xCC) / multi-byte nop padding runs. Skip pure padding regions.

.NET RyuJIT Text Disassembly Adapter (DOTNET_JitDisasm / Disasmo):

Detect text input when magic bytes are neither MZ, \x7fELF, nor COFF machine 0x8664 and the header matches ; Assembly listing for method <Name>.

Parse hex instruction bytes emitted by DOTNET_JitDisasm (or llvm-objdump / objdump text dumps as a fallback) into synthetic FunctionSpan byte buffers so they execute through the exact same iced-x86 pipeline.

4. Stage 3 — Pluggable Symbol Resolver Chain & --dbghelp Proxy (symbols.rs)
Resolve each FunctionSpan in strict priority order and record SymbolOrigin:

Rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum SymbolOrigin { Native, Pdb, DbgHelp, Synthetic }
Native Symbols: Check image.native_symbols.get(&span.start_va).

External PDB (pdb crate): Auto-locate via the PE Debug Directory CodeView RSDS path (checking beside the binary first), or explicit --pdb <path>. Read pdb.global_symbols() + pdb.debug_information() procedure symbols (S_GPROC32, S_LPROC32, S_PUB32) mapped through pdb.address_map() to RVA.

Custom dbghelp.dll Proxy (--dbghelp <path> — Windows only):

Load the user-supplied DLL via libloading::Library::new(path).

Resolve SymSetOptions, SymInitializeW, SymLoadModuleExW, SymFromAddrW, SymCleanup.

Supporting both disk-reading and memory-reading heuristic proxies:

By default, map the target PE into the auditor's own process with LoadLibraryExW(wide_path, 0, LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES) (guaranteed not to execute DllMain or load dependencies, while mapping .text and .rdata at exact RVA offsets).

Clear the low 2 flag bits (let base = (hmodule as usize) & !0x3;) to obtain the true mapped base pointer.

Call SymInitializeW(GetCurrentProcess(), sym_path, 0) and SymLoadModuleExW(GetCurrentProcess(), 0, wide_path, null(), base as u64, image.image_size, null(), 0).

Query SymFromAddrW(GetCurrentProcess(), base as u64 + span.rva as u64, &mut disp, &mut sym_info) for every unresolved span (rejecting matches with disp != 0 unless --dbghelp-fuzzy is set).

Provide --dbghelp-no-map to fall back to a synthetic handle + unmapped image_base if a proxy only reads from disk and fails on mapped handles.

Prefix inferred names with ~ in terminal output (e.g., ~mat4_mul_vec) so heuristic guesses are visually unmistakable from PDB ground truth.

Synthetic Fallback: sub_{rva:08x}.

Universal Demangling & Normalization:

Try rustc_demangle::try_demangle -> msvc_demangler::demangle -> cpp_demangle::Symbol::new.

Store three forms per function:

raw_name: exact mangled/symbol-table string.

full_name: full demangled string (including Rust ::h<16hex> hash).

short_name: Rust hash suffix stripped (::h[0-9a-f]{16}$), matching cargo-show-asm's default display and matching behavior.

Derive crate_or_ns: first ::-separated segment (Rust/C++) or before . (.NET), enabling --by-crate and --crate <prefix>.

5. Stage 4 — iced-x86 Analysis & Register Pressure Engine (analyze.rs)
Process functions in parallel with rayon::par_iter() (each thread owns a reusable InstructionInfoFactory and Vec<Instruction> buffer to avoid heap churn):

A. Per-Instruction Classification
Decode each function slice with Decoder::with_ip(64, bytes, span.start_va, DecoderOptions::NONE):

Skip nop (Mnemonic::Nop, Fnop, Endbr64) and int3 (Mnemonic::Int3) from total instruction counts (matching current behavior).
audit.rs

ISA Generation: Fold instr.cpuid_features() to the maximum IsaGen bucket.

Encoding: Map instr.encoding() (EncodingKind::Legacy / VEX / EVEX).

Width: Inspect operand register classes (is_zmm()
→
→ W512, is_ymm()
→
→ W256, is_k() with no XMM/YMM/ZMM
→
→ Mask, is_xmm()
→
→ Scalar if scalar FP mnemonic suffix ss/sd/sh or scalar cvt*, else W128).

OpClass:

Check ZeroIdiom first: Xorps | Xorpd | Pxor | Vxorps | Vxorpd | Vpxor | Vpxord | Vpxorq where source registers are identical (op0 == op1 for Legacy, op1 == op2 for VEX/EVEX).

Classify remaining mnemonics cleanly via Mnemonic enum matches (no string allocation or .starts_with() heuristics) into FpArith, IntArith, Logic, Shuffle, Move, CmpCvt.

Track FP Precision Mix (f16 / f32 / f64) on FpArith and Lane-Weighted Compute (1*scalar, 4*w128_ps, 2*w128_pd, 8*w256_ps, 4*w256_pd, 16*w512_ps, 8*w512_pd).

Memory & Spill Mode:

Query let info = info_factory.info(&instr);.

If info.used_memory().is_empty()
→
→ RegOnly.

Else check if base register is RSP or RBP (and instruction index is outside detected prologue/epilogue callee-save runs)
→
→ StackSpill (incrementing direct_spills if OpClass::Move, or folded_spills if FpArith/IntArith/Logic/CmpCvt).

Else check UsedMemory::access() (OpAccess::Write
→
→ MemStore, otherwise MemLoad).

B. Windowed Unfused FMA & Microarchitecture Hazards
Windowed Unfused FMA (Window = 8 instructions, configurable via --fma-window N):

Maintain mul_defs: [Option<MulDef>; 32] indexed by vector register ID (0..32), storing { instr_idx, width, precision }.

On FlowControl::ConditionalBranch | UnconditionalBranch | Call | IndirectCall | Return | IndirectBranch: clear mul_defs = [None; 32].

On add*/sub*/vadd*/vsub*: inspect every OpAccess::Read | ReadWrite vector register in info.used_registers(). If mul_defs[reg] matches (width, precision) and cur_idx - def.instr_idx <= window, increment unfused_windowed (and unfused_adjacent if distance == 1), then clear that slot so one multiply isn't double-counted.

On any write to vector register r: overwrite mul_defs[r] with Some(...) if it's a mul*, else None.

AVX-256
↔
↔ Legacy SSE Transition Hazards:

Track per-block ymm_dirty: bool (propagated forward across CFG edges via a small worklist).

Set ymm_dirty = true on any W256 VEX/EVEX instruction (or W512).

Clear ymm_dirty = false on Vzeroupper / Vzeroall.

Increment sse_avx_hazards if a Legacy SSE instruction executes while ymm_dirty == true, or if a Return / external Call executes with ymm_dirty == true.

Expensive & Domain-Crossing Counters:

div_sqrt (*divss/sd/ps/pd, *sqrt*), gather_scatter (*gather*, *scatter*), horiz_ops (*hadd*, *hsub*, *dpps, *dppd).

gpr_vec_cross (*movd, *movq with GPR operand, *pinsr*, *pextr*, *cvtsi2*, *cvt*2si).

fp_int_cross: track per-register last-written domain (Fp vs Int); increment when an FpArith reads an Int-produced register or IntArith reads an Fp-produced register (excluding ZeroIdiom).

C. Intra-Function CFG & Static Register Pressure
Basic Block Construction:

Collect block leaders: span.start_va, every instr.near_branch_target() within [start_va, end_va), and instr.next_ip() following any branch/call/return.

Build Vec<BasicBlock> with start_idx..end_idx, succs: SmallVec<[u32; 2]>, and preds.

Natural Loop Detection:

Run a simple iterative dominator pass (Cooper-Harvey-Kennedy or bitset dominators for functions
≤
512
≤512 blocks; fallback to simple backedge target_va <= branch_va for huge functions).

Mark every block belonging to an innermost natural loop (loop_depth >= 1).

Prologue/Epilogue Callee-Save Detection:

Scan the entry block (up to first branch/call) for push <nv_gpr> and movaps/movups [rsp+disp], xmm6..15 (Win64), and exit blocks before ret for matching restores. Exclude those specific instruction indices from stack-spill counts while recording nv_gpr_used and nv_xmm_used.

Canonical Physical Register Bitmasks (u64) & Backward Liveness:

Pack all physical registers into one u64:

Bits 0..16: GPRs (RAX..R15, mapping sub-registers like AL/AX/EAX via reg.full_register()).

Bits 16..48: Vector regs (XMM0..31 / YMM0..31 / ZMM0..31 collapsed to index 0..32).

Bits 48..56: Opmasks (K0..K7).

For each instruction, compute (use_mask, def_mask) from info.used_registers():

Zeroing idioms (xor eax, eax, vxorps xmm0, xmm0, xmm0) set def_mask ONLY (use_mask = 0).

Exclude RSP (and RBP when used as frame pointer) from GPR pressure counts so peak GPR reflects allocatable registers (out of 15).

On Call, model ABI clobbers as def of caller-saved regs and use of arg regs if needed—or simpler and cleaner for static pressure, mark call as killing caller-saved volatile registers so live values across a call show up accurately in callee-saved registers.

Run fixed-point backward liveness over basic blocks:

live_out
[
B
]
=
⋃
S
∈
succ
(
B
)
live_in
[
S
]
,
live_in
[
B
]
=
use
[
B
]
∪
(
live_out
[
B
]
∖
def
[
B
]
)
live_out[B]=
S∈succ(B)
⋃
​
 live_in[S],live_in[B]=use[B]∪(live_out[B]∖def[B])
Walk each block backward from live_out[B] instruction-by-instruction, recording peak_gpr, peak_vec, peak_mask, plus loop_peak_gpr and loop_peak_vec for blocks with loop_depth > 0.

6. Stage 5 — Built-in llvm-mca Runner (mca.rs)
Tool Discovery
Search in order: --llvm-mca <path>
→
→ find_llvm_tool(sysroot, host, "llvm-mca")
→
→ llvm-mca / llvm-mca.exe on PATH. If missing, return a clear error rather than panicking.
ir.rs

Loop Extraction & GasFormatter Sanitization
Target Region Selection per Function:

Prefer the innermost natural loop (loop_depth == max, choosing the loop with highest SIMD/FP compute density, falling back to largest instruction count) whose contiguous body is 3..=256 instructions.

If the function has no loops (e.g., straight-line matrix/vector helper), select the entire function body (trimmed of prologue/epilogue and capped at 256 instructions).

Assembly Emission (Single Batched Process):

Use iced_x86::GasFormatter::new() (AT&T syntax avoids LLVM Intel-parser bugs).

Wrap each selected region in:

Assembly
# LLVM-MCA-BEGIN fn_0::0x000142a0
...
# LLVM-MCA-END
Sanitizer rules per instruction:

Skip ret, nop, int3, ud2, endbr64, and control-flow terminators (jmp, jcc, call) at block boundaries so llvm-mca models the straight-line loop body.

Rewrite RIP-relative memory operands (instr.is_ip_rel_memory_operand()) by stripping the raw hex address and emitting 0(%rip) (using a custom iced_x86::SymbolResolver returning SymbolResult::with_string(0, "0") or post-formatting regex on 0x[0-9a-fA-F]+\(%rip\)
→
→ 0(%rip)).

Rewrite direct immediate branch labels if any remain.

Dual Invocation Modes:

Summary table mode (--top N --mca [--mcpu <cpu>]):

Run one llvm-mca -mcpu=<cpu> -skip-unsupported-instructions=any -json process receiving all N regions on stdin.

Parse CodeRegions[i].SummaryView (IPC, BlockRThroughput, TotaluOps, TotalCycles) and CodeRegions[i].ResourcePressureView (identify top saturated resource unit by max cycle pressure) directly into FunctionReport.mca.

Deep-dive mode (--mca-detail <sym_or_rva> [--mcpu <cpu>]):

Run llvm-mca -mcpu=<cpu> -skip-unsupported-instructions=any -bottleneck-analysis -timeline in text mode and stream the output directly to stdout (since -json omits bottleneck analysis).

7. Stage 6 — Option A cargo-show-asm Interoperability (inspect.rs)
Option A keeps cargo-fma and cargo-show-asm cleanly coupled without cargo asm accidentally recompiling and throwing away Fat-LTO contract/nuclear IR rewrites.
main.rs
+ 1

A. --inspect <QUERY> (or --asm <QUERY>)
<QUERY> accepts a substring/regex matching a demangled symbol name, a --top rank index (#1), or an RVA (0x142a0).

Artifact Selection:

Target the audited <binary> directly (or if --fma-obj / sibling *.fma.o is passed, target that object file).

Check whether cargo-show-asm (cargo asm) is installed and supports --file (note: --file requires cargo-show-asm built with --features disasm).

Spawning cargo asm --file (Primary Path for Rust / Symbolized Binaries):

If the matched function has SymbolOrigin::Native | Pdb:

Rust
// Base invocation
Command::new("cargo")
    .args(["asm", "--file", binary_str, "--intel"])
    // Forward MCA flags if `--mca` was also passed alongside `--inspect`
    // e.g. ["--mca", "-M", "-mcpu=znver2", "-M", "-bottleneck-analysis"]
    .arg(&func.short_name)
Capture/inspect stderr on non-zero exit: if cargo-show-asm reports --file is unknown (built without disasm) or binary not found, print a single-line hint (install with: cargo install cargo-show-asm --features disasm) and seamlessly fall through to the built-in disassembler below.

Built-in iced-x86 Annotated Disassembler (Automatic Fallback for Stripped / Non-Rust / RyuJIT / --dbghelp):

Because cargo-show-asm --file cannot resolve stripped .pdata functions or your custom --dbghelp proxy names, whenever SymbolOrigin is DbgHelp | Synthetic (or cargo asm --file is unavailable), inspect.rs disassembles the function directly using iced_x86::IntelFormatter—annotated inline with:

Basic-block labels and loop depth ([L1]),

Inline tags on flagged instructions: [UNFUSED-FMA], [SPILL], [FOLDED-SPILL], [SSE-AVX-HAZARD], [V3], [EVEX],

Resolved .rdata string / FP constant comments (e.g., # f32 = 0.500000 or # "transform").

B. --print-asm-cmds
Append copy-pasteable cargo asm commands beneath the --top N table, using short_name (demangled without ::h<16hex>):

Default (contract / nuclear / standalone binary):

Plaintext
cargo asm --file target/release/my_app.exe --intel "my_crate::math::transform_batch"
cargo asm --file target/release/my_app.exe --mca -M -mcpu=znver2 "my_crate::math::transform_batch"
With --fast-mode-hint --cpu <cpu> (for cargo fma fast where interleaved --rust source is valid):

Plaintext
cargo asm --release --target-cpu=native -C llvm-args=-fp-contract=fast --rust --intel "my_crate::math::transform_batch"
8. Stage 7 — 3-Tier Cross-Binary Diff Engine (diff.rs)
Invoked via cargo fma audit --diff <BASELINE> <CANDIDATE> [FILTERS] [--top N --sort <delta_metric>].

3-Tier Stripped-Safe Function Matcher
Every FunctionReport carries a lightweight MatchFingerprint computed during analyze.rs:

Rust
pub struct MatchFingerprint {
    pub rdata_string_hashes: Vec<u64>,  // sorted unique hashes of RIP-rel strings referenced
    pub iat_calls: Vec<String>,         // sorted unique imported API names called
    pub fp_const_hashes: Vec<u64>,      // sorted unique 4B/8B/16B RIP-rel FP/mask constants
    pub bb_count: u32,
    pub loop_count: u16,
    pub call_count: u16,
    pub insn_count: u32,
}
Tier 1 — Authoritative Name Match ([T1:name]):

Pair functions with SymbolOrigin::Native | Pdb and identical short_name (falling back to full_name then closest insn_count for generic monomorphization collisions).

Tier 2 — Anchor Fingerprint Match ([T2:anchor]):

For remaining unmatched functions (stripped or DbgHelp-inferred), build an inverted index on rdata_string_hashes ∪ iat_calls.

Score candidate pairs by weighted Jaccard similarity (0.5 * string_jaccard + 0.3 * iat_jaccard + 0.2 * dbghelp_name_eq), requiring similarity
≥
0.5
≥0.5 and bb_count ratio within 0.5x..2.0x. Greedily match highest-scoring pairs.

Tier 3 — Structural & Constant-Pool Match ([T3:cfg+const]):

For pure math kernels lacking strings/imports (e.g., transforms.obj or inner SIMD kernels), score unmatched pairs by Jaccard similarity on fp_const_hashes (RIP-relative literals like 0.5f, pi, sign-bit masks stay constant across FMA/vectorization passes) combined with (bb_count, loop_count, call_count) distance. Threshold
≥
0.7
≥0.7 to avoid spurious pairings; report remaining functions as unmatched_baseline / unmatched_candidate.

Diff Output
Header delta table: Total insns (Δ), .text bytes (Δ%), ISA gen shifts (v1 -> v3), filtered compute counts, FMA3 (Δ), unfused adjacent & windowed (Δ), stack spills (Δ), SSE$\leftrightarrow$AVX hazards (Δ).

Per-function delta table (--top N): Sorted by --sort fma-delta | unfused-delta | packed-fp-delta | spill-delta | insn-delta | pressure-delta:

Plaintext
Function                       | Match      |  ΔInsns |  ΔFMA | ΔUnfused | ΔPackedFP | ΔSpills | ΔVecPeak
-------------------------------+------------+---------+-------+----------+-----------+---------+---------
~math::transform_batch         | [T2:anchor]|     -42 |   +36 |      -36 |       +18 |      -4 |   -2
sub_000142a0 -> sub_00013f80   | [T3:cfg+c] |     -12 |   +12 |      -12 |        +0 |      +0 |   +0
9. CLI Surface & main.rs Integration
Extend main.rs so cargo fma audit parses all flags cleanly with zero external CLI crate (matching existing manual parsing style):
main.rs

Plaintext
USAGE:
    cargo fma audit <PATH> [FILTERS] [VIEWS] [TOOLS]
    cargo fma audit --diff <BASE_PATH> <NEW_PATH> [FILTERS] [VIEWS]

FILTERS (OR within axis, AND across axes):
    Width    : --scalar --128 --256 --512 --mask --packed
    OpClass  : --fp --int --logic --zero --shuffle --mov --cvt --arith --compute --no-mov --no-zero
    Memory   : --reg --mem --load --store --spill
    Encoding : --leg --vex --evex
    ISA Gen  : --isa <v1|v2|v3|v4|ext> (repeatable)
    Scope    : --sym <REGEX> --crate <PREFIX>

VIEWS & ANALYSIS:
    --matrix <A>,<B>         Print 2D cross-tab (axes: width, op, mem, enc)
    --top <N>                Show top N functions (default sort: packed-fp or active filter count)
    --sort <KEY>             insns | filtered | packed-fp | fma | unfused | spills | pressure | vex | legacy | hazards | *-delta
    --by-crate               Aggregate metrics by root crate / namespace
    --pressure               Include register pressure columns (peak vec/loop/gpr, spills, NV-XMM)
    --fma-window <N>         Basic-block lookback window for unfused FMA (default: 8)
    --json                   Emit full structured JSON (tensor, ISA gens, functions, diffs, MCA)

SYMBOLS (Non-Rust / Stripped):
    --pdb <PATH>             Explicit PDB file override
    --dbghelp <DLL_PATH>     Load custom dbghelp.dll proxy for stripped function inference
    --dbghelp-no-map         Use synthetic handle instead of LoadLibraryExW image mapping

LLVM-MCA & CARGO-SHOW-ASM (Option A):
    --mca                    Run batched llvm-mca on --top N functions (auto-extracted loops)
    --mca-detail <SYM|RVA>   Run full llvm-mca -bottleneck-analysis -timeline on one function
    --mcpu <CPU>             Target CPU for llvm-mca (default: znver2 / native host)
    --llvm-mca <PATH>        Explicit path to llvm-mca executable
    --inspect <SYM|#N|RVA>   Inspect via `cargo asm --file` (falls back to annotated iced-x86)
    --print-asm-cmds         Print copy-pasteable `cargo asm --file` commands under --top N

CI GATES:
    --fail-on-unfused <MAX>  Exit non-zero if windowed unfused FMA exceeds MAX
    --fail-on-hazards <MAX>  Exit non-zero if SSE/AVX-256 transition hazards exceed MAX
In main.rs run_build(), --audit <PATH> continues to call audit::run_audit(&sysroot, &host, AuditConfig::default_for(bin)), and we can add optional --audit-mca / --audit-top <N> pass-throughs if desired.
main.rs

10. Phased Implementation Plan & Verification
Phase	Scope & Files	Exit Criteria & Tests
Wave 1: Core Engine & Filters	Cargo.toml, audit/mod.rs, model.rs, loader.rs (PE .pdata, ELF .eh_frame, COFF .obj, RyuJIT .asm), analyze.rs (4D tensor, ISA gen, windowed FMA, hazards), render.rs
Port all 5 existing unit tests from audit.rs to encoded x86-64 bytes; add tests for 4D filter combinations, ZeroIdiom vs Logic, ISA gen (v1–v4 + BMI2 shlx), windowed FMA across intervening loads, and AVX-256$\leftrightarrow$SSE hazards. Target: <100 ms on 553k-insn zen2top.exe.
audit.rs

Wave 2: Register Pressure & Symbols	analyze.rs (CFG, loop depth, backward liveness, Win64/SysV callee-saves, direct/folded spills), symbols.rs (Native + pdb + Windows --dbghelp proxy + universal demangler), --top, --by-crate, --matrix	Unit tests with hand-assembled loop kernels verifying exact peak_vec, loop_peak_vec, zero-idiom DEF-only liveness, prologue exclusion, and folded spill detection. Integration test against a stripped PE with --dbghelp.
Wave 3: llvm-mca & cargo-show-asm (Option A)	mca.rs (loop extraction, GasFormatter, 0(%rip) rewriting, JSON & bottleneck modes), inspect.rs (cargo asm --file bridge, --print-asm-cmds, annotated iced-x86 fallback)	Unit tests verifying # LLVM-MCA-BEGIN/END region emission, RIP-relative rewriting, and JSON summary parsing with mocked llvm-mca JSON. Verify --inspect on both a Rust binary (via cargo asm --file) and a stripped binary (via annotated fallback).
Wave 4: 3-Tier Diff & JSON/CI Gates	diff.rs (Tier 1/2/3 matcher + delta formatter), --json serialization, --fail-on-* exit codes, main.rs CLI wiring	Unit tests verifying Tier 2 (.rdata string + IAT matching when symbol names differ) and Tier 3 (FP constant + CFG matching on stripped math objects like transforms.obj before/after FMA). End-to-end --diff between cargo fma fast and cargo fma nuclear builds.
Ready for me to start implementing Wave 1 (updating Cargo.toml and writing src/audit/{mod,model,loader,analyze,render}.rs)?
