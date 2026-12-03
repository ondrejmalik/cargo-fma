//! Static x86-64 instruction analysis; the loader supplies non-overlapping spans.
use std::time::Instant;

use iced_x86::{
    CpuidFeature, Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction, InstructionInfo,
    InstructionInfoFactory, Mnemonic, OpAccess, OpKind, Register,
};
use rayon::prelude::*;

use super::model::{
    AnalysisStats, AuditConfig, AuditReport, BinaryFormat, Encoding, FpPrecision, FunctionReport,
    FunctionSpan, IsaGen, LoadedImage, MemMode, OpClass, SimdInstruction, SimdWidth, SymbolOrigin,
};

/// Decode each span independently, sharing scratch storage within each Rayon job.
pub(super) fn analyze_image(
    image: &LoadedImage,
    config: &AuditConfig,
) -> Result<AuditReport, String> {
    let start = Instant::now();
    let results: Vec<(FunctionReport, Option<(u64, u64)>)> = image
        .functions
        .par_iter()
        .map_init(Worker::new, |worker, span| {
            worker.analyze(image, span, config.fma_window)
        })
        .collect::<Result<_, _>>()?;
    let mut stats = AnalysisStats::default();
    let mut functions = Vec::with_capacity(results.len());
    let mut first_invalid = None;
    for (function, invalid) in results {
        stats.merge(&function.stats);
        if first_invalid.is_none() {
            first_invalid = invalid;
        }
        functions.push(function);
    }
    if let Some((ip, start_va)) = first_invalid
        && stats.total_instructions() == 0
    {
        return Err(format!(
            "No valid x86-64 instructions decoded (first invalid instruction at {ip:#x} in function {start_va:#x})"
        ));
    }
    let text_bytes = if image.text_sections.is_empty() {
        image
            .functions
            .iter()
            .map(|span| span.bytes.len() as u64)
            .sum()
    } else {
        image
            .text_sections
            .iter()
            .map(|section| section.bytes.len() as u64)
            .sum()
    };
    Ok(AuditReport {
        format: image.format,
        abi: image.abi,
        image_base: image.image_base,
        image_size: image.image_size,
        text_bytes,
        decode_ms: start.elapsed().as_secs_f64() * 1000.0,
        stats,
        functions,
        ..AuditReport::default()
    })
}

#[derive(Clone, Copy)]
struct MulDef {
    index: usize,
    width: SimdWidth,
    precision: FpPrecision,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Domain {
    Fp,
    Int,
}

struct Worker {
    factory: InstructionInfoFactory,
    instructions: Vec<Instruction>,
    dirty: Vec<bool>,
    work: Vec<usize>,
}

impl Worker {
    fn new() -> Self {
        Self {
            factory: InstructionInfoFactory::new(),
            instructions: Vec::new(),
            dirty: Vec::new(),
            work: Vec::new(),
        }
    }

    fn analyze(
        &mut self,
        image: &LoadedImage,
        span: &FunctionSpan,
        window: usize,
    ) -> Result<(FunctionReport, Option<(u64, u64)>), String> {
        // Native PE64/ELF/COFF .text spans can legitimately embed inline switch
        // jump tables and byte lookup tables (e.g., MSVC/CRT codegen). Degrade
        // gracefully on invalid bytes in native images while keeping strict
        // validation for pre-parsed RyuJIT dumps and unknown formats.
        let allow_inline_data = matches!(
            image.format,
            BinaryFormat::Pe64 | BinaryFormat::Elf | BinaryFormat::Coff
        );
        self.instructions.clear();
        let mut first_invalid = None;
        let mut decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() {
                if !allow_inline_data {
                    return Err(format!(
                        "Invalid or truncated x86-64 instruction at {:#x} in function {:#x}",
                        instr.ip(),
                        span.start_va
                    ));
                }
                first_invalid.get_or_insert((instr.ip(), span.start_va));
            }
            self.instructions.push(instr);
        }
        let mut stats = AnalysisStats::default();
        let mut mul_defs = [None; 32];
        let mut domains = [None; 32];
        self.work.clear();
        for (position, instr) in self.instructions.iter().enumerate() {
            if instr.is_invalid() {
                mul_defs.fill(None);
                domains.fill(None);
                continue;
            }
            let flow = instr.flow_control();
            if flow != FlowControl::Next {
                mul_defs.fill(None);
                domains.fill(None);
            }
            if is_padding(instr.mnemonic()) {
                continue;
            }
            let isa = instruction_isa(instr);
            if let (Some(width), Some(enc)) = (simd_width(instr), instruction_encoding(instr)) {
                let info = self.factory.info(instr);
                let precision = fp_precision(instr.mnemonic());
                let op = classify_op(instr, precision);
                let simd = SimdInstruction {
                    width,
                    op,
                    mem: memory_mode(info),
                    enc,
                    precision,
                };
                stats.record_instruction(isa, Some(simd));
                record_fma(
                    instr,
                    info,
                    &mut stats,
                    &mut mul_defs,
                    simd,
                    position,
                    window,
                );
                record_expensive(instr, info, op, &mut domains, &mut stats);
                if matches!(enc, Encoding::Vex | Encoding::Evex)
                    && matches!(width, SimdWidth::W256 | SimdWidth::W512)
                    && position + 1 < self.instructions.len()
                {
                    self.work.push(position + 1);
                }
            } else {
                stats.record_instruction(isa, None);
                // Unsupported encodings still may overwrite an XMM/YMM/ZMM
                // alias. State cannot survive an unclassified vector write.
                if simd_width(instr).is_some() || instr.is_save_restore_instruction() {
                    mul_defs.fill(None);
                    domains.fill(None);
                }
            }
            match instr.mnemonic() {
                Mnemonic::Vzeroupper => {
                    stats.hazards.vzeroupper += 1;
                    for def in &mut mul_defs {
                        if def.is_some_and(|d| matches!(d.width, SimdWidth::W256 | SimdWidth::W512))
                        {
                            *def = None;
                        }
                    }
                }
                Mnemonic::Vzeroall => {
                    stats.hazards.vzeroall += 1;
                    mul_defs.fill(None);
                    domains.fill(None);
                }
                _ => {}
            }
        }
        stats.hazards.sse_avx_hazards = self.avx_hazards(image);
        let raw_name = span
            .raw_name
            .as_ref()
            .or_else(|| image.native_symbols.get(&span.start_va));
        let symbol_origin = if image.format == BinaryFormat::RyuJit {
            SymbolOrigin::RyuJit
        } else if raw_name.is_some() {
            SymbolOrigin::Native
        } else {
            SymbolOrigin::Synthetic
        };
        let raw_name = raw_name
            .cloned()
            .unwrap_or_else(|| format!("sub_{:x}", span.start_va));
        Ok((
            FunctionReport {
                start_va: span.start_va,
                end_va: span.end_va,
                full_name: raw_name.clone(),
                short_name: raw_name.clone(),
                raw_name,
                symbol_origin,
                stats,
                ..FunctionReport::default()
            },
            first_invalid,
        ))
    }

    /// May-be-dirty dataflow. Seed every wide AVX instruction (static coverage
    /// includes disconnected code); propagate through local edges until a
    /// clearing instruction. Count each hazardous site once, even in loops.
    fn avx_hazards(&mut self, image: &LoadedImage) -> u64 {
        if self.work.is_empty() {
            return 0;
        }
        self.dirty.clear();
        self.dirty.resize(self.instructions.len(), false);
        let mut hazards = 0;
        while let Some(index) = self.work.pop() {
            if self.dirty[index] {
                continue;
            }
            self.dirty[index] = true;
            let instr = &self.instructions[index];
            if instr.is_invalid()
                || matches!(instr.mnemonic(), Mnemonic::Vzeroupper | Mnemonic::Vzeroall)
            {
                continue;
            }
            let flow = instr.flow_control();
            let legacy_sse = instr.encoding() == EncodingKind::Legacy
                && simd_width(instr).is_some_and(|width| width != SimdWidth::Mask);
            let external_call = match flow {
                FlowControl::IndirectCall => true,
                FlowControl::Call => {
                    let target = instr.near_branch_target();
                    image.iat_thunks.contains_key(&target) || !is_internal_target(image, target)
                }
                _ => false,
            };
            if legacy_sse || external_call || flow == FlowControl::Return {
                hazards += 1;
            }
            if matches!(
                flow,
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            ) && let Ok(target) = self
                .instructions
                .binary_search_by_key(&instr.near_branch_target(), Instruction::ip)
            {
                self.work.push(target);
            }
            if matches!(
                flow,
                FlowControl::Next
                    | FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::ConditionalBranch
            ) && index + 1 < self.instructions.len()
            {
                self.work.push(index + 1);
            }
        }
        hazards
    }
}

fn is_internal_target(image: &LoadedImage, target: u64) -> bool {
    // The loader guarantees sorted, non-overlapping spans.
    let index = image
        .functions
        .partition_point(|span| span.start_va <= target);
    index > 0 && target < image.functions[index - 1].end_va
}

fn is_padding(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Nop | Mnemonic::Fnop | Mnemonic::Endbr64 | Mnemonic::Int3
    )
}

fn instruction_isa(instr: &Instruction) -> IsaGen {
    // iced-x86 reports the historical base feature for these instructions;
    // long-mode LAHF/SAHF availability is a distinct v2 requirement.
    if matches!(instr.mnemonic(), Mnemonic::Lahf | Mnemonic::Sahf) {
        return IsaGen::V2;
    }
    instr
        .cpuid_features()
        .iter()
        .map(|feature| {
            use CpuidFeature::*;
            match feature {
                INTEL8086 | INTEL8086_ONLY | INTEL186 | INTEL286 | INTEL286_ONLY | INTEL386
                | INTEL386_ONLY | INTEL386_A0_ONLY | INTEL486 | INTEL486_A_ONLY | X64 | CMOV
                | CPUID | CX8 | FPU | FPU287 | FPU387 | FXSR | MMX | MULTIBYTENOP | PAUSE
                | CLFSH | SSE | SSE2 | TSC | SYSCALL | SEP => IsaGen::V1,
                SSE3 | SSSE3 | SSE4_1 | SSE4_2 | POPCNT | CMPXCHG16B => IsaGen::V2,
                AVX | AVX2 | FMA | F16C | BMI1 | BMI2 | LZCNT | MOVBE | XSAVE => IsaGen::V3,
                AVX512F | AVX512BW | AVX512CD | AVX512DQ | AVX512VL => IsaGen::V4,
                _ => IsaGen::Ext,
            }
        })
        .max()
        .unwrap_or(IsaGen::V1)
}

/// The tensor has no XOP, MVEX, 3DNow!, MMX-only or AMX width/encoding
/// cells. These instructions remain in the whole-binary ISA histogram.
fn instruction_encoding(instr: &Instruction) -> Option<Encoding> {
    match instr.encoding() {
        EncodingKind::VEX => Some(Encoding::Vex),
        EncodingKind::EVEX => Some(Encoding::Evex),
        EncodingKind::Legacy => Some(Encoding::Legacy),
        _ => None,
    }
}

fn simd_width(instr: &Instruction) -> Option<SimdWidth> {
    let mut width = None;
    for op in 0..instr.op_count() {
        if instr.op_kind(op) == OpKind::Register {
            let reg = instr.op_register(op);
            if reg.is_zmm() {
                return Some(SimdWidth::W512);
            }
            if reg.is_ymm() {
                width = Some(SimdWidth::W256);
            } else if reg.is_xmm() && width != Some(SimdWidth::W256) {
                width = Some(SimdWidth::W128);
            } else if reg.is_k() && width.is_none() {
                width = Some(SimdWidth::Mask);
            }
        }
    }
    if width == Some(SimdWidth::W128) && is_scalar(instr.mnemonic()) {
        Some(SimdWidth::Scalar)
    } else {
        width
    }
}

fn is_zero_idiom(instr: &Instruction) -> bool {
    if !matches!(
        instr.mnemonic(),
        Mnemonic::Xorps
            | Mnemonic::Xorpd
            | Mnemonic::Pxor
            | Mnemonic::Vxorps
            | Mnemonic::Vxorpd
            | Mnemonic::Vpxor
            | Mnemonic::Vpxord
            | Mnemonic::Vpxorq
    ) {
        return false;
    }
    let (a, b) = if instr.encoding() == EncodingKind::Legacy {
        (0, 1)
    } else {
        (1, 2)
    };
    instr.op_count() > b
        && instr.op_kind(a) == OpKind::Register
        && instr.op_kind(b) == OpKind::Register
        && instr.op_register(a) == instr.op_register(b)
}

fn reads(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

fn writes(access: OpAccess) -> bool {
    matches!(
        access,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

fn memory_mode(info: &InstructionInfo) -> MemMode {
    let mut load = false;
    let mut store = false;
    for mem in info.used_memory() {
        let access = mem.access();
        if !reads(access) && !writes(access) {
            continue;
        }
        if matches!(mem.base().full_register(), Register::RSP | Register::RBP) {
            return MemMode::StackSpill;
        }
        load |= reads(access);
        store |= writes(access);
    }
    if store {
        MemMode::MemStore
    } else if load {
        MemMode::MemLoad
    } else {
        MemMode::RegOnly
    }
}

fn record_fma(
    instr: &Instruction,
    info: &InstructionInfo,
    stats: &mut AnalysisStats,
    defs: &mut [Option<MulDef>; 32],
    simd: SimdInstruction,
    index: usize,
    window: usize,
) {
    let mn = instr.mnemonic();
    let SimdInstruction {
        width, precision, ..
    } = simd;
    if is_fma(mn) {
        match width {
            SimdWidth::Scalar => stats.fma.scalar += 1,
            SimdWidth::W128 => stats.fma.w128 += 1,
            SimdWidth::W256 => stats.fma.w256 += 1,
            SimdWidth::W512 => stats.fma.w512 += 1,
            SimdWidth::Mask => return,
        }
        *stats
            .fma
            .by_mnemonic
            .entry(format!("{mn:?}").to_ascii_lowercase())
            .or_default() += 1;
    }
    if is_add_sub(mn)
        && let Some(precision) = precision
    {
        let mut adjacent = false;
        let mut windowed = false;
        // The merge-masked VEX/EVEX destination is not an arithmetic input.
        let first = u32::from(instr.encoding() != EncodingKind::Legacy);
        for operand in first..instr.op_count() {
            if instr.op_kind(operand) != OpKind::Register || !reads(info.op_access(operand)) {
                continue;
            }
            let reg = instr.op_register(operand);
            if !reg.is_vector_register() {
                continue;
            }
            let slot = &mut defs[reg.number()];
            if let Some(def) = *slot
                && def.width == width
                && def.precision == precision
            {
                let distance = index - def.index;
                adjacent |= distance == 1;
                windowed |= distance <= window;
                if distance <= window || distance == 1 {
                    *slot = None;
                }
            }
        }
        if adjacent {
            stats.unfused.adjacent[width as usize] += 1;
        }
        if windowed {
            stats.unfused.windowed[width as usize] += 1;
        }
    }
    for reg in info.used_registers() {
        if reg.register().is_vector_register() && writes(reg.access()) {
            defs[reg.register().number()] = None;
        }
    }
    if is_mul(mn)
        && let Some(precision) = precision
        && instr.op0_kind() == OpKind::Register
        && instr.op0_register().is_vector_register()
    {
        defs[instr.op0_register().number()] = Some(MulDef {
            index,
            width,
            precision,
        });
    }
}

fn record_expensive(
    instr: &Instruction,
    info: &InstructionInfo,
    op: OpClass,
    domains: &mut [Option<Domain>; 32],
    stats: &mut AnalysisStats,
) {
    let mn = instr.mnemonic();
    stats.hazards.div_sqrt += u64::from(is_div_sqrt(mn));
    stats.hazards.gather_scatter += u64::from(is_gather_scatter(mn));
    stats.hazards.horiz_ops += u64::from(is_horizontal(mn));
    if is_gpr_vec_transfer(mn)
        && (0..instr.op_count())
            .any(|i| instr.op_kind(i) == OpKind::Register && instr.op_register(i).is_gpr())
    {
        stats.hazards.gpr_vec_cross += 1;
    }
    let (read_domain, write_domain) = if is_fp_to_int(mn) {
        (Some(Domain::Fp), Some(Domain::Int))
    } else if is_int_to_fp(mn) {
        (Some(Domain::Int), Some(Domain::Fp))
    } else {
        match op {
            OpClass::FpArith => (Some(Domain::Fp), Some(Domain::Fp)),
            OpClass::IntArith => (Some(Domain::Int), Some(Domain::Int)),
            _ => (None, None),
        }
    };
    let mut crossed = false;
    for used in info.used_registers() {
        let reg = used.register();
        if reg.is_vector_register()
            && reads(used.access())
            && let (Some(expected), Some(previous)) = (read_domain, domains[reg.number()])
            && expected != previous
        {
            crossed = true;
        }
    }
    stats.hazards.fp_int_cross += u64::from(crossed);
    for used in info.used_registers() {
        let reg = used.register();
        if reg.is_vector_register() && writes(used.access()) {
            domains[reg.number()] = write_domain;
        }
    }
}

// Exact enum tables: no formatter or mnemonic-string interpretation in the hot path.
fn fp_precision(mn: Mnemonic) -> Option<FpPrecision> {
    match mn {
        Mnemonic::Vaddph
        | Mnemonic::Vaddsh
        | Mnemonic::Vdivph
        | Mnemonic::Vdivsh
        | Mnemonic::Vgetexpph
        | Mnemonic::Vgetexpsh
        | Mnemonic::Vgetmantph
        | Mnemonic::Vgetmantsh
        | Mnemonic::Vmaxph
        | Mnemonic::Vmaxsh
        | Mnemonic::Vminph
        | Mnemonic::Vminsh
        | Mnemonic::Vmulph
        | Mnemonic::Vmulsh
        | Mnemonic::Vrcpph
        | Mnemonic::Vrcpsh
        | Mnemonic::Vreduceph
        | Mnemonic::Vreducesh
        | Mnemonic::Vrndscaleph
        | Mnemonic::Vrndscalesh
        | Mnemonic::Vrsqrtph
        | Mnemonic::Vrsqrtsh
        | Mnemonic::Vscalefph
        | Mnemonic::Vscalefsh
        | Mnemonic::Vsqrtph
        | Mnemonic::Vsqrtsh
        | Mnemonic::Vsubph
        | Mnemonic::Vsubsh
        | Mnemonic::Vfcmaddcph
        | Mnemonic::Vfmaddcph
        | Mnemonic::Vfcmaddcsh
        | Mnemonic::Vfmaddcsh
        | Mnemonic::Vfmaddsub132ph
        | Mnemonic::Vfmaddsub213ph
        | Mnemonic::Vfmaddsub231ph
        | Mnemonic::Vfmsubadd132ph
        | Mnemonic::Vfmsubadd213ph
        | Mnemonic::Vfmsubadd231ph
        | Mnemonic::Vfmadd132ph
        | Mnemonic::Vfmadd213ph
        | Mnemonic::Vfmadd231ph
        | Mnemonic::Vfnmadd132ph
        | Mnemonic::Vfnmadd213ph
        | Mnemonic::Vfnmadd231ph
        | Mnemonic::Vfmadd132sh
        | Mnemonic::Vfmadd213sh
        | Mnemonic::Vfmadd231sh
        | Mnemonic::Vfnmadd132sh
        | Mnemonic::Vfnmadd213sh
        | Mnemonic::Vfnmadd231sh
        | Mnemonic::Vfmsub132ph
        | Mnemonic::Vfmsub213ph
        | Mnemonic::Vfmsub231ph
        | Mnemonic::Vfnmsub132ph
        | Mnemonic::Vfnmsub213ph
        | Mnemonic::Vfnmsub231ph
        | Mnemonic::Vfmsub132sh
        | Mnemonic::Vfmsub213sh
        | Mnemonic::Vfmsub231sh
        | Mnemonic::Vfnmsub132sh
        | Mnemonic::Vfnmsub213sh
        | Mnemonic::Vfnmsub231sh
        | Mnemonic::Vfcmulcph
        | Mnemonic::Vfmulcph
        | Mnemonic::Vfcmulcsh
        | Mnemonic::Vfmulcsh => Some(FpPrecision::F16),
        Mnemonic::Addps
        | Mnemonic::Addss
        | Mnemonic::Addsubps
        | Mnemonic::Divps
        | Mnemonic::Divss
        | Mnemonic::Haddps
        | Mnemonic::Dpps
        | Mnemonic::Vdpps
        | Mnemonic::Hsubps
        | Mnemonic::Maxps
        | Mnemonic::Maxss
        | Mnemonic::Minps
        | Mnemonic::Minss
        | Mnemonic::Mulps
        | Mnemonic::Mulss
        | Mnemonic::Rcpps
        | Mnemonic::Rcpss
        | Mnemonic::Roundps
        | Mnemonic::Roundss
        | Mnemonic::Rsqrtps
        | Mnemonic::Rsqrtss
        | Mnemonic::Sqrtps
        | Mnemonic::Sqrtss
        | Mnemonic::Subps
        | Mnemonic::Subss
        | Mnemonic::Vaddps
        | Mnemonic::Vaddss
        | Mnemonic::Vaddsubps
        | Mnemonic::Vdivps
        | Mnemonic::Vdivss
        | Mnemonic::Vexp2ps
        | Mnemonic::Vfixupimmps
        | Mnemonic::Vfixupimmss
        | Mnemonic::Vfrczps
        | Mnemonic::Vfrczss
        | Mnemonic::Vgetexpps
        | Mnemonic::Vgetexpss
        | Mnemonic::Vgetmantps
        | Mnemonic::Vgetmantss
        | Mnemonic::Vhaddps
        | Mnemonic::Vhsubps
        | Mnemonic::Vmaxps
        | Mnemonic::Vmaxss
        | Mnemonic::Vminps
        | Mnemonic::Vminss
        | Mnemonic::Vmulps
        | Mnemonic::Vmulss
        | Mnemonic::Vrangeps
        | Mnemonic::Vrangess
        | Mnemonic::Vrcp14ps
        | Mnemonic::Vrcp14ss
        | Mnemonic::Vrcp28ps
        | Mnemonic::Vrcp28ss
        | Mnemonic::Vrcpps
        | Mnemonic::Vrcpss
        | Mnemonic::Vreduceps
        | Mnemonic::Vreducess
        | Mnemonic::Vrndscaleps
        | Mnemonic::Vrndscaless
        | Mnemonic::Vroundps
        | Mnemonic::Vroundss
        | Mnemonic::Vrsqrt14ps
        | Mnemonic::Vrsqrt14ss
        | Mnemonic::Vrsqrt28ps
        | Mnemonic::Vrsqrt28ss
        | Mnemonic::Vrsqrtps
        | Mnemonic::Vrsqrtss
        | Mnemonic::Vscalefps
        | Mnemonic::Vscalefss
        | Mnemonic::Vsqrtps
        | Mnemonic::Vsqrtss
        | Mnemonic::Vsubps
        | Mnemonic::Vsubss
        | Mnemonic::Vrcp23ps
        | Mnemonic::Vrsqrt23ps
        | Mnemonic::V4fmaddps
        | Mnemonic::V4fmaddss
        | Mnemonic::V4fnmaddps
        | Mnemonic::V4fnmaddss
        | Mnemonic::Vfmadd132ps
        | Mnemonic::Vfmadd132ss
        | Mnemonic::Vfmadd213ps
        | Mnemonic::Vfmadd213ss
        | Mnemonic::Vfmadd231ps
        | Mnemonic::Vfmadd231ss
        | Mnemonic::Vfmaddps
        | Mnemonic::Vfmaddss
        | Mnemonic::Vfmaddsub132ps
        | Mnemonic::Vfmaddsub213ps
        | Mnemonic::Vfmaddsub231ps
        | Mnemonic::Vfmaddsubps
        | Mnemonic::Vfmsub132ps
        | Mnemonic::Vfmsub132ss
        | Mnemonic::Vfmsub213ps
        | Mnemonic::Vfmsub213ss
        | Mnemonic::Vfmsub231ps
        | Mnemonic::Vfmsub231ss
        | Mnemonic::Vfmsubadd132ps
        | Mnemonic::Vfmsubadd213ps
        | Mnemonic::Vfmsubadd231ps
        | Mnemonic::Vfmsubaddps
        | Mnemonic::Vfmsubps
        | Mnemonic::Vfmsubss
        | Mnemonic::Vfnmadd132ps
        | Mnemonic::Vfnmadd132ss
        | Mnemonic::Vfnmadd213ps
        | Mnemonic::Vfnmadd213ss
        | Mnemonic::Vfnmadd231ps
        | Mnemonic::Vfnmadd231ss
        | Mnemonic::Vfnmaddps
        | Mnemonic::Vfnmaddss
        | Mnemonic::Vfnmsub132ps
        | Mnemonic::Vfnmsub132ss
        | Mnemonic::Vfnmsub213ps
        | Mnemonic::Vfnmsub213ss
        | Mnemonic::Vfnmsub231ps
        | Mnemonic::Vfnmsub231ss
        | Mnemonic::Vfnmsubps
        | Mnemonic::Vfnmsubss
        | Mnemonic::Vfmadd233ps
        | Mnemonic::Vdpbf16ps => Some(FpPrecision::F32),
        Mnemonic::Addpd
        | Mnemonic::Addsd
        | Mnemonic::Addsubpd
        | Mnemonic::Divpd
        | Mnemonic::Divsd
        | Mnemonic::Haddpd
        | Mnemonic::Dppd
        | Mnemonic::Vdppd
        | Mnemonic::Hsubpd
        | Mnemonic::Maxpd
        | Mnemonic::Maxsd
        | Mnemonic::Minpd
        | Mnemonic::Minsd
        | Mnemonic::Mulpd
        | Mnemonic::Mulsd
        | Mnemonic::Roundpd
        | Mnemonic::Roundsd
        | Mnemonic::Sqrtpd
        | Mnemonic::Sqrtsd
        | Mnemonic::Subpd
        | Mnemonic::Subsd
        | Mnemonic::Vaddpd
        | Mnemonic::Vaddsd
        | Mnemonic::Vaddsubpd
        | Mnemonic::Vdivpd
        | Mnemonic::Vdivsd
        | Mnemonic::Vexp2pd
        | Mnemonic::Vfixupimmpd
        | Mnemonic::Vfixupimmsd
        | Mnemonic::Vfrczpd
        | Mnemonic::Vfrczsd
        | Mnemonic::Vgetexppd
        | Mnemonic::Vgetexpsd
        | Mnemonic::Vgetmantpd
        | Mnemonic::Vgetmantsd
        | Mnemonic::Vhaddpd
        | Mnemonic::Vhsubpd
        | Mnemonic::Vmaxpd
        | Mnemonic::Vmaxsd
        | Mnemonic::Vminpd
        | Mnemonic::Vminsd
        | Mnemonic::Vmulpd
        | Mnemonic::Vmulsd
        | Mnemonic::Vrangepd
        | Mnemonic::Vrangesd
        | Mnemonic::Vrcp14pd
        | Mnemonic::Vrcp14sd
        | Mnemonic::Vrcp28pd
        | Mnemonic::Vrcp28sd
        | Mnemonic::Vreducepd
        | Mnemonic::Vreducesd
        | Mnemonic::Vrndscalepd
        | Mnemonic::Vrndscalesd
        | Mnemonic::Vroundpd
        | Mnemonic::Vroundsd
        | Mnemonic::Vrsqrt14pd
        | Mnemonic::Vrsqrt14sd
        | Mnemonic::Vrsqrt28pd
        | Mnemonic::Vrsqrt28sd
        | Mnemonic::Vscalefpd
        | Mnemonic::Vscalefsd
        | Mnemonic::Vsqrtpd
        | Mnemonic::Vsqrtsd
        | Mnemonic::Vsubpd
        | Mnemonic::Vsubsd
        | Mnemonic::Vfmadd132pd
        | Mnemonic::Vfmadd132sd
        | Mnemonic::Vfmadd213pd
        | Mnemonic::Vfmadd213sd
        | Mnemonic::Vfmadd231pd
        | Mnemonic::Vfmadd231sd
        | Mnemonic::Vfmaddpd
        | Mnemonic::Vfmaddsd
        | Mnemonic::Vfmaddsub132pd
        | Mnemonic::Vfmaddsub213pd
        | Mnemonic::Vfmaddsub231pd
        | Mnemonic::Vfmaddsubpd
        | Mnemonic::Vfmsub132pd
        | Mnemonic::Vfmsub132sd
        | Mnemonic::Vfmsub213pd
        | Mnemonic::Vfmsub213sd
        | Mnemonic::Vfmsub231pd
        | Mnemonic::Vfmsub231sd
        | Mnemonic::Vfmsubadd132pd
        | Mnemonic::Vfmsubadd213pd
        | Mnemonic::Vfmsubadd231pd
        | Mnemonic::Vfmsubaddpd
        | Mnemonic::Vfmsubpd
        | Mnemonic::Vfmsubsd
        | Mnemonic::Vfnmadd132pd
        | Mnemonic::Vfnmadd132sd
        | Mnemonic::Vfnmadd213pd
        | Mnemonic::Vfnmadd213sd
        | Mnemonic::Vfnmadd231pd
        | Mnemonic::Vfnmadd231sd
        | Mnemonic::Vfnmaddpd
        | Mnemonic::Vfnmaddsd
        | Mnemonic::Vfnmsub132pd
        | Mnemonic::Vfnmsub132sd
        | Mnemonic::Vfnmsub213pd
        | Mnemonic::Vfnmsub213sd
        | Mnemonic::Vfnmsub231pd
        | Mnemonic::Vfnmsub231sd
        | Mnemonic::Vfnmsubpd
        | Mnemonic::Vfnmsubsd => Some(FpPrecision::F64),
        _ => None,
    }
}

fn is_scalar(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Addsd
            | Mnemonic::Addss
            | Mnemonic::Divsd
            | Mnemonic::Divss
            | Mnemonic::Maxsd
            | Mnemonic::Maxss
            | Mnemonic::Minsd
            | Mnemonic::Minss
            | Mnemonic::Mulsd
            | Mnemonic::Mulss
            | Mnemonic::Rcpss
            | Mnemonic::Roundsd
            | Mnemonic::Roundss
            | Mnemonic::Rsqrtss
            | Mnemonic::Sqrtsd
            | Mnemonic::Sqrtss
            | Mnemonic::Subsd
            | Mnemonic::Subss
            | Mnemonic::Vaddsd
            | Mnemonic::Vaddss
            | Mnemonic::Vdivsd
            | Mnemonic::Vdivss
            | Mnemonic::Vfixupimmsd
            | Mnemonic::Vfixupimmss
            | Mnemonic::Vfrczsd
            | Mnemonic::Vfrczss
            | Mnemonic::Vgetexpsd
            | Mnemonic::Vgetexpss
            | Mnemonic::Vgetmantsd
            | Mnemonic::Vgetmantss
            | Mnemonic::Vmaxsd
            | Mnemonic::Vmaxss
            | Mnemonic::Vminsd
            | Mnemonic::Vminss
            | Mnemonic::Vmulsd
            | Mnemonic::Vmulss
            | Mnemonic::Vrangesd
            | Mnemonic::Vrangess
            | Mnemonic::Vrcp14sd
            | Mnemonic::Vrcp14ss
            | Mnemonic::Vrcp28sd
            | Mnemonic::Vrcp28ss
            | Mnemonic::Vrcpss
            | Mnemonic::Vreducesd
            | Mnemonic::Vreducess
            | Mnemonic::Vrndscalesd
            | Mnemonic::Vrndscaless
            | Mnemonic::Vroundsd
            | Mnemonic::Vroundss
            | Mnemonic::Vrsqrt14sd
            | Mnemonic::Vrsqrt14ss
            | Mnemonic::Vrsqrt28sd
            | Mnemonic::Vrsqrt28ss
            | Mnemonic::Vrsqrtss
            | Mnemonic::Vscalefsd
            | Mnemonic::Vscalefss
            | Mnemonic::Vsqrtsd
            | Mnemonic::Vsqrtss
            | Mnemonic::Vsubsd
            | Mnemonic::Vsubss
            | Mnemonic::Vaddsh
            | Mnemonic::Vdivsh
            | Mnemonic::Vgetexpsh
            | Mnemonic::Vgetmantsh
            | Mnemonic::Vmaxsh
            | Mnemonic::Vminsh
            | Mnemonic::Vmulsh
            | Mnemonic::Vrcpsh
            | Mnemonic::Vreducesh
            | Mnemonic::Vrndscalesh
            | Mnemonic::Vrsqrtsh
            | Mnemonic::Vscalefsh
            | Mnemonic::Vsqrtsh
            | Mnemonic::Vsubsh
            | Mnemonic::V4fmaddss
            | Mnemonic::V4fnmaddss
            | Mnemonic::Vfmadd132sd
            | Mnemonic::Vfmadd132ss
            | Mnemonic::Vfmadd213sd
            | Mnemonic::Vfmadd213ss
            | Mnemonic::Vfmadd231sd
            | Mnemonic::Vfmadd231ss
            | Mnemonic::Vfmaddsd
            | Mnemonic::Vfmaddss
            | Mnemonic::Vfmsub132sd
            | Mnemonic::Vfmsub132ss
            | Mnemonic::Vfmsub213sd
            | Mnemonic::Vfmsub213ss
            | Mnemonic::Vfmsub231sd
            | Mnemonic::Vfmsub231ss
            | Mnemonic::Vfmsubsd
            | Mnemonic::Vfmsubss
            | Mnemonic::Vfnmadd132sd
            | Mnemonic::Vfnmadd132ss
            | Mnemonic::Vfnmadd213sd
            | Mnemonic::Vfnmadd213ss
            | Mnemonic::Vfnmadd231sd
            | Mnemonic::Vfnmadd231ss
            | Mnemonic::Vfnmaddsd
            | Mnemonic::Vfnmaddss
            | Mnemonic::Vfnmsub132sd
            | Mnemonic::Vfnmsub132ss
            | Mnemonic::Vfnmsub213sd
            | Mnemonic::Vfnmsub213ss
            | Mnemonic::Vfnmsub231sd
            | Mnemonic::Vfnmsub231ss
            | Mnemonic::Vfnmsubsd
            | Mnemonic::Vfnmsubss
            | Mnemonic::Vfcmaddcsh
            | Mnemonic::Vfmaddcsh
            | Mnemonic::Vfmadd132sh
            | Mnemonic::Vfmadd213sh
            | Mnemonic::Vfmadd231sh
            | Mnemonic::Vfnmadd132sh
            | Mnemonic::Vfnmadd213sh
            | Mnemonic::Vfnmadd231sh
            | Mnemonic::Vfmsub132sh
            | Mnemonic::Vfmsub213sh
            | Mnemonic::Vfmsub231sh
            | Mnemonic::Vfnmsub132sh
            | Mnemonic::Vfnmsub213sh
            | Mnemonic::Vfnmsub231sh
            | Mnemonic::Vfcmulcsh
            | Mnemonic::Vfmulcsh
            | Mnemonic::Cmpsd
            | Mnemonic::Cmpss
            | Mnemonic::Comisd
            | Mnemonic::Comiss
            | Mnemonic::Cvtsd2si
            | Mnemonic::Cvtsd2ss
            | Mnemonic::Cvtsi2sd
            | Mnemonic::Cvtsi2ss
            | Mnemonic::Cvtss2sd
            | Mnemonic::Cvtss2si
            | Mnemonic::Cvttsd2si
            | Mnemonic::Cvttss2si
            | Mnemonic::Movsd
            | Mnemonic::Movss
            | Mnemonic::Ucomisd
            | Mnemonic::Ucomiss
            | Mnemonic::Vcmpsd
            | Mnemonic::Vcmpss
            | Mnemonic::Vcomisd
            | Mnemonic::Vcomiss
            | Mnemonic::Vcvtsd2si
            | Mnemonic::Vcvtsd2ss
            | Mnemonic::Vcvtsd2usi
            | Mnemonic::Vcvtsi2sd
            | Mnemonic::Vcvtsi2ss
            | Mnemonic::Vcvtss2sd
            | Mnemonic::Vcvtss2si
            | Mnemonic::Vcvtss2usi
            | Mnemonic::Vcvttsd2si
            | Mnemonic::Vcvttsd2usi
            | Mnemonic::Vcvttss2si
            | Mnemonic::Vcvttss2usi
            | Mnemonic::Vcvtusi2sd
            | Mnemonic::Vcvtusi2ss
            | Mnemonic::Vfpclasssd
            | Mnemonic::Vfpclassss
            | Mnemonic::Vmovsd
            | Mnemonic::Vmovss
            | Mnemonic::Vucomisd
            | Mnemonic::Vucomiss
            | Mnemonic::Vcmpsh
            | Mnemonic::Vcomish
            | Mnemonic::Vcvtsd2sh
            | Mnemonic::Vcvtsh2sd
            | Mnemonic::Vcvtsh2si
            | Mnemonic::Vcvtsh2ss
            | Mnemonic::Vcvtsh2usi
            | Mnemonic::Vcvtsi2sh
            | Mnemonic::Vcvtss2sh
            | Mnemonic::Vcvttsh2si
            | Mnemonic::Vcvttsh2usi
            | Mnemonic::Vcvtusi2sh
            | Mnemonic::Vfpclasssh
            | Mnemonic::Vmovsh
            | Mnemonic::Vucomish
    )
}

fn is_fma(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::V4fmaddps
            | Mnemonic::V4fmaddss
            | Mnemonic::V4fnmaddps
            | Mnemonic::V4fnmaddss
            | Mnemonic::Vfmadd132pd
            | Mnemonic::Vfmadd132ps
            | Mnemonic::Vfmadd132sd
            | Mnemonic::Vfmadd132ss
            | Mnemonic::Vfmadd213pd
            | Mnemonic::Vfmadd213ps
            | Mnemonic::Vfmadd213sd
            | Mnemonic::Vfmadd213ss
            | Mnemonic::Vfmadd231pd
            | Mnemonic::Vfmadd231ps
            | Mnemonic::Vfmadd231sd
            | Mnemonic::Vfmadd231ss
            | Mnemonic::Vfmaddpd
            | Mnemonic::Vfmaddps
            | Mnemonic::Vfmaddsd
            | Mnemonic::Vfmaddss
            | Mnemonic::Vfmaddsub132pd
            | Mnemonic::Vfmaddsub132ps
            | Mnemonic::Vfmaddsub213pd
            | Mnemonic::Vfmaddsub213ps
            | Mnemonic::Vfmaddsub231pd
            | Mnemonic::Vfmaddsub231ps
            | Mnemonic::Vfmaddsubpd
            | Mnemonic::Vfmaddsubps
            | Mnemonic::Vfmsub132pd
            | Mnemonic::Vfmsub132ps
            | Mnemonic::Vfmsub132sd
            | Mnemonic::Vfmsub132ss
            | Mnemonic::Vfmsub213pd
            | Mnemonic::Vfmsub213ps
            | Mnemonic::Vfmsub213sd
            | Mnemonic::Vfmsub213ss
            | Mnemonic::Vfmsub231pd
            | Mnemonic::Vfmsub231ps
            | Mnemonic::Vfmsub231sd
            | Mnemonic::Vfmsub231ss
            | Mnemonic::Vfmsubadd132pd
            | Mnemonic::Vfmsubadd132ps
            | Mnemonic::Vfmsubadd213pd
            | Mnemonic::Vfmsubadd213ps
            | Mnemonic::Vfmsubadd231pd
            | Mnemonic::Vfmsubadd231ps
            | Mnemonic::Vfmsubaddpd
            | Mnemonic::Vfmsubaddps
            | Mnemonic::Vfmsubpd
            | Mnemonic::Vfmsubps
            | Mnemonic::Vfmsubsd
            | Mnemonic::Vfmsubss
            | Mnemonic::Vfnmadd132pd
            | Mnemonic::Vfnmadd132ps
            | Mnemonic::Vfnmadd132sd
            | Mnemonic::Vfnmadd132ss
            | Mnemonic::Vfnmadd213pd
            | Mnemonic::Vfnmadd213ps
            | Mnemonic::Vfnmadd213sd
            | Mnemonic::Vfnmadd213ss
            | Mnemonic::Vfnmadd231pd
            | Mnemonic::Vfnmadd231ps
            | Mnemonic::Vfnmadd231sd
            | Mnemonic::Vfnmadd231ss
            | Mnemonic::Vfnmaddpd
            | Mnemonic::Vfnmaddps
            | Mnemonic::Vfnmaddsd
            | Mnemonic::Vfnmaddss
            | Mnemonic::Vfnmsub132pd
            | Mnemonic::Vfnmsub132ps
            | Mnemonic::Vfnmsub132sd
            | Mnemonic::Vfnmsub132ss
            | Mnemonic::Vfnmsub213pd
            | Mnemonic::Vfnmsub213ps
            | Mnemonic::Vfnmsub213sd
            | Mnemonic::Vfnmsub213ss
            | Mnemonic::Vfnmsub231pd
            | Mnemonic::Vfnmsub231ps
            | Mnemonic::Vfnmsub231sd
            | Mnemonic::Vfnmsub231ss
            | Mnemonic::Vfnmsubpd
            | Mnemonic::Vfnmsubps
            | Mnemonic::Vfnmsubsd
            | Mnemonic::Vfnmsubss
            | Mnemonic::Vfcmaddcph
            | Mnemonic::Vfmaddcph
            | Mnemonic::Vfcmaddcsh
            | Mnemonic::Vfmaddcsh
            | Mnemonic::Vfmaddsub132ph
            | Mnemonic::Vfmaddsub213ph
            | Mnemonic::Vfmaddsub231ph
            | Mnemonic::Vfmsubadd132ph
            | Mnemonic::Vfmsubadd213ph
            | Mnemonic::Vfmsubadd231ph
            | Mnemonic::Vfmadd132ph
            | Mnemonic::Vfmadd213ph
            | Mnemonic::Vfmadd231ph
            | Mnemonic::Vfnmadd132ph
            | Mnemonic::Vfnmadd213ph
            | Mnemonic::Vfnmadd231ph
            | Mnemonic::Vfmadd132sh
            | Mnemonic::Vfmadd213sh
            | Mnemonic::Vfmadd231sh
            | Mnemonic::Vfnmadd132sh
            | Mnemonic::Vfnmadd213sh
            | Mnemonic::Vfnmadd231sh
            | Mnemonic::Vfmsub132ph
            | Mnemonic::Vfmsub213ph
            | Mnemonic::Vfmsub231ph
            | Mnemonic::Vfnmsub132ph
            | Mnemonic::Vfnmsub213ph
            | Mnemonic::Vfnmsub231ph
            | Mnemonic::Vfmsub132sh
            | Mnemonic::Vfmsub213sh
            | Mnemonic::Vfmsub231sh
            | Mnemonic::Vfnmsub132sh
            | Mnemonic::Vfnmsub213sh
            | Mnemonic::Vfnmsub231sh
            | Mnemonic::Vfmadd233ps
    )
}

fn is_mul(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Mulpd
            | Mnemonic::Mulps
            | Mnemonic::Mulsd
            | Mnemonic::Mulss
            | Mnemonic::Vmulpd
            | Mnemonic::Vmulps
            | Mnemonic::Vmulsd
            | Mnemonic::Vmulss
            | Mnemonic::Vmulph
            | Mnemonic::Vmulsh
    )
}

fn is_add_sub(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Addpd
            | Mnemonic::Addps
            | Mnemonic::Addsd
            | Mnemonic::Addss
            | Mnemonic::Subpd
            | Mnemonic::Subps
            | Mnemonic::Subsd
            | Mnemonic::Subss
            | Mnemonic::Vaddpd
            | Mnemonic::Vaddps
            | Mnemonic::Vaddsd
            | Mnemonic::Vaddss
            | Mnemonic::Vsubpd
            | Mnemonic::Vsubps
            | Mnemonic::Vsubsd
            | Mnemonic::Vsubss
            | Mnemonic::Vaddph
            | Mnemonic::Vaddsh
            | Mnemonic::Vsubph
            | Mnemonic::Vsubsh
    )
}

fn is_div_sqrt(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Divpd
            | Mnemonic::Divps
            | Mnemonic::Divsd
            | Mnemonic::Divss
            | Mnemonic::Rsqrtps
            | Mnemonic::Rsqrtss
            | Mnemonic::Sqrtpd
            | Mnemonic::Sqrtps
            | Mnemonic::Sqrtsd
            | Mnemonic::Sqrtss
            | Mnemonic::Vdivpd
            | Mnemonic::Vdivps
            | Mnemonic::Vdivsd
            | Mnemonic::Vdivss
            | Mnemonic::Vrsqrt14pd
            | Mnemonic::Vrsqrt14ps
            | Mnemonic::Vrsqrt14sd
            | Mnemonic::Vrsqrt14ss
            | Mnemonic::Vrsqrt28pd
            | Mnemonic::Vrsqrt28ps
            | Mnemonic::Vrsqrt28sd
            | Mnemonic::Vrsqrt28ss
            | Mnemonic::Vrsqrtps
            | Mnemonic::Vrsqrtss
            | Mnemonic::Vsqrtpd
            | Mnemonic::Vsqrtps
            | Mnemonic::Vsqrtsd
            | Mnemonic::Vsqrtss
            | Mnemonic::Vdivph
            | Mnemonic::Vdivsh
            | Mnemonic::Vrsqrtph
            | Mnemonic::Vrsqrtsh
            | Mnemonic::Vsqrtph
            | Mnemonic::Vsqrtsh
            | Mnemonic::Vrsqrt23ps
    )
}

fn is_gather_scatter(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Vgatherdpd
            | Mnemonic::Vgatherdps
            | Mnemonic::Vgatherpf0dpd
            | Mnemonic::Vgatherpf0dps
            | Mnemonic::Vgatherpf0qpd
            | Mnemonic::Vgatherpf0qps
            | Mnemonic::Vgatherpf1dpd
            | Mnemonic::Vgatherpf1dps
            | Mnemonic::Vgatherpf1qpd
            | Mnemonic::Vgatherpf1qps
            | Mnemonic::Vgatherqpd
            | Mnemonic::Vgatherqps
            | Mnemonic::Vpgatherdd
            | Mnemonic::Vpgatherdq
            | Mnemonic::Vpgatherqd
            | Mnemonic::Vpgatherqq
            | Mnemonic::Vpscatterdd
            | Mnemonic::Vpscatterdq
            | Mnemonic::Vpscatterqd
            | Mnemonic::Vpscatterqq
            | Mnemonic::Vscatterdpd
            | Mnemonic::Vscatterdps
            | Mnemonic::Vscatterpf0dpd
            | Mnemonic::Vscatterpf0dps
            | Mnemonic::Vscatterpf0qpd
            | Mnemonic::Vscatterpf0qps
            | Mnemonic::Vscatterpf1dpd
            | Mnemonic::Vscatterpf1dps
            | Mnemonic::Vscatterpf1qpd
            | Mnemonic::Vscatterpf1qps
            | Mnemonic::Vscatterqpd
            | Mnemonic::Vscatterqps
            | Mnemonic::Vgatherpf0hintdpd
            | Mnemonic::Vgatherpf0hintdps
            | Mnemonic::Vscatterpf0hintdpd
            | Mnemonic::Vscatterpf0hintdps
    )
}

fn is_horizontal(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Haddpd
            | Mnemonic::Haddps
            | Mnemonic::Dppd
            | Mnemonic::Dpps
            | Mnemonic::Vdppd
            | Mnemonic::Vdpps
            | Mnemonic::Hsubpd
            | Mnemonic::Hsubps
            | Mnemonic::Vhaddpd
            | Mnemonic::Vhaddps
            | Mnemonic::Vhsubpd
            | Mnemonic::Vhsubps
    )
}

fn is_gpr_vec_transfer(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Cvtsd2si
            | Mnemonic::Cvtsi2sd
            | Mnemonic::Cvtsi2ss
            | Mnemonic::Cvtss2si
            | Mnemonic::Cvttsd2si
            | Mnemonic::Cvttss2si
            | Mnemonic::Extractps
            | Mnemonic::Extrq
            | Mnemonic::Movd
            | Mnemonic::Movmskpd
            | Mnemonic::Movmskps
            | Mnemonic::Movq
            | Mnemonic::Pextrb
            | Mnemonic::Pextrd
            | Mnemonic::Pextrq
            | Mnemonic::Pextrw
            | Mnemonic::Pinsrb
            | Mnemonic::Pinsrd
            | Mnemonic::Pinsrq
            | Mnemonic::Pinsrw
            | Mnemonic::Pmovmskb
            | Mnemonic::Vcvtsd2si
            | Mnemonic::Vcvtsd2usi
            | Mnemonic::Vcvtsi2sd
            | Mnemonic::Vcvtsi2ss
            | Mnemonic::Vcvtss2si
            | Mnemonic::Vcvtss2usi
            | Mnemonic::Vcvttsd2si
            | Mnemonic::Vcvttsd2usi
            | Mnemonic::Vcvttss2si
            | Mnemonic::Vcvttss2usi
            | Mnemonic::Vcvtusi2sd
            | Mnemonic::Vcvtusi2ss
            | Mnemonic::Vextractf128
            | Mnemonic::Vextractf32x4
            | Mnemonic::Vextractf32x8
            | Mnemonic::Vextractf64x2
            | Mnemonic::Vextractf64x4
            | Mnemonic::Vextracti128
            | Mnemonic::Vextracti32x4
            | Mnemonic::Vextracti32x8
            | Mnemonic::Vextracti64x2
            | Mnemonic::Vextracti64x4
            | Mnemonic::Vextractps
            | Mnemonic::Vmovd
            | Mnemonic::Vmovmskpd
            | Mnemonic::Vmovmskps
            | Mnemonic::Vmovq
            | Mnemonic::Vpextrb
            | Mnemonic::Vpextrd
            | Mnemonic::Vpextrq
            | Mnemonic::Vpextrw
            | Mnemonic::Vpinsrb
            | Mnemonic::Vpinsrd
            | Mnemonic::Vpinsrq
            | Mnemonic::Vpinsrw
            | Mnemonic::Vpmovmskb
            | Mnemonic::Vcvtsh2si
            | Mnemonic::Vcvtsh2usi
            | Mnemonic::Vcvtsi2sh
            | Mnemonic::Vcvttsh2si
            | Mnemonic::Vcvttsh2usi
            | Mnemonic::Vcvtusi2sh
    )
}

fn is_fp_to_int(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Cvtpd2dq
            | Mnemonic::Cvtpd2pi
            | Mnemonic::Cvtps2dq
            | Mnemonic::Cvtps2pi
            | Mnemonic::Cvtsd2si
            | Mnemonic::Cvtss2si
            | Mnemonic::Cvttpd2dq
            | Mnemonic::Cvttpd2pi
            | Mnemonic::Cvttps2dq
            | Mnemonic::Cvttps2pi
            | Mnemonic::Cvttsd2si
            | Mnemonic::Cvttss2si
            | Mnemonic::Vcvtpd2dq
            | Mnemonic::Vcvtpd2qq
            | Mnemonic::Vcvtpd2udq
            | Mnemonic::Vcvtpd2uqq
            | Mnemonic::Vcvtps2dq
            | Mnemonic::Vcvtps2qq
            | Mnemonic::Vcvtps2udq
            | Mnemonic::Vcvtps2uqq
            | Mnemonic::Vcvtsd2si
            | Mnemonic::Vcvtsd2usi
            | Mnemonic::Vcvtss2si
            | Mnemonic::Vcvtss2usi
            | Mnemonic::Vcvttpd2dq
            | Mnemonic::Vcvttpd2qq
            | Mnemonic::Vcvttpd2udq
            | Mnemonic::Vcvttpd2uqq
            | Mnemonic::Vcvttps2dq
            | Mnemonic::Vcvttps2qq
            | Mnemonic::Vcvttps2udq
            | Mnemonic::Vcvttps2uqq
            | Mnemonic::Vcvttsd2si
            | Mnemonic::Vcvttsd2usi
            | Mnemonic::Vcvttss2si
            | Mnemonic::Vcvttss2usi
            | Mnemonic::Vcvtph2dq
            | Mnemonic::Vcvtph2qq
            | Mnemonic::Vcvtph2udq
            | Mnemonic::Vcvtph2uqq
            | Mnemonic::Vcvtph2uw
            | Mnemonic::Vcvtph2w
            | Mnemonic::Vcvtsh2si
            | Mnemonic::Vcvtsh2usi
            | Mnemonic::Vcvttph2dq
            | Mnemonic::Vcvttph2qq
            | Mnemonic::Vcvttph2udq
            | Mnemonic::Vcvttph2uqq
            | Mnemonic::Vcvttph2uw
            | Mnemonic::Vcvttph2w
            | Mnemonic::Vcvttsh2si
            | Mnemonic::Vcvttsh2usi
    )
}

fn is_int_to_fp(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Cvtdq2pd
            | Mnemonic::Cvtdq2ps
            | Mnemonic::Cvtpi2pd
            | Mnemonic::Cvtpi2ps
            | Mnemonic::Cvtsi2sd
            | Mnemonic::Cvtsi2ss
            | Mnemonic::Vcvtdq2pd
            | Mnemonic::Vcvtdq2ps
            | Mnemonic::Vcvtqq2pd
            | Mnemonic::Vcvtqq2ps
            | Mnemonic::Vcvtsi2sd
            | Mnemonic::Vcvtsi2ss
            | Mnemonic::Vcvtudq2pd
            | Mnemonic::Vcvtudq2ps
            | Mnemonic::Vcvtuqq2pd
            | Mnemonic::Vcvtuqq2ps
            | Mnemonic::Vcvtusi2sd
            | Mnemonic::Vcvtusi2ss
            | Mnemonic::Vcvtdq2ph
            | Mnemonic::Vcvtqq2ph
            | Mnemonic::Vcvtsi2sh
            | Mnemonic::Vcvtudq2ph
            | Mnemonic::Vcvtuqq2ph
            | Mnemonic::Vcvtusi2sh
            | Mnemonic::Vcvtuw2ph
            | Mnemonic::Vcvtw2ph
    )
}

fn classify_op(instr: &Instruction, precision: Option<FpPrecision>) -> OpClass {
    let mn = instr.mnemonic();
    if is_zero_idiom(instr) {
        return OpClass::ZeroIdiom;
    }
    if precision.is_some() {
        return OpClass::FpArith;
    }
    match mn {
        Mnemonic::Andnpd
        | Mnemonic::Andnps
        | Mnemonic::Andpd
        | Mnemonic::Andps
        | Mnemonic::Orpd
        | Mnemonic::Orps
        | Mnemonic::Pand
        | Mnemonic::Pandn
        | Mnemonic::Por
        | Mnemonic::Ptest
        | Mnemonic::Pxor
        | Mnemonic::Vandnpd
        | Mnemonic::Vandnps
        | Mnemonic::Vandpd
        | Mnemonic::Vandps
        | Mnemonic::Vorpd
        | Mnemonic::Vorps
        | Mnemonic::Vpand
        | Mnemonic::Vpandd
        | Mnemonic::Vpandn
        | Mnemonic::Vpandnd
        | Mnemonic::Vpandnq
        | Mnemonic::Vpandq
        | Mnemonic::Vpor
        | Mnemonic::Vpord
        | Mnemonic::Vporq
        | Mnemonic::Vpternlogd
        | Mnemonic::Vpternlogq
        | Mnemonic::Vptest
        | Mnemonic::Vptestmb
        | Mnemonic::Vptestmd
        | Mnemonic::Vptestmq
        | Mnemonic::Vptestmw
        | Mnemonic::Vptestnmb
        | Mnemonic::Vptestnmd
        | Mnemonic::Vptestnmq
        | Mnemonic::Vptestnmw
        | Mnemonic::Vpxor
        | Mnemonic::Vpxord
        | Mnemonic::Vpxorq
        | Mnemonic::Vtestpd
        | Mnemonic::Vtestps
        | Mnemonic::Vxorpd
        | Mnemonic::Vxorps
        | Mnemonic::Xorpd
        | Mnemonic::Xorps
        | Mnemonic::Kandb
        | Mnemonic::Kandd
        | Mnemonic::Kandnb
        | Mnemonic::Kandnd
        | Mnemonic::Kandnq
        | Mnemonic::Kandnw
        | Mnemonic::Kandq
        | Mnemonic::Kandw
        | Mnemonic::Knotb
        | Mnemonic::Knotd
        | Mnemonic::Knotq
        | Mnemonic::Knotw
        | Mnemonic::Korb
        | Mnemonic::Kord
        | Mnemonic::Korq
        | Mnemonic::Kortestb
        | Mnemonic::Kortestd
        | Mnemonic::Kortestq
        | Mnemonic::Kortestw
        | Mnemonic::Korw
        | Mnemonic::Kshiftlb
        | Mnemonic::Kshiftld
        | Mnemonic::Kshiftlq
        | Mnemonic::Kshiftlw
        | Mnemonic::Kshiftrb
        | Mnemonic::Kshiftrd
        | Mnemonic::Kshiftrq
        | Mnemonic::Kshiftrw
        | Mnemonic::Ktestb
        | Mnemonic::Ktestd
        | Mnemonic::Ktestq
        | Mnemonic::Ktestw
        | Mnemonic::Kxnorb
        | Mnemonic::Kxnord
        | Mnemonic::Kxnorq
        | Mnemonic::Kxnorw
        | Mnemonic::Kxorb
        | Mnemonic::Kxord
        | Mnemonic::Kxorq
        | Mnemonic::Kxorw
        | Mnemonic::Kand
        | Mnemonic::Kandn
        | Mnemonic::Kandnr
        | Mnemonic::Knot
        | Mnemonic::Kor
        | Mnemonic::Kortest
        | Mnemonic::Kxnor
        | Mnemonic::Kxor => OpClass::Logic,
        Mnemonic::Blendpd
        | Mnemonic::Blendps
        | Mnemonic::Blendvpd
        | Mnemonic::Blendvps
        | Mnemonic::Extractps
        | Mnemonic::Extrq
        | Mnemonic::Insertps
        | Mnemonic::Insertq
        | Mnemonic::Movddup
        | Mnemonic::Movhlps
        | Mnemonic::Movlhps
        | Mnemonic::Movshdup
        | Mnemonic::Movsldup
        | Mnemonic::Packssdw
        | Mnemonic::Packsswb
        | Mnemonic::Packusdw
        | Mnemonic::Packuswb
        | Mnemonic::Palignr
        | Mnemonic::Pblendvb
        | Mnemonic::Pblendw
        | Mnemonic::Pextrb
        | Mnemonic::Pextrd
        | Mnemonic::Pextrq
        | Mnemonic::Pextrw
        | Mnemonic::Pinsrb
        | Mnemonic::Pinsrd
        | Mnemonic::Pinsrq
        | Mnemonic::Pinsrw
        | Mnemonic::Pshufb
        | Mnemonic::Pshufd
        | Mnemonic::Pshufhw
        | Mnemonic::Pshuflw
        | Mnemonic::Pshufw
        | Mnemonic::Punpckhbw
        | Mnemonic::Punpckhdq
        | Mnemonic::Punpckhqdq
        | Mnemonic::Punpckhwd
        | Mnemonic::Punpcklbw
        | Mnemonic::Punpckldq
        | Mnemonic::Punpcklqdq
        | Mnemonic::Punpcklwd
        | Mnemonic::Shufpd
        | Mnemonic::Shufps
        | Mnemonic::Unpckhpd
        | Mnemonic::Unpckhps
        | Mnemonic::Unpcklpd
        | Mnemonic::Unpcklps
        | Mnemonic::Valignd
        | Mnemonic::Valignq
        | Mnemonic::Vblendmpd
        | Mnemonic::Vblendmps
        | Mnemonic::Vblendpd
        | Mnemonic::Vblendps
        | Mnemonic::Vblendvpd
        | Mnemonic::Vblendvps
        | Mnemonic::Vbroadcastf128
        | Mnemonic::Vbroadcastf32x2
        | Mnemonic::Vbroadcastf32x4
        | Mnemonic::Vbroadcastf32x8
        | Mnemonic::Vbroadcastf64x2
        | Mnemonic::Vbroadcastf64x4
        | Mnemonic::Vbroadcasti128
        | Mnemonic::Vbroadcasti32x2
        | Mnemonic::Vbroadcasti32x4
        | Mnemonic::Vbroadcasti32x8
        | Mnemonic::Vbroadcasti64x2
        | Mnemonic::Vbroadcasti64x4
        | Mnemonic::Vbroadcastsd
        | Mnemonic::Vbroadcastss
        | Mnemonic::Vextractf128
        | Mnemonic::Vextractf32x4
        | Mnemonic::Vextractf32x8
        | Mnemonic::Vextractf64x2
        | Mnemonic::Vextractf64x4
        | Mnemonic::Vextracti128
        | Mnemonic::Vextracti32x4
        | Mnemonic::Vextracti32x8
        | Mnemonic::Vextracti64x2
        | Mnemonic::Vextracti64x4
        | Mnemonic::Vextractps
        | Mnemonic::Vinsertf128
        | Mnemonic::Vinsertf32x4
        | Mnemonic::Vinsertf32x8
        | Mnemonic::Vinsertf64x2
        | Mnemonic::Vinsertf64x4
        | Mnemonic::Vinserti128
        | Mnemonic::Vinserti32x4
        | Mnemonic::Vinserti32x8
        | Mnemonic::Vinserti64x2
        | Mnemonic::Vinserti64x4
        | Mnemonic::Vinsertps
        | Mnemonic::Vmovddup
        | Mnemonic::Vmovhlps
        | Mnemonic::Vmovlhps
        | Mnemonic::Vmovshdup
        | Mnemonic::Vmovsldup
        | Mnemonic::Vpackssdw
        | Mnemonic::Vpacksswb
        | Mnemonic::Vpackusdw
        | Mnemonic::Vpackuswb
        | Mnemonic::Vpalignr
        | Mnemonic::Vpblendd
        | Mnemonic::Vpblendmb
        | Mnemonic::Vpblendmd
        | Mnemonic::Vpblendmq
        | Mnemonic::Vpblendmw
        | Mnemonic::Vpblendvb
        | Mnemonic::Vpblendw
        | Mnemonic::Vpbroadcastb
        | Mnemonic::Vpbroadcastd
        | Mnemonic::Vpbroadcastmb2q
        | Mnemonic::Vpbroadcastmw2d
        | Mnemonic::Vpbroadcastq
        | Mnemonic::Vpbroadcastw
        | Mnemonic::Vperm2f128
        | Mnemonic::Vperm2i128
        | Mnemonic::Vpermb
        | Mnemonic::Vpermd
        | Mnemonic::Vpermi2b
        | Mnemonic::Vpermi2d
        | Mnemonic::Vpermi2pd
        | Mnemonic::Vpermi2ps
        | Mnemonic::Vpermi2q
        | Mnemonic::Vpermi2w
        | Mnemonic::Vpermil2pd
        | Mnemonic::Vpermil2ps
        | Mnemonic::Vpermilpd
        | Mnemonic::Vpermilps
        | Mnemonic::Vpermpd
        | Mnemonic::Vpermps
        | Mnemonic::Vpermq
        | Mnemonic::Vpermt2b
        | Mnemonic::Vpermt2d
        | Mnemonic::Vpermt2pd
        | Mnemonic::Vpermt2ps
        | Mnemonic::Vpermt2q
        | Mnemonic::Vpermt2w
        | Mnemonic::Vpermw
        | Mnemonic::Vpextrb
        | Mnemonic::Vpextrd
        | Mnemonic::Vpextrq
        | Mnemonic::Vpextrw
        | Mnemonic::Vpinsrb
        | Mnemonic::Vpinsrd
        | Mnemonic::Vpinsrq
        | Mnemonic::Vpinsrw
        | Mnemonic::Vpperm
        | Mnemonic::Vpshufb
        | Mnemonic::Vpshufbitqmb
        | Mnemonic::Vpshufd
        | Mnemonic::Vpshufhw
        | Mnemonic::Vpshuflw
        | Mnemonic::Vpunpckhbw
        | Mnemonic::Vpunpckhdq
        | Mnemonic::Vpunpckhqdq
        | Mnemonic::Vpunpckhwd
        | Mnemonic::Vpunpcklbw
        | Mnemonic::Vpunpckldq
        | Mnemonic::Vpunpcklqdq
        | Mnemonic::Vpunpcklwd
        | Mnemonic::Vshuff32x4
        | Mnemonic::Vshuff64x2
        | Mnemonic::Vshufpd
        | Mnemonic::Vshufps
        | Mnemonic::Vunpckhpd
        | Mnemonic::Vunpckhps
        | Mnemonic::Vunpcklpd
        | Mnemonic::Vunpcklps
        | Mnemonic::Vpermf32x4
        | Mnemonic::Kunpckbw
        | Mnemonic::Kunpckdq
        | Mnemonic::Kunpckwd
        | Mnemonic::Kconcath
        | Mnemonic::Kconcatl
        | Mnemonic::Kextract
        | Mnemonic::Kmerge2l1h
        | Mnemonic::Kmerge2l1l => OpClass::Shuffle,
        Mnemonic::Lddqu
        | Mnemonic::Maskmovdqu
        | Mnemonic::Maskmovq
        | Mnemonic::Mov
        | Mnemonic::Movapd
        | Mnemonic::Movaps
        | Mnemonic::Movbe
        | Mnemonic::Movd
        | Mnemonic::Movdir64b
        | Mnemonic::Movdiri
        | Mnemonic::Movdq2q
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
        | Mnemonic::Movhpd
        | Mnemonic::Movhps
        | Mnemonic::Movlpd
        | Mnemonic::Movlps
        | Mnemonic::Movmskpd
        | Mnemonic::Movmskps
        | Mnemonic::Movntdq
        | Mnemonic::Movntdqa
        | Mnemonic::Movnti
        | Mnemonic::Movntpd
        | Mnemonic::Movntps
        | Mnemonic::Movntq
        | Mnemonic::Movntsd
        | Mnemonic::Movntss
        | Mnemonic::Movq
        | Mnemonic::Movq2dq
        | Mnemonic::Movsb
        | Mnemonic::Movsd
        | Mnemonic::Movsq
        | Mnemonic::Movss
        | Mnemonic::Movsw
        | Mnemonic::Movsx
        | Mnemonic::Movsxd
        | Mnemonic::Movupd
        | Mnemonic::Movups
        | Mnemonic::Movzx
        | Mnemonic::Pmovmskb
        | Mnemonic::Pmovsxbd
        | Mnemonic::Pmovsxbq
        | Mnemonic::Pmovsxbw
        | Mnemonic::Pmovsxdq
        | Mnemonic::Pmovsxwd
        | Mnemonic::Pmovsxwq
        | Mnemonic::Pmovzxbd
        | Mnemonic::Pmovzxbq
        | Mnemonic::Pmovzxbw
        | Mnemonic::Pmovzxdq
        | Mnemonic::Pmovzxwd
        | Mnemonic::Pmovzxwq
        | Mnemonic::Vcompresspd
        | Mnemonic::Vcompressps
        | Mnemonic::Vexpandpd
        | Mnemonic::Vexpandps
        | Mnemonic::Vgatherdpd
        | Mnemonic::Vgatherdps
        | Mnemonic::Vgatherpf0dpd
        | Mnemonic::Vgatherpf0dps
        | Mnemonic::Vgatherpf0qpd
        | Mnemonic::Vgatherpf0qps
        | Mnemonic::Vgatherpf1dpd
        | Mnemonic::Vgatherpf1dps
        | Mnemonic::Vgatherpf1qpd
        | Mnemonic::Vgatherpf1qps
        | Mnemonic::Vgatherqpd
        | Mnemonic::Vgatherqps
        | Mnemonic::Vlddqu
        | Mnemonic::Vmaskmovdqu
        | Mnemonic::Vmaskmovpd
        | Mnemonic::Vmaskmovps
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovaps
        | Mnemonic::Vmovd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqa32
        | Mnemonic::Vmovdqa64
        | Mnemonic::Vmovdqu
        | Mnemonic::Vmovdqu16
        | Mnemonic::Vmovdqu32
        | Mnemonic::Vmovdqu64
        | Mnemonic::Vmovdqu8
        | Mnemonic::Vmovhpd
        | Mnemonic::Vmovhps
        | Mnemonic::Vmovlpd
        | Mnemonic::Vmovlps
        | Mnemonic::Vmovmskpd
        | Mnemonic::Vmovmskps
        | Mnemonic::Vmovntdq
        | Mnemonic::Vmovntdqa
        | Mnemonic::Vmovntpd
        | Mnemonic::Vmovntps
        | Mnemonic::Vmovq
        | Mnemonic::Vmovsd
        | Mnemonic::Vmovss
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovups
        | Mnemonic::Vpcompressb
        | Mnemonic::Vpcompressd
        | Mnemonic::Vpcompressq
        | Mnemonic::Vpcompressw
        | Mnemonic::Vpexpandb
        | Mnemonic::Vpexpandd
        | Mnemonic::Vpexpandq
        | Mnemonic::Vpexpandw
        | Mnemonic::Vpgatherdd
        | Mnemonic::Vpgatherdq
        | Mnemonic::Vpgatherqd
        | Mnemonic::Vpgatherqq
        | Mnemonic::Vpmaskmovd
        | Mnemonic::Vpmaskmovq
        | Mnemonic::Vpmovb2m
        | Mnemonic::Vpmovd2m
        | Mnemonic::Vpmovdb
        | Mnemonic::Vpmovdw
        | Mnemonic::Vpmovm2b
        | Mnemonic::Vpmovm2d
        | Mnemonic::Vpmovm2q
        | Mnemonic::Vpmovm2w
        | Mnemonic::Vpmovmskb
        | Mnemonic::Vpmovq2m
        | Mnemonic::Vpmovqb
        | Mnemonic::Vpmovqd
        | Mnemonic::Vpmovqw
        | Mnemonic::Vpmovsdb
        | Mnemonic::Vpmovsdw
        | Mnemonic::Vpmovsqb
        | Mnemonic::Vpmovsqd
        | Mnemonic::Vpmovsqw
        | Mnemonic::Vpmovswb
        | Mnemonic::Vpmovsxbd
        | Mnemonic::Vpmovsxbq
        | Mnemonic::Vpmovsxbw
        | Mnemonic::Vpmovsxdq
        | Mnemonic::Vpmovsxwd
        | Mnemonic::Vpmovsxwq
        | Mnemonic::Vpmovusdb
        | Mnemonic::Vpmovusdw
        | Mnemonic::Vpmovusqb
        | Mnemonic::Vpmovusqd
        | Mnemonic::Vpmovusqw
        | Mnemonic::Vpmovuswb
        | Mnemonic::Vpmovw2m
        | Mnemonic::Vpmovwb
        | Mnemonic::Vpmovzxbd
        | Mnemonic::Vpmovzxbq
        | Mnemonic::Vpmovzxbw
        | Mnemonic::Vpmovzxdq
        | Mnemonic::Vpmovzxwd
        | Mnemonic::Vpmovzxwq
        | Mnemonic::Vpscatterdd
        | Mnemonic::Vpscatterdq
        | Mnemonic::Vpscatterqd
        | Mnemonic::Vpscatterqq
        | Mnemonic::Vscatterdpd
        | Mnemonic::Vscatterdps
        | Mnemonic::Vscatterpf0dpd
        | Mnemonic::Vscatterpf0dps
        | Mnemonic::Vscatterpf0qpd
        | Mnemonic::Vscatterpf0qps
        | Mnemonic::Vscatterpf1dpd
        | Mnemonic::Vscatterpf1dps
        | Mnemonic::Vscatterpf1qpd
        | Mnemonic::Vscatterpf1qps
        | Mnemonic::Vscatterqpd
        | Mnemonic::Vscatterqps
        | Mnemonic::Vmovsh
        | Mnemonic::Vmovw
        | Mnemonic::Vgatherpf0hintdpd
        | Mnemonic::Vgatherpf0hintdps
        | Mnemonic::Vmovnrapd
        | Mnemonic::Vmovnraps
        | Mnemonic::Vmovnrngoapd
        | Mnemonic::Vmovnrngoaps
        | Mnemonic::Vscatterpf0hintdpd
        | Mnemonic::Vscatterpf0hintdps
        | Mnemonic::Kmovb
        | Mnemonic::Kmovd
        | Mnemonic::Kmovq
        | Mnemonic::Kmovw
        | Mnemonic::Kmov => OpClass::Move,
        Mnemonic::Cmppd
        | Mnemonic::Cmpps
        | Mnemonic::Cmpsd
        | Mnemonic::Cmpss
        | Mnemonic::Comisd
        | Mnemonic::Comiss
        | Mnemonic::Cvtdq2pd
        | Mnemonic::Cvtdq2ps
        | Mnemonic::Cvtpd2dq
        | Mnemonic::Cvtpd2pi
        | Mnemonic::Cvtpd2ps
        | Mnemonic::Cvtpi2pd
        | Mnemonic::Cvtpi2ps
        | Mnemonic::Cvtps2dq
        | Mnemonic::Cvtps2pd
        | Mnemonic::Cvtps2pi
        | Mnemonic::Cvtsd2si
        | Mnemonic::Cvtsd2ss
        | Mnemonic::Cvtsi2sd
        | Mnemonic::Cvtsi2ss
        | Mnemonic::Cvtss2sd
        | Mnemonic::Cvtss2si
        | Mnemonic::Cvttpd2dq
        | Mnemonic::Cvttpd2pi
        | Mnemonic::Cvttps2dq
        | Mnemonic::Cvttps2pi
        | Mnemonic::Cvttsd2si
        | Mnemonic::Cvttss2si
        | Mnemonic::Pcmpeqb
        | Mnemonic::Pcmpeqd
        | Mnemonic::Pcmpeqq
        | Mnemonic::Pcmpeqw
        | Mnemonic::Pcmpestri
        | Mnemonic::Pcmpestri64
        | Mnemonic::Pcmpestrm
        | Mnemonic::Pcmpestrm64
        | Mnemonic::Pcmpgtb
        | Mnemonic::Pcmpgtd
        | Mnemonic::Pcmpgtq
        | Mnemonic::Pcmpgtw
        | Mnemonic::Pcmpistri
        | Mnemonic::Pcmpistrm
        | Mnemonic::Pcommit
        | Mnemonic::Ucomisd
        | Mnemonic::Ucomiss
        | Mnemonic::Vcmppd
        | Mnemonic::Vcmpps
        | Mnemonic::Vcmpsd
        | Mnemonic::Vcmpss
        | Mnemonic::Vcomisd
        | Mnemonic::Vcomiss
        | Mnemonic::Vcvtdq2pd
        | Mnemonic::Vcvtdq2ps
        | Mnemonic::Vcvtne2ps2bf16
        | Mnemonic::Vcvtneps2bf16
        | Mnemonic::Vcvtpd2dq
        | Mnemonic::Vcvtpd2ps
        | Mnemonic::Vcvtpd2qq
        | Mnemonic::Vcvtpd2udq
        | Mnemonic::Vcvtpd2uqq
        | Mnemonic::Vcvtph2ps
        | Mnemonic::Vcvtps2dq
        | Mnemonic::Vcvtps2pd
        | Mnemonic::Vcvtps2ph
        | Mnemonic::Vcvtps2qq
        | Mnemonic::Vcvtps2udq
        | Mnemonic::Vcvtps2uqq
        | Mnemonic::Vcvtqq2pd
        | Mnemonic::Vcvtqq2ps
        | Mnemonic::Vcvtsd2si
        | Mnemonic::Vcvtsd2ss
        | Mnemonic::Vcvtsd2usi
        | Mnemonic::Vcvtsi2sd
        | Mnemonic::Vcvtsi2ss
        | Mnemonic::Vcvtss2sd
        | Mnemonic::Vcvtss2si
        | Mnemonic::Vcvtss2usi
        | Mnemonic::Vcvttpd2dq
        | Mnemonic::Vcvttpd2qq
        | Mnemonic::Vcvttpd2udq
        | Mnemonic::Vcvttpd2uqq
        | Mnemonic::Vcvttps2dq
        | Mnemonic::Vcvttps2qq
        | Mnemonic::Vcvttps2udq
        | Mnemonic::Vcvttps2uqq
        | Mnemonic::Vcvttsd2si
        | Mnemonic::Vcvttsd2usi
        | Mnemonic::Vcvttss2si
        | Mnemonic::Vcvttss2usi
        | Mnemonic::Vcvtudq2pd
        | Mnemonic::Vcvtudq2ps
        | Mnemonic::Vcvtuqq2pd
        | Mnemonic::Vcvtuqq2ps
        | Mnemonic::Vcvtusi2sd
        | Mnemonic::Vcvtusi2ss
        | Mnemonic::Vfpclasspd
        | Mnemonic::Vfpclassps
        | Mnemonic::Vfpclasssd
        | Mnemonic::Vfpclassss
        | Mnemonic::Vp2intersectd
        | Mnemonic::Vp2intersectq
        | Mnemonic::Vpcmpb
        | Mnemonic::Vpcmpd
        | Mnemonic::Vpcmpeqb
        | Mnemonic::Vpcmpeqd
        | Mnemonic::Vpcmpeqq
        | Mnemonic::Vpcmpeqw
        | Mnemonic::Vpcmpestri
        | Mnemonic::Vpcmpestri64
        | Mnemonic::Vpcmpestrm
        | Mnemonic::Vpcmpestrm64
        | Mnemonic::Vpcmpgtb
        | Mnemonic::Vpcmpgtd
        | Mnemonic::Vpcmpgtq
        | Mnemonic::Vpcmpgtw
        | Mnemonic::Vpcmpistri
        | Mnemonic::Vpcmpistrm
        | Mnemonic::Vpcmpq
        | Mnemonic::Vpcmpub
        | Mnemonic::Vpcmpud
        | Mnemonic::Vpcmpuq
        | Mnemonic::Vpcmpuw
        | Mnemonic::Vpcmpw
        | Mnemonic::Vpcomb
        | Mnemonic::Vpcomd
        | Mnemonic::Vpcomq
        | Mnemonic::Vpcomub
        | Mnemonic::Vpcomud
        | Mnemonic::Vpcomuq
        | Mnemonic::Vpcomuw
        | Mnemonic::Vpcomw
        | Mnemonic::Vucomisd
        | Mnemonic::Vucomiss
        | Mnemonic::Vcmpph
        | Mnemonic::Vcmpsh
        | Mnemonic::Vcomish
        | Mnemonic::Vcvtdq2ph
        | Mnemonic::Vcvtpd2ph
        | Mnemonic::Vcvtph2dq
        | Mnemonic::Vcvtph2pd
        | Mnemonic::Vcvtph2psx
        | Mnemonic::Vcvtph2qq
        | Mnemonic::Vcvtph2udq
        | Mnemonic::Vcvtph2uqq
        | Mnemonic::Vcvtph2uw
        | Mnemonic::Vcvtph2w
        | Mnemonic::Vcvtps2phx
        | Mnemonic::Vcvtqq2ph
        | Mnemonic::Vcvtsd2sh
        | Mnemonic::Vcvtsh2sd
        | Mnemonic::Vcvtsh2si
        | Mnemonic::Vcvtsh2ss
        | Mnemonic::Vcvtsh2usi
        | Mnemonic::Vcvtsi2sh
        | Mnemonic::Vcvtss2sh
        | Mnemonic::Vcvttph2dq
        | Mnemonic::Vcvttph2qq
        | Mnemonic::Vcvttph2udq
        | Mnemonic::Vcvttph2uqq
        | Mnemonic::Vcvttph2uw
        | Mnemonic::Vcvttph2w
        | Mnemonic::Vcvttsh2si
        | Mnemonic::Vcvttsh2usi
        | Mnemonic::Vcvtudq2ph
        | Mnemonic::Vcvtuqq2ph
        | Mnemonic::Vcvtusi2sh
        | Mnemonic::Vcvtuw2ph
        | Mnemonic::Vcvtw2ph
        | Mnemonic::Vfpclassph
        | Mnemonic::Vfpclasssh
        | Mnemonic::Vucomish
        | Mnemonic::Vcvtfxpntdq2ps
        | Mnemonic::Vcvtfxpntpd2dq
        | Mnemonic::Vcvtfxpntpd2udq
        | Mnemonic::Vcvtfxpntps2dq
        | Mnemonic::Vcvtfxpntps2udq
        | Mnemonic::Vcvtfxpntudq2ps
        | Mnemonic::Vpcmpltd
        | Mnemonic::Vbcstnebf162ps
        | Mnemonic::Vbcstnesh2ps
        | Mnemonic::Vcvtneebf162ps
        | Mnemonic::Vcvtneeph2ps
        | Mnemonic::Vcvtneobf162ps
        | Mnemonic::Vcvtneoph2ps => OpClass::CmpCvt,
        _ => OpClass::IntArith,
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::FilterSpec;
    use super::*;

    fn decode(bytes: &[u8]) -> Instruction {
        let mut decoder = Decoder::new(64, bytes, DecoderOptions::NONE);
        let instruction = decoder.decode();
        assert!(!instruction.is_invalid(), "invalid fixture: {bytes:02x?}");
        assert!(
            !decoder.can_decode(),
            "fixture contains multiple instructions"
        );
        instruction
    }

    fn image(functions: &[&[u8]]) -> LoadedImage {
        LoadedImage {
            format: BinaryFormat::RyuJit,
            functions: functions
                .iter()
                .enumerate()
                .map(|(index, bytes)| {
                    let start_va = 0x1000 + (index as u64) * 0x1000;
                    FunctionSpan {
                        start_va,
                        end_va: start_va + bytes.len() as u64,
                        bytes: bytes.to_vec(),
                        raw_name: Some(format!("function_{index}")),
                        section_index: None,
                    }
                })
                .collect(),
            ..LoadedImage::default()
        }
    }

    fn run(functions: &[&[u8]], window: usize) -> AuditReport {
        analyze_image(
            &image(functions),
            &AuditConfig {
                fma_window: window,
                ..AuditConfig::default()
            },
        )
        .unwrap()
    }

    fn cell(
        stats: &AnalysisStats,
        width: SimdWidth,
        op: OpClass,
        mem: MemMode,
        enc: Encoding,
    ) -> u64 {
        stats.simd.tensor().get(width, op, mem, enc)
    }

    #[test]
    fn exact_encoding_and_width_include_evex_128_and_256() {
        for (bytes, enc, width) in [
            (
                &[0x62, 0xf1, 0x7c, 0x08, 0x58, 0xc1][..],
                Encoding::Evex,
                SimdWidth::W128,
            ),
            (
                &[0x62, 0xf1, 0x7c, 0x28, 0x58, 0xc1],
                Encoding::Evex,
                SimdWidth::W256,
            ),
            (
                &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1],
                Encoding::Evex,
                SimdWidth::W512,
            ),
            (
                &[0x64, 0x62, 0xf1, 0x7c, 0x48, 0x58, 0x00],
                Encoding::Evex,
                SimdWidth::W512,
            ),
            (&[0xc5, 0xf8, 0x58, 0xc1], Encoding::Vex, SimdWidth::W128),
            (
                &[0xc4, 0xe2, 0x79, 0xa8, 0xc1],
                Encoding::Vex,
                SimdWidth::W128,
            ),
            (&[0x0f, 0x58, 0xc1], Encoding::Legacy, SimdWidth::W128),
            (&[0xc5, 0xfa, 0x58, 0xc1], Encoding::Vex, SimdWidth::Scalar),
            (&[0xc5, 0xfa, 0x2c, 0xc1], Encoding::Vex, SimdWidth::Scalar),
            (
                &[0xc4, 0xe2, 0x79, 0x3d, 0xc1],
                Encoding::Vex,
                SimdWidth::W128,
            ),
            (&[0xc5, 0xfc, 0x41, 0xc9], Encoding::Vex, SimdWidth::Mask),
        ] {
            let insn = decode(bytes);
            assert_eq!(instruction_encoding(&insn), Some(enc), "{bytes:02x?}");
            assert_eq!(simd_width(&insn), Some(width), "{bytes:02x?}");
        }
        let shlx = decode(&[0xc4, 0xe2, 0x79, 0xf7, 0xc1]);
        assert_eq!(shlx.mnemonic(), Mnemonic::Shlx);
        assert_eq!(simd_width(&shlx), None);
        assert_eq!(instruction_isa(&shlx), IsaGen::V3);
    }

    #[test]
    fn joint_operation_memory_and_precision_classification() {
        use Encoding::*;
        use MemMode::*;
        use OpClass::*;
        use SimdWidth::*;
        let code = [
            0xc5, 0xf0, 0x57, 0xc9, // vxorps xmm1,xmm1,xmm1
            0xc5, 0xf8, 0x55, 0xc1, // vandnps
            0xc5, 0xf8, 0x56, 0xc1, // vorps
            0xc5, 0xf9, 0xef, 0xc0, // vpxor xmm0,xmm0,xmm0
            0xc5, 0xf8, 0x54, 0x05, 0, 0, 0, 0, // vandps [rip]
            0xc5, 0xf8, 0x28, 0xc1, // vmovaps
            0xc5, 0xf8, 0xc6, 0xc1, 0, // vshufps
            0xc5, 0xf8, 0x28, 0x44, 0x24, 0x10, // vmovaps [rsp+16]
            0xc5, 0xfc, 0x58, 0x00, // vaddps ymm [rax]
            0xc5, 0xfa, 0x58, 0xc1, // vaddss
            0xc5, 0xf8, 0x29, 0x00, // vmovaps [rax],xmm0
            0xc5, 0xf8, 0xc2, 0xc1, 0, // vcmpps
            0xc5, 0xfa, 0x2c, 0xc1, // vcvttss2si
            0x0f, 0x57, 0xc0, // xorps xmm0,xmm0
            0x0f, 0x57, 0xc1, // xorps xmm0,xmm1
            0xc5, 0xf8, 0x57, 0xc1, // vxorps xmm0,xmm0,xmm1
            0x62, 0xf1, 0x7d, 0x48, 0xef, 0xc0, // vpxord zmm0,zmm0,zmm0
            0x66, 0x0f, 0x58, 0xc1, // addpd
            0x62, 0xf5, 0x7c, 0x48, 0x58, 0xc1, // vaddph zmm0,zmm0,zmm1
        ];
        let report = run(&[&code], 8);
        let stats = &report.stats;
        assert_eq!(stats.total_instructions(), 19);
        assert_eq!(cell(stats, W128, ZeroIdiom, RegOnly, Vex), 2);
        assert_eq!(cell(stats, W128, ZeroIdiom, RegOnly, Legacy), 1);
        assert_eq!(cell(stats, W512, ZeroIdiom, RegOnly, Evex), 1);
        assert_eq!(cell(stats, W128, Logic, RegOnly, Vex), 3);
        assert_eq!(cell(stats, W128, Logic, RegOnly, Legacy), 1);
        assert_eq!(cell(stats, W128, Logic, MemLoad, Vex), 1);
        assert_eq!(cell(stats, W128, Move, RegOnly, Vex), 1);
        assert_eq!(cell(stats, W128, Move, StackSpill, Vex), 1);
        assert_eq!(cell(stats, W128, Move, MemStore, Vex), 1);
        assert_eq!(cell(stats, W128, Shuffle, RegOnly, Vex), 1);
        assert_eq!(cell(stats, W128, CmpCvt, RegOnly, Vex), 1);
        assert_eq!(cell(stats, Scalar, CmpCvt, RegOnly, Vex), 1);
        assert_eq!(cell(stats, Scalar, FpArith, RegOnly, Vex), 1);
        assert_eq!(cell(stats, W256, FpArith, MemLoad, Vex), 1);
        assert_eq!(cell(stats, W128, FpArith, RegOnly, Legacy), 1);
        assert_eq!(cell(stats, W512, FpArith, RegOnly, Evex), 1);
        assert_eq!(stats.fp_precision.count(W512, FpPrecision::F16), 1);
        assert_eq!(stats.fp_precision.count(W128, FpPrecision::F64), 1);
        assert_eq!(stats.fp_precision.lane_weighted_ops(), Some(43));
        assert_eq!(stats.fp_precision.packed_scalar_ratio(), Some(3.0));
    }

    #[test]
    fn encoded_adjacent_dependencies_match_real_register_reads() {
        let cases: &[(&[u8], bool, SimdWidth)] = &[
            (
                &[0xc5, 0xf2, 0x59, 0xc2, 0xc5, 0xfa, 0x58, 0xd8],
                true,
                SimdWidth::Scalar,
            ),
            (
                &[0xc5, 0xf2, 0x59, 0xc2, 0xc5, 0xda, 0x5c, 0xd8],
                true,
                SimdWidth::Scalar,
            ),
            (
                &[0xc5, 0xf2, 0x59, 0xc2, 0xc5, 0xda, 0x58, 0xdd],
                false,
                SimdWidth::Scalar,
            ),
            (
                &[0xc5, 0xf2, 0x59, 0xc2, 0xc5, 0xda, 0x58, 0xc5],
                false,
                SimdWidth::Scalar,
            ),
            (
                &[0xc5, 0xf2, 0x59, 0xc2, 0xc5, 0xfb, 0x58, 0xd8],
                false,
                SimdWidth::Scalar,
            ),
            (
                &[0xf3, 0x0f, 0x59, 0xc1, 0xf3, 0x0f, 0x58, 0xc2],
                true,
                SimdWidth::Scalar,
            ),
            (
                &[0xf3, 0x0f, 0x59, 0xc1, 0xf3, 0x0f, 0x58, 0xd0],
                true,
                SimdWidth::Scalar,
            ),
            (
                &[0xf3, 0x0f, 0x59, 0xc1, 0xf3, 0x0f, 0x58, 0xd3],
                false,
                SimdWidth::Scalar,
            ),
            (
                &[
                    0x62, 0xf1, 0x7c, 0x49, 0x59, 0xc1, 0x62, 0xf1, 0x7c, 0x48, 0x58, 0xd2,
                ],
                true,
                SimdWidth::W512,
            ),
            (
                &[0xc5, 0xfc, 0x59, 0xc1, 0xc5, 0xfc, 0x58, 0x00],
                true,
                SimdWidth::W256,
            ),
            (
                &[
                    0xc5, 0xf8, 0x59, 0x94, 0x24, 0, 0x10, 0, 0, 0xc5, 0xe8, 0x58, 0xda,
                ],
                true,
                SimdWidth::W128,
            ),
        ];
        for &(code, expected, width) in cases {
            let stats = run(&[code], 8).stats;
            assert_eq!(
                stats.unfused.adjacent[width as usize],
                u64::from(expected),
                "{code:02x?}"
            );
            assert_eq!(
                stats.unfused.windowed[width as usize],
                u64::from(expected),
                "{code:02x?}"
            );
        }
        let stats = run(&[&[0xc5, 0xf2, 0x59, 0xc2], &[0xc5, 0xfa, 0x58, 0xc3]], 8).stats;
        assert_eq!(stats.unfused.windowed_total(), 0, "function boundary");
    }

    #[test]
    fn windowed_fma_tracks_age_writes_control_flow_and_consumption() {
        let loads = [
            0xc5, 0xf8, 0x59, 0xc1, 0xc5, 0xf8, 0x28, 0x10, 0x8b, 0x08, 0xc5, 0xf8, 0x58, 0xd8,
        ];
        let stats = run(&[&loads], 3).stats;
        assert_eq!(stats.unfused.windowed[SimdWidth::W128 as usize], 1);
        assert_eq!(stats.unfused.adjacent_total(), 0);
        assert_eq!(run(&[&loads], 2).stats.unfused.windowed_total(), 0);
        let cases: &[(&[u8], u64, u64)] = &[
            // Alias overwrite with YMM destination.
            (
                &[
                    0xc5, 0xf8, 0x59, 0xc1, 0xc5, 0xfc, 0x28, 0xc2, 0xc5, 0xf8, 0x58, 0xd8,
                ],
                0,
                0,
            ),
            // Branch barrier.
            (
                &[0xc5, 0xf8, 0x59, 0xc1, 0x74, 0, 0xc5, 0xf8, 0x58, 0xd8],
                0,
                0,
            ),
            // NOP is excluded from totals but is a decoded intervening instruction.
            (
                &[0xc5, 0xf8, 0x59, 0xc1, 0x90, 0xc5, 0xf8, 0x58, 0xd8],
                1,
                0,
            ),
            // INT3 is a flow barrier even though omitted from totals.
            (
                &[0xc5, 0xf8, 0x59, 0xc1, 0xcc, 0xc5, 0xf8, 0x58, 0xd8],
                0,
                0,
            ),
            // VZEROUPPER does not overwrite the low XMM lanes.
            (
                &[
                    0xc5, 0xf8, 0x59, 0xc1, 0xc5, 0xf8, 0x77, 0xc5, 0xf8, 0x58, 0xd8,
                ],
                1,
                0,
            ),
            // VZEROUPPER overwrites the high YMM lanes.
            (
                &[
                    0xc5, 0xfc, 0x59, 0xc1, 0xc5, 0xf8, 0x77, 0xc5, 0xfc, 0x58, 0xd8,
                ],
                0,
                0,
            ),
            // Candidate consumed once, although both adds read the product.
            (
                &[
                    0xc5, 0xf8, 0x59, 0xc1, 0xc5, 0xf8, 0x58, 0xd8, 0xc5, 0xf8, 0x58, 0xe0,
                ],
                1,
                1,
            ),
        ];
        for &(code, windowed, adjacent) in cases {
            let stats = run(&[code], 8).stats;
            assert_eq!(stats.unfused.windowed_total(), windowed, "{code:02x?}");
            assert_eq!(stats.unfused.adjacent_total(), adjacent, "{code:02x?}");
        }
    }

    #[test]
    fn fused_counts_and_wide_masked_isa_are_independent() {
        use Encoding::*;
        use MemMode::*;
        use OpClass::*;
        use SimdWidth::*;
        let code = [
            0x62, 0xf2, 0x7d, 0x48, 0xa8, 0xc1, 0x62, 0xf2, 0x7d, 0x28, 0xa8, 0xc1, 0x62, 0xf2,
            0x7d, 0x08, 0xa9, 0xc1, 0x62, 0xf1, 0x7c, 0x48, 0x59, 0xc1, 0x62, 0xf1, 0x7c, 0x48,
            0x58, 0xc1, 0xc5, 0xf8, 0x77, 0xc5, 0xfc, 0x41, 0xc9,
        ];
        let stats = run(&[&code], 8).stats;
        assert_eq!(stats.total_instructions(), 7);
        assert_eq!(
            (
                stats.fma.scalar,
                stats.fma.w128,
                stats.fma.w256,
                stats.fma.w512
            ),
            (1, 0, 1, 1)
        );
        assert_eq!(stats.fma.by_mnemonic.get("vfmadd213ps"), Some(&2));
        assert_eq!(stats.fma.by_mnemonic.get("vfmadd213ss"), Some(&1));
        assert_eq!(stats.unfused.adjacent, [0, 0, 0, 1]);
        assert_eq!(cell(&stats, W512, FpArith, RegOnly, Evex), 3);
        assert_eq!(cell(&stats, Mask, Logic, RegOnly, Vex), 1);
        assert_eq!(stats.hazards.vzeroupper, 1);
        assert_eq!(stats.hazards.sse_avx_hazards, 0);
        assert_eq!(stats.isa.count(IsaGen::V4), 6);
    }

    #[test]
    fn whole_binary_isa_includes_gpr_and_excludes_padding() {
        let cases: &[(&[u8], IsaGen)] = &[
            (&[0x48, 0x01, 0xc8], IsaGen::V1),
            (&[0x0f, 0x58, 0xc1], IsaGen::V1),
            (&[0x66, 0x0f, 0x38, 0x00, 0xc1], IsaGen::V2),
            (&[0xf3, 0x0f, 0xb8, 0xc1], IsaGen::V2),
            (&[0xf2, 0x0f, 0x38, 0xf0, 0xc1], IsaGen::V2),
            (&[0x9f], IsaGen::V2),
            (&[0x9e], IsaGen::V2),
            (&[0xc4, 0xe2, 0x79, 0xf7, 0xc1], IsaGen::V3),
            (&[0xc4, 0xe2, 0x7b, 0xf6, 0xc1], IsaGen::V3),
            (&[0xc4, 0xe3, 0x7b, 0xf0, 0xc1, 7], IsaGen::V3),
            (&[0xf3, 0x0f, 0xbc, 0xc1], IsaGen::V3),
            (&[0xf3, 0x0f, 0xbd, 0xc1], IsaGen::V3),
            (&[0x0f, 0x38, 0xf0, 0x01], IsaGen::V3),
            (&[0xc5, 0xfc, 0x58, 0xc1], IsaGen::V3),
            (&[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1], IsaGen::V4),
            (&[0x66, 0x0f, 0x38, 0xdc, 0xc1], IsaGen::Ext),
            (&[0x62, 0xf5, 0x7c, 0x48, 0x58, 0xc1], IsaGen::Ext),
        ];
        for &(bytes, expected) in cases {
            assert_eq!(instruction_isa(&decode(bytes)), expected, "{bytes:02x?}");
        }
        let padding = [0x90, 0xd9, 0xd0, 0xf3, 0x0f, 0x1e, 0xfa, 0xcc];
        let mut spans: Vec<&[u8]> = cases.iter().map(|&(bytes, _)| bytes).collect();
        spans.push(&padding);
        let report = run(&spans, 8);
        assert_eq!(report.stats.total_instructions(), cases.len() as u64);
        assert_eq!(report.stats.isa.count(IsaGen::V1), 2);
        assert_eq!(report.stats.isa.count(IsaGen::V2), 5);
        assert_eq!(report.stats.isa.count(IsaGen::V3), 7);
        assert_eq!(report.stats.isa.count(IsaGen::V4), 1);
        assert_eq!(report.stats.isa.count(IsaGen::Ext), 2);
        assert_eq!(
            report.functions.last().unwrap().stats.total_instructions(),
            0
        );
        assert_eq!(
            report
                .stats
                .filtered_instructions(&FilterSpec::default().with_isa(IsaGen::V3)),
            7
        );
        assert_eq!(
            report.stats.filtered_instructions(
                &FilterSpec::default()
                    .with_isa(IsaGen::V3)
                    .with_op(OpClass::FpArith)
            ),
            1
        );
        assert_eq!(report.functions[0].symbol_origin, SymbolOrigin::RyuJit);
        let total_bytes: usize = spans.iter().map(|span| span.len()).sum();
        assert_eq!(report.text_bytes, total_bytes as u64);
    }

    #[test]
    fn avx_dirty_state_flows_along_branches_and_calls() {
        let cases: &[(&[u8], u64)] = &[
            (&[0xc5, 0xfc, 0x58, 0xc1, 0x0f, 0x58, 0xc1, 0xc3], 2),
            (
                &[
                    0xc5, 0xfc, 0x58, 0xc1, 0xc5, 0xf8, 0x77, 0x0f, 0x58, 0xc1, 0xc3,
                ],
                0,
            ),
            (
                &[
                    0xc5, 0xfc, 0x58, 0xc1, 0xc5, 0xfc, 0x77, 0x0f, 0x58, 0xc1, 0xc3,
                ],
                0,
            ),
            // Jump bypasses vzeroupper.
            (
                &[
                    0xc5, 0xfc, 0x58, 0xc1, 0xeb, 3, 0xc5, 0xf8, 0x77, 0x0f, 0x58, 0xc1, 0xc3,
                ],
                2,
            ),
            (
                &[
                    0xc5, 0xfc, 0x58, 0xc1, 0x74, 3, 0xc5, 0xf8, 0x77, 0x0f, 0x58, 0xc1, 0xc3,
                ],
                2,
            ),
            // Wide instruction reached via backward edge; no duplicate hazard count.
            (
                &[0x0f, 0x58, 0xc1, 0xc5, 0xfc, 0x58, 0xc1, 0x75, 0xf7, 0xc3],
                2,
            ),
            // External direct call and return; indirect call also external.
            (&[0xc5, 0xfc, 0x58, 0xc1, 0xe8, 0, 0x10, 0, 0, 0xc3], 2),
            (&[0xc5, 0xfc, 0x58, 0xc1, 0xff, 0xd0, 0xc3], 2),
            // Jump over a legacy SSE instruction (no dirty predecessor).
            (
                &[0xc5, 0xfc, 0x58, 0xc1, 0xeb, 3, 0x0f, 0x58, 0xc1, 0xc3],
                1,
            ),
            // VEX-128 instruction alone never dirties the upper halves.
            (&[0xc5, 0xf8, 0x58, 0xc1, 0x0f, 0x58, 0xc1, 0xc3], 0),
        ];
        for &(bytes, expected) in cases {
            assert_eq!(
                run(&[bytes], 8).stats.hazards.sse_avx_hazards,
                expected,
                "{bytes:02x?}"
            );
        }
        let caller = [0xc5, 0xfc, 0x58, 0xc1, 0xe8, 0xf7, 0x0f, 0, 0, 0xc3];
        let callee = [0xc3];
        let mut internal = image(&[&caller, &callee]);
        assert_eq!(
            analyze_image(&internal, &AuditConfig::default())
                .unwrap()
                .stats
                .hazards
                .sse_avx_hazards,
            1
        );
        internal.iat_thunks.insert(0x2000, "imported".into());
        assert_eq!(
            analyze_image(&internal, &AuditConfig::default())
                .unwrap()
                .stats
                .hazards
                .sse_avx_hazards,
            2
        );
    }

    #[test]
    fn expensive_and_domain_crossing_counters_use_actual_operands() {
        let code = [
            0xc5, 0xfc, 0x5e, 0xc1, // vdivps
            0xc5, 0xfc, 0x51, 0xc1, // vsqrtps
            0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88, // vgatherdps
            0xc5, 0xff, 0x7c, 0xc1, // vhaddps
            0x66, 0x0f, 0x3a, 0x40, 0xc1, 0xff, // dpps
            0x66, 0x0f, 0x6e, 0xc0, // movd from eax
            0x66, 0x0f, 0x7e, 0xc0, // movd to eax
            0x66, 0x0f, 0x3a, 0x22, 0xc0, 1, // pinsrd
            0x66, 0x0f, 0x3a, 0x16, 0xc0, 1, // pextrd
            0xc5, 0xfa, 0x2c, 0xc1, // vcvttss2si
            0xc5, 0xf8, 0x58, 0xc1, // vaddps xmm0,xmm0,xmm1
            0xc5, 0xf9, 0xfe, 0xd3, // vpaddd xmm2,xmm0,xmm3, one crossing
            0xc5, 0xe9, 0xef, 0xd2, // vpxor xmm2,xmm2,xmm2, clear domain
            0xc5, 0xe8, 0x58, 0xd3, // vaddps xmm2,xmm2,xmm3
        ];
        let stats = run(&[&code], 8).stats;
        assert_eq!(stats.hazards.div_sqrt, 2);
        assert_eq!(stats.hazards.gather_scatter, 1);
        assert_eq!(stats.hazards.horiz_ops, 2);
        assert_eq!(
            stats.fp_precision.count(SimdWidth::W128, FpPrecision::F32),
            3
        );
        assert_eq!(stats.hazards.gpr_vec_cross, 5);
        assert_eq!(stats.hazards.fp_int_cross, 1);
    }

    #[test]
    fn malformed_span_returns_addressed_error() {
        let error = analyze_image(&image(&[&[0x62]]), &AuditConfig::default()).unwrap_err();
        assert!(error.contains("0x1000"));
        assert!(error.contains("Invalid or truncated"));
    }

    #[test]
    fn native_inline_data_degrades_gracefully_and_acts_as_barrier() {
        // vmulps xmm0,xmm0,xmm1 | 0x1e (invalid in 64-bit, e.g. switch table) | vaddps xmm0,xmm0,xmm2
        let fma_split = [0xc5, 0xf8, 0x59, 0xc1, 0x1e, 0xc5, 0xf8, 0x58, 0xc2];
        // vaddps ymm0,ymm0,ymm1 | 0x07 (invalid in 64-bit) | addps xmm0,xmm1 | ret
        let avx_split = [0xc5, 0xfc, 0x58, 0xc1, 0x07, 0x0f, 0x58, 0xc1, 0xc3];
        // vaddps xmm0,xmm0,xmm1 | 0x1e (invalid) | vpaddd xmm2,xmm0,xmm3
        let domain_split = [0xc5, 0xf8, 0x58, 0xc1, 0x1e, 0xc5, 0xf9, 0xfe, 0xd3];
        for format in [BinaryFormat::Pe64, BinaryFormat::Elf, BinaryFormat::Coff] {
            let mut img = image(&[&fma_split, &avx_split, &domain_split]);
            img.format = format;
            let report = analyze_image(&img, &AuditConfig::default()).unwrap();
            assert_eq!(report.stats.total_instructions(), 7, "{format:?}");
            assert_eq!(report.stats.unfused.windowed_total(), 0, "{format:?}");
            assert_eq!(report.stats.hazards.sse_avx_hazards, 0, "{format:?}");
            assert_eq!(report.stats.hazards.fp_int_cross, 0, "{format:?}");

            // All-invalid native image still fails cleanly (AG-01).
            let mut broken = image(&[&[0x1e, 0x07, 0x62]]);
            broken.format = format;
            let err = analyze_image(&broken, &AuditConfig::default()).unwrap_err();
            assert!(
                err.contains("No valid x86-64 instructions"),
                "{format:?}: {err}"
            );
            assert!(err.contains("0x1000"), "{format:?}: {err}");
        }
    }
}
