//! Static x86-64 instruction analysis; the loader supplies non-overlapping spans.
use std::{sync::LazyLock, time::Instant};

use iced_x86::{
    Code, CpuidFeature, Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction,
    InstructionInfo, InstructionInfoFactory, InstructionInfoOptions, Mnemonic, OpAccess, OpKind,
    Register,
};
use rayon::prelude::*;

use super::model::{
    AnalysisStats, AuditConfig, AuditReport, BinaryFormat, CallAbi, Encoding, FpPrecision,
    FunctionReport, FunctionSpan, IsaGen, LoadedImage, MatchFingerprint, MemMode, OpClass,
    RegisterPressure, SimdInstruction, SimdWidth, SymbolOrigin,
};

#[path = "inspect.rs"]
pub(super) mod inspect;
#[path = "vex.rs"]
pub(super) mod vex;

/// Decode each span independently, sharing scratch storage within each Rayon job.
pub(super) fn analyze_image(
    image: &LoadedImage,
    config: &AuditConfig,
) -> Result<AuditReport, String> {
    let start = Instant::now();
    // Collect reports directly: each contains a dense SIMD tensor. Avoid
    // moving every large report into a second allocation during aggregation.
    let functions: Vec<FunctionReport> = if config.diff {
        analyze_diff_functions(image, config.fma_window)?
    } else if config.pressure {
        analyze_functions::<true>(image, config.fma_window)?
    } else {
        analyze_functions::<false>(image, config.fma_window)?
    };
    let mut stats = AnalysisStats::default();
    for function in &functions {
        stats.merge(&function.stats);
    }
    if stats.total_instructions() == 0 {
        // Native spans can include inline data. Only an entirely empty audit
        // needs the first invalid address; recover it on this cold path.
        for span in &image.functions {
            let decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
            if let Some(instr) = decoder.into_iter().find(Instruction::is_invalid) {
                return Err(format!(
                    "No valid x86-64 instructions decoded (first invalid instruction at {:#x} in function {:#x})",
                    instr.ip(),
                    span.start_va
                ));
            }
        }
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

fn analyze_functions<const PRESSURE: bool>(
    image: &LoadedImage,
    window: usize,
) -> Result<Vec<FunctionReport>, String> {
    image
        .functions
        .par_iter()
        .map_init(Worker::new, |worker, span| {
            worker.analyze::<PRESSURE>(image, span, window)
        })
        .collect()
}

// Keep fingerprint collection out of the ordinary parallel decode path.
#[inline(never)]
fn analyze_diff_functions(
    image: &LoadedImage,
    window: usize,
) -> Result<Vec<FunctionReport>, String> {
    image
        .functions
        .par_iter()
        .map_init(Worker::new, |worker, span| {
            worker.analyze_impl::<true, true>(image, span, window)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct MulDef {
    index: usize,
    width: SimdWidth,
    precision: FpPrecision,
}

// The summary reuses payloads across functions. Only slots in valid can be
// read, and only valid bits of wide describe the current payloads.
struct MulDefs {
    slots: [MulDef; 32],
    valid: u32,
    wide: u32,
}

impl Default for MulDefs {
    fn default() -> Self {
        Self {
            slots: [MulDef {
                index: 0,
                width: SimdWidth::Scalar,
                precision: FpPrecision::F32,
            }; 32],
            valid: 0,
            wide: 0,
        }
    }
}

// The inspector keeps its local optional slots and shares operand matching
// and consumption with the summary's masked slots.
trait MulDefSlots {
    fn get(&self, number: usize) -> Option<MulDef>;
    fn consume(&mut self, number: usize);
}

impl MulDefSlots for [Option<MulDef>; 32] {
    fn get(&self, number: usize) -> Option<MulDef> {
        self[number]
    }

    fn consume(&mut self, number: usize) {
        self[number] = None;
    }
}

impl MulDefSlots for MulDefs {
    fn get(&self, number: usize) -> Option<MulDef> {
        (self.valid & (1 << number) != 0).then(|| self.slots[number])
    }

    fn consume(&mut self, number: usize) {
        self.valid &= !(1 << number);
    }
}

impl MulDefs {
    fn insert(&mut self, number: usize, def: MulDef) {
        let bit = 1 << number;
        self.slots[number] = def;
        self.valid |= bit;
        self.wide &= !bit;
        if matches!(def.width, SimdWidth::W256 | SimdWidth::W512) {
            self.wide |= bit;
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Domain {
    Fp,
    Int,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FmaKind {
    None,
    Fused,
    Multiply,
    AddSub,
}

const DIV_SQRT: u8 = 1;
const GATHER_SCATTER: u8 = 2;
const HORIZONTAL: u8 = 4;
const GPR_VEC_TRANSFER: u8 = 8;

#[derive(Clone, Copy)]
struct SimdMetadata {
    precision: Option<FpPrecision>,
    op: OpClass,
    fma: FmaKind,
    read_domain: Option<Domain>,
    write_domain: Option<Domain>,
    scalar: bool,
    vector_xor: bool,
    domain_copy: bool,
    expensive: u8,
}

impl SimdMetadata {
    fn new(mn: Mnemonic) -> Self {
        let precision = fp_precision(mn);
        let op = classify_mnemonic(mn, precision);
        let (read_domain, write_domain) = match op {
            OpClass::FpArith => (Some(Domain::Fp), Some(Domain::Fp)),
            OpClass::IntArith => (Some(Domain::Int), Some(Domain::Int)),
            OpClass::CmpCvt if is_fp_to_int(mn) => (Some(Domain::Fp), Some(Domain::Int)),
            OpClass::CmpCvt if is_int_to_fp(mn) => (Some(Domain::Int), Some(Domain::Fp)),
            OpClass::Logic => {
                let domain = logic_domain(mn);
                (domain, domain)
            }
            _ => (None, None),
        };
        let fma = if is_fma(mn) {
            FmaKind::Fused
        } else if is_mul(mn) {
            FmaKind::Multiply
        } else if is_add_sub(mn) {
            FmaKind::AddSub
        } else {
            FmaKind::None
        };
        let expensive = u8::from(is_div_sqrt(mn)) * DIV_SQRT
            + u8::from(is_gather_scatter(mn)) * GATHER_SCATTER
            + u8::from(is_horizontal(mn)) * HORIZONTAL
            + u8::from(is_gpr_vec_transfer(mn)) * GPR_VEC_TRANSFER;
        Self {
            precision,
            op,
            fma,
            read_domain,
            write_domain,
            scalar: is_scalar(mn),
            vector_xor: is_vector_xor(mn),
            domain_copy: domain_copy_mnemonic(mn),
            expensive,
        }
    }

    fn zero_idiom(self, instr: &Instruction) -> bool {
        self.vector_xor && xor_sources_equal(instr)
    }

    fn classify(self, instr: &Instruction) -> OpClass {
        if self.zero_idiom(instr) {
            OpClass::ZeroIdiom
        } else {
            self.op
        }
    }
}

#[derive(Clone, Copy)]
struct InstructionMetadata {
    isa: IsaGen,
    encoding: Option<Encoding>,
    flow: FlowControl,
    padding: bool,
    save_restore: bool,
    lane_clear: Option<LaneClear>,
    simd: SimdMetadata,
}

#[derive(Clone, Copy)]
enum LaneClear {
    Upper,
    All,
}

// iced's Code and Mnemonic values are dense and ordered by discriminant.
// Classify each mnemonic once, then pair it with the exact opcode ISA.
static INSTRUCTION_METADATA: LazyLock<Box<[InstructionMetadata]>> = LazyLock::new(|| {
    let mnemonics: Vec<_> = Mnemonic::values().map(SimdMetadata::new).collect();
    Code::values()
        .map(|code| {
            let mnemonic = code.mnemonic();
            let simd = mnemonics[mnemonic as usize];
            InstructionMetadata {
                isa: classify_isa(code),
                encoding: tensor_encoding(code.encoding()),
                flow: code.flow_control(),
                padding: is_padding(mnemonic),
                save_restore: code.is_save_restore_instruction(),
                lane_clear: match mnemonic {
                    Mnemonic::Vzeroupper => Some(LaneClear::Upper),
                    Mnemonic::Vzeroall => Some(LaneClear::All),
                    _ => None,
                },
                simd,
            }
        })
        .collect()
});

#[derive(Default)]
struct VectorState {
    mul_defs: MulDefs,
    fp_domains: u32,
    int_domains: u32,
}

struct Worker {
    factory: InstructionInfoFactory,
    instructions: Vec<Instruction>,
    effects: Vec<(u64, u64)>,
    vectors: VectorState,
    metadata: &'static [InstructionMetadata],
    register_masks: &'static RegisterTable,
}

impl Worker {
    fn new() -> Self {
        Self {
            factory: InstructionInfoFactory::new(),
            instructions: Vec::new(),
            effects: Vec::new(),
            vectors: VectorState::default(),
            // Workers are constructed inside the measured analysis.
            metadata: &INSTRUCTION_METADATA,
            register_masks: &REGISTER_MASKS,
        }
    }

    fn analyze<const PRESSURE: bool>(
        &mut self,
        image: &LoadedImage,
        span: &FunctionSpan,
        window: usize,
    ) -> Result<FunctionReport, String> {
        self.analyze_impl::<PRESSURE, false>(image, span, window)
    }

    fn analyze_impl<const PRESSURE: bool, const DIFF: bool>(
        &mut self,
        image: &LoadedImage,
        span: &FunctionSpan,
        window: usize,
    ) -> Result<FunctionReport, String> {
        // Native PE64/ELF/COFF .text spans can legitimately embed inline switch
        // jump tables and byte lookup tables (e.g., MSVC/CRT codegen). Degrade
        // gracefully on invalid bytes in native images while keeping strict
        // validation for pre-parsed RyuJIT dumps and unknown formats.
        let allow_inline_data = matches!(
            image.format,
            BinaryFormat::Pe64 | BinaryFormat::Elf | BinaryFormat::Coff
        );
        self.instructions.clear();
        let mut decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if instr.is_invalid() && !allow_inline_data {
                return Err(format!(
                    "Invalid or truncated x86-64 instruction at {:#x} in function {:#x}",
                    instr.ip(),
                    span.start_va
                ));
            }
            self.instructions.push(instr);
        }
        let detect_saves = !PRESSURE
            && image.abi == CallAbi::Win64
            && may_save_nonvolatile_xmm(&self.instructions);
        let mut blocks = Vec::new();
        let mut save_sites = Vec::new();
        let mut pressure = RegisterPressure::default();
        let clobbers = if PRESSURE {
            call_clobbers(image.abi)
        } else {
            0
        };
        let mut excluded = 0;
        let mut loop_count = 0;
        if PRESSURE {
            blocks = basic_blocks(&self.instructions, true);
            if DIFF {
                loop_count = mark_loops_impl::<true>(&mut blocks);
            } else {
                mark_loops(&mut blocks);
            }
            let (sites, gpr, xmm, frame) =
                callee_save_sites(&self.instructions, &blocks, image.abi);
            save_sites = sites;
            pressure.nv_gpr_used = gpr.count_ones() as u8;
            pressure.nv_xmm_used = xmm.count_ones() as u8;
            excluded = if frame {
                register_bit(Register::RBP)
            } else {
                0
            };
            self.effects.clear();
            self.effects.resize(self.instructions.len(), (0, 0));
        }
        if detect_saves {
            blocks = basic_blocks(&self.instructions, true);
            save_sites = callee_save_sites(&self.instructions, &blocks, image.abi).0;
        }
        let mut has_wide_avx = false;
        let mut stats = AnalysisStats::default();
        let vectors = &mut self.vectors;
        vectors.clear();
        for (position, instr) in self.instructions.iter().enumerate() {
            if instr.is_invalid() {
                vectors.clear();
                continue;
            }
            let metadata = &self.metadata[instr.code() as usize];
            let flow = metadata.flow;
            if flow != FlowControl::Next {
                vectors.clear();
            }
            if metadata.padding {
                continue;
            }
            let width = operand_width(instr, metadata.simd.scalar);
            if let (Some(width), Some(enc)) = (width, metadata.encoding) {
                let info = self.factory.info(instr);
                let op = metadata.simd.classify(instr);
                let simd = SimdInstruction {
                    width,
                    op,
                    mem: if save_sites.get(position).copied().unwrap_or(false) {
                        if instr.op0_kind() == OpKind::Memory {
                            MemMode::MemStore
                        } else {
                            MemMode::MemLoad
                        }
                    } else {
                        memory_mode(info)
                    },
                    enc,
                    precision: metadata.simd.precision,
                };
                has_wide_avx |= matches!(enc, Encoding::Vex | Encoding::Evex)
                    && matches!(width, SimdWidth::W256 | SimdWidth::W512);
                let effects = register_effects::<PRESSURE, true>(info, self.register_masks);
                if PRESSURE {
                    self.effects[position] = instruction_liveness(
                        instr,
                        &effects,
                        flow,
                        clobbers,
                        excluded,
                        op == OpClass::ZeroIdiom,
                    );
                    if simd.mem == MemMode::StackSpill && explicit_stack_access(instr) {
                        record_spill(&mut pressure, op);
                    }
                }
                stats.record_instruction(metadata.isa, Some(simd));
                vectors.record(
                    instr,
                    SimdSite {
                        info,
                        width,
                        op,
                        metadata: metadata.simd,
                    },
                    &mut stats,
                    &effects,
                    position,
                    window,
                );
                if metadata.simd.expensive != 0 {
                    record_expensive(instr, &mut stats, metadata.simd.expensive);
                }
            } else {
                stats.isa.record(metadata.isa);
                if PRESSURE && !matches!(metadata.lane_clear, Some(LaneClear::Upper)) {
                    let stack_access = !save_sites[position] && explicit_stack_access(instr);
                    let options = if stack_access {
                        InstructionInfoOptions::NONE
                    } else {
                        InstructionInfoOptions::NO_MEMORY_USAGE
                    };
                    let info = self.factory.info_options(instr, options);
                    let effects = register_effects::<true, false>(info, self.register_masks);
                    self.effects[position] = instruction_liveness(
                        instr,
                        &effects,
                        flow,
                        clobbers,
                        excluded,
                        metadata.simd.zero_idiom(instr),
                    );
                    if stack_access
                        && memory_mode(info) == MemMode::StackSpill
                        && let Some(op) = scalar_stack_op(instr)
                    {
                        record_spill(&mut pressure, op);
                    }
                }
                // Unsupported encodings still may overwrite an XMM/YMM/ZMM
                // alias. State cannot survive an unclassified vector write.
                if width.is_some() || metadata.save_restore {
                    vectors.clear();
                }
            }
            match metadata.lane_clear {
                Some(LaneClear::Upper) => {
                    stats.hazards.vzeroupper += 1;
                    vectors.mul_defs.valid &= !vectors.mul_defs.wide;
                }
                Some(LaneClear::All) => {
                    stats.hazards.vzeroall += 1;
                    vectors.clear();
                }
                None => {}
            }
        }
        let pressure = (PRESSURE && stats.total_instructions() != 0).then(|| {
            register_pressure(&self.effects, &blocks, &mut pressure);
            pressure
        });
        if has_wide_avx {
            if !PRESSURE && !detect_saves {
                blocks = basic_blocks(&self.instructions, false);
            }
            stats.hazards.sse_avx_hazards =
                avx_hazards(&self.instructions, &blocks, image, self.metadata);
        }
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
        // Only the diff specialization counts loop headers and hashes anchors.
        // Reuse its pressure CFG without adding state to ordinary Rayon workers.
        let fingerprint = DIFF.then(|| {
            match_fingerprint(
                &self.instructions,
                image,
                &mut self.factory,
                blocks.len(),
                loop_count,
                stats.total_instructions(),
            )
        });
        Ok(FunctionReport {
            start_va: span.start_va,
            end_va: span.end_va,
            full_name: raw_name.clone(),
            short_name: raw_name.clone(),
            raw_name,
            symbol_origin,
            stats,
            pressure,
            fingerprint,
            ..FunctionReport::default()
        })
    }
}

/// Half-open instruction range. Only decoded, intra-function targets are edges;
/// indirect jumps and invalid inline data do not invent successors.
#[derive(Debug)]
struct BasicBlock {
    start: usize,
    end: usize,
    successors: [Option<usize>; 2],
    predecessors: Vec<usize>,
    loop_depth: usize,
}

fn basic_blocks(instructions: &[Instruction], need_predecessors: bool) -> Vec<BasicBlock> {
    if instructions.is_empty() {
        return Vec::new();
    }
    let target_index = |instr: &Instruction| {
        instructions
            .binary_search_by_key(&instr.near_branch_target(), Instruction::ip)
            .ok()
    };
    let mut leaders = vec![false; instructions.len()];
    leaders[0] = true;
    for (index, instr) in instructions.iter().enumerate() {
        let flow = instr.flow_control();
        if matches!(
            flow,
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) && let Some(target) = target_index(instr)
        {
            leaders[target] = true;
        }
        if (flow != FlowControl::Next || instr.is_invalid()) && index + 1 < leaders.len() {
            leaders[index + 1] = true;
        }
    }
    let mut blocks = Vec::<BasicBlock>::new();
    for (start, leader) in leaders.into_iter().enumerate() {
        if leader {
            if let Some(previous) = blocks.last_mut() {
                previous.end = start;
            }
            blocks.push(BasicBlock {
                start,
                end: instructions.len(),
                successors: [None; 2],
                predecessors: Vec::new(),
                loop_depth: 0,
            });
        }
    }
    for index in 0..blocks.len() {
        let instr = &instructions[blocks[index].end - 1];
        let flow = instr.flow_control();
        let mut successors = [None; 2];
        if !instr.is_invalid() {
            if matches!(
                flow,
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            ) && let Some(target) = target_index(instr)
            {
                successors[0] = blocks.binary_search_by_key(&target, |b| b.start).ok();
            }
            if matches!(
                flow,
                FlowControl::Next
                    | FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::ConditionalBranch
            ) && index + 1 < blocks.len()
                && successors[0] != Some(index + 1)
            {
                successors[1] = Some(index + 1);
            }
        }
        blocks[index].successors = successors;
        if need_predecessors {
            for successor in successors.into_iter().flatten() {
                blocks[successor].predecessors.push(index);
            }
        }
    }
    blocks
}

fn mark_loops(blocks: &mut [BasicBlock]) {
    mark_loops_impl::<false>(blocks);
}

fn mark_loops_impl<const COUNT: bool>(blocks: &mut [BasicBlock]) -> usize {
    let n = blocks.len();
    if n == 0 {
        return 0;
    }
    if n > 512 {
        // Bounded-cost approximation for enormous functions: one interval per
        // backward target, coalescing multiple latches of the same header.
        let mut tails = vec![None; n];
        for (tail, block) in blocks.iter().enumerate() {
            for head in block
                .successors
                .into_iter()
                .flatten()
                .filter(|&h| h <= tail)
            {
                // A fallthrough is always forward, so only branch edges qualify.
                tails[head] = Some(tails[head].unwrap_or(tail).max(tail));
            }
        }
        let mut ends = vec![0usize; n + 1];
        let mut depth = 0;
        let mut loop_count = 0;
        for (index, block) in blocks.iter_mut().enumerate() {
            depth -= ends[index];
            if let Some(tail) = tails[index] {
                if COUNT {
                    loop_count += 1;
                }
                depth += 1;
                ends[tail + 1] += 1;
            }
            block.loop_depth = depth;
        }
        return loop_count;
    }
    if !blocks
        .iter()
        .enumerate()
        .any(|(i, b)| b.successors.into_iter().flatten().any(|s| s <= i))
    {
        return 0;
    }
    // Each disconnected region has its own synthetic entry. This makes static
    // coverage independent of whether the loader could recover all callers.
    let mut roots = vec![false; n];
    let mut component = vec![usize::MAX; n];
    let mut stack = Vec::new();
    for root in 0..n {
        if component[root] != usize::MAX {
            continue;
        }
        roots[root] = true;
        stack.push(root);
        while let Some(i) = stack.pop() {
            if component[i] == usize::MAX {
                component[i] = root;
                stack.extend(blocks[i].successors.into_iter().flatten());
            }
        }
    }
    let singleton = |i: usize| {
        let mut bits = [0u64; 8];
        bits[i / 64] = 1 << (i % 64);
        bits
    };
    let contains = |bits: &[u64; 8], i: usize| bits[i / 64] & (1 << (i % 64)) != 0;
    let mut dom: Vec<_> = (0..n)
        .map(|i| {
            if roots[i] {
                singleton(i)
            } else {
                [u64::MAX; 8]
            }
        })
        .collect();
    loop {
        let mut changed = false;
        for (i, block) in blocks.iter().enumerate() {
            if roots[i] {
                continue;
            }
            let mut next = [u64::MAX; 8];
            for &p in block
                .predecessors
                .iter()
                .filter(|&&p| component[p] == component[i])
            {
                for (word, pred) in next.iter_mut().zip(dom[p]) {
                    *word &= pred;
                }
            }
            next[i / 64] |= 1 << (i % 64);
            changed |= next != dom[i];
            dom[i] = next;
        }
        if !changed {
            break;
        }
    }
    // Union the natural loops of every latch targeting the same header.
    let mut loop_count = 0;
    for head in 0..n {
        stack.clear();
        stack.extend(
            blocks[head]
                .predecessors
                .iter()
                .copied()
                .filter(|&p| contains(&dom[p], head)),
        );
        if stack.is_empty() {
            continue;
        }
        if COUNT {
            loop_count += 1;
        }
        let mut members = singleton(head);
        while let Some(i) = stack.pop() {
            if contains(&members, i) || !contains(&dom[i], head) {
                continue;
            }
            members[i / 64] |= 1 << (i % 64);
            stack.extend(blocks[i].predecessors.iter().copied());
        }
        for (i, block) in blocks.iter_mut().enumerate() {
            block.loop_depth += usize::from(contains(&members, i));
        }
    }
    loop_count
}

/// Hash content rather than VAs so relocation and image-base changes do not
/// alter the matching evidence. Keep integer SIMD masks as FP-kernel anchors.
fn match_fingerprint(
    instructions: &[Instruction],
    image: &LoadedImage,
    factory: &mut InstructionInfoFactory,
    bb_count: usize,
    loop_count: usize,
    insn_count: u64,
) -> MatchFingerprint {
    let mut result = MatchFingerprint {
        bb_count: bb_count as u64,
        loop_count: loop_count as u64,
        insn_count,
        ..MatchFingerprint::default()
    };
    for instr in instructions.iter().filter(|i| !i.is_invalid()) {
        let flow = instr.flow_control();
        if matches!(flow, FlowControl::Call | FlowControl::IndirectCall) {
            result.call_count += 1;
            let target = if flow == FlowControl::Call
                && matches!(
                    instr.op0_kind(),
                    OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                ) {
                Some(instr.near_branch_target())
            } else if instr.is_ip_rel_memory_operand() {
                Some(instr.ip_rel_memory_address())
            } else {
                None
            };
            if let Some(name) = target.and_then(|va| image.iat_thunks.get(&va)) {
                result.iat_calls.insert(name.clone());
            }
        }
        if !instr.is_ip_rel_memory_operand() {
            continue;
        }
        let va = instr.ip_rel_memory_address();
        let memory = instr.memory_size();
        let size = memory.size();
        let string_hash = image.rdata_strings.get(&va);
        let fp_memory = matches!(
            memory.element_type(),
            iced_x86::MemorySize::Float32 | iced_x86::MemorySize::Float64
        );
        let constant_load = matches!(size, 4 | 8 | 16)
            && (fp_memory || simd_width(instr).is_some_and(|width| width != SimdWidth::Mask));
        if string_hash.is_none() && !constant_load {
            continue;
        }
        let info = factory.info(instr);
        let load = (0..instr.op_count())
            .any(|i| instr.op_kind(i) == OpKind::Memory && reads(info.op_access(i)));
        if let Some(&hash) = string_hash
            && ((load && !fp_memory) || instr.mnemonic() == Mnemonic::Lea)
        {
            result.rdata_string_hashes.insert(hash);
        }
        if !constant_load || !load {
            continue;
        }
        if let Some((&base, bytes)) = image.rdata_bytes.range(..=va).next_back()
            && let Ok(offset) = usize::try_from(va - base)
            && let Some(end) = offset.checked_add(size)
            && let Some(data) = bytes.get(offset..end)
        {
            let hash = data.iter().fold(0xcbf29ce484222325u64, |hash, &byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
            });
            result.fp_const_hashes.insert(hash);
        }
    }
    result
}

const GPR_MASK: u64 = 0xffff;
const VEC_MASK: u64 = 0xffff_ffff << 16;
const OPMASK_MASK: u64 = 0xff << 48;

#[derive(Clone, Copy, Default)]
struct RegisterMasks {
    bits: u64,
    full_def: u64,
}

type RegisterTable = [RegisterMasks; 256];

static REGISTER_MASKS: LazyLock<RegisterTable> = LazyLock::new(|| {
    let mut table = [RegisterMasks::default(); 256];
    for reg in Register::values() {
        let bits = classify_register(reg);
        table[reg as usize] = RegisterMasks {
            bits,
            full_def: if reg.is_gpr8() || reg.is_gpr16() {
                0
            } else {
                bits
            },
        };
    }
    table
});

fn register_bit(reg: Register) -> u64 {
    REGISTER_MASKS[reg as usize].bits
}

fn classify_register(reg: Register) -> u64 {
    let reg = reg.full_register();
    if reg.is_gpr() {
        if reg == Register::RSP {
            0
        } else {
            1 << reg.number()
        }
    } else if reg.is_vector_register() {
        1 << (16 + reg.number())
    } else if reg.is_k() {
        1 << (48 + reg.number())
    } else {
        0
    }
}

fn callee_saved_gpr(abi: CallAbi) -> u64 {
    let common = register_bit(Register::RBX)
        | register_bit(Register::RBP)
        | register_bit(Register::R12)
        | register_bit(Register::R13)
        | register_bit(Register::R14)
        | register_bit(Register::R15);
    match abi {
        CallAbi::Win64 => common | register_bit(Register::RSI) | register_bit(Register::RDI),
        CallAbi::SysV => common,
        CallAbi::Unknown => 0,
    }
}

fn call_clobbers(abi: CallAbi) -> u64 {
    // With no ABI information kill only registers volatile under both ABIs.
    let saved = callee_saved_gpr(if abi == CallAbi::Unknown {
        CallAbi::Win64
    } else {
        abi
    });
    let vec = if abi == CallAbi::SysV {
        VEC_MASK
    } else {
        VEC_MASK & !(0x3ff << 22)
    };
    (GPR_MASK & !saved & !register_bit(Register::RSP)) | vec | OPMASK_MASK
}

fn gpr_zero_idiom(instr: &Instruction) -> bool {
    instr.mnemonic() == Mnemonic::Xor
        && instr.op_count() == 2
        && instr.op0_kind() == OpKind::Register
        && instr.op1_kind() == OpKind::Register
        && instr.op0_register().is_gpr()
        && instr.op0_register() == instr.op1_register()
}

#[derive(Default)]
struct RegisterEffects {
    uses: u64,
    defs: u64,
    vector_writes: u64,
}

// Domain tracking invalidates on possible writes. Liveness kills only on
// definite whole-register writes, so keep the two masks distinct.
fn register_effects<const PRESSURE: bool, const VECTOR: bool>(
    info: &InstructionInfo,
    masks: &RegisterTable,
) -> RegisterEffects {
    let mut effects = RegisterEffects::default();
    for reg in info.used_registers() {
        let access = reg.access();
        let masks = &masks[reg.register() as usize];
        let bits = if PRESSURE {
            masks.bits
        } else {
            masks.bits & VEC_MASK
        };
        if reads(access) {
            effects.uses |= bits;
        }
        if VECTOR && writes(access) {
            effects.vector_writes |= bits & VEC_MASK;
        }
        if PRESSURE && matches!(access, OpAccess::Write | OpAccess::ReadWrite) {
            effects.defs |= masks.full_def;
        }
    }
    effects
}

fn instruction_liveness(
    instr: &Instruction,
    effects: &RegisterEffects,
    flow: FlowControl,
    clobbers: u64,
    excluded: u64,
    vector_zero: bool,
) -> (u64, u64) {
    // At whole-register granularity VZEROUPPER leaves the low XMM value
    // untouched. Iced reports partial read/writes; treating those as sixteen
    // whole live inputs would invent pressure at every AVX/SSE boundary.
    if instr.mnemonic() == Mnemonic::Vzeroupper {
        return (0, 0);
    }
    let mut uses = effects.uses;
    let mut defs = effects.defs;
    if (vector_zero && (!instr.has_op_mask() || instr.zeroing_masking())) || gpr_zero_idiom(instr) {
        // Explicit mask input remains live on EVEX zero-masked idioms.
        uses &= OPMASK_MASK;
        defs |= REGISTER_MASKS[instr.op0_register() as usize].full_def;
    }
    if matches!(flow, FlowControl::Call | FlowControl::IndirectCall) {
        defs |= clobbers;
    }
    (uses & !excluded, defs & !excluded)
}

fn frame_setup(instr: &Instruction) -> bool {
    instr.op0_kind() == OpKind::Register
        && instr.op0_register() == Register::RBP
        && ((instr.mnemonic() == Mnemonic::Mov
            && instr.op1_kind() == OpKind::Register
            && instr.op1_register() == Register::RSP)
            || (instr.mnemonic() == Mnemonic::Lea
                && instr.op1_kind() == OpKind::Memory
                && instr.memory_base() == Register::RSP
                && instr.memory_index() == Register::None))
}

// The detector only considers stores in the entry block and the immediate
// fallthrough after a possible __chkstk call. Scan those prefixes without a CFG.
fn may_save_nonvolatile_xmm(instructions: &[Instruction]) -> bool {
    let is_candidate = |instr: &Instruction| {
        instr.op0_kind() == OpKind::Memory
            && matches!(instr.memory_base(), Register::RSP | Register::RBP)
            && xmm_save_restore(instr, true).is_some()
    };
    let mut remaining = instructions.iter();
    while let Some(instr) = remaining.next() {
        match instr.flow_control() {
            FlowControl::Next if !instr.is_invalid() => {
                if is_candidate(instr) {
                    return true;
                }
            }
            FlowControl::Call if remaining.as_slice().first().is_some_and(is_sub_rsp_rax) => {
                return remaining
                    .take_while(|instr| {
                        !instr.is_invalid() && instr.flow_control() == FlowControl::Next
                    })
                    .any(is_candidate);
            }
            _ => break,
        }
    }
    false
}

fn xmm_save_restore(instr: &Instruction, save: bool) -> Option<(Register, Register, i64)> {
    let (mem, reg) = if save { (0, 1) } else { (1, 0) };
    let r = instr.op_register(reg);
    if instr.op_kind(mem) != OpKind::Memory
        || instr.op_kind(reg) != OpKind::Register
        || !r.is_xmm()
        || !(6..16).contains(&r.number())
        || !matches!(
            instr.mnemonic(),
            Mnemonic::Movaps
                | Mnemonic::Movups
                | Mnemonic::Movdqa
                | Mnemonic::Movdqu
                | Mnemonic::Vmovaps
                | Mnemonic::Vmovups
                | Mnemonic::Vmovdqa
                | Mnemonic::Vmovdqu
                | Mnemonic::Vmovdqa32
                | Mnemonic::Vmovdqa64
                | Mnemonic::Vmovdqu32
                | Mnemonic::Vmovdqu64
        )
        || instr.op_count() != 2
        || instr.has_op_mask()
        || !matches!(instr.memory_base(), Register::RSP | Register::RBP)
        || instr.memory_index() != Register::None
        || matches!(instr.segment_prefix(), Register::FS | Register::GS)
    {
        return None;
    }
    Some((r, instr.memory_base(), instr.memory_displacement64() as i64))
}

fn is_sub_rsp_rax(instr: &Instruction) -> bool {
    instr.mnemonic() == Mnemonic::Sub
        && instr.op_count() == 2
        && instr.op0_kind() == OpKind::Register
        && instr.op0_register() == Register::RSP
        && instr.op1_kind() == OpKind::Register
        && instr.op1_register() == Register::RAX
}

fn mov_rax_imm(instr: &Instruction) -> Option<i64> {
    if instr.mnemonic() == Mnemonic::Mov
        && instr.op_count() == 2
        && instr.op0_kind() == OpKind::Register
        && matches!(instr.op0_register(), Register::EAX | Register::RAX)
        && matches!(
            instr.op1_kind(),
            OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
        )
    {
        let value = instr.immediate(1) as i64;
        (value > 0).then_some(value)
    } else {
        None
    }
}

/// A proven additive RSP change, including zero. None means no known
/// adjustment; instruction-info writes distinguish no write from an unknown one.
fn stack_adjust(instr: &Instruction) -> Option<i64> {
    if instr.op0_kind() == OpKind::Register && instr.op0_register() == Register::RSP {
        match instr.mnemonic() {
            Mnemonic::Add | Mnemonic::Sub
                if matches!(
                    instr.op1_kind(),
                    OpKind::Immediate8to64 | OpKind::Immediate32to64
                ) =>
            {
                let delta = instr.immediate(1) as i64;
                return Some(if instr.mnemonic() == Mnemonic::Sub {
                    delta.wrapping_neg()
                } else {
                    delta
                });
            }
            Mnemonic::Lea
                if instr.memory_base() == Register::RSP
                    && instr.memory_index() == Register::None =>
            {
                return Some(instr.memory_displacement64() as i64);
            }
            _ => {}
        }
    }
    // These instructions replace the stack coordinate rather than simply
    // incrementing it (including a partial SP destination).
    if instr.mnemonic() == Mnemonic::Enter
        || (instr.mnemonic() == Mnemonic::Pop
            && instr.op0_kind() == OpKind::Register
            && instr.op0_register().full_register() == Register::RSP)
    {
        return None;
    }
    let increment = i64::from(instr.stack_pointer_increment());
    (increment != 0).then_some(increment)
}

const WRITES_SP: u8 = 1;
const WRITES_BP: u8 = 2;
const WRITES_AX: u8 = 4;
const UNCHECKED: u8 = 8;

struct StackWrites {
    flags: Vec<u8>,
    factory: InstructionInfoFactory,
}

impl StackWrites {
    fn new(len: usize) -> Self {
        Self {
            flags: vec![UNCHECKED; len],
            factory: InstructionInfoFactory::new(),
        }
    }

    fn at(&mut self, index: usize, instr: &Instruction) -> u8 {
        let flags = &mut self.flags[index];
        if *flags == UNCHECKED {
            let info = self
                .factory
                .info_options(instr, InstructionInfoOptions::NO_MEMORY_USAGE);
            *flags = 0;
            // Use iced's exact register effects, including implicit and
            // conditional writes and partial aliases.
            for used in info
                .used_registers()
                .iter()
                .filter(|used| writes(used.access()))
            {
                *flags |= match used.register().full_register() {
                    Register::RSP => WRITES_SP,
                    Register::RBP => WRITES_BP,
                    Register::RAX => WRITES_AX,
                    _ => 0,
                };
            }
        }
        *flags
    }
}

/// Stack offsets relative to the function's entry RSP. Unknown values stay
/// unknown at joins; a frame-pointer reset can recover a known stack offset.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct StackState {
    sp: Option<i64>,
    bp: Option<i64>,
    /// Immediate allocation size loaded into EAX/RAX for a Win64 `__chkstk` probe.
    chkstk_size: Option<i64>,
    /// True only on the single fallthrough instruction immediately after a direct `Call`.
    after_chkstk_call: bool,
}

impl StackState {
    const ENTRY: Self = Self {
        sp: Some(0),
        bp: None,
        chkstk_size: None,
        after_chkstk_call: false,
    };

    fn base_coord(self, base: Register) -> Option<i64> {
        match base {
            Register::RSP => self.sp,
            Register::RBP => self.bp,
            _ => None,
        }
    }

    fn join(self, other: Self) -> Self {
        let same_probe = self.chkstk_size == other.chkstk_size;
        Self {
            sp: if self.sp == other.sp { self.sp } else { None },
            bp: if self.bp == other.bp { self.bp } else { None },
            chkstk_size: if same_probe { self.chkstk_size } else { None },
            after_chkstk_call: same_probe && self.after_chkstk_call && other.after_chkstk_call,
        }
    }

    fn step(&mut self, instr: &Instruction, index: usize, stack_writes: &mut StackWrites) {
        if instr.is_invalid() {
            self.sp = None;
            self.bp = None;
            self.chkstk_size = None;
            self.after_chkstk_call = false;
            return;
        }
        // A call's return address is balanced by the callee on the local
        // fallthrough edge. RBP is nonvolatile under both supported ABIs.
        // Win64 `__chkstk` preserves RAX across the probe call so the
        // immediately following `sub rsp, rax` subtracts the proven size.
        match instr.flow_control() {
            FlowControl::Call => {
                self.after_chkstk_call = self.chkstk_size.is_some();
                return;
            }
            FlowControl::IndirectCall => {
                self.chkstk_size = None;
                self.after_chkstk_call = false;
                return;
            }
            _ => {}
        }
        let was_after_chkstk = self.after_chkstk_call;
        self.after_chkstk_call = false;
        if was_after_chkstk
            && is_sub_rsp_rax(instr)
            && let Some(size) = self.chkstk_size.take()
        {
            self.sp = self.sp.map(|sp| sp.wrapping_sub(size));
            return;
        }
        if was_after_chkstk {
            self.chkstk_size = None;
        }
        if let Some(size) = mov_rax_imm(instr) {
            self.chkstk_size = Some(size);
            return;
        }
        if frame_setup(instr) {
            let delta = if instr.mnemonic() == Mnemonic::Lea {
                instr.memory_displacement64() as i64
            } else {
                0
            };
            self.bp = self.sp.map(|sp| sp.wrapping_add(delta));
            return;
        }
        if instr.op0_kind() == OpKind::Register
            && instr.op0_register() == Register::RSP
            && ((instr.mnemonic() == Mnemonic::Lea
                && instr.memory_base() == Register::RBP
                && instr.memory_index() == Register::None)
                || (instr.mnemonic() == Mnemonic::Mov
                    && instr.op1_kind() == OpKind::Register
                    && instr.op1_register() == Register::RBP))
        {
            let delta = if instr.mnemonic() == Mnemonic::Lea {
                instr.memory_displacement64() as i64
            } else {
                0
            };
            self.sp = self.bp.map(|bp| bp.wrapping_add(delta));
            return;
        }
        if instr.mnemonic() == Mnemonic::Leave {
            self.sp = self.bp.map(|bp| bp.wrapping_add(8));
            self.bp = None;
            return;
        }
        if self.sp.is_none() && self.bp.is_none() && self.chkstk_size.is_none() {
            return;
        }
        let writes = stack_writes.at(index, instr);
        if writes & WRITES_BP != 0 {
            self.bp = None;
        }
        if writes & WRITES_AX != 0 {
            self.chkstk_size = None;
        }
        if let Some(delta) = stack_adjust(instr) {
            self.sp = self.sp.map(|sp| sp.wrapping_add(delta));
        } else if writes & WRITES_SP != 0 {
            self.sp = None;
        }
    }
}

fn stack_entries(
    instructions: &[Instruction],
    blocks: &[BasicBlock],
    stack_writes: &mut StackWrites,
) -> Vec<Option<StackState>> {
    let mut entries = vec![None; blocks.len()];
    if blocks.is_empty() {
        return entries;
    }
    entries[0] = Some(StackState::ENTRY);
    let mut pending = vec![0];
    while let Some(index) = pending.pop() {
        let block = &blocks[index];
        let mut state = entries[index].expect("queued block has an entry state");
        for (offset, instr) in instructions[block.start..block.end].iter().enumerate() {
            state.step(instr, block.start + offset, stack_writes);
        }
        for successor in block.successors.into_iter().flatten() {
            let next = entries[successor].map_or(state, |previous| previous.join(state));
            if entries[successor] != Some(next) {
                entries[successor] = Some(next);
                pending.push(successor);
            }
        }
    }
    entries
}

fn pushed_nonvolatile(instr: &Instruction, nv: u64) -> u64 {
    if instr.op0_kind() == OpKind::Register
        && instr.op0_register().is_gpr64()
        && instr.mnemonic() == Mnemonic::Push
    {
        register_bit(instr.op0_register()) & nv
    } else {
        0
    }
}

fn callee_save_sites(
    instructions: &[Instruction],
    blocks: &[BasicBlock],
    abi: CallAbi,
) -> (Vec<bool>, u64, u64, bool) {
    let mut excluded = vec![false; instructions.len()];
    let mut gpr = 0;
    let mut xmm = 0;
    let mut frame = false;
    let Some(entry) = blocks.first() else {
        return (excluded, gpr, xmm, frame);
    };
    let nv = callee_saved_gpr(abi);
    // Win64 frames >= 4 KB can set up the frame and save registers after
    // `mov eax, imm; call __chkstk; sub rsp, rax`.
    let last = entry.end - 1;
    let continuation = entry.successors[1]
        .map(|index| &blocks[index])
        .filter(|next| {
            abi == CallAbi::Win64
                && instructions[last].flow_control() == FlowControl::Call
                && next.predecessors.len() == 1
                && is_sub_rsp_rax(&instructions[next.start])
        });
    let prologue_end = |block: &BasicBlock| {
        instructions[block.start..block.end]
            .iter()
            .rposition(|instr| {
                frame_setup(instr)
                    || pushed_nonvolatile(instr, nv) != 0
                    || (abi == CallAbi::Win64 && xmm_save_restore(instr, true).is_some())
            })
            .map_or(block.start, |last| block.start + last + 1)
    };
    let end = prologue_end(entry);
    let continuation = continuation.and_then(|next| {
        let end = prologue_end(next);
        (end > next.start).then_some(next.start..end)
    });
    if end == entry.start && continuation.is_none() {
        return (excluded, gpr, xmm, frame);
    }
    let mut saves = Vec::new();
    let mut candidates = 0u64;
    let mut state = StackState::ENTRY;
    let mut stack_writes = StackWrites::new(instructions.len());
    let mut scan_prologue =
        |range: std::ops::Range<usize>, state: &mut StackState, stack_writes: &mut StackWrites| {
            for i in range {
                let instr = &instructions[i];
                if instr.flow_control() != FlowControl::Next || instr.is_invalid() {
                    break;
                }
                frame |= frame_setup(instr);
                let bit = pushed_nonvolatile(instr, nv);
                if bit != 0
                    && candidates & bit == 0
                    && let Some(sp) = state.sp
                    && let Some(delta) = stack_adjust(instr)
                {
                    saves.push((i, bit, sp.wrapping_add(delta)));
                    candidates |= bit;
                }
                if abi == CallAbi::Win64
                    && let Some((r, base, offset)) = xmm_save_restore(instr, true)
                {
                    let bit = register_bit(r);
                    if candidates & bit == 0
                        && let Some(coord) = state.base_coord(base)
                    {
                        saves.push((i, bit, coord.wrapping_add(offset)));
                        candidates |= bit;
                    }
                }
                state.step(instr, i, stack_writes);
            }
        };
    let entry_end = if continuation.is_some() { last } else { end };
    scan_prologue(entry.start..entry_end, &mut state, &mut stack_writes);
    if let Some(range) = continuation {
        state.step(&instructions[last], last, &mut stack_writes);
        if state.after_chkstk_call {
            scan_prologue(range, &mut state, &mut stack_writes);
        }
    }
    if saves.is_empty() {
        return (excluded, gpr, xmm, frame);
    }
    let entries = stack_entries(instructions, blocks, &mut stack_writes);
    let mut before = Vec::new();
    for (index, block) in blocks.iter().enumerate() {
        if instructions[block.end - 1].flow_control() != FlowControl::Return {
            continue;
        }
        // Recover the stack coordinates before each instruction from the
        // entry-state dataflow. Unlike reversing an ADD, reversing a frame
        // reset (LEA RSP,[RBP+disp] or LEAVE) has no unique inverse.
        let Some(mut state) = entries[index] else {
            continue;
        };
        before.clear();
        for (offset, instr) in instructions[block.start..block.end - 1].iter().enumerate() {
            before.push(state);
            state.step(instr, block.start + offset, &mut stack_writes);
        }
        if state.sp != Some(0) {
            continue;
        }
        let mut restored = 0u64;
        for i in (block.start..block.end - 1).rev() {
            let instr = &instructions[i];
            let state = before[i - block.start];
            let restore = if instr.mnemonic() == Mnemonic::Pop
                && instr.op0_kind() == OpKind::Register
                && instr.op0_register().is_gpr64()
            {
                state.sp.map(|sp| (register_bit(instr.op0_register()), sp))
            } else if instr.mnemonic() == Mnemonic::Leave && frame {
                state.bp.map(|bp| (register_bit(Register::RBP), bp))
            } else if abi == CallAbi::Win64 {
                xmm_save_restore(instr, false).and_then(|(r, base, offset)| {
                    state
                        .base_coord(base)
                        .map(|coord| (register_bit(r), coord.wrapping_add(offset)))
                })
            } else {
                None
            };
            if let Some((bit, offset)) = restore {
                // Only the last matching restore in each exit is an epilogue.
                if bit == 0 || restored & bit != 0 {
                    continue;
                }
                if let Some(&(save, _, _)) =
                    saves.iter().find(|&&(_, b, o)| b == bit && o == offset)
                {
                    restored |= bit;
                    excluded[save] = true;
                    excluded[i] = true;
                    gpr |= bit & GPR_MASK;
                    xmm |= bit & VEC_MASK;
                }
            }
        }
    }
    (excluded, gpr, xmm, frame)
}

fn observe_pressure(pressure: &mut RegisterPressure, live: u64, in_loop: bool) {
    let vec = (live & VEC_MASK).count_ones() as u8;
    let gpr = (live & GPR_MASK).count_ones() as u8;
    pressure.peak_vec = pressure.peak_vec.max(vec);
    pressure.peak_gpr = pressure.peak_gpr.max(gpr);
    pressure.peak_mask = pressure
        .peak_mask
        .max((live & OPMASK_MASK).count_ones() as u8);
    if in_loop {
        pressure.loop_peak_vec = pressure.loop_peak_vec.max(vec);
        pressure.loop_peak_gpr = pressure.loop_peak_gpr.max(gpr);
    }
}

fn explicit_stack_access(instr: &Instruction) -> bool {
    matches!(
        instr.memory_base().full_register(),
        Register::RSP | Register::RBP
    ) && instr.op_kinds().any(|kind| kind == OpKind::Memory)
}

fn record_spill(pressure: &mut RegisterPressure, op: OpClass) {
    match op {
        OpClass::Move => pressure.direct_spills += 1,
        OpClass::FpArith | OpClass::IntArith | OpClass::Logic | OpClass::CmpCvt => {
            pressure.folded_spills += 1;
        }
        _ => {}
    }
}

/// Non-SIMD instructions also reload stack slots. Classify real scalar
/// data movement and compute operations, not implicit call/return stack
/// activity, cache hints, or state-management instructions.
fn scalar_stack_op(instr: &Instruction) -> Option<OpClass> {
    use Mnemonic::*;
    Some(match instr.mnemonic() {
        // Stack initialization moves carry no spilled register value. The
        // inspect annotations also use this classifier for scalar stack ops.
        Mov if matches!(
            instr.code(),
            Code::Mov_rm8_imm8 | Code::Mov_rm16_imm16 | Code::Mov_rm32_imm32 | Code::Mov_rm64_imm32
        ) =>
        {
            return None;
        }
        Mov | Movbe | Movsx | Movsxd | Movzx | Push | Pop | Xchg | Cmova | Cmovae | Cmovb
        | Cmovbe | Cmove | Cmovg | Cmovge | Cmovl | Cmovle | Cmovne | Cmovno | Cmovnp | Cmovns
        | Cmovo | Cmovp | Cmovs => OpClass::Move,
        Add | Adc | Adcx | Adox | Sub | Sbb | Mul | Mulx | Imul | Div | Idiv | Inc | Dec | Neg
        | And | Andn | Or | Xor | Not | Cmp | Test | Shl | Shr | Sar | Shlx | Shrx | Sarx
        | Shld | Shrd | Rol | Ror | Rorx | Rcl | Rcr | Bsf | Bsr | Bt | Btc | Btr | Bts | Bextr
        | Blsi | Blsmsk | Blsr | Bzhi | Pdep | Pext | Lzcnt | Tzcnt | Popcnt | Cmpxchg
        | Cmpxchg8b | Cmpxchg16b | Xadd | Seta | Setae | Setb | Setbe | Sete | Setg | Setge
        | Setl | Setle | Setne | Setno | Setnp | Setns | Seto | Setp | Sets => OpClass::IntArith,
        _ => return None,
    })
}

fn register_pressure(
    effects: &[(u64, u64)],
    blocks: &[BasicBlock],
    pressure: &mut RegisterPressure,
) {
    if blocks.len() == 1 && blocks[0].successors == [None; 2] {
        let mut live = 0;
        for &(uses, defs) in effects.iter().rev() {
            live = uses | (live & !defs);
            observe_pressure(pressure, live, false);
        }
        return;
    }
    let transfer: Vec<_> = blocks
        .iter()
        .map(|b| {
            effects[b.start..b.end]
                .iter()
                .fold((0, 0), |(uses, defs), &(u, d)| {
                    (uses | (u & !defs), defs | d)
                })
        })
        .collect();
    let mut live_in = vec![0; blocks.len()];
    let mut live_out = vec![0; blocks.len()];
    let mut queued = vec![true; blocks.len()];
    let mut work: Vec<_> = (0..blocks.len()).collect();
    while let Some(i) = work.pop() {
        queued[i] = false;
        let out = blocks[i]
            .successors
            .into_iter()
            .flatten()
            .fold(0, |live, s| live | live_in[s]);
        live_out[i] = out;
        let (uses, defs) = transfer[i];
        let input = uses | (out & !defs);
        if input != live_in[i] {
            live_in[i] = input;
            for &p in &blocks[i].predecessors {
                if !queued[p] {
                    queued[p] = true;
                    work.push(p);
                }
            }
        }
    }
    for (i, block) in blocks.iter().enumerate() {
        let mut live = live_out[i];
        observe_pressure(pressure, live, block.loop_depth != 0);
        for &(uses, defs) in effects[block.start..block.end].iter().rev() {
            live = uses | (live & !defs);
            observe_pressure(pressure, live, block.loop_depth != 0);
        }
    }
}

fn wide_avx(instr: &Instruction) -> bool {
    matches!(instr.encoding(), EncodingKind::VEX | EncodingKind::EVEX)
        && matches!(simd_width(instr), Some(SimdWidth::W256 | SimdWidth::W512))
}

/// May-be-dirty state joins by OR at CFG edges. Count each site once after the
/// fixed point, including disconnected code (static coverage).
fn avx_hazards(
    instructions: &[Instruction],
    blocks: &[BasicBlock],
    image: &LoadedImage,
    metadata: &[InstructionMetadata],
) -> u64 {
    let mut incoming = vec![false; blocks.len()];
    let mut work = Vec::new();
    let mut summaries = Vec::with_capacity(blocks.len());
    let mut hazards = 0;
    for (i, block) in blocks.iter().enumerate() {
        // None means the state depends on the block's input. Summarize
        // input-dependent sites and unconditional sites in one linear walk.
        let mut state = None;
        let mut dependent = 0;
        for instr in &instructions[block.start..block.end] {
            let metadata = &metadata[instr.code() as usize];
            if instr.is_invalid() || metadata.lane_clear.is_some() {
                state = Some(false);
                continue;
            }
            let encoding = metadata.encoding;
            if state != Some(false) {
                let flow = metadata.flow;
                let legacy_sse = encoding == Some(Encoding::Legacy)
                    && operand_width(instr, false).is_some_and(|width| width != SimdWidth::Mask);
                let external_call = match flow {
                    FlowControl::IndirectCall => true,
                    FlowControl::Call => {
                        let target = instr.near_branch_target();
                        image.iat_thunks.contains_key(&target) || !is_internal_target(image, target)
                    }
                    _ => false,
                };
                if legacy_sse || external_call || flow == FlowControl::Return {
                    if state == Some(true) {
                        hazards += 1;
                    } else {
                        dependent += 1;
                    }
                }
            }
            if state != Some(true)
                && matches!(encoding, Some(Encoding::Vex | Encoding::Evex))
                && matches!(
                    operand_width(instr, false),
                    Some(SimdWidth::W256 | SimdWidth::W512)
                )
            {
                state = Some(true);
            }
        }
        summaries.push((state.is_none(), dependent));
        if state == Some(true) {
            work.push(i);
        }
    }
    while let Some(i) = work.pop() {
        for s in blocks[i].successors.into_iter().flatten() {
            if !incoming[s] {
                incoming[s] = true;
                hazards += summaries[s].1;
                if summaries[s].0 {
                    work.push(s);
                }
            }
        }
    }
    hazards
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
    INSTRUCTION_METADATA[instr.code() as usize].isa
}

fn classify_isa(code: Code) -> IsaGen {
    // iced-x86 reports the historical base feature for these instructions;
    // long-mode LAHF/SAHF availability is a distinct v2 requirement.
    if matches!(code.mnemonic(), Mnemonic::Lahf | Mnemonic::Sahf) {
        return IsaGen::V2;
    }
    code.cpuid_features()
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
    INSTRUCTION_METADATA[instr.code() as usize].encoding
}

fn tensor_encoding(encoding: EncodingKind) -> Option<Encoding> {
    match encoding {
        EncodingKind::VEX => Some(Encoding::Vex),
        EncodingKind::EVEX => Some(Encoding::Evex),
        EncodingKind::Legacy => Some(Encoding::Legacy),
        _ => None,
    }
}

fn simd_width(instr: &Instruction) -> Option<SimdWidth> {
    let metadata = &INSTRUCTION_METADATA[instr.code() as usize];
    operand_width(instr, metadata.simd.scalar)
}

// Exact iced register ranges, checked against every Register value in tests.
// The ordinal table avoids constructing iced's full formatted opcode-info table
// on first use. Only actual decoded register operands contribute to the width.
const REGISTER_WIDTHS: [u8; 256] = {
    let mut widths = [0; 256];
    let mut i = Register::XMM0 as usize;
    while i <= Register::XMM31 as usize {
        widths[i] = 2;
        i += 1;
    }
    i = Register::YMM0 as usize;
    while i <= Register::YMM31 as usize {
        widths[i] = 3;
        i += 1;
    }
    i = Register::ZMM0 as usize;
    while i <= Register::ZMM31 as usize {
        widths[i] = 4;
        i += 1;
    }
    i = Register::K0 as usize;
    while i <= Register::K7 as usize {
        widths[i] = 1;
        i += 1;
    }
    widths
};

fn operand_width(instr: &Instruction, scalar: bool) -> Option<SimdWidth> {
    // Iced stores four register slots; operand 4 is never a register.
    // Quickly reject scalar-only slots, then check the actual count and kind
    // before using any slot. This also handles unused or non-register slots.
    let a = REGISTER_WIDTHS[instr.op0_register() as usize];
    let b = REGISTER_WIDTHS[instr.op1_register() as usize];
    let c = REGISTER_WIDTHS[instr.op2_register() as usize];
    let d = REGISTER_WIDTHS[instr.op3_register() as usize];
    if a | b | c | d == 0 {
        return None;
    }
    let count = instr.op_count();
    let mut width = 0;
    if count > 0 && instr.op0_kind() == OpKind::Register {
        width = a;
    }
    if count > 1 && instr.op1_kind() == OpKind::Register {
        width = width.max(b);
    }
    if count > 2 && instr.op2_kind() == OpKind::Register {
        width = width.max(c);
    }
    if count > 3 && instr.op3_kind() == OpKind::Register {
        width = width.max(d);
    }
    match width {
        1 => Some(SimdWidth::Mask),
        2 if scalar => Some(SimdWidth::Scalar),
        2 => Some(SimdWidth::W128),
        3 => Some(SimdWidth::W256),
        4 => Some(SimdWidth::W512),
        _ => None,
    }
}

#[cfg(test)]
fn reference_operand_width(instr: &Instruction, scalar: bool) -> Option<SimdWidth> {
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
    if width == Some(SimdWidth::W128) && scalar {
        Some(SimdWidth::Scalar)
    } else {
        width
    }
}

fn is_vector_xor(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Xorps
            | Mnemonic::Xorpd
            | Mnemonic::Pxor
            | Mnemonic::Vxorps
            | Mnemonic::Vxorpd
            | Mnemonic::Vpxor
            | Mnemonic::Vpxord
            | Mnemonic::Vpxorq
    )
}

fn xor_sources_equal(instr: &Instruction) -> bool {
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
    let metadata = INSTRUCTION_METADATA[instr.code() as usize].simd;
    if !observe_fma(
        instr,
        info,
        stats,
        defs,
        (simd.width, metadata),
        index,
        window,
    ) {
        return;
    }
    for used in info.used_registers() {
        let reg = used.register();
        if reg.is_vector_register() && writes(used.access()) {
            defs[reg.number()] = None;
        }
    }
    if let Some((number, def)) = mul_def(instr, simd.width, metadata, index) {
        defs[number] = Some(def);
    }
}

// Match and consume inputs before the caller applies writes. Return false for
// mask-width FMA so the inspector preserves its early exit.
fn observe_fma(
    instr: &Instruction,
    info: &InstructionInfo,
    stats: &mut AnalysisStats,
    defs: &mut impl MulDefSlots,
    (width, metadata): (SimdWidth, SimdMetadata),
    index: usize,
    window: usize,
) -> bool {
    // All FMA and add/sub mnemonics have a known FP precision. Still let
    // the caller invalidate vector writes for other instructions.
    let Some(precision) = metadata.precision else {
        return true;
    };
    if metadata.fma == FmaKind::Fused {
        match width {
            SimdWidth::Scalar => stats.fma.scalar += 1,
            SimdWidth::W128 => stats.fma.w128 += 1,
            SimdWidth::W256 => stats.fma.w256 += 1,
            SimdWidth::W512 => stats.fma.w512 += 1,
            SimdWidth::Mask => return false,
        }
        if is_fma3_form(instr) {
            stats.fma.fma3_by_width[width as usize] += 1;
        }
        let mn = instr.mnemonic();
        *stats
            .fma
            .by_mnemonic
            .entry(format!("{mn:?}").to_ascii_lowercase())
            .or_default() += 1;
    }
    if metadata.fma == FmaKind::AddSub {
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
            let number = reg.number();
            if let Some(def) = defs.get(number)
                && def.width == width
                && def.precision == precision
            {
                let distance = index - def.index;
                adjacent |= distance == 1;
                windowed |= distance <= window;
                if distance <= window || distance == 1 {
                    defs.consume(number);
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
    true
}

fn mul_def(
    instr: &Instruction,
    width: SimdWidth,
    metadata: SimdMetadata,
    index: usize,
) -> Option<(usize, MulDef)> {
    if metadata.fma == FmaKind::Multiply
        && let Some(precision) = metadata.precision
        && instr.op0_kind() == OpKind::Register
        && instr.op0_register().is_vector_register()
    {
        return Some((
            instr.op0_register().number(),
            MulDef {
                index,
                width,
                precision,
            },
        ));
    }
    None
}

struct SimdSite<'a> {
    info: &'a InstructionInfo,
    width: SimdWidth,
    op: OpClass,
    metadata: SimdMetadata,
}

impl VectorState {
    fn clear(&mut self) {
        self.mul_defs.valid = 0;
        self.fp_domains = 0;
        self.int_domains = 0;
    }

    fn record(
        &mut self,
        instr: &Instruction,
        site: SimdSite<'_>,
        stats: &mut AnalysisStats,
        effects: &RegisterEffects,
        index: usize,
        window: usize,
    ) {
        let SimdSite {
            info,
            width,
            op,
            metadata,
        } = site;
        if metadata.fma == FmaKind::Fused
            || (metadata.fma == FmaKind::AddSub && self.mul_defs.valid != 0)
        {
            observe_fma(
                instr,
                info,
                stats,
                &mut self.mul_defs,
                (width, metadata),
                index,
                window,
            );
        }
        let vector_reads = (effects.uses >> 16) as u32;
        let mut vector_writes = (effects.vector_writes >> 16) as u32;
        self.mul_defs.valid &= !vector_writes;
        if let Some((number, def)) = mul_def(instr, width, metadata, index) {
            self.mul_defs.insert(number, def);
        }

        let mut write_domain = metadata.write_domain;
        if op == OpClass::ZeroIdiom {
            // A merge-masked zero idiom retains incoming lanes. The XOR
            // sources are irrelevant in either masking mode.
            if instr.has_op_mask() && !instr.zeroing_masking() {
                return;
            }
            vector_writes = 1 << instr.op0_register().number();
            write_domain = None;
        } else {
            let opposite = match metadata.read_domain {
                Some(Domain::Fp) => self.int_domains,
                Some(Domain::Int) => self.fp_domains,
                None => 0,
            };
            stats.hazards.fp_int_cross += u64::from(vector_reads & opposite != 0);
            if op == OpClass::Move
                && metadata.domain_copy
                && vector_reads != 0
                && vector_writes != 0
                && instr.op0_kind() == OpKind::Register
                && instr.op0_register().is_vector_register()
                && info.used_memory().is_empty()
            {
                // All incoming lanes, including merge-masked lanes, have
                // to share a known domain for the copy to preserve it.
                write_domain = if vector_reads & !self.fp_domains == 0 {
                    Some(Domain::Fp)
                } else if vector_reads & !self.int_domains == 0 {
                    Some(Domain::Int)
                } else {
                    None
                };
            }
        }

        // Resolve reads against the incoming domains before applying writes.
        match write_domain {
            Some(Domain::Fp) => {
                self.fp_domains |= vector_writes;
                self.int_domains &= !vector_writes;
            }
            Some(Domain::Int) => {
                self.fp_domains &= !vector_writes;
                self.int_domains |= vector_writes;
            }
            None => {
                self.fp_domains &= !vector_writes;
                self.int_domains &= !vector_writes;
            }
        }
    }
}

fn record_expensive(instr: &Instruction, stats: &mut AnalysisStats, flags: u8) {
    stats.hazards.div_sqrt += u64::from(flags & DIV_SQRT != 0);
    stats.hazards.gather_scatter += u64::from(flags & GATHER_SCATTER != 0);
    stats.hazards.horiz_ops += u64::from(flags & HORIZONTAL != 0);
    if flags & GPR_VEC_TRANSFER != 0
        && (0..instr.op_count())
            .any(|i| instr.op_kind(i) == OpKind::Register && instr.op_register(i).is_gpr())
    {
        stats.hazards.gpr_vec_cross += 1;
    }
}

fn logic_domain(mn: Mnemonic) -> Option<Domain> {
    use Mnemonic::*;
    Some(match mn {
        Andnpd | Andnps | Andpd | Andps | Orpd | Orps | Vandnpd | Vandnps | Vandpd | Vandps
        | Vorpd | Vorps | Vtestpd | Vtestps | Vxorpd | Vxorps | Xorpd | Xorps => Domain::Fp,
        Pand | Pandn | Por | Ptest | Pxor | Vpand | Vpandd | Vpandn | Vpandnd | Vpandnq
        | Vpandq | Vpor | Vpord | Vporq | Vpternlogd | Vpternlogq | Vptest | Vptestmb
        | Vptestmd | Vptestmq | Vptestmw | Vptestnmb | Vptestnmd | Vptestnmq | Vptestnmw
        | Vpxor | Vpxord | Vpxorq => Domain::Int,
        _ => return None,
    })
}

fn domain_copy_mnemonic(mn: Mnemonic) -> bool {
    use Mnemonic::*;
    matches!(
        mn,
        Movapd
            | Movaps
            | Movdqa
            | Movdqu
            | Movq
            | Movsd
            | Movss
            | Movupd
            | Movups
            | Vmovapd
            | Vmovaps
            | Vmovdqa
            | Vmovdqa32
            | Vmovdqa64
            | Vmovdqu
            | Vmovdqu16
            | Vmovdqu32
            | Vmovdqu64
            | Vmovdqu8
            | Vmovq
            | Vmovsd
            | Vmovsh
            | Vmovss
            | Vmovupd
            | Vmovups
    )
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

/// Three-operand VEX and EVEX fused multiply-add forms.
fn is_fma3(instr: &Instruction) -> bool {
    INSTRUCTION_METADATA[instr.code() as usize].simd.fma == FmaKind::Fused && is_fma3_form(instr)
}

fn is_fma3_form(instr: &Instruction) -> bool {
    instr.op_count() == 3
        && matches!(instr.encoding(), EncodingKind::VEX | EncodingKind::EVEX)
        && !matches!(
            instr.mnemonic(),
            Mnemonic::V4fmaddps | Mnemonic::V4fmaddss | Mnemonic::V4fnmaddps | Mnemonic::V4fnmaddss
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
    let metadata = INSTRUCTION_METADATA[instr.code() as usize].simd;
    debug_assert_eq!(metadata.precision, precision);
    metadata.classify(instr)
}

fn classify_mnemonic(mn: Mnemonic, precision: Option<FpPrecision>) -> OpClass {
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

    fn liveness(
        instr: &Instruction,
        info: &InstructionInfo,
        abi: CallAbi,
        excluded: u64,
    ) -> (u64, u64) {
        let metadata = INSTRUCTION_METADATA[instr.code() as usize];
        instruction_liveness(
            instr,
            &register_effects::<true, false>(info, &REGISTER_MASKS),
            instr.flow_control(),
            call_clobbers(abi),
            excluded,
            metadata.simd.zero_idiom(instr),
        )
    }

    #[test]
    fn opcode_metadata_matches_classifiers_for_every_iced_code() {
        assert_eq!(INSTRUCTION_METADATA.len(), Code::values().len());
        for code in Code::values() {
            let entry = INSTRUCTION_METADATA[code as usize];
            let mn = code.mnemonic();
            let simd = entry.simd;
            let precision = fp_precision(mn);
            assert_eq!(entry.isa, classify_isa(code), "{code:?}");
            assert_eq!(entry.encoding, tensor_encoding(code.encoding()), "{code:?}");
            assert_eq!(entry.flow, code.flow_control(), "{code:?}");
            assert_eq!(entry.padding, is_padding(mn), "{code:?}");
            assert_eq!(
                entry.save_restore,
                code.is_save_restore_instruction(),
                "{code:?}"
            );
            assert_eq!(simd.precision, precision, "{code:?}");
            assert_eq!(simd.op, classify_mnemonic(mn, precision), "{code:?}");
            assert_eq!(simd.scalar, is_scalar(mn), "{code:?}");
            assert_eq!(simd.vector_xor, is_vector_xor(mn), "{code:?}");
            assert_eq!(simd.fma == FmaKind::Fused, is_fma(mn), "{code:?}");
            assert_eq!(simd.fma == FmaKind::Multiply, is_mul(mn), "{code:?}");
            assert_eq!(simd.fma == FmaKind::AddSub, is_add_sub(mn), "{code:?}");
            assert_eq!(simd.domain_copy, domain_copy_mnemonic(mn), "{code:?}");
            let domains = match simd.op {
                OpClass::FpArith => (Some(Domain::Fp), Some(Domain::Fp)),
                OpClass::IntArith => (Some(Domain::Int), Some(Domain::Int)),
                OpClass::CmpCvt if is_fp_to_int(mn) => (Some(Domain::Fp), Some(Domain::Int)),
                OpClass::CmpCvt if is_int_to_fp(mn) => (Some(Domain::Int), Some(Domain::Fp)),
                OpClass::Logic => (logic_domain(mn), logic_domain(mn)),
                _ => (None, None),
            };
            assert_eq!((simd.read_domain, simd.write_domain), domains, "{code:?}");
            assert_eq!(simd.expensive & DIV_SQRT != 0, is_div_sqrt(mn), "{code:?}");
            assert_eq!(
                simd.expensive & GATHER_SCATTER != 0,
                is_gather_scatter(mn),
                "{code:?}"
            );
            assert_eq!(
                simd.expensive & HORIZONTAL != 0,
                is_horizontal(mn),
                "{code:?}"
            );
            assert_eq!(
                simd.expensive & GPR_VEC_TRANSFER != 0,
                is_gpr_vec_transfer(mn),
                "{code:?}"
            );
        }
    }

    #[test]
    fn operand_width_matches_reference_scan_for_every_opcode_form() {
        use iced_x86::OpCodeOperandKind::{self, *};
        // Model the registers admitted by each iced operand kind. Force
        // operand-kind additions to be evaluated when iced is upgraded.
        let register = |kind| match kind {
            k_reg | kp1_reg | k_rm | k_vvvv | k_or_mem => Register::K1,
            xmm_reg | xmm_rm | xmm_vvvv | xmmp3_vvvv | xmm_is4 | xmm_is5 | xmm_or_mem => {
                Register::XMM3
            }
            ymm_reg | ymm_rm | ymm_vvvv | ymm_is4 | ymm_is5 | ymm_or_mem => Register::YMM3,
            zmm_reg | zmm_rm | zmm_vvvv | zmmp3_vvvv | zmm_or_mem => Register::ZMM3,
            mm_reg | mm_rm | mm_or_mem => Register::MM3,
            None | farbr2_2 | farbr4_2 | mem_offs | mem | mem_mpx | mem_mib | mem_vsib32x
            | mem_vsib64x | mem_vsib32y | mem_vsib64y | mem_vsib32z | mem_vsib64z | r8_or_mem
            | r16_or_mem | r32_or_mem | r32_or_mem_mpx | r64_or_mem | r64_or_mem_mpx
            | bnd_or_mem_mpx | r8_reg | r8_opcode | r16_reg | r16_reg_mem | r16_rm | r16_opcode
            | r32_reg | r32_reg_mem | r32_rm | r32_opcode | r32_vvvv | r64_reg | r64_reg_mem
            | r64_rm | r64_opcode | r64_vvvv | seg_reg | cr_reg | dr_reg | tr_reg | bnd_reg
            | es | cs | ss | ds | fs | gs | al | cl | ax | dx | eax | rax | st0 | sti_opcode
            | imm4_m2z | imm8 | imm8_const_1 | imm8sex16 | imm8sex32 | imm8sex64 | imm16
            | imm32 | imm32sex64 | imm64 | seg_rSI | es_rDI | seg_rDI | seg_rBX_al | br16_1
            | br32_1 | br64_1 | br16_2 | br32_4 | br64_4 | xbegin_2 | xbegin_4 | brdisp_2
            | brdisp_4 | sibmem | tmm_reg | tmm_rm | tmm_vvvv => Register::None,
            _ => panic!("unclassified operand kind {kind:?}"),
        };
        for kind in OpCodeOperandKind::values() {
            register(kind);
        }
        for code in Code::values() {
            let kinds = code.op_code().op_kinds();
            for memory in 0..1 << kinds.len() {
                let mut instr = Instruction::default();
                instr.set_code(code);
                for (i, &kind) in kinds.iter().enumerate() {
                    if matches!(kind, k_or_mem | xmm_or_mem | ymm_or_mem | zmm_or_mem)
                        && memory & (1 << i) != 0
                    {
                        instr.set_op_kind(i as u32, OpKind::Memory);
                    } else if register(kind) != Register::None {
                        instr.set_op_register(i as u32, register(kind));
                    }
                }
                let expected = reference_operand_width(&instr, is_scalar(code.mnemonic()));
                assert_eq!(simd_width(&instr), expected, "{code:?} {memory:b}");
            }
        }
    }

    #[test]
    fn register_width_table_matches_every_iced_register() {
        for reg in Register::values() {
            let expected = if reg.is_zmm() {
                4
            } else if reg.is_ymm() {
                3
            } else if reg.is_xmm() {
                2
            } else if reg.is_k() {
                1
            } else {
                0
            };
            assert_eq!(REGISTER_WIDTHS[reg as usize], expected, "{reg:?}");
        }
        let mut instr = decode(&[0x48, 0x8b, 0x04, 0x24]); // mov rax,[rsp]
        instr.set_op1_register(Register::ZMM31); // memory slot, not a register operand
        instr.set_op3_register(Register::YMM31); // absent operand
        assert_eq!(simd_width(&instr), None);
        assert_eq!(simd_width(&instr), reference_operand_width(&instr, false));
    }

    #[test]
    fn width_preserves_real_register_and_memory_operands() {
        for (bytes, expected) in [
            (&[0x48, 0x8b, 0x04, 0x24][..], None), // mov rax,[rsp]
            (&[0x0f, 0xef, 0xc0], None),           // pxor mm0,mm0
            (&[0xc5, 0xf8, 0x90, 0xc1], Some(SimdWidth::Mask)), // kmovw k0,k1
            (&[0xf3, 0x0f, 0x58, 0xc1], Some(SimdWidth::Scalar)), // addss xmm0,xmm1
            (&[0xc5, 0xfc, 0x5a, 0xc1], Some(SimdWidth::W256)), // vcvtps2pd ymm0,xmm1
            (&[0xc5, 0xfc, 0x5b, 0xc1], Some(SimdWidth::W256)), // vcvtdq2ps ymm0,ymm1
            (&[0xc5, 0xfc, 0x5a, 0x01], Some(SimdWidth::W256)), // vcvtps2pd ymm0,[rcx]
            (&[0xc5, 0xfd, 0x5a, 0xc1], Some(SimdWidth::W256)), // vcvtpd2ps xmm0,ymm1
            (&[0xc5, 0xfd, 0x5a, 0x01], Some(SimdWidth::W128)), // vcvtpd2ps xmm0,[rcx]
            (&[0x62, 0xf1, 0x7d, 0x49, 0xef, 0xc0], Some(SimdWidth::W512)), // vpxord zmm0{k1},zmm0,zmm0
        ] {
            let instr = decode(bytes);
            assert_eq!(simd_width(&instr), expected, "{bytes:02x?}");
            assert_eq!(
                simd_width(&instr),
                reference_operand_width(&instr, is_scalar(instr.mnemonic()))
            );
        }
    }

    #[test]
    fn register_masks_match_whole_register_and_partial_write_classifiers() {
        assert_eq!(REGISTER_MASKS.len(), Register::values().len());
        for reg in Register::values() {
            let bit = classify_register(reg);
            let masks = REGISTER_MASKS[reg as usize];
            assert_eq!(masks.bits, bit, "{reg:?}");
            let full_def = if reg.is_gpr8() || reg.is_gpr16() {
                0
            } else {
                bit
            };
            assert_eq!(masks.full_def, full_def, "{reg:?}");
        }
    }

    #[test]
    fn combined_accesses_match_separate_walks_for_real_aliases_and_masks() {
        let mut factory = InstructionInfoFactory::new();
        for bytes in [
            &[0x88, 0xc4][..],                     // mov ah,al
            &[0x44, 0x8b, 0x6c, 0x24, 0x10],       // mov r13d,[rsp+0x10]
            &[0xc5, 0xfc, 0x59, 0xc1],             // vmulps ymm0,ymm0,ymm1
            &[0x62, 0x01, 0x04, 0x40, 0x59, 0xff], // vmulps zmm31,zmm31,zmm31
            &[0x62, 0xf1, 0x7d, 0x09, 0xef, 0xc0], // vpxord xmm0{k1},xmm0,xmm0
            &[0x62, 0xf1, 0x7d, 0x89, 0xef, 0xc0], // vpxord xmm0{k1}{z},xmm0,xmm0
            &[0xc4, 0xe2, 0x6d, 0x92, 0x04, 0x88], // vgatherdps
            &[0xc5, 0xf8, 0x77],                   // vzeroupper
        ] {
            let instr = decode(bytes);
            let info = factory.info(&instr);
            let mut uses = 0;
            let mut defs = 0;
            let mut vector_writes = 0;
            for used in info.used_registers() {
                let reg = used.register();
                let bit = classify_register(reg);
                if reads(used.access()) {
                    uses |= bit;
                }
                if matches!(used.access(), OpAccess::Write | OpAccess::ReadWrite)
                    && !reg.is_gpr8()
                    && !reg.is_gpr16()
                {
                    defs |= bit;
                }
                if reg.is_vector_register() && writes(used.access()) {
                    vector_writes |= 1 << (16 + reg.number());
                }
            }
            let detailed = register_effects::<true, true>(info, &REGISTER_MASKS);
            let ordinary = register_effects::<false, true>(info, &REGISTER_MASKS);
            let scalar = register_effects::<true, false>(info, &REGISTER_MASKS);
            assert_eq!(
                (detailed.uses, detailed.defs, detailed.vector_writes),
                (uses, defs, vector_writes),
                "{bytes:02x?}"
            );
            assert_eq!(
                (ordinary.uses, ordinary.vector_writes),
                (uses & VEC_MASK, vector_writes),
                "{bytes:02x?}"
            );
            assert_eq!((scalar.uses, scalar.defs), (uses, defs), "{bytes:02x?}");
            let without_memory =
                factory.info_options(&instr, InstructionInfoOptions::NO_MEMORY_USAGE);
            let without_memory = register_effects::<true, true>(without_memory, &REGISTER_MASKS);
            assert_eq!(
                (
                    without_memory.uses,
                    without_memory.defs,
                    without_memory.vector_writes
                ),
                (uses, defs, vector_writes),
                "{bytes:02x?}"
            );
        }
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

    fn pressure_for(code: &[u8], abi: CallAbi) -> RegisterPressure {
        let mut img = image(&[code]);
        img.abi = abi;
        analyze_image(
            &img,
            &AuditConfig {
                pressure: true,
                ..AuditConfig::default()
            },
        )
        .unwrap()
        .functions[0]
            .pressure
            .clone()
            .unwrap()
    }

    #[test]
    fn optional_pressure_does_not_change_existing_audit_stats() {
        let code = [0xc5, 0xfc, 0x58, 0xc1, 0x0f, 0x58, 0xc1, 0xc3];
        let img = image(&[&code]);
        let ordinary = analyze_image(&img, &AuditConfig::default()).unwrap();
        let detailed = analyze_image(
            &img,
            &AuditConfig {
                pressure: true,
                ..AuditConfig::default()
            },
        )
        .unwrap();
        assert_eq!(ordinary.stats, detailed.stats);
        assert!(ordinary.functions[0].pressure.is_none());
        assert!(detailed.functions[0].pressure.is_some());
        assert_eq!(ordinary.stats.hazards.sse_avx_hazards, 2);
    }

    #[test]
    fn register_pressure_converges_on_loop_and_zero_idioms() {
        // vxorps xmm0,xmm0,xmm0; vxorps xmm1,xmm1,xmm1
        // loop: addps xmm0,xmm1; dec ecx; jnz loop
        // movups [rax],xmm0; ret
        let code = [
            0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf0, 0x57, 0xc9, 0x0f, 0x58, 0xc1, 0xff, 0xc9, 0x75,
            0xf9, 0x0f, 0x11, 0x00, 0xc3,
        ];
        let pressure = pressure_for(&code, CallAbi::SysV);
        assert_eq!((pressure.peak_vec, pressure.loop_peak_vec), (2, 2));
        assert_eq!((pressure.peak_gpr, pressure.loop_peak_gpr), (2, 2));
        assert_eq!(pressure.peak_mask, 0);
        let instrs: Vec<_> = Decoder::with_ip(64, &code, 0x1000, DecoderOptions::NONE)
            .into_iter()
            .collect();
        let mut blocks = basic_blocks(&instrs, true);
        mark_loops(&mut blocks);
        assert_eq!(
            blocks.iter().map(|b| b.loop_depth).collect::<Vec<_>>(),
            [0, 1, 0]
        );
        assert_eq!(blocks[1].successors, [Some(1), Some(2)]);

        let mut factory = InstructionInfoFactory::new();
        for (code, dest) in [
            (&[0xc5, 0xf0, 0x57, 0xc1][..], Register::XMM0), // vxorps xmm0,xmm1,xmm1
            (&[0x0f, 0x57, 0xc9][..], Register::XMM1),       // xorps xmm1,xmm1
            (&[0x31, 0xc0][..], Register::RAX),              // xor eax,eax
        ] {
            let instr = decode(code);
            assert_eq!(
                liveness(&instr, factory.info(&instr), CallAbi::SysV, 0),
                (0, register_bit(dest))
            );
        }
        let partial = decode(&[0xb0, 0x01]); // mov al,1 cannot kill the full RAX
        assert_eq!(
            liveness(&partial, factory.info(&partial), CallAbi::SysV, 0).1,
            0
        );
        // A dead zeroing instruction does not create live vector pressure.
        assert_eq!(
            pressure_for(&[0xc5, 0xf0, 0x57, 0xc1, 0xc3], CallAbi::SysV).peak_vec,
            0
        );
        assert_eq!(
            pressure_for(&[0x0f, 0x58, 0xc1, 0xc3], CallAbi::SysV).loop_peak_vec,
            0
        );
    }

    #[test]
    fn nested_and_large_cfg_loops_mark_depth_without_absorbing_preheaders() {
        // nop; outer: nop; inner: dec eax; jnz inner; dec ecx; jnz outer; ret
        let code = [
            0x90, 0x90, 0xff, 0xc8, 0x75, 0xfc, 0xff, 0xc9, 0x75, 0xf7, 0xc3,
        ];
        let instrs: Vec<_> = Decoder::new(64, &code, DecoderOptions::NONE)
            .into_iter()
            .collect();
        let mut blocks = basic_blocks(&instrs, true);
        mark_loops(&mut blocks);
        assert_eq!(
            blocks.iter().map(|b| b.loop_depth).collect::<Vec<_>>(),
            [0, 1, 2, 1, 0]
        );
        let mut counted = basic_blocks(&instrs, true);
        assert_eq!(mark_loops_impl::<true>(&mut counted), 2);
        assert!(
            blocks
                .iter()
                .zip(&counted)
                .all(|(a, b)| a.loop_depth == b.loop_depth)
        );

        // More than 512 blocks selects the bounded backedge approximation.
        let mut code = vec![0x90];
        for _ in 0..513 {
            code.extend([0x75, 0]);
        }
        let disp = 1i32 - (code.len() as i32 + 5);
        code.push(0xe9);
        code.extend(disp.to_le_bytes());
        code.push(0xc3);
        let instrs: Vec<_> = Decoder::new(64, &code, DecoderOptions::NONE)
            .into_iter()
            .collect();
        let mut blocks = basic_blocks(&instrs, true);
        mark_loops(&mut blocks);
        assert!(blocks.len() > 512);
        assert_eq!(blocks.first().unwrap().loop_depth, 0);
        assert_eq!(blocks.last().unwrap().loop_depth, 0);
        assert!(
            blocks[1..blocks.len() - 1]
                .iter()
                .all(|b| b.loop_depth == 1)
        );
        let mut counted = basic_blocks(&instrs, true);
        assert_eq!(mark_loops_impl::<true>(&mut counted), 1);
        assert!(
            blocks
                .iter()
                .zip(&counted)
                .all(|(a, b)| a.loop_depth == b.loop_depth)
        );
    }

    #[test]
    fn abi_callee_saves_and_stack_spill_classes_are_separate() {
        // push rbx; sub rsp,64; save xmm6; body stack stores/loads/compute;
        // restore xmm6; add rsp,64; pop rbx; ret.
        let code = [
            0x53, 0x48, 0x83, 0xec, 0x40, 0x0f, 0x29, 0x74, 0x24, 0x20, 0x0f, 0x11, 0x44, 0x24,
            0x10, 0x0f, 0x58, 0x44, 0x24, 0x10, 0x48, 0x8b, 0x44, 0x24, 0x08, 0x48, 0x03, 0x44,
            0x24, 0x08, 0x0f, 0x28, 0x74, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x40, 0x5b, 0xc3,
        ];
        let win = pressure_for(&code, CallAbi::Win64);
        assert_eq!((win.nv_gpr_used, win.nv_xmm_used), (1, 1));
        assert_eq!((win.direct_spills, win.folded_spills), (2, 2));
        let sysv = pressure_for(&code, CallAbi::SysV);
        assert_eq!((sysv.nv_gpr_used, sysv.nv_xmm_used), (1, 0));
        assert_eq!((sysv.direct_spills, sysv.folded_spills), (4, 2));
        // Frame RBP is excluded, ordinary RBP used as an address is not.
        assert_eq!(
            pressure_for(
                &[0x55, 0x48, 0x89, 0xe5, 0x8b, 0x45, 0x00, 0x5d, 0xc3],
                CallAbi::SysV
            )
            .peak_gpr,
            0
        );
        assert_eq!(
            pressure_for(&[0x8b, 0x45, 0x00, 0xc3], CallAbi::SysV).peak_gpr,
            1
        );
        // An unmatched XMM store/reload is an ordinary spill, not ABI preservation.
        let unmatched = pressure_for(
            &[
                0x0f, 0x29, 0x74, 0x24, 0x20, 0x0f, 0x28, 0x74, 0x24, 0x30, 0xc3,
            ],
            CallAbi::Win64,
        );
        assert_eq!((unmatched.nv_xmm_used, unmatched.direct_spills), (0, 2));
    }

    #[test]
    fn immediate_stack_stores_in_a_loop_are_neither_counted_nor_tagged_as_spills() {
        let code = [
            0x55, // push rbp
            0x48, 0x89, 0xe5, // mov rbp,rsp
            0x48, 0x83, 0xec, 0x40, // sub rsp,64
            0x0f, 0x29, 0x74, 0x24, 0x20, // movaps [rsp+32],xmm6
            0xc6, 0x44, 0x24, 0x08, 0x01, // loop: mov byte ptr [rsp+8],1
            0x66, 0xc7, 0x45, 0xf8, 0x02, 0x00, // mov word ptr [rbp-8],2
            0xc7, 0x44, 0x24, 0x10, 0x03, 0x00, 0x00, 0x00, // mov dword ptr [rsp+16],3
            0x48, 0xc7, 0x45, 0xf0, 0xff, 0xff, 0xff, 0xff, // mov qword ptr [rbp-16],-1
            0x89, 0x44, 0x24, 0x10, // mov [rsp+16],eax
            0x8b, 0x45, 0xf0, // mov eax,[rbp-16]
            0x83, 0x44, 0x24, 0x10, 0x01, // add dword ptr [rsp+16],1
            0x83, 0xe9, 0x01, // sub ecx,1
            0x75, 0xd4, // jnz loop
            0x0f, 0x28, 0x74, 0x24, 0x20, // movaps xmm6,[rsp+32]
            0x48, 0x83, 0xc4, 0x40, // add rsp,64
            0x5d, 0xc3, // pop rbp; ret
        ];
        for (abi, xmm_saves, spill_indices) in [
            (CallAbi::Win64, 1, &[8, 9][..]),
            (CallAbi::SysV, 0, &[3, 8, 9, 13][..]),
        ] {
            let mut img = image(&[&code]);
            img.abi = abi;
            let config = AuditConfig {
                pressure: true,
                ..AuditConfig::default()
            };
            let report = analyze_image(&img, &config).unwrap();
            let function = &report.functions[0];
            let pressure = function.pressure.as_ref().unwrap();
            assert_eq!((pressure.nv_gpr_used, pressure.nv_xmm_used), (1, xmm_saves));
            assert_eq!(pressure.direct_spills as usize, spill_indices.len());
            assert_eq!(pressure.folded_spills, 1);

            let asm = inspect::inspect_function(
                std::path::Path::new("fixture.exe"),
                &img,
                function,
                &inspect::InspectOptions {
                    fma_obj: None,
                    mca: false,
                    mcpu: "",
                    fast_mode_hint: false,
                    audit: &config,
                },
            )
            .unwrap();
            let lines: Vec<_> = asm
                .lines()
                .filter(|line| line.starts_with("    0x"))
                .collect();
            let tagged: Vec<_> = lines
                .iter()
                .enumerate()
                .filter_map(|(i, line)| line.contains("[SPILL]").then_some(i))
                .collect();
            assert_eq!(tagged, spill_indices, "{abi:?}: {asm}");
            assert!(lines[4..8].iter().all(|line| line.contains("[L1]")));
            assert!(lines[10].contains("[FOLDED-SPILL]"));
            assert_eq!(asm.matches("[FOLDED-SPILL]").count(), 1);
        }
    }

    #[test]
    fn zero_stack_adjustments_preserve_nonvolatile_xmm_slots() {
        // sub rsp,40; movaps [rsp+16],xmm6; <adjustment>;
        // movaps xmm6,[rsp+16]; add rsp,40; ret
        let prefix = [0x48, 0x83, 0xec, 0x28, 0x0f, 0x29, 0x74, 0x24, 0x10];
        let suffix = [0x0f, 0x28, 0x74, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        for adjustment in [
            &[0x48, 0x83, 0xc4, 0x00][..],   // add rsp,0
            &[0x48, 0x83, 0xec, 0x00],       // sub rsp,0
            &[0x48, 0x81, 0xc4, 0, 0, 0, 0], // add rsp,imm32(0)
            &[0x48, 0x81, 0xec, 0, 0, 0, 0], // sub rsp,imm32(0)
            &[0x48, 0x8d, 0x24, 0x24],       // lea rsp,[rsp]
            &[0x90],                         // nop: no RSP write
        ] {
            let code = [prefix.as_slice(), adjustment, suffix.as_slice()].concat();
            let p = pressure_for(&code, CallAbi::Win64);
            assert_eq!(
                (p.nv_xmm_used, p.direct_spills),
                (1, 0),
                "{adjustment:02x?}"
            );
        }
    }

    #[test]
    fn unknown_stack_writes_invalidate_proven_coordinates() {
        let prefix = [0x48, 0x83, 0xec, 0x28, 0x0f, 0x29, 0x74, 0x24, 0x10];
        let suffix = [0x0f, 0x28, 0x74, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        for adjustment in [
            &[0x48, 0x89, 0xc4][..],   // mov rsp,rax
            &[0x48, 0x29, 0xc4],       // sub rsp,rax
            &[0x48, 0x83, 0xe4, 0xf0], // and rsp,-16
            &[0x89, 0xc4],             // mov esp,eax
            &[0x5c],                   // pop rsp
            &[0x66, 0x5c],             // pop sp
            &[0xc8, 0, 0, 0],          // enter 0,0
        ] {
            let code = [prefix.as_slice(), adjustment, suffix.as_slice()].concat();
            let p = pressure_for(&code, CallAbi::Win64);
            assert_eq!(
                (p.nv_xmm_used, p.direct_spills),
                (0, 2),
                "{adjustment:02x?}"
            );
            let mut state = StackState {
                sp: Some(-40),
                ..StackState::ENTRY
            };
            let mut writes = StackWrites::new(2);
            state.step(&decode(adjustment), 0, &mut writes);
            assert_eq!(state.sp, None, "{adjustment:02x?}");
            state.step(&decode(&[0x48, 0x83, 0xc4, 0]), 1, &mut writes);
            assert_eq!(
                state.sp, None,
                "zero addition must not recover an unknown coordinate"
            );
        }
    }

    #[test]
    fn stack_write_cache_includes_partial_conditional_and_implicit_writes() {
        let fixtures = [
            (&[0x48, 0x8b, 0x0c, 0x24][..], 0),           // mov rcx,[rsp]
            (&[0x40, 0x88, 0xc4], WRITES_SP),             // mov spl,al
            (&[0x66, 0x89, 0xc5], WRITES_BP),             // mov bp,ax
            (&[0x48, 0x0f, 0x45, 0xe1], WRITES_SP),       // cmovne rsp,rcx
            (&[0x48, 0x0f, 0xb1, 0xcb], WRITES_AX),       // cmpxchg rbx,rcx
            (&[0x48, 0x87, 0xec], WRITES_SP | WRITES_BP), // xchg rsp,rbp
            (&[0x0f, 0xa2], WRITES_AX),                   // cpuid
            (&[0x58], WRITES_SP | WRITES_AX),             // pop rax
            (&[0xc9], WRITES_SP | WRITES_BP),             // leave
        ];
        let mut cache = StackWrites::new(fixtures.len());
        for (i, (bytes, expected)) in fixtures.into_iter().enumerate() {
            assert_eq!(cache.at(i, &decode(bytes)), expected, "{bytes:02x?}");
        }
        for (i, (bytes, expected)) in fixtures.into_iter().enumerate().rev() {
            assert_eq!(cache.at(i, &decode(bytes)), expected, "{bytes:02x?}");
        }
    }

    #[test]
    fn frame_relative_epilogues_match_proven_stack_slots() {
        // push rbp; sub rsp,64; lea rbp,[rsp+32]; save/restore xmm6
        // at [rsp+16]; lea rsp,[rbp+32]; pop rbp; ret.
        let code = [
            0x55, 0x48, 0x83, 0xec, 0x40, 0x48, 0x8d, 0x6c, 0x24, 0x20, 0x0f, 0x29, 0x74, 0x24,
            0x10, 0x0f, 0x28, 0x74, 0x24, 0x10, 0x48, 0x8d, 0x65, 0x20, 0x5d, 0xc3,
        ];
        let win = pressure_for(&code, CallAbi::Win64);
        assert_eq!(
            (win.nv_gpr_used, win.nv_xmm_used, win.direct_spills),
            (1, 1, 0)
        );
        let sysv = pressure_for(&code, CallAbi::SysV);
        assert_eq!(
            (sysv.nv_gpr_used, sysv.nv_xmm_used, sysv.direct_spills),
            (1, 0, 2)
        );

        // Split the entry and epilogue at a call. Its return address must
        // not shift the stack slot on the fallthrough edge.
        let mut with_call = code[..15].to_vec();
        with_call.extend([0xe8, 0x00, 0x10, 0x00, 0x00]);
        with_call.extend(&code[15..]);
        let win = pressure_for(&with_call, CallAbi::Win64);
        assert_eq!(
            (win.nv_gpr_used, win.nv_xmm_used, win.direct_spills),
            (1, 1, 0)
        );

        // An unknown dynamic stack adjustment prevents matching a restore
        // at RSP until the frame anchor recovers a known coordinate.
        let mut dynamic = code[..15].to_vec();
        dynamic.extend([0x48, 0x29, 0xc4]); // sub rsp,rax
        dynamic.extend([0x48, 0x8d, 0x65, 0xe0]); // lea rsp,[rbp-32]
        dynamic.extend(&code[15..]);
        let win = pressure_for(&dynamic, CallAbi::Win64);
        assert_eq!(
            (win.nv_gpr_used, win.nv_xmm_used, win.direct_spills),
            (1, 1, 0)
        );
        let mut unknown = code[..15].to_vec();
        unknown.extend([0x48, 0x29, 0xc4]);
        unknown.extend(&code[15..]);
        let win = pressure_for(&unknown, CallAbi::Win64);
        assert_eq!(
            (win.nv_gpr_used, win.nv_xmm_used, win.direct_spills),
            (1, 0, 2)
        );

        // Conventional SysV frame, LEAVE and MOV RSP,RBP variants.
        for epilogue in [&[0xc9, 0xc3][..], &[0x48, 0x89, 0xec, 0x5d, 0xc3]] {
            let mut bytes = vec![0x55, 0x48, 0x89, 0xe5, 0x48, 0x83, 0xec, 0x20];
            bytes.extend(epilogue);
            assert_eq!(pressure_for(&bytes, CallAbi::SysV).nv_gpr_used, 1);
        }
    }

    #[test]
    fn win64_chkstk_rbp_movdqa_callee_saves_are_excluded() {
        // Real LLVM Win64 large-frame prologue/epilogue pattern:
        // push rbp
        // mov eax, 0x2000
        // call rel32 (__chkstk)
        // sub rsp, rax
        // lea rbp, [rsp+0x80]
        // movdqa [rbp+0x1f70], xmm15
        // movdqa [rbp+0x1f60], xmm6
        // movaps xmm15, [rbp+0x1f70]
        // movaps xmm6, [rbp+0x1f60]
        // lea rsp, [rbp+0x1f80]
        // pop rbp
        // ret
        let code = [
            0x55, // push rbp
            0xb8, 0x00, 0x20, 0x00, 0x00, // mov eax, 0x2000
            0xe8, 0x00, 0x10, 0x00, 0x00, // call __chkstk
            0x48, 0x29, 0xc4, // sub rsp, rax
            0x48, 0x8d, 0xac, 0x24, 0x80, 0x00, 0x00, 0x00, // lea rbp, [rsp+0x80]
            0x66, 0x44, 0x0f, 0x7f, 0xbd, 0x70, 0x1f, 0x00,
            0x00, // movdqa [rbp+0x1f70], xmm15
            0x66, 0x0f, 0x7f, 0xb5, 0x60, 0x1f, 0x00, 0x00, // movdqa [rbp+0x1f60], xmm6
            0x44, 0x0f, 0x28, 0xbd, 0x70, 0x1f, 0x00, 0x00, // movaps xmm15, [rbp+0x1f70]
            0x0f, 0x28, 0xb5, 0x60, 0x1f, 0x00, 0x00, // movaps xmm6, [rbp+0x1f60]
            0x48, 0x8d, 0xa5, 0x80, 0x1f, 0x00, 0x00, // lea rsp, [rbp+0x1f80]
            0x5d, // pop rbp
            0xc3, // ret
        ];
        let win = pressure_for(&code, CallAbi::Win64);
        assert_eq!(
            (win.nv_gpr_used, win.nv_xmm_used, win.direct_spills),
            (1, 2, 0)
        );
        // SysV has no nonvolatile XMM registers: the four XMM stack ops remain spills.
        let sysv = pressure_for(&code, CallAbi::SysV);
        assert_eq!(
            (sysv.nv_gpr_used, sysv.nv_xmm_used, sysv.direct_spills),
            (1, 0, 4)
        );
        for (abi, expected) in [(CallAbi::Win64, [2, 2, 0]), (CallAbi::SysV, [0, 0, 4])] {
            let image = LoadedImage {
                abi,
                ..image(&[&code])
            };
            let plain = analyze_image(&image, &AuditConfig::default()).unwrap();
            let with_pressure = analyze_image(
                &image,
                &AuditConfig {
                    pressure: true,
                    ..Default::default()
                },
            )
            .unwrap();
            assert_eq!(plain.stats.simd.tensor(), with_pressure.stats.simd.tensor());
            assert_eq!(
                [MemMode::MemLoad, MemMode::MemStore, MemMode::StackSpill].map(|mem| cell(
                    &plain.stats,
                    SimdWidth::W128,
                    OpClass::Move,
                    mem,
                    Encoding::Legacy
                )),
                expected
            );
        }
        // Without a preceding immediate probe call, `sub rsp, rax` still invalidates RSP.
        let no_probe = [
            0x55, // push rbp
            0x48, 0x29, 0xc4, // sub rsp, rax (unknown)
            0x48, 0x8d, 0xac, 0x24, 0x80, 0x00, 0x00, 0x00, // lea rbp, [rsp+0x80]
            0x66, 0x0f, 0x7f, 0xb5, 0x60, 0x1f, 0x00, 0x00, // movdqa [rbp+0x1f60], xmm6
            0x0f, 0x28, 0xb5, 0x60, 0x1f, 0x00, 0x00, // movaps xmm6, [rbp+0x1f60]
            0x48, 0x8d, 0xa5, 0x80, 0x1f, 0x00, 0x00, // lea rsp, [rbp+0x1f80]
            0x5d, // pop rbp
            0xc3, // ret
        ];
        let unknown = pressure_for(&no_probe, CallAbi::Win64);
        assert_eq!((unknown.nv_xmm_used, unknown.direct_spills), (0, 2));
    }

    #[test]
    fn masked_evex_moves_are_not_full_nonvolatile_saves() {
        for (opcode_store, opcode_load) in [(0x29, 0x28), (0x11, 0x10)] {
            for (save_mask, restore_mask, expected) in [
                (0x08, 0x08, (1, 0)),
                (0x09, 0x09, (0, 2)),
                (0x08, 0x09, (0, 2)),
                (0x09, 0x08, (0, 2)),
                (0x08, 0x89, (0, 2)),
            ] {
                let store = [0x62, 0xf1, 0x7c, save_mask, opcode_store, 0x74, 0x24, 0x01];
                let load = [
                    0x62,
                    0xf1,
                    0x7c,
                    restore_mask,
                    opcode_load,
                    0x74,
                    0x24,
                    0x01,
                ];
                assert!(decode(&store).op1_register().is_xmm());
                assert!(decode(&load).op0_register().is_xmm());
                let mut bytes = vec![0x48, 0x83, 0xec, 0x28];
                bytes.extend(store);
                bytes.extend(load);
                bytes.extend([0x48, 0x83, 0xc4, 0x28, 0xc3]);
                let p = pressure_for(&bytes, CallAbi::Win64);
                assert_eq!((p.nv_xmm_used, p.direct_spills), expected, "{bytes:02x?}");
            }
        }
    }

    #[test]
    fn call_clobbers_are_target_abi_specific() {
        let call = decode(&[0xe8, 0, 0, 0, 0]);
        let mut factory = InstructionInfoFactory::new();
        let info = factory.info(&call);
        let (_, win) = liveness(&call, info, CallAbi::Win64, 0);
        let (_, sysv) = liveness(&call, info, CallAbi::SysV, 0);
        assert_eq!(win & register_bit(Register::XMM6), 0);
        assert_ne!(sysv & register_bit(Register::XMM6), 0);
        assert_eq!(win & register_bit(Register::RSI), 0);
        assert_ne!(sysv & register_bit(Register::RSI), 0);
        for reg in [Register::RAX, Register::XMM0, Register::ZMM31, Register::K7] {
            assert_ne!(win & register_bit(reg), 0);
            assert_ne!(sysv & register_bit(reg), 0);
        }
        for reg in [Register::RBX, Register::RSP] {
            assert_eq!(win & register_bit(reg), 0);
            assert_eq!(sysv & register_bit(reg), 0);
        }
    }

    #[test]
    fn upper_lane_clear_is_neutral_and_scalar_folded_spills_include_bmi() {
        assert_eq!(
            pressure_for(&[0xc5, 0xf8, 0x77, 0xc3], CallAbi::Win64).peak_vec,
            0
        );
        // vxorps xmm0,xmm0,xmm0; vzeroupper; movups [rax],xmm0; ret
        assert_eq!(
            pressure_for(
                &[
                    0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x77, 0x0f, 0x11, 0x00, 0xc3
                ],
                CallAbi::Win64
            )
            .peak_vec,
            1
        );
        // shlx eax,[rsp+8],ecx; ror dword ptr [rsp+8],1; ret
        let p = pressure_for(
            &[
                0xc4, 0xe2, 0x71, 0xf7, 0x44, 0x24, 0x08, 0xd1, 0x4c, 0x24, 0x08, 0xc3,
            ],
            CallAbi::Win64,
        );
        assert_eq!((p.direct_spills, p.folded_spills), (0, 2));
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
    fn fma_mnemonics_require_known_fp_precision() {
        for mnemonic in Mnemonic::values() {
            if is_fma(mnemonic) || is_mul(mnemonic) || is_add_sub(mnemonic) {
                assert!(
                    fp_precision(mnemonic).is_some(),
                    "missing FP precision for {mnemonic:?}"
                );
            }
        }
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
    fn inspected_unfused_tags_match_the_summary_across_windows_and_clobbers() {
        let mul = [0xc5, 0xf8, 0x59, 0xc1]; // vmulps xmm0,xmm0,xmm1
        let add = [0xc5, 0xf8, 0x58, 0xd8]; // vaddps xmm3,xmm0,xmm0
        let clobber = [0xc5, 0xfc, 0x28, 0xc2]; // vmovaps ymm0,ymm2
        for (case, intervening, window, adjacent, windowed) in [
            ("adjacent", &[][..], 0, 1, 0),
            ("window boundary", &[0x90], 2, 0, 1),
            ("outside window", &[0x90], 1, 0, 0),
            ("alias clobber", &clobber, 2, 0, 0),
        ] {
            let code = [mul.as_slice(), intervening, &add, &add, &[0xc3]].concat();
            let img = image(&[&code]);
            let config = AuditConfig {
                fma_window: window,
                ..AuditConfig::default()
            };
            let report = analyze_image(&img, &config).unwrap();
            let function = &report.functions[0];
            let asm = inspect::inspect_function(
                std::path::Path::new("fixture.exe"),
                &img,
                function,
                &inspect::InspectOptions {
                    fma_obj: None,
                    mca: false,
                    mcpu: "",
                    fast_mode_hint: false,
                    audit: &config,
                },
            )
            .unwrap();
            let tagged: Vec<_> = asm
                .lines()
                .filter(|line| line.contains("[UNFUSED-FMA]"))
                .collect();
            assert_eq!(tagged.len(), adjacent.max(windowed), "{case}: {asm}");
            if let Some(line) = tagged.first() {
                let first_add = function.start_va + (mul.len() + intervening.len()) as u64;
                assert!(
                    line.starts_with(&format!("    0x{first_add:016x}  ")),
                    "{case}: {asm}"
                );
            }

            assert_eq!(
                report.stats.unfused.adjacent_total(),
                adjacent as u64,
                "{case}"
            );
            assert_eq!(
                report.stats.unfused.windowed_total(),
                windowed as u64,
                "{case}"
            );
        }
    }

    #[test]
    fn upper_lane_clears_filter_mixed_width_mul_defs_in_summary_and_inspector() {
        let products: &[&[u8]] = &[
            &[0xc5, 0xfc, 0x59, 0xc1],             // vmulps ymm0,ymm0,ymm1
            &[0xc5, 0xf8, 0x59, 0xc1],             // vmulps xmm0,xmm0,xmm1
            &[0xc5, 0xf4, 0x59, 0xca],             // vmulps ymm1,ymm1,ymm2
            &[0x62, 0x01, 0x04, 0x40, 0x59, 0xff], // vmulps zmm31,zmm31,zmm31
            &[0xc5, 0xda, 0x59, 0xe5],             // vmulss xmm4,xmm4,xmm5
        ];
        let consumers: &[&[u8]] = &[
            &[0xc5, 0xf4, 0x58, 0xd1],             // vaddps ymm2,ymm1,ymm1
            &[0x62, 0x01, 0x04, 0x40, 0x58, 0xf7], // vaddps zmm30,zmm31,zmm31
            &[0xc5, 0xf8, 0x58, 0xd8],             // vaddps xmm3,xmm0,xmm0
            &[0xc5, 0xda, 0x58, 0xec],             // vaddss xmm5,xmm4,xmm4
            &[0xc5, 0xf8, 0x58, 0xd8],             // vaddps xmm3,xmm0,xmm0
            &[0xc3],
        ];
        let no_clear = [products, consumers].concat().concat();
        assert_eq!(run(&[&no_clear], 16).stats.unfused.windowed, [1; 4]);

        for (clear, narrow) in [(&[0xc5, 0xf8, 0x77][..], 1), (&[0xc5, 0xfc, 0x77], 0)] {
            let code = [products, &[clear], consumers].concat().concat();
            let img = image(&[&code]);
            let config = AuditConfig {
                fma_window: 16,
                ..AuditConfig::default()
            };
            let report = analyze_image(&img, &config).unwrap();
            let pressure = analyze_image(
                &img,
                &AuditConfig {
                    pressure: true,
                    ..config.clone()
                },
            )
            .unwrap();
            for report in [&report, &pressure] {
                assert_eq!(report.stats.unfused.adjacent, [0; 4]);
                assert_eq!(report.stats.unfused.windowed, [narrow, narrow, 0, 0]);
            }

            let function = &report.functions[0];
            let asm = inspect::inspect_function(
                std::path::Path::new("fixture.exe"),
                &img,
                function,
                &inspect::InspectOptions {
                    fma_obj: None,
                    mca: false,
                    mcpu: "",
                    fast_mode_hint: false,
                    audit: &config,
                },
            )
            .unwrap();
            let tagged: Vec<_> = asm
                .lines()
                .filter(|line| line.contains("[UNFUSED-FMA]"))
                .collect();
            assert_eq!(tagged.len(), 2 * narrow as usize, "{asm}");
            if narrow != 0 {
                let offset = products.iter().map(|insn| insn.len()).sum::<usize>()
                    + clear.len()
                    + consumers[0].len()
                    + consumers[1].len();
                let packed_add = function.start_va + offset as u64;
                let scalar_add = packed_add + consumers[2].len() as u64;
                assert!(tagged[0].starts_with(&format!("    0x{packed_add:016x}  ")));
                assert!(tagged[1].starts_with(&format!("    0x{scalar_add:016x}  ")));
            }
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
    fn simd_logic_reads_and_writes_its_domain_without_changing_tensor_classes() {
        let mut code = Vec::new();
        for (instruction, crossings, class) in [
            (&[0xc5, 0xf1, 0xdb, 0xc2][..], 0, OpClass::Logic), // vpand xmm0,xmm1,xmm2
            (&[0xc5, 0xf8, 0x58, 0xd8], 1, OpClass::FpArith),   // vaddps xmm3,xmm0,xmm0
            (&[0xc5, 0xe0, 0x54, 0xca], 1, OpClass::Logic),     // vandps xmm1,xmm3,xmm2
            (&[0xc5, 0xf1, 0xfe, 0xc1], 2, OpClass::IntArith),  // vpaddd xmm0,xmm1,xmm1
            (
                &[0x62, 0xf3, 0x75, 0x08, 0x25, 0xda, 0x96],
                3,
                OpClass::Logic,
            ), // vpternlogd xmm3,xmm1,xmm2,0x96
            (&[0xc4, 0xe2, 0x79, 0x0e, 0xc1], 4, OpClass::Logic), // vtestps xmm0,xmm1
            (&[0xc4, 0xe2, 0x79, 0x17, 0xc1], 5, OpClass::Logic), // vptest xmm0,xmm1
            (&[0x0f, 0x57, 0xc1], 6, OpClass::Logic),           // xorps xmm0,xmm1
            (&[0x66, 0x0f, 0xef, 0xc1], 7, OpClass::Logic),     // pxor xmm0,xmm1
        ] {
            let instr = decode(instruction);
            let encoding = instruction_encoding(&instr).unwrap();
            let before = run(&[&code], 8).stats;
            code.extend_from_slice(instruction);
            let after = run(&[&code], 8).stats;
            assert_eq!(after.hazards.fp_int_cross, crossings, "{:?}", instr.code());
            let count = |stats: &AnalysisStats| {
                cell(stats, SimdWidth::W128, class, MemMode::RegOnly, encoding)
            };
            assert_eq!(count(&after), count(&before) + 1, "{:?}", instr.code());
        }
    }

    #[test]
    fn register_copies_retain_known_domains_and_memory_loads_clear_them() {
        let int = [0xc5, 0xe9, 0xdb, 0xcb]; // vpand xmm1,xmm2,xmm3
        let fp = [0xc5, 0xf8, 0x58, 0xc3]; // vaddps xmm0,xmm0,xmm3
        let use_as_fp = fp;
        let use_as_int = [0xc5, 0xf9, 0xfe, 0xc3]; // vpaddd xmm0,xmm0,xmm3
        for (copy, consumer, crossings) in [
            (&[0xc5, 0xf8, 0x28, 0xc1][..], use_as_fp, 1), // vmovaps xmm0,xmm1
            (&[0xf3, 0x0f, 0x7e, 0xc1], use_as_fp, 1),     // movq xmm0,xmm1
            (&[0xc5, 0xf9, 0x6f, 0xc8], [0xc5, 0xf1, 0xfe, 0xcb], 1), // vmovdqa xmm1,xmm0; vpaddd xmm1,xmm1,xmm3
            (&[0xc5, 0xf8, 0x28, 0x04, 0x24], use_as_int, 0),         // vmovaps xmm0,[rsp]
            (&[0x62, 0xf1, 0x7c, 0x09, 0x28, 0xc1], use_as_fp, 0), // vmovaps xmm0{k1},xmm1 (mixed)
            (&[0x62, 0xf1, 0x7c, 0x89, 0x28, 0xc1], use_as_fp, 1), // vmovaps xmm0{k1}{z},xmm1
            (&[0xf3, 0x0f, 0x10, 0xc1], use_as_fp, 0),             // movss xmm0,xmm1 (mixed)
            (&[0xc5, 0xf2, 0x10, 0xc2], use_as_fp, 0), // vmovss xmm0,xmm1,xmm2 (unknown xmm2)
            (&[0xc5, 0xf2, 0x10, 0xc9], [0xc5, 0xf0, 0x58, 0xcb], 1), // vmovss xmm1,xmm1,xmm1; vaddps xmm1,xmm1,xmm3
        ] {
            let code = [&int[..], &fp, copy, &consumer].concat();
            let stats = run(&[&code], 8).stats;
            assert_eq!(stats.hazards.fp_int_cross, crossings, "{copy:02x?}");
        }
    }

    #[test]
    fn domain_conversions_read_incoming_values_and_track_high_register_aliases() {
        let mut code = Vec::new();
        for (instruction, crossings) in [
            ([0x62, 0x61, 0x75, 0x48, 0xdb, 0xfa], 0), // vpandd zmm31,zmm1,zmm2
            ([0x62, 0x01, 0x04, 0x00, 0x58, 0xf7], 1), // vaddps xmm30,xmm31,xmm31
            ([0x62, 0x01, 0x7c, 0x08, 0x5b, 0xfe], 2), // vcvtdq2ps xmm31,xmm30
            ([0x62, 0x01, 0x7d, 0x08, 0x5b, 0xff], 2), // vcvtps2dq xmm31,xmm31
            ([0x62, 0x01, 0x0c, 0x00, 0x58, 0xf7], 3), // vaddps xmm30,xmm30,xmm31
        ] {
            let instr = decode(&instruction);
            code.extend_from_slice(&instruction);
            assert_eq!(
                run(&[&code], 8).stats.hazards.fp_int_cross,
                crossings,
                "{:?}",
                instr.code()
            );
        }
    }

    #[test]
    fn zero_idioms_clear_only_the_domains_they_overwrite() {
        let fp = [0xc5, 0xf8, 0x58, 0xc3]; // vaddps xmm0,xmm0,xmm3
        let consume = [0xc5, 0xf9, 0xfe, 0xc3]; // vpaddd xmm0,xmm0,xmm3
        for (zero, crossings) in [
            (&[0x66, 0x0f, 0xef, 0xc0][..], 0),         // pxor xmm0,xmm0
            (&[0xc5, 0xf9, 0xef, 0xc0], 0),             // vpxor xmm0,xmm0,xmm0
            (&[0x62, 0xf1, 0x7d, 0x09, 0xef, 0xc0], 1), // vpxord xmm0{k1},xmm0,xmm0
            (&[0x62, 0xf1, 0x7d, 0x89, 0xef, 0xc0], 0), // vpxord xmm0{k1}{z},xmm0,xmm0
            (&[0x62, 0xf1, 0x7d, 0x08, 0xef, 0xd0], 1), // vpxord xmm2,xmm0,xmm0
        ] {
            let code = [&fp[..], zero, &consume].concat();
            let stats = run(&[&code], 8).stats;
            let encoding = instruction_encoding(&decode(zero)).unwrap();
            assert_eq!(stats.hazards.fp_int_cross, crossings, "{zero:02x?}");
            assert_eq!(
                cell(
                    &stats,
                    SimdWidth::W128,
                    OpClass::ZeroIdiom,
                    MemMode::RegOnly,
                    encoding
                ),
                1
            );
        }
    }

    #[test]
    fn domain_tracking_keeps_control_flow_barriers() {
        let write_int = [0xc5, 0xf1, 0xdb, 0xc2]; // vpand xmm0,xmm1,xmm2
        let read_fp = [0xc5, 0xf8, 0x58, 0xd8]; // vaddps xmm3,xmm0,xmm0
        for boundary in [&[0x74, 0][..], &[0xeb, 0], &[0xe8, 0, 0, 0, 0], &[0xc3]] {
            let code = [&write_int[..], boundary, &read_fp].concat();
            assert_eq!(run(&[&code], 8).stats.hazards.fp_int_cross, 0);
        }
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
