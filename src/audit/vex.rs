//! Read-only feasibility estimates. A site is a conditional, local equivalence
//! under single entry, AVX enabled and (for FP operations) masked exceptions.
//! Neither static decoding nor a round trip through iced proves reachability.
use super::{instruction_encoding, is_padding, simd_width};
use crate::audit::model::{BinaryFormat, Encoding, FunctionSpan, LoadedImage};
use iced_x86::{
    Code, Decoder, DecoderOptions, Encoder, EncodingKind, FlowControl, Formatter, Instruction,
    InstructionInfoFactory, IntelFormatter, Mnemonic, OpAccess, OpKind, Register,
};
use rayon::prelude::*;
use serde::Serialize;
use std::fmt::Write as _;

// Only full-width legacy register copies. Both opcode directions can encode
// register-to-register moves. MOVSS/MOVSD leave part of the old XMM live.
fn copy(i: &Instruction) -> bool {
    i.encoding() == EncodingKind::Legacy
        && matches!(
            i.mnemonic(),
            Mnemonic::Movaps
                | Mnemonic::Movups
                | Mnemonic::Movapd
                | Mnemonic::Movupd
                | Mnemonic::Movdqa
                | Mnemonic::Movdqu
        )
        && xmm_pair(i)
        && i.op0_register() != i.op1_register()
}

fn xmm_pair(i: &Instruction) -> bool {
    i.op_count() == 2
        && i.op0_kind() == OpKind::Register
        && i.op1_kind() == OpKind::Register
        && i.op0_register().is_xmm()
        && i.op1_register().is_xmm()
}

// All rules preserve operand order. The boolean identifies operations that
// could trap after the original copy has already changed architectural state.
fn rule(code: Code) -> Option<(Code, bool)> {
    use Code::*;
    Some(match code {
        Addps_xmm_xmmm128 => (VEX_Vaddps_xmm_xmm_xmmm128, true),
        Addpd_xmm_xmmm128 => (VEX_Vaddpd_xmm_xmm_xmmm128, true),
        Addss_xmm_xmmm32 => (VEX_Vaddss_xmm_xmm_xmmm32, true),
        Addsd_xmm_xmmm64 => (VEX_Vaddsd_xmm_xmm_xmmm64, true),
        Subps_xmm_xmmm128 => (VEX_Vsubps_xmm_xmm_xmmm128, true),
        Subpd_xmm_xmmm128 => (VEX_Vsubpd_xmm_xmm_xmmm128, true),
        Subss_xmm_xmmm32 => (VEX_Vsubss_xmm_xmm_xmmm32, true),
        Subsd_xmm_xmmm64 => (VEX_Vsubsd_xmm_xmm_xmmm64, true),
        Mulps_xmm_xmmm128 => (VEX_Vmulps_xmm_xmm_xmmm128, true),
        Mulpd_xmm_xmmm128 => (VEX_Vmulpd_xmm_xmm_xmmm128, true),
        Mulss_xmm_xmmm32 => (VEX_Vmulss_xmm_xmm_xmmm32, true),
        Mulsd_xmm_xmmm64 => (VEX_Vmulsd_xmm_xmm_xmmm64, true),
        Divps_xmm_xmmm128 => (VEX_Vdivps_xmm_xmm_xmmm128, true),
        Divpd_xmm_xmmm128 => (VEX_Vdivpd_xmm_xmm_xmmm128, true),
        Divss_xmm_xmmm32 => (VEX_Vdivss_xmm_xmm_xmmm32, true),
        Divsd_xmm_xmmm64 => (VEX_Vdivsd_xmm_xmm_xmmm64, true),
        Minps_xmm_xmmm128 => (VEX_Vminps_xmm_xmm_xmmm128, true),
        Minpd_xmm_xmmm128 => (VEX_Vminpd_xmm_xmm_xmmm128, true),
        Minss_xmm_xmmm32 => (VEX_Vminss_xmm_xmm_xmmm32, true),
        Minsd_xmm_xmmm64 => (VEX_Vminsd_xmm_xmm_xmmm64, true),
        Maxps_xmm_xmmm128 => (VEX_Vmaxps_xmm_xmm_xmmm128, true),
        Maxpd_xmm_xmmm128 => (VEX_Vmaxpd_xmm_xmm_xmmm128, true),
        Maxss_xmm_xmmm32 => (VEX_Vmaxss_xmm_xmm_xmmm32, true),
        Maxsd_xmm_xmmm64 => (VEX_Vmaxsd_xmm_xmm_xmmm64, true),
        Andps_xmm_xmmm128 => (VEX_Vandps_xmm_xmm_xmmm128, false),
        Andpd_xmm_xmmm128 => (VEX_Vandpd_xmm_xmm_xmmm128, false),
        Andnps_xmm_xmmm128 => (VEX_Vandnps_xmm_xmm_xmmm128, false),
        Andnpd_xmm_xmmm128 => (VEX_Vandnpd_xmm_xmm_xmmm128, false),
        Orps_xmm_xmmm128 => (VEX_Vorps_xmm_xmm_xmmm128, false),
        Orpd_xmm_xmmm128 => (VEX_Vorpd_xmm_xmm_xmmm128, false),
        Xorps_xmm_xmmm128 => (VEX_Vxorps_xmm_xmm_xmmm128, false),
        Xorpd_xmm_xmmm128 => (VEX_Vxorpd_xmm_xmm_xmmm128, false),
        Pand_xmm_xmmm128 => (VEX_Vpand_xmm_xmm_xmmm128, false),
        Pandn_xmm_xmmm128 => (VEX_Vpandn_xmm_xmm_xmmm128, false),
        Por_xmm_xmmm128 => (VEX_Vpor_xmm_xmm_xmmm128, false),
        Pxor_xmm_xmmm128 => (VEX_Vpxor_xmm_xmm_xmmm128, false),
        Paddb_xmm_xmmm128 => (VEX_Vpaddb_xmm_xmm_xmmm128, false),
        Paddw_xmm_xmmm128 => (VEX_Vpaddw_xmm_xmm_xmmm128, false),
        Paddd_xmm_xmmm128 => (VEX_Vpaddd_xmm_xmm_xmmm128, false),
        Paddq_xmm_xmmm128 => (VEX_Vpaddq_xmm_xmm_xmmm128, false),
        Psubb_xmm_xmmm128 => (VEX_Vpsubb_xmm_xmm_xmmm128, false),
        Psubw_xmm_xmmm128 => (VEX_Vpsubw_xmm_xmm_xmmm128, false),
        Psubd_xmm_xmmm128 => (VEX_Vpsubd_xmm_xmm_xmmm128, false),
        Psubq_xmm_xmmm128 => (VEX_Vpsubq_xmm_xmm_xmmm128, false),
        Pmullw_xmm_xmmm128 => (VEX_Vpmullw_xmm_xmm_xmmm128, false),
        _ => return None,
    })
}

#[derive(Default, Debug, Serialize)]
struct Counts {
    instructions: u64,
    simd: u64,
    legacy_simd: u64,
    invalid_decodes: u64,
    register_copies: u64,
    alternate_entries: u64,
    pairs: u64,
    fp_pairs: u64,
    upper_zero: u64,
    upper_zero_non_fp: u64,
    potential_bytes_saved: u64,
}

impl Counts {
    fn include(&mut self, other: &Self) {
        self.instructions += other.instructions;
        self.simd += other.simd;
        self.legacy_simd += other.legacy_simd;
        self.invalid_decodes += other.invalid_decodes;
        self.register_copies += other.register_copies;
        self.alternate_entries += other.alternate_entries;
        self.pairs += other.pairs;
        self.fp_pairs += other.fp_pairs;
        self.upper_zero += other.upper_zero;
        self.upper_zero_non_fp += other.upper_zero_non_fp;
        self.potential_bytes_saved += other.potential_bytes_saved;
    }
}

#[derive(Debug, Serialize)]
struct Site {
    copy_rva: u64,
    operation_rva: u64,
    before: String,
    after: String,
    bytes_saved: usize,
    upper_known_zero: bool,
    requires_masked_fp: bool,
}

#[derive(Debug, Serialize)]
struct Function {
    function_rva: u64,
    counts: Counts,
    sites: Vec<Site>,
}

#[derive(Serialize)]
struct Report {
    scope: &'static str,
    assumptions: &'static str,
    totals: Counts,
    functions_with_pairs: usize,
    functions: Vec<Function>,
}

// Collect direct entry points across the *whole image*, including calls and
// targets in the middle of an instruction. Per-function CFGs miss those edges.
fn entry_points(image: &LoadedImage) -> Vec<u64> {
    let mut entries: Vec<_> = image
        .functions
        .par_iter()
        .flat_map_iter(|span| {
            Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE)
                .into_iter()
                .filter_map(|i| {
                    matches!(
                        i.op0_kind(),
                        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
                    )
                    .then(|| i.near_branch_target())
                })
        })
        .collect();
    entries.extend(image.native_symbols.keys().copied());
    entries.par_sort_unstable();
    entries.dedup();
    entries
}

fn bit(reg: Register) -> u32 {
    1u32 << reg.number()
}

struct Scanner {
    info: InstructionInfoFactory,
    fmt: IntelFormatter,
    encoder: Encoder,
}

impl Scanner {
    fn new() -> Self {
        Self {
            info: InstructionInfoFactory::new(),
            fmt: IntelFormatter::new(),
            encoder: Encoder::new(64),
        }
    }

    // Track only facts established in this straight-line region. Never use
    // ABI volatility or absence of YMM instructions as evidence of zero.
    fn update_upper(&mut self, mask: u32, i: &Instruction) -> u32 {
        if i.flow_control() != FlowControl::Next || i.is_invalid() {
            return 0;
        }
        if matches!(i.mnemonic(), Mnemonic::Vzeroupper | Mnemonic::Vzeroall) {
            return 0xffff;
        }
        if i.encoding() == EncodingKind::Legacy && simd_width(i).is_some() {
            return mask;
        }
        if i.encoding() == EncodingKind::VEX
            && i.op0_kind() == OpKind::Register
            && i.op0_register().is_xmm()
            && self.info.info(i).op0_access() == OpAccess::Write
        {
            // Keep only the explicit destination fact. Other instructions,
            // including state restores and unknown implicit writes, are barriers.
            return bit(i.op0_register());
        }
        0
    }

    fn site(
        &mut self,
        base: u64,
        mov: &Instruction,
        op: &Instruction,
        code: Code,
        fp: bool,
        upper: u32,
    ) -> Result<Site, String> {
        let dst = mov.op0_register();
        let lhs = mov.op1_register();
        let rhs = if op.op1_register() == dst {
            lhs
        } else {
            op.op1_register()
        };
        let vex = Instruction::with3(code, dst, lhs, rhs).map_err(|e| e.to_string())?;
        let size = self
            .encoder
            .encode(&vex, mov.ip())
            .map_err(|e| e.to_string())?;
        let mut bytes = self.encoder.take_buffer();
        let decoded = Decoder::new(64, &bytes, DecoderOptions::NONE).decode();
        if decoded.code() != code
            || decoded.len() != bytes.len()
            || decoded.op0_register() != dst
            || decoded.op1_register() != lhs
            || decoded.op2_register() != rhs
            || decoded.encoding() != EncodingKind::VEX
        {
            return Err(format!("VEX validation failed at {:#x}", mov.ip()));
        }
        bytes.clear();
        self.encoder.set_buffer(bytes);
        let mut before = String::new();
        let mut after = String::new();
        self.fmt.format(mov, &mut before);
        before.push_str(" ; ");
        self.fmt.format(op, &mut before);
        self.fmt.format(&decoded, &mut after);
        Ok(Site {
            copy_rva: mov.ip() - base,
            operation_rva: op.ip() - base,
            before,
            after,
            bytes_saved: (mov.len() + op.len())
                .checked_sub(size)
                .ok_or("VEX form grew")?,
            upper_known_zero: upper & bit(dst) != 0,
            requires_masked_fp: fp,
        })
    }

    fn scan(
        &mut self,
        image: &LoadedImage,
        span: &FunctionSpan,
        entries: &[u64],
    ) -> Result<Function, String> {
        let base = image.image_base;
        let function_rva = span
            .start_va
            .checked_sub(base)
            .ok_or("function below image base")?;
        let mut counts = Counts::default();
        let mut sites = Vec::new();
        let mut upper = 0;
        let mut pending: Option<(Instruction, bool)> = None;
        let mut targets = &entries[entries.partition_point(|&va| va < span.start_va)..];
        for i in Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE) {
            let split = targets.partition_point(|&va| va < i.next_ip());
            let interior = split > 0 && targets[split - 1] > i.ip();
            targets = &targets[split..];
            if split > 0 {
                upper = 0;
            }
            if i.is_invalid() {
                if image.format == BinaryFormat::RyuJit {
                    return Err(format!(
                        "invalid or truncated JIT instruction at {:#x}",
                        i.ip()
                    ));
                }
                counts.invalid_decodes += 1;
            } else if !is_padding(i.mnemonic()) {
                counts.instructions += 1;
                if simd_width(&i).is_some()
                    && let Some(enc) = instruction_encoding(&i)
                {
                    counts.simd += 1;
                    counts.legacy_simd += u64::from(enc == Encoding::Legacy);
                }
            }

            // Consume a copy exactly once, even across ignored padding. No
            // intervening instruction can observe the copy or change either input.
            if let Some((mov, mid_copy)) = pending.take()
                && let Some((code, fp)) = rule(i.code())
                && xmm_pair(&i)
                && i.op0_register() == mov.op0_register()
            {
                if mid_copy || split > 0 {
                    counts.alternate_entries += 1;
                } else {
                    let site = self.site(base, &mov, &i, code, fp, upper)?;
                    counts.pairs += 1;
                    counts.fp_pairs += u64::from(fp);
                    counts.upper_zero += u64::from(site.upper_known_zero);
                    counts.upper_zero_non_fp += u64::from(site.upper_known_zero && !fp);
                    counts.potential_bytes_saved += site.bytes_saved as u64;
                    sites.push(site);
                }
            }
            if copy(&i) {
                counts.register_copies += 1;
                pending = Some((i, interior));
            }
            upper = if interior {
                0
            } else {
                self.update_upper(upper, &i)
            };
        }
        Ok(Function {
            function_rva,
            counts,
            sites,
        })
    }
}

fn analyze(image: &LoadedImage, top: Option<usize>) -> Result<Report, String> {
    let entries = entry_points(image);
    let mut totals = Counts::default();
    let mut functions: Vec<_> = image
        .functions
        .par_iter()
        .map_init(Scanner::new, |scanner, span| {
            scanner.scan(image, span, &entries)
        })
        .collect::<Result<_, _>>()?;
    functions.retain(|f| {
        totals.include(&f.counts);
        !f.sites.is_empty()
    });
    let functions_with_pairs = functions.len();
    functions.sort_unstable_by_key(|f| (std::cmp::Reverse(f.counts.pairs), f.function_rva));
    if let Some(n) = top {
        functions.truncate(n);
    }
    Ok(Report {
        scope: "static adjacent register pairs, no execution or rewriting",
        assumptions: "AVX enabled, single entry, zero destination upper bits, masked FP exceptions for FP pairs",
        totals,
        functions_with_pairs,
        functions,
    })
}

fn share(part: u64, total: u64) -> String {
    if total == 0 {
        return "n/a".into();
    }
    format!("{:.4}%", 100.0 * part as f64 / total as f64)
}

pub(crate) fn output(
    image: &LoadedImage,
    top: Option<usize>,
    json: bool,
) -> Result<String, String> {
    let report = analyze(image, top.or((!json).then_some(5)))?;
    if json {
        return serde_json::to_string(&report)
            .map(|s| s + "\n")
            .map_err(|e| e.to_string());
    }
    let c = &report.totals;
    let mut out = format!(
        "SSE to VEX. {}.\n\
         {} instructions, {} SIMD ({}), {} legacy ({} of SIMD)\n\
         {} full XMM register copies, {} adjacent pairs ({} of legacy)\n\
         Potential reduction: {} of static instructions, {} encoded bytes\n\
         Upper bits known zero: {} pairs ({} non-FP), unknown: {}\n\
         FP pairs requiring masked exceptions: {}\n\
         Excluded alternate entries: {}. Invalid decodes: {}.\n\
         Assumptions: {}.\n\
         Showing {} of {} functions ranked by pair count.\n",
        report.scope,
        c.instructions,
        c.simd,
        share(c.simd, c.instructions),
        c.legacy_simd,
        share(c.legacy_simd, c.simd),
        c.register_copies,
        c.pairs,
        share(c.pairs, c.legacy_simd),
        share(c.pairs, c.instructions),
        c.potential_bytes_saved,
        c.upper_zero,
        c.upper_zero_non_fp,
        c.pairs - c.upper_zero,
        c.fp_pairs,
        c.alternate_entries,
        c.invalid_decodes,
        report.assumptions,
        report.functions.len(),
        report.functions_with_pairs,
    );
    for f in &report.functions {
        let _ = writeln!(
            out,
            "Function {:#x}  {} pairs / {} instructions",
            f.function_rva, f.counts.pairs, f.counts.instructions
        );
        for s in f.sites.iter().take(2) {
            let _ = writeln!(
                out,
                "  {:#x}  {} -> {}  [{}{}]",
                s.copy_rva,
                s.before,
                s.after,
                if s.upper_known_zero {
                    "upper zero"
                } else {
                    "upper unknown"
                },
                if s.requires_masked_fp { ", FP" } else { "" }
            );
        }
    }
    Ok(out)
}
