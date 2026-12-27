//! Replace RIP-relative SIMD loads from proven all-zero `.rdata` constants
//! with zero-latency self-XOR zeroing idioms (`vxorps`/`vxorpd`/`vpxor` or
//! legacy `xorps`/`xorpd`/`pxor` when upper lanes must be preserved).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{Code, EncodingKind, Instruction, Mnemonic, OpKind, Register};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, MachineInsn, NUM_GPRS, is_rdata_all_zero, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
use crate::optimize::rewrite::encoder::format_disassembly;
use crate::optimize::verify::verify_candidate;

use super::PassContext;

fn record_exclusion(exclusions: &mut BTreeMap<String, u64>, reason: ExclusionReason) {
    *exclusions.entry(reason.as_str().to_owned()).or_insert(0) += 1;
}

fn live_gpr_mask(gprs: &[u8; NUM_GPRS]) -> u16 {
    let mut mask = 0u16;
    for (idx, &bytes) in gprs.iter().enumerate() {
        if bytes != 0 {
            mask |= 1u16 << idx;
        }
    }
    mask
}

fn xmm_reg_for_index(reg: Register) -> Option<Register> {
    let idx = reg.number();
    if idx >= 16 {
        return None;
    }
    let xmms = [
        Register::XMM0,
        Register::XMM1,
        Register::XMM2,
        Register::XMM3,
        Register::XMM4,
        Register::XMM5,
        Register::XMM6,
        Register::XMM7,
        Register::XMM8,
        Register::XMM9,
        Register::XMM10,
        Register::XMM11,
        Register::XMM12,
        Register::XMM13,
        Register::XMM14,
        Register::XMM15,
    ];
    xmms.get(idx).copied()
}

#[derive(Clone, Copy)]
enum ZeroDomain {
    Ps,
    Pd,
    Int,
}

fn classify_zero_load(instr: &Instruction) -> Option<(bool, ZeroDomain)> {
    if instr.op_count() != 2
        || instr.op0_kind() != OpKind::Register
        || instr.op1_kind() != OpKind::Memory
        || !instr.is_ip_rel_memory_operand()
    {
        return None;
    }
    let dst = instr.op0_register();
    if !(dst.is_xmm() || dst.is_ymm()) {
        return None;
    }
    match instr.mnemonic() {
        Mnemonic::Vmovaps | Mnemonic::Vmovups => Some((true, ZeroDomain::Ps)),
        Mnemonic::Vmovapd | Mnemonic::Vmovupd => Some((true, ZeroDomain::Pd)),
        Mnemonic::Vmovdqa | Mnemonic::Vmovdqu => Some((true, ZeroDomain::Int)),
        Mnemonic::Movaps | Mnemonic::Movups => Some((false, ZeroDomain::Ps)),
        Mnemonic::Movapd | Mnemonic::Movupd => Some((false, ZeroDomain::Pd)),
        Mnemonic::Movdqa | Mnemonic::Movdqu => Some((false, ZeroDomain::Int)),
        _ => None,
    }
}

fn build_vex_zero(
    dst_xmm: Register,
    domain: ZeroDomain,
) -> Result<(Instruction, &'static str), String> {
    let (code, rule_id) = match domain {
        ZeroDomain::Ps => (Code::VEX_Vxorps_xmm_xmm_xmmm128, "rdata_zero_to_vxorps"),
        ZeroDomain::Pd => (Code::VEX_Vxorpd_xmm_xmm_xmmm128, "rdata_zero_to_vxorpd"),
        ZeroDomain::Int => (Code::VEX_Vpxor_xmm_xmm_xmmm128, "rdata_zero_to_vpxor"),
    };
    let insn = Instruction::with3(code, dst_xmm, dst_xmm, dst_xmm)
        .map_err(|e| format!("failed to construct {rule_id}: {e}"))?;
    Ok((insn, rule_id))
}

fn build_legacy_zero(
    dst_xmm: Register,
    domain: ZeroDomain,
) -> Result<(Instruction, &'static str), String> {
    let (code, rule_id) = match domain {
        ZeroDomain::Ps => (Code::Xorps_xmm_xmmm128, "rdata_zero_to_xorps"),
        ZeroDomain::Pd => (Code::Xorpd_xmm_xmmm128, "rdata_zero_to_xorpd"),
        ZeroDomain::Int => (Code::Pxor_xmm_xmmm128, "rdata_zero_to_pxor"),
    };
    let insn = Instruction::with2(code, dst_xmm, dst_xmm)
        .map_err(|e| format!("failed to construct {rule_id}: {e}"))?;
    Ok((insn, rule_id))
}

fn has_preceding_vex_in_block(insns: &[MachineInsn], up_to: usize) -> bool {
    for prev in insns[..up_to].iter().rev() {
        if matches!(
            prev.instr.mnemonic(),
            Mnemonic::Vzeroupper | Mnemonic::Vzeroall
        ) {
            return false;
        }
        if prev.instr.encoding() == EncodingKind::VEX {
            return true;
        }
    }
    false
}

/// Discover and verify `.rdata` all-zero SIMD load replacements across a function.
pub fn run(
    ctx: &PassContext<'_>,
    span: &FunctionSpan,
    cfg: &FunctionCfg,
    liveness: &FunctionLiveness,
    block_insns: &[Vec<MachineInsn>],
    _block_dags: &[BlockDag],
) -> (Vec<Candidate>, BTreeMap<String, u64>) {
    let mut candidates = Vec::new();
    let mut exclusions = BTreeMap::new();

    if block_insns.is_empty() || cfg.blocks.is_empty() {
        return (candidates, exclusions);
    }

    let flat_insns: Vec<MachineInsn> = block_insns.iter().flat_map(|b| b.iter().cloned()).collect();
    let fn_rva = span.start_va.saturating_sub(ctx.image.image_base);

    for (block_id, insns) in block_insns.iter().enumerate() {
        let Some(block) = cfg.blocks.get(block_id) else {
            continue;
        };
        let block_start = block.insn_range.start;

        for (local_idx, insn) in insns.iter().enumerate() {
            let Some((is_vex, domain)) = classify_zero_load(&insn.instr) else {
                continue;
            };
            let target_va = insn.instr.ip_rel_memory_address();
            let dst_reg = insn.instr.op0_register();
            let mem_size = if dst_reg.is_ymm() { 32 } else { 16 };
            if is_rdata_all_zero(ctx.image, target_va, mem_size) != Some(true) {
                continue;
            }

            let Some((dst_idx, _)) = vec_info(dst_reg) else {
                record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                continue;
            };
            let Some(dst_xmm) = xmm_reg_for_index(dst_reg) else {
                record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                continue;
            };

            let global_idx = block_start + local_idx;
            if global_idx >= flat_insns.len() {
                record_exclusion(&mut exclusions, ExclusionReason::UnknownControlFlow);
                continue;
            }

            let start_va = insn.address;
            let end_va = start_va.saturating_add(insn.bytes.len() as u64);
            if ctx.targets.has_interior(start_va, end_va) {
                record_exclusion(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let upper_zero_mask =
                liveness.upper_known_zero_before_insn(cfg, &flat_insns, block_id, global_idx);
            let live_after = liveness.live_after_insn(cfg, &flat_insns, block_id, global_idx);
            let live_gprs = live_gpr_mask(&live_after.gprs);
            let live_simd = live_after.simd;
            let live_flags = live_after.flags;

            let upper_safe_for_vex = dst_reg.is_ymm()
                || !live_after.is_upper_lanes_live(dst_idx)
                || (upper_zero_mask & (1u16 << dst_idx)) != 0;

            let prefer_vex =
                is_vex || (upper_safe_for_vex && has_preceding_vex_in_block(insns, local_idx));
            let (repl_insn, rule_id) = if prefer_vex {
                match build_vex_zero(dst_xmm, domain) {
                    Ok(pair) => pair,
                    Err(_) => {
                        record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                        continue;
                    }
                }
            } else {
                match build_legacy_zero(dst_xmm, domain) {
                    Ok(pair) => pair,
                    Err(_) => {
                        record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                        continue;
                    }
                }
            };

            let orig = [insn.instr];
            let repl = [repl_insn];
            let new_bytes = match encode_instructions(&repl, start_va) {
                Ok(b) => b,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            if new_bytes.len() > insn.bytes.len() {
                record_exclusion(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                rule_id,
                live_gprs,
                &live_simd,
                live_flags,
                upper_zero_mask,
                true,
            );
            if proof.status != VerificationStatus::Proven {
                record_exclusion(&mut exclusions, ExclusionReason::InsufficientProof);
                continue;
            }

            let cost_delta = compare_sequences(&orig, &repl);
            if !zen2_profitable(&cost_delta) {
                record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            let orig_bytes = insn.bytes.clone();
            let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
            let orig_asm = format_disassembly(&orig_bytes, start_va);
            let new_asm = format_disassembly(&new_bytes, start_va);
            let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);

            candidates.push(Candidate {
                id,
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(ctx.image.image_base),
                end_rva: end_va.saturating_sub(ctx.image.image_base),
                pass: PassId::RdataZeroIdiom,
                rule_id: rule_id.to_owned(),
                description: format!(
                    "Replace zero .rdata load from {target_va:#x} ({mem_size}B) with zero-latency self-xor idiom"
                ),
                orig_bytes,
                new_bytes,
                orig_asm,
                new_asm,
                bytes_saved,
                cost_delta: Some(cost_delta),
                proof: Some(proof),
                excluded: None,
            });
        }
    }

    (candidates, exclusions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::{BinaryFormat, CallAbi, LoadedImage};
    use crate::optimize::analysis::{WholeImageTargets, analyze_function_liveness};
    use crate::optimize::model::OptMode;
    use iced_x86::{Decoder, DecoderOptions, Encoder, InstructionInfoFactory, MemoryOperand};
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicU64;

    fn build_fixture(
        insns: &[Instruction],
        rdata: BTreeMap<u64, Vec<u8>>,
        targets: BTreeSet<u64>,
    ) -> (
        LoadedImage,
        FunctionSpan,
        FunctionCfg,
        FunctionLiveness,
        Vec<Vec<MachineInsn>>,
        Vec<BlockDag>,
        WholeImageTargets,
    ) {
        let base = 0x1000u64;
        let mut encoder = Encoder::new(64);
        let mut ip = base;
        for i in insns {
            let len = encoder.encode(i, ip).expect("encode");
            ip += len as u64;
        }
        let bytes = encoder.take_buffer();
        let span = FunctionSpan {
            start_va: base,
            end_va: base + bytes.len() as u64,
            bytes: bytes.clone(),
            raw_name: Some("test_rdata_zero".into()),
            section_index: Some(0),
        };
        let wt = WholeImageTargets::from_targets(targets);
        let cfg = FunctionCfg::build(&span, Some(&wt));
        let mut factory = InstructionInfoFactory::new();
        let mut decoder = Decoder::with_ip(64, &bytes, base, DecoderOptions::NONE);
        let mut flat = Vec::new();
        while decoder.can_decode() {
            let instr = decoder.decode();
            let off = (instr.ip() - base) as usize;
            let raw = bytes[off..off + instr.len()].to_vec();
            flat.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        let liveness = analyze_function_liveness(&cfg, &flat, CallAbi::Win64);
        let mut block_insns = Vec::new();
        let mut block_dags = Vec::new();
        for blk in &cfg.blocks {
            let slice = flat[blk.insn_range.clone()].to_vec();
            block_dags.push(BlockDag::build(&slice));
            block_insns.push(slice);
        }
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x4000,
            functions: vec![span.clone()],
            rdata_bytes: rdata,
            ..LoadedImage::default()
        };
        (image, span, cfg, liveness, block_insns, block_dags, wt)
    }

    #[test]
    fn replaces_vmovaps_ymm_zero_rdata_with_vxorps_xmm() {
        let mem = MemoryOperand::with_base_displ(Register::RIP, 0x3000);
        let seq = [
            Instruction::with2(Code::VEX_Vmovaps_ymm_ymmm256, Register::YMM0, mem).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let rdata = BTreeMap::from([(0x3000u64, vec![0u8; 32])]);
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, rdata, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].pass, PassId::RdataZeroIdiom);
        assert_eq!(cands[0].rule_id, "rdata_zero_to_vxorps");
        assert_eq!(cands[0].new_bytes.len(), 4);
        assert!(cands[0].bytes_saved > 0);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn replaces_vmovdqu_zero_rdata_with_vpxor() {
        let mem = MemoryOperand::with_base_displ(Register::RIP, 0x3000);
        let seq = [
            Instruction::with2(Code::VEX_Vmovdqu_xmm_xmmm128, Register::XMM0, mem).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let rdata = BTreeMap::from([(0x3000u64, vec![0u8; 16])]);
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, rdata, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "rdata_zero_to_vpxor");
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn replaces_legacy_sse_zero_load_in_clean_region_with_xorps() {
        let mem = MemoryOperand::with_base_displ(Register::RIP, 0x3000);
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, mem).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let rdata = BTreeMap::from([(0x3000u64, vec![0u8; 16])]);
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq, rdata, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "rdata_zero_to_xorps");
        assert_eq!(cands[0].new_bytes.len(), 3);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn skips_nonzero_and_truncated_rdata_loads() {
        let mem = MemoryOperand::with_base_displ(Register::RIP, 0x3000);
        let seq = [
            Instruction::with2(Code::VEX_Vmovaps_ymm_ymmm256, Register::YMM0, mem).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        // Non-zero byte in upper half.
        let mut bad_bytes = vec![0u8; 32];
        bad_bytes[24] = 1;
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(
            &seq,
            BTreeMap::from([(0x3000u64, bad_bytes)]),
            BTreeSet::new(),
        );
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());

        // Truncated (only 16 zero bytes for a 32-byte YMM load).
        let (image2, span2, cfg2, liveness2, bi2, bd2, wt2) = build_fixture(
            &seq,
            BTreeMap::from([(0x3000u64, vec![0u8; 16])]),
            BTreeSet::new(),
        );
        let ctx2 = PassContext {
            image: &image2,
            targets: &wt2,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands2, _) = run(&ctx2, &span2, &cfg2, &liveness2, &bi2, &bd2);
        assert!(cands2.is_empty());
    }
}
