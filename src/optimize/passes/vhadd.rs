//! Rewrite microcoded horizontal FP additions (`vhaddps`/`haddps`) into
//! fast-path shuffle + add sequences when lane liveness, byte-size budget,
//! symbolic equivalence proof, and AMD Zen 2 cost model all pass.
//!
//! Exact in-place byte-length limits (never bypassing `verify_candidate`):
//! - Single reg-reg `vhaddps` is 4B (2-byte VEX) or 5B (3-byte VEX).
//!   - Lane-0 `vmovshdup + vaddss` / `vmovshdup + vaddps` = 8B (> 4B/5B).
//!   - Lane-0 `vshufps + vaddss` = 9B (> 4B/5B).
//!   - Full `vshufps + vshufps + vaddps` = 14B (> 4B/5B).
//! - Double `vhaddps dst, src, src; vhaddps dst, dst, dst` (e.g. `avx2_dot_vhadd.exe`
//!   `140001bdc..140001be0: vhaddps ymm5, ymm2, ymm2; vhaddps ymm5, ymm5, ymm5`) is 8B.
//!   Computing `(a0+a1)+(a2+a3)` with non-horizontal adds requires 2 shuffles + 2 adds:
//!   - XMM: `vmovshdup` (4B) + `vaddps` (4B) + `vmovhlps` (4B) + `vaddss` (4B) = 16B (> 8B).
//!   - YMM: `vmovshdup` (4B) + `vaddps` (4B) + `vshufps` (5B) + `vaddps` (4B) = 17B (> 8B).
//!   No 2-instruction sequence (<= 8B) can sum 4 independent floats without `vhaddps`.
//! - 3-instruction `vhaddps` group (`140001bd0..140001bd8`: `vhaddps ymm4, ymm4, ymm5;
//!   vhaddps ymm5, ymm2, ymm3; vhaddps ymm4, ymm5, ymm4`) is 12B. It computes 4 independent
//!   4-wide horizontal sums (12 FP adds across 4 YMM registers); even a single-lane
//!   reduction needs 17B (> 12B), and full 4-sum requires >= 32B.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{Code, EncodingKind, Instruction, Mnemonic, OpKind, Register};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, LANE_0_32, LANE_UPPER_ALL, MachineInsn, NUM_GPRS,
    NUM_SIMD, RegState, vec_info,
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

fn xmm_by_idx(idx: usize) -> Option<Register> {
    const XMMS: [Register; 16] = [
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
    XMMS.get(idx).copied()
}

fn ymm_by_idx(idx: usize) -> Option<Register> {
    const YMMS: [Register; 16] = [
        Register::YMM0,
        Register::YMM1,
        Register::YMM2,
        Register::YMM3,
        Register::YMM4,
        Register::YMM5,
        Register::YMM6,
        Register::YMM7,
        Register::YMM8,
        Register::YMM9,
        Register::YMM10,
        Register::YMM11,
        Register::YMM12,
        Register::YMM13,
        Register::YMM14,
        Register::YMM15,
    ];
    YMMS.get(idx).copied()
}

fn reg_by_idx(idx: usize, is_ymm: bool) -> Option<Register> {
    if is_ymm {
        ymm_by_idx(idx)
    } else {
        xmm_by_idx(idx)
    }
}

fn find_dead_temps(
    live_after: &RegState,
    exclude: &[u8],
    count: usize,
    is_ymm: bool,
) -> Vec<Register> {
    let mut temps = Vec::with_capacity(count);
    for idx in 0..NUM_SIMD {
        let idx_u8 = idx as u8;
        if exclude.contains(&idx_u8) {
            continue;
        }
        if live_after.simd[idx] == 0 {
            if let Some(reg) = reg_by_idx(idx, is_ymm) {
                temps.push(reg);
                if temps.len() == count {
                    break;
                }
            }
        }
    }
    temps
}

fn parse_haddps_operands(insn: &Instruction) -> Option<(Register, Register, Register, bool)> {
    if !matches!(insn.mnemonic(), Mnemonic::Vhaddps | Mnemonic::Haddps) {
        return None;
    }
    if insn.encoding() == EncodingKind::VEX {
        if insn.op_count() != 3
            || insn.op0_kind() != OpKind::Register
            || insn.op1_kind() != OpKind::Register
            || insn.op2_kind() != OpKind::Register
        {
            return None;
        }
        let dst = insn.op0_register();
        let src1 = insn.op1_register();
        let src2 = insn.op2_register();
        Some((dst, src1, src2, dst.is_ymm()))
    } else {
        if insn.op_count() != 2
            || insn.op0_kind() != OpKind::Register
            || insn.op1_kind() != OpKind::Register
        {
            return None;
        }
        let dst = insn.op0_register();
        let src2 = insn.op1_register();
        Some((dst, dst, src2, false))
    }
}

fn try_emit_candidate(
    ctx: &PassContext<'_>,
    fn_rva: u64,
    start_va: u64,
    end_va: u64,
    orig: &[Instruction],
    orig_bytes: &[u8],
    repl: &[Instruction],
    rule_id: &str,
    description: &str,
    live_after: &RegState,
    upper_zero_mask: u16,
    exclusions: &mut BTreeMap<String, u64>,
) -> Option<Candidate> {
    if ctx.targets.has_interior(start_va, end_va) {
        record_exclusion(exclusions, ExclusionReason::InteriorTarget);
        return None;
    }
    let new_bytes = match encode_instructions(repl, start_va) {
        Ok(b) => b,
        Err(_) => {
            record_exclusion(exclusions, ExclusionReason::UnsupportedSemantics);
            return None;
        }
    };
    if new_bytes.len() > orig_bytes.len() {
        record_exclusion(exclusions, ExclusionReason::SizeGrowth);
        return None;
    }

    let live_gprs = live_gpr_mask(&live_after.gprs);
    let proof = verify_candidate(
        orig,
        repl,
        ctx.mode,
        rule_id,
        live_gprs,
        &live_after.simd,
        live_after.flags,
        upper_zero_mask,
        false,
    );
    if proof.status != VerificationStatus::Proven {
        record_exclusion(exclusions, ExclusionReason::InsufficientProof);
        return None;
    }

    let cost_delta = compare_sequences(orig, repl);
    if !zen2_profitable(&cost_delta) {
        record_exclusion(exclusions, ExclusionReason::NoZen2Gain);
        return None;
    }

    let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
    let orig_asm = format_disassembly(orig_bytes, start_va);
    let new_asm = format_disassembly(&new_bytes, start_va);
    let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);

    Some(Candidate {
        id,
        function_rva: fn_rva,
        start_rva: start_va.saturating_sub(ctx.image.image_base),
        end_rva: end_va.saturating_sub(ctx.image.image_base),
        pass: PassId::VhaddRewrite,
        rule_id: rule_id.to_owned(),
        description: description.to_owned(),
        orig_bytes: orig_bytes.to_vec(),
        new_bytes,
        orig_asm,
        new_asm,
        bytes_saved,
        cost_delta: Some(cost_delta),
        proof: Some(proof),
        excluded: None,
    })
}

/// Discover and verify `vhaddps`/`haddps` fast-path rewrites across a function.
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
        let mut idx = 0usize;

        while idx < insns.len() {
            let Some((dst1, src1a, src1b, is_ymm1)) = parse_haddps_operands(&insns[idx].instr)
            else {
                idx += 1;
                continue;
            };
            let (Some((dst1_idx, _)), Some((src1a_idx, _)), Some((src1b_idx, _))) =
                (vec_info(dst1), vec_info(src1a), vec_info(src1b))
            else {
                record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                idx += 1;
                continue;
            };

            let global_idx = block_start + idx;
            if global_idx >= flat_insns.len() {
                record_exclusion(&mut exclusions, ExclusionReason::UnknownControlFlow);
                idx += 1;
                continue;
            }

            // Pattern 1: Double `vhaddps dst, src, src; vhaddps dst, dst, dst` dot-product reduction.
            if idx + 1 < insns.len()
                && src1a_idx == src1b_idx
                && let Some((dst2, src2a, src2b, is_ymm2)) =
                    parse_haddps_operands(&insns[idx + 1].instr)
                && is_ymm2 == is_ymm1
                && dst2 == dst1
                && src2a == dst1
                && src2b == dst1
            {
                let global_end = block_start + idx + 1;
                if global_end < flat_insns.len() {
                    let upper_zero_mask = liveness.upper_known_zero_before_insn(
                        cfg,
                        &flat_insns,
                        block_id,
                        global_idx,
                    );
                    let live_after =
                        liveness.live_after_insn(cfg, &flat_insns, block_id, global_end);
                    let upper_safe = is_ymm1
                        || !live_after.is_upper_lanes_live(dst1_idx)
                        || (upper_zero_mask & (1u16 << dst1_idx)) != 0;
                    if !upper_safe {
                        record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                        idx += 2;
                        continue;
                    }

                    let temps = find_dead_temps(&live_after, &[dst1_idx, src1a_idx], 1, is_ymm1);
                    let Some(tmp) = temps.first().copied() else {
                        record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                        idx += 2;
                        continue;
                    };

                    let start_va = insns[idx].address;
                    let end_va = insns[idx + 1]
                        .address
                        .saturating_add(insns[idx + 1].bytes.len() as u64);
                    let orig = [insns[idx].instr, insns[idx + 1].instr];
                    let orig_bytes: Vec<u8> = insns[idx]
                        .bytes
                        .iter()
                        .chain(insns[idx + 1].bytes.iter())
                        .copied()
                        .collect();

                    let only_lane0_live = (live_after.simd[dst1_idx as usize] & !LANE_0_32) == 0;
                    if is_ymm1 {
                        // 256-bit YMM reduction (vmovhlps/vaddss are XMM-only):
                        // vmovshdup (4B) + vaddps (4B) + vshufps 0xEE (5B) + vaddps (4B) = 17B > 8B.
                        let built = (|| -> Result<Vec<Instruction>, String> {
                            Ok(vec![
                                Instruction::with2(Code::VEX_Vmovshdup_ymm_ymmm256, tmp, src1a)
                                    .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddps_ymm_ymm_ymmm256,
                                    dst1,
                                    src1a,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                                Instruction::with4(
                                    Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8,
                                    tmp,
                                    dst1,
                                    dst1,
                                    0xEE,
                                )
                                .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddps_ymm_ymm_ymmm256,
                                    dst1,
                                    dst1,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                            ])
                        })();
                        if let Ok(repl) = built
                            && let Some(cand) = try_emit_candidate(
                                ctx,
                                fn_rva,
                                start_va,
                                end_va,
                                &orig,
                                &orig_bytes,
                                &repl,
                                "vhaddps_ymm_reduce_to_shdup_add",
                                "Replace double YMM vhaddps reduction with vmovshdup+vaddps+vshufps+vaddps",
                                &live_after,
                                upper_zero_mask,
                                &mut exclusions,
                            )
                        {
                            candidates.push(cand);
                        }
                    } else if only_lane0_live {
                        // Fast-path exact FP tree: ((a0+a1) + (a2+a3)) using vmovshdup + vaddps + vmovhlps + vaddss (16B).
                        let built = (|| -> Result<Vec<Instruction>, String> {
                            Ok(vec![
                                Instruction::with2(Code::VEX_Vmovshdup_xmm_xmmm128, tmp, src1a)
                                    .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddps_xmm_xmm_xmmm128,
                                    dst1,
                                    src1a,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                                Instruction::with3(Code::VEX_Vmovhlps_xmm_xmm_xmm, tmp, dst1, dst1)
                                    .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddss_xmm_xmm_xmmm32,
                                    dst1,
                                    dst1,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                            ])
                        })();
                        if let Ok(repl) = built
                            && let Some(cand) = try_emit_candidate(
                                ctx,
                                fn_rva,
                                start_va,
                                end_va,
                                &orig,
                                &orig_bytes,
                                &repl,
                                "vhaddps_reduce_to_shdup_add",
                                "Replace double vhaddps reduction with vmovshdup+vaddps+vmovhlps+vaddss",
                                &live_after,
                                upper_zero_mask,
                                &mut exclusions,
                            )
                        {
                            candidates.push(cand);
                        }
                    } else {
                        // Multi-lane XMM reduction: vmovshdup+vaddps+vmovhlps+vaddss (16B, checked via verify_candidate).
                        let built = (|| -> Result<Vec<Instruction>, String> {
                            Ok(vec![
                                Instruction::with2(Code::VEX_Vmovshdup_xmm_xmmm128, tmp, src1a)
                                    .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddps_xmm_xmm_xmmm128,
                                    dst1,
                                    src1a,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                                Instruction::with3(Code::VEX_Vmovhlps_xmm_xmm_xmm, tmp, dst1, dst1)
                                    .map_err(|e| e.to_string())?,
                                Instruction::with3(
                                    Code::VEX_Vaddss_xmm_xmm_xmmm32,
                                    dst1,
                                    dst1,
                                    tmp,
                                )
                                .map_err(|e| e.to_string())?,
                            ])
                        })();
                        if let Ok(repl) = built
                            && let Some(cand) = try_emit_candidate(
                                ctx,
                                fn_rva,
                                start_va,
                                end_va,
                                &orig,
                                &orig_bytes,
                                &repl,
                                "vhaddps_reduce_to_shdup_add",
                                "Replace double vhaddps reduction with vmovshdup+vaddps+vmovhlps+vaddss",
                                &live_after,
                                upper_zero_mask,
                                &mut exclusions,
                            )
                        {
                            candidates.push(cand);
                        }
                    }
                    idx += 2;
                    continue;
                }
            }

            // Pattern 2: Single `vhaddps`/`haddps`.
            let upper_zero_mask =
                liveness.upper_known_zero_before_insn(cfg, &flat_insns, block_id, global_idx);
            let live_after = liveness.live_after_insn(cfg, &flat_insns, block_id, global_idx);
            let dst_live_mask = live_after.simd[dst1_idx as usize];
            let upper_safe = is_ymm1
                || (dst_live_mask & LANE_UPPER_ALL) == 0
                || (upper_zero_mask & (1u16 << dst1_idx)) != 0;
            if !upper_safe {
                record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                idx += 1;
                continue;
            }

            let start_va = insns[idx].address;
            let end_va = start_va.saturating_add(insns[idx].bytes.len() as u64);
            let orig = [insns[idx].instr];
            let orig_bytes = insns[idx].bytes.clone();

            let only_lane0 = (dst_live_mask & !LANE_0_32) == 0;

            if only_lane0 && src1a_idx == src1b_idx && !is_ymm1 {
                let temps = find_dead_temps(&live_after, &[dst1_idx, src1a_idx], 1, false);
                if let Some(tmp) = temps.first().copied() {
                    // Prefer 8B `vmovshdup + vaddss` over 9B `vshufps + vaddss`.
                    // Note: `vhaddps dst, src, src` computes `[a0+a1, a2+a3, a0+a1, a2+a3]`,
                    // whereas `vmovshdup + vaddps` computes `[a0+a1, a1+a1, a2+a3, a3+a3]`,
                    // so only lane 0 matches (even with dead odd lanes, lane 2 differs!).
                    let built = (|| -> Result<Vec<Instruction>, String> {
                        Ok(vec![
                            Instruction::with2(Code::VEX_Vmovshdup_xmm_xmmm128, tmp, src1a)
                                .map_err(|e| e.to_string())?,
                            Instruction::with3(Code::VEX_Vaddss_xmm_xmm_xmmm32, dst1, src1a, tmp)
                                .map_err(|e| e.to_string())?,
                        ])
                    })();
                    if let Ok(repl) = built
                        && let Some(cand) = try_emit_candidate(
                            ctx,
                            fn_rva,
                            start_va,
                            end_va,
                            &orig,
                            &orig_bytes,
                            &repl,
                            "vhaddps_single_lane0_to_shdup_addss",
                            "Replace lane-0 vhaddps with vmovshdup+vaddss",
                            &live_after,
                            upper_zero_mask,
                            &mut exclusions,
                        )
                    {
                        candidates.push(cand);
                    }
                } else {
                    record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                }
            } else {
                let temps =
                    find_dead_temps(&live_after, &[dst1_idx, src1a_idx, src1b_idx], 2, is_ymm1);
                if temps.len() == 2 {
                    let shuf_code = if is_ymm1 {
                        Code::VEX_Vshufps_ymm_ymm_ymmm256_imm8
                    } else {
                        Code::VEX_Vshufps_xmm_xmm_xmmm128_imm8
                    };
                    let add_code = if is_ymm1 {
                        Code::VEX_Vaddps_ymm_ymm_ymmm256
                    } else {
                        Code::VEX_Vaddps_xmm_xmm_xmmm128
                    };
                    let built = (|| -> Result<Vec<Instruction>, String> {
                        Ok(vec![
                            Instruction::with4(shuf_code, temps[0], src1a, src1b, 0x88)
                                .map_err(|e| e.to_string())?,
                            Instruction::with4(shuf_code, temps[1], src1a, src1b, 0xDD)
                                .map_err(|e| e.to_string())?,
                            Instruction::with3(add_code, dst1, temps[0], temps[1])
                                .map_err(|e| e.to_string())?,
                        ])
                    })();
                    if let Ok(repl) = built
                        && let Some(cand) = try_emit_candidate(
                            ctx,
                            fn_rva,
                            start_va,
                            end_va,
                            &orig,
                            &orig_bytes,
                            &repl,
                            "vhaddps_full_to_shuf_add",
                            "Replace vhaddps with two vshufps + vaddps",
                            &live_after,
                            upper_zero_mask,
                            &mut exclusions,
                        )
                    {
                        candidates.push(cand);
                    }
                } else {
                    record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                }
            }

            idx += 1;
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
    use iced_x86::{Decoder, DecoderOptions, Encoder, InstructionInfoFactory};
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicU64;

    fn build_fixture(
        insns: &[Instruction],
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
            raw_name: Some("test_vhadd".into()),
            section_index: Some(0),
        };
        let wt = WholeImageTargets::from_targets(BTreeSet::new());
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
            image_size: 0x2000,
            functions: vec![span.clone()],
            ..LoadedImage::default()
        };
        (image, span, cfg, liveness, block_insns, block_dags, wt)
    }

    #[test]
    fn double_vhaddps_records_size_growth_instead_of_violating_inplace_budget() {
        let seq = [
            Instruction::with3(
                Code::VEX_Vhaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM0,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vhaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM0,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert!(
            excl.contains_key(ExclusionReason::SizeGrowth.as_str())
                || excl.contains_key(ExclusionReason::InsufficientProof.as_str())
        );
    }

    #[test]
    fn single_vhaddps_ymm_without_inplace_headroom_is_excluded() {
        let seq = [
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::SizeGrowth.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn double_vhaddps_ymm_distinct_src_records_size_growth() {
        // Exact pattern from avx2_dot_vhadd.exe 140001bdc..140001be0 (8B -> 17B minimum).
        let seq = [
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM5,
                Register::YMM2,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM5,
                Register::YMM5,
                Register::YMM5,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::SizeGrowth.as_str()).copied(),
            Some(1)
        );
    }

    #[test]
    fn three_insn_vhaddps_group_cannot_fit_in_12_bytes() {
        // Exact pattern from avx2_dot_vhadd.exe 140001bd0..140001bd8 (12B).
        let seq = [
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM4,
                Register::YMM4,
                Register::YMM5,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM5,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vhaddps_ymm_ymm_ymmm256,
                Register::YMM4,
                Register::YMM5,
                Register::YMM4,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) = build_fixture(&seq);
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(excl.values().sum::<u64>(), 3);
        assert!(excl.contains_key(ExclusionReason::SizeGrowth.as_str()));
    }

    #[test]
    fn verify_candidate_lane_exactness_for_vmovshdup_vaddps() {
        // `vmovshdup + vaddps` is 8B and only matches `vhaddps dst, a, a` in lane 0
        // (lane 1: a1+a1 vs a2+a3; lane 2: a2+a3 vs a0+a1; lane 3: a3+a3 vs a2+a3).
        let orig = [Instruction::with3(
            Code::VEX_Vhaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM1,
        )
        .unwrap()];
        let repl = [
            Instruction::with2(
                Code::VEX_Vmovshdup_xmm_xmmm128,
                Register::XMM3,
                Register::XMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
        ];
        let repl_bytes = encode_instructions(&repl, 0x1000).unwrap();
        assert_eq!(repl_bytes.len(), 8);

        let mut live_lane0 = [0u8; NUM_SIMD];
        live_lane0[0] = LANE_0_32;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "vhaddps_lane0_shdup_addps",
                0,
                &live_lane0,
                0,
                0,
                false,
            )
            .status,
            VerificationStatus::Proven
        );

        let mut live_lane1 = [0u8; NUM_SIMD];
        live_lane1[0] = 0x02;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "vhaddps_lane1_shdup_addps",
                0,
                &live_lane1,
                0,
                0,
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );

        let mut live_lane2 = [0u8; NUM_SIMD];
        live_lane2[0] = 0x04;
        assert_eq!(
            verify_candidate(
                &orig,
                &repl,
                OptMode::Strict,
                "vhaddps_lane2_shdup_addps",
                0,
                &live_lane2,
                0,
                0,
                false,
            )
            .status,
            VerificationStatus::Counterexample
        );
    }
}
