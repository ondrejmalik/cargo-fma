//! Rewrite Legacy SSE instructions into VEX 3-operand / VEX-128 forms:
//! 1. Fold `mov{aps,ups,apd,upd,dqa,dqu} xmmD, xmmS` + SSE ALU/logic/int op
//!    `op xmmD, xmmT` (adjacent or non-adjacent within block DAG safety) into
//!    `vop xmmD, xmmS, xmmT`.
//! 2. Upgrade single legacy SSE instructions to VEX-128 when upper lanes are
//!    dead or `KnownZero` and size does not grow (especially to remove
//!    SSE<->AVX transition penalties).

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Code, EncodingKind, FlowControl, Instruction, MemoryOperand, Mnemonic, OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, MachineInsn, NUM_GPRS, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encoder::format_disassembly;
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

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

fn is_legacy_sse_reg_copy(insn: &Instruction) -> Option<(Register, Register)> {
    if insn.encoding() != EncodingKind::Legacy
        || insn.op_count() != 2
        || insn.op0_kind() != OpKind::Register
        || insn.op1_kind() != OpKind::Register
    {
        return None;
    }
    let dst = insn.op0_register();
    let src = insn.op1_register();
    if !(dst.is_xmm() && src.is_xmm()) {
        return None;
    }
    matches!(
        insn.mnemonic(),
        Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
    )
    .then_some((dst, src))
}

fn legacy_sse_to_vex_code(code: Code) -> Option<Code> {
    use Code::*;
    Some(match code {
        Addps_xmm_xmmm128 => VEX_Vaddps_xmm_xmm_xmmm128,
        Addpd_xmm_xmmm128 => VEX_Vaddpd_xmm_xmm_xmmm128,
        Addss_xmm_xmmm32 => VEX_Vaddss_xmm_xmm_xmmm32,
        Addsd_xmm_xmmm64 => VEX_Vaddsd_xmm_xmm_xmmm64,
        Subps_xmm_xmmm128 => VEX_Vsubps_xmm_xmm_xmmm128,
        Subpd_xmm_xmmm128 => VEX_Vsubpd_xmm_xmm_xmmm128,
        Subss_xmm_xmmm32 => VEX_Vsubss_xmm_xmm_xmmm32,
        Subsd_xmm_xmmm64 => VEX_Vsubsd_xmm_xmm_xmmm64,
        Mulps_xmm_xmmm128 => VEX_Vmulps_xmm_xmm_xmmm128,
        Mulpd_xmm_xmmm128 => VEX_Vmulpd_xmm_xmm_xmmm128,
        Mulss_xmm_xmmm32 => VEX_Vmulss_xmm_xmm_xmmm32,
        Mulsd_xmm_xmmm64 => VEX_Vmulsd_xmm_xmm_xmmm64,
        Divps_xmm_xmmm128 => VEX_Vdivps_xmm_xmm_xmmm128,
        Divpd_xmm_xmmm128 => VEX_Vdivpd_xmm_xmm_xmmm128,
        Divss_xmm_xmmm32 => VEX_Vdivss_xmm_xmm_xmmm32,
        Divsd_xmm_xmmm64 => VEX_Vdivsd_xmm_xmm_xmmm64,
        Minps_xmm_xmmm128 => VEX_Vminps_xmm_xmm_xmmm128,
        Minpd_xmm_xmmm128 => VEX_Vminpd_xmm_xmm_xmmm128,
        Minss_xmm_xmmm32 => VEX_Vminss_xmm_xmm_xmmm32,
        Minsd_xmm_xmmm64 => VEX_Vminsd_xmm_xmm_xmmm64,
        Maxps_xmm_xmmm128 => VEX_Vmaxps_xmm_xmm_xmmm128,
        Maxpd_xmm_xmmm128 => VEX_Vmaxpd_xmm_xmm_xmmm128,
        Maxss_xmm_xmmm32 => VEX_Vmaxss_xmm_xmm_xmmm32,
        Maxsd_xmm_xmmm64 => VEX_Vmaxsd_xmm_xmm_xmmm64,
        Andps_xmm_xmmm128 => VEX_Vandps_xmm_xmm_xmmm128,
        Andpd_xmm_xmmm128 => VEX_Vandpd_xmm_xmm_xmmm128,
        Andnps_xmm_xmmm128 => VEX_Vandnps_xmm_xmm_xmmm128,
        Andnpd_xmm_xmmm128 => VEX_Vandnpd_xmm_xmm_xmmm128,
        Orps_xmm_xmmm128 => VEX_Vorps_xmm_xmm_xmmm128,
        Orpd_xmm_xmmm128 => VEX_Vorpd_xmm_xmm_xmmm128,
        Xorps_xmm_xmmm128 => VEX_Vxorps_xmm_xmm_xmmm128,
        Xorpd_xmm_xmmm128 => VEX_Vxorpd_xmm_xmm_xmmm128,
        Pand_xmm_xmmm128 => VEX_Vpand_xmm_xmm_xmmm128,
        Pandn_xmm_xmmm128 => VEX_Vpandn_xmm_xmm_xmmm128,
        Por_xmm_xmmm128 => VEX_Vpor_xmm_xmm_xmmm128,
        Pxor_xmm_xmmm128 => VEX_Vpxor_xmm_xmm_xmmm128,
        Paddb_xmm_xmmm128 => VEX_Vpaddb_xmm_xmm_xmmm128,
        Paddw_xmm_xmmm128 => VEX_Vpaddw_xmm_xmm_xmmm128,
        Paddd_xmm_xmmm128 => VEX_Vpaddd_xmm_xmm_xmmm128,
        Paddq_xmm_xmmm128 => VEX_Vpaddq_xmm_xmm_xmmm128,
        Psubb_xmm_xmmm128 => VEX_Vpsubb_xmm_xmm_xmmm128,
        Psubw_xmm_xmmm128 => VEX_Vpsubw_xmm_xmm_xmmm128,
        Psubd_xmm_xmmm128 => VEX_Vpsubd_xmm_xmm_xmmm128,
        Psubq_xmm_xmmm128 => VEX_Vpsubq_xmm_xmm_xmmm128,
        Pmullw_xmm_xmmm128 => VEX_Vpmullw_xmm_xmm_xmmm128,
        _ => return None,
    })
}

fn memory_operand_from_insn(insn: &Instruction) -> MemoryOperand {
    if insn.is_ip_rel_memory_operand() {
        MemoryOperand::with_base_displ(Register::RIP, insn.ip_rel_memory_address() as i64)
    } else {
        MemoryOperand::new(
            insn.memory_base(),
            insn.memory_index(),
            insn.memory_index_scale(),
            insn.memory_displacement64() as i64,
            insn.memory_displ_size(),
            insn.is_broadcast(),
            insn.segment_prefix(),
        )
    }
}

fn build_vex3(
    vex_code: Code,
    dst: Register,
    src1: Register,
    op_insn: &Instruction,
    alias_src2: Option<Register>,
) -> Result<Instruction, String> {
    if op_insn.op1_kind() == OpKind::Register {
        let src2 = alias_src2.unwrap_or_else(|| op_insn.op1_register());
        Instruction::with3(vex_code, dst, src1, src2)
            .map_err(|e| format!("failed to build VEX3 reg-reg {vex_code:?}: {e}"))
    } else if op_insn.op1_kind() == OpKind::Memory {
        let mem = memory_operand_from_insn(op_insn);
        Instruction::with3(vex_code, dst, src1, mem)
            .map_err(|e| format!("failed to build VEX3 reg-mem {vex_code:?}: {e}"))
    } else {
        Err("unsupported operand kind for VEX3".into())
    }
}

fn insn_touches_vec_idx(insn: &MachineInsn, vec_idx: u8) -> bool {
    insn.all_reads()
        .chain(insn.all_writes())
        .any(|ra| vec_info(ra.reg).is_some_and(|(idx, _)| idx == vec_idx))
}

fn insn_writes_vec_idx(insn: &MachineInsn, vec_idx: u8) -> bool {
    insn.all_writes()
        .any(|ra| vec_info(ra.reg).is_some_and(|(idx, _)| idx == vec_idx))
}

fn find_preceding_vex256(insns: &[MachineInsn], up_to: usize) -> Option<Instruction> {
    for prev in insns[..up_to].iter().rev() {
        if matches!(
            prev.instr.mnemonic(),
            Mnemonic::Vzeroupper | Mnemonic::Vzeroall
        ) {
            return None;
        }
        if prev.instr.encoding() == EncodingKind::VEX
            && (0..prev.instr.op_count()).any(|i| {
                prev.instr.op_kind(i) == OpKind::Register && prev.instr.op_register(i).is_ymm()
            })
        {
            return Some(prev.instr);
        }
    }
    None
}

fn block_has_vex(insns: &[MachineInsn]) -> bool {
    insns
        .iter()
        .any(|i| i.instr.encoding() == EncodingKind::VEX)
}

fn can_fold_non_adjacent(
    insns: &[MachineInsn],
    copy_idx: usize,
    op_idx: usize,
    dst_idx: u8,
    src_idx: u8,
) -> bool {
    for mid in &insns[(copy_idx + 1)..op_idx] {
        if mid.is_barrier || mid.flow_control != FlowControl::Next {
            return false;
        }
        if insn_touches_vec_idx(mid, dst_idx) || insn_writes_vec_idx(mid, src_idx) {
            return false;
        }
    }
    true
}

fn relocate_middle(
    insns: &[MachineInsn],
    copy_idx: usize,
    op_idx: usize,
    start_va: u64,
) -> Result<(Vec<Instruction>, u64), String> {
    let mut out = Vec::with_capacity(op_idx - copy_idx);
    let mut cursor = start_va;
    for mid in &insns[(copy_idx + 1)..op_idx] {
        let moved = relocate_rip_relative(&mid.instr, mid.address, cursor)?;
        let encoded = encode_instructions(&[moved], cursor)?;
        cursor = cursor
            .checked_add(encoded.len() as u64)
            .ok_or_else(|| "instruction pointer overflow".to_string())?;
        out.push(moved);
    }
    Ok((out, cursor))
}

/// Discover and verify Legacy SSE -> VEX rewrites across a function.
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
        let mut claimed = vec![false; insns.len()];
        let has_vex_in_block = block_has_vex(insns);

        // Pass 1: Legacy SSE copy + ALU/logic/int op -> VEX 3-operand.
        for copy_idx in 0..insns.len() {
            if claimed[copy_idx] {
                continue;
            }
            let Some((dst_reg, src_reg)) = is_legacy_sse_reg_copy(&insns[copy_idx].instr) else {
                continue;
            };
            let (Some((dst_idx, _)), Some((src_idx, _))) = (vec_info(dst_reg), vec_info(src_reg))
            else {
                continue;
            };
            // Self-copy is handled by copies.rs.
            if dst_idx == src_idx {
                continue;
            }

            let mut matched_op: Option<(usize, Code)> = None;
            for op_idx in (copy_idx + 1)..insns.len() {
                if claimed[op_idx] {
                    break;
                }
                let cand = &insns[op_idx];
                if cand.instr.encoding() == EncodingKind::Legacy
                    && cand.instr.op_count() == 2
                    && cand.instr.op0_kind() == OpKind::Register
                    && cand.instr.op0_register() == dst_reg
                    && let Some(vex_code) = legacy_sse_to_vex_code(cand.instr.code())
                {
                    if op_idx == copy_idx + 1
                        || can_fold_non_adjacent(insns, copy_idx, op_idx, dst_idx, src_idx)
                    {
                        matched_op = Some((op_idx, vex_code));
                    }
                    break;
                }
                if cand.is_barrier
                    || cand.flow_control != FlowControl::Next
                    || insn_touches_vec_idx(cand, dst_idx)
                    || insn_writes_vec_idx(cand, src_idx)
                {
                    break;
                }
            }

            let Some((op_idx, vex_code)) = matched_op else {
                continue;
            };

            let global_copy_idx = block_start + copy_idx;
            let global_op_idx = block_start + op_idx;
            if global_op_idx >= flat_insns.len() {
                record_exclusion(&mut exclusions, ExclusionReason::UnknownControlFlow);
                continue;
            }

            let start_va = insns[copy_idx].address;
            let end_va = insns[op_idx]
                .address
                .saturating_add(insns[op_idx].bytes.len() as u64);
            if ctx.targets.has_interior(start_va, end_va) {
                record_exclusion(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let upper_zero_mask =
                liveness.upper_known_zero_before_insn(cfg, &flat_insns, block_id, global_copy_idx);
            let live_after = liveness.live_after_insn(cfg, &flat_insns, block_id, global_op_idx);
            let upper_safe = !live_after.is_upper_lanes_live(dst_idx)
                || (upper_zero_mask & (1u16 << dst_idx)) != 0;
            if !upper_safe {
                record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                continue;
            }

            // Handle self-alias `movaps xmmD, xmmS; op xmmD, xmmD` -> `vop xmmD, xmmS, xmmS`.
            let op_insn = &insns[op_idx].instr;
            let alias_src2 =
                if op_insn.op1_kind() == OpKind::Register && op_insn.op1_register() == dst_reg {
                    Some(src_reg)
                } else {
                    None
                };

            let (mut repl, _end_cursor) = match relocate_middle(insns, copy_idx, op_idx, start_va) {
                Ok(v) => v,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::RelocationProtected);
                    continue;
                }
            };
            let vex_insn = match build_vex3(vex_code, dst_reg, src_reg, op_insn, alias_src2) {
                Ok(i) => i,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            repl.push(vex_insn);

            let orig: Vec<Instruction> = insns[copy_idx..=op_idx].iter().map(|m| m.instr).collect();
            let orig_bytes: Vec<u8> = insns[copy_idx..=op_idx]
                .iter()
                .flat_map(|m| m.bytes.iter().copied())
                .collect();
            let new_bytes = match encode_instructions(&repl, start_va) {
                Ok(b) => b,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            if new_bytes.len() > orig_bytes.len() {
                record_exclusion(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let rule_id = if op_idx == copy_idx + 1 {
                "sse_copy_op_to_vex3"
            } else {
                "sse_copy_op_to_vex3_dag"
            };
            let live_gprs = live_gpr_mask(&live_after.gprs);
            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                rule_id,
                VerifyLiveness {
                    live_gprs,
                    live_simd_lanes: &live_after.simd,
                    live_flags: live_after.flags,
                    orig_upper_known_zero: upper_zero_mask,
                },
                false,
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

            for flag in &mut claimed[copy_idx..=op_idx] {
                *flag = true;
            }
            let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
            let orig_asm = format_disassembly(&orig_bytes, start_va);
            let new_asm = format_disassembly(&new_bytes, start_va);
            let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);

            candidates.push(Candidate {
                id,
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(ctx.image.image_base),
                end_rva: end_va.saturating_sub(ctx.image.image_base),
                pass: PassId::SseToVex,
                rule_id: rule_id.to_owned(),
                description: "Fold legacy SSE copy + op into VEX 3-operand instruction".to_owned(),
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

        // Pass 2: Single legacy SSE instruction -> VEX-128.
        for local_idx in 0..insns.len() {
            if claimed[local_idx] {
                continue;
            }
            let insn = &insns[local_idx];
            if insn.instr.encoding() != EncodingKind::Legacy
                || insn.instr.op_count() != 2
                || insn.instr.op0_kind() != OpKind::Register
            {
                continue;
            }
            let Some(vex_code) = legacy_sse_to_vex_code(insn.instr.code()) else {
                continue;
            };
            let dst_reg = insn.instr.op0_register();
            let Some((dst_idx, _)) = vec_info(dst_reg) else {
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
            let upper_safe = !live_after.is_upper_lanes_live(dst_idx)
                || (upper_zero_mask & (1u16 << dst_idx)) != 0;
            if !upper_safe {
                record_exclusion(&mut exclusions, ExclusionReason::UpperLanesLive);
                continue;
            }

            let vex_insn = match build_vex3(vex_code, dst_reg, dst_reg, &insn.instr, None) {
                Ok(i) => i,
                Err(_) => {
                    record_exclusion(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            let orig = [insn.instr];
            let repl = [vex_insn];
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

            let rule_id = "sse_to_vex_single";
            let live_gprs = live_gpr_mask(&live_after.gprs);
            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                rule_id,
                VerifyLiveness {
                    live_gprs,
                    live_simd_lanes: &live_after.simd,
                    live_flags: live_after.flags,
                    orig_upper_known_zero: upper_zero_mask,
                },
                false,
            );
            if proof.status != VerificationStatus::Proven {
                record_exclusion(&mut exclusions, ExclusionReason::InsufficientProof);
                continue;
            }

            let prev_vex256 = find_preceding_vex256(insns, local_idx);
            let cost_delta = if let Some(prev) = prev_vex256 {
                compare_sequences(&[prev, insn.instr], &[prev, vex_insn])
            } else {
                compare_sequences(&orig, &repl)
            };
            let transition_eliminated =
                cost_delta.after.sse_avx_transitions < cost_delta.before.sse_avx_transitions;
            if !transition_eliminated
                && !(has_vex_in_block && new_bytes.len() <= insn.bytes.len())
                && !zen2_profitable(&cost_delta)
            {
                record_exclusion(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            claimed[local_idx] = true;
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
                pass: PassId::SseToVex,
                rule_id: rule_id.to_owned(),
                description: if transition_eliminated {
                    "Upgrade legacy SSE op to VEX-128 to eliminate SSE<->AVX transition penalty"
                        .to_owned()
                } else {
                    "Upgrade legacy SSE op to VEX-128 encoding".to_owned()
                },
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
    use iced_x86::{Decoder, DecoderOptions, Encoder, InstructionInfoFactory};
    use std::collections::BTreeSet;
    use std::sync::atomic::AtomicU64;

    fn build_fixture(
        insns: &[Instruction],
        abi: CallAbi,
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
            raw_name: Some("test_vex".into()),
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
        let liveness = analyze_function_liveness(&cfg, &flat, abi);
        let mut block_insns = Vec::new();
        let mut block_dags = Vec::new();
        for blk in &cfg.blocks {
            let slice = flat[blk.insn_range.clone()].to_vec();
            block_dags.push(BlockDag::build(&slice));
            block_insns.push(slice);
        }
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi,
            image_base: 0x1000,
            image_size: 0x2000,
            functions: vec![span.clone()],
            ..LoadedImage::default()
        };
        (image, span, cfg, liveness, block_insns, block_dags, wt)
    }

    #[test]
    fn folds_sse_copy_and_addps_to_vex3() {
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "sse_copy_op_to_vex3");
        assert_eq!(cands[0].bytes_saved, 2);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn handles_self_alias_copy_fold_correctly() {
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM0).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        let dec = Decoder::with_ip(64, &cands[0].new_bytes, 0x1000, DecoderOptions::NONE).decode();
        assert_eq!(dec.code(), Code::VEX_Vaddps_xmm_xmm_xmmm128);
        assert_eq!(dec.op0_register(), Register::XMM0);
        assert_eq!(dec.op1_register(), Register::XMM1);
        assert_eq!(dec.op2_register(), Register::XMM1);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn folds_non_adjacent_copy_op_across_independent_gpr() {
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RAX, 1i32).unwrap(),
            Instruction::with2(Code::Mulps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "sse_copy_op_to_vex3_dag");
        assert_eq!(cands[0].bytes_saved, 2);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn upgrades_single_sse_in_dirty_avx_region_when_same_size() {
        let seq = [
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM3,
                Register::YMM4,
                Register::YMM5,
            )
            .unwrap(),
            Instruction::with2(Code::Addpd_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "sse_to_vex_single");
        assert_eq!(cands[0].bytes_saved, 0);
        let delta = cands[0].cost_delta.as_ref().unwrap();
        assert_eq!(delta.before.sse_avx_transitions, 1);
        assert_eq!(delta.after.sse_avx_transitions, 0);
        assert_eq!(
            cands[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn folds_sse_pair_before_indirect_call_and_tail_exit() {
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM6, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM6, Register::XMM2).unwrap(),
            Instruction::with1(Code::Call_rm64, Register::RAX).unwrap(),
            Instruction::with1(Code::Jmp_rm64, Register::RCX).unwrap(),
        ];
        let (image, span, _, _, _, _, wt) = build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Contract,
            budget_ms: None,
            next_id: &AtomicU64::new(1),
        };
        let result =
            super::super::run_function_passes_with_stats(&ctx, &[PassId::SseToVex], &span).unwrap();
        assert_eq!(result.report.candidates.len(), 1);
        assert_eq!(
            result.report.candidates[0].proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn rejects_upper_lane_live_for_sse_to_vex() {
        // YMM0 upper lanes are read by vaddps ymm3, ymm0, ymm4 right after the SSE op.
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM3,
                Register::YMM0,
                Register::YMM4,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::new());
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert!(excl.contains_key(ExclusionReason::UpperLanesLive.as_str()));
    }

    #[test]
    fn rejects_interior_target_and_upper_lane_live() {
        let seq = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        // Target strictly inside the movaps instruction (0x1001 in [0x1000, 0x1003)).
        let (image, span, cfg, liveness, bi, bd, wt) =
            build_fixture(&seq, CallAbi::Win64, BTreeSet::from([0x1001u64]));
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &wt,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &bi, &bd);
        assert!(cands.is_empty());
        assert_eq!(
            excl.get(ExclusionReason::InteriorTarget.as_str()).copied(),
            Some(1)
        );
    }
}
