//! Fold GPR/SIMD loads directly into immediately following compute instructions when temp reg is dead.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Formatter, Instruction, IntelFormatter,
    MemoryOperand, Mnemonic, OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BYTE_MASK_64, BlockDag, FunctionCfg, FunctionLiveness, LANE_ALL_512, MachineInsn, NUM_GPRS,
    NUM_SIMD, RegState, gpr_info, upper_known_zero_in_table, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::verify_candidate;

use super::PassContext;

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
    let fn_rva = span.start_va.saturating_sub(ctx.image.image_base);

    for (block_id, insns) in block_insns.iter().enumerate() {
        if insns.len() < 2 || block_id >= cfg.blocks.len() {
            continue;
        }
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        for i in 0..insns.len() - 1 {
            let load = &insns[i];
            let op = &insns[i + 1];
            if op.is_barrier
                || op.flow_control != FlowControl::Next
                || op.has_mem_read()
                || op.has_mem_write()
            {
                continue;
            }
            let start_va = load.address;
            let end_va = op.address.saturating_add(u64::from(op.len));
            if ctx.targets.has_interior(start_va, end_va) {
                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            // 1. GPR load + compute fold.
            if let Some((tmp, mem_op)) = match_gpr_load(&load.instr) {
                let Some((tmp_idx, _, _)) = gpr_info(tmp) else {
                    continue;
                };
                if live_after[i + 1].is_gpr_live(tmp_idx, BYTE_MASK_64) {
                    continue;
                }
                let Some(folded_raw) = fold_gpr_op(&op.instr, tmp, mem_op) else {
                    continue;
                };
                let folded = match relocate_rip_relative(&folded_raw, load.address, start_va) {
                    Ok(f) => f,
                    Err(_) => {
                        bump(&mut exclusions, ExclusionReason::RelocationProtected);
                        continue;
                    }
                };
                let orig = [load.instr, op.instr];
                let orig_bytes = concat_bytes(&insns[i..=i + 1]);
                if let Some(cand) = validate_and_build(
                    ctx,
                    fn_rva,
                    RewriteCheck {
                        start_va,
                        end_va,
                        orig_bytes: &orig_bytes,
                        orig: &orig,
                        repl: &[folded],
                        live_after: &live_after[i + 1],
                        upper_zero_mask: upper_zero_before[i],
                        rule_id: "mem-fold-gpr",
                        description: "Fold GPR load directly into ALU operand",
                    },
                    &mut exclusions,
                ) {
                    candidates.push(cand);
                }
                continue;
            }

            // 2. SIMD load + VEX compute fold.
            if let Some((tmp, mem_op)) = match_simd_load(&load.instr) {
                let Some((tmp_idx, _)) = vec_info(tmp) else {
                    continue;
                };
                if live_after[i + 1].is_simd_lane_live(tmp_idx, LANE_ALL_512) {
                    continue;
                }
                let Some(folded_raw) = fold_simd_op(&op.instr, tmp, mem_op) else {
                    continue;
                };
                let folded = match relocate_rip_relative(&folded_raw, load.address, start_va) {
                    Ok(f) => f,
                    Err(_) => {
                        bump(&mut exclusions, ExclusionReason::RelocationProtected);
                        continue;
                    }
                };
                let orig = [load.instr, op.instr];
                let orig_bytes = concat_bytes(&insns[i..=i + 1]);
                if let Some(cand) = validate_and_build(
                    ctx,
                    fn_rva,
                    RewriteCheck {
                        start_va,
                        end_va,
                        orig_bytes: &orig_bytes,
                        orig: &orig,
                        repl: &[folded],
                        live_after: &live_after[i + 1],
                        upper_zero_mask: upper_zero_before[i],
                        rule_id: "mem-fold-simd",
                        description: "Fold VEX SIMD load directly into compute operand",
                    },
                    &mut exclusions,
                ) {
                    candidates.push(cand);
                }
            }
        }
    }

    (candidates, exclusions)
}

fn mem_operand_from_insn(instr: &Instruction) -> Option<MemoryOperand> {
    if instr.is_ip_rel_memory_operand() {
        Some(MemoryOperand::with_base_displ(
            Register::RIP,
            instr.ip_rel_memory_address() as i64,
        ))
    } else if instr.memory_base() == Register::None && instr.memory_index() == Register::None {
        None
    } else {
        Some(MemoryOperand::with_base_index_scale_displ_size(
            instr.memory_base(),
            instr.memory_index(),
            instr.memory_index_scale(),
            instr.memory_displacement64() as i64,
            if instr.memory_displ_size() > 0 {
                instr.memory_displ_size()
            } else {
                0
            },
        ))
    }
}

fn match_gpr_load(instr: &Instruction) -> Option<(Register, MemoryOperand)> {
    if instr.mnemonic() != Mnemonic::Mov
        || instr.op_count() != 2
        || instr.op0_kind() != OpKind::Register
        || instr.op1_kind() != OpKind::Memory
        || instr.segment_prefix() != Register::None
    {
        return None;
    }
    let tmp = instr.op0_register();
    if !(tmp.is_gpr64() || tmp.is_gpr32()) {
        return None;
    }
    Some((tmp, mem_operand_from_insn(instr)?))
}

fn fold_gpr_op(op: &Instruction, tmp: Register, mem: MemoryOperand) -> Option<Instruction> {
    if op.op_count() != 2
        || op.op0_kind() != OpKind::Register
        || op.op1_kind() != OpKind::Register
        || op.op1_register() != tmp
    {
        return None;
    }
    let dst = op.op0_register();
    if dst == tmp {
        return None;
    }
    let is64 = dst.is_gpr64() && tmp.is_gpr64();
    let is32 = dst.is_gpr32() && tmp.is_gpr32();
    if !(is64 || is32) {
        return None;
    }
    let code = match (op.mnemonic(), is64) {
        (Mnemonic::Add, true) => Code::Add_r64_rm64,
        (Mnemonic::Add, false) => Code::Add_r32_rm32,
        (Mnemonic::Sub, true) => Code::Sub_r64_rm64,
        (Mnemonic::Sub, false) => Code::Sub_r32_rm32,
        (Mnemonic::And, true) => Code::And_r64_rm64,
        (Mnemonic::And, false) => Code::And_r32_rm32,
        (Mnemonic::Or, true) => Code::Or_r64_rm64,
        (Mnemonic::Or, false) => Code::Or_r32_rm32,
        (Mnemonic::Xor, true) => Code::Xor_r64_rm64,
        (Mnemonic::Xor, false) => Code::Xor_r32_rm32,
        (Mnemonic::Cmp, true) => Code::Cmp_r64_rm64,
        (Mnemonic::Cmp, false) => Code::Cmp_r32_rm32,
        (Mnemonic::Imul, true) => Code::Imul_r64_rm64,
        (Mnemonic::Imul, false) => Code::Imul_r32_rm32,
        (Mnemonic::Test, true) => {
            return Instruction::with2(Code::Test_rm64_r64, mem, dst).ok();
        }
        (Mnemonic::Test, false) => {
            return Instruction::with2(Code::Test_rm32_r32, mem, dst).ok();
        }
        _ => return None,
    };
    Instruction::with2(code, dst, mem).ok()
}

fn match_simd_load(instr: &Instruction) -> Option<(Register, MemoryOperand)> {
    if instr.op_count() != 2
        || instr.op0_kind() != OpKind::Register
        || instr.op1_kind() != OpKind::Memory
        || instr.segment_prefix() != Register::None
    {
        return None;
    }
    if !matches!(
        instr.mnemonic(),
        Mnemonic::Vmovups
            | Mnemonic::Vmovupd
            | Mnemonic::Vmovdqu
            | Mnemonic::Vmovaps
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovdqa
            | Mnemonic::Vmovss
            | Mnemonic::Vmovsd
    ) {
        return None;
    }
    let tmp = instr.op0_register();
    if !(tmp.is_xmm() || tmp.is_ymm()) {
        return None;
    }
    Some((tmp, mem_operand_from_insn(instr)?))
}

fn fold_simd_op(op: &Instruction, tmp: Register, mem: MemoryOperand) -> Option<Instruction> {
    if op.op_count() != 3
        || op.op0_kind() != OpKind::Register
        || op.op1_kind() != OpKind::Register
        || op.op2_kind() != OpKind::Register
    {
        return None;
    }
    let dst = op.op0_register();
    let src1 = op.op1_register();
    let src2 = op.op2_register();
    let is_ymm = tmp.is_ymm();
    if dst.is_ymm() != is_ymm || src1.is_ymm() != is_ymm || src2.is_ymm() != is_ymm {
        return None;
    }

    let (eff_src1, commutative) = if src2 == tmp && src1 != tmp {
        (src1, false)
    } else if src1 == tmp && src2 != tmp {
        (src2, true)
    } else {
        return None;
    };

    let (code, is_comm) = match (op.mnemonic(), is_ymm) {
        (Mnemonic::Vaddps, false) => (Code::VEX_Vaddps_xmm_xmm_xmmm128, true),
        (Mnemonic::Vaddps, true) => (Code::VEX_Vaddps_ymm_ymm_ymmm256, true),
        (Mnemonic::Vaddpd, false) => (Code::VEX_Vaddpd_xmm_xmm_xmmm128, true),
        (Mnemonic::Vaddpd, true) => (Code::VEX_Vaddpd_ymm_ymm_ymmm256, true),
        (Mnemonic::Vsubps, false) => (Code::VEX_Vsubps_xmm_xmm_xmmm128, false),
        (Mnemonic::Vsubps, true) => (Code::VEX_Vsubps_ymm_ymm_ymmm256, false),
        (Mnemonic::Vsubpd, false) => (Code::VEX_Vsubpd_xmm_xmm_xmmm128, false),
        (Mnemonic::Vsubpd, true) => (Code::VEX_Vsubpd_ymm_ymm_ymmm256, false),
        (Mnemonic::Vmulps, false) => (Code::VEX_Vmulps_xmm_xmm_xmmm128, true),
        (Mnemonic::Vmulps, true) => (Code::VEX_Vmulps_ymm_ymm_ymmm256, true),
        (Mnemonic::Vmulpd, false) => (Code::VEX_Vmulpd_xmm_xmm_xmmm128, true),
        (Mnemonic::Vmulpd, true) => (Code::VEX_Vmulpd_ymm_ymm_ymmm256, true),
        (Mnemonic::Vdivps, false) => (Code::VEX_Vdivps_xmm_xmm_xmmm128, false),
        (Mnemonic::Vdivps, true) => (Code::VEX_Vdivps_ymm_ymm_ymmm256, false),
        (Mnemonic::Vdivpd, false) => (Code::VEX_Vdivpd_xmm_xmm_xmmm128, false),
        (Mnemonic::Vdivpd, true) => (Code::VEX_Vdivpd_ymm_ymm_ymmm256, false),
        (Mnemonic::Vminps, false) => (Code::VEX_Vminps_xmm_xmm_xmmm128, false),
        (Mnemonic::Vminps, true) => (Code::VEX_Vminps_ymm_ymm_ymmm256, false),
        (Mnemonic::Vmaxps, false) => (Code::VEX_Vmaxps_xmm_xmm_xmmm128, false),
        (Mnemonic::Vmaxps, true) => (Code::VEX_Vmaxps_ymm_ymm_ymmm256, false),
        (Mnemonic::Vandps, false) => (Code::VEX_Vandps_xmm_xmm_xmmm128, true),
        (Mnemonic::Vandps, true) => (Code::VEX_Vandps_ymm_ymm_ymmm256, true),
        (Mnemonic::Vorps, false) => (Code::VEX_Vorps_xmm_xmm_xmmm128, true),
        (Mnemonic::Vorps, true) => (Code::VEX_Vorps_ymm_ymm_ymmm256, true),
        (Mnemonic::Vxorps, false) => (Code::VEX_Vxorps_xmm_xmm_xmmm128, true),
        (Mnemonic::Vxorps, true) => (Code::VEX_Vxorps_ymm_ymm_ymmm256, true),
        (Mnemonic::Vpaddb, false) => (Code::VEX_Vpaddb_xmm_xmm_xmmm128, true),
        (Mnemonic::Vpaddb, true) => (Code::VEX_Vpaddb_ymm_ymm_ymmm256, true),
        (Mnemonic::Vpaddw, false) => (Code::VEX_Vpaddw_xmm_xmm_xmmm128, true),
        (Mnemonic::Vpaddw, true) => (Code::VEX_Vpaddw_ymm_ymm_ymmm256, true),
        (Mnemonic::Vpaddd, false) => (Code::VEX_Vpaddd_xmm_xmm_xmmm128, true),
        (Mnemonic::Vpaddd, true) => (Code::VEX_Vpaddd_ymm_ymm_ymmm256, true),
        (Mnemonic::Vpaddq, false) => (Code::VEX_Vpaddq_xmm_xmm_xmmm128, true),
        (Mnemonic::Vpaddq, true) => (Code::VEX_Vpaddq_ymm_ymm_ymmm256, true),
        (Mnemonic::Vpsubb, false) => (Code::VEX_Vpsubb_xmm_xmm_xmmm128, false),
        (Mnemonic::Vpsubb, true) => (Code::VEX_Vpsubb_ymm_ymm_ymmm256, false),
        (Mnemonic::Vpsubw, false) => (Code::VEX_Vpsubw_xmm_xmm_xmmm128, false),
        (Mnemonic::Vpsubw, true) => (Code::VEX_Vpsubw_ymm_ymm_ymmm256, false),
        (Mnemonic::Vpsubd, false) => (Code::VEX_Vpsubd_xmm_xmm_xmmm128, false),
        (Mnemonic::Vpsubd, true) => (Code::VEX_Vpsubd_ymm_ymm_ymmm256, false),
        (Mnemonic::Vpsubq, false) => (Code::VEX_Vpsubq_xmm_xmm_xmmm128, false),
        (Mnemonic::Vpsubq, true) => (Code::VEX_Vpsubq_ymm_ymm_ymmm256, false),
        _ => return None,
    };
    if commutative && !is_comm {
        return None;
    }
    Instruction::with3(code, dst, eff_src1, mem).ok()
}

struct RewriteCheck<'a> {
    start_va: u64,
    end_va: u64,
    orig_bytes: &'a [u8],
    orig: &'a [Instruction],
    repl: &'a [Instruction],
    live_after: &'a RegState,
    upper_zero_mask: u16,
    rule_id: &'a str,
    description: &'a str,
}

fn validate_and_build(
    ctx: &PassContext<'_>,
    fn_rva: u64,
    req: RewriteCheck<'_>,
    exclusions: &mut BTreeMap<String, u64>,
) -> Option<Candidate> {
    let RewriteCheck {
        start_va,
        end_va,
        orig_bytes,
        orig,
        repl,
        live_after,
        upper_zero_mask,
        rule_id,
        description,
    } = req;
    let new_bytes = match encode_instructions(repl, start_va) {
        Ok(b) => b,
        Err(_) => {
            bump(exclusions, ExclusionReason::UnsupportedSemantics);
            return None;
        }
    };
    if new_bytes.len() > orig_bytes.len() {
        bump(exclusions, ExclusionReason::SizeGrowth);
        return None;
    }
    let repl_decoded = decode_slice(&new_bytes, start_va);
    let live_gprs = regstate_live_gprs(live_after);
    let proof = verify_candidate(
        orig,
        &repl_decoded,
        ctx.mode,
        rule_id,
        live_gprs,
        &live_after.simd,
        live_after.flags,
        upper_zero_mask,
        false,
    );
    if proof.status != VerificationStatus::Proven {
        let reason = match proof.status {
            VerificationStatus::Unsupported => ExclusionReason::UnsupportedSemantics,
            _ => ExclusionReason::InsufficientProof,
        };
        bump(exclusions, reason);
        return None;
    }
    let delta = compare_sequences(orig, &repl_decoded);
    if !zen2_profitable(&delta) {
        bump(exclusions, ExclusionReason::NoZen2Gain);
        return None;
    }
    let base = ctx.image.image_base;
    Some(Candidate {
        id: ctx.next_id.fetch_add(1, Ordering::Relaxed),
        function_rva: fn_rva,
        start_rva: start_va.saturating_sub(base),
        end_rva: end_va.saturating_sub(base),
        pass: PassId::MemoryFold,
        rule_id: rule_id.to_owned(),
        description: description.to_owned(),
        orig_bytes: orig_bytes.to_vec(),
        new_bytes,
        orig_asm: format_asm(orig),
        new_asm: format_asm(&repl_decoded),
        bytes_saved: orig_bytes.len() as i32 - delta.after.bytes as i32,
        cost_delta: Some(delta),
        proof: Some(proof),
        excluded: None,
    })
}

fn concat_bytes(slice: &[MachineInsn]) -> Vec<u8> {
    let total: usize = slice.iter().map(|m| m.bytes.len()).sum();
    let mut out = Vec::with_capacity(total);
    for m in slice {
        out.extend_from_slice(&m.bytes);
    }
    out
}

fn compute_live_after_vec(
    liveness: &FunctionLiveness,
    insns: &[MachineInsn],
    block_id: usize,
) -> Vec<RegState> {
    let mut out = vec![RegState::all_live(); insns.len()];
    let Some(blk) = liveness.blocks.get(block_id) else {
        return out;
    };
    let mut state = blk.live_out.clone();
    for i in (0..insns.len()).rev() {
        out[i] = state.clone();
        transfer_liveness_backward(&mut state, &insns[i], liveness.abi);
    }
    out
}

fn compute_upper_zero_before_vec(
    liveness: &FunctionLiveness,
    insns: &[MachineInsn],
    block_id: usize,
) -> Vec<u16> {
    let mut out = vec![0u16; insns.len()];
    let Some(blk) = liveness.blocks.get(block_id) else {
        return out;
    };
    let mut table = blk.lane_state_in;
    for i in 0..insns.len() {
        let mut mask = 0u16;
        for r in 0..NUM_SIMD as u8 {
            if upper_known_zero_in_table(&table, r) {
                mask |= 1u16 << r;
            }
        }
        out[i] = mask;
        transfer_lane_state_forward(&mut table, &insns[i], liveness.abi);
    }
    out
}

fn regstate_live_gprs(state: &RegState) -> u16 {
    let mut mask = 0u16;
    for r in 0..NUM_GPRS {
        if state.gprs[r] != 0 {
            mask |= 1u16 << r;
        }
    }
    mask
}

fn decode_slice(bytes: &[u8], start_va: u64) -> Vec<Instruction> {
    let mut dec = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    std::iter::from_fn(|| dec.can_decode().then(|| dec.decode())).collect()
}

fn format_asm(insns: &[Instruction]) -> String {
    let mut fmt = IntelFormatter::new();
    let mut buf = String::new();
    let mut parts = Vec::with_capacity(insns.len());
    for insn in insns {
        buf.clear();
        fmt.format(insn, &mut buf);
        parts.push(buf.clone());
    }
    parts.join("; ")
}

fn bump(map: &mut BTreeMap<String, u64>, reason: ExclusionReason) {
    *map.entry(reason.as_str().to_owned()).or_insert(0) += 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::{CallAbi, LoadedImage};
    use crate::optimize::analysis::{WholeImageTargets, analyze_function_liveness};
    use crate::optimize::model::OptMode;
    use iced_x86::InstructionInfoFactory;
    use std::sync::atomic::AtomicU64;

    fn run_on_insns(insns: &[Instruction]) -> (Vec<Candidate>, BTreeMap<String, u64>) {
        let start_va = 0x1000u64;
        let bytes = encode_instructions(insns, start_va).expect("encode test");
        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes: bytes.clone(),
            raw_name: None,
            section_index: None,
        };
        let cfg = FunctionCfg::build(&span, None);
        let mut factory = InstructionInfoFactory::new();
        let mut dec = Decoder::with_ip(64, &bytes, start_va, DecoderOptions::NONE);
        let mut all_m = Vec::new();
        while dec.can_decode() {
            let instr = dec.decode();
            let off = (instr.ip() - start_va) as usize;
            all_m.push(MachineInsn::decode_with_factory(
                instr,
                bytes[off..off + instr.len()].to_vec(),
                &mut factory,
            ));
        }
        let liveness = analyze_function_liveness(&cfg, &all_m, CallAbi::Win64);
        let block_insns: Vec<Vec<MachineInsn>> = cfg
            .blocks
            .iter()
            .map(|b| all_m[b.insn_range.clone()].to_vec())
            .collect();
        let block_dags: Vec<BlockDag> = block_insns.iter().map(|b| BlockDag::build(b)).collect();
        let image = LoadedImage {
            image_base: 0x1000,
            ..LoadedImage::default()
        };
        let targets = WholeImageTargets::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        run(&ctx, &span, &cfg, &liveness, &block_insns, &block_dags)
    }

    #[test]
    fn folds_gpr_load_into_add_when_temp_dead() {
        let mem = MemoryOperand::with_base_displ(Register::RDX, 8);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, mem).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "mem-fold-gpr")
            .expect("should fold gpr load");
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn folds_vex_load_into_vaddps_when_temp_dead() {
        let mem = MemoryOperand::with_base_displ(Register::RDX, 0);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, mem).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM1,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "mem-fold-simd")
            .expect("should fold vex load");
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn keeps_load_when_temp_still_live() {
        let mem = MemoryOperand::with_base_displ(Register::RDX, 8);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, mem).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
    }
}
