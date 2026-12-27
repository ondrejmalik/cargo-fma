//! Fold GPR/SIMD loads directly into following compute instructions when temp reg is dead.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Code, Decoder, DecoderOptions, Encoder, FlowControl, Formatter, Instruction, IntelFormatter,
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
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

use super::PassContext;

const MAX_FOLD_DISTANCE: usize = 8;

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
            let gpr_match = match_gpr_load(&load.instr);
            let simd_match = if gpr_match.is_none() {
                match_simd_load(&load.instr)
            } else {
                None
            };
            if gpr_match.is_none() && simd_match.is_none() {
                continue;
            }
            let (tmp, mem_op, is_simd) = if let Some((t, m)) = gpr_match {
                (t, m, false)
            } else if let Some((t, m)) = simd_match {
                (t, m, true)
            } else {
                continue;
            };
            let base_reg = load.instr.memory_base();
            let index_reg = load.instr.memory_index();
            let max_end = (i + 1 + MAX_FOLD_DISTANCE).min(insns.len());

            for j in (i + 1)..max_end {
                let op = &insns[j];
                if op.is_barrier || op.flow_control != FlowControl::Next {
                    break;
                }

                // Attempt to fold `load` into `op` when `op` itself does not touch memory.
                if !op.has_mem_read() && !op.has_mem_write() {
                    let temp_dead = if is_simd {
                        vec_info(tmp).is_some_and(|(idx, _)| {
                            !live_after[j].is_simd_lane_live(idx, LANE_ALL_512)
                        })
                    } else {
                        gpr_info(tmp).is_some_and(|(idx, _, _)| {
                            !live_after[j].is_gpr_live(idx, BYTE_MASK_64)
                        })
                    };
                    if temp_dead {
                        let folded_opt = if is_simd {
                            fold_simd_op(&op.instr, load.instr.mnemonic(), tmp, mem_op)
                        } else {
                            fold_gpr_op(&op.instr, tmp, mem_op)
                        };
                        if let Some(folded_raw) = folded_opt {
                            let start_va = load.address;
                            let end_va = op.address.saturating_add(u64::from(op.len));
                            if ctx.targets.has_interior(start_va, end_va) {
                                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                                break;
                            }
                            let Some(repl) = build_folded_sequence(
                                &insns[(i + 1)..j],
                                &folded_raw,
                                load.address,
                                start_va,
                            ) else {
                                bump(&mut exclusions, ExclusionReason::RelocationProtected);
                                break;
                            };
                            let orig: Vec<Instruction> =
                                insns[i..=j].iter().map(|m| m.instr).collect();
                            let orig_bytes = concat_bytes(&insns[i..=j]);
                            let (rule_id, description) = if is_simd {
                                (
                                    "mem-fold-simd",
                                    "Fold VEX SIMD load directly into compute operand",
                                )
                            } else {
                                ("mem-fold-gpr", "Fold GPR load directly into ALU operand")
                            };
                            if let Some(cand) = validate_and_build(
                                ctx,
                                fn_rva,
                                RewriteCheck {
                                    start_va,
                                    end_va,
                                    orig_bytes: &orig_bytes,
                                    orig: &orig,
                                    repl: &repl,
                                    live_after: &live_after[j],
                                    upper_zero_mask: upper_zero_before[i],
                                    rule_id,
                                    description,
                                },
                                &mut exclusions,
                            ) {
                                candidates.push(cand);
                            }
                            break;
                        }
                    }
                }

                // Can we skip `op` as an intervening pure/non-aliasing instruction?
                if op.has_mem_write()
                    || op.may_trap
                    || (op.has_mem_read() && is_aligned_load(load.instr.mnemonic()))
                    || touches_reg_alias(op, tmp, is_simd, true)
                    || writes_addr_reg_alias(op, base_reg)
                    || writes_addr_reg_alias(op, index_reg)
                {
                    break;
                }
            }
        }
    }

    (candidates, exclusions)
}

fn build_folded_sequence(
    intervening: &[MachineInsn],
    folded_raw: &Instruction,
    load_orig_ip: u64,
    start_va: u64,
) -> Option<Vec<Instruction>> {
    let mut repl = Vec::with_capacity(intervening.len() + 1);
    let mut cursor_ip = start_va;
    let mut encoder = Encoder::new(64);
    for m in intervening {
        let reloc = relocate_rip_relative(&m.instr, m.address, cursor_ip).ok()?;
        let len = encoder.encode(&reloc, cursor_ip).ok()?;
        cursor_ip = cursor_ip.checked_add(len as u64)?;
        repl.push(reloc);
    }
    let folded = relocate_rip_relative(folded_raw, load_orig_ip, cursor_ip).ok()?;
    repl.push(folded);
    Some(repl)
}

fn is_aligned_load(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Vmovaps | Mnemonic::Vmovapd | Mnemonic::Vmovdqa
    )
}

fn touches_reg_alias(
    insn: &MachineInsn,
    reg: Register,
    is_simd: bool,
    include_reads: bool,
) -> bool {
    if is_simd {
        let Some((target, _)) = vec_info(reg) else {
            return true;
        };
        let write_hit = insn
            .all_writes()
            .any(|w| matches!(vec_info(w.reg), Some((idx, _)) if idx == target));
        if write_hit {
            return true;
        }
        include_reads
            && insn
                .all_reads()
                .any(|r| matches!(vec_info(r.reg), Some((idx, _)) if idx == target))
    } else {
        let Some((target, _, _)) = gpr_info(reg) else {
            return true;
        };
        let write_hit = insn
            .all_writes()
            .any(|w| matches!(gpr_info(w.reg), Some((idx, _, _)) if idx == target));
        if write_hit {
            return true;
        }
        include_reads
            && insn
                .all_reads()
                .any(|r| matches!(gpr_info(r.reg), Some((idx, _, _)) if idx == target))
    }
}

fn writes_addr_reg_alias(insn: &MachineInsn, reg: Register) -> bool {
    if reg == Register::None || reg == Register::RIP || reg == Register::EIP {
        return false;
    }
    let Some((target, _, _)) = gpr_info(reg) else {
        return true;
    };
    insn.all_writes()
        .any(|w| matches!(gpr_info(w.reg), Some((idx, _, _)) if idx == target))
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

fn fold_simd_op(
    op: &Instruction,
    load_mn: Mnemonic,
    tmp: Register,
    mem: MemoryOperand,
) -> Option<Instruction> {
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

    // Match scalar loads strictly to scalar ops and packed loads to packed ops.
    let (code, is_comm) = match (load_mn, op.mnemonic(), is_ymm) {
        (Mnemonic::Vmovss, Mnemonic::Vaddss, false) => (Code::VEX_Vaddss_xmm_xmm_xmmm32, true),
        (Mnemonic::Vmovss, Mnemonic::Vsubss, false) => (Code::VEX_Vsubss_xmm_xmm_xmmm32, false),
        (Mnemonic::Vmovss, Mnemonic::Vmulss, false) => (Code::VEX_Vmulss_xmm_xmm_xmmm32, true),
        (Mnemonic::Vmovss, Mnemonic::Vdivss, false) => (Code::VEX_Vdivss_xmm_xmm_xmmm32, false),
        (Mnemonic::Vmovsd, Mnemonic::Vaddsd, false) => (Code::VEX_Vaddsd_xmm_xmm_xmmm64, true),
        (Mnemonic::Vmovsd, Mnemonic::Vsubsd, false) => (Code::VEX_Vsubsd_xmm_xmm_xmmm64, false),
        (Mnemonic::Vmovsd, Mnemonic::Vmulsd, false) => (Code::VEX_Vmulsd_xmm_xmm_xmmm64, true),
        (Mnemonic::Vmovsd, Mnemonic::Vdivsd, false) => (Code::VEX_Vdivsd_xmm_xmm_xmmm64, false),
        (Mnemonic::Vmovss | Mnemonic::Vmovsd, _, _) => return None,
        (_, Mnemonic::Vaddps, false) => (Code::VEX_Vaddps_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vaddps, true) => (Code::VEX_Vaddps_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vaddpd, false) => (Code::VEX_Vaddpd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vaddpd, true) => (Code::VEX_Vaddpd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vsubps, false) => (Code::VEX_Vsubps_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vsubps, true) => (Code::VEX_Vsubps_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vsubpd, false) => (Code::VEX_Vsubpd_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vsubpd, true) => (Code::VEX_Vsubpd_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vmulps, false) => (Code::VEX_Vmulps_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vmulps, true) => (Code::VEX_Vmulps_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vmulpd, false) => (Code::VEX_Vmulpd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vmulpd, true) => (Code::VEX_Vmulpd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vdivps, false) => (Code::VEX_Vdivps_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vdivps, true) => (Code::VEX_Vdivps_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vdivpd, false) => (Code::VEX_Vdivpd_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vdivpd, true) => (Code::VEX_Vdivpd_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vminps, false) => (Code::VEX_Vminps_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vminps, true) => (Code::VEX_Vminps_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vmaxps, false) => (Code::VEX_Vmaxps_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vmaxps, true) => (Code::VEX_Vmaxps_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vminpd, false) => (Code::VEX_Vminpd_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vminpd, true) => (Code::VEX_Vminpd_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vmaxpd, false) => (Code::VEX_Vmaxpd_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vmaxpd, true) => (Code::VEX_Vmaxpd_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vandps, false) => (Code::VEX_Vandps_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vandps, true) => (Code::VEX_Vandps_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vorps, false) => (Code::VEX_Vorps_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vorps, true) => (Code::VEX_Vorps_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vxorps, false) => (Code::VEX_Vxorps_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vxorps, true) => (Code::VEX_Vxorps_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vandpd, false) => (Code::VEX_Vandpd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vandpd, true) => (Code::VEX_Vandpd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vorpd, false) => (Code::VEX_Vorpd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vorpd, true) => (Code::VEX_Vorpd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vxorpd, false) => (Code::VEX_Vxorpd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vxorpd, true) => (Code::VEX_Vxorpd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpand, false) => (Code::VEX_Vpand_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpand, true) => (Code::VEX_Vpand_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpor, false) => (Code::VEX_Vpor_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpor, true) => (Code::VEX_Vpor_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpxor, false) => (Code::VEX_Vpxor_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpxor, true) => (Code::VEX_Vpxor_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpaddb, false) => (Code::VEX_Vpaddb_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpaddb, true) => (Code::VEX_Vpaddb_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpaddw, false) => (Code::VEX_Vpaddw_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpaddw, true) => (Code::VEX_Vpaddw_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpaddd, false) => (Code::VEX_Vpaddd_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpaddd, true) => (Code::VEX_Vpaddd_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpaddq, false) => (Code::VEX_Vpaddq_xmm_xmm_xmmm128, true),
        (_, Mnemonic::Vpaddq, true) => (Code::VEX_Vpaddq_ymm_ymm_ymmm256, true),
        (_, Mnemonic::Vpsubb, false) => (Code::VEX_Vpsubb_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vpsubb, true) => (Code::VEX_Vpsubb_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vpsubw, false) => (Code::VEX_Vpsubw_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vpsubw, true) => (Code::VEX_Vpsubw_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vpsubd, false) => (Code::VEX_Vpsubd_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vpsubd, true) => (Code::VEX_Vpsubd_ymm_ymm_ymmm256, false),
        (_, Mnemonic::Vpsubq, false) => (Code::VEX_Vpsubq_xmm_xmm_xmmm128, false),
        (_, Mnemonic::Vpsubq, true) => (Code::VEX_Vpsubq_ymm_ymm_ymmm256, false),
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
        VerifyLiveness {
            live_gprs,
            live_simd_lanes: &live_after.simd,
            live_flags: live_after.flags,
            orig_upper_known_zero: upper_zero_mask,
        },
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
    for (r, &live) in state.gprs.iter().enumerate().take(NUM_GPRS) {
        if live != 0 {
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

    #[test]
    fn folds_vmovups_into_vsubps_and_commutative_vaddps() {
        let slot = MemoryOperand::with_base_displ(Register::RSP, 0x60);
        // Mirrors spill_heavy_kernel.exe fn=0x1360 (14000149e -> 1400014a4).
        // Use YMM3 as volatile temp so it is dead at Win64 ret (XMM0 is return, XMM6..15 are NV).
        let (sub_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let sub_hit = sub_cands
            .iter()
            .find(|c| c.rule_id == "mem-fold-simd")
            .expect("should fold vmovups into vsubps");
        assert_eq!(
            sub_hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
        assert!(sub_hit.new_asm.contains("vsubps"));

        // Commutative swap: vmovups ymm3, [mem]; vaddps ymm2, ymm3, ymm4 -> vaddps ymm2, ymm4, [mem].
        let (comm_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM3,
                Register::YMM4,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(comm_cands.iter().any(|c| c.rule_id == "mem-fold-simd"));

        // Negative control: non-commutative vsubps with temp in src1 MUST NOT swap operands.
        let (nc_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM3,
                Register::YMM4,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(nc_cands.is_empty());

        // Also mirror exact ymm0 register from spill_heavy_kernel.exe when ymm0 is overwritten after.
        let (y0_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM0, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM0,
            )
            .unwrap(),
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(y0_cands.iter().any(|c| c.rule_id == "mem-fold-simd"));
    }

    #[test]
    fn folds_non_adjacent_load_across_pure_intervening_and_rejects_alias() {
        let slot = MemoryOperand::with_base_displ(Register::RDX, 0x20);
        // Pure intervening op does not touch ymm3, rdx, or memory.
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vmulps_ymm_ymm_ymmm256,
                Register::YMM4,
                Register::YMM4,
                Register::YMM5,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "mem-fold-simd")
            .expect("should fold non-adjacent vmovups across pure vmulps");
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );

        // Intervening memory write must block folding.
        let store_slot = MemoryOperand::with_base_displ(Register::RSI, 0);
        let (blocked_mem, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, store_slot, Register::R8).unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(blocked_mem.is_empty());

        // Intervening base-register write must block folding.
        let (blocked_base, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM3, slot).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RDX, 8).unwrap(),
            Instruction::with3(
                Code::VEX_Vsubps_ymm_ymm_ymmm256,
                Register::YMM2,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(blocked_base.is_empty());
    }

    #[test]
    fn folds_scalar_vmovss_only_into_scalar_ops() {
        let slot = MemoryOperand::with_base_displ(Register::RDX, 0x10);
        let (ok_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovss_xmm_m32, Register::XMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddss_xmm_xmm_xmmm32,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(ok_cands.iter().any(|c| c.rule_id == "mem-fold-simd"));

        // Negative control: scalar vmovss MUST NOT fold into packed vaddps.
        let (bad_cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovss_xmm_m32, Register::XMM3, slot).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM1,
                Register::XMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(bad_cands.is_empty());
    }
}
