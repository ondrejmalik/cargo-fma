//! Redundant self-copy elimination and forward GPR/SIMD copy propagation.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, Mnemonic, OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, LANE_ALL_256, LANE_ALL_512, LANE_LOW_128, MachineInsn,
    NUM_GPRS, NUM_SIMD, RegState, gpr_info, upper_known_zero_in_table, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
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
        if insns.is_empty() || block_id >= cfg.blocks.len() {
            continue;
        }
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        for i in 0..insns.len() {
            let cur = &insns[i];
            let Some((dst, src, is_simd, is_vex_128)) = classify_reg_copy(&cur.instr) else {
                continue;
            };

            // 1. Redundant self-copy elimination.
            if dst == src {
                let start_va = cur.address;
                let end_va = cur.address.saturating_add(u64::from(cur.len));
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                    continue;
                }
                if !is_simd && dst.is_gpr32() && (live_after[i].gprs[dst.number()] & 0xF0) != 0 {
                    // 32-bit GPR self-move zero-extends bits 32..63.
                    bump(&mut exclusions, ExclusionReason::UpperLanesLive);
                    continue;
                }
                if is_vex_128 {
                    let r = dst.number() as u8;
                    let upper_live = live_after[i].is_upper_lanes_live(r);
                    let upper_zero = (upper_zero_before[i] & (1u16 << r)) != 0;
                    if upper_live && !upper_zero {
                        bump(&mut exclusions, ExclusionReason::UpperLanesLive);
                        continue;
                    }
                }
                let rule_id = if is_simd {
                    "copy-elim-self-simd"
                } else {
                    "copy-elim-self-gpr"
                };
                let orig = [cur.instr];
                let repl: [Instruction; 0] = [];
                if let Some(cand) = validate_and_build(
                    ctx,
                    fn_rva,
                    RewriteCheck {
                        start_va,
                        end_va,
                        orig_bytes: &cur.bytes,
                        orig: &orig,
                        repl: &repl,
                        live_after: &live_after[i],
                        upper_zero_mask: upper_zero_before[i],
                        rule_id,
                        description: if is_simd {
                            "Eliminate redundant SIMD self-copy"
                        } else {
                            "Eliminate redundant GPR self-copy"
                        },
                    },
                    &mut exclusions,
                ) {
                    candidates.push(cand);
                }
                continue;
            }

            // 2. Forward copy propagation into immediately following instruction.
            if i + 1 >= insns.len() {
                continue;
            }
            let next = &insns[i + 1];
            let start_va = cur.address;
            let end_va = next.address.saturating_add(u64::from(next.len));
            if ctx.targets.has_interior(start_va, end_va) {
                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }
            if next.is_barrier || next.may_trap || next.flow_control != iced_x86::FlowControl::Next
            {
                continue;
            }
            if !is_dst_dead_after(dst, is_simd, &live_after[i + 1]) {
                continue;
            }
            let Some(new_next) = propagate_into_consumer(&next.instr, dst, src, is_simd) else {
                continue;
            };
            let mut orig_bytes = Vec::with_capacity(cur.bytes.len() + next.bytes.len());
            orig_bytes.extend_from_slice(&cur.bytes);
            orig_bytes.extend_from_slice(&next.bytes);
            let orig = [cur.instr, next.instr];
            let repl = [new_next];
            let rule_id = if is_simd {
                "copy-prop-simd"
            } else {
                "copy-prop-gpr"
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
                    live_after: &live_after[i + 1],
                    upper_zero_mask: upper_zero_before[i],
                    rule_id,
                    description: if is_simd {
                        "Propagate SIMD register copy into consumer"
                    } else {
                        "Propagate GPR register copy into consumer"
                    },
                },
                &mut exclusions,
            ) {
                candidates.push(cand);
            }
        }
    }

    (candidates, exclusions)
}

fn classify_reg_copy(instr: &Instruction) -> Option<(Register, Register, bool, bool)> {
    if instr.op_count() != 2
        || instr.op0_kind() != OpKind::Register
        || instr.op1_kind() != OpKind::Register
    {
        return None;
    }
    let dst = instr.op0_register();
    let src = instr.op1_register();
    match instr.mnemonic() {
        Mnemonic::Mov => {
            let same_class =
                (dst.is_gpr64() && src.is_gpr64()) || (dst.is_gpr32() && src.is_gpr32());
            same_class.then_some((dst, src, false, false))
        }
        Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Movapd
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu => (dst.is_xmm() && src.is_xmm()).then_some((dst, src, true, false)),
        Mnemonic::Vmovaps
        | Mnemonic::Vmovups
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu => {
            if dst.is_xmm() && src.is_xmm() {
                Some((dst, src, true, true))
            } else if dst.is_ymm() && src.is_ymm() {
                Some((dst, src, true, false))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn is_dst_dead_after(dst: Register, is_simd: bool, live: &RegState) -> bool {
    if is_simd {
        let Some((idx, _)) = vec_info(dst) else {
            return false;
        };
        !live.is_simd_lane_live(idx, LANE_ALL_512)
    } else {
        let Some((idx, _, _)) = gpr_info(dst) else {
            return false;
        };
        !live.is_gpr_live(idx, 0xFF)
    }
}

fn propagate_into_consumer(
    consumer: &Instruction,
    dst: Register,
    src: Register,
    is_simd: bool,
) -> Option<Instruction> {
    if dst == src {
        return None;
    }
    // Only rewrite pure register operands whose width matches dst/src exactly.
    let mut updated = *consumer;
    let mut replaced = false;
    let mut info_factory = iced_x86::InstructionInfoFactory::new();
    let info = info_factory.info(consumer);

    // Reject if the consumer reads or writes dst through memory base/index (handled separately)
    // or modifies src in a conflicting way.
    for op_idx in 0..consumer.op_count() {
        let kind = consumer.op_kind(op_idx);
        let access = info.op_access(op_idx);
        if kind == OpKind::Memory {
            if consumer.memory_base() == dst || consumer.memory_index() == dst {
                return None;
            }
            continue;
        }
        if kind != OpKind::Register {
            continue;
        }
        let reg = consumer.op_register(op_idx);
        if reg == src {
            let writes_src = matches!(
                access,
                iced_x86::OpAccess::Write
                    | iced_x86::OpAccess::CondWrite
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            );
            if writes_src {
                return None;
            }
        }
        if reg != dst {
            // Also guard against partial-register alias of dst (e.g. rax vs eax).
            if !is_simd && same_gpr_number(reg, dst) {
                return None;
            }
            if is_simd && same_simd_number(reg, dst) {
                return None;
            }
            continue;
        }
        // Only replace pure-read operands so we never accidentally clobber `src`.
        if access != iced_x86::OpAccess::Read {
            return None;
        }
        // Guard width compatibility for legacy SSE consumers reading upper lanes.
        if is_simd && src.is_xmm() != dst.is_xmm() {
            return None;
        }
        updated.set_op_register(op_idx, src);
        replaced = true;
    }
    let _ = (LANE_LOW_128, LANE_ALL_256);
    replaced.then_some(updated)
}

fn same_gpr_number(a: Register, b: Register) -> bool {
    matches!((gpr_info(a), gpr_info(b)), (Some((ia, _, _)), Some((ib, _, _))) if ia == ib)
}

fn same_simd_number(a: Register, b: Register) -> bool {
    matches!((vec_info(a), vec_info(b)), (Some((ia, _)), Some((ib, _))) if ia == ib)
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
        pass: PassId::CopyElim,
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
    use iced_x86::{Code, InstructionInfoFactory};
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
    fn eliminates_redundant_mov64_self_copy() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "copy-elim-self-gpr")
            .expect("should eliminate mov rax, rax");
        assert!(hit.new_bytes.is_empty());
        assert_eq!(hit.bytes_saved, 3);
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn keeps_mov32_self_copy_when_upper_bits_live() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Mov_r32_rm32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.iter().all(|c| c.rule_id != "copy-elim-self-gpr"));
        assert!(excl.contains_key(ExclusionReason::UpperLanesLive.as_str()));
    }

    #[test]
    fn eliminates_redundant_sse_and_vex_self_copy() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM0).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.iter().any(|c| c.rule_id == "copy-elim-self-simd"));

        let (cands_ymm, _) = run_on_insns(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands_ymm.iter().any(|c| c.rule_id == "copy-elim-self-simd"));
    }

    #[test]
    fn propagates_gpr_and_simd_copies_when_dst_dead() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, Register::RBX).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "copy-prop-gpr")
            .expect("should propagate rcx -> rbx");
        assert!(hit.new_asm.contains("rbx"));

        let (simd_cands, _) = run_on_insns(&[
            Instruction::with2(
                Code::VEX_Vmovaps_ymm_ymmm256,
                Register::YMM2,
                Register::YMM1,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM2,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(simd_cands.iter().any(|c| c.rule_id == "copy-prop-simd"));
    }
}
