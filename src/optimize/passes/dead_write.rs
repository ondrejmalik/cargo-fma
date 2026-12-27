//! Dead register-write elimination for pure register instructions with dead outputs and flags.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{FlowControl, Formatter, Instruction, IntelFormatter, Mnemonic, OpAccess, Register};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BYTE_MASK_64, BlockDag, FunctionCfg, FunctionLiveness, LANE_ALL_512, LANE_UPPER_ALL,
    MachineInsn, NUM_GPRS, NUM_SIMD, RegState, SimdLaneBehavior, gpr_info,
    upper_known_zero_in_table, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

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
    let base = ctx.image.image_base;

    let fn_has_indirect_branch = cfg.blocks.iter().any(|b| b.has_indirect_branch);
    for (block_id, insns) in block_insns.iter().enumerate() {
        if insns.is_empty() || block_id >= cfg.blocks.len() {
            continue;
        }
        let block = &cfg.blocks[block_id];
        if fn_has_indirect_branch
            || (block.preds.is_empty() && !block.is_entry)
            || insns.iter().any(|ins| {
                ins.instr.is_invalid()
                    || matches!(
                        ins.flow_control,
                        FlowControl::IndirectBranch
                            | FlowControl::IndirectCall
                            | FlowControl::Exception
                            | FlowControl::Interrupt
                            | FlowControl::XbeginXabortXend
                    )
            })
        {
            bump(&mut exclusions, ExclusionReason::UnknownControlFlow);
            continue;
        }
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        for i in 0..insns.len() {
            let cur = &insns[i];
            if cur.flow_control != FlowControl::Next
                || cur.is_barrier
                || cur.may_trap
                || cur.has_mem_write()
                || cur.instr.op_mask() != Register::None
                || cur.all_writes().any(|w| {
                    w.is_cond_write
                        || matches!(w.access, OpAccess::CondWrite | OpAccess::ReadCondWrite)
                })
                || matches!(
                    cur.instr.mnemonic(),
                    Mnemonic::Nop
                        | Mnemonic::Fnop
                        | Mnemonic::Endbr64
                        | Mnemonic::Endbr32
                        | Mnemonic::Vzeroupper
                        | Mnemonic::Vzeroall
                )
            {
                continue;
            }
            if cur.explicit_writes.is_empty() && cur.implicit_writes.is_empty() {
                continue;
            }

            let live = &live_after[i];
            let written_flags = cur.flags_write | cur.flags_undef;
            if (written_flags & live.flags) != 0 {
                bump(&mut exclusions, ExclusionReason::FlagsLive);
                continue;
            }

            let mut skip = false;
            let mut upper_only_live = false;
            for w in cur.all_writes() {
                if let Some((idx, mask, zext)) = gpr_info(w.reg) {
                    // Never eliminate stack/frame pointer adjustments.
                    if idx == 4 || idx == 5 {
                        skip = true;
                        break;
                    }
                    let check = if zext { BYTE_MASK_64 } else { mask };
                    if live.is_gpr_live(idx, check) {
                        skip = true;
                        break;
                    }
                } else if let Some((idx, default_lanes)) = vec_info(w.reg) {
                    let killed_lanes = match w.simd_behavior {
                        SimdLaneBehavior::PreserveUpper { written_lanes, .. } => written_lanes,
                        SimdLaneBehavior::ZeroUpper {
                            written_lanes,
                            zeroed_lanes,
                        } => written_lanes | zeroed_lanes,
                        SimdLaneBehavior::FullWrite { written_lanes } => written_lanes,
                        SimdLaneBehavior::ZeroUpperAll => LANE_UPPER_ALL,
                        SimdLaneBehavior::ZeroAll => LANE_ALL_512,
                        SimdLaneBehavior::None => default_lanes,
                    };
                    if live.is_simd_lane_live(idx, killed_lanes) {
                        if !live.is_simd_lane_live(idx, killed_lanes & !LANE_UPPER_ALL) {
                            upper_only_live = true;
                        }
                        skip = true;
                        break;
                    }
                } else {
                    // Unknown architectural register write: fail closed.
                    skip = true;
                    break;
                }
            }
            if skip {
                if upper_only_live {
                    bump(&mut exclusions, ExclusionReason::UpperLanesLive);
                }
                continue;
            }

            let start_va = cur.address;
            let end_va = cur.address.saturating_add(u64::from(cur.len));
            if ctx.targets.has_interior(start_va, end_va) {
                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let orig = [cur.instr];
            let repl: [Instruction; 0] = [];
            let live_gprs = regstate_live_gprs(live);
            let proof = verify_candidate(
                &orig,
                &repl,
                ctx.mode,
                "dead-write-elim",
                VerifyLiveness {
                    live_gprs,
                    live_simd_lanes: &live.simd,
                    live_flags: live.flags,
                    orig_upper_known_zero: upper_zero_before[i],
                },
                false,
            );
            if proof.status != VerificationStatus::Proven {
                let reason = match proof.status {
                    VerificationStatus::Unsupported => ExclusionReason::UnsupportedSemantics,
                    _ => ExclusionReason::InsufficientProof,
                };
                bump(&mut exclusions, reason);
                continue;
            }

            let delta = compare_sequences(&orig, &repl);
            if !zen2_profitable(&delta) {
                bump(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            candidates.push(Candidate {
                id: ctx.next_id.fetch_add(1, Ordering::Relaxed),
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(base),
                end_rva: end_va.saturating_sub(base),
                pass: PassId::DeadWrite,
                rule_id: "dead-write-elim".to_owned(),
                description: "Eliminate pure register write with dead outputs and flags".to_owned(),
                orig_bytes: cur.bytes.clone(),
                new_bytes: Vec::new(),
                orig_asm: format_asm(&orig),
                new_asm: String::new(),
                bytes_saved: cur.bytes.len() as i32,
                cost_delta: Some(delta),
                proof: Some(proof),
                excluded: None,
            });
        }
    }

    (candidates, exclusions)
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
    use crate::optimize::rewrite::encode_instructions;
    use iced_x86::{Code, Decoder, DecoderOptions, InstructionInfoFactory, Register};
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
    fn eliminates_dead_gpr_and_simd_writes() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RDX).unwrap(),
            Instruction::with3(
                Code::VEX_Vaddps_ymm_ymm_ymmm256,
                Register::YMM1,
                Register::YMM2,
                Register::YMM3,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert_eq!(cands.len(), 2);
        assert!(cands.iter().all(|c| c.new_bytes.is_empty()));
    }

    #[test]
    fn preserves_live_return_and_live_flags() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RDX).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RDX).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
        assert!(excl.contains_key(ExclusionReason::FlagsLive.as_str()));
    }

    #[test]
    fn preserves_trapping_memory_load() {
        let mem = iced_x86::MemoryOperand::with_base(Register::RDX);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, mem).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
    }

    #[test]
    fn preserves_lea_before_cmovne() {
        let rip_mem = iced_x86::MemoryOperand::with_base_displ(Register::RIP, 0x1100);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Lea_r64_m, Register::RBX, rip_mem).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::R9, Register::R9).unwrap(),
            Instruction::with2(Code::Cmovne_r64_rm64, Register::RBX, Register::R9).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands.is_empty(),
            "expected lea rbx before cmovne to be preserved, got {cands:?}"
        );
    }

    #[test]
    fn preserves_eax_and_rax_across_calls() {
        let (cands1, _) = run_on_insns(&[
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with_branch(Code::Call_rel32_64, 0x2000).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands1.is_empty(),
            "expected xor eax, eax before call to be preserved, got {cands1:?}"
        );

        let (cands2, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with_branch(Code::Call_rel32_64, 0x2000).unwrap(),
            Instruction::with1(Code::Call_rm64, Register::RAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands2.is_empty(),
            "expected mov rax, rcx before call/call rax to be preserved, got {cands2:?}"
        );
    }

    #[test]
    fn preserves_unreachable_jump_table_block_xor_eax_before_ret() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with1(Code::Jmp_rm64, Register::RAX).unwrap(),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands.is_empty(),
            "expected xor eax, eax in unreachable/jump-table block to be preserved, got {cands:?}"
        );
        assert!(excl.contains_key(ExclusionReason::UnknownControlFlow.as_str()));
    }
}
