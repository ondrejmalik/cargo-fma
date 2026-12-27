//! Eliminate redundant `test reg, reg` after an ALU instruction defining identical live flags.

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
    BlockDag, EFLAGS_AF, EFLAGS_CF, EFLAGS_OF, EFLAGS_PF, EFLAGS_SF, EFLAGS_ZF, FunctionCfg,
    FunctionLiveness, MachineInsn, NUM_GPRS, NUM_SIMD, RegState, upper_known_zero_in_table,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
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

    for (block_id, insns) in block_insns.iter().enumerate() {
        if insns.len() < 2 || block_id >= cfg.blocks.len() {
            continue;
        }
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        for i in 0..insns.len() - 1 {
            let alu = &insns[i];
            let tst = &insns[i + 1];

            let Some(test_reg) = match_self_test(&tst.instr) else {
                continue;
            };
            let Some(matching_flags) = match_flag_producer(&alu.instr, test_reg) else {
                continue;
            };

            let start_va = alu.address;
            let end_va = tst.address.saturating_add(u64::from(tst.len));
            if ctx.targets.has_interior(start_va, end_va) {
                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            let live_flags_after = live_after[i + 1].flags;
            let test_relevant_flags =
                EFLAGS_CF | EFLAGS_PF | EFLAGS_AF | EFLAGS_ZF | EFLAGS_SF | EFLAGS_OF;
            let needed = live_flags_after & test_relevant_flags;
            if (needed & !matching_flags) != 0 {
                bump(&mut exclusions, ExclusionReason::FlagsLive);
                continue;
            }

            let mut orig_bytes = Vec::with_capacity(alu.bytes.len() + tst.bytes.len());
            orig_bytes.extend_from_slice(&alu.bytes);
            orig_bytes.extend_from_slice(&tst.bytes);
            let orig = [alu.instr, tst.instr];
            let repl = [alu.instr];

            let new_bytes = match encode_instructions(&repl, start_va) {
                Ok(b) => b,
                Err(_) => {
                    bump(&mut exclusions, ExclusionReason::UnsupportedSemantics);
                    continue;
                }
            };
            if new_bytes.len() > orig_bytes.len() {
                bump(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let repl_decoded = decode_slice(&new_bytes, start_va);
            let live_gprs = regstate_live_gprs(&live_after[i + 1]);
            let proof = verify_candidate(
                &orig,
                &repl_decoded,
                ctx.mode,
                "redundant-test-elim",
                VerifyLiveness {
                    live_gprs,
                    live_simd_lanes: &live_after[i + 1].simd,
                    live_flags: live_flags_after,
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

            let delta = compare_sequences(&orig, &repl_decoded);
            if !zen2_profitable(&delta) {
                bump(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            let base = ctx.image.image_base;
            candidates.push(Candidate {
                id: ctx.next_id.fetch_add(1, Ordering::Relaxed),
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(base),
                end_rva: end_va.saturating_sub(base),
                pass: PassId::RedundantTest,
                rule_id: "redundant-test-elim".to_owned(),
                description: "Eliminate redundant test reg, reg after matching ALU op".to_owned(),
                orig_bytes,
                new_bytes,
                orig_asm: format_asm(&orig),
                new_asm: format_asm(&repl_decoded),
                bytes_saved: tst.bytes.len() as i32,
                cost_delta: Some(delta),
                proof: Some(proof),
                excluded: None,
            });
        }
    }

    (candidates, exclusions)
}

fn match_self_test(instr: &Instruction) -> Option<Register> {
    if instr.mnemonic() != Mnemonic::Test
        || instr.op_count() != 2
        || instr.op0_kind() != OpKind::Register
        || instr.op1_kind() != OpKind::Register
    {
        return None;
    }
    let reg = instr.op0_register();
    if reg != instr.op1_register() {
        return None;
    }
    (reg.is_gpr64() || reg.is_gpr32() || reg.is_gpr16() || reg.is_gpr8()).then_some(reg)
}

/// Returns the bitmask of EFLAGS identically guaranteed by `alu` and `test reg, reg`.
fn match_flag_producer(alu: &Instruction, test_reg: Register) -> Option<u32> {
    if alu.op_count() == 0 || alu.op0_kind() != OpKind::Register || alu.op0_register() != test_reg {
        return None;
    }
    match alu.mnemonic() {
        Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
            // Identical ZF, SF, PF, CF=0, OF=0 (AF undefined in both).
            Some(EFLAGS_ZF | EFLAGS_SF | EFLAGS_PF | EFLAGS_CF | EFLAGS_OF | EFLAGS_AF)
        }
        Mnemonic::Add | Mnemonic::Sub | Mnemonic::Inc | Mnemonic::Dec => {
            // Matches ZF, SF, PF only; CF, OF, AF must be dead.
            Some(EFLAGS_ZF | EFLAGS_SF | EFLAGS_PF)
        }
        _ => None,
    }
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
            budget_ms: None,
            next_id: &next_id,
        };
        run(&ctx, &span, &cfg, &liveness, &block_insns, &block_dags)
    }

    #[test]
    fn eliminates_test_after_and_and_sub_when_cf_of_dead() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::And_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1009).unwrap(),
            Instruction::with(Code::Retnq),
            Instruction::with(Code::Retnq),
        ]);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].rule_id, "redundant-test-elim");

        let (sub_cands, _) = run_on_insns(&[
            Instruction::with2(Code::Sub_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1009).unwrap(),
            Instruction::with(Code::Retnq),
            Instruction::with(Code::Retnq),
        ]);
        assert_eq!(sub_cands.len(), 1);
    }

    #[test]
    fn rejects_test_after_sub_when_cf_live() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Sub_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RAX, Register::RAX).unwrap(),
            Instruction::with_branch(Code::Jb_rel8_64, 0x1009).unwrap(),
            Instruction::with(Code::Retnq),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
        assert!(excl.contains_key(ExclusionReason::FlagsLive.as_str()));
    }
}
