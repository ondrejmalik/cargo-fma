//! Zero-idiom lowering (`mov r, 0` -> `xor r32, r32`) and redundant zeroing elimination.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Formatter, Instruction, IntelFormatter, Mnemonic,
    OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BlockDag, EFLAGS_ARITH_MASK, FunctionCfg, FunctionLiveness, MachineInsn, NUM_GPRS, NUM_SIMD,
    RegState, gpr_info, upper_known_zero_in_table, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

use super::PassContext;

const MAX_REDUNDANT_WINDOW: usize = 6;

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

        // Track last proven zeroing instruction index for each GPR / SIMD register in-block.
        let mut gpr_zero_at: [Option<usize>; NUM_GPRS] = [None; NUM_GPRS];
        let mut simd_zero_at: [Option<(usize, bool)>; NUM_SIMD] = [None; NUM_SIMD];

        for i in 0..insns.len() {
            let cur = &insns[i];
            let flags_dead = (live_after[i].flags & EFLAGS_ARITH_MASK) == 0;

            // 1. Check redundant zeroing elimination first (saves the entire instruction).
            let mut eliminated_redundant = false;
            if let Some((reg_idx, is_simd, needs_256)) = classify_zeroing(&cur.instr) {
                let prev_opt = if is_simd {
                    simd_zero_at[reg_idx]
                        .and_then(|(p, is_256)| (!needs_256 || is_256).then_some(p))
                } else {
                    gpr_zero_at[reg_idx]
                };

                if let Some(prev_idx) = prev_opt
                    && i - prev_idx <= MAX_REDUNDANT_WINDOW
                {
                    let writes_flags = (cur.flags_write | cur.flags_undef) != 0;
                    if writes_flags && !flags_dead {
                        bump(&mut exclusions, ExclusionReason::FlagsLive);
                    } else {
                        let start_va = insns[prev_idx].address;
                        let end_va = cur.address.saturating_add(u64::from(cur.len));
                        if ctx.targets.has_interior(start_va, end_va) {
                            bump(&mut exclusions, ExclusionReason::InteriorTarget);
                        } else if insns[prev_idx..i]
                            .iter()
                            .all(|x| !x.is_barrier && x.flow_control == FlowControl::Next)
                        {
                            let mut orig_bytes = Vec::new();
                            let mut orig = Vec::with_capacity(i - prev_idx + 1);
                            let mut repl = Vec::with_capacity(i - prev_idx);
                            for (k, insn) in insns.iter().enumerate().take(i + 1).skip(prev_idx) {
                                orig_bytes.extend_from_slice(&insn.bytes);
                                orig.push(insn.instr);
                                if k != i {
                                    repl.push(insn.instr);
                                }
                            }
                            let rule_id = if is_simd {
                                "redundant-zero-simd"
                            } else {
                                "redundant-zero-gpr"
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
                                    live_after: &live_after[i],
                                    upper_zero_mask: upper_zero_before[prev_idx],
                                    rule_id,
                                    description: if is_simd {
                                        "Eliminate redundant SIMD zeroing instruction"
                                    } else {
                                        "Eliminate redundant GPR zeroing instruction"
                                    },
                                },
                                &mut exclusions,
                            ) {
                                candidates.push(cand);
                                eliminated_redundant = true;
                            }
                        }
                    }
                }
            }

            // 2. `mov r32/r64, 0` -> `xor r32, r32` (when arithmetic flags are dead).
            if !eliminated_redundant && let Some(reg32) = match_mov_zero(&cur.instr) {
                let start_va = cur.address;
                let end_va = cur.address.saturating_add(u64::from(cur.len));
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_dead {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(xor_insn) = Instruction::with2(Code::Xor_rm32_r32, reg32, reg32) {
                    let orig = [cur.instr];
                    let repl = [xor_insn];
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
                            rule_id: "mov-zero-to-xor32",
                            description: "Replace mov r, 0 with zero-idiom xor r32, r32",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // Update forward known-zero tracking after processing instruction `i`.
            update_zero_tracking(cur, i, &mut gpr_zero_at, &mut simd_zero_at);
        }
    }

    (candidates, exclusions)
}

fn match_mov_zero(instr: &Instruction) -> Option<Register> {
    if instr.mnemonic() != Mnemonic::Mov || instr.op_count() != 2 {
        return None;
    }
    if instr.op0_kind() != OpKind::Register {
        return None;
    }
    let is_imm_zero = matches!(
        instr.op1_kind(),
        OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
    ) && instr.immediate(1) == 0;
    if !is_imm_zero {
        return None;
    }
    let dst = instr.op0_register();
    if !(dst.is_gpr32() || dst.is_gpr64()) {
        return None;
    }
    let (idx, _, _) = gpr_info(dst)?;
    gpr32_from_index(idx)
}

/// Returns `(reg_index, is_simd, zeroes_full_256)` when `instr` zeroes `reg_index`.
fn classify_zeroing(instr: &Instruction) -> Option<(usize, bool, bool)> {
    let mn = instr.mnemonic();
    let ops = instr.op_count();
    if ops == 2 && instr.op0_kind() == OpKind::Register {
        let dst = instr.op0_register();
        if mn == Mnemonic::Mov
            && matches!(
                instr.op1_kind(),
                OpKind::Immediate32 | OpKind::Immediate32to64 | OpKind::Immediate64
            )
            && instr.immediate(1) == 0
            && (dst.is_gpr32() || dst.is_gpr64())
        {
            return Some((dst.number(), false, false));
        }
        if instr.op1_kind() == OpKind::Register && dst == instr.op1_register() {
            if matches!(mn, Mnemonic::Xor | Mnemonic::Sub) && (dst.is_gpr32() || dst.is_gpr64()) {
                return Some((dst.number(), false, false));
            }
            if matches!(mn, Mnemonic::Pxor | Mnemonic::Xorps | Mnemonic::Xorpd) && dst.is_xmm() {
                return Some((dst.number(), true, false));
            }
        }
    }
    if ops == 3
        && instr.op0_kind() == OpKind::Register
        && instr.op1_kind() == OpKind::Register
        && instr.op2_kind() == OpKind::Register
        && instr.op1_register() == instr.op2_register()
        && matches!(mn, Mnemonic::Vpxor | Mnemonic::Vxorps | Mnemonic::Vxorpd)
    {
        let dst = instr.op0_register();
        if dst.is_xmm() || dst.is_ymm() {
            // VEX-128 and VEX-256 both zero bits [128..255) on Zen 2.
            return Some((dst.number(), true, true));
        }
    }
    None
}

fn update_zero_tracking(
    insn: &MachineInsn,
    idx: usize,
    gpr_zero_at: &mut [Option<usize>; NUM_GPRS],
    simd_zero_at: &mut [Option<(usize, bool)>; NUM_SIMD],
) {
    if insn.is_barrier
        || matches!(
            insn.flow_control,
            FlowControl::Call | FlowControl::IndirectCall
        )
    {
        *gpr_zero_at = [None; NUM_GPRS];
        *simd_zero_at = [None; NUM_SIMD];
        return;
    }
    for w in insn.all_writes() {
        if let Some((r, _, _)) = gpr_info(w.reg) {
            if (r as usize) < NUM_GPRS {
                gpr_zero_at[r as usize] = None;
            }
        } else if let Some((r, _)) = vec_info(w.reg)
            && (r as usize) < NUM_SIMD
        {
            simd_zero_at[r as usize] = None;
        }
    }
    if let Some((r, is_simd, zeroes_256)) = classify_zeroing(&insn.instr) {
        if is_simd && r < NUM_SIMD {
            simd_zero_at[r] = Some((idx, zeroes_256));
        } else if !is_simd && r < NUM_GPRS {
            gpr_zero_at[r] = Some(idx);
        }
    }
}

fn gpr32_from_index(idx: u8) -> Option<Register> {
    match idx {
        0 => Some(Register::EAX),
        1 => Some(Register::ECX),
        2 => Some(Register::EDX),
        3 => Some(Register::EBX),
        4 => Some(Register::ESP),
        5 => Some(Register::EBP),
        6 => Some(Register::ESI),
        7 => Some(Register::EDI),
        8 => Some(Register::R8D),
        9 => Some(Register::R9D),
        10 => Some(Register::R10D),
        11 => Some(Register::R11D),
        12 => Some(Register::R12D),
        13 => Some(Register::R13D),
        14 => Some(Register::R14D),
        15 => Some(Register::R15D),
        _ => None,
    }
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
        pass: PassId::Zeroing,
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
    for (r, &live) in state.gprs.iter().enumerate() {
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
    fn lowers_mov_zero_to_xor32_when_flags_dead() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_imm64, Register::RAX, 0u64).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "mov-zero-to-xor32")
            .expect("should lower mov rax, 0");
        assert_eq!(hit.new_bytes, vec![0x31, 0xC0]);
        assert!(hit.bytes_saved > 0);
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn rejects_mov_zero_when_flags_live() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Cmp_rm64_imm8, Register::RCX, 1i32).unwrap(),
            Instruction::with2(Code::Mov_r32_imm32, Register::EAX, 0u32).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.iter().all(|c| c.rule_id != "mov-zero-to-xor32"));
        assert!(excl.contains_key(ExclusionReason::FlagsLive.as_str()));
    }

    #[test]
    fn eliminates_redundant_gpr_and_simd_zeroing() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with2(Code::Xor_rm32_r32, Register::EAX, Register::EAX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.iter().any(|c| c.rule_id == "redundant-zero-gpr"));

        let (simd_cands, _) = run_on_insns(&[
            Instruction::with3(
                Code::VEX_Vpxor_xmm_xmm_xmmm128,
                Register::XMM0,
                Register::XMM0,
                Register::XMM0,
            )
            .unwrap(),
            Instruction::with3(
                Code::VEX_Vpxor_ymm_ymm_ymmm256,
                Register::YMM0,
                Register::YMM0,
                Register::YMM0,
            )
            .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            simd_cands
                .iter()
                .any(|c| c.rule_id == "redundant-zero-simd")
        );
    }
}
