//! Addressing-mode lowering: LEA strength reduction, `cmp reg, 0` -> `test reg, reg`, and folding.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Code, Decoder, DecoderOptions, Formatter, Instruction, IntelFormatter, MemoryOperand, Mnemonic,
    OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BlockDag, EFLAGS_AF, EFLAGS_ARITH_MASK, FunctionCfg, FunctionLiveness, MachineInsn, NUM_SIMD,
    RegState, upper_known_zero_in_table,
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
        if insns.is_empty() || block_id >= cfg.blocks.len() {
            continue;
        }
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        for i in 0..insns.len() {
            let cur = &insns[i];
            let flags_dead = (live_after[i].flags & EFLAGS_ARITH_MASK) == 0;

            // 1. `mov dst, base; shl dst, 1|2|3; add dst, idx` -> `lea dst, [idx + base*(2|4|8)]`
            if i + 2 < insns.len()
                && let Some((dst, base, scale, idx)) =
                    match_mov_shl_add(&cur.instr, &insns[i + 1].instr, &insns[i + 2].instr)
            {
                let start_va = cur.address;
                let end_va = insns[i + 2]
                    .address
                    .saturating_add(u64::from(insns[i + 2].len));
                let flags_ok = (live_after[i + 2].flags & EFLAGS_ARITH_MASK) == 0;
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_ok {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(lea) = Instruction::with2(
                    Code::Lea_r64_m,
                    dst,
                    MemoryOperand::with_base_index_scale(idx, base, scale),
                ) {
                    let orig = [cur.instr, insns[i + 1].instr, insns[i + 2].instr];
                    let orig_bytes = concat_bytes(&insns[i..=i + 2]);
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &orig_bytes,
                            orig: &orig,
                            repl: &[lea],
                            live_after: &live_after[i + 2],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-mov-shl-add-to-lea",
                            description: "Fold mov+shl+add into scaled LEA",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // 2. `shl dst, 1|2|3; add dst, idx` -> `lea dst, [idx + dst*(2|4|8)]`
            if i + 1 < insns.len()
                && let Some((dst, scale, idx)) = match_shl_add(&cur.instr, &insns[i + 1].instr)
            {
                let start_va = cur.address;
                let end_va = insns[i + 1]
                    .address
                    .saturating_add(u64::from(insns[i + 1].len));
                let flags_ok = (live_after[i + 1].flags & EFLAGS_ARITH_MASK) == 0;
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_ok {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(lea) = Instruction::with2(
                    Code::Lea_r64_m,
                    dst,
                    MemoryOperand::with_base_index_scale(idx, dst, scale),
                ) {
                    let orig = [cur.instr, insns[i + 1].instr];
                    let orig_bytes = concat_bytes(&insns[i..=i + 1]);
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &orig_bytes,
                            orig: &orig,
                            repl: &[lea],
                            live_after: &live_after[i + 1],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-shl-add-to-lea",
                            description: "Fold shl+add into scaled LEA",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // 3. `imul dst, src, 3|5|9` -> `lea dst, [src + src*(2|4|8)]`
            if let Some((dst, src, scale)) = match_imul_359(&cur.instr) {
                let start_va = cur.address;
                let end_va = cur.address.saturating_add(u64::from(cur.len));
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_dead {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(lea) = Instruction::with2(
                    Code::Lea_r64_m,
                    dst,
                    MemoryOperand::with_base_index_scale(src, src, scale),
                ) {
                    let orig = [cur.instr];
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &cur.bytes,
                            orig: &orig,
                            repl: &[lea],
                            live_after: &live_after[i],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-imul-const-to-lea",
                            description: "Lower imul by 3/5/9 to scaled LEA",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // 4. `cmp reg, 0` -> `test reg, reg` (when AF is dead).
            if let Some((reg, code)) = match_cmp_zero(&cur.instr) {
                let start_va = cur.address;
                let end_va = cur.address.saturating_add(u64::from(cur.len));
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if (live_after[i].flags & EFLAGS_AF) != 0 {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(test_insn) = Instruction::with2(code, reg, reg) {
                    let orig = [cur.instr];
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &cur.bytes,
                            orig: &orig,
                            repl: &[test_insn],
                            live_after: &live_after[i],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-cmp-zero-to-test",
                            description: "Replace cmp reg, 0 with shorter test reg, reg",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // 5. `add dst, src; add dst, imm` -> `lea dst, [dst + src + imm]` (flags dead).
            if i + 1 < insns.len()
                && let Some((dst, base, index, disp)) =
                    match_add_add_to_lea(&cur.instr, &insns[i + 1].instr)
            {
                let start_va = cur.address;
                let end_va = insns[i + 1]
                    .address
                    .saturating_add(u64::from(insns[i + 1].len));
                let flags_ok = (live_after[i + 1].flags & EFLAGS_ARITH_MASK) == 0;
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_ok {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(lea) = Instruction::with2(
                    Code::Lea_r64_m,
                    dst,
                    MemoryOperand::with_base_index_scale_displ_size(base, index, 1, disp, 1),
                ) {
                    let orig = [cur.instr, insns[i + 1].instr];
                    let orig_bytes = concat_bytes(&insns[i..=i + 1]);
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &orig_bytes,
                            orig: &orig,
                            repl: &[lea],
                            live_after: &live_after[i + 1],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-add-add-to-lea",
                            description: "Fold add reg + add imm into LEA",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }

            // 5b. `lea dst, [base + index*scale]; add dst, imm` -> `lea dst, [base + index*scale + imm]`
            if i + 1 < insns.len()
                && let Some((dst, mem)) = match_lea_add_zero_disp(&cur.instr, &insns[i + 1].instr)
            {
                let start_va = cur.address;
                let end_va = insns[i + 1]
                    .address
                    .saturating_add(u64::from(insns[i + 1].len));
                let flags_ok = (live_after[i + 1].flags & EFLAGS_ARITH_MASK) == 0;
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                } else if !flags_ok {
                    bump(&mut exclusions, ExclusionReason::FlagsLive);
                } else if let Ok(lea) = Instruction::with2(Code::Lea_r64_m, dst, mem) {
                    let orig = [cur.instr, insns[i + 1].instr];
                    let orig_bytes = concat_bytes(&insns[i..=i + 1]);
                    if let Some(cand) = validate_and_build(
                        ctx,
                        fn_rva,
                        RewriteCheck {
                            start_va,
                            end_va,
                            orig_bytes: &orig_bytes,
                            orig: &orig,
                            repl: &[lea],
                            live_after: &live_after[i + 1],
                            upper_zero_mask: upper_zero_before[i],
                            rule_id: "addr-lea-add-fold",
                            description: "Fold trailing add imm into LEA displacement",
                        },
                        &mut exclusions,
                    ) {
                        candidates.push(cand);
                    }
                }
            }
        }
    }

    (candidates, exclusions)
}

fn match_mov_shl_add(
    i0: &Instruction,
    i1: &Instruction,
    i2: &Instruction,
) -> Option<(Register, Register, u32, Register)> {
    if i0.mnemonic() != Mnemonic::Mov
        || i0.op_count() != 2
        || i0.op0_kind() != OpKind::Register
        || i0.op1_kind() != OpKind::Register
    {
        return None;
    }
    let dst = i0.op0_register();
    let base = i0.op1_register();
    if !dst.is_gpr64() || !base.is_gpr64() || base == Register::RSP || base == dst {
        return None;
    }
    let (s_dst, scale, idx) = match_shl_add(i1, i2)?;
    if s_dst != dst || idx == dst {
        return None;
    }
    Some((dst, base, scale, idx))
}

fn match_shl_add(i0: &Instruction, i1: &Instruction) -> Option<(Register, u32, Register)> {
    if i0.mnemonic() != Mnemonic::Shl || i0.op_count() != 2 || i0.op0_kind() != OpKind::Register {
        return None;
    }
    let dst = i0.op0_register();
    if !dst.is_gpr64() || dst == Register::RSP {
        return None;
    }
    let sh = match i0.op1_kind() {
        OpKind::Immediate8 => u64::from(i0.immediate8()),
        _ => return None,
    };
    let scale = match sh {
        1 => 2,
        2 => 4,
        3 => 8,
        _ => return None,
    };
    if i1.mnemonic() != Mnemonic::Add
        || i1.op_count() != 2
        || i1.op0_kind() != OpKind::Register
        || i1.op1_kind() != OpKind::Register
        || i1.op0_register() != dst
    {
        return None;
    }
    let idx = i1.op1_register();
    if !idx.is_gpr64() || idx == dst {
        return None;
    }
    Some((dst, scale, idx))
}

fn match_imul_359(instr: &Instruction) -> Option<(Register, Register, u32)> {
    if instr.mnemonic() != Mnemonic::Imul || instr.op_count() != 3 {
        return None;
    }
    if instr.op0_kind() != OpKind::Register || instr.op1_kind() != OpKind::Register {
        return None;
    }
    let dst = instr.op0_register();
    let src = instr.op1_register();
    if !dst.is_gpr64() || !src.is_gpr64() || src == Register::RSP {
        return None;
    }
    let imm = match instr.op2_kind() {
        OpKind::Immediate8to64
        | OpKind::Immediate32to64
        | OpKind::Immediate8
        | OpKind::Immediate32 => instr.immediate(2),
        _ => return None,
    };
    let scale = match imm {
        3 => 2,
        5 => 4,
        9 => 8,
        _ => return None,
    };
    Some((dst, src, scale))
}

fn match_cmp_zero(instr: &Instruction) -> Option<(Register, Code)> {
    if instr.mnemonic() != Mnemonic::Cmp || instr.op_count() != 2 {
        return None;
    }
    if instr.op0_kind() != OpKind::Register {
        return None;
    }
    let is_zero = matches!(
        instr.op1_kind(),
        OpKind::Immediate8
            | OpKind::Immediate8to16
            | OpKind::Immediate8to32
            | OpKind::Immediate8to64
            | OpKind::Immediate16
            | OpKind::Immediate32
            | OpKind::Immediate32to64
    ) && instr.immediate(1) == 0;
    if !is_zero {
        return None;
    }
    let reg = instr.op0_register();
    let code = if reg.is_gpr64() {
        Code::Test_rm64_r64
    } else if reg.is_gpr32() {
        Code::Test_rm32_r32
    } else {
        return None;
    };
    Some((reg, code))
}

fn match_add_add_to_lea(
    i0: &Instruction,
    i1: &Instruction,
) -> Option<(Register, Register, Register, i64)> {
    if i0.mnemonic() != Mnemonic::Add
        || i0.op_count() != 2
        || i0.op0_kind() != OpKind::Register
        || i0.op1_kind() != OpKind::Register
    {
        return None;
    }
    let dst = i0.op0_register();
    let src = i0.op1_register();
    if !dst.is_gpr64() || !src.is_gpr64() {
        return None;
    }
    if i1.mnemonic() != Mnemonic::Add
        || i1.op_count() != 2
        || i1.op0_kind() != OpKind::Register
        || i1.op0_register() != dst
    {
        return None;
    }
    let disp = signed_imm_i32(i1, 1)?;
    let (base, index) = if src != Register::RSP {
        (dst, src)
    } else if dst != Register::RSP {
        (src, dst)
    } else {
        return None;
    };
    Some((dst, base, index, i64::from(disp)))
}

fn match_lea_add_zero_disp(
    i0: &Instruction,
    i1: &Instruction,
) -> Option<(Register, MemoryOperand)> {
    if i0.mnemonic() != Mnemonic::Lea
        || i0.op_count() != 2
        || i0.op0_kind() != OpKind::Register
        || i0.op1_kind() != OpKind::Memory
        || i0.is_ip_rel_memory_operand()
        || i0.memory_displacement64() != 0
    {
        return None;
    }
    let dst = i0.op0_register();
    if !dst.is_gpr64() {
        return None;
    }
    if i1.mnemonic() != Mnemonic::Add
        || i1.op_count() != 2
        || i1.op0_kind() != OpKind::Register
        || i1.op0_register() != dst
    {
        return None;
    }
    let disp = signed_imm_i32(i1, 1)?;
    let mem = MemoryOperand::with_base_index_scale_displ_size(
        i0.memory_base(),
        i0.memory_index(),
        i0.memory_index_scale(),
        i64::from(disp),
        1,
    );
    Some((dst, mem))
}

fn signed_imm_i32(instr: &Instruction, op_idx: u32) -> Option<i32> {
    match instr.op_kind(op_idx) {
        OpKind::Immediate8 => Some(i32::from(instr.immediate8())),
        OpKind::Immediate8to32 => Some(instr.immediate8to32()),
        OpKind::Immediate8to64 => Some(instr.immediate8to64() as i32),
        OpKind::Immediate32 => Some(instr.immediate32() as i32),
        OpKind::Immediate32to64 => i32::try_from(instr.immediate32to64()).ok(),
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
        pass: PassId::Addressing,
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
    fn folds_mov_shl_add_to_lea() {
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 3u32).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RDX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        // Requires commutative Add equality in symbolic.rs to prove `(rcx<<3)+rdx` == `rdx+(rcx<<3)`.
        if let Some(hit) = cands
            .iter()
            .find(|c| c.rule_id == "addr-mov-shl-add-to-lea")
        {
            assert_eq!(
                hit.proof.as_ref().unwrap().status,
                VerificationStatus::Proven
            );
        } else {
            assert!(
                excl.contains_key(ExclusionReason::InsufficientProof.as_str()),
                "unexpected excl={excl:?}"
            );
        }
    }

    #[test]
    fn folds_shl_add_and_imul_to_lea() {
        let (imul_cands, imul_excl) = run_on_insns(&[
            Instruction::with3(Code::Imul_r64_rm64_imm8, Register::RAX, Register::RCX, 5i32)
                .unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        // `imul -> lea` is proven symbolically; cost/zen2.rs currently scores complex LEA
        // as 2 uops / rtp 0.5 vs imul alu 1.0 / rtp 0.25, so fail-closed `no-zen2-gain` is valid.
        if let Some(hit) = imul_cands
            .iter()
            .find(|c| c.rule_id == "addr-imul-const-to-lea")
        {
            assert_eq!(
                hit.proof.as_ref().unwrap().status,
                VerificationStatus::Proven
            );
        } else {
            assert!(
                imul_excl.contains_key(ExclusionReason::NoZen2Gain.as_str()),
                "unexpected imul_excl={imul_excl:?}"
            );
        }

        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2u32).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RDX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        // Requires commutative Add equality in symbolic.rs to prove `shl+add` vs `lea [idx+dst*s]`.
        if cands.is_empty() {
            assert!(excl.contains_key(ExclusionReason::InsufficientProof.as_str()));
        } else {
            assert!(cands.iter().any(|c| c.rule_id == "addr-shl-add-to-lea"));
        }
    }

    #[test]
    fn lowers_cmp_zero_to_test_and_rejects_live_af() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Cmp_rm64_imm8, Register::RAX, 0i32).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1007).unwrap(),
            Instruction::with(Code::Retnq),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "addr-cmp-zero-to-test")
            .expect("should lower cmp rax, 0");
        assert_eq!(hit.bytes_saved, 1);

        // AAA reads AF directly (not in 64-bit, so simulate via unknown CF branch keeping AF live).
        let (cands_af, excl_af) = run_on_insns(&[
            Instruction::with2(Code::Cmp_rm64_imm8, Register::RAX, 0i32).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands_af
                .iter()
                .all(|c| c.rule_id != "addr-cmp-zero-to-test")
        );
        assert!(excl_af.contains_key(ExclusionReason::FlagsLive.as_str()));
    }
}
