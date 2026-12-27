//! Reorder 1..=3 independent instructions before `cmp`/`test`/`sub`/`add`/`and` to enable Zen 2 macro-fusion.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Formatter, Instruction, IntelFormatter, Mnemonic, OpKind,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::liveness::{
    transfer_lane_state_forward, transfer_liveness_backward,
};
use crate::optimize::analysis::{
    BlockDag, DepKind, FunctionCfg, FunctionLiveness, MachineInsn, NUM_SIMD, RegState,
    upper_known_zero_in_table,
};
use crate::optimize::cost::compare_sequences;
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

use super::PassContext;

const MAX_INTERVENING: usize = 3;

pub fn run(
    ctx: &PassContext<'_>,
    span: &FunctionSpan,
    cfg: &FunctionCfg,
    liveness: &FunctionLiveness,
    block_insns: &[Vec<MachineInsn>],
    block_dags: &[BlockDag],
) -> (Vec<Candidate>, BTreeMap<String, u64>) {
    let mut candidates = Vec::new();
    let mut exclusions = BTreeMap::new();
    let fn_rva = span.start_va.saturating_sub(ctx.image.image_base);

    for (block_id, insns) in block_insns.iter().enumerate() {
        if insns.len() < 3 || block_id >= cfg.blocks.len() || block_id >= block_dags.len() {
            continue;
        }
        let j = insns.len() - 1;
        let jcc = &insns[j];
        if jcc.flow_control != FlowControl::ConditionalBranch {
            continue;
        }
        // Already adjacent -> already macro-fused.
        if is_macro_fusible_alu(&insns[j - 1].instr) {
            continue;
        }

        let dag = &block_dags[block_id];
        let live_after = compute_live_after_vec(liveness, insns, block_id);
        let upper_zero_before = compute_upper_zero_before_vec(liveness, insns, block_id);

        // Search 1..=3 instructions back for a macro-fusible ALU producer.
        let earliest = j.saturating_sub(MAX_INTERVENING + 1);
        for i in (earliest..j - 1).rev() {
            let alu = &insns[i];
            if !is_macro_fusible_alu(&alu.instr) {
                continue;
            }
            let start_va = alu.address;
            let end_va = jcc.address.saturating_add(u64::from(jcc.len));
            if ctx.targets.has_interior(start_va, end_va) {
                bump(&mut exclusions, ExclusionReason::InteriorTarget);
                continue;
            }

            // Every intervening instruction k in (i+1)..j must be safe to hoist above `alu`.
            let mut safe = true;
            for (k, mid) in insns.iter().enumerate().take(j).skip(i + 1) {
                if mid.may_trap || mid.is_barrier || mid.flow_control != FlowControl::Next {
                    safe = false;
                    break;
                }
                if ((mid.flags_write | mid.flags_undef) & jcc.flags_read) != 0 {
                    safe = false;
                    break;
                }
                if has_blocking_edge(dag, i, k, true) || has_blocking_edge(dag, k, j, false) {
                    safe = false;
                    break;
                }
            }
            if !safe {
                bump(&mut exclusions, ExclusionReason::MemoryAliasUncertainty);
                continue;
            }

            // Build reordered sequence: [i+1..j, i, j] with RIP-relative relocation.
            let mut orig = Vec::with_capacity(j - i + 1);
            let mut orig_bytes = Vec::new();
            for m in &insns[i..=j] {
                orig.push(m.instr);
                orig_bytes.extend_from_slice(&m.bytes);
            }

            let mut reordered_raw = Vec::with_capacity(orig.len());
            for mid in &insns[(i + 1)..j] {
                reordered_raw.push((mid.instr, mid.address));
            }
            reordered_raw.push((insns[i].instr, insns[i].address));
            reordered_raw.push((insns[j].instr, insns[j].address));

            let Some(new_bytes) = relocate_and_encode(&reordered_raw, start_va) else {
                bump(&mut exclusions, ExclusionReason::RelocationProtected);
                continue;
            };
            if new_bytes.len() > orig_bytes.len() {
                bump(&mut exclusions, ExclusionReason::SizeGrowth);
                continue;
            }

            let repl_decoded = decode_slice(&new_bytes, start_va);
            let live_gprs = regstate_live_gprs(&live_after[j]);
            let proof = verify_candidate(
                &orig,
                &repl_decoded,
                ctx.mode,
                "macro-fusion-reorder",
                VerifyLiveness {
                    live_gprs,
                    live_simd_lanes: &live_after[j].simd,
                    live_flags: live_after[j].flags | jcc.flags_read,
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
            if delta.after.macro_fused_pairs <= delta.before.macro_fused_pairs {
                bump(&mut exclusions, ExclusionReason::NoZen2Gain);
                continue;
            }

            let base = ctx.image.image_base;
            candidates.push(Candidate {
                id: ctx.next_id.fetch_add(1, Ordering::Relaxed),
                function_rva: fn_rva,
                start_rva: start_va.saturating_sub(base),
                end_rva: end_va.saturating_sub(base),
                pass: PassId::MacroFusion,
                rule_id: "macro-fusion-reorder".to_owned(),
                description:
                    "Reorder independent instruction(s) before compare to enable Zen 2 macro-fusion"
                        .to_owned(),
                orig_bytes: orig_bytes.clone(),
                new_bytes,
                orig_asm: format_asm(&orig),
                new_asm: format_asm(&repl_decoded),
                bytes_saved: orig_bytes.len() as i32 - delta.after.bytes as i32,
                cost_delta: Some(delta),
                proof: Some(proof),
                excluded: None,
            });
            break;
        }
    }

    (candidates, exclusions)
}

fn is_macro_fusible_alu(insn: &Instruction) -> bool {
    matches!(
        insn.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    ) && insn.op_count() == 2
        && !insn.is_ip_rel_memory_operand()
        && !(insn.op0_kind() == OpKind::Memory
            && insn.memory_displacement64() != 0
            && insn.op1_kind() != OpKind::Register)
}

fn has_blocking_edge(dag: &BlockDag, from: usize, to: usize, block_control: bool) -> bool {
    dag.edges
        .iter()
        .any(|e| e.from == from && e.to == to && (block_control || e.kind != DepKind::Control))
}

fn relocate_and_encode(items: &[(Instruction, u64)], start_va: u64) -> Option<Vec<u8>> {
    let mut relocated = Vec::with_capacity(items.len());
    let mut cursor = start_va;
    for &(instr, old_ip) in items {
        let mov_i = relocate_rip_relative(&instr, old_ip, cursor).ok()?;
        let enc = encode_instructions(&[mov_i], cursor).ok()?;
        cursor = cursor.checked_add(enc.len() as u64)?;
        relocated.push(mov_i);
    }
    encode_instructions(&relocated, start_va).ok()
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
    use iced_x86::{Code, InstructionInfoFactory, Register};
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
    fn reorders_independent_mov_before_cmp_for_macro_fusion() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Cmp_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::R8, Register::R9).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "macro-fusion-reorder")
            .expect("should reorder mov before cmp");
        let delta = hit.cost_delta.as_ref().unwrap();
        assert!(delta.after.macro_fused_pairs > delta.before.macro_fused_pairs);
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn refuses_reorder_when_intervening_clobbers_flags() {
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Cmp_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, 0x1020).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
    }
}
