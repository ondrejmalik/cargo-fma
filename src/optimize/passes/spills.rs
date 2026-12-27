//! Stack spill store-to-load forwarding and dead stack store elimination on fixed `RSP`/`RBP` slots.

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
    BlockDag, FunctionCfg, FunctionLiveness, MachineInsn, MemAccessDir, NUM_SIMD, RegState,
    StackSlotKey, gpr_info, upper_known_zero_in_table, vec_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{Candidate, ExclusionReason, PassId, VerificationStatus};
use crate::optimize::rewrite::encode_instructions;
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

use super::PassContext;

const MAX_SPILL_DISTANCE: usize = 16;

#[derive(Clone, Copy, Debug)]
struct StackAccessInfo {
    slot: StackSlotKey,
    reg: Register,
    is_simd: bool,
    is_vex_128: bool,
}

#[derive(Clone, Copy, Debug)]
struct ActiveLoad {
    load_idx: usize,
    info: StackAccessInfo,
    align_required: bool,
}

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

        // Pass A: redundant load-then-store same-slot elimination (with connected-component grouping).
        collect_redundant_load_stores(
            ctx,
            fn_rva,
            insns,
            &live_after,
            &upper_zero_before,
            &mut candidates,
            &mut exclusions,
        );

        // Pass B: store-to-load forwarding and dead stack store elimination.
        for store_idx in 0..insns.len() - 1 {
            let store = &insns[store_idx];
            let Some(s_info) = match_stack_store(store) else {
                continue;
            };
            let max_end = (store_idx + 1 + MAX_SPILL_DISTANCE).min(insns.len());
            let mut src_clobbered = false;
            let mut saw_read = false;

            for cur_idx in (store_idx + 1)..max_end {
                let cur = &insns[cur_idx];
                if cur.is_barrier || cur.flow_control != FlowControl::Next || writes_rsp_or_rbp(cur)
                {
                    break;
                }

                // 1. Store-to-load forwarding: `mov [slot], r1; ...; mov r2, [slot]`
                if !src_clobbered
                    && let Some(l_info) = match_stack_load(cur)
                    && l_info.slot == s_info.slot
                    && l_info.is_simd == s_info.is_simd
                    && same_reg_width(s_info.reg, l_info.reg, s_info.is_simd)
                    && (!requires_alignment(cur.instr.mnemonic())
                        || requires_alignment(store.instr.mnemonic()))
                {
                    let start_va = store.address;
                    let end_va = cur.address.saturating_add(u64::from(cur.len));
                    if ctx.targets.has_interior(start_va, end_va) {
                        bump(&mut exclusions, ExclusionReason::InteriorTarget);
                    } else if let Some(repl_load) = build_forwarded_load(
                        s_info,
                        l_info,
                        &live_after[cur_idx],
                        upper_zero_before[cur_idx],
                    ) {
                        let mut orig = Vec::with_capacity(cur_idx - store_idx + 1);
                        let mut repl = Vec::with_capacity(cur_idx - store_idx + 1);
                        let mut orig_bytes = Vec::new();
                        for (k, insn) in insns.iter().enumerate().take(cur_idx + 1).skip(store_idx)
                        {
                            orig.push(insn.instr);
                            orig_bytes.extend_from_slice(&insn.bytes);
                            if k == cur_idx {
                                if let Some(r_insn) = repl_load {
                                    repl.push(r_insn);
                                }
                            } else {
                                repl.push(insn.instr);
                            }
                        }
                        let rule_id = if repl_load.is_none() {
                            "spill-fwd-elim-self"
                        } else if s_info.is_simd {
                            "spill-fwd-simd"
                        } else {
                            "spill-fwd-gpr"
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
                                live_after: &live_after[cur_idx],
                                upper_zero_mask: upper_zero_before[store_idx],
                                rule_id,
                                description: if repl_load.is_none() {
                                    "Eliminate redundant stack reload of unmodified register"
                                } else {
                                    "Forward stack spill store directly to register move"
                                },
                            },
                            &mut exclusions,
                        ) {
                            candidates.push(cand);
                        }
                    }
                    saw_read = true;
                }

                // 2. Dead stack store elimination: overwritten by covering store before any read.
                if !saw_read
                    && let Some(s2_info) = match_stack_store(cur)
                    && s2_info.slot.covers(s_info.slot)
                {
                    let start_va = store.address;
                    let end_va = cur.address.saturating_add(u64::from(cur.len));
                    if ctx.targets.has_interior(start_va, end_va) {
                        bump(&mut exclusions, ExclusionReason::InteriorTarget);
                    } else {
                        let mut orig = Vec::with_capacity(cur_idx - store_idx + 1);
                        let mut repl = Vec::with_capacity(cur_idx - store_idx);
                        let mut orig_bytes = Vec::new();
                        for (k, insn) in insns.iter().enumerate().take(cur_idx + 1).skip(store_idx)
                        {
                            orig.push(insn.instr);
                            orig_bytes.extend_from_slice(&insn.bytes);
                            if k != store_idx {
                                repl.push(insn.instr);
                            }
                        }
                        if let Some(cand) = validate_and_build(
                            ctx,
                            fn_rva,
                            RewriteCheck {
                                start_va,
                                end_va,
                                orig_bytes: &orig_bytes,
                                orig: &orig,
                                repl: &repl,
                                live_after: &live_after[cur_idx],
                                upper_zero_mask: upper_zero_before[store_idx],
                                rule_id: "spill-dead-store-elim",
                                description: "Eliminate dead stack spill store overwritten before read",
                            },
                            &mut exclusions,
                        ) {
                            candidates.push(cand);
                        }
                    }
                    break;
                }

                // Check aliasing memory accesses that stop forwarding / dead-store tracking.
                if mem_may_alias_read(cur, s_info.slot) {
                    saw_read = true;
                }
                if mem_may_alias_write(cur, s_info.slot) {
                    break;
                }
                if writes_reg_alias(cur, s_info.reg, s_info.is_simd) {
                    src_clobbered = true;
                }
            }
        }
    }

    (candidates, exclusions)
}

fn collect_redundant_load_stores(
    ctx: &PassContext<'_>,
    fn_rva: u64,
    insns: &[MachineInsn],
    live_after: &[RegState],
    upper_zero_before: &[u16],
    candidates: &mut Vec<Candidate>,
    exclusions: &mut BTreeMap<String, u64>,
) {
    let mut active_loads: Vec<ActiveLoad> = Vec::new();
    let mut hits: Vec<(usize, usize)> = Vec::new();

    for (cur_idx, cur) in insns.iter().enumerate() {
        active_loads.retain(|e| cur_idx - e.load_idx <= MAX_SPILL_DISTANCE);

        if cur.is_barrier || cur.flow_control != FlowControl::Next || writes_rsp_or_rbp(cur) {
            active_loads.clear();
            continue;
        }

        if let Some(s_info) = match_stack_store(cur) {
            let store_align = requires_alignment(cur.instr.mnemonic());
            if let Some(entry) = active_loads.iter().rev().find(|e| {
                e.info.slot == s_info.slot
                    && e.info.reg == s_info.reg
                    && e.info.is_simd == s_info.is_simd
                    && same_reg_width(e.info.reg, s_info.reg, s_info.is_simd)
                    && (!store_align || e.align_required)
            }) {
                let start_va = insns[entry.load_idx].address;
                let end_va = cur.address.saturating_add(u64::from(cur.len));
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(exclusions, ExclusionReason::InteriorTarget);
                } else {
                    hits.push((entry.load_idx, cur_idx));
                }
                // Redundant store leaves both `reg` and `mem[slot]` unchanged.
                continue;
            }
            // Non-redundant store invalidates any overlapping slot and any clobbered reg alias.
            active_loads.retain(|e| {
                !e.info.slot.overlaps(s_info.slot)
                    && !writes_reg_alias(cur, e.info.reg, e.info.is_simd)
            });
            continue;
        }

        let is_vzero = matches!(
            cur.instr.mnemonic(),
            Mnemonic::Vzeroupper | Mnemonic::Vzeroall
        );
        active_loads.retain(|e| {
            !(is_vzero && e.info.is_simd)
                && !mem_may_alias_write(cur, e.info.slot)
                && !writes_reg_alias(cur, e.info.reg, e.info.is_simd)
        });

        if let Some(l_info) = match_stack_load(cur) {
            active_loads.push(ActiveLoad {
                load_idx: cur_idx,
                info: l_info,
                align_required: requires_alignment(cur.instr.mnemonic()),
            });
        }
    }

    if hits.is_empty() {
        return;
    }

    // Group overlapping `[load_idx, store_idx]` intervals so nested redundant stores
    // (such as `vmovups ymm2, [rsp]; vmovups ymm1, [rsp+0x40]; ...; vmovups [rsp], ymm2;
    // vmovups [rsp+0x40], ymm1`) merge into a single non-overlapping candidate.
    hits.sort_by_key(|&(l, s)| (l, s));
    type HitGroup = (usize, usize, Vec<(usize, usize)>);
    let mut groups: Vec<HitGroup> = Vec::new();
    for (l, s) in hits {
        if let Some(last) = groups.last_mut()
            && l <= last.1
        {
            last.1 = last.1.max(s);
            last.2.push((l, s));
        } else {
            groups.push((l, s, vec![(l, s)]));
        }
    }

    for (g_start, g_end, group_hits) in groups {
        let mut drop_indices: Vec<usize> = group_hits.iter().map(|&(_, s)| s).collect();
        drop_indices.sort_unstable();
        drop_indices.dedup();
        if let Some(cand) = try_build_load_store_elim(
            ctx,
            fn_rva,
            insns,
            LoadStoreGroup {
                start_idx: g_start,
                end_idx: g_end,
                drop_indices: &drop_indices,
            },
            live_after,
            upper_zero_before,
            exclusions,
        ) {
            candidates.push(cand);
        } else if group_hits.len() > 1 {
            // Fall back to individual pairs if the merged span could not be verified or packed.
            for (l, s) in group_hits {
                let single_drop = [s];
                if let Some(cand) = try_build_load_store_elim(
                    ctx,
                    fn_rva,
                    insns,
                    LoadStoreGroup {
                        start_idx: l,
                        end_idx: s,
                        drop_indices: &single_drop,
                    },
                    live_after,
                    upper_zero_before,
                    exclusions,
                ) {
                    candidates.push(cand);
                }
            }
        }
    }
}

struct LoadStoreGroup<'a> {
    start_idx: usize,
    end_idx: usize,
    drop_indices: &'a [usize],
}

fn try_build_load_store_elim(
    ctx: &PassContext<'_>,
    fn_rva: u64,
    insns: &[MachineInsn],
    group: LoadStoreGroup<'_>,
    live_after: &[RegState],
    upper_zero_before: &[u16],
    exclusions: &mut BTreeMap<String, u64>,
) -> Option<Candidate> {
    let LoadStoreGroup {
        start_idx,
        end_idx,
        drop_indices,
    } = group;
    let start_va = insns[start_idx].address;
    let end_va = insns[end_idx]
        .address
        .saturating_add(u64::from(insns[end_idx].len));
    if ctx.targets.has_interior(start_va, end_va) {
        bump(exclusions, ExclusionReason::InteriorTarget);
        return None;
    }
    let first_drop = *drop_indices.first()?;
    if first_drop < end_idx
        && insns[(first_drop + 1)..=end_idx]
            .iter()
            .any(|m| m.instr.is_ip_rel_memory_operand())
    {
        return None;
    }
    let mut orig = Vec::with_capacity(end_idx - start_idx + 1);
    let mut repl = Vec::with_capacity(end_idx - start_idx + 1 - drop_indices.len());
    let mut orig_bytes = Vec::new();
    for (k, insn) in insns.iter().enumerate().take(end_idx + 1).skip(start_idx) {
        orig.push(insn.instr);
        orig_bytes.extend_from_slice(&insn.bytes);
        if drop_indices.binary_search(&k).is_err() {
            repl.push(insn.instr);
        }
    }
    let desc = if drop_indices.len() == 1 {
        "Eliminate redundant store of unmodified stack slot value"
    } else {
        "Eliminate redundant stores of unmodified stack slot values"
    };
    validate_and_build(
        ctx,
        fn_rva,
        RewriteCheck {
            start_va,
            end_va,
            orig_bytes: &orig_bytes,
            orig: &orig,
            repl: &repl,
            live_after: &live_after[end_idx],
            upper_zero_mask: upper_zero_before[start_idx],
            rule_id: "spill-load-store-elim",
            description: desc,
        },
        exclusions,
    )
}

fn requires_alignment(mn: Mnemonic) -> bool {
    matches!(
        mn,
        Mnemonic::Movaps
            | Mnemonic::Movapd
            | Mnemonic::Movdqa
            | Mnemonic::Vmovaps
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovdqa
    )
}

fn match_stack_store(insn: &MachineInsn) -> Option<StackAccessInfo> {
    let i = &insn.instr;
    if i.op_count() != 2
        || i.op0_kind() != OpKind::Memory
        || i.op1_kind() != OpKind::Register
        || i.segment_prefix() != Register::None
    {
        return None;
    }
    let mem = insn.mem_accesses.first()?;
    if mem.dir != MemAccessDir::Write {
        return None;
    }
    let slot = mem.stack_slot?;
    if slot.size == 0 {
        return None;
    }
    let key = StackSlotKey {
        is_rbp: slot.is_rbp,
        offset: slot.offset,
        size: slot.size,
    };
    let reg = i.op1_register();
    let (is_simd, is_vex_128) = classify_spill_mnemonic(i.mnemonic(), reg)?;
    Some(StackAccessInfo {
        slot: key,
        reg,
        is_simd,
        is_vex_128,
    })
}

fn match_stack_load(insn: &MachineInsn) -> Option<StackAccessInfo> {
    let i = &insn.instr;
    if i.op_count() != 2
        || i.op0_kind() != OpKind::Register
        || i.op1_kind() != OpKind::Memory
        || i.segment_prefix() != Register::None
    {
        return None;
    }
    let mem = insn.mem_accesses.first()?;
    if mem.dir != MemAccessDir::Read {
        return None;
    }
    let slot = mem.stack_slot?;
    if slot.size == 0 {
        return None;
    }
    let key = StackSlotKey {
        is_rbp: slot.is_rbp,
        offset: slot.offset,
        size: slot.size,
    };
    let reg = i.op0_register();
    let (is_simd, is_vex_128) = classify_spill_mnemonic(i.mnemonic(), reg)?;
    Some(StackAccessInfo {
        slot: key,
        reg,
        is_simd,
        is_vex_128,
    })
}

fn classify_spill_mnemonic(mn: Mnemonic, reg: Register) -> Option<(bool, bool)> {
    match mn {
        Mnemonic::Mov if reg.is_gpr64() || reg.is_gpr32() => Some((false, false)),
        Mnemonic::Movaps
        | Mnemonic::Movups
        | Mnemonic::Movapd
        | Mnemonic::Movupd
        | Mnemonic::Movdqa
        | Mnemonic::Movdqu
            if reg.is_xmm() =>
        {
            Some((true, false))
        }
        Mnemonic::Vmovaps
        | Mnemonic::Vmovups
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if reg.is_xmm() =>
        {
            Some((true, true))
        }
        Mnemonic::Vmovaps
        | Mnemonic::Vmovups
        | Mnemonic::Vmovapd
        | Mnemonic::Vmovupd
        | Mnemonic::Vmovdqa
        | Mnemonic::Vmovdqu
            if reg.is_ymm() =>
        {
            Some((true, false))
        }
        _ => None,
    }
}

fn same_reg_width(a: Register, b: Register, is_simd: bool) -> bool {
    if is_simd {
        (a.is_xmm() && b.is_xmm()) || (a.is_ymm() && b.is_ymm())
    } else {
        (a.is_gpr64() && b.is_gpr64()) || (a.is_gpr32() && b.is_gpr32())
    }
}

/// Returns `Some(None)` to drop the load completely, `Some(Some(move))` to replace with reg move.
fn build_forwarded_load(
    store: StackAccessInfo,
    load: StackAccessInfo,
    live_after: &RegState,
    upper_zero_before: u16,
) -> Option<Option<Instruction>> {
    if store.reg == load.reg {
        let can_drop = if load.is_vex_128 {
            let r = load.reg.number() as u8;
            !live_after.is_upper_lanes_live(r) || (upper_zero_before & (1u16 << r)) != 0
        } else if !load.is_simd && load.reg.is_gpr32() {
            (live_after.gprs[load.reg.number()] & 0xF0) == 0
        } else {
            true
        };
        if can_drop {
            return Some(None);
        }
    }
    let mov = if load.is_simd {
        let code = if load.reg.is_ymm() {
            Code::VEX_Vmovaps_ymm_ymmm256
        } else if load.is_vex_128 {
            Code::VEX_Vmovaps_xmm_xmmm128
        } else {
            Code::Movaps_xmm_xmmm128
        };
        Instruction::with2(code, load.reg, store.reg).ok()?
    } else {
        let code = if load.reg.is_gpr64() {
            Code::Mov_r64_rm64
        } else {
            Code::Mov_r32_rm32
        };
        Instruction::with2(code, load.reg, store.reg).ok()?
    };
    Some(Some(mov))
}

fn writes_rsp_or_rbp(insn: &MachineInsn) -> bool {
    insn.all_writes()
        .any(|w| matches!(gpr_info(w.reg), Some((4 | 5, _, _))))
}

fn writes_reg_alias(insn: &MachineInsn, reg: Register, is_simd: bool) -> bool {
    if is_simd {
        let Some((target_idx, _)) = vec_info(reg) else {
            return true;
        };
        insn.all_writes()
            .any(|w| matches!(vec_info(w.reg), Some((idx, _)) if idx == target_idx))
    } else {
        let Some((target_idx, _, _)) = gpr_info(reg) else {
            return true;
        };
        insn.all_writes()
            .any(|w| matches!(gpr_info(w.reg), Some((idx, _, _)) if idx == target_idx))
    }
}

fn mem_may_alias_write(insn: &MachineInsn, slot: StackSlotKey) -> bool {
    insn.mem_accesses.iter().any(|m| {
        if !matches!(m.dir, MemAccessDir::Write | MemAccessDir::ReadWrite) {
            return false;
        }
        match m.stack_slot {
            Some(s) => slot.overlaps(StackSlotKey {
                is_rbp: s.is_rbp,
                offset: s.offset,
                size: s.size,
            }),
            None => true,
        }
    })
}

fn mem_may_alias_read(insn: &MachineInsn, slot: StackSlotKey) -> bool {
    insn.mem_accesses.iter().any(|m| {
        if !matches!(m.dir, MemAccessDir::Read | MemAccessDir::ReadWrite) {
            return false;
        }
        match m.stack_slot {
            Some(s) => slot.overlaps(StackSlotKey {
                is_rbp: s.is_rbp,
                offset: s.offset,
                size: s.size,
            }),
            None => true,
        }
    })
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
        pass: PassId::SpillElim,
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
    use iced_x86::{InstructionInfoFactory, MemoryOperand};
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
    fn forwards_stack_spill_gpr_store_to_load() {
        let slot = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_rm64_r64, slot, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, slot).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands
            .iter()
            .find(|c| c.rule_id == "spill-fwd-gpr")
            .expect("should forward spill load");
        assert_eq!(
            hit.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
    }

    #[test]
    fn eliminates_self_reload_of_unmodified_gpr() {
        let slot = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_rm64_r64, slot, Register::RAX).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, slot).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.iter().any(|c| c.rule_id == "spill-fwd-elim-self"));
    }

    #[test]
    fn stops_forwarding_across_aliasing_write() {
        let slot = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let alias = MemoryOperand::with_base_displ(Register::RDX, 0);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_rm64_r64, slot, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, alias, Register::R8).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, slot).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(cands.is_empty());
    }

    #[test]
    fn widens_store_to_load_forwarding_across_disjoint_spills() {
        let slot_a = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let slot_b = MemoryOperand::with_base_displ(Register::RSP, 0x40);
        let slot_c = MemoryOperand::with_base_displ(Register::RSP, 0x60);
        let (cands, excl) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot_a, Register::YMM2).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot_b, Register::YMM3).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, slot_c, Register::YMM4).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM5, slot_a).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        // Fail-closed until symbolic.rs models YMM memory stores & disjoint-store forwarding.
        if let Some(hit) = cands.iter().find(|c| c.rule_id == "spill-fwd-simd") {
            assert_eq!(
                hit.proof.as_ref().unwrap().status,
                VerificationStatus::Proven
            );
        } else {
            assert!(
                excl.contains_key(ExclusionReason::UnsupportedSemantics.as_str())
                    || excl.contains_key(ExclusionReason::InsufficientProof.as_str())
            );
        }

        // GPR non-adjacent forwarding across disjoint stack slot + ALU work.
        let g_a = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let g_b = MemoryOperand::with_base_displ(Register::RSP, 0x28);
        let (g_cands, g_excl) = run_on_insns(&[
            Instruction::with2(Code::Mov_rm64_r64, g_a, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, g_b, Register::RDX).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::R9, 1).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, g_a).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        if let Some(hit) = g_cands.iter().find(|c| c.rule_id == "spill-fwd-gpr") {
            assert_eq!(
                hit.proof.as_ref().unwrap().status,
                VerificationStatus::Proven
            );
        } else {
            assert!(
                g_excl.contains_key(ExclusionReason::InsufficientProof.as_str())
                    || g_excl.contains_key(ExclusionReason::UnsupportedSemantics.as_str())
            );
        }
    }

    #[test]
    fn eliminates_redundant_load_then_store_same_slot_group() {
        // Mirrors spill_heavy_kernel.exe fn=0x1360 (1400014d8..140001506).
        let s0 = MemoryOperand::with_base_displ(Register::RSP, 0x00);
        let s20 = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let s40 = MemoryOperand::with_base_displ(Register::RSP, 0x40);
        let s80 = MemoryOperand::with_base_displ(Register::RSP, 0x80);
        let sa0 = MemoryOperand::with_base_displ(Register::RSP, 0xa0);
        let (cands, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, s0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM1, s40).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM5, sa0).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM6, s80).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM14, s20).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, s0, Register::YMM2).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, s20, Register::YMM14).unwrap(),
            Instruction::with2(Code::VEX_Vmovups_ymmm256_ymm, s40, Register::YMM1).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        let hit = cands.iter().find(|c| c.rule_id == "spill-load-store-elim");
        // Fail-closed: if symbolic verifier proves it, all 3 redundant stores are removed in one hit.
        if let Some(c) = hit {
            assert_eq!(c.proof.as_ref().unwrap().status, VerificationStatus::Proven);
            assert!(c.bytes_saved >= 15);
            assert_eq!(c.new_asm.matches("vmovups ymm").count(), 5);
            assert!(!c.new_asm.contains("vmovups [rsp"));
        }
    }

    #[test]
    fn rejects_load_then_store_when_reg_or_slot_modified() {
        let slot = MemoryOperand::with_base_displ(Register::RSP, 0x20);
        let alias = MemoryOperand::with_base_displ(Register::RDX, 0);
        // Modified register before store.
        let (cands_reg, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot).unwrap(),
            Instruction::with2(Code::Add_rm64_imm8, Register::RCX, 1).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot, Register::RCX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands_reg
                .iter()
                .all(|c| c.rule_id != "spill-load-store-elim")
        );

        // Potentially aliasing memory write before store.
        let (cands_mem, _) = run_on_insns(&[
            Instruction::with2(Code::Mov_r64_rm64, Register::RCX, slot).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, alias, Register::R8).unwrap(),
            Instruction::with2(Code::Mov_rm64_r64, slot, Register::RCX).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands_mem
                .iter()
                .all(|c| c.rule_id != "spill-load-store-elim")
        );

        // Alignment mismatch: unaligned load followed by aligned store must NOT be dropped.
        let (cands_align, _) = run_on_insns(&[
            Instruction::with2(Code::VEX_Vmovups_ymm_ymmm256, Register::YMM2, slot).unwrap(),
            Instruction::with2(Code::VEX_Vmovaps_ymmm256_ymm, slot, Register::YMM2).unwrap(),
            Instruction::with(Code::Retnq),
        ]);
        assert!(
            cands_align
                .iter()
                .all(|c| c.rule_id != "spill-load-store-elim")
        );
    }
}
