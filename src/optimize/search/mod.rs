//! Bounded deterministic local superoptimizer for 2..=4 instruction windows.
//!
//! Uses a fixed deterministic seed and strict per-function/global step budget
//! to compose small exact rewrite rules inside one window (catching multi-rule
//! synergies such as `mov+shl+add` + `mov 0 -> xor`, `movaps+mulps` +
//! `.rdata` zero idiom, or `cmp 0 -> test` + macro-fusion adjacency).
//! Prunes with `cost::is_pareto_better` and emits a candidate ONLY when
//! `verify_candidate` returns `VerificationStatus::Proven` and encoded size
//! does not grow.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::time::Instant;

use iced_x86::{
    Code, EncodingKind, FlowControl, Formatter, Instruction, InstructionInfoFactory,
    IntelFormatter, MemoryOperand, Mnemonic, OpKind, Register,
};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, EFLAGS_AF, EFLAGS_ARITH_MASK, EFLAGS_CF, EFLAGS_OF, EFLAGS_PF, EFLAGS_SF, EFLAGS_ZF,
    FunctionCfg, FunctionLiveness, MachineInsn, gpr_info, is_rdata_all_zero,
};
use crate::optimize::cost::{estimate_sequence, is_pareto_better};
use crate::optimize::model::{
    Candidate, ExclusionReason, PassId, VerificationStatus, Zen2Cost, Zen2CostDelta,
};
use crate::optimize::passes::PassContext;
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

/// Fixed seed for deterministic tie-breaking and search ordering.
const SEARCH_SEED: u64 = 0x50FE_0B71_2026_0001;
const MIN_WINDOW: usize = 2;
const MAX_WINDOW: usize = 4;
const MAX_DEPTH: usize = 2;
const BEAM_WIDTH: usize = 8;
const DEFAULT_EVAL_BUDGET: usize = 384;

#[derive(Clone, Debug)]
struct SearchNode {
    insns: Vec<Instruction>,
    rules: Vec<&'static str>,
}

struct BestCandidate {
    node: SearchNode,
    repl_insns: Vec<Instruction>,
    new_bytes: Vec<u8>,
    delta: Zen2CostDelta,
    proof: crate::optimize::model::ProofEvidence,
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
    let function_rva = span.start_va.saturating_sub(ctx.image.image_base);
    let started = Instant::now();
    let total_fn_insns: usize = block_insns.iter().map(Vec::len).sum();
    let is_giant_fn = total_fn_insns > 5_000;
    let high_budget = ctx.budget_ms.is_some_and(|ms| ms >= 2_000);
    let eval_budget = match ctx.budget_ms {
        Some(0) => return (candidates, exclusions),
        Some(ms) => {
            let base = (ms.saturating_mul(8) as usize).clamp(64, 1024);
            if is_giant_fn && !high_budget {
                base.min(64)
            } else {
                base
            }
        }
        None => {
            if is_giant_fn {
                64
            } else {
                DEFAULT_EVAL_BUDGET
            }
        }
    };
    let mut evals_used = 0usize;

    let mut flat_insns_opt: Option<Vec<MachineInsn>> = None;
    let mut factory = InstructionInfoFactory::new();

    for (block_id, block) in cfg.blocks.iter().enumerate() {
        let Some(insns) = block_insns.get(block_id) else {
            continue;
        };
        if block.has_interior_target || insns.len() < MIN_WINDOW {
            continue;
        }
        let n = insns.len();

        for win_len in (MIN_WINDOW..=MAX_WINDOW).rev() {
            if n < win_len {
                continue;
            }
            for start in 0..=(n - win_len) {
                if evals_used >= eval_budget {
                    return (candidates, exclusions);
                }
                if let Some(ms) = ctx.budget_ms
                    && started.elapsed().as_millis() as u64 >= ms
                {
                    return (candidates, exclusions);
                }

                let end = start + win_len;
                let window = &insns[start..end];
                // Only allow non-`Next` flow control as the very last instruction (`jcc`).
                if window[..win_len - 1]
                    .iter()
                    .any(|i| i.flow_control != FlowControl::Next)
                {
                    continue;
                }
                if window[win_len - 1].flow_control != FlowControl::Next
                    && window[win_len - 1].flow_control != FlowControl::ConditionalBranch
                {
                    continue;
                }
                if window.iter().any(|i| i.is_barrier) {
                    continue;
                }
                // Fast zero-allocation pre-filter before liveness/cost/target lookups.
                let has_jcc = window[win_len - 1].flow_control == FlowControl::ConditionalBranch;
                if !window_has_any_rule_trigger(window, ctx, has_jcc) {
                    continue;
                }

                let start_va = window[0].address;
                let end_va = window[win_len - 1]
                    .address
                    .saturating_add(window[win_len - 1].len as u64);
                if ctx.targets.has_interior(start_va, end_va) {
                    bump(&mut exclusions, ExclusionReason::InteriorTarget);
                    continue;
                }

                evals_used += 1;

                let orig_insns: Vec<Instruction> = window.iter().map(|i| i.instr).collect();
                let orig_bytes: Vec<u8> = window
                    .iter()
                    .flat_map(|i| i.bytes.iter().copied())
                    .collect();

                let flat_insns = flat_insns_opt.get_or_insert_with(|| {
                    block_insns.iter().flat_map(|b| b.iter().cloned()).collect()
                });
                let global_start = block.insn_range.start + start;
                let global_end = block.insn_range.start + end - 1;
                let live_after = liveness.live_after_insn(cfg, flat_insns, block_id, global_end);
                let live_gprs = gpr_live_mask(&live_after.gprs);
                let upper_zero =
                    liveness.upper_known_zero_before_insn(cfg, flat_insns, block_id, global_start);

                // Soundness guard: only pass `rdata_zero_verified = true` when EVERY
                // RIP-relative memory load in the original window is proven all-zero in `.rdata`.
                let mut rip_count = 0usize;
                let mut all_rip_zero = true;
                for i in window {
                    if i.instr.is_ip_rel_memory_operand() {
                        rip_count += 1;
                        let sz = i.instr.memory_size().size();
                        if sz == 0
                            || is_rdata_all_zero(ctx.image, i.instr.ip_rel_memory_address(), sz)
                                != Some(true)
                        {
                            all_rip_zero = false;
                            break;
                        }
                    }
                }
                all_rip_zero = rip_count > 0 && all_rip_zero;

                let mut beam = vec![SearchNode {
                    insns: orig_insns.clone(),
                    rules: Vec::new(),
                }];
                let mut seen: BTreeSet<Vec<u8>> = BTreeSet::new();
                seen.insert(orig_bytes.clone());

                let mut best: Option<BestCandidate> = None;
                let orig_cost = estimate_sequence(&orig_insns);

                for depth in 0..MAX_DEPTH {
                    let keep_next = depth + 1 < MAX_DEPTH;
                    let mut next_layer: Vec<(SearchNode, ScoreKey)> = Vec::new();
                    for node in &beam {
                        let env = RewriteEnv {
                            ctx,
                            live_simd_lanes: &live_after.simd,
                            live_flags: live_after.flags,
                            upper_zero,
                            all_rip_zero,
                            has_jcc,
                        };
                        let rewrites = generate_one_step_rewrites(&node.insns, &env, &mut factory);
                        for (rule_name, cand_insns) in rewrites {
                            let Ok(reloc) = relocate_sequence(&cand_insns, start_va) else {
                                continue;
                            };
                            let Ok(new_bytes) = encode_instructions(&reloc, start_va) else {
                                continue;
                            };
                            if new_bytes.len() > orig_bytes.len() {
                                continue;
                            }
                            if !seen.insert(new_bytes.clone()) {
                                continue;
                            }
                            let mut rules = node.rules.clone();
                            rules.push(rule_name);
                            let next_node = SearchNode {
                                insns: reloc.clone(),
                                rules,
                            };

                            let after_cost = estimate_sequence(&reloc);
                            let cand_score = score_cost(&orig_cost, &after_cost);
                            let improved = is_superopt_better(&orig_cost, &after_cost);
                            if improved {
                                let rule_id = format!("superopt({})", next_node.rules.join("+"));
                                let proof = verify_candidate(
                                    &orig_insns,
                                    &reloc,
                                    ctx.mode,
                                    &rule_id,
                                    VerifyLiveness {
                                        live_gprs,
                                        live_simd_lanes: &live_after.simd,
                                        live_flags: live_after.flags,
                                        orig_upper_known_zero: upper_zero,
                                    },
                                    all_rip_zero,
                                );
                                if proof.status == VerificationStatus::Proven {
                                    let is_better = match &best {
                                        None => true,
                                        Some(prev) => cand_score
                                            .cmp(&score_cost(&orig_cost, &prev.delta.after))
                                            .then_with(|| {
                                                next_node.rules.len().cmp(&prev.node.rules.len())
                                            })
                                            .is_gt(),
                                    };
                                    if is_better {
                                        let delta = Zen2CostDelta {
                                            before: orig_cost.clone(),
                                            after: after_cost,
                                        };
                                        best = Some(BestCandidate {
                                            node: next_node.clone(),
                                            repl_insns: reloc,
                                            new_bytes,
                                            delta,
                                            proof,
                                        });
                                    }
                                } else if proof.status == VerificationStatus::Counterexample {
                                    bump(&mut exclusions, ExclusionReason::InsufficientProof);
                                }
                            }
                            if keep_next {
                                next_layer.push((next_node, cand_score));
                            }
                        }
                    }

                    if !keep_next || next_layer.is_empty() {
                        break;
                    }
                    // Keep top BEAM_WIDTH candidates deterministically ranked by precomputed Zen 2 score.
                    next_layer.sort_by(|(a, sa), (b, sb)| {
                        sb.cmp(sa)
                            .then_with(|| b.rules.len().cmp(&a.rules.len()))
                            .then_with(|| {
                                deterministic_hash(&a.rules).cmp(&deterministic_hash(&b.rules))
                            })
                    });
                    next_layer.truncate(BEAM_WIDTH);
                    beam = next_layer.into_iter().map(|(n, _)| n).collect();
                }

                if let Some(BestCandidate {
                    node,
                    repl_insns,
                    new_bytes,
                    delta,
                    proof,
                }) = best
                {
                    let rule_id = format!("superopt({})", node.rules.join("+"));
                    let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
                    let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);
                    candidates.push(Candidate {
                        id,
                        function_rva,
                        start_rva: start_va.saturating_sub(ctx.image.image_base),
                        end_rva: end_va.saturating_sub(ctx.image.image_base),
                        pass: PassId::Superopt,
                        rule_id: rule_id.clone(),
                        description: format!(
                            "Superopt window ({win_len} insns, depth {}): {rule_id}",
                            node.rules.len()
                        ),
                        orig_bytes,
                        new_bytes,
                        orig_asm: format_asm(&orig_insns),
                        new_asm: format_asm(&repl_insns),
                        bytes_saved,
                        cost_delta: Some(delta),
                        proof: Some(proof),
                        excluded: None,
                    });
                }
            }
        }
    }

    (candidates, exclusions)
}

fn is_superopt_better(before: &Zen2Cost, after: &Zen2Cost) -> bool {
    if is_pareto_better(before, after) {
        return true;
    }
    after.macro_fused_pairs > before.macro_fused_pairs
        && after.sse_avx_transitions <= before.sse_avx_transitions
        && after.microcoded_ops <= before.microcoded_ops
        && after.critical_path_cycles <= before.critical_path_cycles + 1e-6
        && after.rthroughput <= before.rthroughput + 1e-6
        && after.bytes <= before.bytes
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
struct ScoreKey(i64, i64, i64, i64, i64, i64, i64, i64);

struct RewriteEnv<'a> {
    ctx: &'a PassContext<'a>,
    live_simd_lanes: &'a [u8; 16],
    live_flags: u32,
    upper_zero: u16,
    all_rip_zero: bool,
    has_jcc: bool,
}

fn window_has_any_rule_trigger(
    window: &[MachineInsn],
    ctx: &PassContext<'_>,
    has_jcc: bool,
) -> bool {
    let n = window.len();
    for i in 0..n {
        let cur = &window[i].instr;
        match cur.mnemonic() {
            Mnemonic::Mov if cur.op_count() == 2 && cur.op0_kind() == OpKind::Register => {
                if is_zero_imm(cur, 1) {
                    return true;
                }
                if cur.op1_kind() == OpKind::Register
                    && cur.op0_register() == cur.op1_register()
                    && cur.op0_register().is_gpr64()
                {
                    return true;
                }
                if i + 2 < n
                    && window[i + 1].instr.mnemonic() == Mnemonic::Shl
                    && window[i + 2].instr.mnemonic() == Mnemonic::Add
                {
                    return true;
                }
            }
            Mnemonic::Cmp if cur.op_count() == 2 && is_zero_imm(cur, 1) => return true,
            Mnemonic::Imul
                if cur.op_count() == 3 && matches!(imm_value(cur, 2), Some(3 | 5 | 9)) =>
            {
                return true;
            }
            Mnemonic::Vzeroupper => return true,
            Mnemonic::Vmovaps
            | Mnemonic::Vmovups
            | Mnemonic::Vmovapd
            | Mnemonic::Vmovupd
            | Mnemonic::Vmovdqa
            | Mnemonic::Vmovdqu
                if cur.is_ip_rel_memory_operand() =>
            {
                let sz = cur.memory_size().size();
                if sz > 0
                    && is_rdata_all_zero(ctx.image, cur.ip_rel_memory_address(), sz) == Some(true)
                {
                    return true;
                }
            }
            Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu => {
                if cur.is_ip_rel_memory_operand() {
                    let sz = cur.memory_size().size();
                    if sz > 0
                        && is_rdata_all_zero(ctx.image, cur.ip_rel_memory_address(), sz)
                            == Some(true)
                    {
                        return true;
                    }
                }
                if i + 1 < n
                    && cur.op_count() == 2
                    && cur.op0_kind() == OpKind::Register
                    && cur.op1_kind() == OpKind::Register
                    && cur.op0_register().is_xmm()
                    && window[i + 1].instr.encoding() == EncodingKind::Legacy
                {
                    return true;
                }
            }
            Mnemonic::Shl
                if i + 1 < n
                    && window[i + 1].instr.mnemonic() == Mnemonic::Add
                    && matches!(imm_value(cur, 1), Some(1..=3)) =>
            {
                return true;
            }
            Mnemonic::Test
                if i > 0
                    && cur.op_count() == 2
                    && cur.op0_kind() == OpKind::Register
                    && cur.op1_kind() == OpKind::Register
                    && cur.op0_register() == cur.op1_register()
                    && matches!(
                        window[i - 1].instr.mnemonic(),
                        Mnemonic::And
                            | Mnemonic::Or
                            | Mnemonic::Xor
                            | Mnemonic::Sub
                            | Mnemonic::Add
                    ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    if has_jcc && n >= 3 {
        return window[..n - 2].iter().any(|m| {
            matches!(
                m.instr.mnemonic(),
                Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
            )
        });
    }
    false
}

fn score_cost(before: &Zen2Cost, after: &Zen2Cost) -> ScoreKey {
    ScoreKey(
        after.macro_fused_pairs as i64 - before.macro_fused_pairs as i64,
        before.sse_avx_transitions as i64 - after.sse_avx_transitions as i64,
        before.microcoded_ops as i64 - after.microcoded_ops as i64,
        ((before.critical_path_cycles - after.critical_path_cycles) * 1000.0).round() as i64,
        ((before.rthroughput - after.rthroughput) * 1000.0).round() as i64,
        ((before.agu_pressure - after.agu_pressure) * 1000.0).round() as i64,
        ((before.mops - after.mops) * 1000.0).round() as i64,
        before.bytes as i64 - after.bytes as i64,
    )
}

fn deterministic_hash(rules: &[&'static str]) -> u64 {
    let mut h = SEARCH_SEED;
    for r in rules {
        for b in r.bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x1000_0000_01b3);
        }
    }
    h
}

fn generate_one_step_rewrites(
    insns: &[Instruction],
    env: &RewriteEnv<'_>,
    factory: &mut InstructionInfoFactory,
) -> Vec<(&'static str, Vec<Instruction>)> {
    let ctx = env.ctx;
    let live_simd_lanes = env.live_simd_lanes;
    let live_flags = env.live_flags;
    let upper_zero = env.upper_zero;
    let all_rip_zero = env.all_rip_zero;
    let mut out = Vec::new();
    let n = insns.len();

    // --- Single-instruction rules ---
    for i in 0..n {
        let cur = &insns[i];

        // 1. `mov r, 0` -> `xor r32, r32` when arithmetic flags are dead after window.
        if cur.mnemonic() == Mnemonic::Mov
            && cur.op_count() == 2
            && cur.op0_kind() == OpKind::Register
            && is_zero_imm(cur, 1)
            && !flags_live_before(insns, i + 1, live_flags)
            && let Some(r32) = to_gpr32(cur.op0_register())
            && (cur.op0_register().is_gpr32() || cur.op0_register().is_gpr64())
            && let Ok(xor_i) = Instruction::with2(Code::Xor_r32_rm32, r32, r32)
        {
            out.push((
                "mov-zero-to-xor32",
                replace_slice(insns, i, i + 1, &[xor_i]),
            ));
        }

        // 2. Redundant self-move `mov r64, r64` (or `mov r32, r32` only when upper bits unused).
        if cur.mnemonic() == Mnemonic::Mov
            && cur.op_count() == 2
            && cur.op0_kind() == OpKind::Register
            && cur.op1_kind() == OpKind::Register
            && cur.op0_register() == cur.op1_register()
            && cur.op0_register().is_gpr64()
        {
            out.push(("self-copy-elim", replace_slice(insns, i, i + 1, &[])));
        }

        // 3. `cmp r, 0` -> `test r, r` when AF is dead after `cmp`.
        if cur.mnemonic() == Mnemonic::Cmp
            && cur.op_count() == 2
            && cur.op0_kind() == OpKind::Register
            && is_zero_imm(cur, 1)
            && (flags_after(insns, i + 1, live_flags) & EFLAGS_AF) == 0
            && let Some(test_i) = build_test_self(cur.op0_register())
        {
            out.push((
                "cmp-zero-to-test",
                replace_slice(insns, i, i + 1, &[test_i]),
            ));
        }

        // 4. `imul d, s, 3|5|9` -> `lea d, [s + s*scale]` when arithmetic flags dead.
        if cur.mnemonic() == Mnemonic::Imul
            && cur.op_count() == 3
            && cur.op0_kind() == OpKind::Register
            && cur.op1_kind() == OpKind::Register
            && cur.op0_register().is_gpr64()
            && cur.op1_register().is_gpr64()
            && !flags_live_before(insns, i + 1, live_flags)
            && let Some(imm) = imm_value(cur, 2)
            && let Some(scale) = match imm {
                3 => Some(2),
                5 => Some(4),
                9 => Some(8),
                _ => None,
            }
        {
            let mem =
                MemoryOperand::with_base_index_scale(cur.op1_register(), cur.op1_register(), scale);
            if let Ok(lea) = Instruction::with2(Code::Lea_r64_m, cur.op0_register(), mem) {
                out.push(("imul-to-lea", replace_slice(insns, i, i + 1, &[lea])));
            }
        }

        // 5. `vmovaps/ups/apd/upd/dqa/dqu d, [rip+zero]` -> `vxorps/vpxor d, d, d`.
        if all_rip_zero
            && cur.is_ip_rel_memory_operand()
            && let Some(repl) =
                rdata_zero_replacement(cur, ctx, live_simd_lanes, upper_zero, insns, i)
        {
            out.push(("rdata_zero_idiom", replace_slice(insns, i, i + 1, &[repl])));
        }

        // 6. `vzeroupper` -> empty when all 16 upper YMM lanes are proven zero.
        if cur.mnemonic() == Mnemonic::Vzeroupper && upper_zero == 0xFFFF {
            out.push(("vzeroupper-elim", replace_slice(insns, i, i + 1, &[])));
        }
    }

    // --- 2-instruction rules ---
    for i in 0..n.saturating_sub(1) {
        let a = &insns[i];
        let b = &insns[i + 1];

        // 7. `movaps/ups/dqa/dqu d, s; op d, t` -> VEX 3-operand `vop d, s, t`.
        if let Some(vex_i) = fold_sse_copy_to_vex(a, b) {
            out.push(("sse-copy-to-vex", replace_slice(insns, i, i + 2, &[vex_i])));
        }

        // 8. `shl d, 1|2|3; add d, idx` -> `lea d, [idx + d*scale]` when flags dead.
        if a.mnemonic() == Mnemonic::Shl
            && b.mnemonic() == Mnemonic::Add
            && a.op_count() == 2
            && b.op_count() == 2
            && a.op0_kind() == OpKind::Register
            && b.op0_kind() == OpKind::Register
            && b.op1_kind() == OpKind::Register
            && a.op0_register() == b.op0_register()
            && a.op0_register().is_gpr64()
            && b.op1_register().is_gpr64()
            && a.op0_register() != b.op1_register()
            && !flags_live_before(insns, i + 2, live_flags)
            && let Some(sh) = imm_value(a, 1)
            && let Some(scale) = match sh {
                1 => Some(2),
                2 => Some(4),
                3 => Some(8),
                _ => None,
            }
        {
            let mem =
                MemoryOperand::with_base_index_scale(b.op1_register(), a.op0_register(), scale);
            if let Ok(lea) = Instruction::with2(Code::Lea_r64_m, a.op0_register(), mem) {
                out.push(("shl-add-to-lea", replace_slice(insns, i, i + 2, &[lea])));
            }
        }

        // 9. Redundant `test r, r` after `and`/`or`/`xor`/`sub`/`add` writing `r`.
        if b.mnemonic() == Mnemonic::Test
            && b.op_count() == 2
            && b.op0_kind() == OpKind::Register
            && b.op1_kind() == OpKind::Register
            && b.op0_register() == b.op1_register()
            && a.op_count() >= 1
            && a.op0_kind() == OpKind::Register
            && a.op0_register() == b.op0_register()
        {
            let after_flags = flags_after(insns, i + 2, live_flags);
            let redundant = match a.mnemonic() {
                Mnemonic::And | Mnemonic::Or | Mnemonic::Xor => {
                    (after_flags & !(EFLAGS_ZF | EFLAGS_SF | EFLAGS_PF | EFLAGS_CF | EFLAGS_OF))
                        == 0
                }
                Mnemonic::Add | Mnemonic::Sub => {
                    (after_flags & !(EFLAGS_ZF | EFLAGS_SF | EFLAGS_PF)) == 0
                }
                _ => false,
            };
            if redundant {
                out.push(("redundant-test-elim", replace_slice(insns, i, i + 2, &[*a])));
            }
        }

        // 10. Adjacent independent swap (only when window ends with `jcc` to enable macro-fusion).
        if env.has_jcc && are_independent_swappable(a, b, factory) && is_swap_worthwhile(a, b) {
            let mut swapped = insns.to_vec();
            swapped.swap(i, i + 1);
            out.push(("macro-fusion", swapped));
        }
    }

    // --- 3-instruction rule: `mov d, b; shl d, 1|2|3; add d, idx` -> `lea d, [idx + b*scale]` ---
    for i in 0..n.saturating_sub(2) {
        let a = &insns[i];
        let b = &insns[i + 1];
        let c = &insns[i + 2];
        if a.mnemonic() == Mnemonic::Mov
            && b.mnemonic() == Mnemonic::Shl
            && c.mnemonic() == Mnemonic::Add
            && a.op_count() == 2
            && b.op_count() == 2
            && c.op_count() == 2
            && a.op0_kind() == OpKind::Register
            && a.op1_kind() == OpKind::Register
            && b.op0_kind() == OpKind::Register
            && c.op0_kind() == OpKind::Register
            && c.op1_kind() == OpKind::Register
            && a.op0_register() == b.op0_register()
            && b.op0_register() == c.op0_register()
            && a.op0_register().is_gpr64()
            && a.op1_register().is_gpr64()
            && c.op1_register().is_gpr64()
            && a.op0_register() != c.op1_register()
            && !flags_live_before(insns, i + 3, live_flags)
            && let Some(sh) = imm_value(b, 1)
            && let Some(scale) = match sh {
                1 => Some(2),
                2 => Some(4),
                3 => Some(8),
                _ => None,
            }
        {
            let mem =
                MemoryOperand::with_base_index_scale(c.op1_register(), a.op1_register(), scale);
            if let Ok(lea) = Instruction::with2(Code::Lea_r64_m, a.op0_register(), mem) {
                out.push(("mov-shl-add-to-lea", replace_slice(insns, i, i + 3, &[lea])));
            }
        }
    }

    out
}

fn rdata_zero_replacement(
    insn: &Instruction,
    ctx: &PassContext<'_>,
    _live_simd_lanes: &[u8; 16],
    _upper_zero: u16,
    _window: &[Instruction],
    _idx: usize,
) -> Option<Instruction> {
    let sz = insn.memory_size().size();
    if sz == 0 || is_rdata_all_zero(ctx.image, insn.ip_rel_memory_address(), sz) != Some(true) {
        return None;
    }
    if insn.op0_kind() != OpKind::Register {
        return None;
    }
    let dst = insn.op0_register();
    let is_vex = insn.encoding() == EncodingKind::VEX;
    let is_int = matches!(
        insn.mnemonic(),
        Mnemonic::Vmovdqa | Mnemonic::Vmovdqu | Mnemonic::Movdqa | Mnemonic::Movdqu
    );
    match (is_vex, dst.is_xmm(), dst.is_ymm(), is_int) {
        (true, true, false, true) => {
            Instruction::with3(Code::VEX_Vpxor_xmm_xmm_xmmm128, dst, dst, dst).ok()
        }
        (true, false, true, true) => {
            Instruction::with3(Code::VEX_Vpxor_ymm_ymm_ymmm256, dst, dst, dst).ok()
        }
        (true, true, false, false) => {
            Instruction::with3(Code::VEX_Vxorps_xmm_xmm_xmmm128, dst, dst, dst).ok()
        }
        (true, false, true, false) => {
            Instruction::with3(Code::VEX_Vxorps_ymm_ymm_ymmm256, dst, dst, dst).ok()
        }
        (false, true, false, true) => {
            Instruction::with3(Code::VEX_Vpxor_xmm_xmm_xmmm128, dst, dst, dst).ok()
        }
        (false, true, false, false) => {
            Instruction::with3(Code::VEX_Vxorps_xmm_xmm_xmmm128, dst, dst, dst).ok()
        }
        _ => None,
    }
}

fn fold_sse_copy_to_vex(mov_i: &Instruction, op_i: &Instruction) -> Option<Instruction> {
    if !matches!(
        mov_i.mnemonic(),
        Mnemonic::Movaps
            | Mnemonic::Movups
            | Mnemonic::Movapd
            | Mnemonic::Movupd
            | Mnemonic::Movdqa
            | Mnemonic::Movdqu
    ) {
        return None;
    }
    if mov_i.op_count() != 2
        || mov_i.op0_kind() != OpKind::Register
        || mov_i.op1_kind() != OpKind::Register
        || !mov_i.op0_register().is_xmm()
        || !mov_i.op1_register().is_xmm()
    {
        return None;
    }
    if op_i.encoding() != EncodingKind::Legacy
        || op_i.op_count() != 2
        || op_i.op0_kind() != OpKind::Register
        || op_i.op1_kind() != OpKind::Register
        || op_i.op0_register() != mov_i.op0_register()
        || !op_i.op1_register().is_xmm()
    {
        return None;
    }
    let dst = mov_i.op0_register();
    let src1 = mov_i.op1_register();
    let src2 = if op_i.op1_register() == dst {
        src1
    } else {
        op_i.op1_register()
    };
    let vex_code = match op_i.mnemonic() {
        Mnemonic::Addps => Code::VEX_Vaddps_xmm_xmm_xmmm128,
        Mnemonic::Addpd => Code::VEX_Vaddpd_xmm_xmm_xmmm128,
        Mnemonic::Subps => Code::VEX_Vsubps_xmm_xmm_xmmm128,
        Mnemonic::Subpd => Code::VEX_Vsubpd_xmm_xmm_xmmm128,
        Mnemonic::Mulps => Code::VEX_Vmulps_xmm_xmm_xmmm128,
        Mnemonic::Mulpd => Code::VEX_Vmulpd_xmm_xmm_xmmm128,
        Mnemonic::Divps => Code::VEX_Vdivps_xmm_xmm_xmmm128,
        Mnemonic::Divpd => Code::VEX_Vdivpd_xmm_xmm_xmmm128,
        Mnemonic::Minps => Code::VEX_Vminps_xmm_xmm_xmmm128,
        Mnemonic::Maxps => Code::VEX_Vmaxps_xmm_xmm_xmmm128,
        Mnemonic::Andps => Code::VEX_Vandps_xmm_xmm_xmmm128,
        Mnemonic::Orps => Code::VEX_Vorps_xmm_xmm_xmmm128,
        Mnemonic::Xorps => Code::VEX_Vxorps_xmm_xmm_xmmm128,
        Mnemonic::Pand => Code::VEX_Vpand_xmm_xmm_xmmm128,
        Mnemonic::Por => Code::VEX_Vpor_xmm_xmm_xmmm128,
        Mnemonic::Pxor => Code::VEX_Vpxor_xmm_xmm_xmmm128,
        Mnemonic::Paddd => Code::VEX_Vpaddd_xmm_xmm_xmmm128,
        Mnemonic::Psubd => Code::VEX_Vpsubd_xmm_xmm_xmmm128,
        _ => return None,
    };
    Instruction::with3(vex_code, dst, src1, src2).ok()
}

fn are_independent_swappable(
    a: &Instruction,
    b: &Instruction,
    factory: &mut InstructionInfoFactory,
) -> bool {
    if a.flow_control() != FlowControl::Next || b.flow_control() != FlowControl::Next {
        return false;
    }
    if a.is_ip_rel_memory_operand() || b.is_ip_rel_memory_operand() {
        return false;
    }
    let (a_reads, a_writes, a_has_mem) = {
        let info_a = factory.info(a);
        let has_mem = !info_a.used_memory().is_empty();
        let (mut reads, mut writes) = (0u32, 0u32);
        for r in info_a.used_registers() {
            let bit = reg_conflict_bit(r.register());
            if matches!(
                r.access(),
                iced_x86::OpAccess::Read
                    | iced_x86::OpAccess::CondRead
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            ) {
                reads |= bit;
            }
            if matches!(
                r.access(),
                iced_x86::OpAccess::Write
                    | iced_x86::OpAccess::CondWrite
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            ) {
                writes |= bit;
            }
        }
        (reads, writes, has_mem)
    };
    if a_has_mem {
        return false;
    }

    let (b_reads, b_writes, b_has_mem) = {
        let info_b = factory.info(b);
        let has_mem = !info_b.used_memory().is_empty();
        let (mut reads, mut writes) = (0u32, 0u32);
        for r in info_b.used_registers() {
            let bit = reg_conflict_bit(r.register());
            if matches!(
                r.access(),
                iced_x86::OpAccess::Read
                    | iced_x86::OpAccess::CondRead
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            ) {
                reads |= bit;
            }
            if matches!(
                r.access(),
                iced_x86::OpAccess::Write
                    | iced_x86::OpAccess::CondWrite
                    | iced_x86::OpAccess::ReadWrite
                    | iced_x86::OpAccess::ReadCondWrite
            ) {
                writes |= bit;
            }
        }
        (reads, writes, has_mem)
    };
    if b_has_mem {
        return false;
    }

    let a_rf = a.rflags_read();
    let a_wf = a.rflags_modified() | a.rflags_undefined();
    let b_rf = b.rflags_read();
    let b_wf = b.rflags_modified() | b.rflags_undefined();
    if (a_wf & b_rf) != 0 || (a_rf & b_wf) != 0 || (a_wf & b_wf) != 0 {
        return false;
    }

    (a_writes & b_reads) == 0 && (a_reads & b_writes) == 0 && (a_writes & b_writes) == 0
}

fn reg_conflict_bit(reg: Register) -> u32 {
    if let Some((idx, _, _)) = gpr_info(reg) {
        1u32 << idx
    } else if reg.is_vector_register() {
        1u32 << (16 + (reg.number() % 16))
    } else {
        0
    }
}

fn is_swap_worthwhile(a: &Instruction, b: &Instruction) -> bool {
    // Worth swapping a fusible ALU down past an independent op to sit beside `jcc`.
    matches!(
        a.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    ) && !matches!(
        b.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    )
}

fn relocate_sequence(insns: &[Instruction], start_va: u64) -> Result<Vec<Instruction>, String> {
    if !insns.iter().any(Instruction::is_ip_rel_memory_operand) {
        return Ok(insns.to_vec());
    }
    let mut out = Vec::with_capacity(insns.len());
    let mut cursor = start_va;
    for insn in insns {
        if insn.is_ip_rel_memory_operand() {
            let moved = relocate_rip_relative(insn, insn.ip(), cursor)?;
            cursor = cursor.saturating_add(moved.len() as u64);
            out.push(moved);
        } else {
            let bytes = encode_instructions(&[*insn], cursor)?;
            cursor = cursor.saturating_add(bytes.len() as u64);
            out.push(*insn);
        }
    }
    Ok(out)
}

fn replace_slice(
    insns: &[Instruction],
    start: usize,
    end: usize,
    repl: &[Instruction],
) -> Vec<Instruction> {
    let mut out = Vec::with_capacity(insns.len() - (end - start) + repl.len());
    out.extend_from_slice(&insns[..start]);
    out.extend_from_slice(repl);
    out.extend_from_slice(&insns[end..]);
    out
}

fn flags_live_before(insns: &[Instruction], from_idx: usize, live_after: u32) -> bool {
    (flags_after(insns, from_idx, live_after) & EFLAGS_ARITH_MASK) != 0
}

fn flags_after(insns: &[Instruction], from_idx: usize, live_after: u32) -> u32 {
    let mut live = live_after & EFLAGS_ARITH_MASK;
    for insn in insns[from_idx..].iter().rev() {
        let written = crate::optimize::analysis::rflags_bits_to_mask(
            insn.rflags_modified() | insn.rflags_undefined(),
        );
        let read = crate::optimize::analysis::rflags_bits_to_mask(insn.rflags_read());
        live = (live & !written) | read;
    }
    live
}

fn is_zero_imm(insn: &Instruction, op: u32) -> bool {
    imm_value(insn, op) == Some(0)
}

fn imm_value(insn: &Instruction, op: u32) -> Option<u64> {
    match insn.op_kind(op) {
        OpKind::Immediate8 => Some(u64::from(insn.immediate8())),
        OpKind::Immediate16 => Some(u64::from(insn.immediate16())),
        OpKind::Immediate32 => Some(u64::from(insn.immediate32())),
        OpKind::Immediate64 => Some(insn.immediate64()),
        OpKind::Immediate8to16 => Some(insn.immediate8to16() as i64 as u64),
        OpKind::Immediate8to32 => Some(insn.immediate8to32() as i64 as u64),
        OpKind::Immediate8to64 => Some(insn.immediate8to64() as u64),
        OpKind::Immediate32to64 => Some(insn.immediate32to64() as u64),
        _ => None,
    }
}

fn to_gpr32(reg: Register) -> Option<Register> {
    let (idx, _, _) = gpr_info(reg)?;
    const GPR32: [Register; 16] = [
        Register::EAX,
        Register::ECX,
        Register::EDX,
        Register::EBX,
        Register::ESP,
        Register::EBP,
        Register::ESI,
        Register::EDI,
        Register::R8D,
        Register::R9D,
        Register::R10D,
        Register::R11D,
        Register::R12D,
        Register::R13D,
        Register::R14D,
        Register::R15D,
    ];
    Some(GPR32[idx as usize])
}

fn build_test_self(reg: Register) -> Option<Instruction> {
    let code = if reg.is_gpr64() {
        Code::Test_rm64_r64
    } else if reg.is_gpr32() {
        Code::Test_rm32_r32
    } else {
        return None;
    };
    Instruction::with2(code, reg, reg).ok()
}

fn gpr_live_mask(gprs: &[u8; 16]) -> u16 {
    let mut mask = 0u16;
    for (i, &b) in gprs.iter().enumerate() {
        if b != 0 {
            mask |= 1u16 << i;
        }
    }
    mask
}

fn format_asm(insns: &[Instruction]) -> String {
    let mut fmt = IntelFormatter::new();
    let mut out = Vec::with_capacity(insns.len());
    let mut buf = String::new();
    for insn in insns {
        buf.clear();
        fmt.format(insn, &mut buf);
        out.push(buf.clone());
    }
    out.join("; ")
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
    use std::sync::atomic::AtomicU64;

    fn run_on_insns(insns: &[Instruction], start_va: u64, mode: OptMode) -> Vec<Candidate> {
        let bytes = encode_instructions(insns, start_va).expect("encode test insns");
        let mut decoder =
            iced_x86::Decoder::with_ip(64, &bytes, start_va, iced_x86::DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut machine = Vec::new();
        let mut offset = 0usize;
        while decoder.can_decode() {
            let instr = decoder.decode();
            let raw = bytes[offset..offset + instr.len()].to_vec();
            offset += instr.len();
            machine.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("superopt_fn".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, None);
        let block_insns: Vec<Vec<MachineInsn>> = cfg
            .blocks
            .iter()
            .map(|b| machine[b.insn_range.clone()].to_vec())
            .collect();
        let block_dags: Vec<BlockDag> = block_insns.iter().map(|b| BlockDag::build(b)).collect();
        let liveness = analyze_function_liveness(&cfg, &machine, CallAbi::Win64);
        let image = LoadedImage::default();
        let targets = WholeImageTargets::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode,
            budget_ms: Some(1000),
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &block_insns, &block_dags);
        cands
    }

    #[test]
    fn superopt_composes_mov_shl_add_and_mov_zero_in_one_window() {
        // Window: mov rax, rbx; shl rax, 2; add rax, rcx; mov edx, 0; ret
        let start_va = 0x1000;
        let insns = [
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_r32_imm32, Register::EDX, 0u32).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let cands = run_on_insns(&insns, start_va, OptMode::Strict);
        assert!(!cands.is_empty(), "expected composed superopt candidate");
        let best = cands
            .iter()
            .find(|c| {
                c.rule_id.contains("mov-shl-add-to-lea") && c.rule_id.contains("mov-zero-to-xor32")
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected composed lea + xor32 rule, got {:?}",
                    cands
                        .iter()
                        .map(|c| (&c.rule_id, &c.orig_asm, &c.new_asm))
                        .collect::<Vec<_>>()
                )
            });
        assert_eq!(
            best.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
        assert!(
            best.new_bytes.len() <= best.orig_bytes.len(),
            "new bytes grew"
        );
        assert!(best.bytes_saved > 0);
    }

    #[test]
    fn superopt_composes_sse_copy_to_vex_and_rdata_zero_in_one_window() {
        let start_va = 0x1500;
        let zero_va = 0x4000u64;
        let mut rdata = BTreeMap::new();
        rdata.insert(zero_va, vec![0u8; 32]);
        let image = LoadedImage {
            rdata_bytes: rdata,
            ..LoadedImage::default()
        };
        let mem_zero = MemoryOperand::with_base_displ(Register::RIP, zero_va as i64);
        let insns = [
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Mulps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
            Instruction::with2(Code::VEX_Vmovaps_xmm_xmmm128, Register::XMM3, mem_zero).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let bytes = encode_instructions(&insns, start_va).expect("encode test insns");
        let mut decoder =
            iced_x86::Decoder::with_ip(64, &bytes, start_va, iced_x86::DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut machine = Vec::new();
        let mut offset = 0usize;
        while decoder.can_decode() {
            let instr = decoder.decode();
            let raw = bytes[offset..offset + instr.len()].to_vec();
            offset += instr.len();
            machine.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("sse_zero_fn".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, None);
        let block_insns: Vec<Vec<MachineInsn>> = cfg
            .blocks
            .iter()
            .map(|b| machine[b.insn_range.clone()].to_vec())
            .collect();
        let block_dags: Vec<BlockDag> = block_insns.iter().map(|b| BlockDag::build(b)).collect();
        let liveness = analyze_function_liveness(&cfg, &machine, CallAbi::Win64);
        let targets = WholeImageTargets::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            budget_ms: Some(1000),
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &block_insns, &block_dags);
        let composed = cands
            .iter()
            .find(|c| c.rule_id.contains("sse-copy-to-vex") && c.rule_id.contains("rdata_zero"));
        assert!(
            composed.is_some(),
            "expected sse-copy-to-vex + rdata_zero_idiom, got {:?}",
            cands.iter().map(|c| &c.rule_id).collect::<Vec<_>>()
        );
        let best = composed.unwrap();
        assert_eq!(
            best.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
        assert!(best.bytes_saved > 0);
    }

    #[test]
    fn superopt_composes_cmp_zero_to_test_and_macro_fusion_swap() {
        let start_va = 0x2000;
        let cmp = Instruction::with2(Code::Cmp_rm64_imm8, Register::RAX, 0i32).unwrap();
        let mov = Instruction::with2(Code::Mov_r64_rm64, Register::RCX, Register::RDX).unwrap();
        let prefix = encode_instructions(&[cmp, mov], start_va).unwrap();
        let je_ip = start_va + prefix.len() as u64;
        // Build an in-function target so AF is provably dead on both branch exits.
        let target_va = je_ip + 3; // after 2-byte je + 1-byte ret
        let insns = [
            cmp,
            mov,
            Instruction::with_branch(Code::Je_rel8_64, target_va).unwrap(),
            Instruction::with(Code::Retnq),
            Instruction::with(Code::Retnq),
        ];
        let cands = run_on_insns(&insns, start_va, OptMode::Strict);
        let composed = cands
            .iter()
            .find(|c| c.rule_id.contains("cmp-zero-to-test") && c.rule_id.contains("macro-fusion"));
        assert!(
            composed.is_some(),
            "expected cmp-zero-to-test + macro-fusion swap, got {:?}",
            cands.iter().map(|c| &c.rule_id).collect::<Vec<_>>()
        );
        let best = composed.unwrap();
        assert_eq!(
            best.proof.as_ref().unwrap().status,
            VerificationStatus::Proven
        );
        assert!(best.cost_delta.as_ref().unwrap().after.macro_fused_pairs >= 1);
    }

    #[test]
    fn superopt_respects_interior_branch_target() {
        let start_va = 0x3000;
        let insns = [
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Shl_rm64_imm8, Register::RAX, 2).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RAX, Register::RCX).unwrap(),
            Instruction::with2(Code::Mov_r32_imm32, Register::EDX, 0u32).unwrap(),
        ];
        let bytes = encode_instructions(&insns, start_va).unwrap();
        let mut set = BTreeSet::new();
        let mut dec =
            iced_x86::Decoder::with_ip(64, &bytes, start_va, iced_x86::DecoderOptions::NONE);
        let first = dec.decode();
        set.insert(first.next_ip());
        let targets = WholeImageTargets::from_targets(set);

        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("interior".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, Some(&targets));
        let mut dec2 =
            iced_x86::Decoder::with_ip(64, &span.bytes, start_va, iced_x86::DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut flat = Vec::new();
        let mut off = 0usize;
        while dec2.can_decode() {
            let i = dec2.decode();
            let raw = span.bytes[off..off + i.len()].to_vec();
            off += i.len();
            flat.push(MachineInsn::decode_with_factory(i, raw, &mut factory));
        }
        let block_insns: Vec<Vec<MachineInsn>> = cfg
            .blocks
            .iter()
            .map(|b| flat[b.insn_range.clone()].to_vec())
            .collect();
        let block_dags: Vec<BlockDag> = block_insns.iter().map(|b| BlockDag::build(b)).collect();
        let liveness = analyze_function_liveness(&cfg, &flat, CallAbi::Win64);
        let image = LoadedImage::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            budget_ms: Some(1000),
            next_id: &next_id,
        };
        let (cands, _) = run(&ctx, &span, &cfg, &liveness, &block_insns, &block_dags);
        // No candidate may cross the interior target.
        let target_rva = first.next_ip();
        for c in &cands {
            assert!(
                !(c.start_rva < target_rva && target_rva < c.end_rva),
                "candidate crossed interior target: {c:?}"
            );
        }
    }
}
