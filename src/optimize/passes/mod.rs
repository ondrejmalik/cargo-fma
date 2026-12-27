//! Pass orchestration, shared `PassContext`, and optimal non-overlapping
//! candidate selection for `cargo-fma-opt`.

pub mod addressing;
pub mod copies;
pub mod dead_write;
pub mod fma;
pub mod macro_fusion;
pub mod memory_fold;
pub mod rdata_zero;
pub mod redundant_test;
pub mod scheduling;
pub mod spills;
pub mod vex;
pub mod vhadd;
pub mod vzeroupper;
pub mod zeroing;

use std::collections::BTreeMap;
use std::sync::atomic::AtomicU64;

use iced_x86::{
    Decoder, DecoderOptions, EncodingKind, FlowControl, Instruction, InstructionInfoFactory,
    Mnemonic, OpKind, Register,
};

use crate::audit::model::{FunctionSpan, LoadedImage};
use crate::optimize::analysis::{
    BlockDag, FunctionCfg, FunctionLiveness, MachineInsn, WholeImageTargets,
    analyze_function_liveness, is_rdata_all_zero,
};
use crate::optimize::model::{
    Candidate, ExclusionReason, FunctionOptReport, OptMode, PassId, VerificationStatus,
};
use crate::optimize::search;

/// Shared immutable context passed to every optimization pass invocation.
pub struct PassContext<'a> {
    pub image: &'a LoadedImage,
    pub targets: &'a WholeImageTargets,
    pub mode: OptMode,
    pub cpu: &'a str,
    pub budget_ms: Option<u64>,
    pub next_id: &'a AtomicU64,
}

/// Output metrics collected alongside a `FunctionOptReport` in one fast pass.
#[derive(Clone, Debug, Default)]
pub struct FunctionPassOutput {
    pub report: FunctionOptReport,
    pub blocks: u64,
    pub rdata_zero_loads: u64,
}

/// Lexicographic Zen 2 benefit ranking tuple for a candidate transformation.
/// Higher tuples represent larger Zen 2 microarchitectural wins.
pub type BenefitRank = (i64, i64, i64, i64, i64, i64, i64, i64);

/// Compute the lexicographic Zen 2 benefit rank of a candidate.
pub fn candidate_benefit_rank(c: &Candidate) -> BenefitRank {
    match &c.cost_delta {
        Some(delta) => {
            let b = &delta.before;
            let a = &delta.after;
            (
                a.macro_fused_pairs as i64 - b.macro_fused_pairs as i64,
                b.sse_avx_transitions as i64 - a.sse_avx_transitions as i64,
                b.microcoded_ops as i64 - a.microcoded_ops as i64,
                ((b.critical_path_cycles - a.critical_path_cycles) * 1000.0).round() as i64,
                ((b.rthroughput - a.rthroughput) * 1000.0).round() as i64,
                ((b.agu_pressure - a.agu_pressure) * 1000.0).round() as i64,
                ((b.mops - a.mops) * 1000.0).round() as i64,
                i64::from(c.bytes_saved),
            )
        }
        None => (0, 0, 0, 0, 0, 0, 0, i64::from(c.bytes_saved)),
    }
}

/// Convert a candidate's Zen 2 benefit into a single strictly positive scalar
/// weight for weighted interval selection.
pub fn candidate_benefit_weight(c: &Candidate) -> i128 {
    let r = candidate_benefit_rank(c);
    let score = i128::from(r.0) * 100_000_000
        + i128::from(r.1) * 50_000_000
        + i128::from(r.2) * 30_000_000
        + i128::from(r.3) * 10_000
        + i128::from(r.4) * 5_000
        + i128::from(r.5) * 1_000
        + i128::from(r.6) * 500
        + i128::from(r.7) * 10;
    score.max(1)
}

/// Run all enabled passes on one function, collecting accurate binary stats and
/// returning the maximum-benefit non-overlapping set of verified `Proven` candidates.
pub fn run_function_passes(
    ctx: &PassContext<'_>,
    enabled_passes: &[PassId],
    span: &FunctionSpan,
) -> Result<FunctionOptReport, String> {
    Ok(run_function_passes_with_stats(ctx, enabled_passes, span)?.report)
}

/// Run all enabled passes on one function and return extra block/zero-load counters.
pub fn run_function_passes_with_stats(
    ctx: &PassContext<'_>,
    enabled_passes: &[PassId],
    span: &FunctionSpan,
) -> Result<FunctionPassOutput, String> {
    let fn_rva = span.start_va.saturating_sub(ctx.image.image_base);
    let mut decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
    let mut raw_insns = Vec::new();
    let mut report = FunctionOptReport {
        function_rva: fn_rva,
        name: span.raw_name.clone(),
        ..FunctionOptReport::default()
    };
    let mut rdata_zero_loads = 0u64;
    let mut blocks = 0u64;
    let mut has_simd_or_vex = false;
    let mut has_scalar_interest = false;
    let mut has_rip_rel = false;
    let mut has_stack_mem = false;
    let mut has_jcc = false;

    while decoder.can_decode() {
        let instr = decoder.decode();
        if instr.is_invalid() {
            raw_insns.push(instr);
            continue;
        }
        report.instructions += 1;
        if instr.flow_control() != FlowControl::Next {
            blocks += 1;
        }
        if instr.flow_control() == FlowControl::ConditionalBranch {
            has_jcc = true;
        }

        match instr.encoding() {
            EncodingKind::Legacy if is_simd_instruction(&instr) => {
                report.legacy_simd += 1;
                has_simd_or_vex = true;
            }
            EncodingKind::VEX => {
                report.vex_simd += 1;
                has_simd_or_vex = true;
            }
            EncodingKind::EVEX => {
                report.evex_simd += 1;
                has_simd_or_vex = true;
            }
            _ => {}
        }

        let mn = instr.mnemonic();
        if matches!(
            mn,
            Mnemonic::Vhaddps | Mnemonic::Haddps | Mnemonic::Vhaddpd | Mnemonic::Haddpd
        ) {
            report.vhadd += 1;
            has_simd_or_vex = true;
        }
        if mn == Mnemonic::Vzeroupper {
            report.vzeroupper += 1;
            has_simd_or_vex = true;
        }
        if is_stack_spill(&instr) {
            report.spills += 1;
            has_stack_mem = true;
        } else if has_stack_operand(&instr) {
            has_stack_mem = true;
        }
        if instr.is_ip_rel_memory_operand() {
            has_rip_rel = true;
            let target_va = instr.ip_rel_memory_address();
            let mem_size = instr.memory_size().size();
            if mem_size > 0 && is_rdata_all_zero(ctx.image, target_va, mem_size) == Some(true) {
                rdata_zero_loads += 1;
            }
        }
        if is_scalar_interesting(&instr) {
            has_scalar_interest = true;
        }

        raw_insns.push(instr);
    }

    if report.instructions > 0 {
        blocks = blocks.saturating_add(1);
    }

    // Fast skip: do not build CFG, BlockDag, or liveness if no enabled pass can apply.
    let needs_analysis = enabled_passes.iter().any(|p| match p {
        PassId::SseToVex | PassId::VhaddRewrite | PassId::VzeroupperElim | PassId::FmaContract => {
            has_simd_or_vex
        }
        PassId::RdataZeroIdiom => rdata_zero_loads > 0,
        PassId::SpillElim => has_stack_mem,
        PassId::MacroFusion => has_jcc,
        PassId::CopyElim
        | PassId::Zeroing
        | PassId::DeadWrite
        | PassId::Addressing
        | PassId::RedundantTest
        | PassId::MemoryFold => has_scalar_interest || has_rip_rel || has_simd_or_vex,
        PassId::Schedule => report.instructions >= 3,
        PassId::Superopt => report.instructions >= 2,
    });

    if !needs_analysis || enabled_passes.is_empty() || raw_insns.is_empty() {
        return Ok(FunctionPassOutput {
            report,
            blocks,
            rdata_zero_loads,
        });
    }

    let cfg =
        FunctionCfg::build_from_insns(span.start_va, span.end_va, raw_insns, Some(ctx.targets));
    if cfg.blocks.is_empty() {
        return Ok(FunctionPassOutput {
            report,
            blocks,
            rdata_zero_loads,
        });
    }

    let mut factory = InstructionInfoFactory::new();
    let (all_machine, block_insns) = decode_machine_blocks(&cfg, span, &mut factory);
    let block_dags: Vec<BlockDag> = block_insns.iter().map(|b| BlockDag::build(b)).collect();
    let liveness: FunctionLiveness = analyze_function_liveness(&cfg, &all_machine, ctx.image.abi);

    let mut all_candidates = Vec::new();
    for &pass in enabled_passes {
        let (mut cands, excl) = match pass {
            PassId::SseToVex => vex::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
            PassId::VhaddRewrite => {
                vhadd::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::VzeroupperElim => {
                vzeroupper::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::FmaContract => fma::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
            PassId::RdataZeroIdiom => {
                rdata_zero::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::CopyElim => copies::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
            PassId::Zeroing => zeroing::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
            PassId::DeadWrite => {
                dead_write::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::Addressing => {
                addressing::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::RedundantTest => {
                redundant_test::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::MacroFusion => {
                macro_fusion::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::MemoryFold => {
                memory_fold::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::SpillElim => spills::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
            PassId::Schedule => {
                scheduling::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags)
            }
            PassId::Superopt => search::run(ctx, span, &cfg, &liveness, &block_insns, &block_dags),
        };
        all_candidates.append(&mut cands);
        for (reason, count) in excl {
            *report.exclusions.entry(reason).or_insert(0) += count;
        }
    }

    report.candidates = select_non_overlapping(all_candidates, &mut report.exclusions);
    Ok(FunctionPassOutput {
        report,
        blocks: cfg.blocks.len() as u64,
        rdata_zero_loads,
    })
}

/// Filter to verified `Proven` non-excluded candidates, deduplicate identical
/// `[start_rva, end_rva)` spans keeping the highest Zen 2 benefit, and select
/// the optimal non-overlapping subset via weighted interval scheduling DP.
pub fn select_non_overlapping(
    candidates: Vec<Candidate>,
    exclusions: &mut BTreeMap<String, u64>,
) -> Vec<Candidate> {
    let mut best_by_span: BTreeMap<(u64, u64), Candidate> = BTreeMap::new();
    for cand in candidates {
        if let Some(reason) = cand.excluded {
            *exclusions.entry(reason.as_str().to_owned()).or_insert(0) += 1;
            continue;
        }
        let is_proven = cand
            .proof
            .as_ref()
            .is_some_and(|p| p.status == VerificationStatus::Proven);
        if !is_proven {
            *exclusions
                .entry(ExclusionReason::InsufficientProof.as_str().to_owned())
                .or_insert(0) += 1;
            continue;
        }
        if cand.new_bytes.len() > cand.orig_bytes.len() {
            *exclusions
                .entry(ExclusionReason::SizeGrowth.as_str().to_owned())
                .or_insert(0) += 1;
            continue;
        }
        let span = (cand.start_rva, cand.end_rva);
        match best_by_span.get(&span) {
            None => {
                best_by_span.insert(span, cand);
            }
            Some(prev) => {
                let cmp = candidate_benefit_rank(&cand)
                    .cmp(&candidate_benefit_rank(prev))
                    .then_with(|| prev.id.cmp(&cand.id));
                if cmp.is_gt() {
                    *exclusions
                        .entry("overlap-superseded".to_owned())
                        .or_insert(0) += 1;
                    best_by_span.insert(span, cand);
                } else {
                    *exclusions
                        .entry("overlap-superseded".to_owned())
                        .or_insert(0) += 1;
                }
            }
        }
    }

    if best_by_span.is_empty() {
        return Vec::new();
    }

    // Sort by (end_rva, start_rva) for O(N log N) weighted interval scheduling DP.
    let mut items: Vec<Candidate> = best_by_span.into_values().collect();
    items.sort_by_key(|c| (c.end_rva, c.start_rva, c.id));
    let n = items.len();
    let weights: Vec<i128> = items.iter().map(candidate_benefit_weight).collect();
    let ranks: Vec<BenefitRank> = items.iter().map(candidate_benefit_rank).collect();

    // `prev[i]` = index + 1 of the rightmost interval ending at or before `items[i].start_rva`.
    let mut prev = vec![0usize; n];
    for i in 0..n {
        let start = items[i].start_rva;
        let idx = items[..i].partition_point(|other| other.end_rva <= start);
        prev[i] = idx;
    }

    let mut dp = vec![0i128; n + 1];
    let mut take = vec![false; n];
    for i in 0..n {
        let skip_val = dp[i];
        let take_val = dp[prev[i]] + weights[i];
        if take_val > skip_val || (take_val == skip_val && i > 0 && ranks[i] > ranks[i - 1]) {
            dp[i + 1] = take_val;
            take[i] = true;
        } else {
            dp[i + 1] = skip_val;
        }
    }

    // Reconstruct optimal non-overlapping selection.
    let mut chosen_flags = vec![false; n];
    let mut k = n;
    while k > 0 {
        let i = k - 1;
        if take[i] {
            chosen_flags[i] = true;
            k = prev[i];
        } else {
            k -= 1;
        }
    }

    let mut selected = Vec::new();
    for (cand, keep) in items.into_iter().zip(chosen_flags) {
        if keep {
            selected.push(cand);
        } else {
            *exclusions
                .entry("overlap-superseded".to_owned())
                .or_insert(0) += 1;
        }
    }
    selected.sort_by_key(|c| (c.start_rva, c.end_rva, c.id));
    selected
}

fn decode_machine_blocks(
    cfg: &FunctionCfg,
    span: &FunctionSpan,
    factory: &mut InstructionInfoFactory,
) -> (Vec<MachineInsn>, Vec<Vec<MachineInsn>>) {
    let mut flat = Vec::with_capacity(cfg.insns.len());
    for instr in &cfg.insns {
        let off = instr.ip().saturating_sub(span.start_va) as usize;
        let len = instr.len();
        let bytes = span
            .bytes
            .get(off..off.saturating_add(len))
            .map(<[u8]>::to_vec)
            .unwrap_or_default();
        flat.push(MachineInsn::decode_with_factory(*instr, bytes, factory));
    }
    let mut blocks = Vec::with_capacity(cfg.blocks.len());
    for block in &cfg.blocks {
        let start = block.insn_range.start.min(flat.len());
        let end = block.insn_range.end.min(flat.len());
        blocks.push(flat[start..end].to_vec());
    }
    (flat, blocks)
}

fn is_simd_instruction(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|op| {
        instr.op_kind(op) == OpKind::Register && instr.op_register(op).is_vector_register()
    })
}

fn has_stack_operand(instr: &Instruction) -> bool {
    (0..instr.op_count()).any(|op| {
        instr.op_kind(op) == OpKind::Memory
            && matches!(instr.memory_base(), Register::RSP | Register::RBP)
    })
}

fn is_stack_spill(instr: &Instruction) -> bool {
    has_stack_operand(instr)
        && matches!(
            instr.mnemonic(),
            Mnemonic::Movaps
                | Mnemonic::Movups
                | Mnemonic::Movapd
                | Mnemonic::Movupd
                | Mnemonic::Movdqa
                | Mnemonic::Movdqu
                | Mnemonic::Vmovaps
                | Mnemonic::Vmovups
                | Mnemonic::Vmovapd
                | Mnemonic::Vmovupd
                | Mnemonic::Vmovdqa
                | Mnemonic::Vmovdqu
        )
}

fn is_scalar_interesting(instr: &Instruction) -> bool {
    matches!(
        instr.mnemonic(),
        Mnemonic::Mov
            | Mnemonic::Shl
            | Mnemonic::Imul
            | Mnemonic::Cmp
            | Mnemonic::Test
            | Mnemonic::Add
            | Mnemonic::Sub
            | Mnemonic::And
            | Mnemonic::Or
            | Mnemonic::Xor
            | Mnemonic::Inc
            | Mnemonic::Dec
            | Mnemonic::Lea
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::model::{ProofEvidence, Zen2Cost, Zen2CostDelta};

    fn make_cand(
        id: u64,
        start_rva: u64,
        end_rva: u64,
        bytes_saved: i32,
        crit_before: f64,
        crit_after: f64,
        status: VerificationStatus,
        excluded: Option<ExclusionReason>,
    ) -> Candidate {
        let orig_len = (end_rva - start_rva) as usize;
        let new_len = orig_len.saturating_sub(bytes_saved.max(0) as usize);
        Candidate {
            id,
            function_rva: 0x1000,
            start_rva,
            end_rva,
            pass: PassId::Addressing,
            rule_id: format!("rule-{id}"),
            description: "test".into(),
            orig_bytes: vec![0x90; orig_len],
            new_bytes: vec![0x90; new_len],
            orig_asm: "nop".into(),
            new_asm: "nop".into(),
            bytes_saved,
            cost_delta: Some(Zen2CostDelta {
                before: Zen2Cost {
                    critical_path_cycles: crit_before,
                    ..Zen2Cost::default()
                },
                after: Zen2Cost {
                    critical_path_cycles: crit_after,
                    ..Zen2Cost::default()
                },
            }),
            proof: Some(ProofEvidence {
                status,
                rule_id: format!("rule-{id}"),
                method: "test".into(),
                preconditions: Vec::new(),
                counterexample: None,
            }),
            excluded,
        }
    }

    #[test]
    fn select_non_overlapping_picks_optimal_weighted_set_and_counts_exclusions() {
        let mut exclusions = BTreeMap::new();
        let candidates = vec![
            // Rejected: not proven.
            make_cand(
                1,
                0x10,
                0x15,
                3,
                2.0,
                1.0,
                VerificationStatus::Unsupported,
                None,
            ),
            // Rejected: already excluded.
            make_cand(
                2,
                0x20,
                0x25,
                3,
                2.0,
                1.0,
                VerificationStatus::Proven,
                Some(ExclusionReason::FlagsLive),
            ),
            // Duplicate span [0x100, 0x110): id=4 has bigger latency win than id=3.
            make_cand(
                3,
                0x100,
                0x110,
                2,
                3.0,
                2.0,
                VerificationStatus::Proven,
                None,
            ),
            make_cand(
                4,
                0x100,
                0x110,
                1,
                5.0,
                2.0,
                VerificationStatus::Proven,
                None,
            ),
            // Overlapping pair: [0x108, 0x120) vs [0x100, 0x110) + [0x110, 0x120).
            // Combined [0x100, 0x110) + [0x110, 0x120) beats single [0x108, 0x120).
            make_cand(
                5,
                0x108,
                0x120,
                4,
                4.0,
                2.0,
                VerificationStatus::Proven,
                None,
            ),
            make_cand(
                6,
                0x110,
                0x120,
                2,
                4.0,
                2.0,
                VerificationStatus::Proven,
                None,
            ),
        ];

        let selected = select_non_overlapping(candidates, &mut exclusions);
        let ids: Vec<u64> = selected.iter().map(|c| c.id).collect();
        assert_eq!(ids, vec![4, 6]);
        assert_eq!(
            exclusions.get(ExclusionReason::InsufficientProof.as_str()),
            Some(&1)
        );
        assert_eq!(
            exclusions.get(ExclusionReason::FlagsLive.as_str()),
            Some(&1)
        );
        assert_eq!(exclusions.get("overlap-superseded"), Some(&2));
    }

    #[test]
    fn select_non_overlapping_prefers_macro_fusion_over_byte_savings() {
        let mut exclusions = BTreeMap::new();
        let mut fused = make_cand(
            10,
            0x200,
            0x210,
            0,
            2.0,
            2.0,
            VerificationStatus::Proven,
            None,
        );
        if let Some(d) = fused.cost_delta.as_mut() {
            d.after.macro_fused_pairs = 1;
        }
        let smaller = make_cand(
            11,
            0x200,
            0x210,
            4,
            2.0,
            2.0,
            VerificationStatus::Proven,
            None,
        );

        let selected = select_non_overlapping(vec![smaller, fused], &mut exclusions);
        assert_eq!(selected.len(), 1);
        assert_eq!(selected[0].id, 10);
    }
}
