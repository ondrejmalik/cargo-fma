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
use crate::optimize::cost::compare_sequences;
use crate::optimize::model::{
    Candidate, ExclusionReason, FunctionOptReport, OptMode, PassId, ProofEvidence,
    VerificationStatus,
};
use crate::optimize::rewrite::{
    emit_zen2_nops, encode_instructions, relocate_rip_relative, verify_nop_padding,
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
    let mut has_sched_interest = false;
    let mut has_superopt_interest = false;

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
            has_sched_interest = true;
            has_superopt_interest = true;
        }

        match instr.encoding() {
            EncodingKind::Legacy if is_simd_instruction(&instr) => {
                report.legacy_simd += 1;
                has_simd_or_vex = true;
                has_sched_interest = true;
                has_superopt_interest = true;
            }
            EncodingKind::VEX => {
                report.vex_simd += 1;
                has_simd_or_vex = true;
                has_sched_interest = true;
                has_superopt_interest = true;
            }
            EncodingKind::EVEX => {
                report.evex_simd += 1;
                has_simd_or_vex = true;
                has_sched_interest = true;
                has_superopt_interest = true;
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
            has_superopt_interest = true;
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
                has_superopt_interest = true;
            }
        }
        if !has_sched_interest && is_sched_interesting(&instr) {
            has_sched_interest = true;
        }
        if !has_superopt_interest && is_superopt_interesting(&instr) {
            has_superopt_interest = true;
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
        PassId::Schedule => report.instructions >= 3 && has_sched_interest,
        PassId::Superopt => report.instructions >= 2 && has_superopt_interest,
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
    let need_macro_dags = enabled_passes.contains(&PassId::MacroFusion) && has_jcc;
    let need_sched_dags = enabled_passes.contains(&PassId::Schedule)
        && report.instructions >= 3
        && has_sched_interest;
    let block_dags: Vec<BlockDag> = if need_macro_dags || need_sched_dags {
        block_insns
            .iter()
            .enumerate()
            .map(|(idx, b)| {
                let block_ok = cfg
                    .blocks
                    .get(idx)
                    .is_some_and(|blk| !blk.has_interior_target);
                let want_macro = need_macro_dags
                    && b.len() >= 3
                    && b.last()
                        .is_some_and(|i| i.flow_control == FlowControl::ConditionalBranch);
                let want_sched = need_sched_dags && block_ok && scheduling::block_needs_dag(b);
                if want_macro || want_sched {
                    BlockDag::build(b)
                } else {
                    BlockDag::default()
                }
            })
            .collect()
    } else {
        vec![BlockDag::default(); block_insns.len()]
    };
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

    let selected = select_non_overlapping(all_candidates, &mut report.exclusions);
    report.candidates = compact_block_patches(ctx, span, &cfg, &block_insns, selected);
    Ok(FunctionPassOutput {
        report,
        blocks: cfg.blocks.len() as u64,
        rdata_zero_loads,
    })
}

/// Coalesce multiple accepted shrinking patches within the same straight-line
/// basic block into a single contiguous patch with ONE optimal multi-byte NOP
/// pad (placed at the tail, or immediately before a glued `cmp`/`test`+`jcc`
/// macro-fusion pair).
///
/// This eliminates scattered intra-loop NOP pads that consume Zen 2 decode
/// slots, op-cache entries, and 32B fetch windows.
pub(crate) fn compact_block_patches(
    ctx: &PassContext<'_>,
    span: &FunctionSpan,
    cfg: &FunctionCfg,
    block_insns: &[Vec<MachineInsn>],
    selected: Vec<Candidate>,
) -> Vec<Candidate> {
    if selected.len() < 2 {
        return selected;
    }

    let image_base = ctx.image.image_base;
    let fn_rva = span.start_va.saturating_sub(image_base);

    // Map each selected candidate index to the unique basic block fully containing it.
    let mut by_block: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut handled = vec![false; selected.len()];

    for (block_id, block) in cfg.blocks.iter().enumerate() {
        let Some(insns) = block_insns.get(block_id) else {
            continue;
        };
        if insns.is_empty() || block.has_interior_target {
            continue;
        }
        let blk_start = insns[0].address;
        let blk_end = insns[insns.len() - 1]
            .address
            .saturating_add(u64::from(insns[insns.len() - 1].len));
        if ctx.targets.has_interior(blk_start, blk_end) {
            continue;
        }
        for (idx, cand) in selected.iter().enumerate() {
            if handled[idx] || cand.excluded.is_some() {
                continue;
            }
            let c_start = image_base.saturating_add(cand.start_rva);
            let c_end = image_base.saturating_add(cand.end_rva);
            if c_start >= blk_start && c_end <= blk_end {
                by_block.entry(block_id).or_default().push(idx);
            }
        }
    }

    let mut out = Vec::with_capacity(selected.len());
    let mut emitted_replacements: Vec<Candidate> = Vec::new();

    for (block_id, mut indices) in by_block {
        if indices.len() < 2 {
            continue;
        }
        let insns = &block_insns[block_id];
        indices.sort_by_key(|&i| (selected[i].start_rva, selected[i].end_rva));

        // Split into maximal intra-block runs not crossing unpatched control-flow or barriers.
        let mut run: Vec<usize> = vec![indices[0]];
        let mut flush_runs: Vec<Vec<usize>> = Vec::new();
        for &next_idx in &indices[1..] {
            let prev_idx = *run.last().expect("run non-empty");
            let prev_end = image_base.saturating_add(selected[prev_idx].end_rva);
            let next_start = image_base.saturating_add(selected[next_idx].start_rva);
            let gap_safe = next_start >= prev_end
                && insns
                    .iter()
                    .filter(|m| {
                        let m_end = m.address.saturating_add(u64::from(m.len));
                        m.address >= prev_end && m_end <= next_start
                    })
                    .all(|m| {
                        !m.instr.is_invalid()
                            && !m.is_barrier
                            && m.flow_control == FlowControl::Next
                    });
            if gap_safe {
                run.push(next_idx);
            } else {
                flush_runs.push(std::mem::take(&mut run));
                run.push(next_idx);
            }
        }
        if !run.is_empty() {
            flush_runs.push(run);
        }

        for sub_run in flush_runs {
            if sub_run.len() < 2 {
                continue;
            }
            let patches: Vec<&Candidate> = sub_run.iter().map(|&i| &selected[i]).collect();
            if let Some(compacted) = try_compact_run(ctx, fn_rva, insns, &patches) {
                for &i in &sub_run {
                    handled[i] = true;
                }
                emitted_replacements.push(compacted);
            }
        }
    }

    for (idx, cand) in selected.into_iter().enumerate() {
        if !handled[idx] {
            out.push(cand);
        }
    }
    out.extend(emitted_replacements);
    out.sort_by_key(|c| (c.start_rva, c.end_rva, c.id));
    out
}

fn try_compact_run(
    ctx: &PassContext<'_>,
    fn_rva: u64,
    block_insns: &[MachineInsn],
    patches: &[&Candidate],
) -> Option<Candidate> {
    let image_base = ctx.image.image_base;
    let patches_with_nops = patches
        .iter()
        .filter(|p| p.new_bytes.len() < p.orig_bytes.len())
        .count();
    if patches_with_nops < 2 {
        return None;
    }

    let span_start_va = image_base.saturating_add(patches.first()?.start_rva);
    let span_end_va = image_base.saturating_add(patches.last()?.end_rva);
    if span_end_va <= span_start_va || ctx.targets.has_interior(span_start_va, span_end_va) {
        return None;
    }

    // Collect instructions strictly inside [span_start_va, span_end_va) and verify alignment.
    let mut orig_bytes = Vec::new();
    let mut orig_insns = Vec::new();
    let mut packed_insns: Vec<Instruction> = Vec::new();
    let mut patch_cursor = 0usize;
    let mut span_idx = 0usize;
    let mut found_any = false;
    let mut last_block_idx = 0usize;

    while span_idx < block_insns.len() {
        let cur = &block_insns[span_idx];
        let cur_start = cur.address;
        let cur_end = cur_start.saturating_add(u64::from(cur.len));
        if cur_end <= span_start_va {
            span_idx += 1;
            continue;
        }
        if cur_start >= span_end_va {
            break;
        }
        if cur_start < span_start_va || cur_end > span_end_va || cur.instr.is_invalid() {
            return None;
        }
        found_any = true;
        last_block_idx = span_idx;

        if patch_cursor < patches.len() {
            let p = patches[patch_cursor];
            let p_start = image_base.saturating_add(p.start_rva);
            let p_end = image_base.saturating_add(p.end_rva);
            if cur_start == p_start {
                if p.excluded.is_some()
                    || p.orig_bytes.is_empty()
                    || p.new_bytes.len() > p.orig_bytes.len()
                    || !p
                        .proof
                        .as_ref()
                        .is_some_and(|pr| pr.status == VerificationStatus::Proven)
                {
                    return None;
                }
                // Consume all original block instructions covered by this patch.
                let mut patch_orig_len = 0usize;
                let mut patch_end_reached = false;
                while span_idx < block_insns.len() {
                    let m = &block_insns[span_idx];
                    let m_end = m.address.saturating_add(u64::from(m.len));
                    if m_end > p_end {
                        return None;
                    }
                    orig_bytes.extend_from_slice(&m.bytes);
                    orig_insns.push(m.instr);
                    patch_orig_len += m.bytes.len();
                    span_idx += 1;
                    if m_end == p_end {
                        patch_end_reached = true;
                        break;
                    }
                }
                if !patch_end_reached || patch_orig_len != p.orig_bytes.len() {
                    return None;
                }

                // Decode replacement bytes, stripping any embedded NOPs so all saved
                // bytes coalesce into a single optimal multi-byte NOP pad.
                if !p.new_bytes.is_empty() {
                    let mut dec = Decoder::with_ip(64, &p.new_bytes, p_start, DecoderOptions::NONE);
                    let mut consumed = 0usize;
                    while dec.can_decode() {
                        let repl = dec.decode();
                        if repl.is_invalid() {
                            return None;
                        }
                        consumed += repl.len();
                        if repl.mnemonic() == Mnemonic::Nop {
                            continue;
                        }
                        let is_last_of_span = p_end == span_end_va && !dec.can_decode();
                        if repl.flow_control() != FlowControl::Next
                            && !(is_last_of_span
                                && repl.flow_control() == FlowControl::ConditionalBranch)
                        {
                            return None;
                        }
                        packed_insns.push(repl);
                    }
                    if consumed != p.new_bytes.len() {
                        return None;
                    }
                }
                patch_cursor += 1;
                continue;
            }
        }

        // Unpatched middle instruction: keep in exact order, forbid calls/branches/barriers.
        if cur.is_barrier || cur.flow_control != FlowControl::Next {
            return None;
        }
        orig_bytes.extend_from_slice(&cur.bytes);
        orig_insns.push(cur.instr);
        packed_insns.push(cur.instr);
        span_idx += 1;
    }

    if !found_any || patch_cursor != patches.len() {
        return None;
    }
    let orig_len = orig_bytes.len();
    if orig_len as u64 != span_end_va - span_start_va {
        return None;
    }

    // Determine if a trailing macro-fusion pair must stay glued at the tail.
    let next_is_jcc = block_insns
        .get(last_block_idx + 1)
        .is_some_and(|m| m.flow_control == FlowControl::ConditionalBranch);
    let tail_keep = if packed_insns.len() >= 2
        && is_macro_fusible_alu(&packed_insns[packed_insns.len() - 2])
        && packed_insns[packed_insns.len() - 1].flow_control() == FlowControl::ConditionalBranch
    {
        2
    } else if packed_insns.last().is_some_and(is_macro_fusible_alu) && next_is_jcc {
        1
    } else {
        0
    };

    let head_count = packed_insns.len() - tail_keep;
    let head_reloc = relocate_insns_at(&packed_insns[..head_count], span_start_va).ok()?;
    let head_bytes = encode_instructions(&head_reloc, span_start_va).ok()?;

    let (new_bytes, repl_for_cost, pad_len, embedded_nop) = if tail_keep == 0 {
        if head_bytes.len() >= orig_len {
            return None;
        }
        let pad = orig_len - head_bytes.len();
        let nop_pad = emit_zen2_nops(pad);
        verify_nop_padding(&nop_pad).ok()?;
        (head_bytes, head_reloc, pad, false)
    } else {
        let tail_src = &packed_insns[head_count..];
        let (tail_reloc, tail_bytes) = encode_tail_at_end(tail_src, span_end_va)?;
        if head_bytes.len() + tail_bytes.len() >= orig_len {
            return None;
        }
        let pad = orig_len - head_bytes.len() - tail_bytes.len();
        let nop_pad = emit_zen2_nops(pad);
        verify_nop_padding(&nop_pad).ok()?;

        let mut combined = Vec::with_capacity(orig_len);
        combined.extend_from_slice(&head_bytes);
        combined.extend_from_slice(&nop_pad);
        combined.extend_from_slice(&tail_bytes);
        if combined.len() != orig_len {
            return None;
        }
        verify_compact_decodes(&combined, span_start_va)?;

        let mut full_insns = head_reloc;
        full_insns.extend(tail_reloc);
        (combined, full_insns, pad, true)
    };

    if new_bytes.len() > orig_len || pad_len == 0 {
        return None;
    }

    let delta = compare_sequences(&orig_insns, &repl_for_cost);
    if delta.after.macro_fused_pairs < delta.before.macro_fused_pairs {
        return None;
    }

    let mut unique_rules: Vec<String> = Vec::new();
    for p in patches {
        if !unique_rules.contains(&p.rule_id) {
            unique_rules.push(p.rule_id.clone());
        }
    }
    let rule_summary = if unique_rules.len() <= 3 {
        unique_rules.join("+")
    } else {
        format!(
            "{}+{}more",
            unique_rules[..2].join("+"),
            unique_rules.len() - 2
        )
    };
    let rule_id = format!("block-compact({rule_summary})");

    let mut preconditions = vec![
        "no-interior-branch-targets".into(),
        "no-crossed-calls-or-barriers".into(),
        format!("single-nop-pad-{pad_len}b"),
        "round-trip-encode-and-nop-verified".into(),
    ];
    if embedded_nop {
        preconditions.push("macro-fusion-tail-preserved".into());
    }
    preconditions.extend(unique_rules.into_iter().map(|r| format!("proven:{r}")));

    let proof = ProofEvidence {
        status: VerificationStatus::Proven,
        rule_id: rule_id.clone(),
        method: "composed-proven-patches".into(),
        preconditions,
        counterexample: None,
    };

    // Preserve the highest-benefit constituent pass for reporting consistency.
    let primary_pass = patches
        .iter()
        .max_by_key(|p| candidate_benefit_rank(p))
        .map(|p| p.pass)
        .unwrap_or(patches[0].pass);

    let orig_asm = format_compact_asm(&orig_insns);
    let new_asm = if embedded_nop {
        let mut dec = Decoder::with_ip(64, &new_bytes, span_start_va, DecoderOptions::NONE);
        let decoded: Vec<Instruction> =
            std::iter::from_fn(|| dec.can_decode().then(|| dec.decode())).collect();
        format_compact_asm(&decoded)
    } else {
        format_compact_asm(&repl_for_cost)
    };

    let bytes_saved = orig_len as i32 - new_bytes.len() as i32;
    let id = ctx
        .next_id
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Some(Candidate {
        id,
        function_rva: fn_rva,
        start_rva: span_start_va.saturating_sub(image_base),
        end_rva: span_end_va.saturating_sub(image_base),
        pass: primary_pass,
        rule_id,
        description: format!(
            "Compacted {} patches into 1 contiguous region with single {pad_len}B multi-byte NOP",
            patches.len()
        ),
        orig_bytes,
        new_bytes,
        orig_asm,
        new_asm,
        bytes_saved,
        cost_delta: Some(delta),
        proof: Some(proof),
        excluded: None,
    })
}

fn relocate_insns_at(insns: &[Instruction], start_va: u64) -> Result<Vec<Instruction>, String> {
    let mut out = Vec::with_capacity(insns.len());
    let mut cursor = start_va;
    for insn in insns {
        let moved = if insn.is_ip_rel_memory_operand() {
            relocate_rip_relative(insn, insn.ip(), cursor)?
        } else {
            *insn
        };
        let encoded = encode_instructions(&[moved], cursor)?;
        cursor = cursor
            .checked_add(encoded.len() as u64)
            .ok_or("instruction pointer overflow during compaction")?;
        out.push(moved);
    }
    Ok(out)
}

fn encode_tail_at_end(
    tail_src: &[Instruction],
    span_end_va: u64,
) -> Option<(Vec<Instruction>, Vec<u8>)> {
    let mut est_len = encode_instructions(tail_src, span_end_va).ok()?.len();
    for _ in 0..3 {
        let tail_start = span_end_va.checked_sub(est_len as u64)?;
        let reloc = relocate_insns_at(tail_src, tail_start).ok()?;
        let bytes = encode_instructions(&reloc, tail_start).ok()?;
        if bytes.len() == est_len {
            return Some((reloc, bytes));
        }
        est_len = bytes.len();
    }
    None
}

fn verify_compact_decodes(bytes: &[u8], start_va: u64) -> Option<()> {
    let mut dec = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut consumed = 0usize;
    while dec.can_decode() {
        let insn = dec.decode();
        if insn.is_invalid() {
            return None;
        }
        consumed += insn.len();
    }
    (consumed == bytes.len()).then_some(())
}

fn is_macro_fusible_alu(insn: &Instruction) -> bool {
    matches!(
        insn.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    ) && insn.op_count() == 2
        && !insn.is_ip_rel_memory_operand()
}

fn format_compact_asm(insns: &[Instruction]) -> String {
    use iced_x86::{Formatter, IntelFormatter};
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

fn is_sched_interesting(instr: &Instruction) -> bool {
    if matches!(
        instr.mnemonic(),
        Mnemonic::Imul
            | Mnemonic::Mul
            | Mnemonic::Idiv
            | Mnemonic::Div
            | Mnemonic::Lea
            | Mnemonic::Cmp
            | Mnemonic::Test
    ) {
        return true;
    }
    (0..instr.op_count()).any(|op| instr.op_kind(op) == OpKind::Memory)
}

fn is_superopt_interesting(instr: &Instruction) -> bool {
    match instr.mnemonic() {
        Mnemonic::Imul | Mnemonic::Shl | Mnemonic::Vzeroupper => true,
        Mnemonic::Cmp => instr.op_count() == 2 && instr.op1_kind() != OpKind::Register,
        Mnemonic::Mov => {
            instr.op_count() == 2
                && instr.op0_kind() == OpKind::Register
                && ((instr.op1_kind() == OpKind::Register
                    && instr.op0_register() == instr.op1_register())
                    || matches!(
                        instr.op1_kind(),
                        OpKind::Immediate8
                            | OpKind::Immediate16
                            | OpKind::Immediate32
                            | OpKind::Immediate64
                            | OpKind::Immediate8to16
                            | OpKind::Immediate8to32
                            | OpKind::Immediate8to64
                            | OpKind::Immediate32to64
                    ) && instr.immediate(1) == 0)
        }
        Mnemonic::Test => {
            instr.op_count() == 2
                && instr.op0_kind() == OpKind::Register
                && instr.op1_kind() == OpKind::Register
                && instr.op0_register() == instr.op1_register()
        }
        _ => false,
    }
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

    fn build_compact_fixture(
        start_va: u64,
        insns: &[Instruction],
        targets: WholeImageTargets,
    ) -> (FunctionSpan, FunctionCfg, Vec<Vec<MachineInsn>>) {
        let bytes = encode_instructions(insns, start_va).expect("encode fixture");
        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("compact_test".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, Some(&targets));
        let mut factory = InstructionInfoFactory::new();
        let (_flat, block_insns) = decode_machine_blocks(&cfg, &span, &mut factory);
        (span, cfg, block_insns)
    }

    fn make_proven_patch(
        id: u64,
        image_base: u64,
        start_va: u64,
        orig: &[Instruction],
        repl: &[Instruction],
        pass: PassId,
        rule_id: &str,
    ) -> Candidate {
        let orig_bytes = encode_instructions(orig, start_va).expect("encode orig");
        let new_bytes = encode_instructions(repl, start_va).expect("encode repl");
        let end_va = start_va + orig_bytes.len() as u64;
        let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
        Candidate {
            id,
            function_rva: start_va.saturating_sub(image_base),
            start_rva: start_va.saturating_sub(image_base),
            end_rva: end_va.saturating_sub(image_base),
            pass,
            rule_id: rule_id.into(),
            description: "proven patch".into(),
            orig_bytes,
            new_bytes,
            orig_asm: format_compact_asm(orig),
            new_asm: format_compact_asm(repl),
            bytes_saved,
            cost_delta: Some(compare_sequences(orig, repl)),
            proof: Some(ProofEvidence {
                status: VerificationStatus::Proven,
                rule_id: rule_id.into(),
                method: "test".into(),
                preconditions: Vec::new(),
                counterexample: None,
            }),
            excluded: None,
        }
    }

    #[test]
    fn compact_block_patches_coalesces_three_scattered_nops_into_one_trailing_nop() {
        use iced_x86::Code;

        let image = crate::audit::model::LoadedImage::default();
        let start_va = 0x1000u64;
        // Three 5-byte `mov r32, 0` (each shrinks to 2-byte `xor r32, r32`, saving 3B each)
        // separated by unpatched 3-byte `add r64, r64` instructions.
        let p1_orig = Instruction::with2(Code::Mov_r32_imm32, Register::EAX, 0u32).unwrap();
        let mid1 = Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap();
        let p2_orig = Instruction::with2(Code::Mov_r32_imm32, Register::ECX, 0u32).unwrap();
        let mid2 = Instruction::with2(Code::Add_r64_rm64, Register::R10, Register::R11).unwrap();
        let p3_orig = Instruction::with2(Code::Mov_r32_imm32, Register::EDX, 0u32).unwrap();
        let ret = Instruction::with(Code::Retnq);
        let insns = [p1_orig, mid1, p2_orig, mid2, p3_orig, ret];

        let targets = WholeImageTargets::default();
        let (span, cfg, block_insns) = build_compact_fixture(start_va, &insns, targets.clone());
        let b = &block_insns[0];

        let p1 = make_proven_patch(
            1,
            image.image_base,
            b[0].address,
            &[p1_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::EAX, Register::EAX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        let p2 = make_proven_patch(
            2,
            image.image_base,
            b[2].address,
            &[p2_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::ECX, Register::ECX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        let p3 = make_proven_patch(
            3,
            image.image_base,
            b[4].address,
            &[p3_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::EDX, Register::EDX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        assert_eq!(p1.bytes_saved, 3);
        assert_eq!(p2.bytes_saved, 3);
        assert_eq!(p3.bytes_saved, 3);

        let next_id = AtomicU64::new(100);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let compacted = compact_block_patches(&ctx, &span, &cfg, &block_insns, vec![p1, p2, p3]);
        assert_eq!(compacted.len(), 1, "expected 1 compacted patch");
        let c = &compacted[0];
        assert_eq!(c.bytes_saved, 9, "all three 3B savings should coalesce");
        assert_eq!(c.proof.as_ref().unwrap().status, VerificationStatus::Proven);

        // No NOPs inside the packed replacement body.
        let mut dec = Decoder::with_ip(64, &c.new_bytes, start_va, DecoderOptions::NONE);
        let body: Vec<Instruction> =
            std::iter::from_fn(|| dec.can_decode().then(|| dec.decode())).collect();
        assert_eq!(body.len(), 5);
        assert!(body.iter().all(|i| i.mnemonic() != Mnemonic::Nop));

        // Trailing padding is ONE single 9-byte multi-byte NOP instruction.
        let nop_pad = emit_zen2_nops(c.bytes_saved as usize);
        verify_nop_padding(&nop_pad).expect("valid NOP pad");
        let mut nop_dec = Decoder::new(64, &nop_pad, DecoderOptions::NONE);
        let nops: Vec<Instruction> =
            std::iter::from_fn(|| nop_dec.can_decode().then(|| nop_dec.decode())).collect();
        assert_eq!(nops.len(), 1, "expected 1 single multi-byte NOP");
        assert_eq!(nops[0].len(), 9);
    }

    #[test]
    fn compact_block_patches_preserves_macro_fusion_pair_adjacency() {
        use iced_x86::Code;

        let image = crate::audit::model::LoadedImage::default();
        let start_va = 0x2000u64;
        let p1_orig = Instruction::with2(Code::Mov_r32_imm32, Register::EAX, 0u32).unwrap();
        let mid = Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap();
        let cmp0 = Instruction::with2(Code::Cmp_rm64_imm8, Register::RCX, 0i32).unwrap();
        let jcc = Instruction::with_branch(Code::Je_rel8_64, start_va).unwrap();
        let insns = [p1_orig, mid, cmp0, jcc];

        let targets = WholeImageTargets::default();
        let (span, cfg, block_insns) = build_compact_fixture(start_va, &insns, targets.clone());
        let b = &block_insns[0];

        let p1 = make_proven_patch(
            1,
            image.image_base,
            b[0].address,
            &[p1_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::EAX, Register::EAX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        let p2 = make_proven_patch(
            2,
            image.image_base,
            b[2].address,
            &[cmp0],
            &[Instruction::with2(Code::Test_rm64_r64, Register::RCX, Register::RCX).unwrap()],
            PassId::Addressing,
            "addr-cmp-zero-to-test",
        );
        // Also test Case A where patch covers both cmp and jcc.
        let p2_pair = make_proven_patch(
            2,
            image.image_base,
            b[2].address,
            &[cmp0, jcc],
            &[
                Instruction::with2(Code::Test_rm64_r64, Register::RCX, Register::RCX).unwrap(),
                jcc,
            ],
            PassId::Addressing,
            "addr-cmp-zero-to-test",
        );

        let next_id = AtomicU64::new(200);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };

        // Case B: p2 ends at `cmp` right before unpatched `jcc`.
        let compacted_b =
            compact_block_patches(&ctx, &span, &cfg, &block_insns, vec![p1.clone(), p2]);
        assert_eq!(compacted_b.len(), 1);
        let mut dec_b = Decoder::with_ip(
            64,
            &compacted_b[0].new_bytes,
            start_va,
            DecoderOptions::NONE,
        );
        let seq_b: Vec<Instruction> =
            std::iter::from_fn(|| dec_b.can_decode().then(|| dec_b.decode())).collect();
        assert_eq!(seq_b.len(), 4, "expected [xor, add, single_nop, test]");
        assert_eq!(seq_b[2].mnemonic(), Mnemonic::Nop);
        assert_eq!(
            seq_b[3].mnemonic(),
            Mnemonic::Test,
            "test must stay glued right before jcc"
        );

        // Case A: p2 covers `[cmp, jcc]`.
        let compacted_a = compact_block_patches(&ctx, &span, &cfg, &block_insns, vec![p1, p2_pair]);
        assert_eq!(compacted_a.len(), 1);
        let mut dec_a = Decoder::with_ip(
            64,
            &compacted_a[0].new_bytes,
            start_va,
            DecoderOptions::NONE,
        );
        let seq_a: Vec<Instruction> =
            std::iter::from_fn(|| dec_a.can_decode().then(|| dec_a.decode())).collect();
        assert_eq!(seq_a.len(), 5, "expected [xor, add, single_nop, test, je]");
        assert_eq!(seq_a[2].mnemonic(), Mnemonic::Nop);
        assert_eq!(seq_a[3].mnemonic(), Mnemonic::Test);
        assert_eq!(seq_a[4].flow_control(), FlowControl::ConditionalBranch);
        assert_eq!(seq_a[4].near_branch64(), start_va);
    }

    #[test]
    fn compact_block_patches_skips_interior_target_and_does_not_cross_call() {
        use iced_x86::Code;

        let image = crate::audit::model::LoadedImage::default();
        let start_va = 0x3000u64;
        let p1_orig = Instruction::with2(Code::Mov_r32_imm32, Register::EAX, 0u32).unwrap();
        let p2_orig = Instruction::with2(Code::Mov_r32_imm32, Register::ECX, 0u32).unwrap();
        let call_i = Instruction::with_branch(Code::Call_rel32_64, 0x9000).unwrap();
        let p3_orig = Instruction::with2(Code::Mov_r32_imm32, Register::EDX, 0u32).unwrap();
        let insns = [p1_orig, p2_orig, call_i, p3_orig];

        // 1. Interior target blocks compaction completely.
        let tmp_targets = WholeImageTargets::default();
        let (span, cfg, block_insns) = build_compact_fixture(start_va, &insns, tmp_targets.clone());
        let b = &block_insns[0];
        let mut tset = std::collections::BTreeSet::new();
        tset.insert(b[1].address);
        let interior_targets = WholeImageTargets::from_targets(tset);

        let p1 = make_proven_patch(
            1,
            image.image_base,
            b[0].address,
            &[p1_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::EAX, Register::EAX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        let p2 = make_proven_patch(
            2,
            image.image_base,
            b[1].address,
            &[p2_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::ECX, Register::ECX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );
        let p3 = make_proven_patch(
            3,
            image.image_base,
            b[3].address,
            &[p3_orig],
            &[Instruction::with2(Code::Xor_r32_rm32, Register::EDX, Register::EDX).unwrap()],
            PassId::Zeroing,
            "mov-zero-to-xor32",
        );

        let next_id = AtomicU64::new(300);
        let ctx_interior = PassContext {
            image: &image,
            targets: &interior_targets,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let out_interior = compact_block_patches(
            &ctx_interior,
            &span,
            &cfg,
            &block_insns,
            vec![p1.clone(), p2.clone()],
        );
        assert_eq!(
            out_interior.len(),
            2,
            "must not compact with interior target"
        );

        // 2. Without interior targets, patches before `call` compact while `call` & p3 stay separate.
        let ctx_clean = PassContext {
            image: &image,
            targets: &tmp_targets,
            mode: OptMode::Strict,
            cpu: "znver2",
            budget_ms: None,
            next_id: &next_id,
        };
        let out_call =
            compact_block_patches(&ctx_clean, &span, &cfg, &block_insns, vec![p1, p2, p3]);
        assert_eq!(
            out_call.len(),
            2,
            "expected [compacted(p1,p2), untouched p3]"
        );
        assert!(out_call[0].end_rva <= b[2].address.saturating_sub(image.image_base));
        assert_eq!(
            out_call[1].start_rva,
            b[3].address.saturating_sub(image.image_base)
        );
    }
}
