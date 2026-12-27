//! Dependency-graph-respecting AMD Zen 2 basic-block list scheduler.
//!
//! Schedules straight-line basic blocks of 3..=64 instructions with no interior
//! branch targets. Strictly obeys every `BlockDag` edge (RAW, WAR, WAW, Memory,
//! Flags, Lane, Control, Exception, Barrier), keeps trailing macro-fusion pairs
//! (`cmp`/`test`/`sub`/`add`/`and` + `jcc`) glued together, relocates RIP-relative
//! operands safely, enforces non-growing code size, and accepts a new schedule
//! only when backed by `verify_candidate` or an exact DAG-permutation proof and
//! a Zen 2 cost improvement.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;

use iced_x86::{FlowControl, Formatter, Instruction, IntelFormatter, Mnemonic, OpKind};

use crate::audit::model::FunctionSpan;
use crate::optimize::analysis::{
    BlockDag, DepKind, FunctionCfg, FunctionLiveness, MachineInsn, MemAccessDir, gpr_info,
};
use crate::optimize::cost::{compare_sequences, zen2_profitable};
use crate::optimize::model::{
    Candidate, ExclusionReason, PassId, ProofEvidence, VerificationStatus, Zen2CostDelta,
};
use crate::optimize::passes::PassContext;
use crate::optimize::rewrite::{encode_instructions, relocate_rip_relative};
use crate::optimize::verify::{VerifyLiveness, verify_candidate};

const MIN_BLOCK_INSNS: usize = 3;
const MAX_BLOCK_INSNS: usize = 64;
const EPS: f64 = 1e-6;

/// Execution-pipe demand profile for a single instruction during Zen 2 list scheduling.
#[derive(Clone, Copy, Debug, Default)]
struct PipeDemand {
    latency: u32,
    alu: u8,
    agu_load: u8,
    agu_store: u8,
    fpu_mul: u8,
    fpu_add: u8,
    fpu_other: u8,
}

#[derive(Clone, Copy, Debug, Default)]
struct CycleResources {
    mops: u8,
    alu: u8,
    agu_load: u8,
    agu_store: u8,
    fpu_mul: u8,
    fpu_add: u8,
    fpu_total: u8,
}

impl CycleResources {
    fn can_issue(&self, d: PipeDemand) -> bool {
        let fpu_inc = d.fpu_mul + d.fpu_add + d.fpu_other;
        self.mops < 4
            && self.alu + d.alu <= 4
            && self.agu_load + d.agu_load <= 2
            && self.agu_store + d.agu_store <= 1
            && self.agu_load + self.agu_store + d.agu_load + d.agu_store <= 3
            && self.fpu_mul + d.fpu_mul <= 2
            && self.fpu_add + d.fpu_add <= 2
            && self.fpu_total + fpu_inc <= 4
    }

    fn record(&mut self, d: PipeDemand) {
        self.mops += 1;
        self.alu += d.alu;
        self.agu_load += d.agu_load;
        self.agu_store += d.agu_store;
        self.fpu_mul += d.fpu_mul;
        self.fpu_add += d.fpu_add;
        self.fpu_total += d.fpu_mul + d.fpu_add + d.fpu_other;
    }

    fn pressure_score(&self, d: PipeDemand) -> u8 {
        let mut score = 0u8;
        if d.agu_load > 0 {
            score += self.agu_load * 2;
        }
        if d.agu_store > 0 {
            score += self.agu_store * 3;
        }
        if d.fpu_mul > 0 {
            score += self.fpu_mul * 2;
        }
        if d.fpu_add > 0 {
            score += self.fpu_add * 2;
        }
        if d.alu > 0 {
            score += self.alu;
        }
        score
    }
}

/// Fast pre-filter returning `true` only when a basic block is eligible for
/// Zen 2 list scheduling and could plausibly benefit (has an instruction with
/// latency > 1, or a macro-fusible ALU separated from a trailing `jcc` by 1..=3 insns).
pub(crate) fn block_needs_dag(insns: &[MachineInsn]) -> bool {
    let n = insns.len();
    if !(MIN_BLOCK_INSNS..=MAX_BLOCK_INSNS).contains(&n) {
        return false;
    }
    let tail_pin = tail_pin_len(insns);
    let sched_len = n - tail_pin;
    if sched_len < 2 {
        return false;
    }
    // Never schedule across calls, indirect calls, branches, or barriers.
    if insns[..sched_len]
        .iter()
        .any(|i| i.is_barrier || i.flow_control != FlowControl::Next)
    {
        return false;
    }
    if insns[..sched_len]
        .iter()
        .any(|i| classify_pipe_demand(i).latency > 1)
    {
        return true;
    }
    // Check for a macro-fusible ALU separated from a trailing `jcc` by 1..=3 instructions.
    if insns[n - 1].flow_control == FlowControl::ConditionalBranch
        && !is_macro_fusible_alu(&insns[n - 2].instr)
    {
        let start = n.saturating_sub(5);
        return insns[start..n - 2]
            .iter()
            .any(|i| is_macro_fusible_alu(&i.instr));
    }
    false
}

fn tail_pin_len(insns: &[MachineInsn]) -> usize {
    let n = insns.len();
    if n >= 2
        && is_macro_fusible_alu(&insns[n - 2].instr)
        && insns[n - 1].flow_control == FlowControl::ConditionalBranch
    {
        2
    } else if n >= 1 && insns[n - 1].flow_control != FlowControl::Next {
        1
    } else {
        0
    }
}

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
    let function_rva = span.start_va.saturating_sub(ctx.image.image_base);
    let mut flat_insns_opt: Option<Vec<MachineInsn>> = None;

    for (block_id, block) in cfg.blocks.iter().enumerate() {
        let Some(insns) = block_insns.get(block_id) else {
            continue;
        };
        if !block_needs_dag(insns) {
            continue;
        }
        let Some(dag) = block_dags.get(block_id) else {
            continue;
        };
        let n = insns.len();
        if dag.insn_count != n {
            bump(&mut exclusions, ExclusionReason::InsufficientProof);
            continue;
        }
        let start_va = insns[0].address;
        let end_va = insns[n - 1].address.saturating_add(insns[n - 1].len as u64);
        if block.has_interior_target || ctx.targets.has_interior(start_va, end_va) {
            bump(&mut exclusions, ExclusionReason::InteriorTarget);
            continue;
        }

        // Preserve trailing control-flow instruction and any adjacent macro-fusion pair.
        let tail_pin = tail_pin_len(insns);
        let sched_len = n - tail_pin;
        if sched_len < 2 {
            continue;
        }

        let order = list_schedule_zen2(insns, dag, sched_len);
        if order.iter().enumerate().all(|(i, &idx)| i == idx) {
            continue;
        }
        if has_forbidden_reorder(insns, &order, sched_len) {
            bump(&mut exclusions, ExclusionReason::InsufficientProof);
            continue;
        }

        let orig_bytes: Vec<u8> = insns.iter().flat_map(|i| i.bytes.iter().copied()).collect();
        let orig_insns: Vec<Instruction> = insns.iter().map(|i| i.instr).collect();

        // Relocate any RIP-relative instructions to their new virtual addresses.
        let mut repl_insns = Vec::with_capacity(n);
        let mut cursor_ip = start_va;
        let mut reloc_ok = true;
        for &idx in &order {
            let src = &insns[idx];
            if src.instr.is_ip_rel_memory_operand() {
                match relocate_rip_relative(&src.instr, src.address, cursor_ip) {
                    Ok(moved) => {
                        cursor_ip = cursor_ip.saturating_add(moved.len() as u64);
                        repl_insns.push(moved);
                    }
                    Err(_) => {
                        reloc_ok = false;
                        break;
                    }
                }
            } else {
                cursor_ip = cursor_ip.saturating_add(u64::from(src.len));
                repl_insns.push(src.instr);
            }
        }
        if !reloc_ok {
            bump(&mut exclusions, ExclusionReason::RelocationProtected);
            continue;
        }

        let Ok(new_bytes) = encode_instructions(&repl_insns, start_va) else {
            bump(&mut exclusions, ExclusionReason::RelocationProtected);
            continue;
        };
        if new_bytes.len() > orig_bytes.len() {
            bump(&mut exclusions, ExclusionReason::SizeGrowth);
            continue;
        }

        // Reject schedules that break macro-fusion or introduce regressions.
        let delta = compare_sequences(&orig_insns, &repl_insns);
        if !is_schedule_profitable(&delta) {
            bump(&mut exclusions, ExclusionReason::NoZen2Gain);
            continue;
        }

        // Verify with symbolic verifier first; fall back to exact DAG-permutation proof
        // only when symbolic verifier reports `Unsupported`.
        let flat_insns = flat_insns_opt
            .get_or_insert_with(|| block_insns.iter().flat_map(|b| b.iter().cloned()).collect());
        let last_global = block.insn_range.start + n - 1;
        let live_after = liveness.live_after_insn(cfg, flat_insns, block_id, last_global);
        let live_gprs = gpr_live_mask(&live_after.gprs);
        let upper_zero = liveness.upper_known_zero_before_insn(
            cfg,
            flat_insns,
            block_id,
            block.insn_range.start,
        );
        let sym_proof = verify_candidate(
            &orig_insns,
            &repl_insns,
            ctx.mode,
            "zen2-list-schedule",
            VerifyLiveness {
                live_gprs,
                live_simd_lanes: &live_after.simd,
                live_flags: live_after.flags,
                orig_upper_known_zero: upper_zero,
            },
            false,
        );

        let proof = match sym_proof.status {
            VerificationStatus::Proven => sym_proof,
            VerificationStatus::Counterexample => {
                bump(&mut exclusions, ExclusionReason::InsufficientProof);
                continue;
            }
            _ => match verify_dag_permutation(insns, &order, dag, sched_len) {
                Some(dag_proof) => dag_proof,
                None => {
                    bump(&mut exclusions, ExclusionReason::InsufficientProof);
                    continue;
                }
            },
        };

        let id = ctx.next_id.fetch_add(1, Ordering::Relaxed);
        let bytes_saved = orig_bytes.len() as i32 - new_bytes.len() as i32;
        candidates.push(Candidate {
            id,
            function_rva,
            start_rva: start_va.saturating_sub(ctx.image.image_base),
            end_rva: end_va.saturating_sub(ctx.image.image_base),
            pass: PassId::Schedule,
            rule_id: "zen2-list-schedule".into(),
            description: format!(
                "Zen 2 list-schedule block ({n} insns): crit_path {:.1} -> {:.1} cyc",
                delta.before.critical_path_cycles, delta.after.critical_path_cycles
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

    (candidates, exclusions)
}

/// Returns `true` when the scheduled sequence strictly improves Zen 2 critical-path
/// latency or resource throughput/pressure without introducing any hard regression.
fn is_schedule_profitable(delta: &Zen2CostDelta) -> bool {
    let b = &delta.before;
    let a = &delta.after;
    if a.macro_fused_pairs < b.macro_fused_pairs
        || a.sse_avx_transitions > b.sse_avx_transitions
        || a.microcoded_ops > b.microcoded_ops
        || a.bytes > b.bytes
    {
        return false;
    }
    if a.critical_path_cycles + EPS < b.critical_path_cycles {
        return a.rthroughput <= b.rthroughput + EPS;
    }
    if a.critical_path_cycles <= b.critical_path_cycles + EPS {
        return a.rthroughput + EPS < b.rthroughput
            || a.macro_fused_pairs > b.macro_fused_pairs
            || zen2_profitable(delta);
    }
    false
}

/// Deterministic Zen 2 critical-path list scheduler for `insns[0..sched_len]`,
/// leaving any pinned tail instructions `[sched_len..insns.len()]` in exact order.
pub fn list_schedule_zen2(insns: &[MachineInsn], dag: &BlockDag, sched_len: usize) -> Vec<usize> {
    let n = insns.len();
    let demands: Vec<PipeDemand> = insns.iter().map(classify_pipe_demand).collect();

    let mut succs: Vec<Vec<(usize, u32)>> = vec![Vec::new(); sched_len];
    let mut in_deg: Vec<usize> = vec![0; sched_len];
    let mut is_ptr_chase: Vec<bool> = vec![false; sched_len];

    // Deduplicate parallel edges between the same pair while keeping the max latency.
    let mut max_edge_lat: BTreeMap<(usize, usize), u32> = BTreeMap::new();
    for edge in &dag.edges {
        if edge.from >= sched_len || edge.to >= sched_len || edge.from >= edge.to {
            continue;
        }
        let lat = edge_latency(
            &insns[edge.from],
            &insns[edge.to],
            edge.kind,
            demands[edge.from].latency,
        );
        let entry = max_edge_lat.entry((edge.from, edge.to)).or_insert(0);
        if lat > *entry {
            *entry = lat;
        }
        if edge.kind == DepKind::Raw
            && has_mem_load(&insns[edge.from])
            && feeds_mem_address(&insns[edge.from], &insns[edge.to])
        {
            is_ptr_chase[edge.from] = true;
        }
    }

    for (&(from, to), &lat) in &max_edge_lat {
        succs[from].push((to, lat));
        in_deg[to] += 1;
    }

    // Compute upward latency height (critical-path distance to block exit).
    let mut height = vec![0u32; sched_len];
    for i in (0..sched_len).rev() {
        let mut best_tail = 0u32;
        for &(to, lat) in &succs[i] {
            let cand = lat.saturating_add(height[to]);
            if cand > best_tail {
                best_tail = cand;
            }
        }
        height[i] = demands[i].latency.saturating_add(best_tail);
        if is_ptr_chase[i] {
            // Boost pointer-chase load-use chains so loads start early on Zen 2.
            height[i] = height[i].saturating_add(2);
        }
    }

    let mut ready: Vec<usize> = (0..sched_len).filter(|&i| in_deg[i] == 0).collect();
    let mut earliest = vec![0u32; sched_len];
    let mut order = Vec::with_capacity(n);
    let mut cycle = 0u32;
    let mut used = CycleResources::default();

    while order.len() < sched_len {
        let mut best_pos: Option<usize> = None;
        let mut best_key: Option<(u32, u32, u8, i16, usize)> = None;

        for (pos, &idx) in ready.iter().enumerate() {
            if earliest[idx] > cycle {
                continue;
            }
            if !used.can_issue(demands[idx]) {
                continue;
            }
            let h = height[idx];
            let chase = u8::from(is_ptr_chase[idx]);
            let pressure_neg = -(used.pressure_score(demands[idx]) as i16);
            // Higher height, pointer-chase loads, lower current pipe pressure, earlier orig index.
            let key = (
                h,
                demands[idx].latency,
                chase,
                pressure_neg,
                usize::MAX - idx,
            );
            if best_key.is_none_or(|cur| key > cur) {
                best_key = Some(key);
                best_pos = Some(pos);
            }
        }

        if let Some(pos) = best_pos {
            let idx = ready.swap_remove(pos);
            used.record(demands[idx]);
            order.push(idx);
            for &(to, lat) in &succs[idx] {
                let target_ready = cycle.saturating_add(lat);
                if target_ready > earliest[to] {
                    earliest[to] = target_ready;
                }
                in_deg[to] -= 1;
                if in_deg[to] == 0 {
                    ready.push(to);
                }
            }
        } else {
            // Advance to next cycle (jump directly when nothing is ready yet at `cycle`).
            let next_ready = ready
                .iter()
                .map(|&i| earliest[i])
                .min()
                .unwrap_or(cycle + 1);
            cycle = if used.mops > 0 {
                cycle.saturating_add(1)
            } else {
                next_ready.max(cycle.saturating_add(1))
            };
            used = CycleResources::default();
        }
    }

    order.extend(sched_len..n);
    order
}

fn has_forbidden_reorder(insns: &[MachineInsn], order: &[usize], sched_len: usize) -> bool {
    let n = insns.len();
    if order.len() != n || sched_len > n {
        return true;
    }
    let mut pos = vec![usize::MAX; n];
    for (new_idx, &orig_idx) in order.iter().enumerate() {
        if orig_idx >= n || pos[orig_idx] != usize::MAX {
            return true;
        }
        pos[orig_idx] = new_idx;
    }
    for (idx, &orig_idx) in order.iter().enumerate().skip(sched_len) {
        if orig_idx != idx {
            return true;
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if pos[i] > pos[j] {
                if insns[i].is_barrier || insns[j].is_barrier {
                    return true;
                }
                if insns[i].flow_control != FlowControl::Next
                    || insns[j].flow_control != FlowControl::Next
                {
                    return true;
                }
                if insns[i].may_trap && insns[j].may_trap {
                    return true;
                }
            }
        }
    }
    false
}

/// Exact fail-closed proof helper verifying that `order` is a legal DAG-respecting
/// permutation of `insns` that preserves all dependencies, barriers, traps, and tail pins.
pub fn verify_dag_permutation(
    insns: &[MachineInsn],
    order: &[usize],
    dag: &BlockDag,
    sched_len: usize,
) -> Option<ProofEvidence> {
    let n = insns.len();
    if dag.insn_count != n || order.len() != n || sched_len > n {
        return None;
    }

    let mut pos = vec![usize::MAX; n];
    for (new_idx, &orig_idx) in order.iter().enumerate() {
        if orig_idx >= n || pos[orig_idx] != usize::MAX {
            return None;
        }
        pos[orig_idx] = new_idx;
    }

    // Pinned tail instructions must remain in exact original slots.
    for (idx, &orig_idx) in order.iter().enumerate().skip(sched_len) {
        if orig_idx != idx {
            return None;
        }
    }

    // Every single BlockDag edge must remain strictly ordered.
    for edge in &dag.edges {
        if edge.from >= n || edge.to >= n {
            return None;
        }
        if pos[edge.from] >= pos[edge.to] {
            return None;
        }
    }

    // Belt-and-suspenders check: never swap across barriers, control flow, or trap pairs.
    for i in 0..n {
        for j in (i + 1)..n {
            if pos[i] > pos[j] {
                if insns[i].is_barrier || insns[j].is_barrier {
                    return None;
                }
                if insns[i].flow_control != FlowControl::Next
                    || insns[j].flow_control != FlowControl::Next
                {
                    return None;
                }
                if insns[i].may_trap && insns[j].may_trap {
                    return None;
                }
            }
        }
    }

    Some(ProofEvidence {
        status: VerificationStatus::Proven,
        rule_id: "zen2-list-schedule".into(),
        method: "dag-permutation-proof".into(),
        preconditions: vec![
            "no-interior-branch-targets".into(),
            "all-block-dag-edges-preserved".into(),
            "tail-macro-fusion-pinned".into(),
        ],
        counterexample: None,
    })
}

fn edge_latency(from: &MachineInsn, to: &MachineInsn, kind: DepKind, from_lat: u32) -> u32 {
    match kind {
        DepKind::Raw => from_lat.max(1),
        DepKind::Memory => {
            let from_store = from
                .mem_accesses
                .iter()
                .any(|m| matches!(m.dir, MemAccessDir::Write | MemAccessDir::ReadWrite));
            let to_load = has_mem_load(to);
            if from_store && to_load { 4 } else { 1 }
        }
        DepKind::War | DepKind::Waw => 0,
        DepKind::Flags
        | DepKind::Lane
        | DepKind::Control
        | DepKind::Exception
        | DepKind::Barrier => 1,
    }
}

fn has_mem_load(insn: &MachineInsn) -> bool {
    insn.mem_accesses
        .iter()
        .any(|m| matches!(m.dir, MemAccessDir::Read | MemAccessDir::ReadWrite))
}

fn feeds_mem_address(load: &MachineInsn, consumer: &MachineInsn) -> bool {
    if consumer.mem_accesses.is_empty() {
        return false;
    }
    for w in load
        .explicit_writes
        .iter()
        .chain(load.implicit_writes.iter())
    {
        let Some((w_gpr, _, _)) = gpr_info(w.reg) else {
            continue;
        };
        for m in &consumer.mem_accesses {
            if let Some((b_gpr, _, _)) = gpr_info(m.base)
                && b_gpr == w_gpr
            {
                return true;
            }
            if let Some((i_gpr, _, _)) = gpr_info(m.index)
                && i_gpr == w_gpr
            {
                return true;
            }
        }
    }
    false
}

fn classify_pipe_demand(insn: &MachineInsn) -> PipeDemand {
    let m = insn.instr.mnemonic();
    let has_load = has_mem_load(insn);
    let has_store = insn
        .mem_accesses
        .iter()
        .any(|a| matches!(a.dir, MemAccessDir::Write | MemAccessDir::ReadWrite));
    let complex_addr = insn.mem_accesses.iter().any(|a| {
        a.base != iced_x86::Register::None && a.index != iced_x86::Register::None && a.scale > 1
    });
    let is_vec = (0..insn.instr.op_count()).any(|i| {
        insn.instr.op_kind(i) == OpKind::Register && insn.instr.op_register(i).is_vector_register()
    });
    let load_lat = if has_load {
        let base = if is_vec { 5 } else { 4 };
        base + u32::from(complex_addr)
    } else {
        0
    };

    let agu_load = u8::from(has_load);
    let agu_store = u8::from(has_store);

    if insn.is_zero_idiom {
        return PipeDemand {
            latency: 0,
            ..PipeDemand::default()
        };
    }

    match m {
        Mnemonic::Vfmadd132ps
        | Mnemonic::Vfmadd213ps
        | Mnemonic::Vfmadd231ps
        | Mnemonic::Vfmadd132pd
        | Mnemonic::Vfmadd213pd
        | Mnemonic::Vfmadd231pd
        | Mnemonic::Vfmadd132ss
        | Mnemonic::Vfmadd213ss
        | Mnemonic::Vfmadd231ss
        | Mnemonic::Vfmadd132sd
        | Mnemonic::Vfmadd213sd
        | Mnemonic::Vfmadd231sd
        | Mnemonic::Vfmsub132ps
        | Mnemonic::Vfmsub213ps
        | Mnemonic::Vfmsub231ps
        | Mnemonic::Vfmsub132pd
        | Mnemonic::Vfmsub213pd
        | Mnemonic::Vfmsub231pd
        | Mnemonic::Vfmsub132ss
        | Mnemonic::Vfmsub213ss
        | Mnemonic::Vfmsub231ss
        | Mnemonic::Vfmsub132sd
        | Mnemonic::Vfmsub213sd
        | Mnemonic::Vfmsub231sd
        | Mnemonic::Vfnmadd132ps
        | Mnemonic::Vfnmadd213ps
        | Mnemonic::Vfnmadd231ps
        | Mnemonic::Vfnmadd132pd
        | Mnemonic::Vfnmadd213pd
        | Mnemonic::Vfnmadd231pd
        | Mnemonic::Vfnmsub132ps
        | Mnemonic::Vfnmsub213ps
        | Mnemonic::Vfnmsub231ps
        | Mnemonic::Vfnmsub132pd
        | Mnemonic::Vfnmsub213pd
        | Mnemonic::Vfnmsub231pd => PipeDemand {
            latency: 5 + load_lat,
            agu_load,
            agu_store,
            fpu_mul: 1,
            ..PipeDemand::default()
        },
        Mnemonic::Mulps
        | Mnemonic::Mulpd
        | Mnemonic::Mulss
        | Mnemonic::Mulsd
        | Mnemonic::Vmulps
        | Mnemonic::Vmulpd
        | Mnemonic::Vmulss
        | Mnemonic::Vmulsd => PipeDemand {
            latency: 4 + load_lat,
            agu_load,
            agu_store,
            fpu_mul: 1,
            ..PipeDemand::default()
        },
        Mnemonic::Addps
        | Mnemonic::Addpd
        | Mnemonic::Addss
        | Mnemonic::Addsd
        | Mnemonic::Subps
        | Mnemonic::Subpd
        | Mnemonic::Subss
        | Mnemonic::Subsd
        | Mnemonic::Vaddps
        | Mnemonic::Vaddpd
        | Mnemonic::Vaddss
        | Mnemonic::Vaddsd
        | Mnemonic::Vsubps
        | Mnemonic::Vsubpd
        | Mnemonic::Vsubss
        | Mnemonic::Vsubsd => PipeDemand {
            latency: 3 + load_lat,
            agu_load,
            agu_store,
            fpu_add: 1,
            ..PipeDemand::default()
        },
        Mnemonic::Divps
        | Mnemonic::Divpd
        | Mnemonic::Divss
        | Mnemonic::Divsd
        | Mnemonic::Vdivps
        | Mnemonic::Vdivpd
        | Mnemonic::Vdivss
        | Mnemonic::Vdivsd
        | Mnemonic::Sqrtps
        | Mnemonic::Sqrtpd
        | Mnemonic::Sqrtss
        | Mnemonic::Sqrtsd
        | Mnemonic::Vsqrtps
        | Mnemonic::Vsqrtpd
        | Mnemonic::Vsqrtss
        | Mnemonic::Vsqrtsd => PipeDemand {
            latency: 14 + load_lat,
            agu_load,
            agu_store,
            fpu_mul: 1,
            ..PipeDemand::default()
        },
        Mnemonic::Haddps
        | Mnemonic::Haddpd
        | Mnemonic::Vhaddps
        | Mnemonic::Vhaddpd
        | Mnemonic::Hsubps
        | Mnemonic::Hsubpd
        | Mnemonic::Vhsubps
        | Mnemonic::Vhsubpd => PipeDemand {
            latency: 7 + load_lat,
            agu_load,
            agu_store,
            fpu_add: 1,
            fpu_other: 1,
            ..PipeDemand::default()
        },
        Mnemonic::Imul | Mnemonic::Mul => PipeDemand {
            latency: 3 + load_lat,
            alu: 1,
            agu_load,
            agu_store,
            ..PipeDemand::default()
        },
        Mnemonic::Idiv | Mnemonic::Div => PipeDemand {
            latency: 20 + load_lat,
            alu: 2,
            agu_load,
            agu_store,
            ..PipeDemand::default()
        },
        Mnemonic::Mov if !has_load && !has_store => PipeDemand {
            latency: 0,
            ..PipeDemand::default()
        },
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
            if !has_load && !has_store =>
        {
            PipeDemand {
                latency: 0,
                ..PipeDemand::default()
            }
        }
        Mnemonic::Lea => PipeDemand {
            latency: 1 + u32::from(complex_addr),
            alu: 1,
            ..PipeDemand::default()
        },
        _ if is_vec => PipeDemand {
            latency: 1 + load_lat,
            agu_load,
            agu_store,
            fpu_other: 1,
            ..PipeDemand::default()
        },
        _ => PipeDemand {
            latency: if has_load { load_lat } else { 1 },
            alu: u8::from(!has_load || !matches!(m, Mnemonic::Mov)),
            agu_load,
            agu_store,
            ..PipeDemand::default()
        },
    }
}

fn is_macro_fusible_alu(insn: &Instruction) -> bool {
    matches!(
        insn.mnemonic(),
        Mnemonic::Cmp | Mnemonic::Test | Mnemonic::Sub | Mnemonic::Add | Mnemonic::And
    ) && insn.op_count() == 2
        && !insn.is_ip_rel_memory_operand()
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
    use iced_x86::{Code, InstructionInfoFactory, MemoryOperand, Register};
    use std::sync::atomic::AtomicU64;

    fn decode_block(insns: &[Instruction], start_va: u64) -> (Vec<u8>, Vec<MachineInsn>, BlockDag) {
        let bytes = encode_instructions(insns, start_va).expect("encode test block");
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
        let dag = BlockDag::build(&machine);
        (bytes, machine, dag)
    }

    #[test]
    fn list_scheduler_prioritizes_long_latency_load_and_preserves_dag() {
        let start_va = 0x1000;
        // Independent short ALU op first, followed by independent load-use chain.
        let mem = MemoryOperand::with_base(Register::RDX);
        let insns = [
            Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, mem).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RAX).unwrap(),
        ];
        let (_bytes, machine, dag) = decode_block(&insns, start_va);
        let order = list_schedule_zen2(&machine, &dag, machine.len());
        // The load (1) must be scheduled before its consumer (2) and before the short add (0).
        assert_eq!(order[0], 1);
        let pos_load = order.iter().position(|&x| x == 1).unwrap();
        let pos_use = order.iter().position(|&x| x == 2).unwrap();
        assert!(pos_load < pos_use);
        assert!(verify_dag_permutation(&machine, &order, &dag, machine.len()).is_some());
    }

    #[test]
    fn list_scheduler_pins_macro_fusion_tail_pair() {
        let start_va = 0x2000;
        let mem = MemoryOperand::with_base(Register::RDX);
        let insns = [
            Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, mem).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RAX).unwrap(),
            Instruction::with2(Code::Test_rm64_r64, Register::RSI, Register::RSI).unwrap(),
            Instruction::with_branch(Code::Je_rel8_64, start_va + 0x40).unwrap(),
        ];
        let (bytes, machine, dag) = decode_block(&insns, start_va);
        let order = list_schedule_zen2(&machine, &dag, machine.len() - 2);
        assert_eq!(
            &order[3..],
            &[3, 4],
            "macro-fusion pair must remain glued at tail"
        );
        assert!(verify_dag_permutation(&machine, &order, &dag, machine.len() - 2).is_some());

        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("test_fn".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, None);
        let liveness = analyze_function_liveness(&cfg, &machine, CallAbi::Win64);
        let image = LoadedImage::default();
        let targets = WholeImageTargets::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (_cands, _excl) = run(&ctx, &span, &cfg, &liveness, &[machine], &[dag]);
    }

    #[test]
    fn dag_permutation_proof_rejects_violated_raw_edge_and_tail_move() {
        let start_va = 0x3000;
        let insns = [
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, Register::RBX).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RAX).unwrap(),
            Instruction::with(Code::Retnq),
        ];
        let (_bytes, machine, dag) = decode_block(&insns, start_va);
        // Reversing 0 and 1 violates RAW edge.
        assert!(verify_dag_permutation(&machine, &[1, 0, 2], &dag, 2).is_none());
        // Moving pinned ret violates tail pin.
        assert!(verify_dag_permutation(&machine, &[2, 0, 1], &dag, 2).is_none());
        // Identity is valid.
        assert!(verify_dag_permutation(&machine, &[0, 1, 2], &dag, 2).is_some());
    }

    #[test]
    fn scheduler_rejects_block_with_interior_target() {
        let start_va = 0x4000;
        let mem = MemoryOperand::with_base(Register::RDX);
        let insns = [
            Instruction::with2(Code::Add_r64_rm64, Register::R8, Register::R9).unwrap(),
            Instruction::with2(Code::Mov_r64_rm64, Register::RAX, mem).unwrap(),
            Instruction::with2(Code::Add_r64_rm64, Register::RCX, Register::RAX).unwrap(),
        ];
        let (bytes, machine, dag) = decode_block(&insns, start_va);
        let interior = start_va + insns[0].len() as u64;
        let interior = if interior == start_va {
            start_va + machine[0].len as u64
        } else {
            interior
        };
        let mut target_set = std::collections::BTreeSet::new();
        target_set.insert(interior);
        let targets = WholeImageTargets::from_targets(target_set);

        let span = FunctionSpan {
            start_va,
            end_va: start_va + bytes.len() as u64,
            bytes,
            raw_name: Some("interior_fn".into()),
            ..FunctionSpan::default()
        };
        let cfg = FunctionCfg::build(&span, Some(&targets));
        let liveness = analyze_function_liveness(&cfg, &machine, CallAbi::Win64);
        let image = LoadedImage::default();
        let next_id = AtomicU64::new(1);
        let ctx = PassContext {
            image: &image,
            targets: &targets,
            mode: OptMode::Strict,
            budget_ms: None,
            next_id: &next_id,
        };
        let (cands, excl) = run(&ctx, &span, &cfg, &liveness, &[machine], &[dag]);
        assert!(cands.is_empty());
        assert!(excl.contains_key(ExclusionReason::InteriorTarget.as_str()));
    }
}
