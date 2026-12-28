//! Lane-aware backward CFG liveness and forward SIMD upper-lane state tracking.

use std::collections::BTreeSet;

use iced_x86::{FlowControl, Mnemonic, OpKind, Register};
use serde::{Deserialize, Serialize};

use crate::audit::model::{BinaryFormat, CallAbi};

use super::cfg::FunctionCfg;
use super::dependencies::{
    BYTE_MASK_64, EFLAGS_ARITH_MASK, LANE_0_32, LANE_32_64, LANE_64_128, LANE_128_256,
    LANE_256_512, LANE_ALL_512, LANE_LOW_64, LANE_LOW_128, LANE_UPPER_ALL, MachineInsn,
    MemAccessDir, SimdLaneBehavior, gpr_info, vec_info,
};

pub const NUM_GPRS: usize = 16;
pub const NUM_SIMD: usize = 16;
pub const NUM_LANES: usize = 5;

/// Ordered lane buckets matching `LANE_0_32` .. `LANE_256_512`.
pub const LANE_MASKS: [u8; NUM_LANES] = [
    LANE_0_32,
    LANE_32_64,
    LANE_64_128,
    LANE_128_256,
    LANE_256_512,
];

/// Abstract state of an architectural SIMD lane.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum LaneState {
    #[default]
    Unknown,
    KnownZero,
    Preserved,
    Dead,
    Live,
}

impl LaneState {
    /// Conservative lattice join across incoming CFG edges.
    pub const fn join(self, other: Self) -> Self {
        if self as u8 == other as u8 {
            return self;
        }
        match (self, other) {
            (Self::Dead, x) | (x, Self::Dead) => x,
            (Self::Live, _) | (_, Self::Live) => Self::Live,
            _ => Self::Unknown,
        }
    }
}

/// Fixed-offset stack slot tracked for conservative liveness.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
pub struct StackSlotKey {
    pub is_rbp: bool,
    pub offset: i64,
    pub size: u8,
}

impl StackSlotKey {
    pub const fn overlaps(self, other: Self) -> bool {
        if self.is_rbp != other.is_rbp {
            return false;
        }
        let a_end = self.offset.saturating_add(self.size as i64);
        let b_end = other.offset.saturating_add(other.size as i64);
        !(a_end <= other.offset || b_end <= self.offset)
    }

    pub const fn covers(self, other: Self) -> bool {
        if self.is_rbp != other.is_rbp {
            return false;
        }
        let a_end = self.offset.saturating_add(self.size as i64);
        let b_end = other.offset.saturating_add(other.size as i64);
        self.offset <= other.offset && a_end >= b_end
    }
}

/// Exact register/flag/stack liveness snapshot at a program point.
#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
pub struct RegState {
    /// Byte liveness bitmask per GPR (`0..16`, `0xFF` = all 64 bits live).
    pub gprs: [u8; NUM_GPRS],
    /// SIMD lane liveness bitmask per vector reg (`0..16`).
    pub simd: [u8; NUM_SIMD],
    /// Live EFLAGS bitmask.
    pub flags: u32,
    /// Conservatively live fixed-offset `RSP`/`RBP` stack slots.
    pub stack_slots: BTreeSet<StackSlotKey>,
}

impl RegState {
    pub fn empty() -> Self {
        Self::default()
    }

    pub fn all_live() -> Self {
        Self {
            gprs: [BYTE_MASK_64; NUM_GPRS],
            simd: [LANE_ALL_512; NUM_SIMD],
            flags: EFLAGS_ARITH_MASK,
            stack_slots: BTreeSet::new(),
        }
    }

    pub fn merge_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.gprs.iter_mut().zip(&other.gprs) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        for (dst, &src) in self.simd.iter_mut().zip(&other.simd) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        let next_flags = self.flags | other.flags;
        if next_flags != self.flags {
            self.flags = next_flags;
            changed = true;
        }
        for &slot in &other.stack_slots {
            if self.stack_slots.insert(slot) {
                changed = true;
            }
        }
        changed
    }

    pub const fn is_gpr_live(&self, idx: u8, byte_mask: u8) -> bool {
        (idx as usize) < NUM_GPRS && (self.gprs[idx as usize] & byte_mask) != 0
    }

    pub const fn is_simd_lane_live(&self, idx: u8, lane_mask: u8) -> bool {
        (idx as usize) < NUM_SIMD && (self.simd[idx as usize] & lane_mask) != 0
    }

    pub const fn is_upper_lanes_live(&self, idx: u8) -> bool {
        self.is_simd_lane_live(idx, LANE_UPPER_ALL)
    }

    #[cfg(test)]
    pub const fn is_flag_live(&self, flag_mask: u32) -> bool {
        (self.flags & flag_mask) != 0
    }
}

/// Forward lane-state snapshot across all 16 vector registers × 5 lane buckets.
pub type LaneStateTable = [[LaneState; NUM_LANES]; NUM_SIMD];

/// Entry/exit backward liveness and forward lane-state facts for one basic block.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct BlockLiveness {
    pub live_in: RegState,
    pub live_out: RegState,
    pub lane_state_in: LaneStateTable,
    pub lane_state_out: LaneStateTable,
}

/// Whole-function liveness and upper-lane state summary.
#[derive(Clone, Debug)]
pub struct FunctionLiveness {
    pub abi: CallAbi,
    pub blocks: Vec<BlockLiveness>,
}

impl FunctionLiveness {
    /// Returns a 16-bit mask of vector registers whose upper lanes are proven zero
    /// immediately BEFORE `insns[insn_idx]` in `block_id`.
    pub fn upper_known_zero_before_insn(
        &self,
        cfg: &FunctionCfg,
        insns: &[MachineInsn],
        block_id: usize,
        global_insn_idx: usize,
    ) -> u16 {
        let table = self.lane_state_before_insn(cfg, insns, block_id, global_insn_idx);
        let mut mask = 0u16;
        for reg_idx in 0..NUM_SIMD as u8 {
            if upper_known_zero_in_table(&table, reg_idx) {
                mask |= 1u16 << reg_idx;
            }
        }
        mask
    }

    /// Computes forward lane state immediately BEFORE `insns[global_insn_idx]`
    /// inside `block_id`.
    pub fn lane_state_before_insn(
        &self,
        cfg: &FunctionCfg,
        insns: &[MachineInsn],
        block_id: usize,
        global_insn_idx: usize,
    ) -> LaneStateTable {
        let Some(blk_live) = self.blocks.get(block_id) else {
            return [[LaneState::Unknown; NUM_LANES]; NUM_SIMD];
        };
        let mut state = blk_live.lane_state_in;
        let range = &cfg.blocks[block_id].insn_range;
        let end = global_insn_idx.min(range.end);
        for insn in &insns[range.start..end] {
            transfer_lane_state_forward(&mut state, insn, self.abi);
        }
        state
    }

    /// Computes backward live state immediately AFTER `insns[global_insn_idx]`
    /// inside `block_id`.
    pub fn live_after_insn(
        &self,
        cfg: &FunctionCfg,
        insns: &[MachineInsn],
        block_id: usize,
        global_insn_idx: usize,
    ) -> RegState {
        let Some(blk_live) = self.blocks.get(block_id) else {
            return RegState::all_live();
        };
        let mut state = blk_live.live_out.clone();
        let range = &cfg.blocks[block_id].insn_range;
        let stop = global_insn_idx.saturating_add(1).max(range.start);
        for insn in insns[stop..range.end].iter().rev() {
            transfer_liveness_backward(&mut state, insn, self.abi);
        }
        state
    }
}

pub fn upper_known_zero_in_table(table: &LaneStateTable, reg_idx: u8) -> bool {
    let idx = reg_idx as usize;
    if idx >= NUM_SIMD {
        return false;
    }
    table[idx][3] == LaneState::KnownZero && table[idx][4] == LaneState::KnownZero
}

/// Most unit fixtures model PE64 code without building a LoadedImage.
#[cfg(test)]
pub fn analyze_function_liveness(
    cfg: &FunctionCfg,
    insns: &[MachineInsn],
    abi: CallAbi,
) -> FunctionLiveness {
    analyze_image_liveness(cfg, insns, abi, BinaryFormat::Pe64)
}

fn uses_wide_state(insn: &MachineInsn) -> bool {
    // iced reports the implicit high-bit clear of a VEX.128 destination as a
    // full-register write. Only the explicit XMM result carries data there.
    let wide = |reg: Register| reg.is_ymm() || reg.is_zmm();
    insn.instr.is_invalid()
        || insn.instr.is_save_restore_instruction()
        || insn.all_reads().any(|r| wide(r.reg))
        || insn.explicit_writes.iter().any(|w| wide(w.reg))
        || (!matches!(insn.simd_lane_behavior, SimdLaneBehavior::ZeroUpper { .. })
            && insn.implicit_writes.iter().any(|w| wide(w.reg)))
}

/// Analyze backward liveness and forward SIMD lane state across a function CFG.
pub fn analyze_image_liveness(
    cfg: &FunctionCfg,
    insns: &[MachineInsn],
    abi: CallAbi,
    format: BinaryFormat,
) -> FunctionLiveness {
    let num_blocks = cfg.blocks.len();
    let mut blocks = vec![BlockLiveness::default(); num_blocks];

    // Win64 returns and call arguments already generate only low-128 uses.
    // Indirect calls, jump tables and tail exits also feed the unknown-edge
    // seed into the CFG. If no instruction anywhere in the function observes
    // wide state, that seed is the only remaining source of upper liveness.
    // Volatility makes those bits dead, never known zero.
    let mut unknown_exit = RegState::all_live();
    if format == BinaryFormat::Pe64 && abi == CallAbi::Win64 && !insns.iter().any(uses_wide_state) {
        unknown_exit.simd.fill(LANE_LOW_128);
    }

    // --- Pass 1: Backward liveness fixed point ---
    // Cover ALL blocks (not just `rpo()`) so unreachable / jump-table target blocks
    // propagate exit liveness properly instead of staying `RegState::empty()`.
    let rpo = cfg.rpo();
    let mut seen_bwd = vec![false; num_blocks];
    let mut bwd_order = Vec::with_capacity(num_blocks);
    for &block_id in rpo.iter().rev() {
        if block_id < num_blocks && !seen_bwd[block_id] {
            seen_bwd[block_id] = true;
            bwd_order.push(block_id);
        }
    }
    for block_id in (0..num_blocks).rev() {
        if !seen_bwd[block_id] {
            bwd_order.push(block_id);
        }
    }

    for block in &cfg.blocks {
        if block.is_return {
            blocks[block.id].live_out = abi_return_live_out(abi);
        } else if block.succs.is_empty() || block.has_unknown_cf {
            blocks[block.id].live_out = unknown_exit.clone();
        }
    }

    let mut changed = true;
    let mut iterations = 0usize;
    let max_iterations = (num_blocks.saturating_mul(16)).max(32);

    while changed && iterations < max_iterations {
        changed = false;
        iterations += 1;

        for &block_id in &bwd_order {
            let block = &cfg.blocks[block_id];
            let mut out = if block.is_return {
                abi_return_live_out(abi)
            } else if block.succs.is_empty() {
                unknown_exit.clone()
            } else {
                RegState::empty()
            };

            for &succ in &block.succs {
                out.merge_from(&blocks[succ].live_in);
            }
            if block.has_unknown_cf && !block.is_return {
                out.merge_from(&unknown_exit);
            }

            let mut cur = out.clone();
            let range = &block.insn_range;
            for insn in insns[range.start..range.end].iter().rev() {
                transfer_liveness_backward(&mut cur, insn, abi);
            }

            if out != blocks[block_id].live_out {
                blocks[block_id].live_out = out;
                changed = true;
            }
            if cur != blocks[block_id].live_in {
                blocks[block_id].live_in = cur;
                changed = true;
            }
        }
    }

    // --- Pass 2: Forward SIMD lane-state fixed point ---
    let mut visited = vec![false; num_blocks];
    if num_blocks > 0 {
        blocks[0].lane_state_in = [[LaneState::Unknown; NUM_LANES]; NUM_SIMD];
        visited[0] = true;
    }

    let mut fwd_changed = true;
    let mut fwd_iters = 0usize;
    while fwd_changed && fwd_iters < max_iterations {
        fwd_changed = false;
        fwd_iters += 1;

        for &block_id in &rpo {
            let block = &cfg.blocks[block_id];
            let in_state = if block.is_entry {
                [[LaneState::Unknown; NUM_LANES]; NUM_SIMD]
            } else {
                let mut acc: Option<LaneStateTable> = None;
                for &pred in &block.preds {
                    if !visited[pred] {
                        continue;
                    }
                    acc = Some(match acc {
                        None => blocks[pred].lane_state_out,
                        Some(mut cur) => {
                            join_lane_tables(&mut cur, &blocks[pred].lane_state_out);
                            cur
                        }
                    });
                }
                acc.unwrap_or([[LaneState::Unknown; NUM_LANES]; NUM_SIMD])
            };

            let mut out_state = in_state;
            let range = &block.insn_range;
            for insn in &insns[range.start..range.end] {
                transfer_lane_state_forward(&mut out_state, insn, abi);
            }

            if !visited[block_id] || in_state != blocks[block_id].lane_state_in {
                blocks[block_id].lane_state_in = in_state;
                fwd_changed = true;
            }
            if !visited[block_id] || out_state != blocks[block_id].lane_state_out {
                blocks[block_id].lane_state_out = out_state;
                fwd_changed = true;
            }
            visited[block_id] = true;
        }
    }

    FunctionLiveness { abi, blocks }
}

fn join_lane_tables(dst: &mut LaneStateTable, src: &LaneStateTable) {
    for r in 0..NUM_SIMD {
        for l in 0..NUM_LANES {
            dst[r][l] = dst[r][l].join(src[r][l]);
        }
    }
}

fn abi_return_live_out(abi: CallAbi) -> RegState {
    let mut state = RegState::empty();
    match abi {
        CallAbi::Win64 => {
            // Return reg + non-volatile GPRs + RSP.
            for idx in [0, 3, 4, 5, 6, 7, 12, 13, 14, 15] {
                state.gprs[idx] = BYTE_MASK_64;
            }
            // XMM0 (return) + XMM6..XMM15 low-128 NV.
            state.simd[0] = LANE_LOW_128;
            for slot in &mut state.simd[6..NUM_SIMD] {
                *slot = LANE_LOW_128;
            }
        }
        CallAbi::SysV => {
            // Return regs RAX/RDX + callee-saved RBX/RSP/RBP/R12..R15.
            for idx in [0, 2, 3, 4, 5, 12, 13, 14, 15] {
                state.gprs[idx] = BYTE_MASK_64;
            }
            // XMM0..XMM1 return values (low 128).
            state.simd[0] = LANE_LOW_128;
            state.simd[1] = LANE_LOW_128;
        }
        CallAbi::Unknown => {
            state = RegState::all_live();
        }
    }
    state
}

/// Backward transfer function for a single instruction.
pub fn transfer_liveness_backward(state: &mut RegState, insn: &MachineInsn, abi: CallAbi) {
    if insn.instr.is_invalid() {
        state.merge_from(&RegState::all_live());
        state.stack_slots.clear();
        return;
    }

    if matches!(
        insn.flow_control,
        FlowControl::Call | FlowControl::IndirectCall
    ) {
        apply_call_backward(state, abi);
        // Call reads its target operand (e.g. indirect `call rax`).
        for r in insn.all_reads() {
            if let Some((idx, mask, _)) = gpr_info(r.reg)
                && (idx as usize) < NUM_GPRS
            {
                state.gprs[idx as usize] |= mask;
            }
        }
        return;
    }

    // 1. EFLAGS transfer: kill written/undefined, then gen read.
    let killed_flags = insn.flags_write | insn.flags_undef;
    state.flags = (state.flags & !killed_flags) | insn.flags_read;

    // 2. Handle vzeroupper / vzeroall directly.
    match insn.simd_lane_behavior {
        SimdLaneBehavior::ZeroUpperAll => {
            for simd in &mut state.simd {
                *simd &= !LANE_UPPER_ALL;
            }
            return;
        }
        SimdLaneBehavior::ZeroAll => {
            state.simd = [0; NUM_SIMD];
            return;
        }
        _ => {}
    }

    // 3. Handle register zero idioms: they define their dst without reading it.
    if insn.is_zero_idiom
        && let Some(dst) = insn.explicit_writes.first()
        && !dst.is_cond_write
    {
        if let Some((idx, _, zext)) = gpr_info(dst.reg)
            && (idx as usize) < NUM_GPRS
        {
            state.gprs[idx as usize] &= if zext { 0 } else { !dst.byte_mask };
            return;
        }
        if let Some((idx, _)) = vec_info(dst.reg)
            && (idx as usize) < NUM_SIMD
        {
            match insn.simd_lane_behavior {
                SimdLaneBehavior::PreserveUpper { written_lanes, .. } => {
                    state.simd[idx as usize] &= !written_lanes;
                }
                SimdLaneBehavior::ZeroUpper {
                    written_lanes,
                    zeroed_lanes,
                } => {
                    state.simd[idx as usize] &= !(written_lanes | zeroed_lanes);
                }
                SimdLaneBehavior::FullWrite { written_lanes } => {
                    state.simd[idx as usize] &= !written_lanes;
                }
                _ => {
                    state.simd[idx as usize] &= !LANE_LOW_128;
                }
            }
            return;
        }
    }

    // 4. Kill unconditional destination writes first.
    let mut gpr_sp_bp_written = false;
    let mut has_cond_write = insn.instr.op_mask() != Register::None;
    for w in insn.all_writes() {
        if w.is_cond_write {
            has_cond_write = true;
        }
        if let Some((idx, mask, zext)) = gpr_info(w.reg)
            && (idx as usize) < NUM_GPRS
        {
            if idx == 4 || idx == 5 {
                gpr_sp_bp_written = true;
            }
            if w.is_cond_write {
                continue;
            }
            let kill = if zext { BYTE_MASK_64 } else { mask };
            state.gprs[idx as usize] &= !kill;
        } else if let Some((idx, lane_mask)) = vec_info(w.reg)
            && (idx as usize) < NUM_SIMD
        {
            if w.is_cond_write {
                continue;
            }
            let kill_lanes = match w.simd_behavior {
                SimdLaneBehavior::PreserveUpper { written_lanes, .. } => written_lanes,
                SimdLaneBehavior::ZeroUpper {
                    written_lanes,
                    zeroed_lanes,
                } => written_lanes | zeroed_lanes,
                SimdLaneBehavior::FullWrite { written_lanes } => written_lanes,
                SimdLaneBehavior::None => lane_mask,
                SimdLaneBehavior::ZeroUpperAll => LANE_UPPER_ALL,
                SimdLaneBehavior::ZeroAll => LANE_ALL_512,
            };
            state.simd[idx as usize] &= !kill_lanes;
        }
    }

    // 5. Stack slot kill/gen and conservative alias invalidation.
    if gpr_sp_bp_written || insn.is_barrier {
        state.stack_slots.clear();
    } else {
        for mem in &insn.mem_accesses {
            match (mem.dir, mem.stack_slot) {
                (MemAccessDir::Write, Some(slot)) if !has_cond_write => {
                    let key = StackSlotKey {
                        is_rbp: slot.is_rbp,
                        offset: slot.offset,
                        size: slot.size,
                    };
                    state.stack_slots.retain(|existing| !key.covers(*existing));
                }
                (MemAccessDir::Write, None) => {
                    // Unknown store could alias any tracked slot.
                    state.stack_slots.clear();
                }
                _ => {}
            }
        }
        for mem in &insn.mem_accesses {
            if let (MemAccessDir::Read | MemAccessDir::ReadWrite, Some(slot)) =
                (mem.dir, mem.stack_slot)
            {
                state.stack_slots.insert(StackSlotKey {
                    is_rbp: slot.is_rbp,
                    offset: slot.offset,
                    size: slot.size,
                });
            }
        }
    }

    // 6. Gen source reads.
    for r in insn.all_reads() {
        if let Some((idx, mask, _)) = gpr_info(r.reg)
            && (idx as usize) < NUM_GPRS
        {
            state.gprs[idx as usize] |= mask;
        } else if let Some((idx, lane_mask)) = vec_info(r.reg)
            && (idx as usize) < NUM_SIMD
        {
            let read_lanes = simd_read_lanes(insn, r.reg, lane_mask);
            state.simd[idx as usize] |= read_lanes;
        }
    }
}

fn simd_read_lanes(insn: &MachineInsn, _reg: Register, default_mask: u8) -> u8 {
    match insn.simd_lane_behavior {
        SimdLaneBehavior::PreserveUpper { written_lanes, .. } => {
            if written_lanes == LANE_0_32 || written_lanes == LANE_LOW_64 {
                written_lanes
            } else {
                default_mask
            }
        }
        _ => default_mask,
    }
}

fn apply_call_backward(state: &mut RegState, abi: CallAbi) {
    // Be conservative across calls: do NOT kill any register or flag that was
    // live after the call (CRT helpers such as `__security_check_cookie` and
    // `__guard_dispatch_icall` can read/preserve registers outside the base
    // ABI contract). Union in ABI argument registers + RAX and clear stack slots.
    match abi {
        CallAbi::Win64 => {
            // Conservatively gen RAX + integer & FP argument regs.
            for idx in [0, 1, 2, 8, 9] {
                state.gprs[idx] = BYTE_MASK_64;
            }
            for slot in &mut state.simd[..4] {
                *slot |= LANE_LOW_128;
            }
        }
        CallAbi::SysV => {
            // Conservatively gen RAX + SysV integer & FP arg regs.
            for idx in [0, 1, 2, 6, 7, 8, 9] {
                state.gprs[idx] = BYTE_MASK_64;
            }
            for slot in &mut state.simd[..8] {
                *slot |= LANE_LOW_128;
            }
        }
        CallAbi::Unknown => {
            // Fail closed: keep everything potentially live.
            state.merge_from(&RegState::all_live());
        }
    }
    // Conservatively drop stack slot precision across calls.
    state.stack_slots.clear();
}

/// Forward transfer function for SIMD lane state (tracking `KnownZero` upper lanes).
pub fn transfer_lane_state_forward(table: &mut LaneStateTable, insn: &MachineInsn, abi: CallAbi) {
    if matches!(
        insn.flow_control,
        FlowControl::Call | FlowControl::IndirectCall
    ) {
        match abi {
            CallAbi::Win64 => {
                // XMM0..XMM5 fully clobbered; XMM6..XMM15 low-128 preserved, upper volatile.
                for row in table.iter_mut().take(6) {
                    *row = [LaneState::Unknown; NUM_LANES];
                }
                for row in table.iter_mut().take(NUM_SIMD).skip(6) {
                    row[3] = LaneState::Unknown;
                    row[4] = LaneState::Unknown;
                }
            }
            CallAbi::SysV | CallAbi::Unknown => {
                *table = [[LaneState::Unknown; NUM_LANES]; NUM_SIMD];
            }
        }
        return;
    }

    match insn.simd_lane_behavior {
        SimdLaneBehavior::ZeroUpperAll => {
            for row in table.iter_mut() {
                row[3] = LaneState::KnownZero;
                row[4] = LaneState::KnownZero;
            }
            return;
        }
        SimdLaneBehavior::ZeroAll => {
            *table = [[LaneState::KnownZero; NUM_LANES]; NUM_SIMD];
            return;
        }
        SimdLaneBehavior::None => return,
        _ => {}
    }

    let Some(dst) = insn.explicit_writes.first() else {
        return;
    };
    let Some((reg_idx, _)) = vec_info(dst.reg) else {
        return;
    };
    let idx = reg_idx as usize;
    if idx >= NUM_SIMD {
        return;
    }

    let written_state = if insn.is_zero_idiom {
        LaneState::KnownZero
    } else {
        LaneState::Unknown
    };

    let is_legacy_mem_scalar = matches!(insn.instr.mnemonic(), Mnemonic::Movss | Mnemonic::Movsd)
        && insn.instr.op_count() >= 2
        && insn.instr.op1_kind() == OpKind::Memory;

    match insn.simd_lane_behavior {
        SimdLaneBehavior::PreserveUpper {
            written_lanes,
            preserved_lanes: _,
        } => {
            if is_legacy_mem_scalar {
                // `movss xmm, [mem]` sets [0..32) unknown, zeroes [32..128), preserves [128..512).
                // `movsd xmm, [mem]` sets [0..64) unknown, zeroes [64..128), preserves [128..512).
                let load_lanes = if insn.instr.mnemonic() == Mnemonic::Movss {
                    LANE_0_32
                } else {
                    LANE_LOW_64
                };
                for (lane_i, &bit) in LANE_MASKS.iter().enumerate() {
                    if (load_lanes & bit) != 0 {
                        table[idx][lane_i] = LaneState::Unknown;
                    } else if (LANE_LOW_128 & bit) != 0 {
                        table[idx][lane_i] = LaneState::KnownZero;
                    }
                }
            } else {
                for (lane_i, &bit) in LANE_MASKS.iter().enumerate() {
                    if (written_lanes & bit) != 0 {
                        table[idx][lane_i] = written_state;
                    }
                    // Preserved lanes retain their prior state (`KnownZero` stays `KnownZero`).
                }
            }
        }
        SimdLaneBehavior::ZeroUpper {
            written_lanes,
            zeroed_lanes,
        } => {
            for (lane_i, &bit) in LANE_MASKS.iter().enumerate() {
                if (zeroed_lanes & bit) != 0 {
                    table[idx][lane_i] = LaneState::KnownZero;
                } else if (written_lanes & bit) != 0 {
                    table[idx][lane_i] = written_state;
                }
            }
        }
        SimdLaneBehavior::FullWrite { written_lanes } => {
            for (lane_i, &bit) in LANE_MASKS.iter().enumerate() {
                if (written_lanes & bit) != 0 {
                    table[idx][lane_i] = written_state;
                }
            }
        }
        SimdLaneBehavior::ZeroUpperAll | SimdLaneBehavior::ZeroAll | SimdLaneBehavior::None => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::FunctionSpan;
    use crate::optimize::analysis::dependencies::{EFLAGS_CF, EFLAGS_ZF};
    use iced_x86::{Decoder, DecoderOptions, Instruction, InstructionInfoFactory};

    fn analyze(bytes: &[u8], abi: CallAbi) -> (FunctionCfg, Vec<MachineInsn>, FunctionLiveness) {
        let span = FunctionSpan {
            start_va: 0x1000,
            end_va: 0x1000 + bytes.len() as u64,
            bytes: bytes.to_vec(),
            raw_name: None,
            section_index: None,
        };
        let cfg = FunctionCfg::build(&span, None);
        let mut decoder = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE);
        let mut factory = InstructionInfoFactory::new();
        let mut insns = Vec::new();
        while decoder.can_decode() {
            let mut instr = Instruction::default();
            decoder.decode_out(&mut instr);
            let off = (instr.ip() - 0x1000) as usize;
            let raw = bytes[off..off + instr.len()].to_vec();
            insns.push(MachineInsn::decode_with_factory(instr, raw, &mut factory));
        }
        let live = analyze_function_liveness(&cfg, &insns, abi);
        (cfg, insns, live)
    }

    #[test]
    fn gpr_32bit_write_kills_full_64bit_liveness() {
        // mov eax, 1; ret
        let code = [0xb8, 0x01, 0x00, 0x00, 0x00, 0xc3];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        assert_eq!(live.blocks[0].live_in.gprs[0], 0);
    }

    #[test]
    fn gpr_partial_16bit_write_keeps_upper_bytes_live() {
        // mov ax, 1; ret
        let code = [0x66, 0xb8, 0x01, 0x00, 0xc3];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        // Bytes 2..7 of RAX remain live across 16-bit write.
        assert_eq!(live.blocks[0].live_in.gprs[0], 0xFC);
    }

    #[test]
    fn zero_idiom_kills_dst_without_reading_it() {
        // xor eax, eax; ret
        let code = [0x31, 0xc0, 0xc3];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        assert_eq!(live.blocks[0].live_in.gprs[0], 0);
    }

    #[test]
    fn vex128_zeroes_upper_and_legacy_sse_preserves_it() {
        // vaddps xmm0, xmm1, xmm2   -> xmm0 upper KnownZero
        // addps xmm0, xmm3          -> xmm0 upper stays KnownZero
        // vzeroupper                -> all upper KnownZero
        // ret
        let code = [
            0xc5, 0xf0, 0x58, 0xc2, // vaddps xmm0, xmm1, xmm2
            0x0f, 0x58, 0xc3, // addps xmm0, xmm3
            0xc5, 0xf8, 0x77, // vzeroupper
            0xc3, // ret
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        // Before insn 0: unknown.
        assert_eq!(live.upper_known_zero_before_insn(&cfg, &insns, 0, 0) & 1, 0);
        // Before insn 1 (after VEX-128): xmm0 upper IS KnownZero!
        assert_eq!(live.upper_known_zero_before_insn(&cfg, &insns, 0, 1) & 1, 1);
        // Before insn 2 (after Legacy SSE): xmm0 upper STAYS KnownZero!
        assert_eq!(live.upper_known_zero_before_insn(&cfg, &insns, 0, 2) & 1, 1);
        // At block exit (after vzeroupper): all 16 regs upper KnownZero!
        for r in 0..NUM_SIMD as u8 {
            assert!(upper_known_zero_in_table(&live.blocks[0].lane_state_out, r));
        }
    }

    #[test]
    fn eflags_liveness_tracks_branch_condition() {
        // add eax, 1; jz +0; ret
        let code = [
            0x83, 0xc0, 0x01, // add eax, 1
            0x74, 0x00, // jz +0
            0xc3, // ret
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        let after_add = live.live_after_insn(&cfg, &insns, 0, 0);
        assert!(after_add.is_flag_live(EFLAGS_ZF));
        assert!(!after_add.is_flag_live(EFLAGS_CF));
    }

    #[test]
    fn pe64_narrow_calls_and_tail_exit_keep_only_low_simd_live() {
        let code = [
            0x0f, 0x58, 0xc1, // addps xmm0, xmm1
            0xff, 0xd0, // call rax (unknown edge, with fallthrough)
            0xeb, 0x00, // jmp next block
            0xe8, 0, 0, 0, 0, // call next
            0xff, 0xe1, // jmp rcx (tail exit)
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        assert_eq!(cfg.blocks.len(), 2);
        for (block, facts) in cfg.blocks.iter().zip(&live.blocks) {
            assert_eq!(facts.live_in.simd, [LANE_LOW_128; NUM_SIMD]);
            assert_eq!(facts.live_out.simd, [LANE_LOW_128; NUM_SIMD]);
            assert_eq!(facts.live_out.gprs, RegState::all_live().gprs);
            assert_eq!(facts.live_out.flags, EFLAGS_ARITH_MASK);
            for i in block.insn_range.clone() {
                let after = live.live_after_insn(&cfg, &insns, block.id, i);
                assert_eq!(after.simd, [LANE_LOW_128; NUM_SIMD]);
                assert_eq!(
                    live.upper_known_zero_before_insn(&cfg, &insns, block.id, i),
                    0
                );
            }
        }

        for (abi, format) in [
            (CallAbi::Win64, BinaryFormat::Coff),
            (CallAbi::SysV, BinaryFormat::Elf),
            (CallAbi::Unknown, BinaryFormat::Pe64),
        ] {
            let other = analyze_image_liveness(&cfg, &insns, abi, format);
            assert!(other.blocks[0].live_in.is_upper_lanes_live(0));
        }
    }

    #[test]
    fn wide_or_undecodable_state_anywhere_keeps_conservative_exits() {
        for suffix in [
            &[0xc5, 0xfc, 0x11, 0x01][..],         // vmovups [rcx], ymm0
            &[0xc5, 0xfc, 0x10, 0x01],             // vmovups ymm0, [rcx]
            &[0x62, 0xf1, 0x7c, 0x48, 0x11, 0x01], // vmovups [rcx], zmm0
            &[0x0f, 0xae, 0x21],                   // xsave [rcx]
            &[0x0f],                               // truncated opcode
        ] {
            let mut code = vec![0xff, 0xe0]; // jmp rax, disconnected suffix
            code.extend_from_slice(suffix);
            let (_, _, live) = analyze(&code, CallAbi::Win64);
            assert_eq!(live.blocks[0].live_out, RegState::all_live(), "{suffix:x?}");
        }
    }

    #[test]
    fn vex128_implicit_clear_does_not_count_as_wide_data() {
        // vaddps xmm0, xmm1, xmm2; jmp rax
        let (_, _, live) = analyze(&[0xc5, 0xf0, 0x58, 0xc2, 0xff, 0xe0], CallAbi::Win64);
        assert_eq!(live.blocks[0].live_out.simd, [LANE_LOW_128; NUM_SIMD]);
    }

    #[test]
    fn win64_call_preserves_xmm6_low_clobbers_upper() {
        // vzeroupper; call +0; ret
        let code = [
            0xc5, 0xf8, 0x77, // vzeroupper
            0xe8, 0x00, 0x00, 0x00, 0x00, // call +0
            0xc3, // ret
        ];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        // After call, upper lanes of XMM6 are conservatively Unknown.
        assert!(!upper_known_zero_in_table(
            &live.blocks[0].lane_state_out,
            6
        ));
        // Backward liveness: XMM6 low-128 is live out of call (NV), upper is dead.
        assert!(live.blocks[0].live_in.is_simd_lane_live(6, LANE_LOW_128));
        assert!(!live.blocks[0].live_in.is_upper_lanes_live(6));
    }

    #[test]
    fn sysv_call_clobbers_all_xmm() {
        // vzeroupper; call +0; ret
        let code = [
            0xc5, 0xf8, 0x77, // vzeroupper
            0xe8, 0x00, 0x00, 0x00, 0x00, // call +0
            0xc3, // ret
        ];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::SysV);
        assert!(!upper_known_zero_in_table(
            &live.blocks[0].lane_state_out,
            6
        ));
        assert!(!live.blocks[0].live_in.is_simd_lane_live(9, LANE_ALL_512));
    }

    #[test]
    fn scalar_sse_merge_preserves_upper_zero() {
        // vxorps xmm0, xmm0, xmm0
        // addss xmm0, xmm1
        // ret
        let code = [
            0xc5, 0xf8, 0x57, 0xc0, // vxorps xmm0, xmm0, xmm0
            0xf3, 0x0f, 0x58, 0xc1, // addss xmm0, xmm1
            0xc3, // ret
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        let state = live.lane_state_before_insn(&cfg, &insns, 0, 2);
        assert_eq!(state[0][0], LaneState::Unknown);
        assert_eq!(state[0][1], LaneState::KnownZero);
        assert_eq!(state[0][2], LaneState::KnownZero);
        assert_eq!(state[0][3], LaneState::KnownZero);
        assert_eq!(state[0][4], LaneState::KnownZero);
    }

    #[test]
    fn branch_join_is_conservative_for_upper_zero() {
        // test eax, eax (3B? 2B: 85 c0)
        // jz else (2B: 74 04)
        // vxorps xmm0, xmm0, xmm0 (4B: c5 f8 57 c0)
        // else:
        // ret (1B: c3)
        let code = [
            0x85, 0xc0, // test eax, eax
            0x74, 0x04, // jz else (0x1008)
            0xc5, 0xf8, 0x57, 0xc0, // vxorps xmm0, xmm0, xmm0
            0xc3, // ret
        ];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        let ret_block = live.blocks.len() - 1;
        // One incoming edge sets xmm0 upper KnownZero, the other leaves it Unknown -> join is Unknown.
        assert!(!upper_known_zero_in_table(
            &live.blocks[ret_block].lane_state_in,
            0
        ));
    }

    #[test]
    fn partial_8l_write_keeps_8h_live_and_mov_self_load_reads_base() {
        // mov al, 1; mov rax, [rax]; ret
        let code = [
            0xb0, 0x01, // mov al, 1
            0x48, 0x8b, 0x00, // mov rax, [rax]
            0xc3, // ret
        ];
        let (_cfg, _insns, live) = analyze(&code, CallAbi::Win64);
        // Byte 0 is killed by mov al, 1; bytes 1..7 remain live because mov rax, [rax] reads all 8 bytes.
        assert_eq!(live.blocks[0].live_in.gprs[0], 0xFE);
    }

    #[test]
    fn stack_slot_liveness_and_unknown_store_invalidation() {
        // mov eax, [rsp+8]; ret
        let read_code = [0x8b, 0x44, 0x24, 0x08, 0xc3];
        let (_cfg, _insns, live) = analyze(&read_code, CallAbi::Win64);
        let key = StackSlotKey {
            is_rbp: false,
            offset: 8,
            size: 4,
        };
        assert!(live.blocks[0].live_in.stack_slots.contains(&key));

        // mov [rcx], edx; mov eax, [rsp+8]; ret (unknown store clears tracked slot liveness)
        let alias_code = [0x89, 0x11, 0x8b, 0x44, 0x24, 0x08, 0xc3];
        let (_cfg, _insns, live) = analyze(&alias_code, CallAbi::Win64);
        assert!(!live.blocks[0].live_in.stack_slots.contains(&key));
    }

    #[test]
    fn cmovne_does_not_kill_destination_liveness() {
        // lea rbx, [rip + 0x100]; test r9, r9; cmovne rbx, r9; ret
        let code = [
            0x48, 0x8d, 0x1d, 0x00, 0x01, 0x00, 0x00, // lea rbx, [rip+0x100]
            0x4d, 0x85, 0xc9, // test r9, r9
            0x49, 0x0f, 0x45, 0xd9, // cmovne rbx, r9
            0xc3, // ret
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        let after_lea = live.live_after_insn(&cfg, &insns, 0, 0);
        let after_test = live.live_after_insn(&cfg, &insns, 0, 1);
        assert!(after_lea.is_gpr_live(3, BYTE_MASK_64));
        assert!(after_test.is_gpr_live(3, BYTE_MASK_64));
    }

    #[test]
    fn call_keeps_eax_and_live_after_rax_live() {
        // xor eax, eax; call 0x2000 (rel32 = 0x2000 - 0x1007 = 0x0ff9); ret
        let code1 = [
            0x31, 0xc0, // xor eax, eax
            0xe8, 0xf9, 0x0f, 0x00, 0x00, // call 0x2000
            0xc3, // ret
        ];
        let (cfg1, insns1, live1) = analyze(&code1, CallAbi::Win64);
        let after_xor = live1.live_after_insn(&cfg1, &insns1, 0, 0);
        assert!(after_xor.is_gpr_live(0, 0x0F));

        // mov rax, rcx; call 0x2000 (rel32 = 0x2000 - 0x1008 = 0x0ff8); call rax; ret
        let code2 = [
            0x48, 0x89, 0xc8, // mov rax, rcx
            0xe8, 0xf8, 0x0f, 0x00, 0x00, // call 0x2000
            0xff, 0xd0, // call rax
            0xc3, // ret
        ];
        let (cfg2, insns2, live2) = analyze(&code2, CallAbi::Win64);
        let after_mov = live2.live_after_insn(&cfg2, &insns2, 0, 0);
        assert!(after_mov.is_gpr_live(0, BYTE_MASK_64));
    }

    #[test]
    fn unreachable_jump_table_block_keeps_eax_live_before_ret() {
        // 0x1000: jmp rax          (block 0, indirect branch, no edge to block 1)
        // 0x1002: xor eax, eax     (block 1, unreachable from block 0, falls through to block 2)
        // 0x1004: jmp 0x1006       (explicit block split before ret)
        // 0x1006: ret              (block 2)
        let code = [
            0xff, 0xe0, // jmp rax
            0x31, 0xc0, // xor eax, eax
            0xeb, 0x00, // jmp 0x1006
            0xc3, // ret
        ];
        let (cfg, insns, live) = analyze(&code, CallAbi::Win64);
        assert!(cfg.blocks.len() >= 3);
        let blk1 = cfg.block_containing_va(0x1002).expect("block 1");
        assert!(!cfg.rpo().contains(&blk1));
        assert!(live.blocks[blk1].live_out.is_gpr_live(0, BYTE_MASK_64));
        let xor_idx = cfg.blocks[blk1].insn_range.start;
        let after_xor = live.live_after_insn(&cfg, &insns, blk1, xor_idx);
        assert!(after_xor.is_gpr_live(0, 0x0F));
    }
}
