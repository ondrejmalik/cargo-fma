//! Whole-image target discovery, basic-block CFG construction, dominator
//! tree computation, and natural loop detection.

#[cfg(test)]
use std::collections::VecDeque;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

use iced_x86::{Decoder, DecoderOptions, FlowControl, Instruction, OpKind};
use rayon::prelude::*;

#[cfg(test)]
use crate::audit::model::FunctionSpan;
use crate::audit::model::LoadedImage;

const RDATA_CHUNK_BYTES: usize = 256 * 1024;

/// Conservative sorted, deduplicated set of virtual addresses that may be
/// jumped to, called, or entered from anywhere in the loaded image.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct WholeImageTargets {
    targets: Vec<u64>,
}

impl WholeImageTargets {
    /// Collect direct branch/call targets, symbol/export/IAT entries, function
    /// entry points, and code pointers stored in `.rdata`.
    pub fn build(image: &LoadedImage) -> Self {
        let mut text_ranges: Vec<(u64, u64)> = if !image.text_sections.is_empty() {
            image
                .text_sections
                .iter()
                .filter_map(|sec| {
                    let end = sec.start_va.saturating_add(sec.bytes.len() as u64);
                    (sec.start_va < end).then_some((sec.start_va, end))
                })
                .collect()
        } else {
            image
                .functions
                .iter()
                .filter_map(|span| {
                    (span.start_va < span.end_va).then_some((span.start_va, span.end_va))
                })
                .collect()
        };
        text_ranges.sort_unstable_by_key(|&(start, _)| start);
        let mut merged_ranges: Vec<(u64, u64)> = Vec::with_capacity(text_ranges.len());
        for (start, end) in text_ranges {
            if let Some(last) = merged_ranges.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                merged_ranges.push((start, end));
            }
        }

        let min_text_va = merged_ranges.first().map_or(0, |&(s, _)| s);
        let max_text_va = merged_ranges.last().map_or(0, |&(_, e)| e);
        let in_text = |va: u64| -> bool {
            if va < min_text_va || va >= max_text_va {
                return false;
            }
            if merged_ranges.len() == 1 {
                return true;
            }
            let idx = merged_ranges.partition_point(|&(start, _)| start <= va);
            idx > 0 && va < merged_ranges[idx - 1].1
        };

        let mut targets = if !image.functions.is_empty() {
            image
                .functions
                .par_iter()
                .fold(Vec::new, |mut local, span| {
                    collect_code_targets(&span.bytes, span.start_va, &in_text, &mut local);
                    local
                })
                .reduce(Vec::new, merge_vecs)
        } else {
            image
                .text_sections
                .par_iter()
                .fold(Vec::new, |mut local, sec| {
                    collect_code_targets(&sec.bytes, sec.start_va, &in_text, &mut local);
                    local
                })
                .reduce(Vec::new, merge_vecs)
        };

        // Conservatively treat aligned 64-bit pointers in read-only data that
        // land inside executable ranges as possible indirect-branch/vtable targets.
        let mut rdata_chunks: Vec<&[u8]> = Vec::new();
        for (&base_va, bytes) in &image.rdata_bytes {
            let align_skip = ((8 - (base_va % 8)) % 8) as usize;
            if let Some(aligned) = bytes.get(align_skip..) {
                rdata_chunks.extend(aligned.chunks(RDATA_CHUNK_BYTES));
            }
        }
        let rdata_targets = rdata_chunks
            .into_par_iter()
            .fold(Vec::new, |mut local, chunk| {
                let (slots, _) = chunk.as_chunks::<8>();
                for slot in slots {
                    let ptr = u64::from_le_bytes(*slot);
                    if in_text(ptr) {
                        local.push(ptr);
                    }
                }
                local
            })
            .reduce(Vec::new, merge_vecs);

        targets.reserve(
            image.native_symbols.len()
                + image.iat_thunks.len()
                + image.functions.len()
                + rdata_targets.len(),
        );
        targets.extend(image.native_symbols.keys().copied());
        targets.extend(image.iat_thunks.keys().copied());
        targets.extend(image.functions.iter().map(|span| span.start_va));
        targets.extend(rdata_targets);

        targets.par_sort_unstable();
        targets.dedup();

        Self { targets }
    }

    #[cfg(test)]
    pub fn from_targets(targets: BTreeSet<u64>) -> Self {
        Self {
            targets: targets.into_iter().collect(),
        }
    }

    #[cfg(test)]
    pub fn contains(&self, va: u64) -> bool {
        self.targets.binary_search(&va).is_ok()
    }

    /// Returns `true` if any known target lies strictly inside `(start_va, end_va)`.
    /// Entry at `start_va` itself is permitted.
    pub fn has_interior(&self, start_va: u64, end_va: u64) -> bool {
        if start_va.saturating_add(1) >= end_va {
            return false;
        }
        let idx = self.targets.partition_point(|&va| va <= start_va);
        self.targets.get(idx).is_some_and(|&va| va < end_va)
    }

    pub fn targets_in_range(&self, start_va: u64, end_va: u64) -> &[u64] {
        if start_va >= end_va {
            return &[];
        }
        let start = self.targets.partition_point(|&va| va < start_va);
        let end = self.targets[start..].partition_point(|&va| va < end_va) + start;
        &self.targets[start..end]
    }

    pub fn len(&self) -> usize {
        self.targets.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.targets.is_empty()
    }
}

fn merge_vecs(mut a: Vec<u64>, mut b: Vec<u64>) -> Vec<u64> {
    if a.len() < b.len() {
        std::mem::swap(&mut a, &mut b);
    }
    a.extend(b);
    a
}

fn collect_code_targets(
    bytes: &[u8],
    start_va: u64,
    in_text: &impl Fn(u64) -> bool,
    targets: &mut Vec<u64>,
) {
    let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut instr = Instruction::default();
    while decoder.can_decode() {
        decoder.decode_out(&mut instr);
        if instr.is_invalid() {
            continue;
        }
        match instr.flow_control() {
            FlowControl::UnconditionalBranch
            | FlowControl::ConditionalBranch
            | FlowControl::Call => {
                if let Some(target) = direct_branch_target(&instr) {
                    targets.push(target);
                }
            }
            _ => {}
        }
        if instr.is_ip_rel_memory_operand() {
            let mem_va = instr.ip_rel_memory_address();
            if in_text(mem_va) {
                targets.push(mem_va);
            }
        }
    }
}

fn direct_branch_target(instr: &Instruction) -> Option<u64> {
    if instr.op_count() == 0 {
        return None;
    }
    match instr.op0_kind() {
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64 => {
            Some(instr.near_branch_target())
        }
        _ => None,
    }
}

/// A single basic block within a function CFG.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BasicBlock {
    pub id: usize,
    pub start_va: u64,
    pub end_va: u64,
    pub insn_range: Range<usize>,
    pub preds: Vec<usize>,
    pub succs: Vec<usize>,
    pub has_unknown_cf: bool,
    pub has_indirect_branch: bool,
    pub is_return: bool,
    pub is_entry: bool,
    pub has_interior_target: bool,
}

/// A natural loop identified via dominator back-edges.
#[cfg(test)]
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NaturalLoop {
    pub header: usize,
    pub back_edges: Vec<(usize, usize)>,
    pub blocks: BTreeSet<usize>,
}

/// Per-function control-flow graph.
#[derive(Clone, Debug)]
pub struct FunctionCfg {
    pub insns: Vec<Instruction>,
    pub blocks: Vec<BasicBlock>,
    #[cfg(test)]
    pub idom: Vec<Option<usize>>,
    #[cfg(test)]
    pub loops: Vec<NaturalLoop>,
    #[cfg(test)]
    pub has_unknown_cf: bool,
    #[cfg(test)]
    pub has_interior_target: bool,
}

impl FunctionCfg {
    #[cfg(test)]
    pub fn build(span: &FunctionSpan, whole_targets: Option<&WholeImageTargets>) -> Self {
        let mut decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
        let mut insns = Vec::new();
        while decoder.can_decode() {
            let mut instr = Instruction::default();
            decoder.decode_out(&mut instr);
            insns.push(instr);
        }
        Self::build_from_insns(span.start_va, span.end_va, insns, whole_targets)
    }

    pub fn build_from_insns(
        start_va: u64,
        end_va: u64,
        insns: Vec<Instruction>,
        whole_targets: Option<&WholeImageTargets>,
    ) -> Self {
        if insns.is_empty() {
            return Self {
                insns,
                blocks: Vec::new(),
                #[cfg(test)]
                idom: Vec::new(),
                #[cfg(test)]
                loops: Vec::new(),
                #[cfg(test)]
                has_unknown_cf: false,
                #[cfg(test)]
                has_interior_target: false,
            };
        }

        let mut insn_starts: BTreeMap<u64, usize> = BTreeMap::new();
        for (idx, insn) in insns.iter().enumerate() {
            insn_starts.insert(insn.ip(), idx);
        }

        // Identify all block leader indices.
        let mut leaders: BTreeSet<usize> = BTreeSet::new();
        leaders.insert(0);

        #[cfg(test)]
        let mut has_unknown_cf = false;
        #[cfg(test)]
        let mut has_interior_target = false;

        if let Some(wt) = whole_targets {
            for &target_va in wt.targets_in_range(start_va, end_va) {
                if let Some(&idx) = insn_starts.get(&target_va) {
                    leaders.insert(idx);
                } else {
                    #[cfg(test)]
                    if target_va > start_va {
                        has_interior_target = true;
                    }
                }
            }
        }

        for (idx, insn) in insns.iter().enumerate() {
            if insn.is_invalid() {
                #[cfg(test)]
                {
                    has_unknown_cf = true;
                }
                if idx + 1 < insns.len() {
                    leaders.insert(idx + 1);
                }
                continue;
            }
            match insn.flow_control() {
                FlowControl::UnconditionalBranch => {
                    if let Some(target) = direct_branch_target(insn) {
                        if let Some(&t_idx) = insn_starts.get(&target) {
                            leaders.insert(t_idx);
                        } else {
                            #[cfg(test)]
                            if target >= start_va && target < end_va {
                                has_interior_target = true;
                            }
                        }
                    }
                    if idx + 1 < insns.len() {
                        leaders.insert(idx + 1);
                    }
                }
                FlowControl::ConditionalBranch => {
                    if let Some(target) = direct_branch_target(insn) {
                        if let Some(&t_idx) = insn_starts.get(&target) {
                            leaders.insert(t_idx);
                        } else {
                            #[cfg(test)]
                            if target >= start_va && target < end_va {
                                has_interior_target = true;
                            }
                        }
                    }
                    if idx + 1 < insns.len() {
                        leaders.insert(idx + 1);
                    }
                }
                FlowControl::IndirectBranch => {
                    #[cfg(test)]
                    {
                        has_unknown_cf = true;
                    }
                    if idx + 1 < insns.len() {
                        leaders.insert(idx + 1);
                    }
                }
                FlowControl::IndirectCall => {
                    #[cfg(test)]
                    {
                        has_unknown_cf = true;
                    }
                }
                FlowControl::Return
                | FlowControl::Exception
                | FlowControl::Interrupt
                | FlowControl::XbeginXabortXend => {
                    #[cfg(test)]
                    if matches!(
                        insn.flow_control(),
                        FlowControl::Exception
                            | FlowControl::Interrupt
                            | FlowControl::XbeginXabortXend
                    ) {
                        has_unknown_cf = true;
                    }
                    if idx + 1 < insns.len() {
                        leaders.insert(idx + 1);
                    }
                }
                FlowControl::Call => {
                    #[cfg(test)]
                    if let Some(target) = direct_branch_target(insn)
                        && target > start_va
                        && target < end_va
                        && !insn_starts.contains_key(&target)
                    {
                        has_interior_target = true;
                    }
                }
                FlowControl::Next => {}
            }
        }

        let leader_vec: Vec<usize> = leaders.into_iter().collect();
        let mut va_to_block: BTreeMap<u64, usize> = BTreeMap::new();
        let mut blocks = Vec::with_capacity(leader_vec.len());

        for (block_id, &start_idx) in leader_vec.iter().enumerate() {
            let end_idx = leader_vec.get(block_id + 1).copied().unwrap_or(insns.len());
            let b_start_va = insns[start_idx].ip();
            let last_insn = &insns[end_idx - 1];
            let b_end_va = last_insn.next_ip();
            va_to_block.insert(b_start_va, block_id);

            let mut block_interior = false;
            if let Some(wt) = whole_targets {
                for insn in &insns[start_idx..end_idx] {
                    if wt.has_interior(insn.ip(), insn.next_ip()) {
                        block_interior = true;
                        #[cfg(test)]
                        {
                            has_interior_target = true;
                        }
                        break;
                    }
                }
            }

            let mut block_unknown_cf = false;
            for insn in &insns[start_idx..end_idx] {
                if insn.is_invalid()
                    || matches!(
                        insn.flow_control(),
                        FlowControl::IndirectBranch
                            | FlowControl::IndirectCall
                            | FlowControl::Exception
                            | FlowControl::Interrupt
                            | FlowControl::XbeginXabortXend
                    )
                {
                    block_unknown_cf = true;
                }
            }

            blocks.push(BasicBlock {
                id: block_id,
                start_va: b_start_va,
                end_va: b_end_va,
                insn_range: start_idx..end_idx,
                preds: Vec::new(),
                succs: Vec::new(),
                has_unknown_cf: block_unknown_cf,
                has_indirect_branch: last_insn.flow_control() == FlowControl::IndirectBranch,
                is_return: last_insn.flow_control() == FlowControl::Return,
                is_entry: block_id == 0,
                has_interior_target: block_interior,
            });
        }

        // Connect CFG edges.
        let num_blocks = blocks.len();
        for block_id in 0..num_blocks {
            let last_insn = &insns[blocks[block_id].insn_range.end - 1];
            if last_insn.is_invalid() {
                blocks[block_id].has_unknown_cf = true;
                continue;
            }
            let next_block = (block_id + 1 < num_blocks).then_some(block_id + 1);
            let mut pending_succs: [Option<usize>; 2] = [None, None];
            let mut mark_unknown = false;

            match last_insn.flow_control() {
                FlowControl::UnconditionalBranch => {
                    if let Some(target) = direct_branch_target(last_insn) {
                        if let Some(&succ) = va_to_block.get(&target) {
                            pending_succs[0] = Some(succ);
                        } else {
                            // Tail call / branch outside function.
                            mark_unknown = true;
                        }
                    } else {
                        mark_unknown = true;
                    }
                }
                FlowControl::ConditionalBranch => {
                    if let Some(target) = direct_branch_target(last_insn) {
                        if let Some(&succ) = va_to_block.get(&target) {
                            pending_succs[0] = Some(succ);
                        } else {
                            mark_unknown = true;
                        }
                    } else {
                        mark_unknown = true;
                    }
                    pending_succs[1] = next_block;
                }
                FlowControl::IndirectBranch
                | FlowControl::Return
                | FlowControl::Exception
                | FlowControl::Interrupt
                | FlowControl::XbeginXabortXend => {}
                FlowControl::Next | FlowControl::Call | FlowControl::IndirectCall => {
                    pending_succs[0] = next_block;
                }
            }

            if mark_unknown {
                blocks[block_id].has_unknown_cf = true;
            }
            for succ in pending_succs.into_iter().flatten() {
                if !blocks[block_id].succs.contains(&succ) {
                    blocks[block_id].succs.push(succ);
                }
            }
        }

        // Populate predecessor lists.
        for pred in 0..num_blocks {
            let succs = blocks[pred].succs.clone();
            for succ in succs {
                if !blocks[succ].preds.contains(&pred) {
                    blocks[succ].preds.push(pred);
                }
            }
        }

        #[cfg(test)]
        let idom = compute_dominators(&blocks);
        #[cfg(test)]
        let loops = detect_natural_loops(&blocks, &idom);

        Self {
            insns,
            blocks,
            #[cfg(test)]
            idom,
            #[cfg(test)]
            loops,
            #[cfg(test)]
            has_unknown_cf,
            #[cfg(test)]
            has_interior_target,
        }
    }

    #[cfg(test)]
    pub fn block_containing_va(&self, va: u64) -> Option<usize> {
        let idx = self
            .blocks
            .binary_search_by_key(&va, |b| b.start_va)
            .unwrap_or_else(|pos| pos.saturating_sub(1));
        self.blocks
            .get(idx)
            .filter(|b| va >= b.start_va && va < b.end_va)
            .map(|b| b.id)
    }

    /// Returns `true` if `dominator` dominates `node` (including `dominator == node`).
    #[cfg(test)]
    pub fn dominates(&self, dominator: usize, node: usize) -> bool {
        if dominator >= self.blocks.len() || node >= self.blocks.len() {
            return false;
        }
        if dominator == node {
            return true;
        }
        let mut cur = node;
        let mut steps = 0;
        while let Some(parent) = self.idom[cur] {
            if parent == dominator {
                return true;
            }
            if parent == cur || steps > self.blocks.len() {
                break;
            }
            cur = parent;
            steps += 1;
        }
        false
    }

    #[cfg(test)]
    pub fn is_in_loop(&self, block_id: usize) -> bool {
        self.loops.iter().any(|lp| lp.blocks.contains(&block_id))
    }

    /// Reverse post-order traversal of blocks reachable from entry block 0.
    pub fn rpo(&self) -> Vec<usize> {
        compute_rpo(&self.blocks)
    }
}

fn compute_rpo(blocks: &[BasicBlock]) -> Vec<usize> {
    if blocks.is_empty() {
        return Vec::new();
    }
    let mut visited = vec![false; blocks.len()];
    let mut postorder = Vec::with_capacity(blocks.len());
    // Explicit stack to prevent stack overflow on huge CFGs.
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    visited[0] = true;

    while let Some((node, next_edge)) = stack.pop() {
        if next_edge < blocks[node].succs.len() {
            stack.push((node, next_edge + 1));
            let succ = blocks[node].succs[next_edge];
            if !visited[succ] {
                visited[succ] = true;
                stack.push((succ, 0));
            }
        } else {
            postorder.push(node);
        }
    }

    postorder.reverse();
    postorder
}

/// Cooper-Harvey-Kennedy iterative dominator algorithm.
#[cfg(test)]
fn compute_dominators(blocks: &[BasicBlock]) -> Vec<Option<usize>> {
    let n = blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let rpo = compute_rpo(blocks);
    let mut rpo_num = vec![None; n];
    for (pos, &block) in rpo.iter().enumerate() {
        rpo_num[block] = Some(pos);
    }

    let mut idom: Vec<Option<usize>> = vec![None; n];
    idom[0] = Some(0);

    let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
        while b1 != b2 {
            let mut p1 = rpo_num[b1].unwrap_or(usize::MAX);
            let mut p2 = rpo_num[b2].unwrap_or(usize::MAX);
            while p1 > p2 {
                match idom[b1] {
                    Some(next) if next != b1 => {
                        b1 = next;
                        p1 = rpo_num[b1].unwrap_or(usize::MAX);
                    }
                    _ => break,
                }
            }
            while p2 > p1 {
                match idom[b2] {
                    Some(next) if next != b2 => {
                        b2 = next;
                        p2 = rpo_num[b2].unwrap_or(usize::MAX);
                    }
                    _ => break,
                }
            }
            if b1 != b2 && idom[b1] == Some(b1) && idom[b2] == Some(b2) {
                break;
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<usize> = None;
            for &p in &blocks[b].preds {
                if idom[p].is_none() {
                    continue;
                }
                new_idom = Some(match new_idom {
                    None => p,
                    Some(cur) => intersect(p, cur, &idom),
                });
            }
            if new_idom.is_some() && new_idom != idom[b] {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }

    // Represent entry's idom as None in the public API.
    idom[0] = None;
    idom
}

#[cfg(test)]
fn dominates_in(idom: &[Option<usize>], dominator: usize, node: usize) -> bool {
    if dominator == node {
        return true;
    }
    let mut cur = node;
    let mut steps = 0;
    while let Some(parent) = idom[cur] {
        if parent == dominator {
            return true;
        }
        if parent == cur || steps > idom.len() {
            break;
        }
        cur = parent;
        steps += 1;
    }
    false
}

#[cfg(test)]
fn detect_natural_loops(blocks: &[BasicBlock], idom: &[Option<usize>]) -> Vec<NaturalLoop> {
    let mut by_header: BTreeMap<usize, NaturalLoop> = BTreeMap::new();

    for tail in 0..blocks.len() {
        for &header in &blocks[tail].succs {
            if !dominates_in(idom, header, tail) {
                continue;
            }
            let entry = by_header.entry(header).or_insert_with(|| {
                let mut set = BTreeSet::new();
                set.insert(header);
                NaturalLoop {
                    header,
                    back_edges: Vec::new(),
                    blocks: set,
                }
            });
            entry.back_edges.push((tail, header));

            if tail != header {
                let mut worklist = VecDeque::new();
                if entry.blocks.insert(tail) {
                    worklist.push_back(tail);
                }
                while let Some(node) = worklist.pop_front() {
                    for &pred in &blocks[node].preds {
                        if entry.blocks.insert(pred) {
                            worklist.push_back(pred);
                        }
                    }
                }
            }
        }
    }

    by_header.into_values().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::{BinaryFormat, CallAbi, TextSection};
    use iced_x86::{Code, Register};

    #[test]
    fn whole_image_targets_detects_interior_target() {
        // nop (1B at 0x1000), mov eax, 0x12345678 (5B at 0x1001..0x1006), jmp 0x1002 (2B at 0x1006)
        let code = vec![0x90, 0xb8, 0x78, 0x56, 0x34, 0x12, 0xeb, 0xfa];
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x100,
            text_sections: vec![TextSection {
                name: ".text".into(),
                start_va: 0x1000,
                bytes: code.clone(),
            }],
            functions: vec![FunctionSpan {
                start_va: 0x1000,
                end_va: 0x1000 + code.len() as u64,
                bytes: code,
                raw_name: Some("interior_fn".into()),
                section_index: Some(0),
            }],
            ..LoadedImage::default()
        };

        let targets = WholeImageTargets::build(&image);
        assert!(targets.contains(0x1000));
        assert!(targets.contains(0x1002));
        // Entry itself is NOT an interior target.
        assert!(!targets.has_interior(0x1000, 0x1002));
        // Strictly inside the mov instruction [0x1001, 0x1006).
        assert!(targets.has_interior(0x1001, 0x1006));

        let cfg = FunctionCfg::build(&image.functions[0], Some(&targets));
        assert!(cfg.has_interior_target);
        assert!(cfg.blocks.iter().any(|b| b.has_interior_target));
    }

    #[test]
    fn natural_loop_and_dominators_detected() {
        // 0x1000: xor eax, eax        (2B) -> block 0 (entry)
        // 0x1002: add eax, 1          (3B) -> block 1 (loop header)
        // 0x1005: cmp eax, 10         (3B)
        // 0x1008: jl 0x1002           (2B) -> back-edge to block 1, fallthrough block 2
        // 0x100a: ret                 (1B) -> block 2
        let code: Vec<u8> = vec![
            0x31, 0xc0, // xor eax, eax
            0x83, 0xc0, 0x01, // add eax, 1
            0x83, 0xf8, 0x0a, // cmp eax, 10
            0x7c, 0xf8, // jl 0x1002
            0xc3, // ret
        ];
        let span = FunctionSpan {
            start_va: 0x1000,
            end_va: 0x1000 + code.len() as u64,
            bytes: code,
            raw_name: Some("loop_fn".into()),
            section_index: Some(0),
        };
        let cfg = FunctionCfg::build(&span, None);
        assert_eq!(cfg.blocks.len(), 3);
        assert!(!cfg.has_unknown_cf);
        assert!(cfg.dominates(0, 1));
        assert!(cfg.dominates(1, 2));
        assert!(!cfg.dominates(2, 1));
        assert_eq!(cfg.loops.len(), 1);
        assert_eq!(cfg.loops[0].header, 1);
        assert_eq!(cfg.loops[0].back_edges, vec![(1, 1)]);
        assert!(cfg.is_in_loop(1));
        assert!(!cfg.is_in_loop(0));
        assert!(!cfg.is_in_loop(2));
        assert_eq!(cfg.block_containing_va(0x1005), Some(1));
    }

    #[test]
    fn indirect_branch_marks_unknown_cf() {
        let mut jmp = Instruction::with1(Code::Jmp_rm64, Register::RAX).expect("build jmp rax");
        jmp.set_ip(0x2000);
        jmp.set_len(2);
        let cfg = FunctionCfg::build_from_insns(0x2000, 0x2002, vec![jmp], None);
        assert!(cfg.has_unknown_cf);
        assert!(cfg.blocks[0].has_unknown_cf);
        assert!(cfg.blocks[0].has_indirect_branch);
    }

    #[test]
    fn rdata_code_pointer_included_in_whole_image_targets() {
        let code = vec![0x90, 0xc3];
        let mut rdata = vec![0u8; 8];
        rdata.copy_from_slice(&0x1001u64.to_le_bytes());
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x2000,
            text_sections: vec![TextSection {
                name: ".text".into(),
                start_va: 0x1000,
                bytes: code.clone(),
            }],
            functions: vec![FunctionSpan {
                start_va: 0x1000,
                end_va: 0x1002,
                bytes: code,
                raw_name: None,
                section_index: Some(0),
            }],
            rdata_bytes: BTreeMap::from([(0x2000, rdata)]),
            ..LoadedImage::default()
        };
        let targets = WholeImageTargets::build(&image);
        assert!(targets.contains(0x1001));
    }

    #[test]
    fn whole_image_targets_range_and_interior_queries() {
        let targets = WholeImageTargets::from_targets(BTreeSet::from([10, 20, 30]));
        assert_eq!(targets.len(), 3);
        assert!(!targets.is_empty());
        assert!(targets.contains(10));
        assert!(targets.contains(20));
        assert!(!targets.contains(15));

        assert!(!targets.has_interior(10, 10));
        assert!(!targets.has_interior(10, 11));
        assert!(!targets.has_interior(10, 20));
        assert!(targets.has_interior(10, 21));
        assert!(targets.has_interior(9, 11));
        assert!(!targets.has_interior(9, 10));
        assert!(!targets.has_interior(30, 40));
        assert!(!targets.has_interior(u64::MAX - 1, u64::MAX));
        assert!(!targets.has_interior(u64::MAX, u64::MAX));

        assert_eq!(targets.targets_in_range(10, 20), &[10]);
        assert_eq!(targets.targets_in_range(10, 21), &[10, 20]);
        assert_eq!(targets.targets_in_range(10, 31), &[10, 20, 30]);
        assert_eq!(targets.targets_in_range(20, 20), &[] as &[u64]);
        assert_eq!(targets.targets_in_range(30, 10), &[] as &[u64]);
        assert_eq!(targets.targets_in_range(31, 40), &[] as &[u64]);
        assert_eq!(targets.targets_in_range(0, 10), &[] as &[u64]);

        let empty = WholeImageTargets::default();
        assert!(empty.is_empty());
        assert!(!empty.contains(10));
        assert!(!empty.has_interior(0, u64::MAX));
        assert_eq!(empty.targets_in_range(0, u64::MAX), &[] as &[u64]);
    }

    #[test]
    fn whole_image_targets_falls_back_to_text_sections_when_functions_empty() {
        // nop (0x1000), jmp 0x1000 (0x1001..0x1003), ret (0x1003)
        let code = vec![0x90, 0xeb, 0xfd, 0xc3];
        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x100,
            text_sections: vec![TextSection {
                name: ".text".into(),
                start_va: 0x1000,
                bytes: code,
            }],
            functions: Vec::new(),
            ..LoadedImage::default()
        };
        let targets = WholeImageTargets::build(&image);
        assert!(targets.contains(0x1000));
        assert_eq!(targets.len(), 1);
    }

    #[test]
    fn whole_image_targets_parallel_rdata_scans_across_chunks() {
        let code = vec![0x90; 0x20];
        // Unaligned base_va (skip 5 bytes to reach 0x2008 alignment).
        let base_va = 0x2003u64;
        let align_skip = 5usize;
        let mut rdata = vec![0u8; align_skip + RDATA_CHUNK_BYTES + 16];
        // Pointer at start of chunk 0 (0x2008).
        rdata[align_skip..align_skip + 8].copy_from_slice(&0x1004u64.to_le_bytes());
        // Pointer right at end of chunk 0.
        let end_c0 = align_skip + RDATA_CHUNK_BYTES - 8;
        rdata[end_c0..end_c0 + 8].copy_from_slice(&0x1008u64.to_le_bytes());
        // Pointer at start of chunk 1.
        let start_c1 = align_skip + RDATA_CHUNK_BYTES;
        rdata[start_c1..start_c1 + 8].copy_from_slice(&0x100cu64.to_le_bytes());
        // Duplicate pointer and out-of-range pointer.
        rdata[start_c1 + 8..start_c1 + 16].copy_from_slice(&0x100cu64.to_le_bytes());

        let image = LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: 0x1000,
            image_size: 0x100000,
            text_sections: vec![TextSection {
                name: ".text".into(),
                start_va: 0x1000,
                bytes: code.clone(),
            }],
            functions: vec![FunctionSpan {
                start_va: 0x1000,
                end_va: 0x1020,
                bytes: code,
                raw_name: None,
                section_index: Some(0),
            }],
            rdata_bytes: BTreeMap::from([(base_va, rdata)]),
            ..LoadedImage::default()
        };

        let targets = WholeImageTargets::build(&image);
        assert_eq!(
            targets.targets_in_range(0x1000, 0x1020),
            &[0x1000, 0x1004, 0x1008, 0x100c]
        );
    }
}
