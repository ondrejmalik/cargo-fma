//! Static extraction and execution of LLVM's x86-64 scheduling simulator.
use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use iced_x86::{
    Decoder, DecoderOptions, FlowControl, Formatter, GasFormatter, Instruction, Mnemonic, OpKind,
    Register,
};
use serde::Deserialize;

use crate::audit::{
    analyze::analyze_image,
    model::{AuditConfig, FilterSpec, FunctionSpan, LoadedImage, McaMetrics},
};

const MAX_REGION_INSTRUCTIONS: usize = 256;

/// The original address and sanitized instruction sequence of a modeled region.
/// A natural loop with several blocks is emitted in cyclic address order
/// starting at its header; MCA models the resulting linear instruction stream,
/// not dynamic branch probabilities.
#[derive(Debug)]
pub(crate) struct McaRegion {
    pub start_va: u64,
    pub is_loop: bool,
    instructions: Vec<Instruction>,
}

impl McaRegion {
    pub fn instruction_count(&self) -> usize {
        self.instructions.len()
    }
}

/// A detected natural loop, including loops outside the MCA modeling limits.
#[derive(Debug)]
pub(crate) struct LoopInfo {
    pub start_va: u64,
    /// Decoded instruction count, before the MCA sanitizer removes branches.
    pub instruction_count: usize,
    /// Meets the static region size and instruction requirements; actual
    /// LLVM scheduling support remains a separate runtime check.
    pub modelable: bool,
}

struct NaturalLoop {
    head: usize,
    info: LoopInfo,
    region: Option<McaRegion>,
}

#[derive(Default)]
struct Block {
    start: usize,
    end: usize,
    successors: Vec<usize>,
    predecessors: Vec<usize>,
}

fn blocks(instructions: &[Instruction]) -> Vec<Block> {
    let mut leaders = vec![false; instructions.len()];
    leaders[0] = true;
    let branch_target = |instr: &Instruction| {
        instructions
            .binary_search_by_key(&instr.near_branch_target(), Instruction::ip)
            .ok()
    };
    for (i, instr) in instructions.iter().enumerate() {
        if matches!(
            instr.flow_control(),
            FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
        ) && matches!(
            instr.op0_kind(),
            OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
        ) && let Some(target) = branch_target(instr)
        {
            leaders[target] = true;
        }
        if (instr.is_invalid() || instr.flow_control() != FlowControl::Next)
            && i + 1 < instructions.len()
        {
            leaders[i + 1] = true;
        }
    }
    let mut blocks: Vec<Block> = Vec::new();
    for (start, leader) in leaders.into_iter().enumerate() {
        if leader {
            if let Some(previous) = blocks.last_mut() {
                previous.end = start;
            }
            blocks.push(Block {
                start,
                end: instructions.len(),
                ..Block::default()
            });
        }
    }
    for i in 0..blocks.len() {
        let instr = &instructions[blocks[i].end - 1];
        let flow = instr.flow_control();
        let mut successors = Vec::new();
        if !instr.is_invalid()
            && matches!(
                flow,
                FlowControl::ConditionalBranch | FlowControl::UnconditionalBranch
            )
            && matches!(
                instr.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            )
            && let Some(target) = branch_target(instr)
            && let Ok(block) = blocks.binary_search_by_key(&target, |b| b.start)
        {
            successors.push(block);
        }
        if !instr.is_invalid()
            && matches!(
                flow,
                FlowControl::Next
                    | FlowControl::Call
                    | FlowControl::IndirectCall
                    | FlowControl::ConditionalBranch
            )
            && i + 1 < blocks.len()
            && !successors.contains(&(i + 1))
        {
            successors.push(i + 1);
        }
        for &successor in &successors {
            blocks[successor].predecessors.push(i);
        }
        blocks[i].successors = successors;
    }
    blocks
}

/// Compute dominators in reverse postorder, with an independent entry for
/// each disconnected component (as in the main static CFG analyzer).
fn dominators(blocks: &[Block]) -> (Vec<usize>, Vec<usize>) {
    let n = blocks.len();
    let mut component = vec![usize::MAX; n];
    let mut order = Vec::with_capacity(n);
    let mut stack = Vec::new();
    for root in 0..n {
        if component[root] != usize::MAX {
            continue;
        }
        let start = order.len();
        stack.push((root, false));
        while let Some((i, exiting)) = stack.pop() {
            if exiting {
                order.push(i);
            } else if component[i] == usize::MAX {
                component[i] = root;
                stack.push((i, true));
                stack.extend(blocks[i].successors.iter().rev().map(|&s| (s, false)));
            }
        }
        order[start..].reverse();
    }
    let mut rank = vec![0; n];
    for (r, &i) in order.iter().enumerate() {
        rank[i] = r;
    }
    let mut idom = vec![usize::MAX; n];
    for i in 0..n {
        if component[i] == i {
            idom[i] = i;
        }
    }
    loop {
        let mut changed = false;
        for &i in &order {
            if component[i] == i {
                continue;
            }
            let mut predecessors = blocks[i]
                .predecessors
                .iter()
                .copied()
                .filter(|&p| component[p] == component[i] && idom[p] != usize::MAX);
            let Some(mut parent) = predecessors.next() else {
                continue;
            };
            for mut p in predecessors {
                while p != parent {
                    while rank[p] > rank[parent] {
                        p = idom[p];
                    }
                    while rank[parent] > rank[p] {
                        parent = idom[parent];
                    }
                }
            }
            changed |= idom[i] != parent;
            idom[i] = parent;
        }
        if !changed {
            break;
        }
    }
    // Assign interval numbers to the dominator forest, so dominance tests
    // are constant time even in functions with thousands of blocks.
    let mut children = vec![Vec::new(); n];
    for (i, &p) in idom.iter().enumerate() {
        if p != i {
            children[p].push(i);
        }
    }
    let mut entry = vec![0; n];
    let mut exit = vec![0; n];
    let mut clock = 0;
    for (root, &parent) in idom.iter().enumerate() {
        if parent != root {
            continue;
        }
        stack.push((root, false));
        while let Some((i, exiting)) = stack.pop() {
            if exiting {
                exit[i] = clock;
            } else {
                entry[i] = clock;
                clock += 1;
                stack.push((i, true));
                stack.extend(children[i].iter().rev().map(|&child| (child, false)));
            }
        }
    }
    (entry, exit)
}

fn keep(instr: &Instruction) -> bool {
    !instr.is_invalid()
        && instr.flow_control() == FlowControl::Next
        && !matches!(
            instr.mnemonic(),
            Mnemonic::Ret | Mnemonic::Nop | Mnemonic::Int3 | Mnemonic::Ud2 | Mnemonic::Endbr64
        )
}

fn natural_loops(
    instructions: &[Instruction],
    blocks: &[Block],
    innermost_only: bool,
) -> Vec<NaturalLoop> {
    if !blocks
        .iter()
        .enumerate()
        .any(|(i, b)| b.successors.iter().any(|&s| s <= i))
    {
        return Vec::new();
    }
    let (entry, exit) = dominators(blocks);
    let dominates =
        |head: usize, node: usize| entry[head] <= entry[node] && entry[node] < exit[head];
    let mut depth = vec![0usize; blocks.len()];
    let mut seen = vec![usize::MAX; blocks.len()];
    let mut candidates = Vec::new();
    let mut members = Vec::new();
    let mut stack = Vec::new();
    for head in 0..blocks.len() {
        // Union all natural loops with this header, including self-loops.
        stack.extend(
            blocks[head]
                .predecessors
                .iter()
                .copied()
                .filter(|&p| dominates(head, p)),
        );
        if stack.is_empty() {
            continue;
        }
        members.clear();
        seen[head] = head;
        members.push(head);
        while let Some(i) = stack.pop() {
            if seen[i] == head || !dominates(head, i) {
                continue;
            }
            seen[i] = head;
            members.push(i);
            stack.extend(blocks[i].predecessors.iter().copied());
        }
        let mut count = 0;
        for &i in &members {
            depth[i] += 1;
            count += blocks[i].end - blocks[i].start;
        }
        // The size limit applies to the decoded loop before stripping its
        // branch terminators and padding from the assembly sent to MCA.
        let start_va = instructions[blocks[head].start].ip();
        let region = if (3..=MAX_REGION_INSTRUCTIONS).contains(&count) {
            members.sort_unstable();
            // A compiler can place a dominated latch before its header in the
            // function's address layout. Begin the linearized iteration at the
            // actual header even in that case.
            let header_index = members
                .binary_search(&head)
                .expect("loop contains its header");
            members.rotate_left(header_index);
            let body: Vec<_> = members
                .iter()
                .flat_map(|&i| instructions[blocks[i].start..blocks[i].end].iter().copied())
                .filter(keep)
                .collect();
            (!body.is_empty()).then_some(McaRegion {
                start_va,
                is_loop: true,
                instructions: body,
            })
        } else {
            None
        };
        candidates.push(NaturalLoop {
            head,
            info: LoopInfo {
                start_va,
                instruction_count: count,
                modelable: region.is_some(),
            },
            region,
        });
    }
    let max_depth = depth.iter().copied().max().unwrap_or(0);
    // For default selection only the deepest loop headers qualify; an
    // oversized inner loop must not silently turn its containing outer loop
    // into the modeled region.
    candidates
        .into_iter()
        .filter(|candidate| !innermost_only || depth[candidate.head] == max_depth)
        .collect()
}

/// Rank only the bounded loop candidates, using the existing analyzer's exact
/// SIMD compute taxonomy instead of maintaining a second mnemonic table.
/// Synthetic spans contain only the original bytes of the emitted instructions;
/// their addresses are irrelevant to the compute-class counts used here.
fn best_loop(
    span: &FunctionSpan,
    mut candidates: Vec<(McaRegion, usize)>,
) -> Result<Option<McaRegion>, String> {
    if candidates.len() <= 1 {
        return Ok(candidates.pop().map(|(region, _)| region));
    }
    let mut image = LoadedImage::default();
    let mut address = 0x1000u64;
    for (region, _) in &candidates {
        let mut bytes = Vec::new();
        for instr in &region.instructions {
            let offset = usize::try_from(instr.ip().wrapping_sub(span.start_va))
                .map_err(|_| "MCA region instruction offset overflow")?;
            let end = offset
                .checked_add(instr.len())
                .ok_or("MCA region instruction length overflow")?;
            bytes.extend_from_slice(
                span.bytes
                    .get(offset..end)
                    .ok_or("MCA region instruction outside function")?,
            );
        }
        let end_va = address
            .checked_add(bytes.len() as u64)
            .ok_or("MCA candidate address overflow")?;
        image.functions.push(FunctionSpan {
            start_va: address,
            end_va,
            bytes,
            ..FunctionSpan::default()
        });
        address = end_va;
    }
    let report = analyze_image(&image, &AuditConfig::default())?;
    let filter = FilterSpec::default().compute();
    Ok(candidates
        .into_iter()
        .zip(report.functions)
        .max_by(|((a, a_count), a_stats), ((b, b_count), b_stats)| {
            let a_compute = a_stats.stats.simd.sum(&filter);
            let b_compute = b_stats.stats.simd.sum(&filter);
            // Compare rational densities exactly and prefer larger loops on a tie.
            (a_compute * *b_count as u64)
                .cmp(&(b_compute * *a_count as u64))
                .then_with(|| a_count.cmp(b_count))
                .then_with(|| b.start_va.cmp(&a.start_va))
        })
        .map(|((region, _), _)| region))
}

fn stack_register(instr: &Instruction, reg: Register) -> bool {
    instr.op_count() > 0 && instr.op0_kind() == OpKind::Register && instr.op0_register() == reg
}

fn saved_gpr(reg: Register) -> bool {
    matches!(
        reg,
        Register::RBX
            | Register::RBP
            | Register::RSI
            | Register::RDI
            | Register::R12
            | Register::R13
            | Register::R14
            | Register::R15
    )
}

fn frame_offset(instr: &Instruction, dest: Register, base: Register) -> Option<i64> {
    if !stack_register(instr, dest) {
        return None;
    }
    match instr.mnemonic() {
        Mnemonic::Mov if instr.op1_kind() == OpKind::Register && instr.op1_register() == base => {
            Some(0)
        }
        Mnemonic::Lea
            if instr.op1_kind() == OpKind::Memory
                && instr.memory_base() == base
                && instr.memory_index() == Register::None =>
        {
            Some(instr.memory_displacement64() as i64)
        }
        _ => None,
    }
}

fn stack_amount(instr: &Instruction, mnemonic: Mnemonic) -> Option<i64> {
    if instr.mnemonic() == mnemonic
        && stack_register(instr, Register::RSP)
        && matches!(
            instr.op1_kind(),
            OpKind::Immediate8to64 | OpKind::Immediate32to64
        )
    {
        let amount = instr.immediate(1) as i64;
        (amount >= 0).then_some(amount)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct SavedSlot {
    register: Register,
    offset: i64,
}

/// A stack coordinate relative to RSP at function entry. We only interpret
/// known frame operations in the boundary scans; unknown coordinates cannot
/// prove a save/restore match.
struct Frame {
    sp: Option<i64>,
    bp: Option<i64>,
}

impl Frame {
    fn new() -> Self {
        Self {
            sp: Some(0),
            bp: None,
        }
    }

    fn stack_move(&self, instr: &Instruction, save: bool) -> Option<SavedSlot> {
        if instr.op_count() != 2
            || instr.has_op_mask()
            || instr.memory_index() != Register::None
            || matches!(instr.segment_prefix(), Register::FS | Register::GS)
        {
            return None;
        }
        let (mem, reg) = if save { (0, 1) } else { (1, 0) };
        if instr.op_kind(mem) != OpKind::Memory || instr.op_kind(reg) != OpKind::Register {
            return None;
        }
        let register = instr.op_register(reg);
        let supported = match instr.mnemonic() {
            Mnemonic::Mov => saved_gpr(register),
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
            | Mnemonic::Vmovdqa32
            | Mnemonic::Vmovdqa64
            | Mnemonic::Vmovdqu32
            | Mnemonic::Vmovdqu64 => register.is_xmm() && (6..16).contains(&register.number()),
            _ => false,
        };
        if !supported {
            return None;
        }
        let base = match instr.memory_base() {
            Register::RSP => self.sp,
            Register::RBP => self.bp,
            _ => None,
        }?;
        Some(SavedSlot {
            register,
            offset: base.checked_add(instr.memory_displacement64() as i64)?,
        })
    }
}

/// Each entry is one boundary instruction; Some(slot) must have a proven
/// matching counterpart before it is eligible for trimming.
fn entry_scaffold(body: &[Instruction]) -> Vec<Option<SavedSlot>> {
    let mut frame = Frame::new();
    let mut prefix = Vec::new();
    for instr in body {
        if matches!(instr.mnemonic(), Mnemonic::Nop | Mnemonic::Endbr64) {
            prefix.push(None);
        } else if instr.mnemonic() == Mnemonic::Push
            && instr.op0_kind() == OpKind::Register
            && saved_gpr(instr.op0_register())
        {
            frame.sp = frame.sp.and_then(|sp| sp.checked_sub(8));
            let Some(offset) = frame.sp else { break };
            prefix.push(Some(SavedSlot {
                register: instr.op0_register(),
                offset,
            }));
        } else if let Some(amount) = stack_amount(instr, Mnemonic::Sub) {
            frame.sp = frame.sp.and_then(|sp| sp.checked_sub(amount));
            prefix.push(None);
        } else if let Some(offset) = frame_offset(instr, Register::RBP, Register::RSP) {
            frame.bp = frame.sp.and_then(|sp| sp.checked_add(offset));
            prefix.push(None);
        } else if let Some(slot) = frame.stack_move(instr, true) {
            prefix.push(Some(slot));
        } else {
            break;
        }
    }
    prefix
}

fn exit_scaffold(body: &[Instruction]) -> Vec<Option<SavedSlot>> {
    // At a normal x86-64 return, RSP is back at its entry coordinate.
    // Reverse the known teardown operations to locate preceding restores.
    let mut frame = Frame::new();
    let mut suffix = Vec::new();
    for instr in body.iter().rev() {
        if matches!(instr.mnemonic(), Mnemonic::Nop | Mnemonic::Ret) {
            suffix.push(None);
        } else if instr.mnemonic() == Mnemonic::Pop
            && instr.op0_kind() == OpKind::Register
            && saved_gpr(instr.op0_register())
        {
            frame.sp = frame.sp.and_then(|sp| sp.checked_sub(8));
            let Some(offset) = frame.sp else { break };
            if instr.op0_register() == Register::RBP {
                frame.bp = None;
            }
            suffix.push(Some(SavedSlot {
                register: instr.op0_register(),
                offset,
            }));
        } else if instr.mnemonic() == Mnemonic::Leave {
            frame.bp = frame.sp.and_then(|sp| sp.checked_sub(8));
            frame.sp = None;
            let Some(offset) = frame.bp else { break };
            suffix.push(Some(SavedSlot {
                register: Register::RBP,
                offset,
            }));
        } else if let Some(amount) = stack_amount(instr, Mnemonic::Add) {
            frame.sp = frame.sp.and_then(|sp| sp.checked_sub(amount));
            suffix.push(None);
        } else if let Some(offset) = frame_offset(instr, Register::RSP, Register::RBP) {
            frame.bp = frame.sp.and_then(|sp| sp.checked_sub(offset));
            frame.sp = None;
            suffix.push(None);
        } else if let Some(slot) = frame.stack_move(instr, false) {
            suffix.push(Some(slot));
        } else {
            break;
        }
    }
    suffix
}

fn reachable_blocks(blocks: &[Block]) -> Vec<bool> {
    let mut reachable = vec![false; blocks.len()];
    let mut pending = vec![0];
    while let Some(i) = pending.pop() {
        if !reachable[i] {
            reachable[i] = true;
            pending.extend(blocks[i].successors.iter().copied());
        }
    }
    reachable
}

fn straight_line(instructions: &[Instruction], blocks: &[Block]) -> Option<McaRegion> {
    // Prefer a real contiguous block over concatenating mutually exclusive
    // branch arms. Trim only boundary scaffolding, never interior stack use.
    let reachable = reachable_blocks(blocks);
    let prefix = entry_scaffold(&instructions[..blocks[0].end]);
    let suffixes: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(i, block)| {
            if reachable[i] && instructions[block.end - 1].flow_control() == FlowControl::Return {
                exit_scaffold(&instructions[block.start..block.end])
            } else {
                Vec::new()
            }
        })
        .collect();
    let saves: Vec<_> = prefix.iter().flatten().copied().collect();
    // Trim paired saves only if each reachable return restores the complete
    // set at the same stack coordinates. Otherwise preserve those accesses.
    let return_count = blocks
        .iter()
        .enumerate()
        .filter(|(i, block)| {
            reachable[*i] && instructions[block.end - 1].flow_control() == FlowControl::Return
        })
        .count();
    let paired = return_count != 0
        && suffixes.iter().filter(|suffix| !suffix.is_empty()).count() == return_count
        && saves
            .iter()
            .enumerate()
            .all(|(i, slot)| !saves[..i].contains(slot))
        && suffixes
            .iter()
            .filter(|suffix| !suffix.is_empty())
            .all(|suffix| {
                let restored: Vec<_> = suffix.iter().flatten().copied().collect();
                restored.len() == saves.len() && saves.iter().all(|slot| restored.contains(slot))
            });
    let trim_count = |scaffold: &[Option<SavedSlot>]| {
        scaffold
            .iter()
            .take_while(|slot| paired || slot.is_none())
            .count()
    };
    let candidate = |(i, block): (usize, &Block)| {
        let mut body = &instructions[block.start..block.end];
        if i == 0 {
            body = &body[trim_count(&prefix)..];
        }
        let suffix_len = trim_count(&suffixes[i]).min(body.len());
        body = &body[..body.len() - suffix_len];
        while body.first().is_some_and(|i| !keep(i)) {
            body = &body[1..];
        }
        let start_va = body.first()?.ip();
        let instructions: Vec<_> = body
            .iter()
            .copied()
            .filter(keep)
            .take(MAX_REGION_INSTRUCTIONS)
            .collect();
        Some((
            reachable[i],
            McaRegion {
                start_va,
                is_loop: false,
                instructions,
            },
        ))
    };
    blocks
        .iter()
        .enumerate()
        .filter_map(candidate)
        .max_by(|(a_reachable, a), (b_reachable, b)| {
            a_reachable
                .cmp(b_reachable)
                .then_with(|| a.instructions.len().cmp(&b.instructions.len()))
                .then_with(|| b.start_va.cmp(&a.start_va))
        })
        .map(|(_, region)| region)
}

fn decode_region_blocks(span: &FunctionSpan) -> Result<(Vec<Instruction>, Vec<Block>), String> {
    let instructions: Vec<_> =
        Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE)
            .into_iter()
            .collect();
    if instructions.is_empty() {
        return Err(format!(
            "no instructions in function at {:#x}",
            span.start_va
        ));
    }
    let blocks = blocks(&instructions);
    Ok((instructions, blocks))
}

/// Decode from the loaded bytes, without requiring source or symbols.
pub(crate) fn select_region(span: &FunctionSpan) -> Result<McaRegion, String> {
    let (instructions, blocks) = decode_region_blocks(span)?;
    let candidates = natural_loops(&instructions, &blocks, true)
        .into_iter()
        .filter_map(|candidate| {
            candidate
                .region
                .map(|region| (region, candidate.info.instruction_count))
        })
        .collect();
    best_loop(span, candidates)?
        .or_else(|| straight_line(&instructions, &blocks))
        .ok_or_else(|| {
            format!(
                "no modelable instructions in function at {:#x}",
                span.start_va
            )
        })
}

/// Enumerate every modelable natural loop, including enclosing and disjoint
/// loops, in increasing header address order. If no loop can be modeled, use
/// the same bounded straight-line fallback as the default selection.
pub(crate) fn select_regions(span: &FunctionSpan) -> Result<Vec<McaRegion>, String> {
    let (instructions, blocks) = decode_region_blocks(span)?;
    let regions: Vec<_> = natural_loops(&instructions, &blocks, false)
        .into_iter()
        .filter_map(|candidate| candidate.region)
        .collect();
    if !regions.is_empty() {
        return Ok(regions);
    }
    straight_line(&instructions, &blocks)
        .map(|region| vec![region])
        .ok_or_else(|| {
            format!(
                "no modelable instructions in function at {:#x}",
                span.start_va
            )
        })
}

/// Enumerate detected loop headers even when their bodies cannot be modeled.
pub(crate) fn loop_inventory(span: &FunctionSpan) -> Result<Vec<LoopInfo>, String> {
    let (instructions, blocks) = decode_region_blocks(span)?;
    Ok(natural_loops(&instructions, &blocks, false)
        .into_iter()
        .map(|candidate| candidate.info)
        .collect())
}

fn render_regions(regions: &[McaRegion]) -> String {
    use std::fmt::Write as _;
    let mut output = String::new();
    let mut formatter = GasFormatter::new();
    formatter.options_mut().set_rip_relative_addresses(true);
    formatter.options_mut().set_show_zero_displacements(true);
    for (id, region) in regions.iter().enumerate() {
        writeln!(output, "# LLVM-MCA-BEGIN region{id}").expect("writing to String cannot fail");
        for mut instr in region.instructions.iter().copied() {
            if instr.is_ip_rel_memory_operand() {
                let target = if instr.memory_base() == Register::EIP {
                    u64::from(instr.next_ip32())
                } else {
                    instr.next_ip()
                };
                instr.set_memory_displacement64(target);
            }
            formatter.format(&instr, &mut output);
            output.push('\n');
        }
        output.push_str("# LLVM-MCA-END\n");
    }
    output
}

fn executable(path: &Path) -> bool {
    let Ok(metadata) = path.metadata() else {
        return false;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        metadata.is_file()
    }
}

fn rustc_tool() -> Option<PathBuf> {
    let sysroot = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .ok()?;
    if !sysroot.status.success() {
        return None;
    }
    let sysroot = std::str::from_utf8(&sysroot.stdout).ok()?.trim();
    let vv = Command::new("rustc").arg("-vV").output().ok()?;
    if !vv.status.success() {
        return None;
    }
    let host = std::str::from_utf8(&vv.stdout)
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("host: "))?
        .trim();
    crate::ir::find_llvm_tool(Path::new(sysroot), host, "llvm-mca")
        .ok()
        .filter(|path| executable(path))
}

pub(crate) fn discover_llvm_mca(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if !executable(path) {
            return Err(format!(
                "--llvm-mca path is not an executable file: {}",
                path.display()
            ));
        }
        return env::current_dir()
            .map(|dir| dir.join(path))
            .map_err(|e| format!("resolve --llvm-mca path: {e}"));
    }
    if let Some(tool) = rustc_tool() {
        return Ok(tool);
    }
    let name = if cfg!(windows) {
        "llvm-mca.exe"
    } else {
        "llvm-mca"
    };
    if let Some(paths) = env::var_os("PATH") {
        for dir in env::split_paths(&paths) {
            let path = dir.join(name);
            if executable(&path) {
                return env::current_dir()
                    .map(|cwd| cwd.join(path))
                    .map_err(|e| format!("resolve llvm-mca path: {e}"));
            }
        }
    }
    Err(
        "llvm-mca not found in the Rust sysroot or PATH; install LLVM or supply --llvm-mca <path>"
            .into(),
    )
}

#[derive(Debug)]
enum RunError {
    Global(String),
    Region(String),
}

impl RunError {
    fn into_message(self) -> String {
        match self {
            Self::Global(message) | Self::Region(message) => message,
        }
    }
}

// CPU and model diagnostics are global even when LLVM exits successfully or
// also reports a source-level diagnostic. Unknown process diagnostics are
// global rather than guessing that retrying smaller input can resolve them.
fn diagnostic_error(diagnostics: &str, message: String) -> RunError {
    let lower = diagnostics.to_ascii_lowercase();
    let global = [
        "not a recognized processor",
        "unknown cpu",
        "invalid cpu",
        "unsupported cpu",
        "unknown target",
        "unable to get target",
        "unable to find target",
        "unable to find instruction-level scheduling information",
        "no scheduling model",
        "no scheduling information",
        "unknown command line argument",
        "unknown argument",
        "unrecognized option",
    ];
    if global.iter().any(|pattern| lower.contains(pattern)) {
        return RunError::Global(message);
    }
    let region = [
        "<stdin>:",
        "unsupported instruction",
        "instruction is unsupported",
        "invalid instruction",
        "invalid operand for instruction",
        "unrecognized instruction mnemonic",
        "no assembly instructions found",
        "no instructions found",
        "empty code region",
    ];
    if region.iter().any(|pattern| lower.contains(pattern)) {
        RunError::Region(message)
    } else {
        RunError::Global(message)
    }
}

fn run(
    tool: &Path,
    mcpu: &str,
    dispatch_width: Option<u32>,
    regions: &[McaRegion],
    mode: &[&str],
) -> Result<String, RunError> {
    if dispatch_width == Some(0) {
        return Err(RunError::Global(
            "llvm-mca dispatch width must be positive".into(),
        ));
    }
    let assembly = render_regions(regions);
    let mut command = Command::new(tool);
    command
        .arg("-mtriple=x86_64-unknown-linux-gnu")
        .arg(format!("-mcpu={mcpu}"));
    if let Some(width) = dispatch_width {
        command.arg(format!("-dispatch={width}"));
    }
    let mut child = command
        .arg("-skip-unsupported-instructions=any")
        .args(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            RunError::Global(format!(
                "failed to start llvm-mca ({}): {e}",
                tool.display()
            ))
        })?;
    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err(RunError::Global("llvm-mca stdin unavailable".into()));
    };
    // Read stdout and stderr while writing stdin: large batches can otherwise
    // deadlock when both sides fill their respective pipe buffers.
    let (output, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(assembly.as_bytes()));
        let output = child.wait_with_output();
        (output, writer.join())
    });
    let output =
        output.map_err(|e| RunError::Global(format!("failed to wait for llvm-mca: {e}")))?;
    let diagnostics = String::from_utf8(output.stderr)
        .map_err(|e| RunError::Global(format!("llvm-mca diagnostics are not UTF-8: {e}")))?;
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| RunError::Global(format!("llvm-mca output is not UTF-8: {e}")))?;
    written
        .map_err(|_| RunError::Global("llvm-mca stdin writer failed".into()))?
        .map_err(|e| {
            RunError::Global(format!(
                "failed to write llvm-mca input: {e}; {}",
                diagnostics.trim()
            ))
        })?;
    if !output.status.success() {
        return Err(diagnostic_error(
            &diagnostics,
            format!(
                "llvm-mca failed ({}): {}",
                output.status,
                diagnostics.trim()
            ),
        ));
    }
    // LLVM can exit zero after assembler errors and skip unsupported
    // instructions. Fail closed rather than report partial simulation results.
    if !diagnostics.trim().is_empty() {
        return Err(diagnostic_error(
            &diagnostics,
            format!("llvm-mca reported diagnostics: {}", diagnostics.trim()),
        ));
    }
    Ok(stdout)
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct JsonReport {
    code_regions: Vec<JsonRegion>,
    target_info: JsonTarget,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct JsonTarget {
    resources: Vec<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct JsonRegion {
    name: String,
    instructions: Vec<String>,
    summary_view: JsonSummary,
    resource_pressure_view: JsonPressure,
}

#[derive(Deserialize)]
struct JsonSummary {
    #[serde(rename = "DispatchWidth", default)]
    dispatch_width: Option<u32>,
    #[serde(rename = "IPC")]
    ipc: f64,
    #[serde(rename = "BlockRThroughput")]
    block_rthroughput: f64,
    #[serde(rename = "TotaluOps")]
    total_uops: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct JsonPressure {
    resource_pressure_info: Vec<JsonResource>,
}

#[derive(Deserialize)]
#[serde(rename_all = "PascalCase")]
struct JsonResource {
    instruction_index: usize,
    resource_index: usize,
    resource_usage: f64,
}

fn parse_summary(text: &str, mcpu: &str, counts: &[usize]) -> Result<Vec<McaMetrics>, RunError> {
    let report: JsonReport = serde_json::from_str(text)
        .map_err(|e| RunError::Global(format!("invalid llvm-mca JSON: {e}")))?;
    if report.code_regions.len() != counts.len() {
        return Err(RunError::Region(format!(
            "llvm-mca returned {} regions; expected {}",
            report.code_regions.len(),
            counts.len()
        )));
    }
    report.code_regions.into_iter().zip(counts).enumerate().map(|(id, (region, &count))| {
        let expected = format!("region{id}");
        if region.name != expected {
            return Err(RunError::Region(format!("llvm-mca region mismatch: expected {expected}, got {}", region.name)));
        }
        let n = region.instructions.len();
        if n == 0 || n != count {
            return Err(RunError::Region(format!("llvm-mca returned an invalid instruction count for {expected}: {n} (emitted {count})")));
        }
        let summary = region.summary_view;
        if summary.dispatch_width == Some(0) {
            return Err(RunError::Global("llvm-mca reported a zero dispatch width".into()));
        }
        if !summary.ipc.is_finite() || summary.ipc < 0.0 || !summary.block_rthroughput.is_finite() || summary.block_rthroughput < 0.0 {
            return Err(RunError::Region(format!("invalid llvm-mca summary metrics for {expected}")));
        }
        let mut top: Option<(usize, f64)> = None;
        let mut positive_individual = false;
        for resource in region.resource_pressure_view.resource_pressure_info {
            if resource.instruction_index > n || resource.resource_index >= report.target_info.resources.len()
                || !resource.resource_usage.is_finite() || resource.resource_usage < 0.0
            {
                return Err(RunError::Region(format!("invalid llvm-mca resource pressure for {expected}")));
            }
            // Index N is the aggregate pressure over the complete region,
            // not the per-instruction entries 0..N-1.
            positive_individual |= resource.instruction_index < n && resource.resource_usage > 0.0;
            if resource.instruction_index == n && resource.resource_usage > 0.0
                && top.is_none_or(|(index, usage)| resource.resource_usage > usage
                    || resource.resource_usage == usage && resource.resource_index < index)
            {
                top = Some((resource.resource_index, resource.resource_usage));
            }
        }
        if positive_individual && top.is_none() {
            return Err(RunError::Region(format!("llvm-mca omitted aggregate resource pressure for {expected}")));
        }
        Ok(McaMetrics {
            mcpu: mcpu.to_owned(),
            dispatch_width: summary.dispatch_width,
            region_rva: None,
            region_is_loop: None,
            ipc: summary.ipc,
            block_rthroughput: summary.block_rthroughput,
            total_uops: summary.total_uops,
            bottleneck: top.map(|(index, _)| report.target_info.resources[index].clone()),
        })
    }).collect()
}

// Retry only a failed slice, splitting it into two disjoint contiguous
// slices. Region labels are local to each process; strict parsing verifies
// their order/count before any results are appended to the original order.
fn isolate_summary(
    regions: &[McaRegion],
    attempt: &mut impl FnMut(&[McaRegion]) -> Result<Vec<McaMetrics>, RunError>,
    results: &mut Vec<Result<McaMetrics, String>>,
) -> Result<(), String> {
    if regions.is_empty() {
        return Ok(());
    }
    let outcome = attempt(regions).and_then(|metrics| {
        if metrics.len() == regions.len() {
            Ok(metrics)
        } else {
            Err(RunError::Region(format!(
                "llvm-mca returned {} regions; expected {}",
                metrics.len(),
                regions.len()
            )))
        }
    });
    match outcome {
        Ok(metrics) => results.extend(metrics.into_iter().map(Ok)),
        Err(RunError::Global(message)) => return Err(message),
        Err(RunError::Region(message)) if regions.len() == 1 => results.push(Err(message)),
        Err(RunError::Region(_)) => {
            let (left, right) = regions.split_at(regions.len() / 2);
            isolate_summary(left, attempt, results)?;
            isolate_summary(right, attempt, results)?;
        }
    }
    Ok(())
}

/// Analyze all selected regions in one process on the successful path.
/// Isolate regional failures by bisection (at most 2N-1 attempts).
/// Each result corresponds to the original region at the same index.
/// Global tool/contract failures abort the whole operation.
pub(crate) fn run_summary(
    tool: &Path,
    mcpu: &str,
    dispatch_width: Option<u32>,
    regions: &[McaRegion],
) -> Result<Vec<Result<McaMetrics, String>>, String> {
    let mut results = Vec::with_capacity(regions.len());
    isolate_summary(
        regions,
        &mut |slice| {
            let counts: Vec<_> = slice.iter().map(McaRegion::instruction_count).collect();
            let output = run(tool, mcpu, dispatch_width, slice, &["-json"])?;
            let metrics = parse_summary(&output, mcpu, &counts)?;
            if let Some(width) = dispatch_width
                && metrics
                    .iter()
                    .any(|metric| metric.dispatch_width != Some(width))
            {
                return Err(RunError::Global(format!(
                    "llvm-mca did not report the requested dispatch width {width}"
                )));
            }
            Ok(metrics)
        },
        &mut results,
    )?;
    Ok(results)
}

pub(crate) fn run_detail(
    tool: &Path,
    mcpu: &str,
    dispatch_width: Option<u32>,
    region: &McaRegion,
) -> Result<String, String> {
    let output = run(
        tool,
        mcpu,
        dispatch_width,
        std::slice::from_ref(region),
        &["-bottleneck-analysis", "-timeline"],
    )
    .map_err(RunError::into_message)?;
    if output.trim().is_empty() {
        return Err("llvm-mca returned no detail output".into());
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const BASE: u64 = 0x1000;

    fn span(bytes: &[u8]) -> FunctionSpan {
        FunctionSpan {
            start_va: BASE,
            end_va: BASE + bytes.len() as u64,
            bytes: bytes.to_vec(),
            ..FunctionSpan::default()
        }
    }

    fn mnemonics(region: &McaRegion) -> Vec<Mnemonic> {
        region
            .instructions
            .iter()
            .map(Instruction::mnemonic)
            .collect()
    }

    #[test]
    fn chooses_innermost_natural_loop() {
        let function = span(&[
            0xb8, 2, 0, 0, 0, // mov eax,2
            0xb9, 3, 0, 0, 0, // outer: mov ecx,3
            0x0f, 0x58, 0xc1, // inner: addps xmm0,xmm1
            0x0f, 0x59, 0xc2, // mulps xmm0,xmm2
            0xff, 0xc9, // dec ecx
            0x75, 0xf6, // jne inner
            0xff, 0xc8, // dec eax
            0x75, 0xed, // jne outer
            0xc3,
        ]);
        let region = select_region(&function).unwrap();
        assert!(region.is_loop);
        assert_eq!(region.start_va, BASE + 10);
        assert_eq!(
            mnemonics(&region),
            [Mnemonic::Addps, Mnemonic::Mulps, Mnemonic::Dec]
        );
        let regions = select_regions(&function).unwrap();
        assert_eq!(regions.len(), 2);
        assert_eq!(regions[0].start_va, BASE + 5);
        assert_eq!(regions[1].start_va, BASE + 10);
        assert_eq!(
            mnemonics(&regions[0]),
            [
                Mnemonic::Mov,
                Mnemonic::Addps,
                Mnemonic::Mulps,
                Mnemonic::Dec,
                Mnemonic::Dec
            ]
        );
        assert_eq!(mnemonics(&regions[1]), mnemonics(&region));
    }

    #[test]
    fn enumerates_disjoint_loops_even_at_different_depths() {
        let function = span(&[
            0xb9, 3, 0, 0, 0, // outer: mov ecx,3
            0x0f, 0x58, 0xc1, // inner: addps xmm0,xmm1
            0xff, 0xc9, // dec ecx
            0x75, 0xf9, // jne inner
            0xff, 0xc8, // dec eax
            0x75, 0xf0, // jne outer
            0x0f, 0x59, 0xc2, // disjoint: mulps xmm0,xmm2
            0xff, 0xca, // dec edx
            0x75, 0xf9, // jne disjoint
            0xc3,
        ]);
        let regions = select_regions(&function).unwrap();
        assert!(regions.iter().all(|region| region.is_loop));
        assert_eq!(
            regions
                .iter()
                .map(|region| region.start_va)
                .collect::<Vec<_>>(),
            [BASE, BASE + 5, BASE + 16]
        );
        assert_eq!(mnemonics(&regions[2]), [Mnemonic::Mulps, Mnemonic::Dec]);
        assert_eq!(select_region(&function).unwrap().start_va, BASE + 5);
    }

    #[test]
    fn linearizes_from_actual_header_excluding_nonmembers() {
        let function = span(&[
            0xeb, 0x0a, // entry: jmp header
            0x0f, 0x58, 0xc1, // body: addps xmm0,xmm1
            0xff, 0xc9, // dec ecx
            0xeb, 0x03, // jmp header (forward latch)
            0x0f, 0x57, 0xc0, // unreachable gap: xorps xmm0,xmm0
            0x85, 0xc9, // header: test ecx,ecx
            0x75, 0xf2, // jne body
            0xc3,
        ]);
        let regions = select_regions(&function).unwrap();
        assert_eq!(regions.len(), 1);
        let region = &regions[0];
        assert!(region.is_loop);
        assert_eq!(region.start_va, BASE + 12);
        assert_eq!(
            mnemonics(region),
            [Mnemonic::Test, Mnemonic::Addps, Mnemonic::Dec]
        );
        assert_eq!(
            mnemonics(&select_region(&function).unwrap()),
            mnemonics(region)
        );
    }

    #[test]
    fn unions_multiple_latches_into_one_header_region() {
        let function = span(&[
            0x85, 0xc0, // header: test eax,eax
            0x74, 0x05, // je second latch
            0x0f, 0x58, 0xc1, // first: addps xmm0,xmm1
            0xeb, 0xf7, // jmp header
            0x0f, 0x59, 0xc2, // second: mulps xmm0,xmm2
            0xff, 0xc9, // dec ecx
            0x75, 0xf0, // jne header
            0xc3,
        ]);
        let regions = select_regions(&function).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_va, BASE);
        assert_eq!(
            mnemonics(&regions[0]),
            [
                Mnemonic::Test,
                Mnemonic::Addps,
                Mnemonic::Mulps,
                Mnemonic::Dec
            ]
        );
    }

    #[test]
    fn branch_only_header_keeps_exact_address() {
        let function = span(&[
            0xeb, 0x05, // entry: jmp header
            0x0f, 0x58, 0xc1, // body: addps xmm0,xmm1
            0xeb, 0x00, // jmp header
            0x75, 0xf9, // header: jne body
            0xc3,
        ]);
        let regions = select_regions(&function).unwrap();
        let inventory = loop_inventory(&function).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(inventory.len(), 1);
        assert_eq!(regions[0].start_va, BASE + 7);
        assert_eq!(inventory[0].start_va, BASE + 7);
        assert_eq!(inventory[0].instruction_count, 3);
        assert!(inventory[0].modelable);
        assert_eq!(mnemonics(&regions[0]), [Mnemonic::Addps]);
    }

    #[test]
    fn inventory_reports_unmodelable_headers_and_keeps_modelable_siblings() {
        let function = span(&[
            0xff, 0xc8, // short loop: dec eax
            0x75, 0xfc, // jne short loop
            0x0f, 0x58, 0xc1, // modelable loop: addps xmm0,xmm1
            0xff, 0xc9, // dec ecx
            0x75, 0xf9, // jne modelable loop
            0xc3,
        ]);
        let inventory = loop_inventory(&function).unwrap();
        assert_eq!(inventory.len(), 2);
        assert_eq!(inventory[0].start_va, BASE);
        assert_eq!(inventory[0].instruction_count, 2);
        assert!(!inventory[0].modelable);
        assert_eq!(inventory[1].start_va, BASE + 4);
        assert_eq!(inventory[1].instruction_count, 3);
        assert!(inventory[1].modelable);
        let regions = select_regions(&function).unwrap();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].start_va, BASE + 4);
    }

    #[test]
    fn equal_depth_uses_exact_compute_density() {
        let function = span(&[
            0x0f, 0x28, 0xc1, // first: movaps xmm0,xmm1
            0x0f, 0x57, 0xd2, // xorps xmm2,xmm2 (zero idiom)
            0x0f, 0xc6, 0xc1, 0, // shufps xmm0,xmm1,0
            0xff, 0xc8, // dec eax
            0x75, 0xf2, // jne first
            0x0f, 0x58, 0xc1, // second: addps xmm0,xmm1
            0x66, 0x0f, 0xfe, 0xc1, // paddd xmm0,xmm1
            0x0f, 0x51, 0xc2, // sqrtps xmm0,xmm2
            0xff, 0xc9, // dec ecx
            0x75, 0xf2, // jne second
            0xc3,
        ]);
        let region = select_region(&function).unwrap();
        assert!(region.is_loop);
        assert_eq!(region.start_va, BASE + 14);
        assert_eq!(
            mnemonics(&region),
            [
                Mnemonic::Addps,
                Mnemonic::Paddd,
                Mnemonic::Sqrtps,
                Mnemonic::Dec
            ]
        );
    }

    #[test]
    fn irreducible_back_edge_is_not_a_natural_loop() {
        let region = select_region(&span(&[
            0x85, 0xc0, // test eax,eax
            0x74, 5, // je B
            0x0f, 0x58, 0xc1, // A: addps xmm0,xmm1
            0xeb, 0, // jmp B
            0x0f, 0x59, 0xc2, // B: mulps xmm0,xmm2
            0xff, 0xc9, // dec ecx
            0x75, 0xf4, // jne A (A does not dominate B)
            0xc3,
        ]))
        .unwrap();
        assert!(!region.is_loop);
        assert_eq!(region.start_va, BASE + 9);
        assert_eq!(mnemonics(&region), [Mnemonic::Mulps, Mnemonic::Dec]);
    }

    fn jne(bytes: &mut Vec<u8>, target: usize) {
        let displacement = target as i32 - (bytes.len() as i32 + 6);
        bytes.extend([0x0f, 0x85]);
        bytes.extend(displacement.to_le_bytes());
    }

    #[test]
    fn oversized_inner_loop_falls_back_to_bounded_straight_line() {
        let mut bytes = vec![0xb9, 3, 0, 0, 0]; // outer: mov ecx,3
        let inner = bytes.len();
        for _ in 0..256 {
            bytes.extend([0x83, 0xc0, 1]); // add eax,1
        }
        bytes.extend([0xff, 0xc9]);
        jne(&mut bytes, inner);
        bytes.extend([0xff, 0xcf]);
        jne(&mut bytes, 0);
        bytes.push(0xc3);
        let function = span(&bytes);
        let inventory = loop_inventory(&function).unwrap();
        assert_eq!(inventory.len(), 2);
        assert_eq!(inventory[0].start_va, BASE);
        assert_eq!(inventory[1].start_va, BASE + inner as u64);
        assert!(inventory.iter().all(|entry| !entry.modelable));
        assert_eq!(inventory[1].instruction_count, 258);
        let regions = select_regions(&function).unwrap();
        assert_eq!(regions.len(), 1);
        assert!(!regions[0].is_loop);
        let region = select_region(&function).unwrap();
        assert!(!region.is_loop);
        assert_eq!(region.start_va, BASE + inner as u64);
        assert_eq!(region.instruction_count(), 256);
    }

    #[test]
    fn trims_matched_win64_saves_but_keeps_body_stack_accesses() {
        let region = select_region(&span(&[
            0x55, // push rbp
            0x48, 0x89, 0xe5, // mov rbp,rsp
            0x48, 0x83, 0xec, 0x28, // sub rsp,40
            0x0f, 0x29, 0x74, 0x24, 0x10, // movaps [rsp+16],xmm6
            0x0f, 0x58, 0xc1, // addps xmm0,xmm1
            0x0f, 0x29, 0x44, 0x24, 0x20, // movaps [rsp+32],xmm0
            0x0f, 0x28, 0x44, 0x24, 0x20, // movaps xmm0,[rsp+32]
            0x0f, 0x28, 0x74, 0x24, 0x10, // movaps xmm6,[rsp+16]
            0x48, 0x83, 0xc4, 0x28, // add rsp,40
            0x5d, 0xc3,
        ]))
        .unwrap();
        assert!(!region.is_loop);
        assert_eq!(region.start_va, BASE + 13);
        assert_eq!(
            mnemonics(&region),
            [Mnemonic::Addps, Mnemonic::Movaps, Mnemonic::Movaps]
        );
    }

    #[test]
    fn trims_frame_pointer_save_restore_and_leave() {
        let region = select_region(&span(&[
            0x55, // push rbp
            0x48, 0x89, 0xe5, // mov rbp,rsp
            0x48, 0x83, 0xec, 0x20, // sub rsp,32
            0x0f, 0x29, 0x75, 0xf0, // movaps [rbp-16],xmm6
            0x0f, 0x58, 0xc1, // addps xmm0,xmm1
            0x0f, 0x28, 0x75, 0xf0, // movaps xmm6,[rbp-16]
            0xc9, 0xc3, // leave; ret
        ]))
        .unwrap();
        assert_eq!(region.start_va, BASE + 12);
        assert_eq!(mnemonics(&region), [Mnemonic::Addps]);
    }

    #[test]
    fn unmatched_boundary_stack_moves_are_preserved() {
        let region = select_region(&span(&[
            0x48, 0x83, 0xec, 0x28, 0x0f, 0x29, 0x74, 0x24, 0x10, // save xmm6 at rsp+16
            0x0f, 0x58, 0xc1, 0x0f, 0x28, 0x74, 0x24, 0x20, // load xmm6 from a different slot
            0x48, 0x83, 0xc4, 0x28, 0xc3,
        ]))
        .unwrap();
        assert_eq!(
            mnemonics(&region),
            [Mnemonic::Movaps, Mnemonic::Addps, Mnemonic::Movaps]
        );
    }

    #[test]
    fn gas_emission_sanitizes_rip_and_strips_control_flow() {
        let region = select_region(&span(&[
            0x0f, 0x10, 0x05, 0x78, 0x56, 0x34, 0x12, // movups xmm0,[rip+0x12345678]
            0x90, 0x0f, 0x58, 0xc1, 0xe8, 0, 0, 0, 0, // call
            0x0f, 0x59, 0xc2, 0xff, 0xc9, 0x75, 0xe9, 0xc3, 0xcc, 0x0f, 0x0b, 0xf3, 0x0f, 0x1e,
            0xfa,
        ]))
        .unwrap();
        assert!(region.is_loop);
        assert_eq!(region.instruction_count(), 4);
        let output = render_regions(&[region]);
        assert!(output.starts_with("# LLVM-MCA-BEGIN region0\n"), "{output}");
        assert!(output.ends_with("# LLVM-MCA-END\n"), "{output}");
        assert!(output.contains("0(%rip)"), "{output}");
        assert!(!output.contains("12345678"), "{output}");
        for unwanted in ["call", "jne", "nop", "ret", "int3", "ud2", "endbr64"] {
            assert!(!output.contains(unwanted), "{output}");
        }
        let decoded: Vec<_> = Decoder::new(
            64,
            &[
                0xc3, 0xcc, 0x0f, 0x0b, 0xf3, 0x0f, 0x1e, 0xfa, 0x90, 0xeb, 0, 0x75, 0,
            ],
            DecoderOptions::NONE,
        )
        .into_iter()
        .collect();
        assert!(decoded.iter().all(|i| !keep(i)));
    }

    fn mocked_region(name: &str) -> serde_json::Value {
        json!({
            "Name": name,
            "Instructions": ["addps %xmm1, %xmm0", "mulps %xmm2, %xmm0"],
            "SummaryView": {"DispatchWidth": 4, "IPC": 2.5, "BlockRThroughput": 1.25, "TotaluOps": 300},
            "ResourcePressureView": {"ResourcePressureInfo": [
                {"InstructionIndex": 0, "ResourceIndex": 2, "ResourceUsage": 99.0},
                {"InstructionIndex": 2, "ResourceIndex": 1, "ResourceUsage": 0.75},
                {"InstructionIndex": 2, "ResourceIndex": 0, "ResourceUsage": 0.75},
                {"InstructionIndex": 2, "ResourceIndex": 2, "ResourceUsage": 0.25}
            ]}
        })
    }

    fn mocked_json(regions: Vec<serde_json::Value>) -> String {
        json!({ "CodeRegions": regions, "TargetInfo": { "Resources": ["Zn2FPU0", "Zn2FPU1", "Zn2AGU0"] } }).to_string()
    }

    #[test]
    fn parses_real_llvm_json_schema_and_aggregate_pressure() {
        let metrics = parse_summary(
            &mocked_json(vec![mocked_region("region0"), mocked_region("region1")]),
            "znver2",
            &[2, 2],
        )
        .unwrap();
        assert_eq!(metrics.len(), 2);
        for metric in metrics {
            assert_eq!(
                metric,
                McaMetrics {
                    mcpu: "znver2".into(),
                    dispatch_width: Some(4),
                    region_rva: None,
                    region_is_loop: None,
                    ipc: 2.5,
                    block_rthroughput: 1.25,
                    total_uops: 300,
                    bottleneck: Some("Zn2FPU0".into())
                }
            );
        }
    }

    #[test]
    fn summary_dispatch_width_is_actual_and_missing_width_is_unknown() {
        let mut region = mocked_region("region0");
        region["SummaryView"]["DispatchWidth"] = json!(6);
        let metrics = parse_summary(&mocked_json(vec![region.clone()]), "znver2", &[2]).unwrap();
        assert_eq!(metrics[0].dispatch_width, Some(6));
        region["SummaryView"]
            .as_object_mut()
            .unwrap()
            .remove("DispatchWidth");
        let metrics = parse_summary(&mocked_json(vec![region.clone()]), "znver2", &[2]).unwrap();
        assert_eq!(metrics[0].dispatch_width, None);
        region["SummaryView"]["DispatchWidth"] = json!(0);
        assert!(matches!(
            parse_summary(&mocked_json(vec![region]), "znver2", &[2]),
            Err(RunError::Global(_))
        ));
    }

    #[test]
    fn rejects_missing_misordered_partial_and_malformed_results() {
        assert!(matches!(
            parse_summary("{}", "znver2", &[2]),
            Err(RunError::Global(_))
        ));
        assert!(matches!(
            parse_summary("{", "znver2", &[2]),
            Err(RunError::Global(_))
        ));
        assert!(matches!(
            parse_summary(&mocked_json(vec![]), "znver2", &[2]),
            Err(RunError::Region(_))
        ));
        assert!(matches!(
            parse_summary(
                &mocked_json(vec![mocked_region("region1"), mocked_region("region0")]),
                "znver2",
                &[2, 2]
            ),
            Err(RunError::Region(_))
        ));
        let complete = mocked_json(vec![mocked_region("region0")]);
        assert!(matches!(
            parse_summary(&complete, "znver2", &[3]),
            Err(RunError::Region(_))
        ));
        let mut empty = mocked_region("region0");
        empty["Instructions"] = json!([]);
        assert!(parse_summary(&mocked_json(vec![empty]), "znver2", &[2]).is_err());
        let mut invalid_resource = mocked_region("region0");
        invalid_resource["ResourcePressureView"]["ResourcePressureInfo"][0]["ResourceIndex"] =
            json!(99);
        assert!(parse_summary(&mocked_json(vec![invalid_resource]), "znver2", &[2]).is_err());
        let mut no_aggregate = mocked_region("region0");
        no_aggregate["ResourcePressureView"]["ResourcePressureInfo"]
            .as_array_mut()
            .unwrap()
            .truncate(1);
        assert!(matches!(
            parse_summary(&mocked_json(vec![no_aggregate]), "znver2", &[2]),
            Err(RunError::Region(_))
        ));
        let mut wrong_schema = mocked_region("region0");
        wrong_schema["SummaryView"]["IPC"] = json!("2.5");
        assert!(matches!(
            parse_summary(&mocked_json(vec![wrong_schema]), "znver2", &[2]),
            Err(RunError::Global(_))
        ));
    }

    #[test]
    fn diagnostics_distinguish_global_failures_from_region_errors() {
        for diagnostic in [
            "'invalid-test-cpu' is not a recognized processor for this target (ignoring processor)",
            "error: unable to find instruction-level scheduling information for target triple",
            "llvm-mca: Unknown command line argument '-bad-option'",
            "error: unknown target",
            "unexpected tool failure",
            "",
            "error: unknown CPU\n<stdin>:2:3: error: invalid instruction",
        ] {
            assert!(matches!(
                diagnostic_error(diagnostic, diagnostic.into()),
                RunError::Global(message) if message == diagnostic
            ));
        }
        for diagnostic in [
            "<stdin>:2:3: error: invalid operand for instruction",
            "warning: found an unsupported instruction in the input assembly sequence.",
            "error: no assembly instructions found.",
        ] {
            assert!(matches!(
                diagnostic_error(diagnostic, diagnostic.into()),
                RunError::Region(message) if message == diagnostic
            ));
        }
    }

    fn fixture_regions(n: usize) -> Vec<McaRegion> {
        (0..n)
            .map(|index| {
                let mut region =
                    select_region(&span(&[0x0f, 0x58, 0xc1, 0x0f, 0x59, 0xc2, 0xc3])).unwrap();
                region.start_va = BASE + index as u64;
                region
            })
            .collect()
    }

    fn fixture_metrics(slice: &[McaRegion]) -> Result<Vec<McaMetrics>, RunError> {
        let rows = slice
            .iter()
            .enumerate()
            .map(|(index, region)| {
                let mut row = mocked_region(&format!("region{index}"));
                // Equal instruction counts but different measurements test
                // original identity rather than accidentally matching by size.
                row["SummaryView"]["IPC"] = json!(region.start_va - BASE + 1);
                row
            })
            .collect();
        let counts: Vec<_> = slice.iter().map(McaRegion::instruction_count).collect();
        parse_summary(&mocked_json(rows), "znver2", &counts)
    }

    #[test]
    fn isolation_preserves_order_and_never_reruns_successful_slices() {
        let regions = fixture_regions(5);
        for failures in [vec![], vec![0], vec![2], vec![4], vec![0, 1, 2, 3, 4]] {
            let mut attempts = Vec::new();
            let mut successes = Vec::new();
            let mut results = Vec::new();
            isolate_summary(
                &regions,
                &mut |slice| {
                    let ids: Vec<_> = slice.iter().map(|region| region.start_va - BASE).collect();
                    attempts.push(ids.clone());
                    if ids.iter().any(|id| failures.contains(id)) {
                        Err(RunError::Region(format!("failed regions {ids:?}")))
                    } else {
                        successes.extend(ids);
                        fixture_metrics(slice)
                    }
                },
                &mut results,
            )
            .unwrap();
            assert_eq!(results.len(), regions.len());
            assert!(attempts.len() < 2 * regions.len());
            assert_eq!(
                successes,
                (0..regions.len() as u64)
                    .filter(|id| !failures.contains(id))
                    .collect::<Vec<_>>()
            );
            for (index, result) in results.into_iter().enumerate() {
                if failures.contains(&(index as u64)) {
                    assert_eq!(result.unwrap_err(), format!("failed regions [{index}]"));
                } else {
                    assert_eq!(result.unwrap().ipc, index as f64 + 1.0);
                }
            }
            match failures.as_slice() {
                [] => assert_eq!(attempts, [vec![0, 1, 2, 3, 4]]),
                [2] => assert_eq!(
                    attempts,
                    [
                        vec![0, 1, 2, 3, 4],
                        vec![0, 1],
                        vec![2, 3, 4],
                        vec![2],
                        vec![3, 4]
                    ]
                ),
                [0, 1, 2, 3, 4] => assert_eq!(attempts.len(), 9),
                _ => {}
            }
        }
        isolate_summary(
            &[],
            &mut |_| panic!("empty selections must not invoke the runner"),
            &mut Vec::new(),
        )
        .unwrap();
    }

    #[test]
    fn isolation_retries_bad_counts_and_names_but_aborts_global_errors() {
        let regions = fixture_regions(3);
        for malformed_count in [false, true] {
            let mut results = Vec::new();
            let mut attempts = 0;
            isolate_summary(
                &regions,
                &mut |slice| {
                    attempts += 1;
                    if slice.len() > 1 {
                        if malformed_count {
                            return Ok(Vec::new());
                        }
                        let rows = slice.iter().map(|_| mocked_region("wrong-name")).collect();
                        let counts = vec![2; slice.len()];
                        return parse_summary(&mocked_json(rows), "znver2", &counts);
                    }
                    fixture_metrics(slice)
                },
                &mut results,
            )
            .unwrap();
            assert_eq!(attempts, 5);
            assert_eq!(
                results
                    .into_iter()
                    .map(|r| r.unwrap().ipc)
                    .collect::<Vec<_>>(),
                [1.0, 2.0, 3.0]
            );
        }
        for global_message in [
            "invalid CPU",
            "pipe failed",
            "invalid UTF-8",
            "invalid JSON schema",
        ] {
            let mut attempts = 0;
            let mut results = Vec::new();
            let err = isolate_summary(
                &regions,
                &mut |_| {
                    attempts += 1;
                    Err(RunError::Global(global_message.into()))
                },
                &mut results,
            )
            .unwrap_err();
            assert_eq!(err, global_message);
            assert_eq!(attempts, 1);
            assert!(results.is_empty());
        }
        // A global error in a retry aborts immediately, even after another
        // subtree succeeded; no subsequent subtree can be trusted.
        let mut attempts = 0;
        let err = isolate_summary(
            &regions,
            &mut |slice| {
                attempts += 1;
                if slice.len() == 3 {
                    Err(RunError::Region("initial batch failed".into()))
                } else if slice[0].start_va == BASE {
                    fixture_metrics(slice)
                } else {
                    Err(RunError::Global("global retry failure".into()))
                }
            },
            &mut Vec::new(),
        )
        .unwrap_err();
        assert_eq!(err, "global retry failure");
        assert_eq!(attempts, 3);
    }

    #[test]
    fn discovery_and_spawn_failures_are_actionable_without_llvm() {
        let missing =
            env::temp_dir().join(format!("cargo-fma-missing-llvm-mca-{}", std::process::id()));
        assert!(
            discover_llvm_mca(Some(&missing))
                .unwrap_err()
                .contains("--llvm-mca")
        );
        let region = select_region(&span(&[0x0f, 0x58, 0xc1, 0xc3])).unwrap();
        assert!(
            run_detail(&missing, "znver2", Some(0), &region)
                .unwrap_err()
                .contains("dispatch width must be positive")
        );
        assert!(
            run_detail(&missing, "znver2", None, &region)
                .unwrap_err()
                .contains("failed to start llvm-mca")
        );
        assert!(
            run_summary(&missing, "znver2", None, &[region])
                .unwrap_err()
                .contains("failed to start llvm-mca")
        );
        assert!(
            run_summary(&missing, "znver2", None, &[])
                .unwrap()
                .is_empty()
        );
        let current_exe = env::current_exe().unwrap();
        assert_eq!(discover_llvm_mca(Some(&current_exe)).unwrap(), current_exe);
    }

    #[test]
    #[ignore = "requires an installed llvm-mca"]
    fn real_llvm_summary_and_detail_smoke() {
        let tool = discover_llvm_mca(None).unwrap();
        let regions = [
            select_region(&span(&[0x0f, 0x58, 0xc1, 0x0f, 0x59, 0xc2, 0xc3])).unwrap(),
            select_region(&span(&[
                0x0f, 0x10, 0x05, 0x78, 0x56, 0x34, 0x12, 0x0f, 0x58, 0xc1, 0xc3,
            ]))
            .unwrap(),
        ];
        let metrics = run_summary(&tool, "znver2", None, &regions).unwrap();
        assert_eq!(metrics.len(), 2);
        assert!(metrics.iter().all(|m| {
            m.as_ref()
                .is_ok_and(|m| m.ipc > 0.0 && m.total_uops > 0 && m.bottleneck.is_some())
        }));
        assert!(
            metrics
                .iter()
                .all(|m| m.as_ref().unwrap().dispatch_width.is_some())
        );
        let detail = run_detail(&tool, "znver2", None, &regions[0]).unwrap();
        assert!(detail.contains("Timeline view"), "{detail}");
        for width in [2, 6] {
            let metrics = run_summary(&tool, "znver2", Some(width), &regions).unwrap();
            assert!(
                metrics
                    .iter()
                    .all(|m| m.as_ref().unwrap().dispatch_width == Some(width))
            );
            let detail = run_detail(&tool, "znver2", Some(width), &regions[0]).unwrap();
            assert!(
                detail.lines().any(|line| {
                    line.strip_prefix("Dispatch Width:")
                        .is_some_and(|value| value.trim().parse::<u32>() == Ok(width))
                }),
                "{detail}"
            );
        }
    }

    #[test]
    #[ignore = "requires an installed llvm-mca"]
    fn real_llvm_isolates_unsupported_region_and_rejects_unknown_cpu() {
        let tool = discover_llvm_mca(None).unwrap();
        let good = select_region(&span(&[0x0f, 0x58, 0xc1, 0xc3])).unwrap();
        let other = select_region(&span(&[0x0f, 0x59, 0xc1, 0x0f, 0x59, 0xc2, 0xc3])).unwrap();
        // LLVM versions differ in the set of unsupported instructions. Find
        // a genuinely failing decoded region, never manufacture a failure.
        // Include valid arithmetic so the unsupported operation can produce
        // diagnostic/partial output instead of an empty selection.
        let bad = [
            &[0x0f, 0xa2][..],                     // cpuid
            &[0x0f, 0xae, 0x20],                   // xsave [rax]
            &[0x0f, 0xae, 0x28],                   // xrstor [rax]
            &[0x0f, 0x30],                         // wrmsr
            &[0x62, 0xf1, 0x7c, 0x48, 0x58, 0xc1], // vaddps zmm0,zmm0,zmm1
        ]
        .into_iter()
        .find_map(|bytes| {
            let code = [&[0x0f, 0x58, 0xc1][..], bytes, &[0xc3]].concat();
            let region = select_region(&span(&code)).unwrap();
            if region.instruction_count() != 2 {
                return None;
            }
            let mut outcomes =
                run_summary(&tool, "znver2", None, std::slice::from_ref(&region)).unwrap();
            match outcomes.pop().unwrap() {
                Ok(_) => None,
                Err(reason) => {
                    eprintln!("LLVM unsupported-region fixture {bytes:02x?}: {reason}");
                    Some(region)
                }
            }
        })
        .expect("installed LLVM must reject at least one decoded unsupported-region fixture");
        let baseline = run_summary(&tool, "znver2", None, std::slice::from_ref(&good))
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        let other_baseline = run_summary(&tool, "znver2", None, std::slice::from_ref(&other))
            .unwrap()
            .pop()
            .unwrap()
            .unwrap();
        let regions = [good, bad, other];
        let results = run_summary(&tool, "znver2", None, &regions).unwrap();
        assert_eq!(results.len(), regions.len());
        assert_eq!(results[0].as_ref().unwrap(), &baseline);
        assert!(results[1].is_err(), "{results:?}");
        assert_eq!(results[2].as_ref().unwrap(), &other_baseline);
        assert!(run_summary(&tool, "cargo-fma-invalid-test-cpu", None, &regions).is_err());
    }
}
