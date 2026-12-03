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
/// A natural loop with several blocks is emitted in address order; MCA models
/// the resulting linear instruction stream, not dynamic branch probabilities.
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

fn natural_loops(instructions: &[Instruction], blocks: &[Block]) -> Vec<(McaRegion, usize)> {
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
        if !(3..=MAX_REGION_INSTRUCTIONS).contains(&count) {
            continue;
        }
        members.sort_unstable();
        let body: Vec<_> = members
            .iter()
            .flat_map(|&i| instructions[blocks[i].start..blocks[i].end].iter().copied())
            .filter(keep)
            .collect();
        if !body.is_empty() {
            candidates.push((head, body, count));
        }
    }
    let max_depth = depth.iter().copied().max().unwrap_or(0);
    // Only the deepest loop headers qualify; an oversized inner loop must
    // not silently turn its containing outer loop into the modeled region.
    candidates
        .into_iter()
        .filter(|(head, _, _)| depth[*head] == max_depth)
        .map(|(head, body, count)| {
            (
                McaRegion {
                    start_va: instructions[blocks[head].start].ip(),
                    is_loop: true,
                    instructions: body,
                },
                count,
            )
        })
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

/// Decode from the loaded bytes, without requiring source or symbols.
pub(crate) fn select_region(span: &FunctionSpan) -> Result<McaRegion, String> {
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
    best_loop(span, natural_loops(&instructions, &blocks))?
        .or_else(|| straight_line(&instructions, &blocks))
        .ok_or_else(|| {
            format!(
                "no modelable instructions in function at {:#x}",
                span.start_va
            )
        })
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

fn run(tool: &Path, mcpu: &str, regions: &[McaRegion], mode: &[&str]) -> Result<String, String> {
    let assembly = render_regions(regions);
    let mut child = Command::new(tool)
        .arg("-mtriple=x86_64-unknown-linux-gnu")
        .arg(format!("-mcpu={mcpu}"))
        .arg("-skip-unsupported-instructions=any")
        .args(mode)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to start llvm-mca ({}): {e}", tool.display()))?;
    let Some(mut stdin) = child.stdin.take() else {
        let _ = child.kill();
        let _ = child.wait();
        return Err("llvm-mca stdin unavailable".into());
    };
    // Read stdout and stderr while writing stdin: large batches can otherwise
    // deadlock when both sides fill their respective pipe buffers.
    let (output, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(assembly.as_bytes()));
        let output = child.wait_with_output();
        (output, writer.join())
    });
    let output = output.map_err(|e| format!("failed to wait for llvm-mca: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "llvm-mca failed ({}): {}",
            output.status,
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    written
        .map_err(|_| "llvm-mca stdin writer failed".to_string())?
        .map_err(|e| format!("failed to write llvm-mca input: {e}"))?;
    // LLVM can exit zero after assembler errors and skip unsupported
    // instructions. Fail closed rather than report partial simulation results.
    let diagnostics = String::from_utf8_lossy(&output.stderr);
    if !diagnostics.trim().is_empty() {
        return Err(format!(
            "llvm-mca reported diagnostics: {}",
            diagnostics.trim()
        ));
    }
    String::from_utf8(output.stdout).map_err(|e| format!("llvm-mca output is not UTF-8: {e}"))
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

fn parse_summary(text: &str, mcpu: &str, counts: &[usize]) -> Result<Vec<McaMetrics>, String> {
    let report: JsonReport =
        serde_json::from_str(text).map_err(|e| format!("invalid llvm-mca JSON: {e}"))?;
    if report.code_regions.len() != counts.len() {
        return Err(format!(
            "llvm-mca returned {} regions; expected {}",
            report.code_regions.len(),
            counts.len()
        ));
    }
    report.code_regions.into_iter().zip(counts).enumerate().map(|(id, (region, &count))| {
        let expected = format!("region{id}");
        if region.name != expected {
            return Err(format!("llvm-mca region mismatch: expected {expected}, got {}", region.name));
        }
        let n = region.instructions.len();
        if n == 0 || n != count {
            return Err(format!("llvm-mca returned an invalid instruction count for {expected}: {n} (emitted {count})"));
        }
        let summary = region.summary_view;
        if !summary.ipc.is_finite() || summary.ipc < 0.0 || !summary.block_rthroughput.is_finite() || summary.block_rthroughput < 0.0 {
            return Err(format!("invalid llvm-mca summary metrics for {expected}"));
        }
        let mut top: Option<(usize, f64)> = None;
        let mut positive_individual = false;
        for resource in region.resource_pressure_view.resource_pressure_info {
            if resource.instruction_index > n || resource.resource_index >= report.target_info.resources.len()
                || !resource.resource_usage.is_finite() || resource.resource_usage < 0.0
            {
                return Err(format!("invalid llvm-mca resource pressure for {expected}"));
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
            return Err(format!("llvm-mca omitted aggregate resource pressure for {expected}"));
        }
        Ok(McaMetrics {
            mcpu: mcpu.to_owned(),
            ipc: summary.ipc,
            block_rthroughput: summary.block_rthroughput,
            total_uops: summary.total_uops,
            bottleneck: top.map(|(index, _)| report.target_info.resources[index].clone()),
        })
    }).collect()
}

/// Analyze all selected functions in one process. Results match input order.
pub(crate) fn run_summary(
    tool: &Path,
    mcpu: &str,
    regions: &[McaRegion],
) -> Result<Vec<McaMetrics>, String> {
    if regions.is_empty() {
        return Ok(Vec::new());
    }
    let counts: Vec<_> = regions.iter().map(McaRegion::instruction_count).collect();
    let output = run(tool, mcpu, regions, &["-json"])?;
    parse_summary(&output, mcpu, &counts)
}

pub(crate) fn run_detail(tool: &Path, mcpu: &str, region: &McaRegion) -> Result<String, String> {
    let output = run(
        tool,
        mcpu,
        std::slice::from_ref(region),
        &["-bottleneck-analysis", "-timeline"],
    )?;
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
        let region = select_region(&span(&bytes)).unwrap();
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
            "SummaryView": {"IPC": 2.5, "BlockRThroughput": 1.25, "TotaluOps": 300},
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
                    ipc: 2.5,
                    block_rthroughput: 1.25,
                    total_uops: 300,
                    bottleneck: Some("Zn2FPU0".into())
                }
            );
        }
    }

    #[test]
    fn rejects_missing_misordered_partial_and_malformed_results() {
        assert!(parse_summary("{}", "znver2", &[2]).is_err());
        assert!(parse_summary(&mocked_json(vec![]), "znver2", &[2]).is_err());
        assert!(
            parse_summary(
                &mocked_json(vec![mocked_region("region1"), mocked_region("region0")]),
                "znver2",
                &[2, 2]
            )
            .is_err()
        );
        let complete = mocked_json(vec![mocked_region("region0")]);
        assert!(parse_summary(&complete, "znver2", &[3]).is_err());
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
        assert!(parse_summary(&mocked_json(vec![no_aggregate]), "znver2", &[2]).is_err());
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
            run_detail(&missing, "znver2", &region)
                .unwrap_err()
                .contains("failed to start llvm-mca")
        );
        assert!(
            run_summary(&missing, "znver2", &[region])
                .unwrap_err()
                .contains("failed to start llvm-mca")
        );
        assert!(run_summary(&missing, "znver2", &[]).unwrap().is_empty());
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
        let metrics = run_summary(&tool, "znver2", &regions).unwrap();
        assert_eq!(metrics.len(), 2);
        assert!(
            metrics
                .iter()
                .all(|m| m.ipc > 0.0 && m.total_uops > 0 && m.bottleneck.is_some())
        );
        let detail = run_detail(&tool, "znver2", &regions[0]).unwrap();
        assert!(detail.contains("Timeline view"), "{detail}");
    }
}
