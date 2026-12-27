//! Fail-closed `llvm-mca` pairwise comparison wrapper for before/after sequences.

use std::fmt::Write as _;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use iced_x86::{Formatter, GasFormatter, Instruction, Register};
use serde::{Deserialize, Serialize};

use crate::audit::mca::discover_llvm_mca;

/// Parsed `llvm-mca -json` summary for one code region.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McaRegionSummary {
    pub instructions: usize,
    pub ipc: f64,
    pub block_rthroughput: f64,
    pub total_uops: u64,
    pub total_cycles: u64,
    pub dispatch_width: Option<u32>,
    pub top_resource: Option<String>,
    pub top_resource_usage: f64,
}

/// Pairwise `llvm-mca` comparison between original and rewritten instruction sequences.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct McaPairDelta {
    pub cpu: String,
    pub before: McaRegionSummary,
    pub after: McaRegionSummary,
    pub rthroughput_delta: f64,
    pub uops_delta: i64,
    pub cycles_delta: i64,
    pub ipc_delta: f64,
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
    #[serde(rename = "TotalCycles")]
    total_cycles: u64,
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

fn format_region(out: &mut String, name: &str, insns: &[Instruction]) {
    let mut formatter = GasFormatter::new();
    formatter.options_mut().set_rip_relative_addresses(true);
    formatter.options_mut().set_show_zero_displacements(true);
    let _ = writeln!(out, "# LLVM-MCA-BEGIN {name}");
    for mut insn in insns.iter().copied() {
        if insn.is_ip_rel_memory_operand() {
            let target = if insn.memory_base() == Register::EIP {
                u64::from(insn.next_ip32())
            } else {
                insn.next_ip()
            };
            insn.set_memory_displacement64(target);
        }
        formatter.format(&insn, out);
        out.push('\n');
    }
    out.push_str("# LLVM-MCA-END\n");
}

fn format_pair(before: &[Instruction], after: &[Instruction]) -> String {
    let mut asm = String::new();
    format_region(&mut asm, "before", before);
    format_region(&mut asm, "after", after);
    asm
}

fn parse_pair_json(
    text: &str,
    expected_before: usize,
    expected_after: usize,
) -> Result<(McaRegionSummary, McaRegionSummary), String> {
    let report: JsonReport =
        serde_json::from_str(text).map_err(|e| format!("invalid llvm-mca JSON: {e}"))?;
    if report.code_regions.len() != 2 {
        return Err(format!(
            "llvm-mca returned {} regions; expected 2",
            report.code_regions.len()
        ));
    }
    let expected = [("before", expected_before), ("after", expected_after)];
    let mut parsed = Vec::with_capacity(2);
    for (region, (name, count)) in report.code_regions.into_iter().zip(expected) {
        if region.name != name {
            return Err(format!(
                "llvm-mca region name mismatch: expected `{name}`, got `{}`",
                region.name
            ));
        }
        let n = region.instructions.len();
        if n == 0 || n != count {
            return Err(format!(
                "llvm-mca instruction count mismatch for `{name}`: got {n}, expected {count}"
            ));
        }
        let s = region.summary_view;
        if s.dispatch_width == Some(0) {
            return Err("llvm-mca reported zero dispatch width".into());
        }
        if !s.ipc.is_finite()
            || s.ipc < 0.0
            || !s.block_rthroughput.is_finite()
            || s.block_rthroughput < 0.0
        {
            return Err(format!("invalid llvm-mca summary metrics for `{name}`"));
        }
        let mut top: Option<(usize, f64)> = None;
        let mut positive_individual = false;
        for r in region.resource_pressure_view.resource_pressure_info {
            if r.instruction_index > n
                || r.resource_index >= report.target_info.resources.len()
                || !r.resource_usage.is_finite()
                || r.resource_usage < 0.0
            {
                return Err(format!("invalid llvm-mca resource pressure for `{name}`"));
            }
            positive_individual |= r.instruction_index < n && r.resource_usage > 0.0;
            if r.instruction_index == n
                && r.resource_usage > 0.0
                && top.is_none_or(|(idx, usage)| {
                    r.resource_usage > usage
                        || (r.resource_usage == usage && r.resource_index < idx)
                })
            {
                top = Some((r.resource_index, r.resource_usage));
            }
        }
        if positive_individual && top.is_none() {
            return Err(format!(
                "llvm-mca omitted aggregate resource pressure for `{name}`"
            ));
        }
        parsed.push(McaRegionSummary {
            instructions: n,
            ipc: s.ipc,
            block_rthroughput: s.block_rthroughput,
            total_uops: s.total_uops,
            total_cycles: s.total_cycles,
            dispatch_width: s.dispatch_width,
            top_resource: top.map(|(i, _)| report.target_info.resources[i].clone()),
            top_resource_usage: top.map_or(0.0, |(_, u)| u),
        });
    }
    let after = parsed.pop().ok_or("missing after region")?;
    let before = parsed.pop().ok_or("missing before region")?;
    Ok((before, after))
}

/// Execute `llvm-mca -mcpu=<cpu> -json` on `before` and `after` instruction sequences.
///
/// Reuses `crate::audit::mca::discover_llvm_mca` for tool resolution and fails closed
/// on any invocation, diagnostic, or JSON schema error.
pub fn compare_with_mca(
    before: &[Instruction],
    after: &[Instruction],
    mca_path: Option<&Path>,
    cpu: &str,
) -> Result<McaPairDelta, String> {
    if before.is_empty() || after.is_empty() {
        return Err("llvm-mca comparison requires non-empty before and after sequences".into());
    }
    let tool = discover_llvm_mca(mca_path)?;
    let assembly = format_pair(before, after);

    let mut child = Command::new(&tool)
        .arg("-mtriple=x86_64-unknown-linux-gnu")
        .arg(format!("-mcpu={cpu}"))
        .arg("-skip-unsupported-instructions=any")
        .arg("-json")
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

    let (output, written) = std::thread::scope(|scope| {
        let writer = scope.spawn(move || stdin.write_all(assembly.as_bytes()));
        let output = child.wait_with_output();
        (output, writer.join())
    });

    let output = output.map_err(|e| format!("failed to wait for llvm-mca: {e}"))?;
    let stderr = String::from_utf8(output.stderr)
        .map_err(|e| format!("llvm-mca stderr is not UTF-8: {e}"))?;
    let stdout = String::from_utf8(output.stdout)
        .map_err(|e| format!("llvm-mca stdout is not UTF-8: {e}"))?;
    written
        .map_err(|_| "llvm-mca stdin writer panicked".to_string())?
        .map_err(|e| format!("failed to write llvm-mca stdin: {e}; {}", stderr.trim()))?;

    if !output.status.success() {
        return Err(format!(
            "llvm-mca failed ({}): {}",
            output.status,
            stderr.trim()
        ));
    }
    if !stderr.trim().is_empty() {
        return Err(format!(
            "llvm-mca emitted diagnostics (fail-closed): {}",
            stderr.trim()
        ));
    }

    let (before_sum, after_sum) = parse_pair_json(&stdout, before.len(), after.len())?;
    let rthroughput_delta = after_sum.block_rthroughput - before_sum.block_rthroughput;
    let uops_delta = after_sum.total_uops as i64 - before_sum.total_uops as i64;
    let cycles_delta = after_sum.total_cycles as i64 - before_sum.total_cycles as i64;
    let ipc_delta = after_sum.ipc - before_sum.ipc;

    Ok(McaPairDelta {
        cpu: cpu.to_owned(),
        before: before_sum,
        after: after_sum,
        rthroughput_delta,
        uops_delta,
        cycles_delta,
        ipc_delta,
    })
}

/// Returns `true` when `llvm-mca` confirms no throughput/cycle regression and at least
/// one improvement in reciprocal throughput, cycles, or uops.
pub fn is_mca_improvement(delta: &McaPairDelta) -> bool {
    const EPS: f64 = 1e-6;
    delta.rthroughput_delta <= EPS
        && delta.cycles_delta <= 0
        && (delta.rthroughput_delta < -EPS || delta.cycles_delta < 0 || delta.uops_delta < 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use iced_x86::{Code, Decoder, DecoderOptions, Encoder};

    fn encode_all(insns: &[Instruction]) -> Vec<Instruction> {
        let mut encoder = Encoder::new(64);
        let mut ip = 0x1000u64;
        for i in insns {
            let len = encoder.encode(i, ip).expect("encode");
            ip += len as u64;
        }
        let bytes = encoder.take_buffer();
        Decoder::with_ip(64, &bytes, 0x1000, DecoderOptions::NONE)
            .into_iter()
            .collect()
    }

    #[test]
    fn parse_pair_json_rejects_bad_region_count() {
        let bad = r#"{"CodeRegions":[],"TargetInfo":{"Resources":["Zn2AGU0"]}}"#;
        assert!(parse_pair_json(bad, 1, 1).is_err());
    }

    #[test]
    fn parse_pair_json_rejects_negative_rthroughput() {
        let bad = r#"{
            "CodeRegions":[
                {"Name":"before","Instructions":["a"],"SummaryView":{"IPC":1.0,"BlockRThroughput":-1.0,"TotaluOps":1,"TotalCycles":1},"ResourcePressureView":{"ResourcePressureInfo":[]}},
                {"Name":"after","Instructions":["b"],"SummaryView":{"IPC":1.0,"BlockRThroughput":1.0,"TotaluOps":1,"TotalCycles":1},"ResourcePressureView":{"ResourcePressureInfo":[]}}
            ],
            "TargetInfo":{"Resources":["Zn2ALU0"]}
        }"#;
        assert!(parse_pair_json(bad, 1, 1).is_err());
    }

    #[test]
    fn format_pair_resolves_rip_relative() {
        let insns = encode_all(&[Instruction::with2(
            Code::Mov_r64_rm64,
            Register::RAX,
            iced_x86::MemoryOperand::with_base_displ(Register::RIP, 0x1040),
        )
        .unwrap()]);
        let asm = format_pair(&insns, &insns);
        assert!(asm.contains("# LLVM-MCA-BEGIN before"));
        assert!(asm.contains("# LLVM-MCA-BEGIN after"));
        assert!(asm.contains("(%rip)"));
    }

    #[test]
    fn live_znver2_comparison_when_available() {
        if discover_llvm_mca(None).is_err() {
            return;
        }
        let before = encode_all(&[
            Instruction::with2(Code::Movaps_xmm_xmmm128, Register::XMM0, Register::XMM1).unwrap(),
            Instruction::with2(Code::Addps_xmm_xmmm128, Register::XMM0, Register::XMM2).unwrap(),
        ]);
        let after = encode_all(&[Instruction::with3(
            Code::VEX_Vaddps_xmm_xmm_xmmm128,
            Register::XMM0,
            Register::XMM1,
            Register::XMM2,
        )
        .unwrap()]);
        let delta = compare_with_mca(&before, &after, None, "znver2").expect("llvm-mca ok");
        assert_eq!(delta.cpu, "znver2");
        assert_eq!(delta.before.instructions, 2);
        assert_eq!(delta.after.instructions, 1);
        assert!(delta.uops_delta < 0);
    }
}
