//! 80-column human-readable and JSON report rendering for `cargo fma optimize`.

use std::fmt::Write as _;

use crate::optimize::model::{OptimizeReport, VerificationStatus};

const SEP: &str =
    "--------------------------------------------------------------------------------";
const DSEP: &str =
    "================================================================================";

/// Render an `OptimizeReport` as compact 80-column text matching cargo-fma style.
pub fn render_text(report: &OptimizeReport, top: usize) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{DSEP}");
    let _ = writeln!(
        out,
        "cargo-fma optimize  cpu={}  mode={:?}  format={}  {:.1}ms",
        report.cpu, report.mode, report.format, report.elapsed_ms
    );
    let _ = writeln!(out, "binary: {}", report.binary_path);
    let _ = writeln!(out, "{DSEP}");

    let total_candidates: u64 = report.candidates_by_pass.values().sum();
    let total_exclusions: u64 = report.exclusions.values().sum();

    let _ = writeln!(out, "BINARY STATS");
    let _ = writeln!(
        out,
        "  functions : {:>10}    blocks     : {:>10}    insns      : {:>10}",
        report.total_functions, report.total_blocks, report.total_instructions
    );
    let _ = writeln!(
        out,
        "  legacy    : {:>10}    vex        : {:>10}    evex       : {:>10}",
        report.legacy_simd, report.vex_simd, report.evex_simd
    );
    let _ = writeln!(
        out,
        "  spills    : {:>10}    vhadd      : {:>10}    vzeroupper : {:>10}",
        report.total_spills, report.total_vhadd, report.total_vzeroupper
    );
    let _ = writeln!(
        out,
        "  rdata_zero: {:>10}    candidates : {:>10}    excluded   : {:>10}",
        report.rdata_zero_loads, total_candidates, total_exclusions
    );

    if !report.candidates_by_pass.is_empty() {
        let _ = writeln!(out, "{SEP}");
        let _ = writeln!(out, "OPPORTUNITIES BY PASS");
        let _ = writeln!(out, "  {:<28} {:>10}", "Pass", "Count");
        for (pass, count) in &report.candidates_by_pass {
            let _ = writeln!(out, "  {:<28} {:>10}", truncate(pass, 28), count);
        }
    }

    if !report.exclusions.is_empty() {
        let _ = writeln!(out, "{SEP}");
        let _ = writeln!(out, "EXCLUSIONS");
        let _ = writeln!(out, "  {:<32} {:>10}", "Reason", "Count");
        for (reason, count) in &report.exclusions {
            let _ = writeln!(out, "  {:<32} {:>10}", truncate(reason, 32), count);
        }
    }

    let limit = top.max(1);
    let mut ranked: Vec<_> = report.functions.iter().collect();
    ranked.sort_by(|a, b| {
        b.profile_samples
            .cmp(&a.profile_samples)
            .then_with(|| b.candidates.len().cmp(&a.candidates.len()))
            .then_with(|| b.legacy_simd.cmp(&a.legacy_simd))
            .then_with(|| a.function_rva.cmp(&b.function_rva))
    });

    if !ranked.is_empty() {
        let _ = writeln!(out, "{SEP}");
        let _ = writeln!(
            out,
            "TOP FUNCTIONS ({} of {}, {} with candidates)",
            ranked.len().min(limit),
            report.functions.len(),
            report.functions_with_candidates
        );
        for (idx, func) in ranked.into_iter().take(limit).enumerate() {
            let name = func.name.as_deref().unwrap_or("<unnamed>");
            let _ = writeln!(
                out,
                "  #{:<2} {:#010x}  {}  [insns={} cands={} leg={} vex={} samp={}]",
                idx + 1,
                func.function_rva,
                truncate(name, 34),
                func.instructions,
                func.candidates.len(),
                func.legacy_simd,
                func.vex_simd,
                func.profile_samples
            );
            for cand in func.candidates.iter().take(3) {
                let status = cand
                    .proof
                    .as_ref()
                    .map_or("unverified", |p| match p.status {
                        VerificationStatus::Proven => "proven",
                        VerificationStatus::Counterexample => "counterexample",
                        VerificationStatus::Timeout => "timeout",
                        VerificationStatus::Unsupported => "unsupported",
                        VerificationStatus::Unknown => "unknown",
                        VerificationStatus::TestedOnly => "tested-only",
                    });
                let _ = writeln!(
                    out,
                    "      {:#010x}  {:<14} [{:<10}]  {}B saved",
                    cand.start_rva,
                    truncate(cand.pass.as_str(), 14),
                    status,
                    cand.bytes_saved
                );
                let _ = writeln!(out, "        - {}", truncate(&cand.orig_asm, 68));
                let _ = writeln!(out, "        + {}", truncate(&cand.new_asm, 68));
            }
        }
    }

    for note in &report.notes {
        let _ = writeln!(out, "note: {}", truncate(note, 74));
    }
    let _ = writeln!(out, "{SEP}");
    let _ = writeln!(
        out,
        "Note: Static microarchitectural estimates are not measured hardware speedups."
    );
    out
}

/// Serialize an `OptimizeReport` as pretty JSON.
pub fn render_json(report: &OptimizeReport) -> Result<String, String> {
    serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize optimize report: {e}"))
}

fn truncate(s: &str, max_chars: usize) -> String {
    let single = s.replace('\n', "; ");
    if single.chars().count() <= max_chars {
        return single;
    }
    if max_chars <= 3 {
        return single.chars().take(max_chars).collect();
    }
    let mut out: String = single.chars().take(max_chars - 3).collect();
    out.push_str("...");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::optimize::model::{
        Candidate, FunctionOptReport, OptMode, PassId, ProofEvidence, VerificationStatus,
    };
    use std::collections::BTreeMap;

    fn sample_report() -> OptimizeReport {
        let mut candidates_by_pass = BTreeMap::new();
        candidates_by_pass.insert("zeroing".into(), 1);
        let mut exclusions = BTreeMap::new();
        exclusions.insert("UpperLanesLive".into(), 2);
        OptimizeReport {
            schema_version: 1,
            binary_path: "sample.exe".into(),
            format: "Pe64".into(),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            elapsed_ms: 12.3,
            total_instructions: 100,
            total_functions: 2,
            total_blocks: 8,
            legacy_simd: 10,
            vex_simd: 4,
            evex_simd: 0,
            total_spills: 1,
            total_vhadd: 2,
            total_vzeroupper: 1,
            rdata_zero_loads: 3,
            candidates_by_pass,
            exclusions,
            functions_with_candidates: 1,
            functions: vec![FunctionOptReport {
                function_rva: 0x1000,
                name: Some("hot_kernel".into()),
                instructions: 50,
                legacy_simd: 8,
                vex_simd: 2,
                evex_simd: 0,
                spills: 1,
                vhadd: 2,
                vzeroupper: 1,
                candidates: vec![Candidate {
                    id: 1,
                    function_rva: 0x1000,
                    start_rva: 0x1010,
                    end_rva: 0x1015,
                    pass: PassId::Zeroing,
                    rule_id: "mov_zero_to_xor".into(),
                    description: "replace mov eax,0 with xor eax,eax".into(),
                    orig_bytes: vec![0xB8, 0, 0, 0, 0],
                    new_bytes: vec![0x31, 0xC0],
                    orig_asm: "mov eax, 0".into(),
                    new_asm: "xor eax, eax".into(),
                    bytes_saved: 3,
                    cost_delta: None,
                    proof: Some(ProofEvidence {
                        status: VerificationStatus::Proven,
                        rule_id: "mov_zero_to_xor".into(),
                        method: "symbolic".into(),
                        preconditions: vec![],
                        counterexample: None,
                    }),
                    excluded: None,
                }],
                exclusions: BTreeMap::new(),
                profile_samples: 400,
            }],
            notes: vec!["Wave 1 analyzer mode".into()],
        }
    }

    #[test]
    fn renders_text_report_with_required_sections() {
        let report = sample_report();
        let text = render_text(&report, 5);
        assert!(text.contains("BINARY STATS"));
        assert!(text.contains("OPPORTUNITIES BY PASS"));
        assert!(text.contains("EXCLUSIONS"));
        assert!(text.contains("TOP FUNCTIONS"));
        assert!(text.contains("0x00001010"));
        assert!(text.contains("mov eax, 0"));
        assert!(text.contains("xor eax, eax"));
        assert!(text.contains("not measured hardware speedups"));
    }

    #[test]
    fn renders_valid_json_report() {
        let report = sample_report();
        let json = render_json(&report).expect("json serialization");
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["cpu"], "znver2");
        assert_eq!(parsed["total_functions"], 2);
    }
}
