//! Machine-level AMD Zen 2 optimizer facade and CLI entry point.

pub mod analysis;
pub mod cost;
pub mod model;
pub mod passes;
pub mod profile;
pub mod report;
pub mod rewrite;
pub mod search;
pub mod verify;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;
use std::time::Instant;

use iced_x86::{Decoder, DecoderOptions};
use rayon::prelude::*;

use crate::audit::loader;
use crate::audit::model::LoadedImage;
use crate::optimize::model::{
    Candidate, ExclusionReason, OptMode, OptimizeReport, PassId, ProfileData, TransformPlan,
    VerificationStatus,
};
use crate::optimize::passes::{
    PassContext, candidate_benefit_rank, run_function_passes_with_stats,
};

#[derive(Debug, Default)]
pub struct OptimizeCliOptions {
    pub binary: PathBuf,
    pub analyze: bool,
    pub inspect: Option<u64>,
    pub passes: Vec<PassId>,
    pub mode: OptMode,
    pub cpu: String,
    pub top: usize,
    pub json: bool,
    pub verify: bool,
    pub plan_path: Option<PathBuf>,
    pub apply: Option<String>,
    pub output_path: Option<PathBuf>,
    pub mca: bool,
    pub profile_path: Option<PathBuf>,
    pub budget_ms: Option<u64>,
}

pub fn parse_cli(args: &[String]) -> Result<OptimizeCliOptions, String> {
    let mut opts = OptimizeCliOptions {
        cpu: "znver2".into(),
        top: 10,
        ..OptimizeCliOptions::default()
    };
    let mut binary: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--analyze" => opts.analyze = true,
            "--json" => opts.json = true,
            "--verify" => opts.verify = true,
            "--mca" => opts.mca = true,
            "--inspect" => {
                i += 1;
                let raw = args.get(i).ok_or("--inspect requires an RVA (0x...)")?;
                opts.inspect = Some(parse_hex_rva(raw)?);
            }
            "--passes" => {
                i += 1;
                let raw = args.get(i).ok_or("--passes requires a CSV list")?;
                for slug in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    let pass = PassId::from_slug(slug)
                        .ok_or_else(|| format!("unknown optimization pass: '{slug}'"))?;
                    opts.passes.push(pass);
                }
            }
            "--mode" => {
                i += 1;
                let raw = args.get(i).ok_or("--mode requires strict or contract")?;
                opts.mode = match raw.as_str() {
                    "strict" => OptMode::Strict,
                    "contract" => OptMode::Contract,
                    _ => return Err(format!("invalid --mode '{raw}': expected strict|contract")),
                };
            }
            "--cpu" => {
                i += 1;
                opts.cpu = args.get(i).ok_or("--cpu requires a CPU name")?.clone();
            }
            "--top" => {
                i += 1;
                let raw = args.get(i).ok_or("--top requires a positive integer")?;
                opts.top = raw
                    .parse::<usize>()
                    .ok()
                    .filter(|n| *n > 0)
                    .ok_or("--top requires a positive integer")?;
            }
            "--plan" => {
                i += 1;
                opts.plan_path = Some(PathBuf::from(args.get(i).ok_or("--plan requires a path")?));
            }
            "--apply" => {
                i += 1;
                opts.apply = Some(args.get(i).ok_or("--apply requires <PLAN|auto>")?.clone());
            }
            "--output" => {
                i += 1;
                opts.output_path = Some(PathBuf::from(
                    args.get(i).ok_or("--output requires a path")?,
                ));
            }
            "--profile" => {
                i += 1;
                opts.profile_path = Some(PathBuf::from(
                    args.get(i).ok_or("--profile requires a path")?,
                ));
            }
            "--budget" => {
                i += 1;
                let raw = args.get(i).ok_or("--budget requires milliseconds")?;
                opts.budget_ms = Some(
                    raw.parse::<u64>()
                        .map_err(|_| format!("invalid --budget value: {raw}"))?,
                );
            }
            "--" => {
                i += 1;
                let p = args.get(i).ok_or("-- requires a binary path")?;
                if binary.replace(PathBuf::from(p)).is_some() {
                    return Err("optimize accepts exactly one binary path".into());
                }
                if i + 1 < args.len() {
                    return Err("optimize accepts exactly one binary path".into());
                }
                break;
            }
            flag if flag.starts_with('-') => {
                return Err(format!("unknown optimize option: {flag}"));
            }
            pos => {
                if binary.replace(PathBuf::from(pos)).is_some() {
                    return Err("optimize accepts exactly one binary path".into());
                }
            }
        }
        i += 1;
    }

    opts.binary = binary.ok_or(
        "usage: cargo fma optimize <BINARY> [--analyze] [--inspect 0xRVA] [--passes <csv>] \
         [--mode strict|contract] [--cpu znver2] [--top N] [--json] [--verify] [--plan PATH] \
         [--apply <PLAN|auto>] [--output PATH] [--mca] [--profile PATH] [--budget MS]",
    )?;
    if opts.passes.is_empty() {
        opts.passes = PassId::ALL
            .iter()
            .copied()
            .filter(|p| opts.mode == OptMode::Contract || !p.requires_contract())
            .collect();
    }
    Ok(opts)
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let opts = parse_cli(args)?;

    // Explicit plan apply mode runs the fail-closed PE64 rewriter directly.
    if let Some(apply_arg) = opts.apply.as_deref()
        && apply_arg != "auto"
    {
        let out_path = opts
            .output_path
            .as_deref()
            .ok_or("--apply requires --output <PATH> (never overwrites input in-place)")?;
        let plan = rewrite::load_plan(Path::new(apply_arg))?;
        let apply_report = rewrite::apply_plan_to_pe(&opts.binary, out_path, &plan)?;
        let text = if opts.json {
            serde_json::to_string_pretty(&apply_report)
                .map_err(|e| format!("failed to serialize apply report: {e}"))?
        } else {
            format!(
                "applied {} patches ({} rejected), bytes_saved={}, nop_pad={}, output={}\n",
                apply_report.applied_patches.len(),
                apply_report.rejected_patches.len(),
                apply_report.total_bytes_saved,
                apply_report.total_nop_pad_bytes,
                apply_report.output_path
            )
        };
        return crate::audit::presentation::write_output(std::io::stdout().lock(), &text, Ok(()));
    }

    let started = Instant::now();
    let image = loader::load_image(&opts.binary, false)?;
    let input_bytes = std::fs::read(&opts.binary)
        .map_err(|e| format!("failed to read {}: {e}", opts.binary.display()))?;
    let input_sha256 = rewrite::sha256_hex(&input_bytes);

    let profile_data = if let Some(ref p) = opts.profile_path {
        let mod_name = opts.binary.file_name().and_then(|s| s.to_str());
        Some(profile::load_profile(
            p,
            mod_name,
            Some(&input_sha256),
            image.image_base,
        )?)
    } else {
        None
    };

    let mut report = analyze_image(&opts, &image, profile_data.as_ref());
    report.elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;

    if let Some(ref plan_path) = opts.plan_path {
        let plan = build_plan(&opts, &input_sha256, &report);
        rewrite::save_plan(plan_path, &plan)?;
    }
    if opts.apply.as_deref() == Some("auto") {
        let out_path = opts
            .output_path
            .as_deref()
            .ok_or("--apply auto requires --output <PATH>")?;
        let plan = build_plan(&opts, &input_sha256, &report);
        let apply_report = rewrite::apply_plan_to_pe(&opts.binary, out_path, &plan)?;
        report.notes.push(format!(
            "applied {} patches ({} rejected) to {}",
            apply_report.applied_patches.len(),
            apply_report.rejected_patches.len(),
            apply_report.output_path
        ));
    }

    let output = if opts.json {
        report::render_json(&report)?
    } else {
        report::render_text(&report, opts.top)
    };
    crate::audit::presentation::write_output(std::io::stdout().lock(), &output, Ok(()))
}

fn build_plan(opts: &OptimizeCliOptions, sha256: &str, report: &OptimizeReport) -> TransformPlan {
    let patches = report
        .functions
        .iter()
        .flat_map(|f| f.candidates.iter().cloned())
        .filter(|c| c.excluded.is_none())
        .collect();
    TransformPlan {
        schema_version: 1,
        binary_path: opts.binary.display().to_string(),
        binary_sha256: sha256.to_owned(),
        cpu: opts.cpu.clone(),
        mode: opts.mode,
        patches,
        rejected_summary: report.exclusions.clone(),
    }
}

fn analyze_image(
    opts: &OptimizeCliOptions,
    image: &LoadedImage,
    profile_data: Option<&ProfileData>,
) -> OptimizeReport {
    let mut report = OptimizeReport {
        schema_version: 1,
        binary_path: opts.binary.display().to_string(),
        format: format!("{:?}", image.format),
        cpu: opts.cpu.clone(),
        mode: opts.mode,
        elapsed_ms: 0.0,
        total_instructions: 0,
        total_functions: 0,
        total_blocks: 0,
        legacy_simd: 0,
        vex_simd: 0,
        evex_simd: 0,
        total_spills: 0,
        total_vhadd: 0,
        total_vzeroupper: 0,
        rdata_zero_loads: 0,
        candidates_by_pass: BTreeMap::new(),
        exclusions: BTreeMap::new(),
        functions_with_candidates: 0,
        functions: Vec::new(),
        notes: Vec::new(),
    };

    // Build whole-image direct/vtable/symbol target set once per image.
    let targets = analysis::WholeImageTargets::build(image);

    // Pre-sort profile regions once for O(log R) per-function lookup.
    let mut sorted_regions: Vec<(u64, u64)> = profile_data
        .map(|p| p.regions.iter().map(|r| (r.rva, r.samples)).collect())
        .unwrap_or_default();
    sorted_regions.sort_by_key(|&(rva, _)| rva);

    let mut work: Vec<(usize, u64)> = Vec::with_capacity(if opts.inspect.is_some() {
        1
    } else {
        image.functions.len()
    });
    for (idx, span) in image.functions.iter().enumerate() {
        let fn_rva = span.start_va.saturating_sub(image.image_base);
        if let Some(target_rva) = opts.inspect
            && fn_rva != target_rva
        {
            continue;
        }
        let fn_end_rva = span.end_va.saturating_sub(image.image_base);
        let samples = sum_profile_samples(&sorted_regions, fn_rva, fn_end_rva);
        work.push((idx, samples));
    }

    // Prioritize profile-hot functions first when a budget is configured.
    if opts.budget_ms.is_some() {
        work.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }

    let next_id = AtomicU64::new(1);
    let started = Instant::now();
    let per_fn_budget = opts.budget_ms.map(|ms| ms.max(1));

    let has_profile = profile_data.is_some();
    let high_budget = opts.budget_ms.is_some_and(|ms| ms >= 2_000);
    let cold_giant_passes: Vec<PassId> = opts
        .passes
        .iter()
        .copied()
        .filter(|&p| p != PassId::Superopt)
        .collect();

    let results: Vec<_> = work
        .par_iter()
        .map(|&(idx, samples)| {
            let span = &image.functions[idx];
            let remaining_ms = per_fn_budget
                .map(|total| total.saturating_sub(started.elapsed().as_millis() as u64));
            let active_passes: &[PassId] = if remaining_ms == Some(0) {
                &[]
            } else if has_profile && samples == 0 && !high_budget && span.bytes.len() > 20_000 {
                &cold_giant_passes
            } else {
                &opts.passes
            };
            let ctx = PassContext {
                image,
                targets: &targets,
                mode: opts.mode,
                cpu: &opts.cpu,
                budget_ms: remaining_ms,
                next_id: &next_id,
            };
            let out = run_function_passes_with_stats(&ctx, active_passes, span);
            (samples, out)
        })
        .collect();

    let mut verified_count = 0u64;
    let mut unverified_count = 0u64;

    for (samples, out_res) in results {
        let mut out = match out_res {
            Ok(o) => o,
            Err(err) => {
                report.notes.push(format!("function pass error: {err}"));
                continue;
            }
        };
        out.report.profile_samples = samples;

        if opts.verify {
            let mut kept = Vec::with_capacity(out.report.candidates.len());
            for cand in out.report.candidates.drain(..) {
                let proven = cand
                    .proof
                    .as_ref()
                    .is_some_and(|p| p.status == VerificationStatus::Proven);
                if proven && cand.excluded.is_none() {
                    verified_count += 1;
                    kept.push(cand);
                } else {
                    unverified_count += 1;
                    *out.report
                        .exclusions
                        .entry(ExclusionReason::InsufficientProof.as_str().to_owned())
                        .or_insert(0) += 1;
                }
            }
            out.report.candidates = kept;
        }

        report.total_functions += 1;
        report.total_blocks += out.blocks;
        report.rdata_zero_loads += out.rdata_zero_loads;
        report.total_instructions += out.report.instructions;
        report.legacy_simd += out.report.legacy_simd;
        report.vex_simd += out.report.vex_simd;
        report.evex_simd += out.report.evex_simd;
        report.total_spills += out.report.spills;
        report.total_vhadd += out.report.vhadd;
        report.total_vzeroupper += out.report.vzeroupper;

        for cand in &out.report.candidates {
            if cand.excluded.is_none() {
                *report
                    .candidates_by_pass
                    .entry(cand.pass.as_str().to_owned())
                    .or_insert(0) += 1;
            }
        }
        for (reason, count) in &out.report.exclusions {
            *report.exclusions.entry(reason.clone()).or_insert(0) += *count;
        }
        if !out.report.candidates.is_empty() {
            report.functions_with_candidates += 1;
        }
        report.functions.push(out.report);
    }

    if opts.verify {
        report.notes.push(format!(
            "verify: {verified_count} proven candidates retained, {unverified_count} rejected"
        ));
    }

    if opts.mca {
        attach_mca_evidence(&opts.cpu, opts.top, image.image_base, &mut report);
    }

    let pass_names: Vec<&str> = opts.passes.iter().map(PassId::as_str).collect();
    report.notes.push(format!(
        "passes={} mode={} targets={}",
        pass_names.join(","),
        opts.mode.as_str(),
        targets.len()
    ));

    report
}

fn attach_mca_evidence(cpu: &str, top: usize, image_base: u64, report: &mut OptimizeReport) {
    let mut ranked: Vec<Candidate> = report
        .functions
        .iter()
        .flat_map(|f| f.candidates.iter().cloned())
        .filter(|c| c.excluded.is_none() && !c.orig_bytes.is_empty() && !c.new_bytes.is_empty())
        .collect();
    ranked.sort_by(|a, b| {
        candidate_benefit_rank(b)
            .cmp(&candidate_benefit_rank(a))
            .then_with(|| a.start_rva.cmp(&b.start_rva))
    });
    ranked.truncate(top.clamp(1, 10));

    if ranked.is_empty() {
        report
            .notes
            .push("mca: no non-empty candidates available for llvm-mca comparison".into());
        return;
    }

    for cand in ranked {
        let start_va = image_base.saturating_add(cand.start_rva);
        let orig = decode_bytes(&cand.orig_bytes, start_va);
        let repl = decode_bytes(&cand.new_bytes, start_va);
        if orig.is_empty() || repl.is_empty() {
            continue;
        }
        match cost::compare_with_mca(&orig, &repl, None, cpu) {
            Ok(delta) => {
                report.notes.push(format!(
                    "mca {:#x} ({}): rtp {:.2}->{:.2} ({:+.2}), uops {}->{} ({:+}), cycles {}->{} ({:+})",
                    cand.start_rva,
                    cand.rule_id,
                    delta.before.block_rthroughput,
                    delta.after.block_rthroughput,
                    delta.rthroughput_delta,
                    delta.before.total_uops,
                    delta.after.total_uops,
                    delta.uops_delta,
                    delta.before.total_cycles,
                    delta.after.total_cycles,
                    delta.cycles_delta,
                ));
            }
            Err(err) => {
                report.notes.push(format!(
                    "mca {:#x} ({}) failed closed: {err}",
                    cand.start_rva, cand.rule_id
                ));
                break;
            }
        }
    }
}

fn decode_bytes(bytes: &[u8], start_va: u64) -> Vec<iced_x86::Instruction> {
    let mut decoder = Decoder::with_ip(64, bytes, start_va, DecoderOptions::NONE);
    let mut out = Vec::new();
    while decoder.can_decode() {
        let instr = decoder.decode();
        if !instr.is_invalid() {
            out.push(instr);
        }
    }
    out
}

fn sum_profile_samples(sorted_regions: &[(u64, u64)], start_rva: u64, end_rva: u64) -> u64 {
    if sorted_regions.is_empty() || start_rva >= end_rva {
        return 0;
    }
    let lo = sorted_regions.partition_point(|&(rva, _)| rva < start_rva);
    let hi = sorted_regions.partition_point(|&(rva, _)| rva < end_rva);
    sorted_regions[lo..hi].iter().map(|&(_, s)| s).sum()
}

fn parse_hex_rva(raw: &str) -> Result<u64, String> {
    let stripped = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(stripped, 16).map_err(|_| format!("invalid hex RVA: '{raw}'"))
}
