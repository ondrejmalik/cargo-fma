//! Machine-level AMD Zen 2 optimizer facade and CLI entry point.

pub mod analysis;
pub mod cost;
pub mod model;
pub mod profile;
pub mod report;
pub mod rewrite;
pub mod verify;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use iced_x86::{Decoder, DecoderOptions, EncodingKind, Mnemonic, OpKind};

use crate::audit::loader;
use crate::audit::model::LoadedImage;
use crate::optimize::model::{
    FunctionOptReport, OptMode, OptimizeReport, PassId, ProfileData, TransformPlan,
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

    // Hook point for Wave 2 pass/search driver: currently emits a valid empty plan
    // when `--plan` or `--apply auto` is requested before Wave 2 passes are registered.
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

    for span in &image.functions {
        let fn_rva = span.start_va.saturating_sub(image.image_base);
        if let Some(target_rva) = opts.inspect
            && fn_rva != target_rva
        {
            continue;
        }
        report.total_functions += 1;

        let mut insns = Vec::new();
        let mut decoder = Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE);
        while decoder.can_decode() {
            let instr = decoder.decode();
            if !instr.is_invalid() {
                insns.push(instr);
            }
        }

        let mut f_rep = FunctionOptReport {
            function_rva: fn_rva,
            name: span.raw_name.clone(),
            instructions: insns.len() as u64,
            legacy_simd: 0,
            vex_simd: 0,
            evex_simd: 0,
            spills: 0,
            vhadd: 0,
            vzeroupper: 0,
            candidates: Vec::new(),
            exclusions: BTreeMap::new(),
            profile_samples: 0,
        };

        for instr in &insns {
            match instr.encoding() {
                EncodingKind::Legacy if is_simd_instruction(instr) => f_rep.legacy_simd += 1,
                EncodingKind::VEX => f_rep.vex_simd += 1,
                EncodingKind::EVEX => f_rep.evex_simd += 1,
                _ => {}
            }
            if matches!(
                instr.mnemonic(),
                Mnemonic::Vhaddps | Mnemonic::Haddps | Mnemonic::Vhaddpd | Mnemonic::Haddpd
            ) {
                f_rep.vhadd += 1;
            }
            if instr.mnemonic() == Mnemonic::Vzeroupper {
                f_rep.vzeroupper += 1;
            }
            if is_stack_spill(instr) {
                f_rep.spills += 1;
            }
            if instr.is_ip_rel_memory_operand() {
                let target_va = instr.ip_rel_memory_address();
                let mem_size = instr.memory_size().size();
                if mem_size > 0
                    && analysis::is_rdata_all_zero(image, target_va, mem_size) == Some(true)
                {
                    report.rdata_zero_loads += 1;
                }
            }
        }

        if let Some(prof) = profile_data {
            let fn_end_rva = span.end_va.saturating_sub(image.image_base);
            f_rep.profile_samples = prof
                .regions
                .iter()
                .filter(|r| r.rva >= fn_rva && r.rva < fn_end_rva)
                .map(|r| r.samples)
                .sum();
        }

        report.total_blocks += count_basic_blocks(&insns);

        report.total_instructions += f_rep.instructions;
        report.legacy_simd += f_rep.legacy_simd;
        report.vex_simd += f_rep.vex_simd;
        report.evex_simd += f_rep.evex_simd;
        report.total_spills += f_rep.spills;
        report.total_vhadd += f_rep.vhadd;
        report.total_vzeroupper += f_rep.vzeroupper;
        if !f_rep.candidates.is_empty() {
            report.functions_with_candidates += 1;
        }
        report.functions.push(f_rep);
    }

    report.notes.push(
        "Pass execution plugin hook active (Wave 2 registers transform passes & superopt search)."
            .into(),
    );
    report
}

fn is_simd_instruction(instr: &iced_x86::Instruction) -> bool {
    (0..instr.op_count()).any(|op| {
        instr.op_kind(op) == OpKind::Register && instr.op_register(op).is_vector_register()
    })
}

fn is_stack_spill(instr: &iced_x86::Instruction) -> bool {
    let has_stack_mem = (0..instr.op_count()).any(|op| {
        instr.op_kind(op) == OpKind::Memory
            && matches!(
                instr.memory_base(),
                iced_x86::Register::RSP | iced_x86::Register::RBP
            )
    });
    has_stack_mem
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

fn count_basic_blocks(insns: &[iced_x86::Instruction]) -> u64 {
    if insns.is_empty() {
        return 0;
    }
    let mut count = 1u64;
    for instr in insns {
        if instr.flow_control() != iced_x86::FlowControl::Next {
            count += 1;
        }
    }
    count
}

fn parse_hex_rva(raw: &str) -> Result<u64, String> {
    let stripped = raw
        .strip_prefix("0x")
        .or_else(|| raw.strip_prefix("0X"))
        .unwrap_or(raw);
    u64::from_str_radix(stripped, 16).map_err(|_| format!("invalid hex RVA: '{raw}'"))
}
