mod analyze;
mod loader;
mod mca;
#[expect(
    dead_code,
    reason = "Later audit stages consume the remaining shared model"
)]
mod model;
pub(crate) mod presentation;
mod render;
mod symbols;

use analyze::inspect;
use model::{
    AuditConfig, DbgHelpConfig, Encoding, IsaGen, MatrixAxis, MemMode, OpClass, SimdWidth, SortKey,
};
use presentation::{
    ActionTarget, ColorChoice, Document, FunctionTarget, Layout, Style, has_terminal_controls,
    safe_block, safe_inline, safe_legacy_output,
};
use regex::Regex;
use std::collections::BTreeMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use symbols::{DbgHelpPath, SymbolOptions};

fn axis(value: &str) -> Result<MatrixAxis, String> {
    match value {
        "width" => Ok(MatrixAxis::Width),
        "op" => Ok(MatrixAxis::Op),
        "mem" => Ok(MatrixAxis::Mem),
        "enc" => Ok(MatrixAxis::Enc),
        _ => Err(format!(
            "invalid matrix axis: {value}; expected width,op,mem,enc"
        )),
    }
}

fn sort_key(value: &str) -> Result<SortKey, String> {
    match value {
        "insns" => Ok(SortKey::Insns),
        "filtered" => Ok(SortKey::Filtered),
        "packed-fp" => Ok(SortKey::PackedFp),
        "fma" => Ok(SortKey::Fma),
        "unfused" => Ok(SortKey::Unfused),
        "spills" => Ok(SortKey::Spills),
        "pressure" => Ok(SortKey::Pressure),
        "vex" => Ok(SortKey::Vex),
        "legacy" => Ok(SortKey::Legacy),
        "hazards" => Ok(SortKey::Hazards),
        "fma-delta" => Ok(SortKey::FmaDelta),
        "unfused-delta" => Ok(SortKey::UnfusedDelta),
        "packed-fp-delta" => Ok(SortKey::PackedFpDelta),
        "spill-delta" => Ok(SortKey::SpillDelta),
        "insn-delta" => Ok(SortKey::InsnDelta),
        "pressure-delta" => Ok(SortKey::PressureDelta),
        _ => Err(format!(
            "invalid audit sort key: {value}; see --help for ordinary and diff sort keys"
        )),
    }
}

#[derive(Default)]
struct OutputOptions {
    baseline: Option<PathBuf>,
    json: bool,
    color: ColorChoice,
    width: Option<usize>,
    expanded: bool,
    max_unfused: Option<u64>,
    max_hazards: Option<u64>,
}

fn is_delta_sort(key: SortKey) -> bool {
    matches!(
        key,
        SortKey::FmaDelta
            | SortKey::UnfusedDelta
            | SortKey::PackedFpDelta
            | SortKey::SpillDelta
            | SortKey::InsnDelta
            | SortKey::PressureDelta
    )
}

fn parse_cli(args: &[String]) -> Result<(PathBuf, AuditConfig, OutputOptions), String> {
    let mut config = AuditConfig::default();
    let mut output = OutputOptions::default();
    let mut path = None;
    // A non-option immediately after a leading --dbghelp is the binary
    // unless a second positional path establishes it as the proxy DLL.
    let mut ambiguous_dbghelp = false;
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        let option = arg.split_once('=').map_or(arg.as_str(), |(name, _)| name);
        if matches!(option, "--color" | "--width") {
            let value = arg
                .split_once('=')
                .map(|(_, value)| value)
                .or_else(|| args.next().map(String::as_str))
                .unwrap_or("");
            if option == "--color" {
                output.color = match value {
                    "auto" => ColorChoice::Auto,
                    "always" => ColorChoice::Always,
                    "never" => ColorChoice::Never,
                    _ => return Err("--color requires auto, always or never".into()),
                };
            } else {
                output.width = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("--width requires a positive column count")?,
                );
            }
            continue;
        }
        let f = config.filter;
        config.filter = match arg.as_str() {
            "--scalar" => f.with_width(SimdWidth::Scalar),
            "--128" => f.with_width(SimdWidth::W128),
            "--256" => f.with_width(SimdWidth::W256),
            "--512" => f.with_width(SimdWidth::W512),
            "--mask" => f.with_width(SimdWidth::Mask),
            "--packed" => f.packed(),
            "--fp" => f.with_op(OpClass::FpArith),
            "--int" => f.with_op(OpClass::IntArith),
            "--logic" => f.with_op(OpClass::Logic),
            "--zero" => f.with_op(OpClass::ZeroIdiom),
            "--shuffle" => f.with_op(OpClass::Shuffle),
            "--mov" => f.with_op(OpClass::Move),
            "--cvt" => f.with_op(OpClass::CmpCvt),
            "--arith" => f.arith(),
            "--compute" => f.compute(),
            "--no-zero" => f.no_zero(),
            "--no-mov" => f.no_mov(),
            "--reg" => f.with_mem(MemMode::RegOnly),
            "--mem" => f.memory(),
            "--load" => f.with_mem(MemMode::MemLoad),
            "--store" => f.with_mem(MemMode::MemStore),
            "--spill" => f.with_mem(MemMode::StackSpill),
            "--leg" => f.with_encoding(Encoding::Legacy),
            "--vex" => f.with_encoding(Encoding::Vex),
            "--evex" => f.with_encoding(Encoding::Evex),
            "--pdb" => {
                let value = args
                    .next()
                    .filter(|v| !v.starts_with('-') && !v.is_empty())
                    .ok_or("--pdb requires a path")?;
                config.pdb = Some(PathBuf::from(value));
                f
            }
            "--dbghelp" => {
                if config.dbghelp.is_some() {
                    return Err("--dbghelp may be specified only once".into());
                }
                config.dbghelp = Some(DbgHelpConfig::Auto);
                if args
                    .peek()
                    .is_some_and(|v| !v.starts_with('-') && !v.is_empty())
                {
                    let value = PathBuf::from(args.next().unwrap());
                    if path.is_some() {
                        config.dbghelp = Some(DbgHelpConfig::Explicit(value));
                    } else {
                        path = Some(value);
                        ambiguous_dbghelp = true;
                    }
                }
                f
            }
            "--dbghelp-no-map" => {
                config.dbghelp_no_map = true;
                f
            }
            "--dbghelp-fuzzy" => {
                config.dbghelp_fuzzy = true;
                f
            }
            "--pressure" => {
                config.pressure = true;
                f
            }
            "--by-crate" => {
                config.by_crate = true;
                f
            }
            "--mca" => {
                config.mca = true;
                f
            }
            "--print-asm-cmds" => {
                config.print_asm_cmds = true;
                f
            }
            "--fast-mode-hint" => {
                config.fast_mode_hint = true;
                f
            }
            "--json" => {
                output.json = true;
                f
            }
            "--expanded" => {
                output.expanded = true;
                f
            }
            "--diff" => {
                if output.baseline.is_some() || (path.is_some() && !ambiguous_dbghelp) {
                    return Err("--diff requires exactly two paths and no positional binary".into());
                }
                if ambiguous_dbghelp {
                    config.dbghelp = path.take().map(DbgHelpConfig::Explicit);
                    ambiguous_dbghelp = false;
                }
                let mut next_path = || {
                    args.next()
                        .filter(|v| !v.starts_with('-') && !v.is_empty())
                        .map(PathBuf::from)
                        .ok_or("--diff requires BASE and NEW paths")
                };
                output.baseline = Some(next_path()?);
                path = Some(next_path()?);
                config.diff = true;
                f
            }
            "--fail-on-unfused" | "--fail-on-hazards" => {
                let value = args
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .ok_or_else(|| format!("{arg} requires a nonnegative integer MAX"))?;
                let threshold = if arg == "--fail-on-unfused" {
                    &mut output.max_unfused
                } else {
                    &mut output.max_hazards
                };
                if threshold.replace(value).is_some() {
                    return Err(format!("{arg} may be specified only once"));
                }
                f
            }
            "--isa" | "--matrix" | "--fma-window" | "--sym" | "--crate" | "--top" | "--sort"
            | "--mca-detail" | "--mcpu" | "--cpu" | "--llvm-mca" | "--inspect" | "--asm"
            | "--fma-obj" => {
                let value = args
                    .next()
                    .filter(|v| !v.starts_with("--") && !v.is_empty())
                    .ok_or_else(|| format!("{arg} requires a value"))?;
                match arg.as_str() {
                    "--isa" => f.with_isa(match value.as_str() {
                        "v1" => IsaGen::V1,
                        "v2" => IsaGen::V2,
                        "v3" => IsaGen::V3,
                        "v4" => IsaGen::V4,
                        "ext" => IsaGen::Ext,
                        _ => return Err(format!("invalid ISA generation: {value}")),
                    }),
                    "--matrix" => {
                        let (a, b) = value
                            .split_once(',')
                            .ok_or("--matrix requires two comma-separated axes")?;
                        let (a, b) = (axis(a)?, axis(b)?);
                        if a == b {
                            return Err("--matrix requires two distinct axes".into());
                        }
                        config.matrix = Some((a, b));
                        f
                    }
                    "--fma-window" => {
                        config.fma_window = value
                            .parse()
                            .map_err(|_| format!("invalid FMA window: {value}"))?;
                        f
                    }
                    "--sym" => {
                        Regex::new(value).map_err(|e| format!("invalid --sym regex: {e}"))?;
                        config.sym = Some(value.clone());
                        f
                    }
                    "--crate" => {
                        config.crate_prefix = Some(value.clone());
                        f
                    }
                    "--top" => {
                        config.top =
                            Some(value.parse::<usize>().ok().filter(|n| *n > 0).ok_or_else(
                                || {
                                    format!(
                                        "invalid --top count: {value}; expected a positive integer"
                                    )
                                },
                            )?);
                        f
                    }
                    "--sort" => {
                        config.sort = Some(sort_key(value)?);
                        f
                    }
                    "--mca-detail" => {
                        config.mca_detail = Some(value.clone());
                        f
                    }
                    "--mcpu" | "--cpu" => {
                        config.mcpu = value.clone();
                        f
                    }
                    "--llvm-mca" => {
                        config.llvm_mca = Some(PathBuf::from(value));
                        f
                    }
                    "--inspect" | "--asm" => {
                        config.inspect = Some(value.clone());
                        f
                    }
                    "--fma-obj" => {
                        config.fma_obj = Some(PathBuf::from(value));
                        f
                    }
                    _ => unreachable!(),
                }
            }
            "--" => {
                let value = args.next().ok_or("-- requires a binary path")?;
                if (path.is_some() && !ambiguous_dbghelp) || args.next().is_some() {
                    return Err("audit accepts exactly one binary path".into());
                }
                if ambiguous_dbghelp {
                    config.dbghelp = path.take().map(DbgHelpConfig::Explicit);
                }
                path = Some(PathBuf::from(value));
                break;
            }
            _ if arg.starts_with('-') => return Err(format!("unknown audit option: {arg}")),
            _ => {
                if ambiguous_dbghelp {
                    config.dbghelp = path.take().map(DbgHelpConfig::Explicit);
                    ambiguous_dbghelp = false;
                }
                if path.replace(PathBuf::from(arg)).is_some() {
                    return Err("audit accepts exactly one binary path".into());
                }
                f
            }
        };
    }
    if config.dbghelp.is_none() && (config.dbghelp_no_map || config.dbghelp_fuzzy) {
        return Err("--dbghelp-no-map and --dbghelp-fuzzy require --dbghelp".into());
    }
    if config.inspect.is_some() && config.mca_detail.is_some() {
        return Err("--inspect and --mca-detail select different output modes".into());
    }
    if config
        .sort
        .is_some_and(|key| is_delta_sort(key) != config.diff)
    {
        return Err("use delta sort keys only with --diff, and ordinary sort keys only for single-binary audits".into());
    }
    let detail = config.inspect.is_some() || config.mca_detail.is_some();
    if detail
        && (config.diff
            || output.json
            || output.max_unfused.is_some()
            || output.max_hazards.is_some())
    {
        return Err(
            "inspection/detail modes cannot be combined with --diff, --json or threshold gates"
                .into(),
        );
    }
    if config.diff
        && (config.filter.is_active()
            || config.sym.is_some()
            || config.crate_prefix.is_some()
            || config.matrix.is_some()
            || config.by_crate
            || config.print_asm_cmds
            || config.fast_mode_hint
            || config.fma_obj.is_some()
            || config.pdb.is_some())
    {
        return Err("--diff is a binary-wide comparison; filters, matrix, crate rollups, assembly hints and explicit PDB paths are not supported in diff mode".into());
    }
    // JSON takes precedence over matrix and crate text views, as in the
    // prototype. Keep their validated options (by-crate requests pressure),
    // but do not append text tables to the structured report.
    if output.json && (config.print_asm_cmds || config.fast_mode_hint || config.fma_obj.is_some()) {
        return Err("--json exports structured metrics; text-only assembly views cannot be combined with it".into());
    }
    if output.json && !config.diff && config.top.is_none() {
        config.top = Some(5);
    }
    Ok((
        path.ok_or("usage: cargo fma audit <binary_or_object_path> [OPTIONS]")?,
        config,
        output,
    ))
}

#[cfg(test)]
fn parse_args(args: &[String]) -> Result<(PathBuf, AuditConfig), String> {
    parse_cli(args).map(|(path, config, _)| (path, config))
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let (path, config, output) = parse_cli(args)?;
    run_audit(&path, &config, &output)
}

pub fn run_default(path: &Path) -> Result<(), String> {
    run_audit(path, &AuditConfig::default(), &OutputOptions::default())
}

fn symbol_options(config: &AuditConfig) -> SymbolOptions {
    SymbolOptions {
        pdb: config.pdb.clone(),
        dbghelp: config.dbghelp.as_ref().map(|value| match value {
            DbgHelpConfig::Auto => DbgHelpPath::Auto,
            DbgHelpConfig::Explicit(path) => DbgHelpPath::Explicit(path.clone()),
        }),
        dbghelp_no_map: config.dbghelp_no_map,
        dbghelp_fuzzy: config.dbghelp_fuzzy,
    }
}

fn load_report(
    path: &Path,
    config: &AuditConfig,
    require_jit_footer: bool,
) -> Result<(model::LoadedImage, model::AuditReport), String> {
    if !path.is_file() {
        return Err(format!(
            "binary not found: {}",
            safe_inline(&path.to_string_lossy())
        ));
    }
    let image = loader::load_image(path, require_jit_footer)
        .map_err(|error| safe_legacy_output(error, !path.to_string_lossy().contains('\n')))?;
    // The CFG pass is opt-in. Ranking by spills/pressure and rolling up spills
    // need it even when the user has not requested the pressure columns.
    let mut report = if !config.pressure && config.needs_pressure_analysis() {
        let analysis_config = AuditConfig {
            pressure: true,
            ..config.clone()
        };
        analyze::analyze_image(&image, &analysis_config)?
    } else {
        analyze::analyze_image(&image, config)?
    };
    self::symbols::resolve_symbols(path, &image, &mut report, &symbol_options(config))?;
    report.binary = path.to_path_buf();
    Ok((image, report))
}

#[cfg(test)]
fn analyze_report(path: &Path, config: &AuditConfig) -> Result<model::AuditReport, String> {
    load_report(path, config, false).map(|(_, report)| report)
}

fn inspect_options(config: &AuditConfig) -> inspect::InspectOptions<'_> {
    inspect::InspectOptions {
        fma_obj: config.fma_obj.as_deref(),
        mca: config.mca,
        mcpu: &config.mcpu,
        fast_mode_hint: config.fast_mode_hint,
        audit: config,
    }
}

fn function_span<'a>(
    image: &'a model::LoadedImage,
    function: &model::FunctionReport,
) -> Result<&'a model::FunctionSpan, String> {
    image
        .functions
        .binary_search_by_key(&function.start_va, |span| span.start_va)
        .ok()
        .map(|index| &image.functions[index])
        .filter(|span| span.end_va == function.end_va)
        .ok_or_else(|| format!("function bytes unavailable at {:#x}", function.start_va))
}

type McaFailures = BTreeMap<u64, String>;

fn populate_mca(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    config: &AuditConfig,
) -> Result<McaFailures, String> {
    let ranked = render::ranked_functions(report, config)?;
    let limit = config.effective_top().unwrap_or(5);
    let addresses: Vec<_> = ranked.into_iter().take(limit).map(|f| f.start_va).collect();
    populate_mca_addresses(image, report, config, &addresses)
}

fn populate_mca_addresses(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    config: &AuditConfig,
    selected: &[u64],
) -> Result<McaFailures, String> {
    let tool = mca::discover_llvm_mca(config.llvm_mca.as_deref())?;
    populate_mca_with(image, report, selected, |regions| {
        mca::run_summary(&tool, &config.mcpu, regions)
    })
}

fn populate_mca_with(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    selected: &[u64],
    run: impl FnOnce(&[mca::McaRegion]) -> Result<Vec<Result<model::McaMetrics, String>>, String>,
) -> Result<McaFailures, String> {
    let mut regions = Vec::new();
    let mut addresses = Vec::new();
    for address in selected {
        let function = report
            .functions
            .iter()
            .find(|f| f.start_va == *address)
            .ok_or_else(|| format!("function not found at {address:#x}"))?;
        let span = function_span(image, function)?;
        match mca::select_region(span) {
            Ok(region) => {
                addresses.push(function.start_va);
                regions.push(region);
            }
            Err(error) => {
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "llvm-mca: {} rva={:#x} {}: {}",
                    safe_inline(&report.binary.to_string_lossy()),
                    function
                        .start_va
                        .checked_sub(report.image_base)
                        .ok_or("function VA precedes image base")?,
                    safe_inline(&function.short_name),
                    safe_inline(&error)
                );
            }
        }
    }
    if regions.is_empty() {
        let _ = writeln!(
            std::io::stderr().lock(),
            "llvm-mca: unavailable (no modelable selected region)"
        );
        return Ok(McaFailures::new());
    }
    let metrics = run(&regions)?;
    if metrics.len() != addresses.len() {
        return Err("llvm-mca result count does not match modeled functions".into());
    }
    let mut failures = McaFailures::new();
    for (address, metrics) in addresses.into_iter().zip(metrics) {
        let function = report
            .functions
            .iter_mut()
            .find(|f| f.start_va == address)
            .ok_or_else(|| format!("modeled function disappeared at {address:#x}"))?;
        match metrics {
            Ok(metrics) => function.mca = Some(metrics),
            Err(error) => {
                function.mca = None;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "llvm-mca: {} rva={:#x} {}: {}",
                    safe_inline(&report.binary.to_string_lossy()),
                    address
                        .checked_sub(report.image_base)
                        .ok_or("function VA precedes image base")?,
                    safe_inline(&function.short_name),
                    safe_inline(&error),
                );
                failures.insert(address, error);
            }
        }
    }
    Ok(failures)
}

fn combine_mca_gate(gate: Result<(), String>, failures: usize) -> Result<(), String> {
    if failures == 0 {
        return gate;
    }
    let mca = format!("llvm-mca: {failures} selected region(s) failed (ERR)");
    match gate {
        Ok(()) => Err(mca),
        Err(error) => Err(format!("{error}; {mca}")),
    }
}

fn threshold_result(unfused: u64, hazards: u64, options: &OutputOptions) -> Result<(), String> {
    let mut failures = Vec::new();
    for (flag, count, max) in [
        ("--fail-on-unfused", unfused, options.max_unfused),
        ("--fail-on-hazards", hazards, options.max_hazards),
    ] {
        if let Some(max) = max
            && count > max
        {
            failures.push(format!("{flag}: observed {count}, maximum {max}"));
        }
    }
    if failures.is_empty() {
        Ok(())
    } else {
        Err(failures.join("; "))
    }
}

impl OutputOptions {
    fn has_thresholds(&self) -> bool {
        self.max_unfused.is_some() || self.max_hazards.is_some()
    }

    fn layout(&self) -> Layout {
        Layout::for_stdout(self.width, self.expanded)
    }

    fn text(&self, document: Document<'_>) -> String {
        document.into_text(self.color.for_stdout(self.json))
    }
}

// A failed threshold still has a complete report to print to stdout.
type AuditOutput = (String, Result<(), String>);

fn append_replay<'a>(
    output: &mut Document<'a>,
    label: &str,
    action: ActionTarget<'a>,
    command: &str,
) {
    use std::fmt::Write as _;
    let _ = writeln!(output);
    output.span(Style::Label, None, format_args!("  {label}: "));
    if has_terminal_controls(command) {
        output.span(
            Style::Warning,
            Some(action),
            format_args!("Replay unavailable for arguments containing terminal controls."),
        );
    } else {
        // Keep the command on one logical line for copying. A terminal may
        // soft-wrap it; the action retains the exact identity independently.
        output.span(Style::Emphasis, Some(action), format_args!("$ {command}"));
    }
    let _ = writeln!(output);
}

fn inspection_output_document<'a>(
    path: &'a Path,
    image: &model::LoadedImage,
    function: &model::FunctionReport,
    config: &'a AuditConfig,
) -> Result<Document<'a>, String> {
    let opts = inspect_options(config);
    let document = inspect::inspect_document(path, image, function, &opts)?;
    let mut output = render::inspection_document(&document);
    let target = FunctionTarget::from_va(path, function.start_va, image.image_base)
        .ok_or("function VA precedes image base")?;
    let command = inspect::mca_replay_command(path, function, image.image_base, &opts)?;
    append_replay(
        &mut output,
        "Next step",
        ActionTarget::McaDetail {
            function: target,
            mcpu: &config.mcpu,
        },
        &command,
    );
    Ok(output)
}

fn mca_detail_document<'a>(
    path: &'a Path,
    image: &model::LoadedImage,
    function: &model::FunctionReport,
    config: &'a AuditConfig,
    layout: Layout,
) -> Result<Document<'a>, String> {
    let region = mca::select_region(function_span(image, function)?)?;
    let tool = mca::discover_llvm_mca(config.llvm_mca.as_deref())?;
    let mut summary = mca::run_summary(&tool, &config.mcpu, std::slice::from_ref(&region))?;
    if summary.len() != 1 {
        return Err("llvm-mca detail summary did not return exactly one region".into());
    }
    let metrics = summary
        .pop()
        .ok_or("llvm-mca detail summary is missing")??;
    let detail = mca::run_detail(&tool, &config.mcpu, &region)?;
    render_mca_detail(
        path,
        image.image_base,
        function,
        config,
        layout,
        (&region, &metrics, &detail),
    )
}

fn render_mca_detail<'a>(
    path: &'a Path,
    image_base: u64,
    function: &model::FunctionReport,
    config: &'a AuditConfig,
    layout: Layout,
    (region, metrics, detail): (&mca::McaRegion, &model::McaMetrics, &str),
) -> Result<Document<'a>, String> {
    use std::fmt::Write as _;
    let target = FunctionTarget::from_va(path, function.start_va, image_base)
        .ok_or("function VA precedes image base")?;
    let region_rva = region
        .start_va
        .checked_sub(image_base)
        .ok_or("modeled region VA precedes image base")?;
    let mut output = Document::default();
    output.wrapped_line(
        Style::Heading,
        layout.width,
        2,
        &format!(
            "=== llvm-mca -mcpu={} -bottleneck-analysis -timeline ===",
            safe_inline(&config.mcpu)
        ),
    );
    let name = if layout.expanded && !function.full_name.is_empty() {
        &function.full_name
    } else {
        &function.short_name
    };
    let _ = write!(output, "  ");
    let used = output.wrapped_span(
        Style::Emphasis,
        Some(ActionTarget::Inspect(target)),
        layout.width,
        2,
        2,
        &safe_inline(name),
    );
    output.wrapped_span(
        Style::Muted,
        None,
        layout.width,
        2,
        used,
        &format!(
            " (rva={:#x}) | {} at RVA {:#x} ({} instructions)",
            target.rva,
            if region.is_loop {
                "loop"
            } else {
                "straight-line region"
            },
            region_rva,
            region.instruction_count()
        ),
    );
    let _ = writeln!(output);
    output.wrapped_line(
        Style::Emphasis,
        layout.width,
        2,
        &format!(
            "  IPC: {:.2} | Block RThroughput: {:.1} | Total uOps: {}",
            metrics.ipc, metrics.block_rthroughput, metrics.total_uops
        ),
    );
    output.wrapped_line(
        Style::Label,
        layout.width,
        2,
        &format!(
            "  Top aggregate resource: {}",
            safe_inline(metrics.bottleneck.as_deref().unwrap_or("N/A"))
        ),
    );
    // A heavily used port is not proof of the simulator's bottleneck cause.
    // Preserve LLVM's actual bottleneck analysis and timeline below.
    output.wrapped_line(
        Style::Muted,
        layout.width,
        2,
        "  Bottleneck cause: see raw LLVM analysis below",
    );
    let _ = output.write_str(&safe_block(detail));
    if !detail.ends_with('\n') {
        let _ = writeln!(output);
    }
    let command =
        inspect::inspect_replay_command(path, function, image_base, &inspect_options(config))?;
    append_replay(
        &mut output,
        "Inspect body",
        ActionTarget::Inspect(target),
        &command,
    );
    Ok(output)
}

fn audit_output_with_options(
    path: &Path,
    config: &AuditConfig,
    options: &OutputOptions,
) -> Result<AuditOutput, String> {
    if let Some(baseline) = options.baseline.as_deref() {
        return diff_output(baseline, path, config, options);
    }
    let (image, mut report) = load_report(path, config, options.has_thresholds())?;
    if let Some(query) = config.inspect.as_deref().or(config.mca_detail.as_deref()) {
        let mut ranked = render::ranked_functions(&report, config)?;
        // A rank refers to the displayed table. Exact addresses and names
        // search the full function-filtered set, independent of top-N.
        if query.starts_with('#')
            && let Some(limit) = config.effective_top()
        {
            ranked.truncate(limit);
        }
        let function = inspect::resolve_query(&ranked, report.image_base, query)?;
        if config.inspect.is_some() {
            // Errors still arrive as flattened strings. Successful inspection
            // uses typed spans and preserves structural newlines independently.
            let preserve_newlines = !function.short_name.contains('\n')
                && !config.mcpu.contains('\n')
                && ![Some(path), config.fma_obj.as_deref()]
                    .into_iter()
                    .flatten()
                    .any(|value| value.to_string_lossy().contains('\n'));
            return inspection_output_document(path, &image, function, config)
                .map(|document| (options.text(document), Ok(())))
                .map_err(|error| safe_legacy_output(error, preserve_newlines));
        }
        let output = mca_detail_document(path, &image, function, config, options.layout())?;
        return Ok((options.text(output), Ok(())));
    }
    let failures = if config.mca {
        populate_mca(&image, &mut report, config)?
    } else {
        McaFailures::new()
    };
    // Preserve the ordinary audit's lifetime: decoded image bytes are no
    // longer needed when rendering the report.
    drop(image);
    let gate = combine_mca_gate(
        threshold_result(
            report.stats.unfused.windowed_total(),
            report.stats.hazards.sse_avx_hazards,
            options,
        ),
        failures.len(),
    );
    let rendered = if options.json {
        render::render_json(&report, config)?
    } else if failures.is_empty() {
        options.text(render::report_document(&report, config, options.layout())?)
    } else {
        options.text(render::report_document_with_mca_failures(
            &report,
            config,
            options.layout(),
            &failures,
        )?)
    };
    Ok((rendered, gate))
}

fn diff_output(
    baseline: &Path,
    candidate: &Path,
    config: &AuditConfig,
    options: &OutputOptions,
) -> Result<AuditOutput, String> {
    use model::diff::DiffReport;
    let (base_image, mut base) = load_report(baseline, config, false)?;
    let (new_image, mut new) = load_report(candidate, config, options.has_thresholds())?;
    let sort = config.diff_sort();
    let mut diff = DiffReport::compare(&base, &new);
    diff.sort(sort)?;
    let (baseline_failures, candidate_failures) = if config.mca {
        let pairs = diff.pairs.iter().take(config.effective_top().unwrap_or(5));
        let old_addresses: Vec<_> = pairs.clone().map(|p| p.baseline.start_va).collect();
        let new_addresses: Vec<_> = pairs.map(|p| p.candidate.start_va).collect();
        let baseline_failures =
            populate_mca_addresses(&base_image, &mut base, config, &old_addresses)?;
        let candidate_failures =
            populate_mca_addresses(&new_image, &mut new, config, &new_addresses)?;
        diff = DiffReport::compare(&base, &new);
        diff.sort(sort)?;
        (baseline_failures, candidate_failures)
    } else {
        (McaFailures::new(), McaFailures::new())
    };
    let gate = combine_mca_gate(
        threshold_result(
            diff.summary.unfused.candidate,
            diff.summary.hazards.candidate,
            options,
        ),
        baseline_failures.len() + candidate_failures.len(),
    );
    let rendered = if options.json {
        render::render_json_value(&diff)?
    } else if baseline_failures.is_empty() && candidate_failures.is_empty() {
        options.text(render::diff_document(&diff, config, options.layout()))
    } else {
        options.text(render::diff_document_with_mca_failures(
            &diff,
            config,
            options.layout(),
            &baseline_failures,
            &candidate_failures,
        ))
    };
    Ok((rendered, gate))
}

fn run_audit(path: &Path, config: &AuditConfig, options: &OutputOptions) -> Result<(), String> {
    let (rendered, gate) = audit_output_with_options(path, config, options)?;
    presentation::write_output(std::io::stdout().lock(), &rendered, gate)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_mca_results_keep_addresses_metrics_and_fail_closed_output() {
        let base = 0x1000;
        let image = model::LoadedImage {
            image_base: base,
            format: model::BinaryFormat::RyuJit,
            functions: [
                (0x10, "Good", &[0x0f, 0x58, 0xc1, 0xc3][..]),
                (0x20, "Bad", &[0x0f, 0x59, 0xc1, 0xc3][..]),
                (0x30, "Unavailable", &[0xc3][..]),
            ]
            .into_iter()
            .map(|(rva, name, bytes)| model::FunctionSpan {
                start_va: base + rva,
                end_va: base + rva + bytes.len() as u64,
                bytes: bytes.to_vec(),
                raw_name: Some(name.into()),
                ..Default::default()
            })
            .collect(),
            ..Default::default()
        };
        let config = AuditConfig {
            mca: true,
            top: Some(3),
            ..Default::default()
        };
        let mut report = analyze::analyze_image(&image, &config).unwrap();
        report.binary = PathBuf::from("fixture with spaces.asm");
        let metrics = model::McaMetrics {
            mcpu: config.mcpu.clone(),
            ipc: 1.25,
            block_rthroughput: 2.5,
            total_uops: 100,
            bottleneck: Some("TestPort".into()),
        };
        let failures = populate_mca_with(
            &image,
            &mut report,
            &[base + 0x30, base + 0x20, base + 0x10],
            |regions| {
                assert_eq!(
                    regions.iter().map(|r| r.start_va).collect::<Vec<_>>(),
                    [base + 0x20, base + 0x10]
                );
                Ok(vec![
                    Err("test unsupported region".into()),
                    Ok(metrics.clone()),
                ])
            },
        )
        .unwrap();
        assert_eq!(failures.keys().copied().collect::<Vec<_>>(), [base + 0x20]);
        assert_eq!(report.functions[0].mca.as_ref(), Some(&metrics));
        assert!(report.functions[1..].iter().all(|f| f.mca.is_none()));
        let layout = Layout::from_widths(Some(120), None, None, false);
        let document =
            render::report_document_with_mca_failures(&report, &config, layout, &failures).unwrap();
        let plain = document.into_text(false);
        for expected in [
            "Good",
            "Bad",
            "Unavailable",
            "1.25",
            "2.5",
            "TestPort",
            "ERR",
            "N/A",
        ] {
            assert!(plain.contains(expected), "{expected}: {plain}");
        }
        let json: serde_json::Value =
            serde_json::from_str(&render::render_json(&report, &config).unwrap()).unwrap();
        for function in json["top_functions"].as_array().unwrap() {
            if function["start_va"] == base + 0x10 {
                assert_eq!(function["mca"]["ipc"], 1.25);
            } else {
                assert!(function["mca"].is_null());
            }
        }
        let mut stdout = Vec::new();
        let error = presentation::write_output(
            &mut stdout,
            &plain,
            combine_mca_gate(Err("threshold failure".into()), failures.len()),
        )
        .unwrap_err();
        assert_eq!(stdout, plain.as_bytes());
        assert!(
            error.contains("threshold failure") && error.contains("1 selected region(s) failed")
        );
        let empty = populate_mca_with(&image, &mut report, &[base + 0x30], |_| {
            panic!("empty selection must not spawn")
        })
        .unwrap();
        assert!(empty.is_empty());
        let function = &report.functions[0];
        let region = mca::select_region(function_span(&image, function).unwrap()).unwrap();
        let detail = render_mca_detail(
            &report.binary,
            base,
            function,
            &config,
            layout,
            (&region, &metrics, "actual raw timeline\n"),
        )
        .unwrap();
        let target = FunctionTarget {
            binary: &report.binary,
            rva: 0x10,
        };
        assert!(
            detail
                .spans()
                .any(|span| span.action == Some(ActionTarget::Inspect(target))
                    && span.text.contains("--inspect 0x10"))
        );
        let text = detail.into_text(false);
        assert!(text.contains("IPC: 1.25") && text.contains("Block RThroughput: 2.5"));
        assert!(
            text.contains("Total uOps: 100") && text.contains("Top aggregate resource: TestPort")
        );
        assert!(text.contains("actual raw timeline") && text.contains("Inspect body:"));
        let inspection_config = AuditConfig {
            mca: false,
            ..config.clone()
        };
        let inspection =
            inspection_output_document(&report.binary, &image, function, &inspection_config)
                .unwrap();
        assert!(inspection.spans().any(|span| span.action
            == Some(ActionTarget::McaDetail {
                function: target,
                mcpu: &inspection_config.mcpu
            })
            && span.text.contains("--mca-detail 0x10")));
    }

    fn parse(flags: &str) -> Result<(PathBuf, AuditConfig), String> {
        parse_args(
            &flags
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn diff_json_and_threshold_options() {
        let parse = |flags: &str| {
            parse_cli(
                &flags
                    .split_whitespace()
                    .map(str::to_owned)
                    .collect::<Vec<_>>(),
            )
        };
        let (path, config, options) = parse("--sort spill-delta --diff base.exe new.exe --json --top 3 --fail-on-unfused 0 --fail-on-hazards 5").unwrap();
        assert_eq!(path, Path::new("new.exe"));
        assert_eq!(options.baseline.as_deref(), Some(Path::new("base.exe")));
        assert!(config.diff && config.needs_pressure_analysis() && options.json);
        assert_eq!(config.sort, Some(SortKey::SpillDelta));
        assert_eq!(config.top, Some(3));
        assert_eq!(options.max_unfused, Some(0));
        assert_eq!(options.max_hazards, Some(5));
        let (_, config, options) =
            parse("x --top 5 --pressure --by-crate --matrix width,op --json").unwrap();
        assert!(options.json && config.pressure && config.by_crate);
        assert_eq!(config.matrix, Some((MatrixAxis::Width, MatrixAxis::Op)));
        assert_eq!(config.top, Some(5));
        assert!(config.needs_pressure_analysis());
        for flags in [
            "--diff",
            "--diff base",
            "--diff base --json",
            "x --diff a b",
            "--diff a b c",
            "--diff a b --diff c d",
            "--diff a b --sort pressure",
            "x --sort insn-delta",
            "x --fail-on-hazards -1",
            "x --fail-on-unfused",
            "x --fail-on-unfused 0 --fail-on-unfused 1",
            "x --json --inspect #1",
            "x --json --matrix width,width",
            "x --json --print-asm-cmds",
            "x --json --fast-mode-hint",
            "x --json --fma-obj x.fma.o",
            "--diff a b --json --matrix width,op",
            "--diff a b --json --by-crate",
            "--diff a b --fp",
            "x --mca-detail #1 --fail-on-hazards 0",
        ] {
            assert!(parse(flags).is_err(), "{flags}");
        }
        assert!(
            parse("x --json --sort pressure")
                .unwrap()
                .1
                .needs_pressure_analysis()
        );
    }

    #[test]
    fn threshold_gates_are_inclusive_and_report_both_failures() {
        let options = OutputOptions {
            max_unfused: Some(2),
            max_hazards: Some(3),
            ..Default::default()
        };
        assert!(threshold_result(2, 3, &options).is_ok());
        assert!(threshold_result(1, 0, &options).is_ok());
        assert!(
            threshold_result(3, 3, &options)
                .unwrap_err()
                .contains("--fail-on-unfused")
        );
        assert!(
            threshold_result(2, 4, &options)
                .unwrap_err()
                .contains("--fail-on-hazards")
        );
        let both = threshold_result(3, 4, &options).unwrap_err();
        assert!(both.contains("observed 3, maximum 2") && both.contains("observed 4, maximum 3"));
        assert!(threshold_result(u64::MAX, u64::MAX, &OutputOptions::default()).is_ok());
    }

    #[test]
    fn gate_checks_candidate_binary_even_with_empty_function_selection() {
        let path = std::env::temp_dir().join(format!(
            "cargo-fma-gates-{}-{}.asm",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        struct Listing(PathBuf);
        impl Drop for Listing {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let listing = Listing(path);
        std::fs::write(
            &listing.0,
            concat!(
                "; Assembly listing for method Test:Kernel() (FullOpts)\n",
                "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n",
                "0F59C1 mulps xmm0,xmm1\n",
                "0F58C2 addps xmm0,xmm2\n",
                "C5F458C2 vaddps ymm0,ymm1,ymm2\n",
                "0F58C2 addps xmm0,xmm2\n",
                "C3 ret\n",
                "; Total bytes of code 14\n",
            ),
        )
        .unwrap();
        let config = AuditConfig {
            sym: Some("no-such-method".into()),
            ..Default::default()
        };
        let options = OutputOptions {
            json: true,
            color: ColorChoice::Always,
            width: Some(22),
            expanded: true,
            max_unfused: Some(0),
            max_hazards: Some(0),
            ..Default::default()
        };
        let (output, gate) = audit_output_with_options(&listing.0, &config, &options).unwrap();
        let document: serde_json::Value = serde_json::from_str(&output).unwrap();
        assert_eq!(document["filtered_instructions"], 0);
        assert_eq!(document["unfused_windowed_total"], 1);
        assert_eq!(document["stats"]["hazards"]["sse_avx_hazards"], 2);
        let error = gate.unwrap_err();
        assert!(error.contains("--fail-on-unfused") && error.contains("--fail-on-hazards"));
        // A self-diff has zero deltas but must still reject the candidate's
        // absolute hazard and unfused counts.
        let diff_config = AuditConfig {
            diff: true,
            ..Default::default()
        };
        let diff_options = OutputOptions {
            baseline: Some(listing.0.clone()),
            ..options
        };
        let (output, gate) =
            audit_output_with_options(&listing.0, &diff_config, &diff_options).unwrap();
        let report: model::diff::DiffReport = serde_json::from_str(&output).unwrap();
        assert_eq!(report.summary.unfused.delta, 0);
        assert_eq!(report.summary.hazards.delta, 0);
        assert!(gate.is_err());

        let complete = std::fs::read_to_string(&listing.0).unwrap();
        let baseline = Listing(listing.0.with_extension("baseline.asm"));
        std::fs::write(&baseline.0, &complete).unwrap();
        let invoke = |diff, gate_flag| {
            let mut args = Vec::new();
            if diff {
                args.extend(["--diff".into(), baseline.0.to_string_lossy().into_owned()]);
            }
            args.extend([listing.0.to_string_lossy().into_owned(), "--json".into()]);
            if let Some(flag) = gate_flag {
                args.extend([String::from(flag), "10".into()]);
            }
            let (path, config, options) = parse_cli(&args)?;
            audit_output_with_options(&path, &config, &options).and_then(|(_, gate)| gate)
        };
        let snippet = "; Assembly listing for method Test:Incomplete()\nC3 ret\n";
        for candidate in [
            format!("{snippet}{complete}"),
            format!("{complete}{snippet}"),
        ] {
            std::fs::write(&listing.0, candidate).unwrap();
            for diff in [false, true] {
                assert!(invoke(diff, None).is_ok());
                for flag in ["--fail-on-unfused", "--fail-on-hazards"] {
                    let error = invoke(diff, Some(flag)).unwrap_err();
                    assert!(
                        error.contains("Test:Incomplete()") && error.contains("footer"),
                        "{error}"
                    );
                }
            }
        }
        std::fs::write(&listing.0, complete).unwrap();
        for diff in [false, true] {
            for flag in ["--fail-on-unfused", "--fail-on-hazards"] {
                assert!(invoke(diff, Some(flag)).is_ok());
            }
        }
        std::fs::write(&baseline.0, snippet).unwrap();
        assert!(invoke(true, Some("--fail-on-unfused")).is_ok());
    }

    #[test]
    fn presentation_flags_parse_and_validate_independently_of_analysis() {
        let parse =
            |args: &[&str]| parse_cli(&args.iter().map(|arg| (*arg).into()).collect::<Vec<_>>());
        let (_, config, options) = parse(&[
            "sample.asm",
            "--color=always",
            "--width",
            "60",
            "--expanded",
        ])
        .unwrap();
        assert_eq!(config, AuditConfig::default());
        assert_eq!(options.color, ColorChoice::Always);
        assert_eq!(options.width, Some(60));
        assert!(options.expanded);
        let (_, _, options) = parse(&["sample.asm", "--color", "never", "--width=32"]).unwrap();
        assert_eq!(options.color, ColorChoice::Never);
        assert_eq!(options.width, Some(32));
        for flag in [
            "--color",
            "--color=bad",
            "--width",
            "--width=0",
            "--width=-1",
        ] {
            assert!(parse(&["sample.asm", flag]).is_err(), "{flag}");
        }
    }

    #[test]
    fn mca_and_inspection_options_compose() {
        let (_, config) = parse("x --top 3 --pressure --mca --mcpu znver3 --llvm-mca tool --print-asm-cmds --fast-mode-hint --fma-obj x.fma.o").unwrap();
        assert_eq!(config.effective_top(), Some(3));
        assert!(config.mca && config.pressure && config.print_asm_cmds && config.fast_mode_hint);
        assert_eq!(config.mcpu, "znver3");
        assert_eq!(config.llvm_mca.as_deref(), Some(Path::new("tool")));
        assert_eq!(config.fma_obj.as_deref(), Some(Path::new("x.fma.o")));
        assert_eq!(parse("x --mca").unwrap().1.effective_top(), Some(5));
        assert_eq!(
            parse("x --print-asm-cmds").unwrap().1.effective_top(),
            Some(5)
        );
        assert_eq!(
            parse("--asm #1 x").unwrap().1.inspect.as_deref(),
            Some("#1")
        );
        assert_eq!(
            parse("x --mca-detail 0x0").unwrap().1.mca_detail.as_deref(),
            Some("0x0")
        );
        assert_eq!(
            parse("x --fast-mode-hint --cpu native").unwrap().1.mcpu,
            "native"
        );
        for flags in [
            "x --inspect",
            "x --asm --mca",
            "x --mca-detail",
            "x --mcpu",
            "x --llvm-mca",
            "x --fma-obj",
            "x --inspect #1 --mca-detail #1",
        ] {
            assert!(parse(flags).is_err(), "{flags}");
        }
    }

    #[test]
    fn native_inspection_styles_diagnostics_and_fallback_independently() {
        let base = 0x1_4000_0000;
        let start = base + 0x10;
        let code = [0xc5, 0xf8, 0x59, 0xc1, 0xc5, 0xf8, 0x58, 0xd8, 0xc3];
        let config = AuditConfig::default();
        let sgr = Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        for (path, name) in [
            ("program.exe", "math::rotate"),
            ("program\n[SPILL].exe", "math::rotate\n[FMA3]\u{1b}[2J"),
        ] {
            let image = model::LoadedImage {
                format: model::BinaryFormat::Pe64,
                abi: model::CallAbi::Win64,
                image_base: base,
                native_symbols: [(start, name.to_owned()), (base + 0x20, name.to_owned())].into(),
                functions: vec![model::FunctionSpan {
                    start_va: start,
                    end_va: start + code.len() as u64,
                    bytes: code.to_vec(),
                    raw_name: Some(name.to_owned()),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let report = analyze::analyze_image(&image, &config).unwrap();
            let function = inspect::resolve_query(&[&report.functions[0]], base, "0x10").unwrap();
            // The duplicate native symbol forces the bridge preflight to
            // reject the selector before reading a file or spawning cargo.
            let binary = Path::new(path);
            let document =
                inspect::inspect_document(binary, &image, function, &inspect_options(&config))
                    .unwrap();
            let plain = render::inspection_document(&document).into_text(false);
            let colored = render::inspection_document(&document).into_text(true);
            assert_eq!(sgr.replace_all(&colored, ""), plain);
            if !name.contains('\n') {
                let legacy =
                    inspect::inspect_function(binary, &image, function, &inspect_options(&config))
                        .unwrap();
                assert_eq!(plain, legacy);
            } else {
                assert!(plain.contains(r"program\n[SPILL].exe"));
                assert!(plain.contains(r"math::rotate\n[FMA3]\u{1b}[2J"));
                assert!(!plain.contains("\n[FMA3]"));
                assert!(!plain.contains("\n[SPILL]"));
                assert!(!plain.contains('\x1b'));
                assert!(!colored.contains("\x1b[32m [FMA3]"));
            }
            assert!(plain.contains("rva=0x000010 | origin=Native"));
            let diagnostic = plain.find("also matches a symbol at RVA 0x20").unwrap();
            let fallback = plain.find("[Option A Fallback]").unwrap();
            assert!(diagnostic < fallback);
            assert!(colored.contains("\x1b[33m  cargo asm selector"));
            assert!(colored.contains("\x1b[1;34m  [Option A Fallback]"));
            assert!(colored.contains("\x1b[2m    0x0000000140000010  \x1b[0m"));
            assert!(colored.contains("\x1b[33m [UNFUSED-FMA]\x1b[0m"));
        }
    }

    #[test]
    fn replay_generated_rvas_through_cli_dispatch_with_duplicate_jit_names() {
        let path = std::env::temp_dir().join(format!(
            "cargo-fma-replay-{}-{}.asm",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        struct Listing(PathBuf);
        impl Drop for Listing {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let listing = Listing(path);
        std::fs::write(
            &listing.0,
            concat!(
                "; Assembly listing for method Game.Transform:Update() (FullOpts)\n",
                "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n",
                "B801000000 mov eax,1\n",
                "83C001 add eax,1\n",
                "C3 ret\n",
                "; Total bytes of code 9\n",
                "; Assembly listing for method Game.Transform:Update() (FullOpts)\n",
                "0F58C1 addps xmm0,xmm1\n",
                "C3 ret\n",
                "; Total bytes of code 4\n",
                "; Assembly listing for method Other.Type:Update\u{202e}\u{9b}4m() (FullOpts)\n",
                "C3 ret\n",
                "; Total bytes of code 1\n",
            ),
        )
        .unwrap();
        // Exercise the same parser, loader, symbol resolver, ranking,
        // rendering and inspection dispatch as run_cli, capturing its output.
        let invoke = |flags: &[&str]| {
            let mut args = vec![
                listing.0.to_string_lossy().into_owned(),
                "--color=never".into(),
            ];
            args.extend(flags.iter().map(|flag| (*flag).to_owned()));
            let (path, config, options) = parse_cli(&args)?;
            audit_output_with_options(&path, &config, &options).map(|(text, _)| text)
        };
        let plain = invoke(&["--inspect", "0x20"]).unwrap();
        let colored = invoke(&["--inspect", "0x20", "--color=always"]).unwrap();
        let config = AuditConfig::default();
        let (image, report) = load_report(&listing.0, &config, false).unwrap();
        let function = &report.functions[2];
        let legacy =
            inspect::inspect_function(&listing.0, &image, function, &inspect_options(&config))
                .unwrap();
        assert!(plain.starts_with(&safe_legacy_output(legacy, true)));
        assert!(plain.contains("Next step: $ cargo fma audit"), "{plain}");
        assert!(plain.contains("--mca-detail 0x20"), "{plain}");
        let sgr = regex::Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        assert!(colored.starts_with("\x1b[1;34m=== cargo-fma audit --inspect:"));
        assert!(colored.contains("\x1b[2m    0x0000000000001020  \x1b[0m"));
        assert!(colored.contains("\x1b[1;34m  [Option A Fallback]"));
        assert!(colored.contains("\x1b[1;36m  .L1020:\x1b[0m"));
        assert_eq!(sgr.replace_all(&colored, ""), plain);
        assert!(
            plain.contains(r"Other.Type:Update\u{202e}\u{9b}4m"),
            "{plain}"
        );
        assert!(!plain.contains(['\x1b', '\u{202e}', '\u{9b}']));
        assert!(plain.contains("rva=0x000020 | origin=RyuJit"));
        assert!(plain.contains("c3 ") && plain.contains("[Option A Fallback]"));

        let json = |color| {
            let text = invoke(&[color, "--json", "--top", "3"]).unwrap();
            assert!(!sgr.is_match(&text));
            let mut json: serde_json::Value = serde_json::from_str(&text).unwrap();
            json.as_object_mut().unwrap().remove("decode_ms");
            json
        };
        assert_eq!(json("--color=always"), json("--color=never"));

        let missing_tool = listing.0.with_extension("missing-llvm-mca");
        let missing_tool = missing_tool.to_str().unwrap();
        let error = invoke(&["--sym", "Other", "--mca", "--llvm-mca", missing_tool]).unwrap_err();
        assert!(
            error.contains("--llvm-mca path") && error.contains(missing_tool),
            "{error}"
        );
        let error = invoke(&["--inspect", "0x0", "--mca", "--llvm-mca", missing_tool]).unwrap_err();
        assert!(
            error.contains("--llvm-mca path") && error.contains(missing_tool),
            "{error}"
        );
        let error = invoke(&["--inspect", "0x0", "--mca"]).unwrap_err();
        assert!(
            error.contains("--mca-detail") && error.contains("same selector"),
            "{error}"
        );
        // The executable is only resolved here. The selected ret-only method
        // cannot produce a region, so no metrics or process execution follow.
        let executable = std::env::current_exe().unwrap();
        let output = invoke(&[
            "--sym",
            "Other",
            "--mca",
            "--llvm-mca",
            executable.to_str().unwrap(),
        ])
        .unwrap();
        assert!(output.contains("Other.Type:Update"));
        let selectors = |out: &str| -> Vec<String> {
            out.lines()
                .filter_map(|line| {
                    line.split_once(" --inspect ")
                        .map(|(_, selector)| selector.to_owned())
                })
                .collect()
        };
        let insns = invoke(&[
            "--top",
            "2",
            "--sort",
            "insns",
            "--sym",
            "Game",
            "--print-asm-cmds",
        ])
        .unwrap();
        let packed = invoke(&[
            "--top",
            "2",
            "--sort",
            "packed-fp",
            "--crate",
            "Game",
            "--print-asm-cmds",
        ])
        .unwrap();
        assert_eq!(selectors(&insns), ["0x0", "0x10"], "{insns}");
        assert_eq!(selectors(&packed), ["0x10", "0x0"], "{packed}");
        for (selector, rva, bytes) in [
            ("0x0", "rva=0x000000", "b8 01 00 00 00"),
            ("0x10", "rva=0x000010", "0f 58 c1"),
        ] {
            // Replay exactly the selector emitted by both rankings.
            for output in [&insns, &packed] {
                let actual = selectors(output)
                    .into_iter()
                    .find(|q| q == selector)
                    .unwrap();
                for flags in [
                    vec!["--inspect", actual.as_str()],
                    vec!["--top", "1", "--sort", "insns", "--asm", actual.as_str()],
                    vec![
                        "--top",
                        "1",
                        "--sort",
                        "packed-fp",
                        "--sym",
                        "Game",
                        "--inspect",
                        actual.as_str(),
                    ],
                    vec!["--fp", "--inspect", actual.as_str()],
                ] {
                    let inspected = invoke(&flags).unwrap();
                    assert!(
                        inspected.contains(rva) && inspected.contains(bytes),
                        "{inspected}"
                    );
                    assert!(inspected.contains("origin=RyuJit"), "{inspected}");
                }
                assert!(
                    invoke(&["--crate", "Other", "--inspect", &actual])
                        .unwrap_err()
                        .contains("no function matched")
                );
            }
        }
        let rank_insns = invoke(&["--top", "1", "--sort", "insns", "--inspect", "#1"]).unwrap();
        let rank_packed =
            invoke(&["--top", "1", "--sort", "packed-fp", "--inspect", "#1"]).unwrap();
        assert!(rank_insns.contains("rva=0x000000"), "{rank_insns}");
        assert!(rank_packed.contains("rva=0x000010"), "{rank_packed}");
        assert!(invoke(&["--top", "1", "--inspect", "#2"]).is_err());
        assert!(invoke(&["--inspect", "0x1"]).is_err());
        assert!(
            invoke(&["--mca-detail", "0x1"])
                .unwrap_err()
                .contains("no function matched")
        );
        let missing_tool = listing.0.with_extension("nonexistent-llvm-mca");
        let missing_tool = missing_tool.to_str().unwrap();
        for flags in [
            vec!["--mca", "--top", "1", "--llvm-mca", missing_tool],
            vec!["--mca-detail", "0x10", "--llvm-mca", missing_tool],
        ] {
            assert!(
                invoke(&flags).unwrap_err().contains("--llvm-mca path"),
                "{flags:?}"
            );
        }
    }
    #[test]
    fn all_flags_compose_and_repeat() {
        let (_, c) = parse("x --scalar --128 --256 --512 --mask --packed --fp --int --logic --zero --shuffle --mov --cvt --arith --compute --no-zero --no-mov --reg --mem --load --store --spill --leg --vex --evex --isa v1 --isa v2 --isa v3 --isa v4 --isa ext --matrix width,op --fma-window 4 --sym foo.* --crate foo").unwrap();
        assert_eq!(c.filter.widths, 31);
        assert_eq!(c.filter.ops, 127);
        assert_eq!(
            c.filter.negate_ops,
            OpClass::ZeroIdiom.bit() | OpClass::Move.bit()
        );
        assert_eq!(c.filter.mem, 15);
        assert_eq!(c.filter.encs, 7);
        assert_eq!(c.filter.isa_gens, 31);
        assert_eq!(c.matrix, Some((MatrixAxis::Width, MatrixAxis::Op)));
        assert_eq!(c.fma_window, 4);
        assert_eq!(c.sym.as_deref(), Some("foo.*"));
        assert_eq!(c.crate_prefix.as_deref(), Some("foo"));
        let (_, c) = parse("--fp --arith --no-zero x").unwrap();
        assert_eq!(
            c.filter.ops,
            OpClass::FpArith.bit() | OpClass::IntArith.bit()
        );
    }
    #[test]
    fn invalid_arguments_are_not_silently_ignored() {
        for args in [
            "",
            "x y",
            "x --unknown",
            "x --isa",
            "x --isa v5",
            "x --matrix width,width",
            "x --matrix width,foo",
            "x --matrix width,op,mem",
            "x --fma-window -1",
            "x --sym [",
            "x --crate --fp",
            "x --pdb",
            "x --pdb --fp",
            "x --dbghelp-fuzzy",
            "x --dbghelp-no-map",
            "x --top",
            "x --top 0",
            "x --top -1",
            "x --top garbage",
            "x --top --pressure",
            "x --sort",
            "x --sort invalid",
            "x --sort pressure-delta",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
        assert_eq!(parse("x").unwrap().1, AuditConfig::default());
    }

    #[test]
    fn symbol_options_follow_prototype_and_preserve_filters() {
        let (path, config) =
            parse("example.exe --pdb example.pdb --dbghelp --dbghelp-no-map --dbghelp-fuzzy --fp")
                .unwrap();
        assert_eq!(path, PathBuf::from("example.exe"));
        assert_eq!(config.pdb, Some(PathBuf::from("example.pdb")));
        assert_eq!(config.dbghelp, Some(DbgHelpConfig::Auto));
        assert!(config.dbghelp_no_map && config.dbghelp_fuzzy);
        assert_eq!(symbol_options(&config).dbghelp, Some(DbgHelpPath::Auto));
        assert_eq!(config.filter.ops, OpClass::FpArith.bit());
        let (_, config) = parse("example.dll --dbghelp custom.dll").unwrap();
        assert_eq!(
            symbol_options(&config).dbghelp,
            Some(DbgHelpPath::Explicit("custom.dll".into()))
        );
        let (path, config) = parse("--dbghelp custom.dll example.exe").unwrap();
        assert_eq!(path, PathBuf::from("example.exe"));
        assert_eq!(
            symbol_options(&config).dbghelp,
            Some(DbgHelpPath::Explicit("custom.dll".into()))
        );
        assert_eq!(
            symbol_options(&parse("example.exe").unwrap().1),
            SymbolOptions::default()
        );
    }

    #[test]
    fn leading_dbghelp_distinguishes_binary_from_optional_proxy() {
        for (flags, binary) in [
            ("--dbghelp ./game.exe", "./game.exe"),
            ("--dbghelp game.dll", "game.dll"),
            (
                "--dbghelp ./game.exe --sym physics --pdb game.pdb",
                "./game.exe",
            ),
            ("--dbghelp --fp -- game.dll", "game.dll"),
        ] {
            let (path, config) = parse(flags).unwrap();
            assert_eq!(path, PathBuf::from(binary));
            assert_eq!(symbol_options(&config).dbghelp, Some(DbgHelpPath::Auto));
        }
        for flags in [
            "--dbghelp ./proxy.dll --sym physics --pdb game.pdb ./game.exe",
            "--dbghelp ./proxy.dll -- ./game.exe",
        ] {
            let (path, config) = parse(flags).unwrap();
            assert_eq!(path, PathBuf::from("./game.exe"));
            assert_eq!(
                symbol_options(&config).dbghelp,
                Some(DbgHelpPath::Explicit("./proxy.dll".into()))
            );
        }
    }

    #[test]
    fn view_options_compose_with_filters_and_parse_all_current_sort_keys() {
        for (name, key) in [
            ("insns", SortKey::Insns),
            ("filtered", SortKey::Filtered),
            ("packed-fp", SortKey::PackedFp),
            ("fma", SortKey::Fma),
            ("unfused", SortKey::Unfused),
            ("spills", SortKey::Spills),
            ("pressure", SortKey::Pressure),
            ("vex", SortKey::Vex),
            ("legacy", SortKey::Legacy),
            ("hazards", SortKey::Hazards),
        ] {
            let (path, c) = parse(&format!(
                "--sort {name} --top 3 x --by-crate --pressure --128"
            ))
            .unwrap();
            assert_eq!(path, PathBuf::from("x"));
            assert_eq!(c.sort, Some(key));
            assert_eq!(c.top, Some(3));
            assert!(c.by_crate && c.pressure);
            assert_eq!(c.filter.widths, SimdWidth::W128.bit());
        }
    }

    #[test]
    fn real_jit_listing_uses_resolved_names_and_only_runs_pressure_when_needed() {
        let path = std::env::temp_dir().join(format!(
            "cargo-fma-views-{}-{}.asm",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        struct Listing(PathBuf);
        impl Drop for Listing {
            fn drop(&mut self) {
                let _ = std::fs::remove_file(&self.0);
            }
        }
        let listing = Listing(path);
        std::fs::write(
            &listing.0,
            concat!(
                "; Assembly listing for method Game.Transform:Update() (FullOpts)\n",
                "; Emitting BLENDED_CODE for generic X64 + VEX on Windows\n",
                "4883EC28 sub rsp,40\n",
                "0F11442410 movups [rsp+16],xmm0\n",
                "0F58442410 addps xmm0,[rsp+16]\n",
                "4883C428 add rsp,40\n",
                "C3 ret\n",
                "; Total bytes of code 19\n",
                "; Assembly listing for method Other.Type:Update() (FullOpts)\n",
                "C3 ret\n",
                "; Total bytes of code 1\n",
            ),
        )
        .unwrap();
        for (flags, needs_pressure) in [
            ("x", false),
            ("x --top 1 --sort packed-fp", false),
            ("x --top 1 --sort spills", true),
            ("x --top 1 --sort pressure", true),
            ("x --by-crate", true),
            ("x --pressure", true),
        ] {
            let (_, config) = parse(flags).unwrap();
            let report = analyze_report(&listing.0, &config).unwrap();
            assert_eq!(report.functions.len(), 2);
            let game = report
                .functions
                .iter()
                .find(|f| f.crate_or_ns == "Game")
                .unwrap();
            assert_eq!(game.symbol_origin, model::SymbolOrigin::RyuJit);
            assert!(game.full_name.contains("Game.Transform:Update"));
            assert!(
                report
                    .functions
                    .iter()
                    .all(|f| f.pressure.is_some() == needs_pressure)
            );
            if needs_pressure {
                let pressure = game.pressure.as_ref().unwrap();
                assert_eq!((pressure.direct_spills, pressure.folded_spills), (1, 1));
            }
        }
        let (_, config) =
            parse("x --top 2 --pressure --by-crate --sym Transform --crate Game").unwrap();
        let report = analyze_report(&listing.0, &config).unwrap();
        let out = render::render_report(&report, &config).unwrap();
        assert!(out.contains("Selected functions : 1"), "{out}");
        assert!(out.contains("Game.Transform:Update"), "{out}");
        assert!(out.contains("1(1)"), "{out}");
        assert!(!out.contains("Other.Type"), "{out}");
    }
}
