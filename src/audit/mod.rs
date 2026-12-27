mod analyze;
mod interactive;
pub(crate) mod loader;
pub(crate) mod mca;
#[expect(
    dead_code,
    reason = "Later audit stages consume the remaining shared model"
)]
pub(crate) mod model;
pub(crate) mod presentation;
mod render;
mod symbols;

use analyze::inspect;
use interactive::{CommandOutcome, OwnedAction, OwnedDocument, Session};
use model::{
    AuditConfig, DbgHelpConfig, Encoding, IsaGen, MatrixAxis, MemMode, OpClass, SimdWidth, SortKey,
};
use presentation::{
    ActionTarget, ColorChoice, Document, FunctionTarget, Layout, Style, has_terminal_controls,
    safe_block, safe_inline, safe_legacy_output,
};
use regex::Regex;
use std::collections::BTreeMap;
use std::io::{IsTerminal, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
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

#[derive(Clone, Default)]
struct OutputOptions {
    baseline: Option<PathBuf>,
    vex_opportunities: bool,
    json: bool,
    color: ColorChoice,
    width: Option<usize>,
    expanded: bool,
    interactive: bool,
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
    let mut other_view = false;
    let mut args = args.iter().peekable();
    while let Some(arg) = args.next() {
        other_view |= arg.starts_with('-')
            && !matches!(
                arg.as_str(),
                "--vex-opportunities" | "--top" | "--json" | "--"
            );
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
            "--vex-opportunities" => {
                output.vex_opportunities = true;
                f
            }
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
            "--mca-all-loops" => {
                config.mca_all_loops = true;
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
            "--interactive" => {
                output.interactive = true;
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
            "--isa"
            | "--matrix"
            | "--fma-window"
            | "--sym"
            | "--crate"
            | "--top"
            | "--sort"
            | "--mca-detail"
            | "--mcpu"
            | "--cpu"
            | "--llvm-mca"
            | "--inspect"
            | "--asm"
            | "--fma-obj"
            | "--mca-loop"
            | "--mca-dispatch-width" => {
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
                    "--mca-loop" => {
                        config.mca_loop = Some(
                            value
                                .strip_prefix("0x")
                                .or_else(|| value.strip_prefix("0X"))
                                .and_then(|hex| u64::from_str_radix(hex, 16).ok())
                                .ok_or(
                                    "--mca-loop requires a hexadecimal loop-header RVA (0x...)",
                                )?,
                        );
                        f
                    }
                    "--mca-dispatch-width" => {
                        config.mca_dispatch_width = Some(
                            value
                                .parse::<u32>()
                                .ok()
                                .filter(|&width| width > 0)
                                .ok_or("--mca-dispatch-width requires a positive integer")?,
                        );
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
    if output.vex_opportunities && other_view {
        return Err("--vex-opportunities accepts one binary and only --top and --json".into());
    }
    if config.dbghelp.is_none() && (config.dbghelp_no_map || config.dbghelp_fuzzy) {
        return Err("--dbghelp-no-map and --dbghelp-fuzzy require --dbghelp".into());
    }
    if config.inspect.is_some() && config.mca_detail.is_some() {
        return Err("--inspect and --mca-detail select different output modes".into());
    }
    if config.mca_all_loops && config.mca_loop.is_some() {
        return Err("--mca-all-loops and --mca-loop are mutually exclusive".into());
    }
    if config.mca_all_loops && config.mca_detail.is_none() {
        return Err("--mca-all-loops requires --mca-detail <function>".into());
    }
    if config.mca_loop.is_some() && config.inspect.is_some() {
        return Err(
            "--mca-loop cannot be combined with --inspect; use --mca-detail <function>".into(),
        );
    }
    if config.mca_loop.is_some() && (config.diff || (!config.mca && config.mca_detail.is_none())) {
        return Err("--mca-loop requires --mca or --mca-detail on a single binary".into());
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
            || config.crate_prefix.is_some()
            || config.matrix.is_some()
            || config.by_crate
            || config.print_asm_cmds
            || config.fast_mode_hint
            || config.fma_obj.is_some()
            || config.pdb.is_some())
    {
        return Err("--diff supports --sym for function rows; instruction filters, matrix, crate rollups, assembly hints and explicit PDB paths are not supported in diff mode".into());
    }
    // JSON takes precedence over matrix and crate text views, as in the
    // prototype. Keep their validated options (by-crate requests pressure),
    // but do not append text tables to the structured report.
    if output.json && (config.print_asm_cmds || config.fast_mode_hint || config.fma_obj.is_some()) {
        return Err("--json exports structured metrics; text-only assembly views cannot be combined with it".into());
    }
    if output.json && !output.vex_opportunities && !config.diff && config.top.is_none() {
        config.top = Some(5);
    }
    if output.interactive && (output.json || output.has_thresholds()) {
        return Err("--interactive cannot be combined with --json or threshold gates".into());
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

// Completion follows the audit parser's actual option arity, including the
// optional --dbghelp path and the two required --diff paths.
const AUDIT_FLAGS: &[&str] = &[
    "--scalar",
    "--128",
    "--256",
    "--512",
    "--mask",
    "--packed",
    "--fp",
    "--int",
    "--logic",
    "--zero",
    "--shuffle",
    "--mov",
    "--cvt",
    "--arith",
    "--compute",
    "--no-zero",
    "--no-mov",
    "--reg",
    "--mem",
    "--load",
    "--store",
    "--spill",
    "--leg",
    "--vex",
    "--vex-opportunities",
    "--evex",
    "--isa",
    "--matrix",
    "--fma-window",
    "--sym",
    "--crate",
    "--top",
    "--sort",
    "--pressure",
    "--by-crate",
    "--pdb",
    "--dbghelp",
    "--dbghelp-no-map",
    "--dbghelp-fuzzy",
    "--mca",
    "--mca-detail",
    "--mca-all-loops",
    "--mca-loop",
    "--mca-dispatch-width",
    "--mcpu",
    "--cpu",
    "--llvm-mca",
    "--inspect",
    "--asm",
    "--fma-obj",
    "--print-asm-cmds",
    "--fast-mode-hint",
    "--diff",
    "--color",
    "--width",
    "--expanded",
    "--json",
    "--interactive",
    "--fail-on-unfused",
    "--fail-on-hazards",
    "--help",
    "-h",
    "--",
];
const SORT_VALUES: &[&str] = &[
    "insns",
    "filtered",
    "packed-fp",
    "fma",
    "unfused",
    "spills",
    "pressure",
    "vex",
    "legacy",
    "hazards",
    "fma-delta",
    "unfused-delta",
    "packed-fp-delta",
    "spill-delta",
    "insn-delta",
    "pressure-delta",
];
const MATRIX_VALUES: &[&str] = &["width", "op", "mem", "enc"];

fn value_arity(flag: &str) -> usize {
    match flag {
        "--diff" => 2,
        "--isa"
        | "--matrix"
        | "--fma-window"
        | "--sym"
        | "--crate"
        | "--top"
        | "--sort"
        | "--mca-detail"
        | "--mcpu"
        | "--cpu"
        | "--llvm-mca"
        | "--inspect"
        | "--asm"
        | "--fma-obj"
        | "--pdb"
        | "--color"
        | "--width"
        | "--fail-on-unfused"
        | "--fail-on-hazards"
        | "--mca-loop"
        | "--mca-dispatch-width" => 1,
        _ => 0,
    }
}

#[derive(Default)]
struct CompletionState<'a> {
    pending: Option<(&'a str, usize)>,
    optional_dbghelp: bool,
    ambiguous_dbghelp: bool,
    path: bool,
    diff: bool,
    end: bool,
}

fn completion_state(args: &[String]) -> CompletionState<'_> {
    let mut state = CompletionState::default();
    for arg in args {
        if let Some((flag, remaining)) = state.pending {
            state.pending = (remaining > 1).then_some((flag, remaining - 1));
            if flag == "--diff" && remaining == 1 {
                state.path = true;
            }
            continue;
        }
        if state.end {
            state.path = true;
            continue;
        }
        if state.optional_dbghelp {
            state.optional_dbghelp = false;
            if !arg.starts_with('-') {
                if !state.path {
                    state.path = true;
                    state.ambiguous_dbghelp = true;
                }
                continue;
            }
        }
        match arg.as_str() {
            "--" => state.end = true,
            "--dbghelp" => state.optional_dbghelp = true,
            "--diff" => {
                state.diff = true;
                state.path = false;
                state.ambiguous_dbghelp = false;
                state.pending = Some(("--diff", 2));
            }
            flag if value_arity(flag) != 0 => {
                state.pending = Some((flag, value_arity(flag)));
            }
            flag if !flag.starts_with('-') => {
                state.path = true;
                state.ambiguous_dbghelp = false;
            }
            _ => {}
        }
    }
    state
}

fn complete_paths(prefix: &str) -> Vec<String> {
    // Keep the spelling/separator the user typed. The returned values are raw
    // arguments, not shell-escaped text.
    let split = prefix
        .rfind(|ch| ch == '/' || (cfg!(windows) && ch == '\\'))
        .map_or_else(
            || {
                if cfg!(windows) && prefix.as_bytes().get(1) == Some(&b':') {
                    2
                } else {
                    0
                }
            },
            |index| index + 1,
        );
    let (parent, leaf) = prefix.split_at(split);
    let directory = if parent.is_empty() { "." } else { parent };
    let separator = if parent.ends_with('/') {
        '/'
    } else {
        std::path::MAIN_SEPARATOR
    };
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Vec::new();
    };
    let mut values = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let matches = if cfg!(windows) {
            name.to_lowercase().starts_with(&leaf.to_lowercase())
        } else {
            name.starts_with(leaf)
        };
        if matches && !has_terminal_controls(name) {
            let mut value = format!("{parent}{name}");
            if entry.path().is_dir() {
                value.push(separator);
            }
            values.push(value);
        }
    }
    values.sort();
    values
}

fn prefixed(values: &[&str], prefix: &str) -> Vec<String> {
    values
        .iter()
        .filter(|value| value.starts_with(prefix))
        .map(|value| (*value).to_owned())
        .collect()
}

fn complete_value(flag: &str, prefix: &str, diff: bool) -> Vec<String> {
    match flag {
        "--sort" => SORT_VALUES
            .iter()
            .filter(|value| {
                value.starts_with(prefix)
                    && sort_key(value).is_ok_and(|key| is_delta_sort(key) == diff)
            })
            .map(|value| (*value).to_owned())
            .collect(),
        "--matrix" => MATRIX_VALUES
            .iter()
            .flat_map(|a| {
                MATRIX_VALUES
                    .iter()
                    .filter(move |b| a != *b)
                    .map(move |b| format!("{a},{b}"))
            })
            .filter(|value| value.starts_with(prefix))
            .collect(),
        "--isa" => prefixed(&["v1", "v2", "v3", "v4", "ext"], prefix),
        "--color" => prefixed(&["auto", "always", "never"], prefix),
        "--mcpu" | "--cpu" => prefixed(
            &["znver2", "znver3", "znver4", "skylake", "haswell", "native"],
            prefix,
        ),
        "--top" => prefixed(&["1", "5", "10", "20", "50"], prefix),
        "--mca-dispatch-width" => prefixed(&["2", "4", "6", "8"], prefix),
        "--width" => prefixed(&["40", "80", "100", "120"], prefix),
        "--fma-window" => prefixed(&["0", "1", "4", "8", "16"], prefix),
        "--fail-on-unfused" | "--fail-on-hazards" => prefixed(&["0", "1", "5", "10"], prefix),
        "--inspect" | "--asm" | "--mca-detail" => prefixed(&["#1", "#2", "0x0"], prefix),
        "--mca-loop" => prefixed(&["0x"], prefix),
        "--diff" | "--pdb" | "--dbghelp" | "--fma-obj" | "--llvm-mca" => complete_paths(prefix),
        _ => Vec::new(),
    }
}

/// Return raw argument candidates for the current (last) token, including an
/// empty prefix. Shell-specific quoting is handled by the completion caller.
/// The first argument is the subcommand, e.g. ["audit", "--sort", "un"].
pub fn complete_cli(args: &[String]) -> Vec<String> {
    let Some((prefix, prior)) = args.split_last() else {
        return vec!["audit".into()];
    };
    if prior.is_empty() {
        return prefixed(&["audit"], prefix);
    }
    if prior[0] != "audit" {
        return Vec::new();
    }
    let state = completion_state(&prior[1..]);
    if let Some((flag, _)) = state.pending {
        return complete_value(flag, prefix, state.diff);
    }
    if state.end {
        return if state.path && !state.ambiguous_dbghelp {
            Vec::new()
        } else {
            complete_paths(prefix)
        };
    }
    if let Some((flag @ ("--color" | "--width"), value)) = prefix.split_once('=') {
        return complete_value(flag, value, state.diff)
            .into_iter()
            .map(|value| format!("{flag}={value}"))
            .collect();
    }
    let mut values = if prefix.is_empty() || prefix.starts_with('-') {
        prefixed(AUDIT_FLAGS, prefix)
    } else {
        Vec::new()
    };
    if !prefix.starts_with('-')
        && (!state.path || state.optional_dbghelp || state.ambiguous_dbghelp)
    {
        values.extend(complete_paths(prefix));
    }
    values.sort();
    values.dedup();
    values
}

// Prompt parsing is deliberately not shell evaluation. Backslashes are
// ordinary path/regex characters. Quoted tokens allow spaces and doubled
// quotes; #rank is never treated as a comment. No expansion or subprocesses.
fn split_prompt(line: &str, partial: bool) -> Result<Vec<String>, String> {
    let mut args = Vec::new();
    let mut word = String::new();
    let mut started = false;
    let mut quote = None;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if let Some(delimiter) = quote {
            if ch == delimiter {
                if chars.peek() == Some(&delimiter) {
                    chars.next();
                    word.push(ch);
                } else {
                    quote = None;
                }
            } else if cfg!(windows)
                && delimiter == '\''
                && matches!(ch, '‘' | '’' | '‚' | '‛')
                && chars.peek() == Some(&ch)
            {
                chars.next();
                word.push(ch);
            } else {
                word.push(ch);
            }
        } else if ch.is_whitespace() {
            if started {
                args.push(std::mem::take(&mut word));
                started = false;
            }
        } else if !cfg!(windows) && ch == '\\' && chars.peek() == Some(&'\'') {
            chars.next();
            word.push('\'');
            started = true;
        } else if matches!(ch, '\'' | '"') {
            quote = Some(ch);
            started = true;
        } else {
            word.push(ch);
            started = true;
        }
    }
    if quote.is_some() && !partial {
        return Err("unclosed quoted argument".into());
    }
    if started || partial {
        args.push(word);
    }
    Ok(args)
}

fn strip_cargo_prefix(args: &[String]) -> &[String] {
    match args {
        [cargo, fma, rest @ ..] if cargo == "cargo" && fma == "fma" => rest,
        [fma, rest @ ..] if matches!(fma.as_str(), "fma" | "cargo-fma") => rest,
        _ => args,
    }
}

// Only recognize known option names in option positions. Values (including
// regexes that happen to be option names), and paths after --, stay literal.
fn bare_audit_flag(name: &str) -> Option<&'static str> {
    if name == "name" {
        return Some("--sym");
    }
    AUDIT_FLAGS.iter().copied().find(|flag| {
        flag.strip_prefix("--")
            .is_some_and(|bare| !bare.is_empty() && bare == name)
    })
}

fn prompt_audit_args(args: &[String]) -> Vec<String> {
    let mut result = Vec::with_capacity(args.len());
    let mut remaining: usize = 0;
    let mut optional_dbghelp = false;
    let mut end = false;
    for arg in args {
        if remaining != 0 || end {
            remaining = remaining.saturating_sub(1);
            result.push(arg.clone());
            continue;
        }
        let canonical = if let Some(flag) = bare_audit_flag(arg) {
            flag.to_owned()
        } else if let Some((name @ ("color" | "width"), value)) = arg.split_once('=') {
            format!("--{name}={value}")
        } else {
            arg.clone()
        };
        if optional_dbghelp && !canonical.starts_with('-') {
            optional_dbghelp = false;
            result.push(arg.clone());
            continue;
        }
        optional_dbghelp = canonical == "--dbghelp";
        end = canonical == "--";
        remaining = value_arity(&canonical);
        result.push(canonical);
    }
    result
}

fn prompt_quote(value: &str) -> String {
    if value.is_empty()
        || value
            .chars()
            .any(|ch| ch.is_whitespace() || matches!(ch, '\'' | '"'))
    {
        let mut quoted = String::from("'");
        for ch in value.chars() {
            if ch == '\'' || (cfg!(windows) && matches!(ch, '‘' | '’' | '‚' | '‛')) {
                quoted.push(ch);
            }
            quoted.push(ch);
        }
        quoted.push('\'');
        quoted
    } else {
        value.to_owned()
    }
}

fn complete_prompt_audit(
    prior: &[String],
    prefix: &str,
    diff: bool,
    bare: bool,
    direct: bool,
) -> Vec<String> {
    let normalized;
    let prior = if bare {
        normalized = prompt_audit_args(prior);
        &normalized
    } else {
        prior
    };
    let state = completion_state(prior);
    let diff =
        state.diff || (diff && !state.end && (!state.path || (direct && state.ambiguous_dbghelp)));
    if let Some((flag, _)) = state.pending {
        return complete_value(flag, prefix, diff);
    }
    if state.end {
        return if state.path && !state.ambiguous_dbghelp {
            Vec::new()
        } else {
            complete_paths(prefix)
        };
    }
    if let Some((name, value)) = prefix.split_once('=') {
        let flag = if bare {
            bare_audit_flag(name).unwrap_or(name)
        } else {
            name
        };
        if matches!(flag, "--color" | "--width") {
            return complete_value(flag, value, diff)
                .into_iter()
                .map(|value| format!("{name}={value}"))
                .collect();
        }
    }
    let mut values = if bare && !prefix.starts_with('-') {
        AUDIT_FLAGS
            .iter()
            .filter_map(|flag| flag.strip_prefix("--"))
            .filter(|flag| !flag.is_empty() && flag.starts_with(prefix))
            .map(str::to_owned)
            .chain(prefixed(&["name"], prefix))
            .collect()
    } else if prefix.is_empty() || prefix.starts_with('-') {
        prefixed(AUDIT_FLAGS, prefix)
    } else {
        Vec::new()
    };
    if !prefix.starts_with('-')
        && (!direct || !prior.is_empty())
        && (!state.path || state.optional_dbghelp || state.ambiguous_dbghelp)
    {
        values.extend(complete_paths(prefix).into_iter().map(|path| {
            if bare
                && (bare_audit_flag(&path).is_some()
                    || path.starts_with("color=")
                    || path.starts_with("width="))
            {
                format!("./{path}")
            } else {
                path
            }
        }));
    }
    values.sort();
    values.dedup();
    values
}

fn complete_prompt(line: &str, diff: bool) -> Vec<String> {
    let Ok(args) = split_prompt(line, true) else {
        return Vec::new();
    };
    let stripped = strip_cargo_prefix(&args);
    let Some((prefix, prior)) = stripped.split_last() else {
        return Vec::new();
    };
    // Pasted replay commands retain the exact one-shot CLI grammar.
    let bare = stripped.len() == args.len();
    let values = match prior {
        [] if bare => {
            let mut values = complete_prompt_audit(prior, prefix, diff, true, true);
            if !prefix.contains('=') {
                values.extend(prefixed(
                    &["audit", "preset", "ls", "back", "help", "quit"],
                    prefix,
                ));
                values.sort();
                values.dedup();
            }
            values
        }
        [] => prefixed(&["audit"], prefix),
        [cmd] if cmd == "preset" => prefixed(&["pressure", "matrix", "mca", "diff"], prefix),
        [cmd, kind, rest @ ..] if cmd == "preset" && kind == "diff" && rest.len() < 2 => {
            complete_paths(prefix)
        }
        [cmd] if cmd == "ls" => complete_paths(prefix),
        [cmd] if matches!(cmd.as_str(), "inspect" | "asm" | "mca-detail") => {
            complete_value("--inspect", prefix, false)
        }
        [cmd, rest @ ..] if cmd == "audit" => {
            complete_prompt_audit(rest, prefix, diff, bare, false)
        }
        _ if prior.first().is_some_and(|arg| {
            arg.starts_with('-')
                || (bare && prompt_audit_args(std::slice::from_ref(arg))[0].starts_with('-'))
        }) =>
        {
            complete_prompt_audit(prior, prefix, diff, bare, true)
        }
        _ => Vec::new(),
    };
    values
        .into_iter()
        .map(|value| {
            args[..args.len() - 1]
                .iter()
                .map(|arg| prompt_quote(arg))
                .chain(std::iter::once(prompt_quote(&value)))
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let (path, config, output) = parse_cli(args)?;
    if output.interactive {
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
            return Err("--interactive requires terminal input and output".into());
        }
        let mut session = AuditSession::new(&path, config, output)?;
        interactive::run(&mut session)?;
        return combine_mca_gate(Ok(()), session.failed_regions);
    }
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
    let report = analyze_loaded_image(path, &image, config)?;
    Ok((image, report))
}

fn analyze_loaded_image(
    path: &Path,
    image: &model::LoadedImage,
    config: &AuditConfig,
) -> Result<model::AuditReport, String> {
    // The CFG pass is opt-in. Ranking by spills/pressure and rolling up spills
    // need it even when the user has not requested the pressure columns.
    let mut report = if !config.pressure && config.needs_pressure_analysis() {
        let analysis_config = AuditConfig {
            pressure: true,
            ..config.clone()
        };
        analyze::analyze_image(image, &analysis_config)?
    } else {
        analyze::analyze_image(image, config)?
    };
    self::symbols::resolve_symbols(path, image, &mut report, &symbol_options(config))?;
    report.binary = path.to_path_buf();
    Ok(report)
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
    let addresses: Vec<_> = if let Some(rva) = config.mca_loop {
        let va = image
            .image_base
            .checked_add(rva)
            .ok_or("loop RVA overflows image address")?;
        vec![ranked.into_iter().take(limit).find(|f| f.start_va <= va && va < f.end_va)
            .ok_or_else(|| format!("loop RVA {rva:#x} is outside the displayed functions; select the containing function with --sym or --top"))?.start_va]
    } else {
        ranked.into_iter().take(limit).map(|f| f.start_va).collect()
    };
    populate_mca_addresses(image, report, config, &addresses)
}

fn populate_mca_addresses(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    config: &AuditConfig,
    selected: &[u64],
) -> Result<McaFailures, String> {
    let tool = mca::discover_llvm_mca(config.llvm_mca.as_deref())?;
    populate_mca_with_selection(image, report, selected, config.mca_loop, |regions| {
        mca::run_summary(&tool, &config.mcpu, config.mca_dispatch_width, regions)
    })
}

#[cfg(test)]
fn populate_mca_with(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    selected: &[u64],
    run: impl FnOnce(&[mca::McaRegion]) -> Result<Vec<Result<model::McaMetrics, String>>, String>,
) -> Result<McaFailures, String> {
    populate_mca_with_selection(image, report, selected, None, run)
}

fn select_mca_region(
    span: &model::FunctionSpan,
    image_base: u64,
    loop_rva: Option<u64>,
) -> Result<mca::McaRegion, String> {
    let Some(rva) = loop_rva else {
        return mca::select_region(span);
    };
    let va = image_base
        .checked_add(rva)
        .ok_or("loop RVA overflows image address")?;
    mca::select_regions(span)?.into_iter().find(|region| region.is_loop && region.start_va == va)
        .ok_or_else(|| format!("no modelable natural loop at header RVA {rva:#x} in selected function; use --inspect to list loops"))
}

fn populate_mca_with_selection(
    image: &model::LoadedImage,
    report: &mut model::AuditReport,
    selected: &[u64],
    loop_rva: Option<u64>,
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
        match select_mca_region(span, image.image_base, loop_rva) {
            Ok(region) => {
                addresses.push(function.start_va);
                regions.push(region);
            }
            Err(error) => {
                if loop_rva.is_some() {
                    return Err(error);
                }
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
    for ((address, region), metrics) in addresses.into_iter().zip(regions).zip(metrics) {
        let function = report
            .functions
            .iter_mut()
            .find(|f| f.start_va == address)
            .ok_or_else(|| format!("modeled function disappeared at {address:#x}"))?;
        match metrics {
            Ok(mut metrics) => {
                metrics.region_rva = Some(
                    region
                        .start_va
                        .checked_sub(image.image_base)
                        .ok_or("modeled region VA precedes image base")?,
                );
                metrics.region_is_loop = Some(region.is_loop);
                function.mca = Some(metrics);
            }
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
    let span = function_span(image, function)?;
    let loops = mca::loop_inventory(span)?;
    if !loops.is_empty() {
        output.span(
            Style::Heading,
            None,
            format_args!("\nDetected natural loops (header RVA, decoded instructions):\n"),
        );
        for info in loops {
            let rva = info
                .start_va
                .checked_sub(image.image_base)
                .ok_or("loop VA precedes image base")?;
            output.span(
                Style::Label,
                None,
                format_args!("  {rva:#x}  {} instructions", info.instruction_count),
            );
            if info.modelable {
                output.span(Style::Muted, None, format_args!("  --mca-loop {rva:#x}\n"));
            } else {
                output.span(
                    Style::Warning,
                    None,
                    format_args!("  unavailable for MCA\n"),
                );
            }
        }
    } else {
        output.span(
            Style::Muted,
            None,
            format_args!(
                "\nNo natural loops detected; MCA may model a bounded straight-line region.\n"
            ),
        );
    }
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
) -> Result<(Document<'a>, usize), String> {
    let span = function_span(image, function)?;
    let regions = if config.mca_all_loops {
        let inventory = mca::loop_inventory(span)?;
        if !inventory.iter().any(|info| info.modelable) {
            let headers = inventory
                .iter()
                .map(|info| {
                    info.start_va
                        .checked_sub(image.image_base)
                        .map(|rva| {
                            format!("{rva:#x} ({} decoded instructions)", info.instruction_count)
                        })
                        .ok_or("loop VA precedes image base")
                })
                .collect::<Result<Vec<_>, _>>()?;
            return Err(if headers.is_empty() {
                "selected function has no modelable natural loops".into()
            } else {
                format!(
                    "selected function has no modelable natural loops; unavailable header RVAs: {}",
                    headers.join(", ")
                )
            });
        }
        mca::select_regions(span)?
            .into_iter()
            .filter(|r| r.is_loop)
            .collect()
    } else {
        vec![select_mca_region(span, image.image_base, config.mca_loop)?]
    };
    let tool = mca::discover_llvm_mca(config.llvm_mca.as_deref())?;
    let summary = mca::run_summary(&tool, &config.mcpu, config.mca_dispatch_width, &regions)?;
    if summary.len() != regions.len() {
        return Err("llvm-mca detail summary region count mismatch".into());
    }
    let mut output = Document::default();
    let mut failures = 0;
    for (region, metrics) in regions.iter().zip(summary) {
        let result = metrics.and_then(|metrics| {
            let detail = mca::run_detail(&tool, &config.mcpu, config.mca_dispatch_width, region)?;
            render_mca_detail(
                path,
                image.image_base,
                function,
                config,
                layout,
                (region, &metrics, &detail),
            )
        });
        match result {
            Ok(document) => output.append(document),
            Err(error) if config.mca_all_loops => {
                failures += 1;
                let rva = region
                    .start_va
                    .checked_sub(image.image_base)
                    .ok_or("loop VA precedes image base")?;
                output.wrapped_line(
                    Style::Warning,
                    layout.width,
                    2,
                    &format!(
                        "  llvm-mca loop at RVA {rva:#x}: ERR: {}",
                        safe_inline(&error)
                    ),
                );
            }
            Err(error) => return Err(error),
        }
    }
    if config.mca_all_loops {
        for info in mca::loop_inventory(span)?
            .into_iter()
            .filter(|info| !info.modelable)
        {
            let rva = info
                .start_va
                .checked_sub(image.image_base)
                .ok_or("loop VA precedes image base")?;
            output.wrapped_line(
                Style::Muted,
                layout.width,
                2,
                &format!(
                    "  Loop at RVA {rva:#x}: unavailable for MCA ({} decoded instructions)",
                    info.instruction_count
                ),
            );
        }
    }
    Ok((output, failures))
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
    let dispatch = config
        .mca_dispatch_width
        .map_or_else(String::new, |width| format!(" -dispatch={width}"));
    output.wrapped_line(
        Style::Heading,
        layout.width,
        2,
        &format!(
            "=== llvm-mca -mcpu={}{dispatch} -bottleneck-analysis -timeline ===",
            safe_inline(&config.mcpu),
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
            "  IPC: {:.2} | Block RThroughput: {:.1} | Total uOps: {} | Dispatch width: {}",
            metrics.ipc,
            metrics.block_rthroughput,
            metrics.total_uops,
            metrics
                .dispatch_width
                .map_or_else(|| "N/A".into(), |w| w.to_string())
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
    output.wrapped_line(Style::Muted, layout.width, 2, "  Static scheduling model; dispatch width and modeled resource capacities may differ from measured hardware. Multi-block loops are linearized, without branch probabilities.");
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
    if options.vex_opportunities {
        let image =
            loader::load_image(path, false).map_err(|error| safe_legacy_output(error, false))?;
        return analyze::vex::output(&image, config.top, options.json).map(|s| (s, Ok(())));
    }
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
        let (output, failures) =
            mca_detail_document(path, &image, function, config, options.layout())?;
        return Ok((options.text(output), combine_mca_gate(Ok(()), failures)));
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
    diff.filter_symbols(config.sym.as_deref())?;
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
        diff.filter_symbols(config.sym.as_deref())?;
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

// The interactive session owns the audited bytes and report. View changes can
// reuse them; navigation never substitutes a displayed name or rank for an RVA.
struct LoadedAudit {
    image: Arc<model::LoadedImage>,
    report: model::AuditReport,
    failures: McaFailures,
}

impl LoadedAudit {
    fn prepare(
        path: &Path,
        config: &AuditConfig,
        previous: Option<(&Self, &AuditConfig)>,
    ) -> Result<Self, String> {
        let (image, mut report) = if let Some((old, old_config)) =
            previous.filter(|(old, _)| old.report.binary == path)
        {
            let image = Arc::clone(&old.image);
            let report = if old_config.fma_window == config.fma_window
                && old_config.diff == config.diff
                && old_config.needs_pressure_analysis() == config.needs_pressure_analysis()
                && symbol_options(old_config) == symbol_options(config)
            {
                old.report.clone()
            } else {
                analyze_loaded_image(path, &image, config)?
            };
            (image, report)
        } else {
            let (image, report) = load_report(path, config, false)?;
            (Arc::new(image), report)
        };
        // A newly requested view/CPU must not advertise old MCA results.
        for function in &mut report.functions {
            function.mca = None;
        }
        Ok(Self {
            image,
            report,
            failures: McaFailures::new(),
        })
    }

    fn function(&self, rva: u64) -> Result<&model::FunctionReport, String> {
        let va = self
            .report
            .image_base
            .checked_add(rva)
            .ok_or("function RVA overflows image address")?;
        let mut matches = self.report.functions.iter().filter(|f| f.start_va == va);
        let function = matches
            .next()
            .ok_or_else(|| format!("no audited function starts at RVA {rva:#x}"))?;
        if matches.next().is_some() {
            return Err(format!("ambiguous audited function at RVA {rva:#x}"));
        }
        function_span(&self.image, function)?;
        Ok(function)
    }
}

struct AuditSession {
    candidate: LoadedAudit,
    baseline: Option<LoadedAudit>,
    diff: Option<model::diff::DiffReport>,
    config: AuditConfig,
    options: OutputOptions,
    cols: usize,
    pages: Vec<(OwnedAction, OwnedDocument)>,
    current: Option<usize>,
    back: Vec<Option<usize>>,
    failed_regions: usize,
}

impl AuditSession {
    fn new(path: &Path, config: AuditConfig, options: OutputOptions) -> Result<Self, String> {
        Self::prepare(path, config, options, None)
    }

    fn prepare(
        path: &Path,
        mut config: AuditConfig,
        options: OutputOptions,
        previous: Option<&Self>,
    ) -> Result<Self, String> {
        if options.json || options.has_thresholds() {
            return Err("interactive mode cannot use JSON or threshold gates".into());
        }
        let old_image = |path: &Path| {
            previous.and_then(|old| {
                std::iter::once(&old.candidate)
                    .chain(old.baseline.iter())
                    .find(|side| side.report.binary == path)
                    .map(|side| (side, &old.config))
            })
        };
        // An interactive report needs a visible function list even when the
        // ordinary audit would have displayed only a summary.
        if !config.diff && config.effective_top().is_none() {
            config.top = Some(5);
        }
        let mut candidate = LoadedAudit::prepare(path, &config, old_image(path))?;
        let mut baseline = options
            .baseline
            .as_deref()
            .map(|path| LoadedAudit::prepare(path, &config, old_image(path)))
            .transpose()?;
        let mut diff = None;
        if let Some(base) = &mut baseline {
            let mut comparison = model::diff::DiffReport::compare(&base.report, &candidate.report);
            comparison.filter_symbols(config.sym.as_deref())?;
            comparison.sort(config.diff_sort())?;
            if config.mca {
                let pairs = comparison
                    .pairs
                    .iter()
                    .take(config.effective_top().unwrap_or(5));
                let old: Vec<_> = pairs.clone().map(|p| p.baseline.start_va).collect();
                let new: Vec<_> = pairs.map(|p| p.candidate.start_va).collect();
                base.failures =
                    populate_mca_addresses(&base.image, &mut base.report, &config, &old)?;
                candidate.failures =
                    populate_mca_addresses(&candidate.image, &mut candidate.report, &config, &new)?;
                comparison = model::diff::DiffReport::compare(&base.report, &candidate.report);
                comparison.filter_symbols(config.sym.as_deref())?;
                comparison.sort(config.diff_sort())?;
            }
            diff = Some(comparison);
        } else if config.mca {
            candidate.failures = populate_mca(&candidate.image, &mut candidate.report, &config)?;
        }
        let failed_regions =
            candidate.failures.len() + baseline.as_ref().map_or(0, |base| base.failures.len());
        let inspect = config.inspect.take();
        let detail = config.mca_detail.take();
        let cols = previous.map_or_else(|| options.layout().width, |old| old.cols);
        let mut session = Self {
            candidate,
            baseline,
            diff,
            config,
            options,
            cols,
            pages: Vec::new(),
            current: None,
            back: Vec::new(),
            failed_regions,
        };
        if let Some(query) = inspect {
            session.navigate_query(&query, false, false)?;
        } else if let Some(query) = detail {
            session.navigate_query(&query, true, true)?;
        }
        Ok(session)
    }

    fn layout(&self) -> Layout {
        Layout::from_widths(
            self.options.width,
            Some(self.cols),
            None,
            self.options.expanded,
        )
    }

    fn target(
        &self,
        action: &OwnedAction,
    ) -> Result<(&LoadedAudit, &model::FunctionReport), String> {
        let (binary, rva) = match action {
            OwnedAction::Inspect { binary, rva } | OwnedAction::McaDetail { binary, rva, .. } => {
                (binary, *rva)
            }
        };
        let side = std::iter::once(&self.candidate)
            .chain(self.baseline.iter())
            .find(|side| &side.report.binary == binary)
            .ok_or("action belongs to a different audited binary")?;
        Ok((side, side.function(rva)?))
    }

    fn navigate_query(&mut self, query: &str, mca: bool, strict_loop: bool) -> Result<(), String> {
        if self.diff.is_some() && query.starts_with('#') {
            return Err("diff rows have no ranks; select a candidate symbol or exact RVA".into());
        }
        let mut ranked = if let Some(diff) = &self.diff {
            let eligible: std::collections::BTreeSet<_> = diff
                .pairs
                .iter()
                .map(|pair| pair.candidate.start_va)
                .chain(diff.unmatched_candidate.iter().map(|f| f.start_va))
                .collect();
            self.candidate
                .report
                .functions
                .iter()
                .filter(|f| eligible.contains(&f.start_va))
                .collect()
        } else {
            render::ranked_functions(&self.candidate.report, &self.config)?
        };
        if query.starts_with('#')
            && let Some(limit) = self.config.effective_top()
        {
            ranked.truncate(limit);
        }
        let function = inspect::resolve_query(&ranked, self.candidate.report.image_base, query)?;
        if mca && strict_loop && self.config.mca_loop.is_some() {
            select_mca_region(
                function_span(&self.candidate.image, function)?,
                self.candidate.report.image_base,
                self.config.mca_loop,
            )?;
        }
        let rva = function
            .start_va
            .checked_sub(self.candidate.report.image_base)
            .ok_or("function VA precedes image base")?;
        let binary = self.candidate.report.binary.clone();
        let action = if mca {
            OwnedAction::McaDetail {
                binary,
                rva,
                mcpu: self.config.mcpu.clone(),
            }
        } else {
            OwnedAction::Inspect { binary, rva }
        };
        self.activate(&action)
    }

    fn action_config(&self, action: &OwnedAction) -> Result<AuditConfig, String> {
        let mut config = self.config.clone();
        // These are detail views of one side, not a second diff invocation.
        config.diff = false;
        config.inspect = None;
        config.mca_detail = None;
        // A report modeled with --mca still has an ordinary disassembly
        // action. The explicit MCA action runs the distinct detail mode.
        config.mca = false;
        let (side, function) = self.target(action)?;
        config.mca_loop = config.mca_loop.filter(|&rva| {
            side.report
                .image_base
                .checked_add(rva)
                .is_some_and(|va| function.start_va <= va && va < function.end_va)
        });
        if !config.mca_all_loops && config.mca_loop.is_none() {
            config.mca_loop = function
                .mca
                .as_ref()
                .filter(|metrics| {
                    metrics.mcpu == config.mcpu
                        && metrics.region_is_loop == Some(true)
                        && config
                            .mca_dispatch_width
                            .is_none_or(|width| metrics.dispatch_width == Some(width))
                })
                .and_then(|metrics| metrics.region_rva);
        }
        if let OwnedAction::McaDetail { mcpu, .. } = action
            && mcpu != &config.mcpu
        {
            return Err("action uses a different CPU model than the active audit".into());
        }
        Ok(config)
    }

    fn implicit_args(&self, args: &[String], single: bool) -> Vec<String> {
        let mut result = Vec::new();
        let path_arg = |path: &Path| {
            if path.as_os_str().as_encoded_bytes().starts_with(b"-") {
                Path::new(".").join(path).to_string_lossy().into_owned()
            } else {
                path.to_string_lossy().into_owned()
            }
        };
        if !single && let Some(base) = &self.baseline {
            result.extend(["--diff".into(), path_arg(&base.report.binary)]);
        }
        result.push(path_arg(&self.candidate.report.binary));
        // View-only changes retain the symbol source and analysis settings
        // unless explicitly overridden. An explicit new audit path resets
        // configuration as normal, so this never opts another image into a DLL.
        let has = |flag: &str| args.iter().any(|arg| arg == flag);
        if !has("--pdb")
            && let Some(path) = &self.config.pdb
        {
            result.extend(["--pdb".into(), path_arg(path)]);
        }
        if !has("--dbghelp")
            && let Some(provider) = &self.config.dbghelp
        {
            result.push("--dbghelp".into());
            if let DbgHelpConfig::Explicit(path) = provider {
                result.push(path_arg(path));
            }
            if self.config.dbghelp_no_map && !has("--dbghelp-no-map") {
                result.push("--dbghelp-no-map".into());
            }
            if self.config.dbghelp_fuzzy && !has("--dbghelp-fuzzy") {
                result.push("--dbghelp-fuzzy".into());
            }
        }
        if !has("--fma-obj")
            && let Some(path) = &self.config.fma_obj
        {
            result.extend(["--fma-obj".into(), path_arg(path)]);
        }
        if !has("--llvm-mca")
            && let Some(path) = &self.config.llvm_mca
        {
            result.extend(["--llvm-mca".into(), path_arg(path)]);
        }
        if !has("--mcpu") && !has("--cpu") {
            result.extend(["--mcpu".into(), self.config.mcpu.clone()]);
        }
        if !has("--mca-dispatch-width")
            && let Some(width) = self.config.mca_dispatch_width
        {
            result.extend(["--mca-dispatch-width".into(), width.to_string()]);
        }
        if !has("--fma-window") {
            result.extend(["--fma-window".into(), self.config.fma_window.to_string()]);
        }
        result.extend_from_slice(args);
        result
    }

    fn replace_audit(
        &mut self,
        args: &[String],
        single: bool,
        prefer_current: bool,
    ) -> Result<(), String> {
        let state = completion_state(args);
        let implicit = (!state.path && !state.diff && !state.end)
            || (prefer_current && state.ambiguous_dbghelp && !state.end)
            || single;
        let (path, config, mut options) = if implicit {
            parse_cli(&self.implicit_args(args, single))?
        } else {
            parse_cli(args)?
        };
        if options.vex_opportunities {
            return Err("run --vex-opportunities as a one-shot audit".into());
        }
        options.interactive = true;
        if !args
            .iter()
            .any(|arg| arg == "--color" || arg.starts_with("--color="))
        {
            options.color = self.options.color;
        }
        if !args
            .iter()
            .any(|arg| arg == "--width" || arg.starts_with("--width="))
        {
            options.width = self.options.width;
        }
        let mut next = Self::prepare(&path, config, options, Some(self))?;
        next.failed_regions = next.failed_regions.saturating_add(self.failed_regions);
        *self = next;
        Ok(())
    }
}

const SESSION_HELP: &str = "\
audit [BINARY] [FLAGS]       replace the audit/view; omit paths to reuse current ones\n\
top 10 sort unfused fp       replace view flags on current binary\n\
sym REGEX / name REGEX       filter functions by name\n\
inspect QUERY / --inspect QUERY       inspect by #rank, name or 0xRVA\n\
mca-detail QUERY / --mca-detail QUERY  model that exact function\n\
preset pressure | matrix | mca        apply a view preset\n\
preset diff BASE NEW                  compare two actual files\n\
ls [DIRECTORY]                       list files (no shell commands)\n\
back                                 previous detail or report\n\
help                                 show these commands\n\
quit                                 end session\n\
Use bare option names or the usual --flags; quote values containing spaces.\n\
For a path that matches an option name, use ./PATH or audit -- PATH.\n\
Pasted cargo fma audit commands use the original CLI syntax.\n\
Use keyboard or mouse actions, paging and search to navigate the visible report.";

impl Session for AuditSession {
    fn frame(&mut self, cols: usize) -> Result<OwnedDocument, String> {
        self.cols = cols;
        if let Some(index) = self.current {
            return Ok(self.pages[index].1.clone());
        }
        let layout = self.layout();
        let doc = if let (Some(diff), Some(base)) = (&self.diff, &self.baseline) {
            render::diff_document_with_mca_failures(
                diff,
                &self.config,
                layout,
                &base.failures,
                &self.candidate.failures,
            )
        } else {
            render::report_document_with_mca_failures(
                &self.candidate.report,
                &self.config,
                layout,
                &self.candidate.failures,
            )?
        };
        Ok(OwnedDocument::from_document(&doc))
    }

    fn activate(&mut self, action: &OwnedAction) -> Result<(), String> {
        let index = if let Some(index) = self.pages.iter().position(|(key, _)| key == action) {
            index
        } else {
            let (side, function) = self.target(action)?;
            let config = self.action_config(action)?;
            let (document, failures) = match action {
                OwnedAction::Inspect { .. } => (
                    inspection_output_document(
                        &side.report.binary,
                        &side.image,
                        function,
                        &config,
                    )?,
                    0,
                ),
                OwnedAction::McaDetail { .. } => mca_detail_document(
                    &side.report.binary,
                    &side.image,
                    function,
                    &config,
                    self.layout(),
                )?,
            };
            let owned = OwnedDocument::from_document(&document);
            self.failed_regions += failures;
            self.pages.push((action.clone(), owned));
            self.pages.len() - 1
        };
        if self.current != Some(index) {
            self.back.push(self.current);
            self.current = Some(index);
        }
        Ok(())
    }

    fn command(&mut self, line: &str) -> Result<CommandOutcome, String> {
        let tokens = split_prompt(line, false)?;
        let stripped = strip_cargo_prefix(&tokens);
        let normalized;
        let args = if stripped.len() == tokens.len() {
            match stripped {
                [cmd, rest @ ..] if cmd == "audit" => {
                    normalized = std::iter::once(cmd.clone())
                        .chain(prompt_audit_args(rest))
                        .collect::<Vec<_>>();
                    &normalized
                }
                [cmd, ..] if !matches!(cmd.as_str(), "preset" | "ls") => {
                    normalized = prompt_audit_args(stripped);
                    &normalized
                }
                _ => stripped,
            }
        } else {
            stripped
        };
        match args {
            [] => Ok(CommandOutcome::Redraw),
            [cmd] if matches!(cmd.as_str(), "quit" | "exit" | "q") => Ok(CommandOutcome::Quit),
            [cmd] if matches!(cmd.as_str(), "help" | "--help" | "-h") => Ok(
                CommandOutcome::Message(format!("{SESSION_HELP}\n\n{}", crate::AUDIT_HELP)),
            ),
            [cmd, flag] if cmd == "audit" && matches!(flag.as_str(), "--help" | "-h") => {
                Ok(CommandOutcome::Message(crate::AUDIT_HELP.into()))
            }
            [cmd] if cmd == "back" => {
                self.current = self.back.pop().flatten();
                Ok(CommandOutcome::Redraw)
            }
            [cmd, query]
                if matches!(
                    cmd.as_str(),
                    "inspect" | "--inspect" | "--asm" | "mca-detail" | "--mca-detail"
                ) =>
            {
                self.navigate_query(query, cmd.contains("mca"), false)?;
                Ok(CommandOutcome::Redraw)
            }
            [audit, cmd, query]
                if audit == "audit"
                    && matches!(cmd.as_str(), "--inspect" | "--asm" | "--mca-detail") =>
            {
                self.navigate_query(query, cmd.contains("mca"), false)?;
                Ok(CommandOutcome::Redraw)
            }
            [cmd, rest @ ..] if cmd == "ls" => {
                let directory = match rest {
                    [] => ".",
                    [path] => path.as_str(),
                    _ => return Err("ls accepts at most one directory".into()),
                };
                let entries = complete_paths(&format!("{directory}/"));
                Ok(CommandOutcome::Message(
                    entries
                        .iter()
                        .map(|s| safe_inline(s))
                        .collect::<Vec<_>>()
                        .join("\n"),
                ))
            }
            [cmd, rest @ ..] if cmd == "preset" => {
                let flags: Vec<String> = match rest {
                    [name] if name == "pressure" => {
                        ["--top", "5", "--pressure"].map(str::to_owned).into()
                    }
                    [name] if name == "matrix" => {
                        ["--fp", "--arith", "--no-zero", "--matrix", "width,op"]
                            .map(str::to_owned)
                            .into()
                    }
                    [name] if name == "mca" => ["--top", "5", "--pressure", "--mca"]
                        .map(str::to_owned)
                        .into(),
                    [name, base, candidate] if name == "diff" => vec![
                        "--diff".into(),
                        base.clone(),
                        candidate.clone(),
                        "--top".into(),
                        "5".into(),
                    ],
                    _ => return Err("preset pressure|matrix|mca or preset diff BASE NEW".into()),
                };
                self.replace_audit(&flags, !matches!(rest, [name, ..] if name == "diff"), false)?;
                Ok(CommandOutcome::Redraw)
            }
            [cmd, rest @ ..] if cmd == "audit" => {
                self.replace_audit(rest, false, false)?;
                Ok(CommandOutcome::Redraw)
            }
            [first, ..] if first.starts_with('-') => {
                self.replace_audit(args, false, true)?;
                Ok(CommandOutcome::Redraw)
            }
            _ => Err("unknown interactive command; type help".into()),
        }
    }

    fn complete(&self, line: &str) -> Vec<String> {
        complete_prompt(line, self.diff.is_some())
    }

    fn replay(&self, action: &OwnedAction) -> Result<String, String> {
        let (side, function) = self.target(action)?;
        let config = self.action_config(action)?;
        let opts = inspect_options(&config);
        let replay = match action {
            OwnedAction::Inspect { .. } => inspect::inspect_replay_command(
                &side.report.binary,
                function,
                side.report.image_base,
                &opts,
            )?,
            OwnedAction::McaDetail { .. } => inspect::mca_replay_command(
                &side.report.binary,
                function,
                side.report.image_base,
                &opts,
            )?,
        };
        if has_terminal_controls(&replay) {
            return Err("replay unavailable for arguments containing terminal controls".into());
        }
        Ok(replay)
    }

    fn color(&self) -> bool {
        self.options.color.for_stdout(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arguments(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    #[test]
    fn interactive_is_explicit_and_never_uses_json_or_threshold_gates() {
        let (_, _, ordinary) = parse_cli(&arguments(&["file.asm"])).unwrap();
        assert!(!ordinary.interactive);
        let (_, _, interactive) = parse_cli(&arguments(&["--interactive", "file.asm"])).unwrap();
        assert!(interactive.interactive);
        for flags in [
            &["file.asm", "--interactive", "--json"][..],
            &["file.asm", "--interactive", "--fail-on-unfused", "0"][..],
            &["file.asm", "--interactive", "--fail-on-hazards", "0"][..],
        ] {
            assert!(parse_cli(&arguments(flags)).is_err());
        }
        let (path, _, options) = parse_cli(&arguments(&["--", "--interactive"])).unwrap();
        assert_eq!(path, Path::new("--interactive"));
        assert!(!options.interactive);
    }

    #[test]
    fn completion_matches_parser_values_and_real_path_positions() {
        let complete = |values: &[&str]| complete_cli(&arguments(values));
        assert!(complete(&["audit", "--inter"]).contains(&"--interactive".into()));
        assert!(complete(&["audit", "--"]).contains(&"--asm".into()));
        assert_eq!(
            complete(&["audit", "--color=a"]),
            ["--color=auto", "--color=always"]
        );
        assert_eq!(complete(&["audit", "--width", "8"]), ["80"]);
        assert_eq!(complete(&["audit", "--isa", "v"]), ["v1", "v2", "v3", "v4"]);
        assert_eq!(
            complete(&["audit", "--matrix", "width,"]),
            ["width,op", "width,mem", "width,enc"]
        );
        assert_eq!(complete(&["audit", "--sort", "fma"]), ["fma"]);
        assert_eq!(
            complete(&["audit", "--diff", "old.exe", "new.exe", "--sort", "fma"]),
            ["fma-delta"]
        );
        assert!(complete(&["audit", "--sort", "fma-delta"]).is_empty());
        assert!(
            complete(&["audit", "file.asm", "--dbghelp", "--dbghelp-f"])
                .contains(&"--dbghelp-fuzzy".into())
        );

        // Existing repository files provide deterministic path candidates
        // without creating timestamp-based scratch directories.
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("audit");
        let prefix = path.join("rend").to_string_lossy().into_owned();
        let expected = path.join("render.rs").to_string_lossy().into_owned();
        for prior in [
            vec!["audit"],
            vec!["audit", "--diff"],
            vec!["audit", "--diff", "base.exe"],
            vec!["audit", "--pdb"],
            vec!["audit", "file.exe", "--dbghelp"],
            vec!["audit", "--dbghelp"],
            vec!["audit", "--dbghelp", "proxy.dll"],
            vec!["audit", "--fma-obj"],
            vec!["audit", "--llvm-mca"],
            vec!["audit", "--"],
        ] {
            let mut args = arguments(&prior);
            args.push(prefix.clone());
            assert!(complete_cli(&args).contains(&expected), "{args:?}");
        }
        assert!(complete(&["audit", "--", "file.exe", "--"]).is_empty());
        assert!(complete(&["audit", "file.exe", "rend"]).is_empty());
        assert_eq!(complete_prompt("--sort fma", true), ["--sort fma-delta"]);
        assert_eq!(
            complete_prompt("audit --matrix width,o", false),
            ["audit --matrix width,op"]
        );
    }

    #[test]
    fn bare_prompt_options_preserve_required_values_and_positional_paths() {
        let parse = |line: &str| {
            let args = split_prompt(line, false).unwrap();
            parse_cli(&prompt_audit_args(&args)).unwrap()
        };
        let (path, config, options) = parse(
            r#"top 10 sort unfused --fp name 'Game\..*' crate fp color=never 'game files.asm'"#,
        );
        assert_eq!(path, Path::new("game files.asm"));
        assert_eq!(config.top, Some(10));
        assert_eq!(config.sort, Some(SortKey::Unfused));
        assert_eq!(config.filter.ops, OpClass::FpArith.bit());
        assert_eq!(config.sym.as_deref(), Some(r"Game\..*"));
        assert_eq!(config.crate_prefix.as_deref(), Some("fp"));
        assert!(matches!(options.color, ColorChoice::Never));

        let (path, config, _) = parse("name sort top 5 dbghelp fp -- spill");
        assert_eq!(path, Path::new("spill"));
        assert_eq!(config.sym.as_deref(), Some("sort"));
        assert_eq!(config.dbghelp, Some(DbgHelpConfig::Auto));
        assert_eq!(config.filter.ops, OpClass::FpArith.bit());
        let (path, config, _) = parse("dbghelp 'custom proxy.dll' ./fp");
        assert_eq!(path, Path::new("./fp"));
        assert_eq!(
            config.dbghelp,
            Some(DbgHelpConfig::Explicit("custom proxy.dll".into()))
        );
        let (path, config, options) = parse("diff fp sort name pressure sort fma-delta");
        assert_eq!(path, Path::new("sort"));
        assert_eq!(options.baseline, Some("fp".into()));
        assert_eq!(config.sym.as_deref(), Some("pressure"));
        assert_eq!(config.sort, Some(SortKey::FmaDelta));
        assert!(parse_cli(&arguments(&["top", "10", "game.asm"])).is_err());
        assert_eq!(parse_cli(&arguments(&["fp"])).unwrap().0, Path::new("fp"));
    }

    #[test]
    fn bare_prompt_completion_uses_context_and_retains_spelling() {
        let complete = |line| complete_prompt(line, false);
        for expected in ["top", "fp", "sort", "sym", "name", "inspect", "help"] {
            assert!(complete("").contains(&expected.into()), "{expected}");
        }
        assert_eq!(complete("so"), ["sort"]);
        assert_eq!(
            complete("audit file.asm top 1 so"),
            ["audit file.asm top 1 sort"]
        );
        assert_eq!(complete("top 1 --so"), ["top 1 --sort"]);
        assert_eq!(complete("sort fma"), ["sort fma"]);
        assert_eq!(complete_prompt("sort fma", true), ["sort fma-delta"]);
        assert_eq!(
            complete("diff old.exe new.exe sort fma"),
            ["diff old.exe new.exe sort fma-delta"]
        );
        assert_eq!(
            complete("audit 'game files.asm' matrix width,o"),
            ["audit 'game files.asm' matrix width,op"]
        );
        assert_eq!(complete("color=a"), ["color=auto", "color=always"]);
        assert_eq!(complete("isa v"), ["isa v1", "isa v2", "isa v3", "isa v4"]);
        assert!(complete("name so").is_empty());
        assert_eq!(complete("name sort --so"), ["name sort --sort"]);
        assert!(complete("dbghelp --dbghelp-f").contains(&"dbghelp --dbghelp-fuzzy".into()));
        assert!(complete("cargo fma audit fp --so").contains(&"cargo fma audit fp --sort".into()));
        assert!(complete("cargo fma audit fp so").is_empty());
    }

    #[test]
    fn prompt_tokenization_preserves_paths_regexes_and_rank_without_shell_expansion() {
        let line = r#"cargo fma audit "C:\Game Files\fixture.asm" --sym 'Game\..*' --inspect #2"#;
        let args = split_prompt(line, false).unwrap();
        assert_eq!(
            strip_cargo_prefix(&args),
            arguments(&[
                "audit",
                r"C:\Game Files\fixture.asm",
                "--sym",
                r"Game\..*",
                "--inspect",
                "#2"
            ])
        );
        assert_eq!(
            split_prompt(
                r#"audit 'O''Brien\a file.asm' --color="never" --sym '$HOME;not-a-command'"#,
                false
            )
            .unwrap(),
            arguments(&[
                "audit",
                r"O'Brien\a file.asm",
                "--color=never",
                "--sym",
                "$HOME;not-a-command"
            ])
        );
        assert!(split_prompt("audit 'unterminated", false).is_err());
        assert_eq!(
            split_prompt("audit 'partial", true).unwrap(),
            ["audit", "partial"]
        );
        assert_eq!(split_prompt("audit ", true).unwrap(), ["audit", ""]);
        for value in [
            r"C:\a path\test.asm",
            r#"O'Brien "x".asm"#,
            "smart’ quote.asm",
            "#2",
            "",
        ] {
            assert_eq!(split_prompt(&prompt_quote(value), false).unwrap(), [value]);
        }
    }

    fn interactive_fixture() -> AuditSession {
        let image = Arc::new(model::LoadedImage {
            image_base: 0x1000,
            format: model::BinaryFormat::RyuJit,
            functions: [
                (0x10, &[0xb8, 1, 0, 0, 0, 0xc3][..]),
                (0x20, &[0x0f, 0x58, 0xc1, 0xc3][..]),
            ]
            .into_iter()
            .map(|(rva, bytes)| model::FunctionSpan {
                start_va: 0x1000 + rva,
                end_va: 0x1000 + rva + bytes.len() as u64,
                bytes: bytes.to_vec(),
                raw_name: Some("Duplicate".into()),
                ..Default::default()
            })
            .collect(),
            ..Default::default()
        });
        let config = AuditConfig {
            top: Some(2),
            ..Default::default()
        };
        let report =
            analyze_loaded_image(Path::new("fixture with spaces.asm"), &image, &config).unwrap();
        AuditSession {
            candidate: LoadedAudit {
                image,
                report,
                failures: McaFailures::new(),
            },
            baseline: None,
            diff: None,
            config,
            options: OutputOptions {
                interactive: true,
                ..Default::default()
            },
            cols: 80,
            pages: Vec::new(),
            current: None,
            back: Vec::new(),
            failed_regions: 0,
        }
    }

    #[test]
    fn session_navigation_retains_exact_images_and_cached_pages() {
        let mut session = interactive_fixture();
        let retained = Arc::clone(&session.candidate.image);
        let inspect = |rva| OwnedAction::Inspect {
            binary: PathBuf::from("fixture with spaces.asm"),
            rva,
        };
        // A report with MCA columns must still allow non-MCA disassembly;
        // this RyuJIT fixture cannot use the external assembly bridge.
        session.config.mca = true;
        assert!(session.navigate_query("Duplicate", false, false).is_err());
        session.activate(&inspect(0x20)).unwrap();
        assert_eq!(session.pages.len(), 1);
        let first = session.current;
        session.frame(48).unwrap();
        session.frame(120).unwrap();
        session.activate(&inspect(0x20)).unwrap();
        assert_eq!(session.pages.len(), 1);
        assert_eq!(session.current, first);
        assert!(Arc::ptr_eq(&retained, &session.candidate.image));
        assert_eq!(session.target(&inspect(0x20)).unwrap().1.start_va, 0x1020);
        assert!(session.activate(&inspect(0x21)).is_err());
        assert!(session.activate(&inspect(u64::MAX)).is_err());
        assert!(
            session
                .activate(&OwnedAction::Inspect {
                    binary: PathBuf::from("other.asm"),
                    rva: 0x20,
                })
                .is_err()
        );
        assert!(
            session
                .replay(&OwnedAction::McaDetail {
                    binary: PathBuf::from("fixture with spaces.asm"),
                    rva: 0x20,
                    mcpu: "wrong-cpu".into(),
                })
                .is_err()
        );
        let replay = session.replay(&inspect(0x20)).unwrap();
        let replay_args = split_prompt(&replay, false).unwrap();
        let (path, config, _) = parse_cli(&strip_cargo_prefix(&replay_args)[1..]).unwrap();
        assert_eq!(path, session.candidate.report.binary);
        assert_eq!(config.inspect.as_deref(), Some("0x20"));
        assert!(matches!(
            session.command("back").unwrap(),
            CommandOutcome::Redraw
        ));
        assert!(session.current.is_none());
        assert!(matches!(
            session.command("--top 1 --sort insns").unwrap(),
            CommandOutcome::Redraw
        ));
        assert!(Arc::ptr_eq(&retained, &session.candidate.image));
        assert_eq!(session.config.top, Some(1));
        assert!(session.command("inspect #2").is_err());
        assert!(session.command("audit --inspect 0x20").is_ok());
        assert_eq!(session.pages[session.current.unwrap()].0, inspect(0x20));
        assert!(session.command("top 2 sort insns").is_ok());
        assert_eq!(session.config.top, Some(2));
        assert!(session.command("audit inspect 0x20").is_ok());
        assert_eq!(session.pages[session.current.unwrap()].0, inspect(0x20));
        assert!(session.command("name Duplicate top 2").is_ok());
        assert_eq!(session.config.sym.as_deref(), Some("Duplicate"));
        assert!(session.command("--json").is_err());
        assert!(session.command("preset diff").is_err());
        assert!(matches!(
            session.command("quit").unwrap(),
            CommandOutcome::Quit
        ));
    }

    #[test]
    fn session_diff_actions_select_the_exact_binary_not_the_shared_rva() {
        let mut session = interactive_fixture();
        let mut base = interactive_fixture().candidate;
        base.report.binary = PathBuf::from("baseline.asm");
        let mut diff = model::diff::DiffReport::compare(&base.report, &session.candidate.report);
        diff.sort(SortKey::FmaDelta).unwrap();
        session.baseline = Some(base);
        session.diff = Some(diff);
        session.config.diff = true;
        let target = OwnedAction::Inspect {
            binary: session.candidate.report.binary.clone(),
            rva: 0x20,
        };
        assert_eq!(
            session.target(&target).unwrap().0.report.binary,
            session.candidate.report.binary
        );
        session.activate(&target).unwrap();
        assert!(session.replay(&target).unwrap().contains("--inspect 0x20"));
        assert!(session.command("inspect #1").is_err());
    }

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
            dispatch_width: Some(4),
            region_rva: Some(0x10),
            region_is_loop: Some(false),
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
        assert!(out.contains("Selected   : 1 func"), "{out}");
        assert!(out.contains("Game.Transform:Update"), "{out}");
        assert!(out.contains("1(1)"), "{out}");
        assert!(!out.contains("Other.Type"), "{out}");
    }
}
