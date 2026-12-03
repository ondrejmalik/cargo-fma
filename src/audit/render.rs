use super::model::diff::{CountDelta, DiffReport};
use super::model::{
    AnalysisStats, AuditConfig, AuditReport, BinaryFormat, CallAbi, DbgHelpConfig, Encoding,
    FilterSpec, FpPrecision, FunctionReport, IsaGen, MatrixAxis, MemMode, OpClass,
    RegisterPressure, SimdAggregate, SimdWidth, SortKey, SymbolOrigin,
};
use regex::Regex;
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fmt::Write as _;

const WIDTHS: [&str; 5] = [
    "Scalar FP (ss/sd)",
    "128-bit (xmm)",
    "256-bit (ymm)",
    "512-bit (zmm)",
    "Opmask (k0-k7)",
];
const WIDTH_KEYS: [&str; 5] = ["scalar", "128", "256", "512", "mask"];
const OPS: [&str; 7] = ["fp", "int", "logic", "zero", "shuffle", "mov", "cvt"];
const MEM: [&str; 4] = ["reg", "load", "store", "spill"];
const ENC: [&str; 3] = ["leg", "vex", "evex"];
const ISA: [&str; 5] = ["v1", "v2", "v3", "v4", "ext"];

fn axis_name(axis: MatrixAxis) -> &'static str {
    match axis {
        MatrixAxis::Width => "width",
        MatrixAxis::Op => "op",
        MatrixAxis::Mem => "mem",
        MatrixAxis::Enc => "enc",
    }
}
fn labels(axis: MatrixAxis) -> &'static [&'static str] {
    match axis {
        MatrixAxis::Width => &WIDTH_KEYS,
        MatrixAxis::Op => &OPS,
        MatrixAxis::Mem => &MEM,
        MatrixAxis::Enc => &ENC,
    }
}

// A zero mask is wildcard in FilterSpec, so reject excluded values before
// narrowing an axis. Never turn an empty intersection into a wildcard.
fn restrict(mut filter: FilterSpec, axis: MatrixAxis, i: usize) -> Option<FilterSpec> {
    match axis {
        MatrixAxis::Width => {
            let v = SimdWidth::ALL[i];
            if !filter.matches_width(v) {
                return None;
            }
            filter.widths = v.bit();
        }
        MatrixAxis::Op => {
            let v = OpClass::ALL[i];
            if !filter.matches_op(v) {
                return None;
            }
            filter.ops = v.bit();
        }
        MatrixAxis::Mem => {
            let v = MemMode::ALL[i];
            if !filter.matches_mem(v) {
                return None;
            }
            filter.mem = v.bit();
        }
        MatrixAxis::Enc => {
            let v = Encoding::ALL[i];
            if !filter.matches_encoding(v) {
                return None;
            }
            filter.encs = v.bit();
        }
    }
    Some(filter)
}
fn axis_count(simd: &SimdAggregate, filter: FilterSpec, axis: MatrixAxis, i: usize) -> u64 {
    restrict(filter, axis, i).map_or(0, |f| simd.sum(&f))
}
fn pct(n: u64, denom: u64) -> f64 {
    if denom == 0 {
        0.0
    } else {
        100.0 * n as f64 / denom as f64
    }
}
fn percentages(n: u64, filtered: u64, all: u64, active: bool) -> String {
    if active {
        format!(
            "({:.2}% of filt | {:.3}% of all)",
            pct(n, filtered),
            pct(n, all)
        )
    } else {
        format!("({:.3}%)", pct(n, all))
    }
}
fn filter_description(config: &AuditConfig) -> String {
    let f = config.filter;
    let mut parts = Vec::new();
    for (mask, names, name) in [
        (u16::from(f.widths), &WIDTH_KEYS[..], "width"),
        (f.ops, &OPS[..], "op"),
        (f.negate_ops, &OPS[..], "exclude"),
        (u16::from(f.mem), &MEM[..], "mem"),
        (u16::from(f.encs), &ENC[..], "enc"),
        (u16::from(f.isa_gens), &ISA[..], "isa"),
    ] {
        if mask != 0 {
            let selected: Vec<_> = names
                .iter()
                .enumerate()
                .filter(|(i, _)| mask & (1 << i) != 0)
                .map(|(_, n)| *n)
                .collect();
            parts.push(format!("{name}={}", selected.join("|")));
        }
    }
    if let Some(sym) = &config.sym {
        parts.push(format!("--sym {sym:?}"));
    }
    if let Some(prefix) = &config.crate_prefix {
        parts.push(format!("--crate {prefix:?}"));
    }
    parts.join(" ")
}

fn render_matrix(
    out: &mut String,
    simd: &SimdAggregate,
    f: FilterSpec,
    a: MatrixAxis,
    b: MatrixAxis,
    active: bool,
) -> Result<(), String> {
    if a == b {
        return Err("matrix requires distinct axes".into());
    }
    let columns: Vec<_> = labels(b)
        .iter()
        .enumerate()
        .filter(|(i, _)| restrict(f, b, *i).is_some())
        .collect();
    let slice = if active { "filtered slice" } else { "all SIMD" };
    let _ = writeln!(
        out,
        "\n  2D Cross-Tab Matrix ({},{}): [{slice}]",
        axis_name(a),
        axis_name(b)
    );
    let _ = write!(
        out,
        "  {:<12} |",
        format!("{}\\{}", axis_name(a), axis_name(b))
    );
    for (_, label) in &columns {
        let _ = write!(out, "{label:>12}");
    }
    let _ = writeln!(out, " | {:>12}", "TOTAL");
    for (i, label) in labels(a).iter().enumerate() {
        let Some(row) = restrict(f, a, i) else {
            continue;
        };
        let _ = write!(out, "  {label:<12} |");
        let mut total = 0;
        for (j, _) in &columns {
            let n = axis_count(simd, row, b, *j);
            total += n;
            let _ = write!(out, "{n:>12}");
        }
        let _ = writeln!(out, " | {total:>12}");
    }
    Ok(())
}

struct FunctionFilter<'a> {
    regex: Option<Regex>,
    namespace_prefix: Option<&'a str>,
}

impl<'a> FunctionFilter<'a> {
    fn new(config: &'a AuditConfig) -> Result<Self, String> {
        Ok(Self {
            regex: config
                .sym
                .as_deref()
                .map(Regex::new)
                .transpose()
                .map_err(|e| format!("invalid --sym regex: {e}"))?,
            namespace_prefix: config.crate_prefix.as_deref(),
        })
    }

    fn is_active(&self) -> bool {
        self.regex.is_some() || self.namespace_prefix.is_some()
    }

    fn matches(&self, function: &FunctionReport) -> bool {
        if self
            .namespace_prefix
            .is_some_and(|p| !function.crate_or_ns.starts_with(p))
        {
            return false;
        }
        self.regex.as_ref().is_none_or(|r| {
            let matches_name = |name: &str| {
                r.is_match(name)
                    || (function.symbol_origin == SymbolOrigin::DbgHelp
                        && name.strip_prefix('~').is_some_and(|n| r.is_match(n)))
            };
            matches_name(&function.full_name)
                || matches_name(&function.short_name)
                || r.is_match(&function.raw_name)
        })
    }

    fn functions<'b>(
        &'b self,
        report: &'b AuditReport,
    ) -> impl Iterator<Item = &'b FunctionReport> {
        report.functions.iter().filter(|f| self.matches(f))
    }
}

fn selected_stats(
    report: &AuditReport,
    selection: &FunctionFilter<'_>,
) -> Option<(AnalysisStats, usize)> {
    if !selection.is_active() {
        return None;
    }
    let mut stats = AnalysisStats::default();
    let mut count = 0;
    for function in selection.functions(report) {
        stats.merge(&function.stats);
        count += 1;
    }
    Some((stats, count))
}

fn encoding_count(stats: &AnalysisStats, encoding: Encoding) -> u64 {
    stats
        .simd
        .sum(&FilterSpec::default().with_encoding(encoding))
}

fn spill_count(pressure: &RegisterPressure) -> u128 {
    u128::from(pressure.direct_spills) + u128::from(pressure.folded_spills)
}

fn effective_sort(config: &AuditConfig) -> SortKey {
    config.sort.unwrap_or(if config.filter.is_active() {
        SortKey::Filtered
    } else {
        SortKey::PackedFp
    })
}

fn sort_score(function: &FunctionReport, key: SortKey, filter: &FilterSpec) -> Option<u128> {
    let s = &function.stats;
    let n = u128::from;
    // Keep the prototype's weighting, and keep unavailable pressure below
    // every measured score (including zero).
    Some(match key {
        SortKey::Insns => n(s.total_instructions()),
        SortKey::Filtered => n(s.filtered_instructions(filter)),
        SortKey::PackedFp => {
            n(s.fp_precision.packed()) * 1000
                + n(s.fp_precision.scalar())
                + n(s.unfused.windowed[0])
                + n(s.unfused.windowed[1])
        }
        SortKey::Fma => n(s.fma.total()),
        SortKey::Unfused => n(s.unfused.windowed_total()),
        SortKey::Spills => spill_count(function.pressure.as_ref()?),
        SortKey::Pressure => {
            let p = function.pressure.as_ref()?;
            u128::from(p.loop_peak_vec) * 100 + spill_count(p)
        }
        SortKey::Vex => n(encoding_count(s, Encoding::Vex)),
        SortKey::Legacy => n(encoding_count(s, Encoding::Legacy)),
        SortKey::Hazards => {
            n(s.hazards.sse_avx_hazards) * 50 + n(s.hazards.horiz_ops) * 10 + n(s.hazards.div_sqrt)
        }
        // Delta keys apply only to the cross-binary view.
        _ => return None,
    })
}

fn trunc_mid(name: &str, max: usize) -> Cow<'_, str> {
    let len = name.chars().count();
    if len <= max {
        return Cow::Borrowed(name);
    }
    let keep = (max - 3) / 2;
    let end_keep = max - 3 - keep;
    let first = name.char_indices().nth(keep).map_or(name.len(), |(i, _)| i);
    let last = name
        .char_indices()
        .nth(len - end_keep)
        .map_or(name.len(), |(i, _)| i);
    Cow::Owned(format!("{}...{}", &name[..first], &name[last..]))
}

fn render_pressure(
    out: &mut String,
    pressure: Option<&RegisterPressure>,
    stats: &AnalysisStats,
    abi: CallAbi,
) {
    if let Some(p) = pressure {
        let max_vec = if p.peak_vec > 16 || encoding_count(stats, Encoding::Evex) > 0 {
            32
        } else {
            16
        };
        let vec = format!("{}/{max_vec}({})", p.peak_vec, p.loop_peak_vec);
        let spills = format!("{}({})", p.direct_spills, p.folded_spills);
        let nv = match abi {
            CallAbi::Win64 => format!("{}/10", p.nv_xmm_used),
            CallAbi::SysV => p.nv_xmm_used.to_string(),
            CallAbi::Unknown => "N/A".into(),
        };
        let _ = write!(out, " | {vec:>9} | {spills:>9} | {nv:>6}");
    } else {
        let _ = write!(out, " | {:>9} | {:>9} | {:>6}", "N/A", "N/A", "N/A");
    }
}

pub(super) fn ranked_functions<'a>(
    report: &'a AuditReport,
    config: &AuditConfig,
) -> Result<Vec<&'a FunctionReport>, String> {
    let selection = FunctionFilter::new(config)?;
    Ok(rank_selected(report, config, &selection))
}

fn rank_selected<'a>(
    report: &'a AuditReport,
    config: &AuditConfig,
    selection: &FunctionFilter<'_>,
) -> Vec<&'a FunctionReport> {
    let key = effective_sort(config);
    let mut ranked: Vec<_> = report
        .functions
        .iter()
        .filter(|f| selection.matches(f))
        .map(|f| (sort_score(f, key, &config.filter), f))
        .collect();
    // A stable sort preserves discovery order for equal scores.
    ranked.sort_by_key(|(score, _)| Reverse(*score));
    ranked.into_iter().map(|(_, f)| f).collect()
}

fn render_top(
    out: &mut String,
    report: &AuditReport,
    config: &AuditConfig,
    selection: &FunctionFilter<'_>,
    limit: usize,
) -> Result<(), String> {
    let mut ranked = rank_selected(report, config, selection);
    ranked.truncate(limit);
    let count = ranked.len();
    let _ = writeln!(out, "\n  Top {count} Functions:");
    let mut header =
        "  #    Function                           |  Insns |  PkdFP | Unfus".to_owned();
    if config.pressure {
        header.push_str(" | VecPk(Lp) | Spills(F) | NV-XMM");
    }
    if config.mca {
        let _ = write!(header, " |   IPC | RThru | Bottleneck ({})", config.mcpu);
    }
    let _ = writeln!(out, "{header}\n  {}", "-".repeat(header.len() - 2));
    for (i, function) in ranked.iter().enumerate() {
        let s = &function.stats;
        let name = trunc_mid(&function.short_name, 34);
        let _ = write!(
            out,
            "  #{:<3} {:<34} | {:>6} | {:>6} | {:>5}",
            i + 1,
            name,
            s.total_instructions(),
            s.fp_precision.packed(),
            s.unfused.windowed_total()
        );
        if config.pressure {
            render_pressure(out, function.pressure.as_ref(), s, report.abi);
        }
        if config.mca {
            if let Some(metrics) = function.mca.as_ref().filter(|m| m.mcpu == config.mcpu) {
                let _ = write!(
                    out,
                    " | {:>5.2} | {:>5.2} | {}",
                    metrics.ipc,
                    metrics.block_rthroughput,
                    metrics.bottleneck.as_deref().unwrap_or("N/A")
                );
            } else {
                let _ = write!(out, " | {:>5} | {:>5} | N/A", "N/A", "N/A");
            }
        }
        out.push('\n');
    }
    if config.print_asm_cmds {
        out.push('\n');
        out.push_str(&super::inspect::print_asm_commands(
            &report.binary,
            &ranked,
            report.image_base,
            &super::inspect_options(config),
        )?);
    }
    Ok(())
}

#[derive(Default)]
struct CrateTotals {
    insns: u128,
    packed_fp: u128,
    vex: u128,
    legacy: u128,
    spills: u128,
    missing_pressure: bool,
}

fn render_by_crate(out: &mut String, report: &AuditReport, selection: &FunctionFilter<'_>) {
    let mut by_crate = BTreeMap::<&str, CrateTotals>::new();
    for function in selection.functions(report) {
        let name = if function.crate_or_ns.is_empty() {
            "unknown"
        } else {
            &function.crate_or_ns
        };
        let row = by_crate.entry(name).or_default();
        let s = &function.stats;
        row.insns += u128::from(s.total_instructions());
        row.packed_fp += u128::from(s.fp_precision.packed());
        row.vex += u128::from(encoding_count(s, Encoding::Vex));
        row.legacy += u128::from(encoding_count(s, Encoding::Legacy));
        if let Some(p) = &function.pressure {
            row.spills += spill_count(p);
        } else {
            row.missing_pressure = true;
        }
    }
    let mut rows: Vec<_> = by_crate.into_iter().collect();
    rows.sort_by_key(|(_, row)| Reverse((row.packed_fp, row.insns)));
    let _ = writeln!(
        out,
        "\n  Per-Crate / Namespace Rollup:\n  Crate / NS       |   Insns | PackedFP |     VEX |  Legacy | Spills\n  -----------------+---------+----------+---------+---------+-------"
    );
    for (name, row) in rows {
        let spills = if row.missing_pressure {
            "N/A".to_owned()
        } else {
            row.spills.to_string()
        };
        let display = trunc_mid(name, 16);
        let _ = writeln!(
            out,
            "  {display:<16} | {:>7} | {:>8} | {:>7} | {:>7} | {spills:>6}",
            row.insns, row.packed_fp, row.vex, row.legacy
        );
    }
}

fn spill_totals<'a>(functions: impl Iterator<Item = &'a FunctionReport>) -> Option<(u128, u128)> {
    let mut direct = 0;
    let mut folded = 0;
    for function in functions {
        let p = function.pressure.as_ref()?;
        direct += u128::from(p.direct_spills);
        folded += u128::from(p.folded_spills);
    }
    Some((direct, folded))
}

pub(super) fn render_report(report: &AuditReport, config: &AuditConfig) -> Result<String, String> {
    let selection = FunctionFilter::new(config)?;
    let selected = selected_stats(report, &selection);
    let (stats, functions) = selected
        .as_ref()
        .map_or((&report.stats, report.functions.len()), |(s, n)| (s, *n));
    let f = config.filter;
    let active = f.is_active() || selected.is_some();
    let all = report.stats.total_instructions();
    let scope_total = stats.total_instructions();
    let filtered = stats.filtered_instructions(&f);
    let fmt = match report.format {
        BinaryFormat::Pe64 => "PE64",
        BinaryFormat::Elf => "ELF",
        BinaryFormat::Coff => "COFF",
        BinaryFormat::RyuJit => "RyuJIT",
        BinaryFormat::Unknown => "unknown",
    };
    let dbghelp_suffix = match &config.dbghelp {
        Some(DbgHelpConfig::Auto) => " + dbghelp=auto".to_owned(),
        Some(DbgHelpConfig::Explicit(p)) => format!(" + dbghelp={}", p.display()),
        None => String::new(),
    };
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== cargo-fma audit: {} ({:.2}ms via iced-x86 | {fmt}{dbghelp_suffix}) ===",
        report.binary.display(),
        report.decode_ms
    );
    let _ = writeln!(
        out,
        "  Total instructions : {all} ({} funcs, {:.1} KB .text)",
        report.functions.len(),
        report.text_bytes as f64 / 1024.0
    );
    if active {
        let _ = writeln!(
            out,
            "  Active filter      : {} -> matched {filtered} ({:.3}% of binary)",
            filter_description(config),
            pct(filtered, all)
        );
    }
    if selected.is_some() {
        let _ = writeln!(
            out,
            "  Selected functions : {functions} ({scope_total} instructions before SIMD/ISA filters)"
        );
    }
    let _ = writeln!(
        out,
        "  SIMD width breakdown (non-SIMD instructions excluded):"
    );
    for (i, label) in WIDTHS.iter().enumerate() {
        let Some(row) = restrict(f, MatrixAxis::Width, i) else {
            continue;
        };
        let count = stats.simd.sum(&row);
        let detail = |axis| {
            labels(axis)
                .iter()
                .enumerate()
                .map(|(j, name)| format!("{name}={}", axis_count(&stats.simd, row, axis, j)))
                .collect::<Vec<_>>()
                .join(", ")
        };
        let _ = writeln!(
            out,
            "  {label:<19}: {count} {} [{} | {} | {}]",
            percentages(count, filtered, all, active),
            detail(MatrixAxis::Op),
            detail(MatrixAxis::Mem),
            detail(MatrixAxis::Enc)
        );
    }

    // These independent counters have no joint four-axis storage. Report
    // them on the entire selected function scope, never as filtered counts.
    let _ = writeln!(
        out,
        "  Diagnostics ({}; independent of SIMD/ISA filters):",
        if selected.is_some() {
            "selected functions"
        } else {
            "whole binary"
        }
    );
    let fp = &stats.fp_precision;
    let (packed, scalar) = (fp.packed(), fp.scalar());
    let ratio = fp.packed_scalar_ratio().map_or_else(
        || {
            if packed == 0 {
                "0:0".to_owned()
            } else {
                "inf:1".to_owned()
            }
        },
        |r| format!("{r:.2}:1"),
    );
    let lanes = fp.lane_weighted_ops().map_or_else(
        || "unavailable (unknown packed precision)".to_owned(),
        |n| n.to_string(),
    );
    let _ = writeln!(
        out,
        "  True FP Compute    : Packed:Scalar = {packed}:{scalar} ({ratio}) | lane-weighted ops={lanes} (excl. zero/mov) | f16={}, f32={}, f64={}, unknown={}",
        fp.precision_total(FpPrecision::F16),
        fp.precision_total(FpPrecision::F32),
        fp.precision_total(FpPrecision::F64),
        fp.unknown_count()
    );

    let generations: Vec<_> = IsaGen::ALL
        .iter()
        .enumerate()
        .map(|(i, &v)| format!("{}={:.2}%", ISA[i], pct(stats.isa.count(v), scope_total)))
        .collect();
    let _ = writeln!(
        out,
        "  ISA Generations    : {}{}",
        generations.join(", "),
        if stats.isa.likely_runtime_dispatch() {
            " [likely runtime CPU dispatch]"
        } else {
            ""
        }
    );
    let minimum = stats
        .isa
        .effective_minimum_isa()
        .map_or("unknown", |v| ISA[v as usize]);
    let _ = writeln!(
        out,
        "  Effective minimum ISA (observed): {minimum}{}",
        if stats.isa.has_extensions() {
            " + ext"
        } else {
            ""
        }
    );
    let fm = &stats.fma;
    let [scalar, w128, w256, w512] = fm.fma3_by_width;
    let _ = writeln!(
        out,
        "  FMA3 TOTAL         : {} ({:.3}%) [scalar={}, 128b={}, 256b={}, 512b={}]",
        fm.fma3_total(),
        pct(fm.fma3_total(), scope_total),
        scalar,
        w128,
        w256,
        w512
    );
    let u = &stats.unfused;
    let _ = writeln!(
        out,
        "  Unfused (win={})   : windowed={} (adj={}) [s={}, 128b={}, 256b={}, 512b={}]",
        config.fma_window,
        u.windowed_total(),
        u.adjacent_total(),
        u.windowed[0],
        u.windowed[1],
        u.windowed[2],
        u.windowed[3]
    );
    let h = &stats.hazards;
    let _ = write!(out, "  Spills & Hazards   : ");
    if config.needs_pressure_analysis() {
        match spill_totals(selection.functions(report)) {
            Some((direct, folded)) => {
                let _ = write!(out, "spills={direct} direct + {folded} folded");
            }
            None => {
                let _ = write!(out, "spills=N/A");
            }
        }
    } else {
        let spills = stats
            .simd
            .sum(&FilterSpec::default().with_mem(MemMode::StackSpill));
        let _ = write!(out, "spills={spills} (SIMD stack accesses)");
    }
    let _ = writeln!(
        out,
        " | SSE<->AVX={} | vzeroupper={} | vhadd={} | div/sqrt={} | gather/scatter={} | gpr<->vec={} | fp<->int={}",
        h.sse_avx_hazards,
        h.vzeroupper,
        h.horiz_ops,
        h.div_sqrt,
        h.gather_scatter,
        h.gpr_vec_cross,
        h.fp_int_cross
    );
    if let Some((a, b)) = config.matrix {
        render_matrix(&mut out, &stats.simd, f, a, b, active)?;
    }
    let top = config.effective_top();
    if (top.is_some() || config.by_crate) && f.is_active() {
        let _ = writeln!(
            out,
            "\n  Per-function and namespace columns count whole selected functions (independent of SIMD/ISA filters)."
        );
    }
    if config.by_crate {
        render_by_crate(&mut out, report, &selection);
    }
    if let Some(limit) = top {
        render_top(&mut out, report, config, &selection, limit)?;
    }
    Ok(out)
}

#[derive(serde::Serialize)]
struct JsonTopFunction<'a> {
    #[serde(flatten)]
    function: &'a FunctionReport,
    total_instructions: u64,
    filtered_instructions: u64,
}

#[derive(serde::Serialize)]
struct JsonAudit<'a> {
    schema_version: u32,
    binary: &'a std::path::Path,
    format: BinaryFormat,
    abi: CallAbi,
    image_base: u64,
    image_size: u64,
    text_bytes: u64,
    decode_ms: f64,
    total_instructions: u64,
    scope_instructions: u64,
    filtered_instructions: u64,
    selected_functions: usize,
    filter: FilterSpec,
    fma_window: usize,
    stats: &'a AnalysisStats,
    selected_stats: Option<&'a AnalysisStats>,
    fma3_total: u64,
    unfused_adjacent_total: u64,
    unfused_windowed_total: u64,
    tensor_axes: [&'static [&'static str]; 4],
    isa_labels: &'static [&'static str],
    top_functions: Vec<JsonTopFunction<'a>>,
}

pub(super) fn render_json(report: &AuditReport, config: &AuditConfig) -> Result<String, String> {
    let selection = FunctionFilter::new(config)?;
    let selected = selected_stats(report, &selection);
    let (stats, functions) = selected
        .as_ref()
        .map_or((&report.stats, report.functions.len()), |(s, n)| (s, *n));
    let top_functions = rank_selected(report, config, &selection)
        .into_iter()
        .take(config.effective_top().unwrap_or(5))
        .map(|function| JsonTopFunction {
            function,
            total_instructions: function.stats.total_instructions(),
            filtered_instructions: function.stats.filtered_instructions(&config.filter),
        })
        .collect();
    let document = JsonAudit {
        schema_version: 1,
        binary: &report.binary,
        format: report.format,
        abi: report.abi,
        image_base: report.image_base,
        image_size: report.image_size,
        text_bytes: report.text_bytes,
        decode_ms: report.decode_ms,
        total_instructions: report.stats.total_instructions(),
        scope_instructions: stats.total_instructions(),
        filtered_instructions: stats.filtered_instructions(&config.filter),
        selected_functions: functions,
        filter: config.filter,
        fma_window: config.fma_window,
        stats: &report.stats,
        selected_stats: selected.as_ref().map(|(stats, _)| stats),
        fma3_total: report.stats.fma.fma3_total(),
        unfused_adjacent_total: report.stats.unfused.adjacent_total(),
        unfused_windowed_total: report.stats.unfused.windowed_total(),
        tensor_axes: [&WIDTH_KEYS, &OPS, &MEM, &ENC],
        isa_labels: &ISA,
        top_functions,
    };
    serde_json::to_string_pretty(&document)
        .map(|mut json| {
            json.push('\n');
            json
        })
        .map_err(|e| format!("JSON serialization failed: {e}"))
}

fn signed_count(delta: CountDelta) -> String {
    format!(
        "{:+} ({} -> {})",
        delta.delta, delta.baseline, delta.candidate
    )
}

fn optional_count(delta: Option<CountDelta>) -> String {
    delta.map_or_else(|| "N/A".into(), |d| format!("{:+}", d.delta))
}

pub(super) fn render_diff(report: &DiffReport, config: &AuditConfig) -> Result<String, String> {
    let mut out = String::new();
    let d = &report.summary;
    let _ = writeln!(
        out,
        "=== cargo-fma audit --diff: {} -> {} ({:.2}ms via iced-x86) ===",
        report.baseline.binary.display(),
        report.candidate.binary.display(),
        report.baseline.decode_ms + report.candidate.decode_ms
    );
    let percent = d
        .text_percent
        .map_or_else(|| "N/A".into(), |v| format!("{v:+.1}%"));
    let _ = writeln!(
        out,
        "  Binary Delta       : insns {} | .text {} ({})",
        signed_count(d.insns),
        percent,
        signed_count(d.text_bytes)
    );
    let shifts = IsaGen::ALL
        .iter()
        .enumerate()
        .filter_map(|(i, generation)| {
            d.isa
                .get(generation)
                .map(|delta| format!("{} {}", ISA[i], signed_count(*delta)))
        })
        .collect::<Vec<_>>()
        .join(", ");
    let _ = writeln!(out, "  ISA Gen Shift      : {shifts}");
    let _ = writeln!(
        out,
        "  FMA3 / Unfused     : FMA3 {} | Windowed Unfused {}",
        signed_count(d.fma),
        signed_count(d.unfused)
    );
    let spills = d.spills.map_or_else(|| "N/A".into(), signed_count);
    let _ = writeln!(
        out,
        "  Spills & Hazards   : Stack Spills {spills} | SSE<->AVX Hazards {}",
        signed_count(d.hazards)
    );
    let _ = writeln!(out, "  Packed FP Arith    : {}", signed_count(d.packed_fp));
    let _ = writeln!(
        out,
        "  Matches            : {} | Unmatched baseline={} candidate={}",
        report.pairs.len(),
        report.unmatched_baseline.len(),
        report.unmatched_candidate.len()
    );
    let limit = config
        .effective_top()
        .unwrap_or(report.pairs.len())
        .min(report.pairs.len());
    let _ = writeln!(
        out,
        "\n  Top {limit} Matched Functions (3-Tier Stripped Matcher):"
    );
    let _ = writeln!(
        out,
        "  Function                          | Match          | ΔInsns |  ΔFMA | ΔUnfus | ΔSpill | ΔVecPk |  ΔIPC"
    );
    let _ = writeln!(
        out,
        "  ----------------------------------+----------------+--------+-------+--------+--------+--------+------"
    );
    for pair in report.pairs.iter().take(limit) {
        let name = if pair.baseline.short_name == pair.candidate.short_name {
            pair.candidate.short_name.clone()
        } else {
            format!(
                "{} -> {}",
                pair.baseline.short_name, pair.candidate.short_name
            )
        };
        let name = trunc_mid(&name, 33);
        let ipc = pair
            .ipc
            .map_or_else(|| "N/A".into(), |v| format!("{:+.2}", v.delta));
        let _ = writeln!(
            out,
            "  {name:33} | {:14} | {:+6} | {:+5} | {:+6} | {:>6} | {:>6} | {ipc:>5}",
            pair.tier.tag(),
            pair.insns.delta,
            pair.fma.delta,
            pair.unfused.delta,
            optional_count(pair.spills),
            optional_count(pair.loop_peak_vec)
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::model::SimdInstruction;
    use super::*;

    #[test]
    fn structured_json_round_trips_stats_and_selected_functions() {
        let mut report = fixture();
        let function = FunctionReport {
            short_name: "kernel".into(),
            full_name: "example::kernel".into(),
            stats: report.stats.clone(),
            pressure: Some(RegisterPressure {
                loop_peak_vec: 3,
                ..Default::default()
            }),
            ..Default::default()
        };
        report.functions.push(function.clone());
        let config = AuditConfig {
            top: Some(1),
            filter: FilterSpec::default().with_width(SimdWidth::W128),
            sym: Some("kernel".into()),
            ..Default::default()
        };
        let json = render_json(&report, &config).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["schema_version"], 1);
        assert_eq!(
            parsed["total_instructions"],
            report.stats.total_instructions()
        );
        assert_eq!(
            parsed["filtered_instructions"],
            function.stats.filtered_instructions(&config.filter)
        );
        assert_eq!(parsed["top_functions"].as_array().unwrap().len(), 1);
        assert_eq!(parsed["top_functions"][0]["pressure"]["loop_peak_vec"], 3);
        assert!(parsed["top_functions"][0]["mca"].is_null());
        let stats: AnalysisStats = serde_json::from_value(parsed["stats"].clone()).unwrap();
        assert_eq!(stats, report.stats);
        assert_eq!(parsed["tensor_axes"][0][1], "128");
    }

    #[test]
    fn diff_text_and_json_show_signed_deltas_and_unavailable_metrics() {
        let mut base = AuditReport::default();
        let mut function = FunctionReport {
            short_name: "kernel".into(),
            full_name: "kernel".into(),
            symbol_origin: SymbolOrigin::Native,
            ..Default::default()
        };
        function.stats.record_instruction(IsaGen::V1, None);
        base.stats = function.stats.clone();
        base.functions.push(function);
        let mut candidate = base.clone();
        candidate.functions[0]
            .stats
            .record_instruction(IsaGen::V3, None);
        candidate.stats = candidate.functions[0].stats.clone();
        let diff = DiffReport::compare(&base, &candidate);
        assert_eq!(diff.pairs.len(), 1);
        let config = AuditConfig {
            top: Some(1),
            diff: true,
            ..Default::default()
        };
        let text = render_diff(&diff, &config).unwrap();
        for expected in [
            "Binary Delta",
            "insns +1 (1 -> 2)",
            "Top 1 Matched Functions",
            "ΔInsns",
            "ΔFMA",
            "ΔUnfus",
            "ΔSpill",
            "ΔVecPk",
            "ΔIPC",
            "[T1:name]",
            "N/A",
        ] {
            assert!(text.contains(expected), "{expected}: {text}");
        }
        let json = serde_json::to_string(&diff).unwrap();
        let decoded: DiffReport = serde_json::from_str(&json).unwrap();
        assert_eq!(decoded, diff);
    }

    fn fixture() -> AuditReport {
        let mut r = AuditReport::default();
        for (w, op, mem, isa, precision) in [
            (
                SimdWidth::Scalar,
                OpClass::FpArith,
                MemMode::RegOnly,
                IsaGen::V3,
                Some(FpPrecision::F32),
            ),
            (
                SimdWidth::W128,
                OpClass::FpArith,
                MemMode::MemLoad,
                IsaGen::V3,
                Some(FpPrecision::F32),
            ),
            (
                SimdWidth::W128,
                OpClass::FpArith,
                MemMode::RegOnly,
                IsaGen::V3,
                Some(FpPrecision::F64),
            ),
            (
                SimdWidth::W128,
                OpClass::ZeroIdiom,
                MemMode::RegOnly,
                IsaGen::V3,
                None,
            ),
        ] {
            r.stats.record_instruction(
                isa,
                Some(SimdInstruction {
                    width: w,
                    op,
                    mem,
                    enc: Encoding::Vex,
                    precision,
                }),
            );
        }
        for _ in 0..6 {
            r.stats.record_instruction(IsaGen::V1, None);
        }
        r
    }
    #[test]
    fn dual_denominators_and_marginals_are_exact() {
        let r = fixture();
        let c = AuditConfig {
            filter: FilterSpec::default().with_op(OpClass::FpArith),
            ..AuditConfig::default()
        };
        let out = render_report(&r, &c).unwrap();
        assert!(out.contains("matched 3 (30.000% of binary)"));
        assert!(out.contains("2 (66.67% of filt | 20.000% of all) [fp=2, int=0, logic=0, zero=0"));
        assert!(out.contains("Packed:Scalar = 2:1 (2.00:1) | lane-weighted ops=7"));
        assert_eq!(
            percentages(0, 0, 0, true),
            "(0.00% of filt | 0.000% of all)"
        );
        let c = AuditConfig {
            filter: FilterSpec::default().with_op(OpClass::ZeroIdiom).no_zero(),
            ..c
        };
        assert!(render_report(&r, &c).unwrap().contains("matched 0"));
    }
    #[test]
    fn all_ordered_matrices_preserve_joint_filtered_row_totals() {
        let r = fixture();
        let axes = [
            MatrixAxis::Width,
            MatrixAxis::Op,
            MatrixAxis::Mem,
            MatrixAxis::Enc,
        ];
        let f = FilterSpec::default()
            .with_isa(IsaGen::V3)
            .with_op(OpClass::FpArith)
            .with_mem(MemMode::RegOnly);
        for a in axes {
            for b in axes {
                if a == b {
                    continue;
                }
                let mut out = String::new();
                render_matrix(&mut out, &r.stats.simd, f, a, b, true).unwrap();
                let mut sum = 0;
                for line in out
                    .lines()
                    .filter(|l| l.contains('|') && !l.contains("TOTAL"))
                {
                    let cells: Vec<_> = line.split('|').collect();
                    let row: u64 = cells[1]
                        .split_whitespace()
                        .map(|n| n.parse::<u64>().unwrap())
                        .sum();
                    assert_eq!(row, cells[2].trim().parse::<u64>().unwrap());
                    sum += row;
                }
                assert_eq!(sum, 2, "{out}");
            }
        }
        let mut out = String::new();
        render_matrix(
            &mut out,
            &r.stats.simd,
            f,
            MatrixAxis::Width,
            MatrixAxis::Op,
            true,
        )
        .unwrap();
        assert!(out.contains("128          |           1 |            1"));
        assert!(!out.contains("zero"));
    }
    #[test]
    fn symbols_and_crate_prefix_filter_before_aggregation() {
        let mut r = fixture();
        r.functions = vec![FunctionReport {
            raw_name: "Game.Transform:Update".into(),
            full_name: "Game.Transform:Update".into(),
            short_name: "Game.Transform:Update".into(),
            crate_or_ns: "Game".into(),
            stats: r.stats.clone(),
            ..FunctionReport::default()
        }];
        let c = AuditConfig {
            sym: Some("Transform".into()),
            crate_prefix: Some("Game".into()),
            ..AuditConfig::default()
        };
        assert!(render_report(&r, &c).unwrap().contains("matched 10"));
        let c = AuditConfig {
            crate_prefix: Some("Other".into()),
            ..c
        };
        assert!(render_report(&r, &c).unwrap().contains("matched 0"));
    }

    fn function(
        name: &str,
        namespace: &str,
        total: u64,
        packed: u64,
        scalar: u64,
        encoding: Encoding,
        isa: IsaGen,
    ) -> FunctionReport {
        let mut f = FunctionReport {
            raw_name: name.into(),
            full_name: name.into(),
            short_name: name.into(),
            crate_or_ns: namespace.into(),
            symbol_origin: SymbolOrigin::Native,
            ..FunctionReport::default()
        };
        for (width, count) in [(SimdWidth::W128, packed), (SimdWidth::Scalar, scalar)] {
            for _ in 0..count {
                f.stats.record_instruction(
                    isa,
                    Some(SimdInstruction {
                        width,
                        op: OpClass::FpArith,
                        mem: MemMode::RegOnly,
                        enc: encoding,
                        precision: Some(FpPrecision::F32),
                    }),
                );
            }
        }
        for _ in packed + scalar..total {
            f.stats.record_instruction(IsaGen::V1, None);
        }
        f
    }

    fn report_from(functions: Vec<FunctionReport>) -> AuditReport {
        let mut report = AuditReport {
            abi: CallAbi::Win64,
            functions,
            ..AuditReport::default()
        };
        for f in &report.functions {
            report.stats.merge(&f.stats);
        }
        report
    }

    fn ranking_fixture() -> AuditReport {
        let mut a = function("alpha", "A", 20, 2, 3, Encoding::Vex, IsaGen::V3);
        a.stats.fma.scalar = 1;
        a.stats.unfused.windowed = [1, 2, 0, 0];
        a.stats.hazards.sse_avx_hazards = 1;
        a.pressure = Some(RegisterPressure {
            peak_vec: 6,
            loop_peak_vec: 5,
            direct_spills: 2,
            folded_spills: 3,
            nv_xmm_used: 2,
            ..RegisterPressure::default()
        });
        let mut b = function("beta", "B", 15, 3, 0, Encoding::Legacy, IsaGen::V2);
        b.stats.fma.w128 = 2;
        b.stats.unfused.windowed = [0, 0, 0, 6];
        b.stats.hazards.horiz_ops = 6;
        b.pressure = Some(RegisterPressure {
            peak_vec: 9,
            loop_peak_vec: 8,
            direct_spills: 1,
            ..RegisterPressure::default()
        });
        let mut c = function("gamma", "C", 10, 0, 4, Encoding::Legacy, IsaGen::V1);
        c.stats.unfused.windowed = [0, 0, 4, 0];
        c.stats.hazards.sse_avx_hazards = 1;
        c.stats.hazards.horiz_ops = 1;
        c.stats.hazards.div_sqrt = 1;
        c.pressure = Some(RegisterPressure {
            peak_vec: 3,
            loop_peak_vec: 1,
            direct_spills: 9,
            folded_spills: 5,
            ..RegisterPressure::default()
        });
        report_from(vec![a, b, c])
    }

    #[test]
    fn mca_columns_and_commands_follow_displayed_rows() {
        let mut report = ranking_fixture();
        report.image_base = 0x1000;
        report.binary = "sample.asm".into();
        for (i, f) in report.functions.iter_mut().enumerate() {
            f.start_va = 0x1000 + (i as u64) * 0x10;
            f.symbol_origin = SymbolOrigin::RyuJit;
        }
        report.functions[1].mca = Some(super::super::model::McaMetrics {
            mcpu: "znver2".into(),
            ipc: 2.25,
            block_rthroughput: 1.5,
            total_uops: 30,
            bottleneck: Some("FPU0".into()),
        });
        let config = AuditConfig {
            top: Some(2),
            pressure: true,
            mca: true,
            print_asm_cmds: true,
            ..AuditConfig::default()
        };
        let out = render_report(&report, &config).unwrap();
        assert_eq!(ranked_names(&out), ["beta", "alpha"]);
        assert!(out.contains("Bottleneck (znver2)"), "{out}");
        let row = |name| {
            out.lines()
                .find(|line| line.trim_start().starts_with('#') && line.contains(name))
                .unwrap()
        };
        assert!(row("beta").contains("2.25 |  1.50 | FPU0"), "{out}");
        assert!(row("alpha").ends_with("N/A |   N/A | N/A"), "{out}");
        assert!(!out.contains("--inspect 0x20"), "{out}");
        let b = out.find("--inspect 0x10").unwrap();
        let a = out.find("--inspect 0x0").unwrap();
        assert!(b < a, "{out}");
    }

    fn ranked_names(out: &str) -> Vec<&str> {
        out.lines()
            .filter_map(|line| {
                let (rank, name) = line.trim_start().strip_prefix('#')?.split_once(' ')?;
                rank.parse::<usize>().ok()?;
                Some(name.split_once('|')?.0.trim())
            })
            .collect()
    }

    #[test]
    fn all_sort_keys_rank_by_their_respective_metrics() {
        let report = ranking_fixture();
        let isa_v1 = FilterSpec::default().with_isa(IsaGen::V1);
        for (key, expected) in [
            (SortKey::Insns, ["alpha", "beta", "gamma"]),
            // ISA-only matching includes the scalar, non-SIMD instructions.
            (SortKey::Filtered, ["alpha", "beta", "gamma"]),
            (SortKey::PackedFp, ["beta", "alpha", "gamma"]),
            (SortKey::Fma, ["beta", "alpha", "gamma"]),
            (SortKey::Unfused, ["beta", "gamma", "alpha"]),
            (SortKey::Spills, ["gamma", "alpha", "beta"]),
            (SortKey::Pressure, ["beta", "alpha", "gamma"]),
            (SortKey::Vex, ["alpha", "beta", "gamma"]),
            (SortKey::Legacy, ["gamma", "beta", "alpha"]),
            (SortKey::Hazards, ["gamma", "beta", "alpha"]),
        ] {
            let config = AuditConfig {
                top: Some(3),
                sort: Some(key),
                filter: isa_v1,
                ..AuditConfig::default()
            };
            let out = render_report(&report, &config).unwrap();
            assert_eq!(ranked_names(&out), expected, "{key:?}: {out}");
        }
        // Explicit filtered without a SIMD or ISA constraint counts all
        // instructions, rather than only entries in the SIMD tensor.
        let config = AuditConfig {
            top: Some(2),
            sort: Some(SortKey::Filtered),
            ..AuditConfig::default()
        };
        assert_eq!(
            ranked_names(&render_report(&report, &config).unwrap()),
            ["alpha", "beta"]
        );
        // The default ordering changes only for active instruction filters.
        let config = AuditConfig {
            sort: None,
            ..config
        };
        assert_eq!(
            ranked_names(&render_report(&report, &config).unwrap()),
            ["beta", "alpha"]
        );
        let config = AuditConfig {
            filter: isa_v1,
            ..config
        };
        assert_eq!(
            ranked_names(&render_report(&report, &config).unwrap()),
            ["alpha", "beta"]
        );
        let config = AuditConfig {
            filter: FilterSpec::default().packed(),
            ..config
        };
        assert_eq!(
            ranked_names(&render_report(&report, &config).unwrap()),
            ["beta", "alpha"]
        );
    }

    #[test]
    fn pressure_only_shows_five_rows_and_keeps_unknown_metrics_distinct() {
        let mut report = ranking_fixture();
        report.functions[0].pressure = None;
        report.functions.extend((0..4).map(|i| {
            let mut f = FunctionReport {
                short_name: format!("empty{i}"),
                ..FunctionReport::default()
            };
            f.pressure = Some(RegisterPressure::default());
            f
        }));
        let config = AuditConfig {
            pressure: true,
            ..AuditConfig::default()
        };
        let out = render_report(&report, &config).unwrap();
        assert!(out.contains("Top 5 Functions"));
        assert_eq!(ranked_names(&out).len(), 5);
        assert!(out.contains("VecPk(Lp) | Spills(F) | NV-XMM"));
        let cells = |name| {
            out.lines()
                .find(|l| l.trim_start().starts_with('#') && l.contains(name))
                .unwrap()
                .split('|')
                .map(str::trim)
                .skip(4)
                .collect::<Vec<_>>()
        };
        assert_eq!(cells("beta"), ["9/16(8)", "1(0)", "0/10"]);
        assert_eq!(cells("gamma"), ["3/16(1)", "9(5)", "0/10"]);
        assert_eq!(cells("alpha"), ["N/A", "N/A", "N/A"]);
        assert!(out.contains("spills=N/A"));

        // Verify vertical pipe alignment between --top header and every data row.
        let top_lines: Vec<_> = out
            .split_once("Top 5 Functions:")
            .unwrap()
            .1
            .lines()
            .skip(1)
            .collect();
        let pipe_cols = |line: &str| {
            line.chars()
                .enumerate()
                .filter_map(|(i, c)| (c == '|').then_some(i))
                .collect::<Vec<_>>()
        };
        let header_pipes = pipe_cols(top_lines[0]);
        assert!(!header_pipes.is_empty());
        for row in top_lines.iter().skip(2).filter(|l| !l.trim().is_empty()) {
            assert_eq!(pipe_cols(row), header_pipes, "misaligned row: {row}");
        }

        let config = AuditConfig {
            top: Some(7),
            sort: Some(SortKey::Spills),
            ..config
        };
        assert_eq!(
            ranked_names(&render_report(&report, &config).unwrap()).last(),
            Some(&"alpha")
        );
        let mut out = String::new();
        render_pressure(
            &mut out,
            report.functions[1].pressure.as_ref(),
            &report.functions[1].stats,
            CallAbi::Unknown,
        );
        assert!(out.ends_with("   N/A"));
        out.clear();
        render_pressure(
            &mut out,
            report.functions[1].pressure.as_ref(),
            &report.functions[1].stats,
            CallAbi::SysV,
        );
        assert!(out.ends_with("     0"));
        // EVEX usage selects 32-register architectural capacity.
        let mut evex_stats = AnalysisStats::default();
        evex_stats.record_instruction(
            IsaGen::V4,
            Some(SimdInstruction {
                width: SimdWidth::W512,
                op: OpClass::FpArith,
                mem: MemMode::RegOnly,
                enc: Encoding::Evex,
                precision: Some(FpPrecision::F32),
            }),
        );
        out.clear();
        render_pressure(
            &mut out,
            report.functions[1].pressure.as_ref(),
            &evex_stats,
            CallAbi::Win64,
        );
        assert!(out.contains("9/32(8)"), "{out}");
    }

    #[test]
    fn namespace_rollup_aggregates_whole_functions_and_orders_ties() {
        let mut report = ranking_fixture();
        let mut second_a = function("alpha2", "A", 5, 1, 0, Encoding::Legacy, IsaGen::V2);
        second_a.pressure = Some(RegisterPressure {
            direct_spills: 2,
            folded_spills: 1,
            ..RegisterPressure::default()
        });
        report.stats.merge(&second_a.stats);
        report.functions.push(second_a);
        report.functions[2].pressure = None;
        let config = AuditConfig {
            by_crate: true,
            filter: FilterSpec::default().with_isa(IsaGen::V2),
            ..AuditConfig::default()
        };
        let out = render_report(&report, &config).unwrap();
        let table = out.split_once("Per-Crate / Namespace Rollup:").unwrap().1;
        let rows: Vec<Vec<_>> = table
            .lines()
            .skip(3)
            .map(|line| line.split('|').map(str::trim).collect())
            .collect();
        assert_eq!(
            rows,
            [
                vec!["A", "25", "3", "5", "1", "8"],
                vec!["B", "15", "3", "0", "3", "1"],
                vec!["C", "10", "0", "0", "4", "N/A"],
            ]
        );
        assert!(!out.contains("Top "));
    }

    #[test]
    fn resolved_names_filter_every_view_and_inferred_prefix_survives_truncation() {
        let mut report = ranking_fixture();
        let inferred = &mut report.functions[0];
        inferred.raw_name = "_opaque_mangled".into();
        inferred.full_name = "~Game::éééééééééééééééééééééééééééééé::Transform::Update()".into();
        inferred.short_name = "~Game::éééééééééééééééééééééééééééééé::Transform::Update".into();
        inferred.crate_or_ns = "Game".into();
        inferred.symbol_origin = SymbolOrigin::DbgHelp;
        report.functions[1].crate_or_ns = "Game".into();
        let config = AuditConfig {
            top: Some(10),
            by_crate: true,
            pressure: true,
            crate_prefix: Some("Gam".into()),
            ..AuditConfig::default()
        };
        for pattern in [
            "^Game::.*Update$",
            "^Game::.*Update\\(\\)$",
            "_opaque_mangled",
        ] {
            let config = AuditConfig {
                sym: Some(pattern.into()),
                ..config.clone()
            };
            let out = render_report(&report, &config).unwrap();
            assert!(out.contains("matched 20 (44.444% of binary)"));
            assert!(out.contains("Selected functions : 1 (20 instructions"));
            assert!(out.contains("spills=2 direct + 3 folded"));
            assert!(out.contains("Top 1 Functions"));
            let names = ranked_names(&out);
            assert_eq!(names.len(), 1);
            assert_eq!(names[0].chars().count(), 34);
            assert!(names[0].starts_with("~Game::"));
            assert!(names[0].contains("..."));
            assert!(names[0].ends_with("::Update"));
            let row = out
                .lines()
                .find(|line| line.starts_with("  Game "))
                .unwrap();
            assert_eq!(
                row.split('|').map(str::trim).collect::<Vec<_>>(),
                ["Game", "20", "2", "5", "0", "5"]
            );
            assert!(!out.contains("beta"));
            assert!(!out.contains("gamma"));
        }
        let config = AuditConfig {
            sym: Some("^Game::".into()),
            crate_prefix: Some("B".into()),
            ..config
        };
        let out = render_report(&report, &config).unwrap();
        assert!(out.contains("matched 0"));
        assert!(out.contains("Top 0 Functions"));
        assert!(ranked_names(&out).is_empty());

        // Header shows + dbghelp=... when active and --by-crate truncates long namespaces.
        let mut long_ns = ranking_fixture();
        long_ns.functions[0].crate_or_ns = "VeryLongNamespaceIdentifier".into();
        let cfg_auto = AuditConfig {
            by_crate: true,
            dbghelp: Some(DbgHelpConfig::Auto),
            ..AuditConfig::default()
        };
        let out_auto = render_report(&long_ns, &cfg_auto).unwrap();
        assert!(out_auto.contains("+ dbghelp=auto) ==="), "{out_auto}");
        let crate_lines: Vec<_> = out_auto
            .split_once("Per-Crate / Namespace Rollup:")
            .unwrap()
            .1
            .lines()
            .skip(1)
            .collect();
        let header_pipes: Vec<_> = crate_lines[0]
            .chars()
            .enumerate()
            .filter_map(|(i, c)| (c == '|').then_some(i))
            .collect();
        for row in crate_lines.iter().skip(2).filter(|l| !l.trim().is_empty()) {
            let row_pipes: Vec<_> = row
                .chars()
                .enumerate()
                .filter_map(|(i, c)| (c == '|').then_some(i))
                .collect();
            assert_eq!(row_pipes, header_pipes, "misaligned crate row: {row}");
        }
        let cfg_explicit = AuditConfig {
            dbghelp: Some(DbgHelpConfig::Explicit("C:\\tools\\proxy.dll".into())),
            ..AuditConfig::default()
        };
        let out_explicit = render_report(&long_ns, &cfg_explicit).unwrap();
        assert!(
            out_explicit.contains("+ dbghelp=C:\\tools\\proxy.dll) ==="),
            "{out_explicit}"
        );
    }
}
