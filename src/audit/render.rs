use super::inspect::{AnnotationTag, InspectDocument, InspectRole};
use super::model::diff::{CountDelta, DiffReport, MatchTier};
use super::model::{
    AnalysisStats, AuditConfig, AuditReport, BinaryFormat, CallAbi, DbgHelpConfig, Encoding,
    FilterSpec, FpPrecision, FunctionReport, IsaGen, MatrixAxis, MemMode, OpClass,
    RegisterPressure, SimdAggregate, SimdWidth, SortKey, SymbolOrigin,
};
use super::presentation::{
    ActionTarget, Document, FunctionTarget, Layout, Style, has_terminal_controls, safe_block,
    safe_inline, text_width, truncate_middle,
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
    out: &mut Document<'_>,
    simd: &SimdAggregate,
    f: FilterSpec,
    (a, b): (MatrixAxis, MatrixAxis),
    active: bool,
    layout: Layout,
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
    let _ = out.write_char('\n');
    let (a_name, b_name) = (axis_name(a), axis_name(b));
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        &format!("  2D Cross-Tab Matrix ({a_name},{b_name}): [{slice}]"),
    );
    let rows: Vec<_> = labels(a)
        .iter()
        .enumerate()
        .filter_map(|(i, label)| {
            let row = restrict(f, a, i)?;
            let mut counts = [0; 7];
            for (k, (j, _)) in columns.iter().enumerate() {
                counts[k] = axis_count(simd, row, b, *j);
            }
            Some((label, counts, counts.iter().sum::<u64>()))
        })
        .collect();
    let min_cell = rows
        .iter()
        .map(|(_, _, n)| n.checked_ilog10().unwrap_or(0) as usize + 2)
        .max()
        .unwrap_or(0)
        .max(columns.iter().map(|(_, s)| s.len() + 1).max().unwrap_or(0))
        .max("TOTAL".len());
    let cell_width = (layout.width.saturating_sub(19) / (columns.len() + 1)).min(12.max(min_cell));
    if cell_width >= min_cell {
        let axes = format!("{a_name}\\{b_name}");
        out.span(Style::Label, None, format_args!("  {axes:<12} |"));
        for (_, label) in &columns {
            out.span(Style::Label, None, format_args!("{label:>cell_width$}"));
        }
        out.span(
            Style::Label,
            None,
            format_args!(" | {:>cell_width$}", "TOTAL"),
        );
        let _ = out.write_char('\n');
        // Match the visible width of the header, without extra table cells.
        // The narrow stacked representation has no shared column header.
        out.span(
            Style::Muted,
            None,
            format_args!("  {}\n", "-".repeat(17 + cell_width * (columns.len() + 1))),
        );
        for (label, counts, total) in rows {
            out.span(Style::Label, None, format_args!("  {label:<12}"));
            let _ = out.write_str(" |");
            for n in &counts[..columns.len()] {
                out.span(
                    highlight_count(*n, Style::Plain),
                    None,
                    format_args!("{n:>cell_width$}"),
                );
            }
            out.span(
                Style::Emphasis,
                None,
                format_args!(" | {total:>cell_width$}"),
            );
            let _ = out.write_char('\n');
        }
    } else {
        for (label, counts, total) in rows {
            out.span(Style::Label, None, format_args!("  {a_name}={label}"));
            let _ = writeln!(out, " | TOTAL={total}");
            let cells = columns
                .iter()
                .zip(counts)
                .map(|((_, label), count)| format!("{label}={count}"))
                .collect::<Vec<_>>()
                .join("  ");
            if !cells.is_empty() {
                out.wrapped_line(Style::Plain, layout.width, 4, &format!("    {cells}"));
            }
        }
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

fn highlight_count(count: u64, nonzero: Style) -> Style {
    if count == 0 { Style::Muted } else { nonzero }
}

fn name_style(origin: SymbolOrigin) -> Style {
    if origin == SymbolOrigin::DbgHelp {
        Style::Inferred
    } else {
        Style::Plain
    }
}

fn function_name<'a>(short: &'a str, full: &'a str, expanded: bool) -> &'a str {
    if expanded && !full.is_empty() {
        full
    } else {
        short
    }
}

#[derive(Clone, Copy)]
struct Column<'a> {
    label: &'a str,
    width: usize,
}

impl<'a> Column<'a> {
    fn new(label: &'a str, width: usize) -> Self {
        Self {
            label,
            width: width.max(text_width(label)),
        }
    }
}

struct Cell<'text, 'a> {
    value: Cow<'text, str>,
    style: Style,
    action: Option<ActionTarget<'a>>,
}

impl<'text, 'a> Cell<'text, 'a> {
    fn new(value: impl Into<Cow<'text, str>>, style: Style) -> Self {
        Self {
            value: value.into(),
            style,
            action: None,
        }
    }

    fn with_action(mut self, action: Option<ActionTarget<'a>>) -> Self {
        self.action = action;
        self
    }
}

struct Table<'a> {
    layout: Layout,
    name: Column<'a>,
    rank_width: usize,
    columns: Vec<Column<'a>>,
}

impl<'a> Table<'a> {
    fn new(
        layout: Layout,
        label: &'a str,
        preferred_name_width: usize,
        ranks: Option<usize>,
        columns: Vec<Column<'a>>,
    ) -> Self {
        let rank_width = ranks.map_or(0, |n| (n.to_string().len() + 2).max(5));
        let fixed = 2 + rank_width + columns.iter().map(|c| c.width + 3).sum::<usize>();
        let name_width = layout.width.saturating_sub(fixed).min(preferred_name_width);
        Self {
            layout,
            name: Column {
                label,
                width: name_width,
            },
            rank_width,
            columns,
        }
    }

    fn is_stacked(&self) -> bool {
        self.layout.expanded || self.name.width < text_width(self.name.label)
    }

    fn header(&self, out: &mut Document<'_>) {
        if self.is_stacked() {
            return;
        }
        let rank = if self.rank_width != 0 { "#" } else { "" };
        let name = self.name.label;
        let rank_width = self.rank_width;
        let name_width = self.name.width;
        out.span(
            Style::Label,
            None,
            format_args!("  {rank:<rank_width$}{name:<name_width$}"),
        );
        for col in &self.columns {
            let pad = col.width - text_width(col.label);
            out.span(
                Style::Label,
                None,
                format_args!(" | {:pad$}{}", "", col.label),
            );
        }
        let width =
            rank_width + name_width + self.columns.iter().map(|c| c.width + 3).sum::<usize>();
        out.span(
            Style::Muted,
            None,
            format_args!("\n  {}", "-".repeat(width)),
        );
        let _ = out.write_char('\n');
    }

    fn row<'report>(
        &self,
        out: &mut Document<'report>,
        rank: Option<usize>,
        name: Cell<'_, 'report>,
        groups: &[&[Cell<'_, 'report>]],
    ) {
        let cells = groups.iter().copied().flatten();
        debug_assert_eq!(cells.clone().count(), self.columns.len());
        let stacked = self.is_stacked()
            || (name.action.is_some()
                && self.name.width < 24
                && text_width(&name.value) > self.name.width)
            || self
                .columns
                .iter()
                .zip(cells.clone())
                .any(|(col, cell)| text_width(&cell.value) > col.width);
        let _ = out.write_str("  ");
        let mut prefix = 2;
        if let Some(rank) = rank {
            out.span(Style::Emphasis, name.action, format_args!("#{rank}"));
            let rank_width = rank.to_string().len() + 1;
            let pad = if stacked {
                1
            } else {
                self.rank_width - rank_width
            };
            let _ = write!(out, "{:pad$}", "");
            prefix += rank_width + pad;
        }
        if stacked {
            if self.layout.expanded {
                out.wrapped_span(
                    name.style,
                    name.action,
                    self.layout.width,
                    4,
                    prefix,
                    &name.value,
                );
            } else {
                let value = truncate_middle(&name.value, self.layout.width.saturating_sub(prefix));
                out.span(name.style, name.action, format_args!("{value}"));
            }
            self.stacked_cells(out, name.action, groups);
        } else {
            let value = truncate_middle(&name.value, self.name.width);
            out.span(name.style, name.action, format_args!("{value}"));
            let pad = self.name.width - text_width(&value);
            let _ = write!(out, "{:pad$}", "");
            for (col, cell) in self.columns.iter().zip(cells) {
                let pad = col.width - text_width(&cell.value);
                let _ = write!(out, " | {:pad$}", "");
                out.span(cell.style, cell.action, format_args!("{}", cell.value));
            }
        }
        let _ = out.write_char('\n');
    }

    fn stacked_cells<'report>(
        &self,
        out: &mut Document<'report>,
        action: Option<ActionTarget<'report>>,
        groups: &[&[Cell<'_, 'report>]],
    ) {
        if self.layout.expanded
            && let Some(ActionTarget::Inspect(target)) = action
        {
            let _ = out.write_str("\n    ");
            out.span(Style::Muted, action, format_args!("rva={:#x}", target.rva));
        }
        let mut used = 0;
        for (col, cell) in self.columns.iter().zip(groups.iter().copied().flatten()) {
            let value_width = text_width(&cell.value);
            let label_width = text_width(col.label) + 1;
            let width = label_width + value_width;
            if used == 0 || used + width + 3 > self.layout.width {
                let _ = out.write_str("\n    ");
                used = 4;
            } else {
                let _ = out.write_str(" | ");
                used += 3;
            }
            used = out.wrapped_span(
                Style::Label,
                None,
                self.layout.width,
                4,
                used,
                &format!("{}=", col.label),
            );
            used = out.wrapped_span(
                cell.style,
                cell.action,
                self.layout.width,
                4,
                used,
                &cell.value,
            );
        }
    }
}

fn pressure_cells(
    pressure: Option<&RegisterPressure>,
    stats: &AnalysisStats,
    abi: CallAbi,
) -> [Cell<'static, 'static>; 3] {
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
        [
            Cell::new(vec, Style::Plain),
            Cell::new(
                spills,
                if spill_count(p) == 0 {
                    Style::Muted
                } else {
                    Style::Warning
                },
            ),
            Cell::new(nv, Style::Plain),
        ]
    } else {
        std::array::from_fn(|_| Cell::new("N/A", Style::Muted))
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

fn render_top<'a>(
    out: &mut Document<'a>,
    report: &'a AuditReport,
    config: &'a AuditConfig,
    selection: &FunctionFilter<'_>,
    limit: usize,
    layout: Layout,
    failures: &BTreeMap<u64, String>,
) -> Result<(), String> {
    let mut ranked = rank_selected(report, config, selection);
    let matched = ranked.len();
    ranked.truncate(limit);
    let count = ranked.len();
    let sort = effective_sort(config).name();
    let _ = out.write_char('\n');
    out.wrapped_line(
        Style::Muted,
        layout.width,
        4,
        &format!("  Sort: {sort} | Matched functions: {matched}"),
    );
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        &format!("  Top {count} Functions:"),
    );
    let mut cols = vec![
        Column::new("Insns", 6),
        Column::new("PkdFP", 6),
        Column::new("Unfus", 5),
    ];
    if config.pressure {
        cols.extend([
            Column::new("VecPk(Lp)", 9),
            Column::new("Spills(F)", 9),
            Column::new("NV-XMM", 6),
        ]);
    }
    let mcpu = safe_inline(&config.mcpu);
    let bottleneck = format!("Bottleneck ({mcpu})");
    if config.mca {
        cols.extend([
            Column::new("IPC", 5),
            Column::new("RThru", 5),
            Column::new(&bottleneck, 0),
        ]);
    }
    let table = Table::new(
        layout,
        "Function",
        (layout.width / 2).clamp(34, 80),
        Some(count),
        cols,
    );
    table.header(out);
    for (i, function) in ranked.iter().enumerate() {
        let s = &function.stats;
        let target = FunctionTarget::from_va(&report.binary, function.start_va, report.image_base);
        let name = function_name(&function.short_name, &function.full_name, layout.expanded);
        let name = Cell::new(safe_inline(name), name_style(function.symbol_origin))
            .with_action(target.map(ActionTarget::Inspect));
        let packed = s.fp_precision.packed();
        let unfused = s.unfused.windowed_total();
        let basic = [
            Cell::new(s.total_instructions().to_string(), Style::Plain),
            Cell::new(packed.to_string(), highlight_count(packed, Style::Positive)),
            Cell::new(
                unfused.to_string(),
                highlight_count(unfused, Style::Warning),
            ),
        ];
        let pressure = config
            .pressure
            .then(|| pressure_cells(function.pressure.as_ref(), s, report.abi));
        let mca = config.mca.then(|| {
            mca_cells(
                function,
                config,
                target,
                failures.contains_key(&function.start_va),
            )
        });
        table.row(
            out,
            Some(i + 1),
            name,
            &[
                &basic,
                pressure.as_ref().map_or(&[], <[_; 3]>::as_slice),
                mca.as_ref().map_or(&[], <[_; 3]>::as_slice),
            ],
        );
    }
    if config.mca {
        out.wrapped_line(Style::Muted, layout.width, 4, "  MCA estimates use a static LLVM scheduling model; modeled dispatch width is not measured hardware capacity.");
        for (i, function) in ranked.iter().enumerate() {
            if let Some(metrics) = function.mca.as_ref().filter(|metrics| {
                !failures.contains_key(&function.start_va)
                    && metrics.mcpu == config.mcpu
                    && config
                        .mca_dispatch_width
                        .is_none_or(|width| metrics.dispatch_width == Some(width))
            }) {
                let region = metrics.region_rva.map_or_else(
                    || "unknown region".into(),
                    |rva| {
                        format!(
                            "{} RVA {rva:#x}",
                            if metrics.region_is_loop == Some(true) {
                                "loop"
                            } else {
                                "region"
                            }
                        )
                    },
                );
                let width = metrics
                    .dispatch_width
                    .map_or_else(|| "N/A".into(), |width| width.to_string());
                out.wrapped_line(
                    Style::Muted,
                    layout.width,
                    4,
                    &format!(
                        "  Rank {}: {region}, dispatch width {width}, total uOps {}",
                        i + 1,
                        metrics.total_uops
                    ),
                );
            }
        }
    }
    if config.print_asm_cmds {
        render_asm_commands(out, report, config, &ranked)?;
    }
    Ok(())
}

fn mca_cells<'a>(
    function: &'a FunctionReport,
    config: &'a AuditConfig,
    target: Option<FunctionTarget<'a>>,
    failed: bool,
) -> [Cell<'a, 'a>; 3] {
    if failed {
        return std::array::from_fn(|_| Cell::new("ERR", Style::Warning));
    }
    let Some(metrics) = function.mca.as_ref().filter(|m| {
        m.mcpu == config.mcpu
            && config
                .mca_dispatch_width
                .is_none_or(|width| m.dispatch_width == Some(width))
    }) else {
        return std::array::from_fn(|_| Cell::new("N/A", Style::Muted));
    };
    let action = target.map(|function| ActionTarget::McaDetail {
        function,
        mcpu: &config.mcpu,
    });
    [
        Cell::new(format!("{:.2}", metrics.ipc), Style::Emphasis).with_action(action),
        Cell::new(format!("{:.1}", metrics.block_rthroughput), Style::Plain).with_action(action),
        Cell::new(
            safe_inline(metrics.bottleneck.as_deref().unwrap_or("N/A")),
            Style::Plain,
        )
        .with_action(action),
    ]
}

fn render_asm_commands(
    out: &mut Document<'_>,
    report: &AuditReport,
    config: &AuditConfig,
    ranked: &[&FunctionReport],
) -> Result<(), String> {
    let dbghelp = match config.dbghelp.as_ref() {
        Some(DbgHelpConfig::Explicit(path)) => Some(path.as_path()),
        _ => None,
    };
    let unsafe_path = [
        Some(report.binary.as_path()),
        config.pdb.as_deref(),
        config.fma_obj.as_deref(),
        dbghelp,
    ]
    .into_iter()
    .flatten()
    .any(|path| has_terminal_controls(&path.to_string_lossy()));
    let unsafe_name = ranked
        .iter()
        .take(3)
        .any(|f| has_terminal_controls(&f.short_name));
    let commands = super::inspect::print_asm_commands(
        &report.binary,
        ranked,
        report.image_base,
        &super::inspect_options(config),
    )?;
    let _ = out.write_char('\n');
    if unsafe_path || unsafe_name || has_terminal_controls(&config.mcpu) {
        // Escaping these controls would print a command with different arguments.
        let _ = writeln!(
            out,
            "  Assembly commands unavailable for arguments containing terminal controls."
        );
    } else {
        let _ = out.write_str(&commands);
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

fn render_by_crate(
    out: &mut Document<'_>,
    report: &AuditReport,
    selection: &FunctionFilter<'_>,
    layout: Layout,
) {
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
    let _ = out.write_char('\n');
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        "  Per-Crate / Namespace Rollup:",
    );
    let table = Table::new(
        layout,
        "Crate / NS",
        16 + (layout.width.saturating_sub(80) / 2).min(48),
        None,
        vec![
            Column::new("Insns", 7),
            Column::new("PackedFP", 8),
            Column::new("VEX", 7),
            Column::new("Legacy", 7),
            Column::new("Spills", 6),
        ],
    );
    table.header(out);
    for (name, row) in rows {
        table.row(
            out,
            None,
            Cell::new(safe_inline(name), Style::Emphasis),
            &[&[
                Cell::new(row.insns.to_string(), Style::Plain),
                Cell::new(
                    row.packed_fp.to_string(),
                    if row.packed_fp == 0 {
                        Style::Muted
                    } else {
                        Style::Positive
                    },
                ),
                Cell::new(row.vex.to_string(), Style::Plain),
                Cell::new(row.legacy.to_string(), Style::Plain),
                if row.missing_pressure {
                    Cell::new("N/A", Style::Muted)
                } else {
                    Cell::new(
                        row.spills.to_string(),
                        if row.spills == 0 {
                            Style::Muted
                        } else {
                            Style::Warning
                        },
                    )
                },
            ]],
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

fn summary_metric(out: &mut Document<'_>, layout: Layout, label: &str, style: Style, value: &str) {
    let prefix = format!("  {label:<19}: ");
    if text_width(&prefix) + text_width(value) <= layout.width {
        out.span(Style::Label, None, format_args!("{prefix}"));
        out.span(style, None, format_args!("{value}"));
        let _ = out.write_char('\n');
    } else {
        out.wrapped_line(style, layout.width, 4, &format!("  {label}: {value}"));
    }
}

fn report_heading(out: &mut Document<'_>, layout: Layout, subject: &str, detail: &str) {
    if text_width(subject) + text_width(detail) < layout.width {
        out.span(Style::Heading, None, format_args!("{subject}"));
        out.span(Style::Muted, None, format_args!(" {detail}"));
        let _ = out.write_char('\n');
    } else {
        out.wrapped_line(Style::Heading, layout.width, 4, subject);
        out.wrapped_line(Style::Muted, layout.width, 4, &format!("  {detail}"));
    }
}

/// Render the inspector's typed roles directly. Only the producer determines
/// which text represents an annotation; symbol and diagnostic text cannot
/// masquerade as an instruction tag.
pub(super) fn inspection_document<'a>(document: &InspectDocument) -> Document<'a> {
    let mut out = Document::default();
    for (role, text) in document.spans() {
        let style = match role {
            InspectRole::Text | InspectRole::Instruction | InspectRole::ExternalAssembly => {
                Style::Plain
            }
            InspectRole::Heading => Style::Heading,
            InspectRole::Symbol(origin) => name_style(origin),
            InspectRole::BlockLabel | InspectRole::LoopDepth => Style::Label,
            InspectRole::Address | InspectRole::Bytes | InspectRole::Comment => Style::Muted,
            InspectRole::Command => Style::Emphasis,
            InspectRole::Diagnostic | InspectRole::ExternalDiagnostic => Style::Warning,
            InspectRole::Annotation(tag) => match tag {
                AnnotationTag::UnfusedFma
                | AnnotationTag::DivSqrt
                | AnnotationTag::GprVecTransfer
                | AnnotationTag::Spill
                | AnnotationTag::FoldedSpill
                | AnnotationTag::SseAvxHazard => Style::Warning,
                AnnotationTag::Fma3 | AnnotationTag::V3 => Style::Positive,
                AnnotationTag::Evex => Style::Label,
                AnnotationTag::Prologue | AnnotationTag::Epilogue | AnnotationTag::ZeroIdiom => {
                    Style::Muted
                }
            },
        };
        // The producer emits structural separators as separate Text spans.
        // Only explicitly multiline external output can preserve its newlines.
        let safe = if matches!(
            role,
            InspectRole::Text | InspectRole::ExternalAssembly | InspectRole::ExternalDiagnostic
        ) {
            safe_block(text)
        } else {
            safe_inline(text)
        };
        out.span(style, None, format_args!("{safe}"));
    }
    out
}

#[cfg(test)]
pub(super) fn render_report(report: &AuditReport, config: &AuditConfig) -> Result<String, String> {
    report_document(report, config, Layout::from_widths(None, None, None, false))
        .map(|report| report.into_text(false))
}

pub(super) fn report_document<'a>(
    report: &'a AuditReport,
    config: &'a AuditConfig,
    layout: Layout,
) -> Result<Document<'a>, String> {
    report_document_with_mca_failures(report, config, layout, &BTreeMap::new())
}

/// Attempted MCA regions that failed are keyed by this image's exact start VA.
pub(crate) fn report_document_with_mca_failures<'a>(
    report: &'a AuditReport,
    config: &'a AuditConfig,
    layout: Layout,
    failures: &BTreeMap<u64, String>,
) -> Result<Document<'a>, String> {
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
        Some(DbgHelpConfig::Explicit(p)) => {
            format!(" + dbghelp={}", safe_inline(&p.to_string_lossy()))
        }
        None => String::new(),
    };
    let mut out = Document::default();
    report_heading(
        &mut out,
        layout,
        &format!(
            "=== cargo-fma audit: {}",
            safe_inline(&report.binary.to_string_lossy())
        ),
        &format!(
            "({:.2}ms via iced-x86 | {fmt}{dbghelp_suffix}) ===",
            report.decode_ms
        ),
    );
    summary_metric(
        &mut out,
        layout,
        "Total instructions",
        Style::Emphasis,
        &format!(
            "{all} ({} funcs, {:.1} KB .text)",
            report.functions.len(),
            report.text_bytes as f64 / 1024.0
        ),
    );
    if active {
        summary_metric(
            &mut out,
            layout,
            "Active filter",
            Style::Warning,
            &format!(
                "{} -> matched {filtered} ({:.3}% of binary)",
                safe_inline(&filter_description(config)),
                pct(filtered, all)
            ),
        );
    }
    if selected.is_some() {
        summary_metric(
            &mut out,
            layout,
            "Selected functions",
            Style::Emphasis,
            &format!("{functions} ({scope_total} instructions before SIMD/ISA filters)"),
        );
    }
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        "  SIMD width breakdown (non-SIMD instructions excluded):",
    );
    for (i, label) in WIDTHS.iter().enumerate() {
        let Some(row) = restrict(f, MatrixAxis::Width, i) else {
            continue;
        };
        let count = stats.simd.sum(&row);
        if active && count == 0 && matches!(SimdWidth::ALL[i], SimdWidth::W512 | SimdWidth::Mask) {
            continue;
        }
        summary_metric(
            &mut out,
            layout,
            label,
            highlight_count(count, Style::Emphasis),
            &format!("{count} {}", percentages(count, filtered, all, active)),
        );
        if layout.expanded {
            for axis in [MatrixAxis::Op, MatrixAxis::Mem, MatrixAxis::Enc] {
                if axis == MatrixAxis::Op && SimdWidth::ALL[i] == SimdWidth::Mask {
                    continue;
                }
                let detail = labels(axis)
                    .iter()
                    .enumerate()
                    .filter_map(|(j, name)| {
                        let bucket = restrict(row, axis, j)?;
                        let count = stats.simd.sum(&bucket);
                        (axis != MatrixAxis::Op || count != 0).then(|| format!("{name}={count}"))
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                if detail.is_empty() {
                    continue;
                }
                out.wrapped_line(
                    Style::Muted,
                    layout.width,
                    6,
                    &format!("    {}: {detail}", axis_name(axis)),
                );
            }
        }
    }

    // These independent counters have no joint four-axis storage. Report
    // them on the entire selected function scope, never as filtered counts.
    let scope = if selected.is_some() {
        "selected functions"
    } else {
        "whole binary"
    };
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        &format!("  Diagnostics ({scope}; independent of SIMD/ISA filters):"),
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
    summary_metric(
        &mut out,
        layout,
        "True FP Compute",
        Style::Emphasis,
        &format!(
            "Packed:Scalar = {packed}:{scalar} ({ratio}) | lane-weighted ops={lanes} (excl. zero/mov)"
        ),
    );
    let precision = format!(
        "f16={}, f32={}, f64={}, unknown={}",
        fp.precision_total(FpPrecision::F16),
        fp.precision_total(FpPrecision::F32),
        fp.precision_total(FpPrecision::F64),
        fp.unknown_count()
    );
    summary_metric(&mut out, layout, "FP precision", Style::Plain, &precision);
    if layout.expanded {
        for width in [
            SimdWidth::Scalar,
            SimdWidth::W128,
            SimdWidth::W256,
            SimdWidth::W512,
        ] {
            out.wrapped_line(
                Style::Plain,
                layout.width,
                6,
                &format!(
                    "    {}: f16={}, f32={}, f64={}, unknown={}",
                    WIDTH_KEYS[width as usize],
                    fp.count(width, FpPrecision::F16),
                    fp.count(width, FpPrecision::F32),
                    fp.count(width, FpPrecision::F64),
                    fp.unknown_at_width(width),
                ),
            );
        }
    }

    let generations: Vec<_> = IsaGen::ALL
        .iter()
        .enumerate()
        .map(|(i, &v)| format!("{}={:.2}%", ISA[i], pct(stats.isa.count(v), scope_total)))
        .collect();
    let histogram = format!(
        "{}{}",
        generations.join(", "),
        if stats.isa.likely_runtime_dispatch() {
            " [likely runtime CPU dispatch]"
        } else {
            ""
        }
    );
    summary_metric(
        &mut out,
        layout,
        "ISA Generations",
        Style::Plain,
        &histogram,
    );
    let minimum = stats
        .isa
        .effective_minimum_isa()
        .map_or("unknown", |v| ISA[v as usize]);
    summary_metric(
        &mut out,
        layout,
        "Effective minimum ISA (observed)",
        Style::Plain,
        &format!(
            "{minimum}{}",
            if stats.isa.has_extensions() {
                " + ext"
            } else {
                ""
            }
        ),
    );
    let fm = &stats.fma;
    let [scalar, w128, w256, w512] = fm.fma3_by_width;
    let total = fm.fma3_total();
    summary_metric(
        &mut out,
        layout,
        "FMA3 TOTAL",
        highlight_count(total, Style::Positive),
        &format!(
            "{total} ({:.3}%) [scalar={scalar}, 128b={w128}, 256b={w256}, 512b={w512}]",
            pct(total, scope_total)
        ),
    );
    let u = &stats.unfused;
    let total = u.windowed_total();
    summary_metric(
        &mut out,
        layout,
        &format!("Unfused (win={})", config.fma_window),
        highlight_count(total, Style::Warning),
        &format!(
            "windowed={total} (adj={}) [s={}, 128b={}, 256b={}, 512b={}]",
            u.adjacent_total(),
            u.windowed[0],
            u.windowed[1],
            u.windowed[2],
            u.windowed[3]
        ),
    );
    let h = &stats.hazards;
    let spills = if config.needs_pressure_analysis() {
        match spill_totals(selection.functions(report)) {
            Some((direct, folded)) => format!("spills={direct} direct + {folded} folded"),
            None => "spills=N/A".into(),
        }
    } else {
        let spills = stats
            .simd
            .sum(&FilterSpec::default().with_mem(MemMode::StackSpill));
        format!("spills={spills} (SIMD stack accesses)")
    };
    summary_metric(
        &mut out,
        layout,
        "Spills & Hazards",
        highlight_count(h.sse_avx_hazards, Style::Warning),
        &format!("{spills} | SSE<->AVX={}", h.sse_avx_hazards),
    );
    out.wrapped_line(
        Style::Muted, layout.width, 4,
        &format!("    vzeroupper={} | vhadd={} | div/sqrt={} | gather/scatter={} | gpr<->vec={} | fp<->int={}",
            h.vzeroupper, h.horiz_ops, h.div_sqrt, h.gather_scatter, h.gpr_vec_cross, h.fp_int_cross),
    );
    if let Some(axes) = config.matrix {
        render_matrix(&mut out, &stats.simd, f, axes, active, layout)?;
    }
    let top = config.effective_top();
    if (top.is_some() || config.by_crate) && f.is_active() {
        let _ = out.write_char('\n');
        out.wrapped_line(
            Style::Muted, layout.width, 4,
            "  Per-function and namespace columns count whole selected functions (independent of SIMD/ISA filters).",
        );
    }
    if config.by_crate {
        render_by_crate(&mut out, report, &selection, layout);
    }
    if let Some(limit) = top {
        render_top(
            &mut out, report, config, &selection, limit, layout, failures,
        )?;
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
    render_json_value(&document)
}

pub(super) fn render_json_value(value: &impl serde::Serialize) -> Result<String, String> {
    let mut json = serde_json::to_string_pretty(value)
        .map_err(|e| format!("JSON serialization failed: {e}"))?;
    json.push('\n');
    Ok(super::presentation::safe_json(json))
}

fn signed_count(delta: CountDelta) -> String {
    format!(
        "{:+} ({} -> {})",
        delta.delta, delta.baseline, delta.candidate
    )
}

fn delta_style(direction: std::cmp::Ordering, increase_is_positive: bool) -> Style {
    use std::cmp::Ordering::{Equal, Greater};
    if direction == Equal {
        Style::Muted
    } else if (direction == Greater) == increase_is_positive {
        Style::Positive
    } else {
        Style::Negative
    }
}

fn count_delta(delta: Option<CountDelta>, increase_is_positive: bool) -> Cell<'static, 'static> {
    delta.map_or_else(
        || Cell::new("N/A", Style::Muted),
        |d| {
            Cell::new(
                format!("{:+}", d.delta),
                delta_style(d.delta.cmp(&0), increase_is_positive),
            )
        },
    )
}

#[cfg(test)]
pub(super) fn render_diff(report: &DiffReport, config: &AuditConfig) -> Result<String, String> {
    Ok(
        diff_document(report, config, Layout::from_widths(None, None, None, false))
            .into_text(false),
    )
}

pub(super) fn diff_document<'a>(
    report: &'a DiffReport,
    config: &'a AuditConfig,
    layout: Layout,
) -> Document<'a> {
    diff_document_with_mca_failures(report, config, layout, &BTreeMap::new(), &BTreeMap::new())
}

/// Failure addresses belong to their respective images, never to the pair's
/// rank or the other side's address space.
pub(crate) fn diff_document_with_mca_failures<'a>(
    report: &'a DiffReport,
    config: &'a AuditConfig,
    layout: Layout,
    baseline_failures: &BTreeMap<u64, String>,
    candidate_failures: &BTreeMap<u64, String>,
) -> Document<'a> {
    let mut out = Document::default();
    let d = &report.summary;
    report_heading(
        &mut out,
        layout,
        &format!(
            "=== cargo-fma audit --diff: {} -> {}",
            safe_inline(&report.baseline.binary.to_string_lossy()),
            safe_inline(&report.candidate.binary.to_string_lossy())
        ),
        &format!(
            "({:.2}ms via iced-x86) ===",
            report.baseline.decode_ms + report.candidate.decode_ms
        ),
    );
    if let Some(pattern) = &report.symbol_filter {
        out.wrapped_line(
            Style::Muted,
            layout.width,
            2,
            &format!(
                "  Symbol filter: {} (function rows only; summary and CI gates remain binary-wide)",
                safe_inline(pattern)
            ),
        );
    }
    let percent = d
        .text_percent
        .map_or_else(|| "N/A".into(), |v| format!("{v:+.1}%"));
    summary_metric(
        &mut out,
        layout,
        "Binary Delta",
        Style::Emphasis,
        &format!(
            "insns {} | .text {percent} ({})",
            signed_count(d.insns),
            signed_count(d.text_bytes)
        ),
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
    summary_metric(&mut out, layout, "ISA Gen Shift", Style::Plain, &shifts);
    summary_metric(
        &mut out,
        layout,
        "FMA3 / Unfused",
        Style::Emphasis,
        &format!(
            "FMA3 {} | Windowed Unfused {}",
            signed_count(d.fma),
            signed_count(d.unfused)
        ),
    );
    let spills = d.spills.map_or_else(|| "N/A".into(), signed_count);
    summary_metric(
        &mut out,
        layout,
        "Spills & Hazards",
        delta_style(d.hazards.delta.cmp(&0), false),
        &format!(
            "Stack Spills {spills} | SSE<->AVX Hazards {}",
            signed_count(d.hazards)
        ),
    );
    summary_metric(
        &mut out,
        layout,
        "Packed FP Arith",
        delta_style(d.packed_fp.delta.cmp(&0), true),
        &signed_count(d.packed_fp),
    );
    summary_metric(
        &mut out,
        layout,
        "Matches",
        Style::Emphasis,
        &format!(
            "{} | Unmatched baseline={} candidate={}",
            report.pairs.len(),
            report.unmatched_baseline.len(),
            report.unmatched_candidate.len()
        ),
    );
    let limit = config
        .effective_top()
        .unwrap_or(report.pairs.len())
        .min(report.pairs.len());
    let sort = config.diff_sort();
    let _ = out.write_char('\n');
    out.wrapped_line(
        Style::Muted,
        layout.width,
        4,
        &format!("  Sort: {}", sort.name()),
    );
    out.wrapped_line(
        Style::Heading,
        layout.width,
        4,
        &format!("  Top {limit} Matched Functions (3-Tier Stripped Matcher):"),
    );
    let show_packed = layout.expanded || sort == SortKey::PackedFpDelta;
    let mut cols = vec![
        Column::new("Match", 14),
        Column::new("ΔInsns", 6),
        Column::new("ΔFMA", 5),
        Column::new("ΔUnfus", 6),
        Column::new("ΔSpill", 6),
        Column::new("ΔVecPk", 6),
        Column::new("ΔIPC", 5),
    ];
    if show_packed {
        cols.push(Column::new("ΔPkdFP", 6));
    }
    let table = Table::new(
        layout,
        "Function",
        (layout.width / 2).clamp(33, 80),
        None,
        cols,
    );
    table.header(&mut out);
    for pair in report.pairs.iter().take(limit) {
        let old = function_name(
            &pair.baseline.short_name,
            &pair.baseline.full_name,
            layout.expanded,
        );
        let new = function_name(
            &pair.candidate.short_name,
            &pair.candidate.full_name,
            layout.expanded,
        );
        let name = if old == new {
            safe_inline(new)
        } else {
            Cow::Owned(format!("{} -> {}", safe_inline(old), safe_inline(new)))
        };
        let target = FunctionTarget::from_va(
            &report.candidate.binary,
            pair.candidate.start_va,
            report.candidate.image_base,
        );
        let origin = if pair.baseline.symbol_origin == SymbolOrigin::DbgHelp {
            SymbolOrigin::DbgHelp
        } else {
            pair.candidate.symbol_origin
        };
        let name =
            Cell::new(name, name_style(origin)).with_action(target.map(ActionTarget::Inspect));
        let tier = match pair.tier {
            MatchTier::Name => Style::Positive,
            MatchTier::Anchor => Style::Warning,
            MatchTier::CfgConst => Style::Label,
        };
        let failed = config.mca
            && (baseline_failures.contains_key(&pair.baseline.start_va)
                || candidate_failures.contains_key(&pair.candidate.start_va));
        let ipc = if failed {
            Cell::new("ERR", Style::Warning)
        } else {
            pair.ipc.map_or_else(
                || Cell::new("N/A", Style::Muted),
                |v| {
                    Cell::new(
                        format!("{:+.2}", v.delta),
                        delta_style(
                            v.delta
                                .partial_cmp(&0.0)
                                .unwrap_or(std::cmp::Ordering::Equal),
                            true,
                        ),
                    )
                    .with_action(target.filter(|_| config.mca).map(
                        |function| ActionTarget::McaDetail {
                            function,
                            mcpu: &config.mcpu,
                        },
                    ))
                },
            )
        };
        let cells = [
            Cell::new(pair.tier.tag(), tier),
            count_delta(Some(pair.insns), false),
            count_delta(Some(pair.fma), true),
            count_delta(Some(pair.unfused), false),
            count_delta(pair.spills, false),
            count_delta(pair.loop_peak_vec, false),
            ipc,
        ];
        let packed = show_packed.then(|| count_delta(Some(pair.packed_fp), true));
        table.row(&mut out, None, name, &[&cells, packed.as_slice()]);
    }
    if report.symbol_filter.is_some() || layout.expanded {
        for pair in report.pairs.iter().take(limit) {
            let count = |value: Option<super::model::diff::CountDelta>| {
                value.map_or_else(
                    || "N/A".into(),
                    |v| format!("{} -> {} ({:+})", v.baseline, v.candidate, v.delta),
                )
            };
            let float = |value: Option<super::model::diff::FloatDelta>| {
                value.map_or_else(
                    || "N/A".into(),
                    |v| format!("{:.2} -> {:.2} ({:+.2})", v.baseline, v.candidate, v.delta),
                )
            };
            out.wrapped_line(
                Style::Heading,
                layout.width,
                2,
                &format!("  {}", safe_inline(&pair.candidate.short_name)),
            );
            out.wrapped_line(
                Style::Plain,
                layout.width,
                4,
                &format!(
                    "    Instructions: {} | GPR<->VEC: {}",
                    count(Some(pair.insns)),
                    count(pair.gpr_vec_cross)
                ),
            );
            out.wrapped_line(
                Style::Plain,
                layout.width,
                4,
                &format!(
                    "    Direct spills: {} | Folded spills: {}",
                    count(pair.direct_spills),
                    count(pair.folded_spills)
                ),
            );
            if config.mca {
                let region = |m: Option<&super::model::McaMetrics>| {
                    m.map_or_else(
                        || "N/A".into(),
                        |m| {
                            let rva = m
                                .region_rva
                                .map_or_else(|| "unknown".into(), |rva| format!("{rva:#x}"));
                            let width = m
                                .dispatch_width
                                .map_or_else(|| "unknown".into(), |w| w.to_string());
                            format!(
                                "{} RVA {rva}, width {width}",
                                if m.region_is_loop == Some(true) {
                                    "loop"
                                } else {
                                    "region"
                                }
                            )
                        },
                    )
                };
                if baseline_failures.contains_key(&pair.baseline.start_va)
                    || candidate_failures.contains_key(&pair.candidate.start_va)
                {
                    out.wrapped_line(
                        Style::Warning,
                        layout.width,
                        4,
                        "    MCA delta: ERR (one or both regions failed)",
                    );
                    continue;
                }
                out.wrapped_line(
                    Style::Plain,
                    layout.width,
                    4,
                    &format!(
                        "    MCA IPC: {} | Total uOps: {} | Block RThroughput: {}",
                        float(pair.ipc),
                        count(pair.total_uops),
                        float(pair.block_rthroughput)
                    ),
                );
                out.wrapped_line(
                    Style::Muted,
                    layout.width,
                    4,
                    &format!(
                        "    Modeled: {} -> {}",
                        region(pair.baseline_mca.as_ref()),
                        region(pair.candidate_mca.as_ref())
                    ),
                );
            }
        }
        if report.symbol_filter.is_some() {
            for (label, functions, base) in [
                (
                    "Unmatched baseline",
                    &report.unmatched_baseline,
                    report.baseline.image_base,
                ),
                (
                    "Unmatched candidate",
                    &report.unmatched_candidate,
                    report.candidate.image_base,
                ),
            ] {
                for function in functions {
                    let rva = function
                        .start_va
                        .checked_sub(base)
                        .map_or_else(|| "N/A".into(), |rva| format!("{rva:#x}"));
                    out.wrapped_line(
                        Style::Muted,
                        layout.width,
                        4,
                        &format!(
                            "  {label}: {} (RVA {rva})",
                            safe_inline(&function.short_name)
                        ),
                    );
                }
            }
        }
    }
    out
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
        let mut base = AuditReport {
            binary: "old.asm".into(),
            image_base: 0x1000,
            ..Default::default()
        };
        let mut function = FunctionReport {
            start_va: 0x1010,
            short_name: "kernel".into(),
            full_name: "kernel".into(),
            symbol_origin: SymbolOrigin::Native,
            ..Default::default()
        };
        function.stats.record_instruction(IsaGen::V1, None);
        base.stats = function.stats.clone();
        base.functions.push(function);
        let mut candidate = base.clone();
        candidate.binary = "candidate.asm".into();
        candidate.image_base = 0x2000;
        candidate.functions[0].start_va = 0x1_0000_2030;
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
        let expanded = diff_document(
            &diff,
            &config,
            Layout::from_widths(Some(75), None, None, true),
        );
        let target = FunctionTarget {
            binary: &candidate.binary,
            rva: 0x1_0000_0030,
        };
        assert!(expanded.spans().any(
            |span| span.text == "kernel" && span.action == Some(ActionTarget::Inspect(target))
        ));
        let expanded = expanded.into_text(false);
        assert!(expanded.contains("rva=0x100000030"));
        assert!(expanded.contains("Sort: fma-delta"));
    }

    #[test]
    fn narrow_text_keeps_counts_and_expanded_precision_keeps_its_scope() {
        let mut report = ranking_fixture();
        report.stats.fp_precision.record(SimdWidth::W512, None);
        let config = AuditConfig {
            top: Some(1),
            matrix: Some((MatrixAxis::Width, MatrixAxis::Op)),
            by_crate: true,
            filter: FilterSpec::default().with_width(SimdWidth::W256),
            ..Default::default()
        };
        let narrow = report_document(
            &report,
            &config,
            Layout::from_widths(Some(40), None, None, false),
        )
        .unwrap()
        .into_text(false);
        assert!(
            narrow.lines().all(|line| text_width(line) <= 40),
            "{narrow}"
        );
        assert!(narrow.contains("Sort: filtered"));
        assert!(narrow.contains("Matched functions: 3"));
        assert!(narrow.contains("width=256 | TOTAL="));
        assert!(narrow.contains("PackedFP="));
        assert!(narrow.contains("Unfus"));
        assert!(!narrow.contains("512: f16="));
        let expanded = report_document(
            &report,
            &config,
            Layout::from_widths(Some(100), None, None, true),
        )
        .unwrap()
        .into_text(false);
        assert!(expanded.contains("Diagnostics (whole binary; independent of SIMD/ISA filters)"));
        assert!(expanded.contains("512: f16=0, f32=0, f64=0, unknown=1"));
    }

    #[test]
    fn terminal_columns_hold_for_long_paths_names_and_actionable_metrics() {
        let filename = format!("{}.exe", "p".repeat(64));
        assert_eq!(filename.len(), 68);
        let name = format!(
            "~crate::{}::<{}  const N: usize>",
            "x".repeat(135),
            "⌚界".repeat(34)
        );
        let metric = "⌚界".repeat(63);
        let mut report = ranking_fixture();
        report.binary = filename.clone().into();
        report.image_base = 0x1000;
        report.functions.truncate(1);
        let function = &mut report.functions[0];
        function.start_va = 0x1_0000_1010;
        function.short_name = format!("~{}", "⌚界".repeat(40));
        function.full_name = name.clone();
        function.symbol_origin = SymbolOrigin::DbgHelp;
        function.mca = Some(super::super::model::McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: Some(4),
            region_rva: None,
            region_is_loop: None,
            ipc: 2.25,
            block_rthroughput: 1.5,
            total_uops: 30,
            bottleneck: Some(metric.clone()),
        });
        let config = AuditConfig {
            top: Some(1),
            mca: true,
            by_crate: true,
            matrix: Some((MatrixAxis::Width, MatrixAxis::Op)),
            ..Default::default()
        };
        let target = FunctionTarget {
            binary: &report.binary,
            rva: 0x1_0000_0010,
        };
        let inspect = Some(ActionTarget::Inspect(target));
        let mca = Some(ActionTarget::McaDetail {
            function: target,
            mcpu: "znver2",
        });
        let sgr = Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        for width in [48, 80, 120] {
            for expanded in [false, true] {
                let document = || {
                    report_document(
                        &report,
                        &config,
                        Layout::from_widths(Some(width), None, None, expanded),
                    )
                    .unwrap()
                };
                let doc = document();
                if expanded {
                    let name_fragments: Vec<_> = doc
                        .spans()
                        .filter(|span| span.style == Style::Inferred)
                        .collect();
                    assert!(name_fragments.len() > 1);
                    assert!(
                        name_fragments
                            .iter()
                            .all(|span| span.action == inspect && !span.text.contains('\n'))
                    );
                    assert_eq!(
                        name_fragments
                            .iter()
                            .map(|span| span.text)
                            .collect::<String>(),
                        name
                    );
                    assert!(
                        doc.spans()
                            .any(|span| span.text == "#1" && span.action == inspect)
                    );
                }
                assert_eq!(
                    doc.spans()
                        .filter(|span| span.action == mca && span.text.contains(['⌚', '界']))
                        .map(|span| span.text)
                        .collect::<String>(),
                    metric
                );
                let plain = doc.into_text(false);
                for line in plain.lines() {
                    // Measure the fixture independently of the layout helper.
                    let cells = line
                        .chars()
                        .map(|ch| match ch {
                            '⌚' | '界' => 2,
                            _ => 1,
                        })
                        .sum::<usize>();
                    assert!(cells <= width, "{cells} > {width}: {line}");
                }
                let heading = plain.split_once("Total instructions").unwrap().0;
                let path: String = heading.chars().filter(|&ch| ch == 'p').collect();
                assert_eq!(path, "p".repeat(64));
                assert!(heading.contains(".exe"));
                let colored = document().into_text(true);
                assert!(sgr.is_match(&colored));
                assert_eq!(sgr.replace_all(&colored, ""), plain);
            }
        }
        let json = render_json(&report, &config).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed["binary"], filename);
        assert_eq!(parsed["top_functions"][0]["full_name"], name);
        assert_eq!(parsed["top_functions"][0]["mca"]["bottleneck"], metric);
        assert!(!sgr.is_match(&json));
    }

    #[test]
    fn top_spans_address_duplicate_names_and_modeled_mca_rows() {
        let mut report = ranking_fixture();
        report.binary = "target\u{1b}[2J.asm".into();
        report.image_base = 0x1000;
        for (index, function) in report.functions.iter_mut().take(2).enumerate() {
            function.start_va = 0x1010 + index as u64 * 0x10;
            function.short_name = "~shared\u{9b}4m\nname".into();
            function.full_name = "~namespace::nested::shared\u{9b}4m\nname".into();
            function.symbol_origin = SymbolOrigin::DbgHelp;
        }
        report.functions[1].mca = Some(super::super::model::McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: Some(4),
            region_rva: None,
            region_is_loop: None,
            ipc: 2.25,
            block_rthroughput: 1.5,
            total_uops: 30,
            bottleneck: Some("FPU\u{7}".into()),
        });
        let config = AuditConfig {
            top: Some(2),
            mca: true,
            print_asm_cmds: true,
            ..Default::default()
        };
        let document = |expanded| {
            report_document(
                &report,
                &config,
                Layout::from_widths(Some(70), None, None, expanded),
            )
            .unwrap()
        };
        let ranks = |document: &Document<'_>| {
            document
                .spans()
                .filter_map(|span| match span.action {
                    Some(ActionTarget::Inspect(target)) if span.text.starts_with('#') => {
                        Some(target.rva)
                    }
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let compact = document(false);
        assert_eq!(ranks(&compact), [0x20, 0x10]);
        let expanded = document(true);
        assert_eq!(ranks(&expanded), ranks(&compact));
        let mca = ActionTarget::McaDetail {
            function: FunctionTarget {
                binary: &report.binary,
                rva: 0x20,
            },
            mcpu: "znver2",
        };
        assert!(
            expanded
                .spans()
                .any(|span| span.text == "2.25" && span.action == Some(mca))
        );
        assert!(
            expanded
                .spans()
                .all(|span| !span.text.contains(['\u{1b}', '\u{9b}', '\u{7}']))
        );
        let plain = expanded.into_text(false);
        assert!(
            plain.contains(r"~namespace::nested::shared\u{9b}4m\nname"),
            "{plain}"
        );
        assert!(plain.contains("rva=0x20") && plain.contains("rva=0x10"));
        assert!(plain.contains("Assembly commands unavailable"));
        let sgr = Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        let colored = document(true).into_text(true);
        assert!(sgr.is_match(&colored));
        assert_eq!(sgr.replace_all(&colored, ""), plain);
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
        let out = report_document(&r, &c, Layout::from_widths(Some(100), None, None, true))
            .unwrap()
            .into_text(false);
        assert!(out.contains("matched 3 (30.000% of binary)"));
        assert!(out.contains("2 (66.67% of filt | 20.000% of all)\n    op: fp=2\n"));
        assert!(!out.contains(", int=0"));
        assert!(!out.contains("512-bit (zmm)"));
        assert!(!out.contains("Opmask (k0-k7)"));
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
                let mut out = Document::default();
                let layout = Layout::from_widths(None, None, None, false);
                render_matrix(&mut out, &r.stats.simd, f, (a, b), true, layout).unwrap();
                let out = out.into_text(false);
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
        let mut out = Document::default();
        render_matrix(
            &mut out,
            &r.stats.simd,
            f,
            (MatrixAxis::Width, MatrixAxis::Op),
            true,
            Layout::from_widths(None, None, None, false),
        )
        .unwrap();
        let out = out.into_text(false);
        assert!(out.contains("128          |           1 |            1"));
        assert!(!out.contains("zero"));
    }

    #[test]
    fn matrix_divider_matches_table_width_and_is_absent_in_stacked_mode() {
        let report = fixture();
        let axes = [
            MatrixAxis::Width,
            MatrixAxis::Op,
            MatrixAxis::Mem,
            MatrixAxis::Enc,
        ];
        let sgr = Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        let mut saw_table = false;
        let mut saw_stacked = false;
        for filter in [
            FilterSpec::default(),
            FilterSpec::default()
                .with_op(OpClass::FpArith)
                .with_mem(MemMode::RegOnly),
        ] {
            for a in axes {
                for b in axes {
                    if a == b {
                        continue;
                    }
                    for width in [40, 80, 120] {
                        let document = || {
                            let mut out = Document::default();
                            render_matrix(
                                &mut out,
                                &report.stats.simd,
                                filter,
                                (a, b),
                                filter.is_active(),
                                Layout::from_widths(Some(width), None, None, false),
                            )
                            .unwrap();
                            out
                        };
                        let plain = document().into_text(false);
                        assert_eq!(sgr.replace_all(&document().into_text(true), ""), plain);
                        assert!(
                            plain.lines().all(|line| text_width(line) <= width),
                            "{plain}"
                        );
                        let lines: Vec<_> = plain.lines().collect();
                        let is_divider = |line: &str| {
                            let line = line.trim();
                            !line.is_empty() && line.bytes().all(|byte| byte == b'-')
                        };
                        let expected = report.stats.simd.sum(&filter);
                        let sum: u64 = if let Some(header) =
                            lines.iter().position(|line| line.ends_with("TOTAL"))
                        {
                            saw_table = true;
                            assert!(is_divider(lines[header + 1]), "{plain}");
                            assert_eq!(lines[header].len(), lines[header + 1].len());
                            let pipes = |line: &str| {
                                line.match_indices('|').map(|(i, _)| i).collect::<Vec<_>>()
                            };
                            let header_pipes = pipes(lines[header]);
                            lines[header + 2..]
                                .iter()
                                .map(|line| {
                                    assert_eq!(pipes(line), header_pipes, "{plain}");
                                    let cells: Vec<_> = line.split('|').collect();
                                    let row: u64 = cells[1]
                                        .split_whitespace()
                                        .map(|value| value.parse::<u64>().unwrap())
                                        .sum();
                                    assert_eq!(row, cells[2].trim().parse::<u64>().unwrap());
                                    row
                                })
                                .sum()
                        } else {
                            saw_stacked = true;
                            assert!(!lines.iter().any(|line| is_divider(line)), "{plain}");
                            lines
                                .iter()
                                .filter_map(|line| line.split_once("TOTAL="))
                                .map(|(_, total)| total.parse::<u64>().unwrap())
                                .sum()
                        };
                        assert_eq!(sum, expected, "{plain}");
                    }
                }
            }
        }
        assert!(saw_table && saw_stacked);
    }

    #[test]
    fn expanded_width_details_keep_only_relevant_operation_buckets() {
        let mut report = fixture();
        report.stats.record_instruction(
            IsaGen::V4,
            Some(SimdInstruction {
                width: SimdWidth::Mask,
                op: OpClass::Logic,
                mem: MemMode::RegOnly,
                enc: Encoding::Evex,
                precision: None,
            }),
        );
        let expanded = report_document(
            &report,
            &AuditConfig::default(),
            Layout::from_widths(Some(120), None, None, true),
        )
        .unwrap()
        .into_text(false);
        assert!(expanded.contains("op: fp=2, zero=1"));
        let mask = expanded
            .split_once("Opmask (k0-k7)")
            .unwrap()
            .1
            .split_once("Diagnostics")
            .unwrap()
            .0;
        assert!(!mask.contains("op:"), "{mask}");
        assert!(mask.contains("evex=1"), "{mask}");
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
            dispatch_width: Some(4),
            region_rva: None,
            region_is_loop: None,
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
        let out = report_document(
            &report,
            &config,
            Layout::from_widths(Some(140), None, None, false),
        )
        .unwrap()
        .into_text(false);
        assert_eq!(ranked_names(&out), ["beta", "alpha"]);
        assert!(out.contains("Bottleneck (znver2)"), "{out}");
        let mca_columns = |name| {
            out.lines()
                .find(|line| line.trim_start().starts_with('#') && line.contains(name))
                .unwrap()
                .rsplit('|')
                .take(3)
                .map(str::trim)
                .collect::<Vec<_>>()
        };
        assert_eq!(mca_columns("beta"), ["FPU0", "1.5", "2.25"], "{out}");
        assert_eq!(mca_columns("alpha"), ["N/A", "N/A", "N/A"], "{out}");
        assert!(!out.contains("--inspect 0x20"), "{out}");
        let b = out.find("--inspect 0x10").unwrap();
        let a = out.find("--inspect 0x0").unwrap();
        assert!(b < a, "{out}");
    }

    #[test]
    fn failed_mca_cells_are_warnings_without_actions_and_other_rows_survive() {
        let mut report = ranking_fixture();
        report.binary = "sample.asm".into();
        report.image_base = 0x1000;
        for (index, function) in report.functions.iter_mut().enumerate() {
            function.start_va = 0x1010 + index as u64 * 0x10;
        }
        let metrics = super::super::model::McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: Some(4),
            region_rva: None,
            region_is_loop: None,
            ipc: 2.25,
            block_rthroughput: 1.5,
            total_uops: 30,
            bottleneck: Some("FPU0".into()),
        };
        // Even stale metrics must never override an explicitly failed attempt.
        report.functions[0].mca = Some(metrics.clone());
        report.functions[1].mca = Some(metrics);
        let failures = BTreeMap::from([(0x1010, "region failed".into())]);
        let config = AuditConfig {
            top: Some(3),
            mca: true,
            ..Default::default()
        };
        let target = |rva| FunctionTarget {
            binary: &report.binary,
            rva,
        };
        let sgr = Regex::new(r"\x1b\[[0-9;]+m").unwrap();
        for expanded in [false, true] {
            let document = || {
                report_document_with_mca_failures(
                    &report,
                    &config,
                    Layout::from_widths(Some(140), None, None, expanded),
                    &failures,
                )
                .unwrap()
            };
            let doc = document();
            let errors: Vec<_> = doc.spans().filter(|span| span.text == "ERR").collect();
            assert_eq!(errors.len(), 3);
            assert!(
                errors
                    .iter()
                    .all(|span| span.style == Style::Warning && span.action.is_none())
            );
            let available: Vec<_> = doc
                .spans()
                .filter_map(|span| match span.action {
                    Some(ActionTarget::McaDetail { function, mcpu }) => {
                        assert_eq!(function, target(0x20));
                        assert_eq!(mcpu, "znver2");
                        Some(span.text)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(available, ["2.25", "1.5", "FPU0"]);
            assert!(
                doc.spans()
                    .any(|span| span.action == Some(ActionTarget::Inspect(target(0x10))))
            );
            let plain = doc.into_text(false);
            assert_eq!(plain.matches("N/A").count(), 3, "{plain}");
            let colored = document().into_text(true);
            assert_eq!(sgr.replace_all(&colored, ""), plain);
        }
    }

    #[test]
    fn diff_mca_failures_use_each_images_address_space() {
        let mut baseline = ranking_fixture();
        baseline.binary = "base.exe".into();
        baseline.image_base = 0x1000;
        for (index, function) in baseline.functions.iter_mut().enumerate() {
            function.start_va = 0x1010 + index as u64 * 0x10;
            function.mca = Some(super::super::model::McaMetrics {
                mcpu: "znver2".into(),
                dispatch_width: Some(4),
                region_rva: None,
                region_is_loop: None,
                ipc: 1.0,
                block_rthroughput: 2.0,
                total_uops: 20,
                bottleneck: None,
            });
        }
        let mut candidate = baseline.clone();
        candidate.binary = "candidate.exe".into();
        // Reorder the VAs across images so using the wrong side's address
        // would mark the successful gamma pair as failed.
        for (function, address) in candidate.functions.iter_mut().zip([0x1010, 0x1030, 0x1020]) {
            function.start_va = address;
            function.mca.as_mut().unwrap().ipc = 1.25;
        }
        let diff = DiffReport::compare(&baseline, &candidate);
        assert_eq!(diff.pairs.len(), 3);
        let config = AuditConfig {
            diff: true,
            mca: true,
            top: Some(3),
            ..Default::default()
        };
        let baseline_failures = BTreeMap::from([(0x1010, "baseline alpha failed".into())]);
        let candidate_failures = BTreeMap::from([(0x1030, "candidate beta failed".into())]);
        let document = || {
            diff_document_with_mca_failures(
                &diff,
                &config,
                Layout::from_widths(Some(140), None, None, false),
                &baseline_failures,
                &candidate_failures,
            )
        };
        let doc = document();
        let errors: Vec<_> = doc.spans().filter(|span| span.text == "ERR").collect();
        assert_eq!(errors.len(), 2);
        assert!(
            errors
                .iter()
                .all(|span| span.style == Style::Warning && span.action.is_none())
        );
        let metrics: Vec<_> = doc
            .spans()
            .filter(|span| matches!(span.action, Some(ActionTarget::McaDetail { .. })))
            .collect();
        assert_eq!(metrics.len(), 1);
        assert_eq!(metrics[0].text, "+0.25");
        assert_eq!(
            metrics[0].action,
            Some(ActionTarget::McaDetail {
                function: FunctionTarget {
                    binary: &candidate.binary,
                    rva: 0x20,
                },
                mcpu: "znver2",
            })
        );
        let plain = doc.into_text(false);
        let colored = document().into_text(true);
        assert_eq!(
            Regex::new(r"\x1b\[[0-9;]+m")
                .unwrap()
                .replace_all(&colored, ""),
            plain
        );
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
        let unknown = pressure_cells(
            report.functions[1].pressure.as_ref(),
            &report.functions[1].stats,
            CallAbi::Unknown,
        );
        assert_eq!(unknown[2].value, "N/A");
        let sysv = pressure_cells(
            report.functions[1].pressure.as_ref(),
            &report.functions[1].stats,
            CallAbi::SysV,
        );
        assert_eq!(sysv[2].value, "0");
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
        let evex = pressure_cells(
            report.functions[1].pressure.as_ref(),
            &evex_stats,
            CallAbi::Win64,
        );
        assert_eq!(evex[0].value, "9/32(8)");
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
            let out = report_document(
                &report,
                &config,
                Layout::from_widths(Some(100), None, None, false),
            )
            .unwrap()
            .into_text(false);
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
