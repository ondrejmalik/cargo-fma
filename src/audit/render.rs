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

const WIDTH_LABELS: [&str; 5] = ["Scalar", "128-bit", "256-bit", "512-bit", "Opmask"];
const WIDTH_KEYS: [&str; 5] = ["scalar", "128", "256", "512", "mask"];
const OPS: [&str; 7] = ["fp", "int", "logic", "zero", "shuffle", "mov", "cvt"];
const DATA_OPS: [(OpClass, &str); 5] = [
    (OpClass::Logic, "logic"),
    (OpClass::ZeroIdiom, "zero"),
    (OpClass::Shuffle, "shuf"),
    (OpClass::Move, "mov"),
    (OpClass::CmpCvt, "cvt"),
];
const MEM: [&str; 4] = ["reg", "load", "store", "spill"];
const ENC: [&str; 3] = ["leg", "vex", "evex"];
const ISA: [&str; 5] = ["v1", "v2", "v3", "v4", "ext"];
const FMA_WIDTH_LABELS: [&str; 4] = ["s", "128b", "256b", "512b"];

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

fn format_commas_u128(n: u128) -> String {
    let digits = n.to_string();
    let bytes = digits.as_bytes();
    let mut out = String::with_capacity(bytes.len() + bytes.len() / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (bytes.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn format_commas(n: u64) -> String {
    format_commas_u128(u128::from(n))
}

fn format_compact(n: u64) -> String {
    if n < 1_000 {
        return n.to_string();
    }
    let v = n as f64;
    if v < 999_500.0 {
        let k = v / 1_000.0;
        if k >= 99.95 {
            format!("{k:.0}k")
        } else {
            format!("{k:.1}k")
        }
    } else if v < 999_500_000.0 {
        let m = v / 1_000_000.0;
        if m >= 99.95 {
            format!("{m:.0}M")
        } else {
            format!("{m:.1}M")
        }
    } else if v < 999_500_000_000.0 {
        let g = v / 1_000_000_000.0;
        if g >= 99.95 {
            format!("{g:.0}G")
        } else {
            format!("{g:.1}G")
        }
    } else {
        format!("{:.1}T", v / 1_000_000_000_000.0)
    }
}

fn format_table_count(n: u64, max_chars: usize) -> String {
    let exact = format_commas(n);
    if exact.len() <= max_chars {
        exact
    } else {
        format_compact(n)
    }
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;
    const GB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MB {
        format!("{:.1} KB", b / KB)
    } else if b < GB {
        format!("{:.1} MB", b / MB)
    } else {
        format!("{:.2} GB", b / GB)
    }
}

fn format_decode_ms(ms: f64) -> String {
    if ms >= 100.0 {
        format!("{ms:.0}ms")
    } else if ms >= 10.0 {
        format!("{ms:.1}ms")
    } else {
        format!("{ms:.2}ms")
    }
}

fn format_pct2(n: u64, denom: u64) -> String {
    format_pct2_u128(u128::from(n), denom)
}

fn format_pct2_u128(n: u128, denom: u64) -> String {
    if n == 0 || denom == 0 {
        return "0.00%".to_owned();
    }
    let denom_u128 = u128::from(denom);
    let p = 100.0 * n as f64 / denom as f64;
    if p < 0.005 {
        "<0.01%".to_owned()
    } else if n < denom_u128 && p >= 99.995 {
        "99.99%".to_owned()
    } else if p >= 99.995 {
        "100.0%".to_owned()
    } else {
        format!("{p:.2}%")
    }
}

fn format_pct1(n: u64, denom: u64) -> String {
    if n == 0 || denom == 0 {
        return "0.0%".to_owned();
    }
    let p = pct(n, denom);
    if p < 0.05 {
        "<0.1%".to_owned()
    } else if n < denom && p >= 99.95 {
        "99.9%".to_owned()
    } else {
        format!("{p:.1}%")
    }
}

fn format_fp_pct(n: u64, denom: u64) -> String {
    if n == 0 || denom == 0 {
        return "0.00%".to_owned();
    }
    let p = pct(n, denom);
    if p < 0.0005 {
        "<0.001%".to_owned()
    } else if p < 1.0 {
        format!("{p:.3}%")
    } else {
        format!("{p:.2}%")
    }
}

fn format_enc_row(leg: u64, vex: u64, evex: u64, total: u64) -> String {
    if total == 0 {
        return "   - /   - /    -".to_owned();
    }
    let cell = |n: u64| -> String {
        if n == 0 {
            "0%".to_owned()
        } else if n == total {
            "100%".to_owned()
        } else {
            let p = pct(n, total);
            if p < 0.5 {
                "<1%".to_owned()
            } else if p >= 99.5 {
                "99%".to_owned()
            } else {
                format!("{p:.0}%")
            }
        }
    };
    format!("{:>4} /{:>4} / {:>4}", cell(leg), cell(vex), cell(evex))
}

fn format_enc_total(leg: u64, vex: u64, evex: u64, total: u64) -> String {
    if total == 0 {
        return "   - /   - /    -".to_owned();
    }
    let cell = |n: u64| -> String {
        if n == 0 {
            "0.0".to_owned()
        } else if n == total {
            "100".to_owned()
        } else {
            let p = pct(n, total);
            if p < 0.05 {
                "<0.1".to_owned()
            } else if p >= 99.95 {
                "99.9".to_owned()
            } else {
                format!("{p:.1}")
            }
        }
    };
    let evex_pct = format!("{}%", cell(evex));
    format!("{:>4} /{:>4} /{:>5}", cell(leg), cell(vex), evex_pct)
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

fn by_crate_only_unknown(report: &AuditReport, selection: &FunctionFilter<'_>) -> bool {
    let mut saw_any = false;
    for function in selection.functions(report) {
        saw_any = true;
        if !function.crate_or_ns.is_empty() && function.crate_or_ns != "unknown" {
            return false;
        }
    }
    saw_any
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
    if by_crate.len() == 1 && by_crate.contains_key("unknown") {
        let _ = out.write_char('\n');
        out.wrapped_line(
            Style::Muted,
            layout.width,
            4,
            "  Crate rollup: skipped (100% unresolved symbols; pass --pdb or --dbghelp)",
        );
        return;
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

fn summary_kv(out: &mut Document<'_>, layout: Layout, label: &str, style: Style, value: &str) {
    let prefix = format!("  {label:<11}: ");
    let prefix_width = text_width(&prefix);
    if prefix_width + text_width(value) <= layout.width {
        out.span(Style::Label, None, format_args!("{prefix}"));
        out.span(style, None, format_args!("{value}"));
        let _ = out.write_char('\n');
    } else if layout.width >= 50 && prefix_width < layout.width {
        out.span(Style::Label, None, format_args!("{prefix}"));
        out.wrapped_span(style, None, layout.width, prefix_width, prefix_width, value);
        let _ = out.write_char('\n');
    } else {
        let used = out.wrapped_span(
            Style::Label,
            None,
            layout.width,
            4,
            0,
            &format!("  {label}: "),
        );
        out.wrapped_span(style, None, layout.width, 4, used, value);
        let _ = out.write_char('\n');
    }
}

fn summary_continuation(out: &mut Document<'_>, layout: Layout, style: Style, value: &str) {
    let indent = 15;
    if indent + text_width(value) <= layout.width {
        out.span(style, None, format_args!("{:indent$}{value}\n", ""));
    } else if layout.width >= 50 {
        let _ = write!(out, "{:indent$}", "");
        out.wrapped_span(style, None, layout.width, indent, indent, value);
        let _ = out.write_char('\n');
    } else {
        out.wrapped_line(style, layout.width, 4, &format!("    {value}"));
    }
}

fn summary_kv_parts(
    out: &mut Document<'_>,
    layout: Layout,
    label: &str,
    parts: &[(Style, String)],
) {
    let total_val: usize = parts.iter().map(|(_, s)| text_width(s)).sum();
    let prefix = format!("  {label:<11}: ");
    let prefix_width = text_width(&prefix);
    let (mut used, indent) = if prefix_width + total_val <= layout.width
        || (layout.width >= 50 && prefix_width < layout.width)
    {
        out.span(Style::Label, None, format_args!("{prefix}"));
        (prefix_width, prefix_width)
    } else {
        (
            out.wrapped_span(
                Style::Label,
                None,
                layout.width,
                4,
                0,
                &format!("  {label}: "),
            ),
            4,
        )
    };
    for (style, text) in parts {
        let trimmed = text.trim_start();
        if used > indent
            && text_width(text) <= layout.width.saturating_sub(indent)
            && used + text_width(text) > layout.width
        {
            let _ = write!(out, "\n{:indent$}", "");
            used = indent;
            used = out.wrapped_span(*style, None, layout.width, indent, used, trimmed);
        } else {
            used = out.wrapped_span(*style, None, layout.width, indent, used, text);
        }
    }
    let _ = out.write_char('\n');
}

fn render_isa_summary(
    out: &mut Document<'_>,
    stats: &AnalysisStats,
    scope_total: u64,
    layout: Layout,
) {
    if scope_total == 0 {
        summary_kv(out, layout, "ISA", Style::Muted, "unknown");
        return;
    }
    let numbered = [IsaGen::V1, IsaGen::V2, IsaGen::V3, IsaGen::V4];
    let dominant = numbered
        .into_iter()
        .filter(|&v| stats.isa.count(v) > 0)
        .max_by(|&a, &b| {
            stats
                .isa
                .count(a)
                .cmp(&stats.isa.count(b))
                .then_with(|| (b as u8).cmp(&(a as u8)))
        });
    let peak = stats.isa.effective_minimum_isa();
    let ext_suffix = if stats.isa.has_extensions() {
        " + ext"
    } else {
        ""
    };
    let dispatch_suffix = if stats.isa.likely_runtime_dispatch() {
        " [runtime CPU dispatch]"
    } else {
        ""
    };
    let headline = match (dominant, peak) {
        (Some(dom), Some(pk)) => {
            let dom_pct = format_pct2(stats.isa.count(dom), scope_total);
            let dom_name = ISA[dom as usize];
            if dom == pk && !stats.isa.has_extensions() {
                format!("baseline {dom_name} ({dom_pct}){dispatch_suffix}")
            } else {
                format!(
                    "baseline {dom_name} ({dom_pct}) -> peak {}{ext_suffix}{dispatch_suffix}",
                    ISA[pk as usize]
                )
            }
        }
        _ => "ext (100.0%)".to_owned(),
    };
    summary_kv(out, layout, "ISA", Style::Plain, &headline);

    if layout.expanded {
        let all_buckets: Vec<String> = IsaGen::ALL
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                let count = stats.isa.count(v);
                format!(
                    "{} {} ({})",
                    ISA[i],
                    format_pct2(count, scope_total),
                    format_commas(count)
                )
            })
            .collect();
        summary_continuation(out, layout, Style::Muted, &all_buckets.join(" | "));
        return;
    }

    let nonzero: Vec<(usize, u64)> = IsaGen::ALL
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let c = stats.isa.count(v);
            (c > 0).then_some((i, c))
        })
        .collect();
    if nonzero.len() <= 1 {
        return;
    }
    let mut normal: Vec<(usize, u64, f64)> = Vec::new();
    let mut tiny: Vec<(usize, u64)> = Vec::new();
    for (i, c) in nonzero {
        let p = pct(c, scope_total);
        if p < 0.005 {
            tiny.push((i, c));
        } else {
            normal.push((i, c, p));
        }
    }
    normal.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut parts: Vec<String> = normal
        .into_iter()
        .map(|(i, c, p)| {
            if p >= 1.0 {
                format!("{} {}", ISA[i], format_pct2(c, scope_total))
            } else {
                format!(
                    "{} {} ({})",
                    ISA[i],
                    format_pct2(c, scope_total),
                    format_compact(c)
                )
            }
        })
        .collect();
    if tiny.len() == 1 {
        let (i, c) = tiny[0];
        parts.push(format!("{} <0.01% ({})", ISA[i], format_compact(c)));
    } else if tiny.len() > 1 {
        let names: Vec<&str> = tiny.into_iter().map(|(i, _)| ISA[i]).collect();
        parts.push(format!("{} <0.01%", names.join("/")));
    }
    summary_continuation(out, layout, Style::Muted, &parts.join(" | "));
}

fn render_expanded_width_details(
    out: &mut Document<'_>,
    stats: &AnalysisStats,
    row: FilterSpec,
    width: SimdWidth,
    layout: Layout,
) {
    if width != SimdWidth::Mask {
        let data_parts: Vec<String> = DATA_OPS
            .iter()
            .filter_map(|&(op, name)| {
                let bucket = restrict(row, MatrixAxis::Op, op as usize)?;
                let count = stats.simd.sum(&bucket);
                Some(format!("{name}={}", format_commas(count)))
            })
            .collect();
        if !data_parts.is_empty() {
            out.wrapped_line(
                Style::Muted,
                layout.width,
                6,
                &format!("    data: {}", data_parts.join(", ")),
            );
        }
    }
    for (axis, tag) in [(MatrixAxis::Mem, "mem "), (MatrixAxis::Enc, "enc ")] {
        let detail: Vec<String> = labels(axis)
            .iter()
            .enumerate()
            .filter_map(|(j, name)| {
                let bucket = restrict(row, axis, j)?;
                let count = stats.simd.sum(&bucket);
                Some(format!("{name}={}", format_commas(count)))
            })
            .collect();
        if !detail.is_empty() {
            out.wrapped_line(
                Style::Muted,
                layout.width,
                6,
                &format!("    {tag}: {}", detail.join(", ")),
            );
        }
    }
}

fn render_simd_table(
    out: &mut Document<'_>,
    stats: &AnalysisStats,
    f: FilterSpec,
    all: u64,
    layout: Layout,
) {
    let share_col = if f.is_active() { "%Filt" } else { "%SIMD" };
    let simd_total = stats.simd.sum(&f);
    struct SimdRow {
        index: usize,
        filter: FilterSpec,
        count: u64,
        fp: u64,
        int: u64,
        data: u64,
        leg: u64,
        vex: u64,
        evex: u64,
    }
    let mut rows = Vec::with_capacity(5);
    let mut tot_fp = 0u64;
    let mut tot_int = 0u64;
    let mut tot_data = 0u64;
    let mut tot_leg = 0u64;
    let mut tot_vex = 0u64;
    let mut tot_evex = 0u64;
    for (i, width) in SimdWidth::ALL.into_iter().enumerate() {
        let Some(row_filter) = restrict(f, MatrixAxis::Width, i) else {
            continue;
        };
        let count = stats.simd.sum(&row_filter);
        let leg = axis_count(
            &stats.simd,
            row_filter,
            MatrixAxis::Enc,
            Encoding::Legacy as usize,
        );
        let vex = axis_count(
            &stats.simd,
            row_filter,
            MatrixAxis::Enc,
            Encoding::Vex as usize,
        );
        let evex = axis_count(
            &stats.simd,
            row_filter,
            MatrixAxis::Enc,
            Encoding::Evex as usize,
        );
        tot_leg += leg;
        tot_vex += vex;
        tot_evex += evex;
        let (fp, int, data) = if width == SimdWidth::Mask {
            (0, 0, 0)
        } else {
            let fp = axis_count(
                &stats.simd,
                row_filter,
                MatrixAxis::Op,
                OpClass::FpArith as usize,
            );
            let int = axis_count(
                &stats.simd,
                row_filter,
                MatrixAxis::Op,
                OpClass::IntArith as usize,
            );
            let data = DATA_OPS
                .iter()
                .map(|&(op, _)| axis_count(&stats.simd, row_filter, MatrixAxis::Op, op as usize))
                .sum();
            tot_fp += fp;
            tot_int += int;
            tot_data += data;
            (fp, int, data)
        };
        if !layout.expanded && count == 0 && matches!(width, SimdWidth::W512 | SimdWidth::Mask) {
            continue;
        }
        rows.push(SimdRow {
            index: i,
            filter: row_filter,
            count,
            fp,
            int,
            data,
            leg,
            vex,
            evex,
        });
    }

    let _ = out.write_char('\n');
    if layout.width >= 79 {
        out.span(
            Style::Label,
            None,
            format_args!(
                "  {:<11}{:>9} {:>6} {:>6} {:>7} {:>7} {:>7}  {:>17}\n",
                "SIMD Widths", "Count", "%All", share_col, "FP", "Int", "Data", "Leg / VEX / EVEX"
            ),
        );
        out.span(Style::Muted, None, format_args!("  {}\n", "-".repeat(77)));
        for row in &rows {
            let width = SimdWidth::ALL[row.index];
            let label = WIDTH_LABELS[row.index];
            let row_style = highlight_count(row.count, Style::Plain);
            let count_str = format_table_count(row.count, 9);
            let all_pct = format_pct2(row.count, all);
            let share_pct = format_pct1(row.count, simd_total);
            let enc_str = format_enc_row(row.leg, row.vex, row.evex, row.count);
            out.span(row_style, None, format_args!("  {label:<11}"));
            out.span(
                highlight_count(row.count, Style::Emphasis),
                None,
                format_args!("{count_str:>9}"),
            );
            out.span(
                row_style,
                None,
                format_args!(" {all_pct:>6} {share_pct:>6}"),
            );
            if width == SimdWidth::Mask {
                out.span(
                    Style::Muted,
                    None,
                    format_args!(" {:>7} {:>7} {:>7}", "-", "-", "-"),
                );
            } else {
                for val in [row.fp, row.int, row.data] {
                    let s = format_table_count(val, 7);
                    out.span(
                        highlight_count(val, Style::Plain),
                        None,
                        format_args!(" {s:>7}"),
                    );
                }
            }
            out.span(row_style, None, format_args!("  {enc_str:>17}\n"));
            if layout.expanded {
                render_expanded_width_details(out, stats, row.filter, width, layout);
            }
        }
        out.span(Style::Muted, None, format_args!("  {}\n", "-".repeat(77)));
        let tot_count_str = format_table_count(simd_total, 9);
        let tot_all_pct = format_pct2(simd_total, all);
        let tot_share_pct = format_pct1(simd_total, simd_total);
        let tot_enc = format_enc_total(tot_leg, tot_vex, tot_evex, simd_total);
        out.span(Style::Emphasis, None, format_args!("  {:<11}", "Total"));
        out.span(Style::Emphasis, None, format_args!("{tot_count_str:>9}"));
        out.span(
            Style::Emphasis,
            None,
            format_args!(" {tot_all_pct:>6} {tot_share_pct:>6}"),
        );
        for val in [tot_fp, tot_int, tot_data] {
            let s = format_table_count(val, 7);
            out.span(
                highlight_count(val, Style::Emphasis),
                None,
                format_args!(" {s:>7}"),
            );
        }
        out.span(Style::Emphasis, None, format_args!("  {tot_enc:>17}\n"));
    } else {
        out.wrapped_line(Style::Heading, layout.width, 4, "  SIMD Widths:");
        for row in &rows {
            let width = SimdWidth::ALL[row.index];
            let label = WIDTH_LABELS[row.index];
            let all_pct = format_pct2(row.count, all);
            let share_pct = format_pct1(row.count, simd_total);
            let share_tag = if f.is_active() { "filt" } else { "SIMD" };
            let enc = format_enc_row(row.leg, row.vex, row.evex, row.count);
            let enc_compact = enc.split('/').map(str::trim).collect::<Vec<_>>().join("/");
            let line = if width == SimdWidth::Mask {
                format!(
                    "  {label}: {} ({all_pct} all | {share_pct} {share_tag}) | {enc_compact}",
                    format_commas(row.count)
                )
            } else {
                format!(
                    "  {label}: {} ({all_pct} all | {share_pct} {share_tag}) | FP={} Int={} Data={} | {enc_compact}",
                    format_commas(row.count),
                    format_commas(row.fp),
                    format_commas(row.int),
                    format_commas(row.data),
                )
            };
            out.wrapped_line(
                highlight_count(row.count, Style::Plain),
                layout.width,
                4,
                &line,
            );
            if layout.expanded {
                render_expanded_width_details(out, stats, row.filter, width, layout);
            }
        }
        let tot_all_pct = format_pct2(simd_total, all);
        let tot_enc = format_enc_total(tot_leg, tot_vex, tot_evex, simd_total);
        let tot_enc_compact = tot_enc
            .split('/')
            .map(str::trim)
            .collect::<Vec<_>>()
            .join("/");
        out.wrapped_line(
            Style::Emphasis,
            layout.width,
            4,
            &format!(
                "  Total: {} ({tot_all_pct} all) | FP={} Int={} Data={} | {tot_enc_compact}",
                format_commas(simd_total),
                format_commas(tot_fp),
                format_commas(tot_int),
                format_commas(tot_data),
            ),
        );
    }
}

fn render_fp_fma_block(
    out: &mut Document<'_>,
    stats: &AnalysisStats,
    scope_total: u64,
    config: &AuditConfig,
    layout: Layout,
) {
    let fp = &stats.fp_precision;
    let (packed, scalar) = (fp.packed(), fp.scalar());
    let fp_total = packed + scalar;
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
        || "lanes N/A (unknown packed precision)".to_owned(),
        |n| format!("{} lanes", format_commas_u128(n)),
    );
    summary_kv(
        out,
        layout,
        "FP Math",
        highlight_count(fp_total, Style::Emphasis),
        &format!(
            "{} ({}) | Packed:Scalar {}:{} ({ratio}) | {lanes}",
            format_commas(fp_total),
            format_fp_pct(fp_total, scope_total),
            format_commas(packed),
            format_commas(scalar),
        ),
    );

    let mut prec_buckets = [
        ("f64", fp.precision_total(FpPrecision::F64)),
        ("f32", fp.precision_total(FpPrecision::F32)),
        ("f16", fp.precision_total(FpPrecision::F16)),
        ("unknown", fp.unknown_count()),
    ];
    let prec_text = if layout.expanded {
        prec_buckets
            .iter()
            .map(|&(name, count)| {
                format!(
                    "{name} {} ({})",
                    format_pct1(count, fp_total),
                    format_commas(count)
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    } else if fp_total == 0 {
        "none".to_owned()
    } else {
        prec_buckets.sort_by_key(|a| Reverse(a.1));
        prec_buckets
            .into_iter()
            .filter(|&(_, count)| count > 0)
            .map(|(name, count)| {
                format!(
                    "{name} {} ({})",
                    format_pct1(count, fp_total),
                    format_commas(count)
                )
            })
            .collect::<Vec<_>>()
            .join(" | ")
    };
    summary_kv(
        out,
        layout,
        "Precision",
        highlight_count(fp_total, Style::Plain),
        &prec_text,
    );
    if layout.expanded {
        for width in [
            SimdWidth::Scalar,
            SimdWidth::W128,
            SimdWidth::W256,
            SimdWidth::W512,
        ] {
            out.wrapped_line(
                Style::Muted,
                layout.width,
                6,
                &format!(
                    "    {}: f16={}, f32={}, f64={}, unknown={}",
                    WIDTH_KEYS[width as usize],
                    format_commas(fp.count(width, FpPrecision::F16)),
                    format_commas(fp.count(width, FpPrecision::F32)),
                    format_commas(fp.count(width, FpPrecision::F64)),
                    format_commas(fp.unknown_at_width(width)),
                ),
            );
        }
    }

    let fm = &stats.fma;
    let fma_tot = fm.fma3_total();
    let u = &stats.unfused;
    let unfused_win = u.windowed_total();
    let unfused_adj = u.adjacent_total();
    let fma_label = format!("FMA (w={})", config.fma_window);
    let denom = fma_tot + unfused_win;
    let widths: Vec<String> = FMA_WIDTH_LABELS
        .iter()
        .enumerate()
        .filter_map(|(i, &name)| {
            let f_cnt = fm.fma3_by_width[i];
            let u_cnt = u.windowed[i];
            (layout.expanded || f_cnt > 0 || u_cnt > 0)
                .then(|| format!("{name}: {}/{}", format_commas(f_cnt), format_commas(u_cnt)))
        })
        .collect();
    let fma_style = if fma_tot > 0 {
        Style::Positive
    } else if unfused_win > 0 {
        Style::Warning
    } else {
        Style::Muted
    };
    let (fma_head, fma_bracket) = if denom == 0 {
        (
            "0 fused / 0 unfused".to_owned(),
            layout.expanded.then(|| format!("[{}]", widths.join(", "))),
        )
    } else {
        let rate = 100.0 * fma_tot as f64 / denom as f64;
        (
            format!(
                "{} fused / {} unfused ({rate:.1}% rate, {} adj)",
                format_commas(fma_tot),
                format_commas(unfused_win),
                format_commas(unfused_adj),
            ),
            Some(format!("[{}]", widths.join(", "))),
        )
    };
    if let Some(bracket) = fma_bracket {
        let combined = format!("{fma_head} {bracket}");
        let prefix_len = 2 + text_width(&fma_label).max(11) + 2;
        if prefix_len + text_width(&combined) <= layout.width || layout.width < 50 {
            summary_kv(out, layout, &fma_label, fma_style, &combined);
        } else {
            summary_kv(out, layout, &fma_label, fma_style, &fma_head);
            summary_continuation(out, layout, Style::Muted, &bracket);
        }
    } else {
        summary_kv(out, layout, &fma_label, fma_style, &fma_head);
    }
    if layout.expanded && !fm.by_mnemonic.is_empty() {
        let mut mnemonics: Vec<(&String, &u64)> = fm.by_mnemonic.iter().collect();
        mnemonics.sort_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(b.0)));
        let top_mn = mnemonics
            .into_iter()
            .take(8)
            .map(|(m, &c)| format!("{}={}", safe_inline(m), format_commas(c)))
            .collect::<Vec<_>>()
            .join(", ");
        out.wrapped_line(
            Style::Muted,
            layout.width,
            6,
            &format!("    mnemonics: {top_mn}"),
        );
    }
}

fn render_spills_hazards_block(
    out: &mut Document<'_>,
    report: &AuditReport,
    stats: &AnalysisStats,
    scope_total: u64,
    config: &AuditConfig,
    selection: &FunctionFilter<'_>,
    layout: Layout,
) {
    let (spills_text, spills_style) = if config.needs_pressure_analysis() {
        match spill_totals(selection.functions(report)) {
            Some((direct, folded)) => {
                let total = direct + folded;
                (
                    format!(
                        "{} ({} of insns | {} direct, {} folded)",
                        format_commas_u128(total),
                        format_pct2_u128(total, scope_total),
                        format_commas_u128(direct),
                        format_commas_u128(folded),
                    ),
                    if total == 0 {
                        Style::Muted
                    } else {
                        Style::Plain
                    },
                )
            }
            None => ("N/A".to_owned(), Style::Muted),
        }
    } else {
        let spills = stats
            .simd
            .sum(&FilterSpec::default().with_mem(MemMode::StackSpill));
        (
            format!(
                "{} ({} of insns | SIMD stack accesses)",
                format_commas(spills),
                format_pct2(spills, scope_total),
            ),
            highlight_count(spills, Style::Plain),
        )
    };
    summary_kv(out, layout, "Spills", spills_style, &spills_text);

    let h = &stats.hazards;
    let any_hazard =
        h.sse_avx_hazards > 0 || h.horiz_ops > 0 || h.div_sqrt > 0 || h.gather_scatter > 0;
    if !layout.expanded && !any_hazard {
        let detail = if h.vzeroall > 0 {
            format!(
                "none (vzeroupper={}, vzeroall={})",
                format_commas(h.vzeroupper),
                format_commas(h.vzeroall)
            )
        } else {
            format!("none (vzeroupper={})", format_commas(h.vzeroupper))
        };
        summary_kv(out, layout, "Hazards", Style::Muted, &detail);
    } else {
        let mut parts: Vec<(Style, String)> = Vec::new();
        let mut push_part = |style: Style, item: String| {
            if !parts.is_empty() {
                parts.push((Style::Plain, " | ".to_owned()));
            }
            parts.push((style, item));
        };
        if h.sse_avx_hazards > 0 {
            push_part(
                Style::Negative,
                format!("SSE<->AVX={} (!)", format_commas(h.sse_avx_hazards)),
            );
        } else if layout.expanded {
            push_part(Style::Muted, "SSE<->AVX=0".to_owned());
        }
        if layout.expanded || h.vzeroupper > 0 {
            push_part(
                highlight_count(h.vzeroupper, Style::Plain),
                format!("vzeroupper={}", format_commas(h.vzeroupper)),
            );
        }
        if h.vzeroall > 0 {
            push_part(
                Style::Plain,
                format!("vzeroall={}", format_commas(h.vzeroall)),
            );
        }
        if layout.expanded || h.horiz_ops > 0 {
            push_part(
                highlight_count(h.horiz_ops, Style::Plain),
                format!("vhadd={}", format_commas(h.horiz_ops)),
            );
        }
        if layout.expanded || h.div_sqrt > 0 {
            push_part(
                highlight_count(h.div_sqrt, Style::Plain),
                format!("div/sqrt={}", format_commas(h.div_sqrt)),
            );
        }
        if layout.expanded || h.gather_scatter > 0 {
            push_part(
                highlight_count(h.gather_scatter, Style::Plain),
                format!("gather/scatter={}", format_commas(h.gather_scatter)),
            );
        }
        summary_kv_parts(out, layout, "Hazards", &parts);
    }

    if layout.expanded || h.gpr_vec_cross > 0 || h.fp_int_cross > 0 {
        let mut parts = Vec::new();
        if layout.expanded || h.gpr_vec_cross > 0 {
            parts.push(format!("gpr<->vec={}", format_commas(h.gpr_vec_cross)));
        }
        if layout.expanded || h.fp_int_cross > 0 {
            parts.push(format!("fp<->int={}", format_commas(h.fp_int_cross)));
        }
        let cross_style = if h.gpr_vec_cross == 0 && h.fp_int_cross == 0 {
            Style::Muted
        } else {
            Style::Plain
        };
        summary_kv(out, layout, "Crossings", cross_style, &parts.join(" | "));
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
            "({} | iced-x86 | {fmt}{dbghelp_suffix}) ===",
            format_decode_ms(report.decode_ms)
        ),
    );
    let binary_simd = report.stats.simd.sum(&FilterSpec::default());
    summary_kv(
        &mut out,
        layout,
        "Binary",
        Style::Emphasis,
        &format!(
            "{} insns | {} funcs | {} .text | {} SIMD",
            format_commas(all),
            format_commas(report.functions.len() as u64),
            format_bytes(report.text_bytes),
            format_pct2(binary_simd, all),
        ),
    );
    render_isa_summary(&mut out, stats, scope_total, layout);
    if active {
        let scope_simd = stats.simd.sum(&FilterSpec::default());
        let share = if f.has_simd_filter() {
            format!(
                "{} SIMD | {} all",
                format_pct1(filtered, scope_simd),
                format_pct2(filtered, all)
            )
        } else {
            format!("{} all", format_pct2(filtered, all))
        };
        summary_kv(
            &mut out,
            layout,
            "Filter",
            Style::Warning,
            &format!(
                "{} -> {} matched ({share})",
                safe_inline(&filter_description(config)),
                format_commas(filtered),
            ),
        );
    }
    if selected.is_some() {
        let func_word = if functions == 1 { "func" } else { "funcs" };
        summary_kv(
            &mut out,
            layout,
            "Selected",
            Style::Emphasis,
            &format!(
                "{} {func_word} ({} insns before SIMD/ISA filters)",
                format_commas(functions as u64),
                format_commas(scope_total)
            ),
        );
    }

    render_simd_table(&mut out, stats, f, all, layout);

    let _ = out.write_char('\n');
    // Independent counters have no joint four-axis storage. Only print the
    // scope disclaimer when an instruction filter is actually active.
    if f.is_active() {
        let heading = if selected.is_some() {
            "  Selected-function diagnostics (independent of active filters):"
        } else {
            "  Whole-binary diagnostics (independent of active filters):"
        };
        out.wrapped_line(Style::Muted, layout.width, 4, heading);
    }
    render_fp_fma_block(&mut out, stats, scope_total, config, layout);

    let _ = out.write_char('\n');
    render_spills_hazards_block(
        &mut out,
        report,
        stats,
        scope_total,
        config,
        &selection,
        layout,
    );

    if let Some(axes) = config.matrix {
        render_matrix(&mut out, &stats.simd, f, axes, active, layout)?;
    }
    let top = config.effective_top();
    let crate_table_visible = config.by_crate && !by_crate_only_unknown(report, &selection);
    if (top.is_some() || crate_table_visible) && f.is_active() {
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
        assert!(expanded.contains("Whole-binary diagnostics (independent of active filters):"));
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
                let heading = plain.split_once("Binary").unwrap().0;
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
        assert!(
            out.contains("-> 3 matched (75.0% SIMD | 30.00% all)"),
            "{out}"
        );
        assert!(out.contains("%Filt"), "{out}");
        assert!(out.contains("128-bit"), "{out}");
        assert!(out.contains("20.00%"), "{out}");
        assert!(out.contains("66.7%"), "{out}");
        assert!(
            out.contains("Packed:Scalar 2:1 (2.00:1) | 7 lanes"),
            "{out}"
        );
        assert_eq!(format_pct1(0, 0), "0.0%");
        assert_eq!(format_pct2(0, 0), "0.00%");
        let default_out = render_report(&r, &c).unwrap();
        assert!(!default_out.contains("512-bit"), "{default_out}");
        assert!(!default_out.contains("Opmask"), "{default_out}");
        let c = AuditConfig {
            filter: FilterSpec::default().with_op(OpClass::ZeroIdiom).no_zero(),
            ..c
        };
        assert!(render_report(&r, &c).unwrap().contains("-> 0 matched"));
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
    fn expanded_width_details_expand_data_and_keep_opmask_op_free() {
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
        assert!(
            expanded.contains("data: logic=0, zero=1, shuf=0, mov=0, cvt=0"),
            "{expanded}"
        );
        assert!(
            expanded.contains("mem : reg=2, load=1, store=0, spill=0"),
            "{expanded}"
        );
        let mask = expanded
            .split_once("Opmask")
            .unwrap()
            .1
            .split_once("Total")
            .unwrap()
            .0;
        assert!(!mask.contains("data:"), "{mask}");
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
        assert!(render_report(&r, &c).unwrap().contains("-> 10 matched"));
        let c = AuditConfig {
            crate_prefix: Some("Other".into()),
            ..c
        };
        assert!(render_report(&r, &c).unwrap().contains("-> 0 matched"));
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
        assert!(out.contains("Spills     : N/A"), "{out}");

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
            assert!(out.contains("-> 20 matched (44.44% all)"), "{out}");
            assert!(out.contains("Selected   : 1 func (20 insns"), "{out}");
            assert!(
                out.contains("Spills     : 5 (25.00% of insns | 2 direct, 3 folded)"),
                "{out}"
            );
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
        assert!(out.contains("-> 0 matched"), "{out}");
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

    #[test]
    fn compact_80col_dashboard_elides_zeros_computes_ratios_and_highlights_hazards() {
        let mut report = AuditReport {
            binary: r"C:\llvm\bin\clang.exe".into(),
            format: BinaryFormat::Pe64,
            text_bytes: 76_859_801, // 73.3 MB
            decode_ms: 414.2,
            ..Default::default()
        };
        // Populate representative counts via tensor & histograms without huge loops.
        let mut s: AnalysisStats = serde_json::from_value(serde_json::json!({
            "simd": {
                "tensor": super::super::model::SimdTensor::default(),
                "by_isa": [null, null, null, null, null]
            },
            "isa": { "counts": [18_058_300, 120, 7_200, 1_700, 43] },
            "fp_precision": {
                "by_width": [
                    [0, 480, 2_063],
                    [0, 16, 129],
                    [0, 0, 8],
                    [0, 0, 0]
                ],
                "unknown": [0, 0, 0, 0]
            },
            "fma": {
                "scalar": 270,
                "w128": 0,
                "w256": 0,
                "w512": 0,
                "by_mnemonic": { "vfmadd213sd": 200, "vfmadd132sd": 70 },
                "fma3_by_width": [270, 0, 0, 0]
            },
            "unfused": {
                "adjacent": [103, 0, 0, 0],
                "windowed": [342, 0, 0, 0]
            },
            "hazards": {
                "sse_avx_hazards": 1,
                "vzeroupper": 59,
                "vzeroall": 0,
                "div_sqrt": 289,
                "gather_scatter": 0,
                "horiz_ops": 0,
                "gpr_vec_cross": 6_012,
                "fp_int_cross": 90
            }
        }))
        .unwrap();
        // Set exact SIMD tensor values across widths, ops, and encodings.
        let mut tensor = super::super::model::SimdTensor::default();
        // Scalar: 2,543 FP (2,260 leg, 283 vex) + 5,428 Data (5,392 leg, 36 vex) = 7,971
        tensor.0[SimdWidth::Scalar as usize][OpClass::FpArith as usize][0]
            [Encoding::Legacy as usize] = 2_260;
        tensor.0[SimdWidth::Scalar as usize][OpClass::FpArith as usize][0]
            [Encoding::Vex as usize] = 283;
        tensor.0[SimdWidth::Scalar as usize][OpClass::Move as usize][0]
            [Encoding::Legacy as usize] = 5_392;
        tensor.0[SimdWidth::Scalar as usize][OpClass::Move as usize][0][Encoding::Vex as usize] =
            36;
        // 128-bit: 145 FP + 21,400 Int + 516,422 Data = 537,967 (99% leg, <1% vex, <1% evex)
        tensor.0[SimdWidth::W128 as usize][OpClass::FpArith as usize][0]
            [Encoding::Legacy as usize] = 145;
        tensor.0[SimdWidth::W128 as usize][OpClass::IntArith as usize][0]
            [Encoding::Legacy as usize] = 21_000;
        tensor.0[SimdWidth::W128 as usize][OpClass::IntArith as usize][0][Encoding::Vex as usize] =
            400;
        tensor.0[SimdWidth::W128 as usize][OpClass::Move as usize][0][Encoding::Legacy as usize] =
            515_122;
        tensor.0[SimdWidth::W128 as usize][OpClass::ZeroIdiom as usize][0]
            [Encoding::Vex as usize] = 800;
        tensor.0[SimdWidth::W128 as usize][OpClass::Logic as usize][0][Encoding::Evex as usize] =
            500;
        // 256-bit: 8 FP + 610 Int + 2,577 Data = 3,195 (94% vex, 6% evex)
        tensor.0[SimdWidth::W256 as usize][OpClass::FpArith as usize][0][Encoding::Vex as usize] =
            8;
        tensor.0[SimdWidth::W256 as usize][OpClass::IntArith as usize][0][Encoding::Vex as usize] =
            610;
        tensor.0[SimdWidth::W256 as usize][OpClass::Move as usize][0][Encoding::Vex as usize] =
            2_385;
        tensor.0[SimdWidth::W256 as usize][OpClass::Move as usize][0][Encoding::Evex as usize] =
            192;
        // 512-bit: 0 FP + 120 Int + 895 Data = 1,015 (100% evex)
        tensor.0[SimdWidth::W512 as usize][OpClass::IntArith as usize][0]
            [Encoding::Evex as usize] = 120;
        tensor.0[SimdWidth::W512 as usize][OpClass::Move as usize][0][Encoding::Evex as usize] =
            895;
        // Opmask: 5 (100% vex)
        tensor.0[SimdWidth::Mask as usize][OpClass::Logic as usize][0][Encoding::Vex as usize] = 5;
        s.simd = serde_json::from_value(serde_json::json!({
            "tensor": tensor,
            "by_isa": [null, null, null, null, null]
        }))
        .unwrap();
        report.stats = s;
        // Single synthetic unknown function carrying pressure totals for spill test + --by-crate skip.
        report.functions = vec![FunctionReport {
            crate_or_ns: "unknown".into(),
            pressure: Some(RegisterPressure {
                direct_spills: 1_660_834,
                folded_spills: 132_290,
                ..Default::default()
            }),
            ..Default::default()
        }];
        let config = AuditConfig {
            pressure: true,
            by_crate: true,
            ..Default::default()
        };
        let doc = report_document(
            &report,
            &config,
            Layout::from_widths(Some(80), None, None, false),
        )
        .unwrap();
        assert!(
            doc.spans()
                .any(|span| span.style == Style::Negative && span.text == "SSE<->AVX=1 (!)")
        );
        let plain = doc.into_text(false);
        for line in plain.lines() {
            assert!(
                text_width(line) <= 80,
                "line exceeds 80 cols ({}): {line}",
                text_width(line)
            );
        }
        for expected in [
            "=== cargo-fma audit: C:\\llvm\\bin\\clang.exe (414ms | iced-x86 | PE64) ===",
            "  Binary     : 18,067,363 insns | 1 funcs | 73.3 MB .text | 3.05% SIMD",
            "  ISA        : baseline v1 (99.95%) -> peak v4 + ext [runtime CPU dispatch]",
            "               v1 99.95% | v3 0.04% (7.2k) | v4 0.01% (1.7k) | v2/ext <0.01%",
            "  SIMD Widths    Count   %All  %SIMD      FP     Int    Data   Leg / VEX / EVEX",
            "  Scalar         7,971  0.04%   1.4%   2,543       0   5,428   96% /  4% /   0%",
            "  128-bit      537,967  2.98%  97.8%     145  21,400 516,422   99% / <1% /  <1%",
            "  256-bit        3,195  0.02%   0.6%       8     610   2,577    0% / 94% /   6%",
            "  512-bit        1,015  0.01%   0.2%       0     120     895    0% /  0% / 100%",
            "  Opmask             5 <0.01%  <0.1%       -       -       -    0% /100% /   0%",
            "  Total        550,153  3.05% 100.0%   2,696  22,130 525,322  98.9 / 0.8 / 0.3%",
            "  FP Math    : 2,696 (0.015%) | Packed:Scalar 153:2,543 (0.06:1) | 2,897 lanes",
            "  Precision  : f64 81.6% (2,200) | f32 18.4% (496)",
            "  FMA (w=8)  : 270 fused / 342 unfused (44.1% rate, 103 adj) [s: 270/342]",
            "  Spills     : 1,793,124 (9.92% of insns | 1,660,834 direct, 132,290 folded)",
            "  Hazards    : SSE<->AVX=1 (!) | vzeroupper=59 | div/sqrt=289",
            "  Crossings  : gpr<->vec=6,012 | fp<->int=90",
            "  Crate rollup: skipped (100% unresolved symbols; pass --pdb or --dbghelp)",
        ] {
            assert!(
                plain.contains(expected),
                "missing `{expected}` in:\n{plain}"
            );
        }
        // Whole-binary disclaimer must NOT appear when no filter is active.
        assert!(!plain.contains("Whole-binary diagnostics"), "{plain}");
        assert!(!plain.contains("vhadd=0"), "{plain}");
        assert!(!plain.contains("gather/scatter=0"), "{plain}");
        assert!(!plain.contains("f16=0"), "{plain}");

        // Under --expanded: zero buckets and top FMA3 mnemonics appear explicitly.
        let expanded = report_document(
            &report,
            &config,
            Layout::from_widths(Some(100), None, None, true),
        )
        .unwrap()
        .into_text(false);
        for expected in [
            "vhadd=0",
            "gather/scatter=0",
            "f16 0.0% (0)",
            "unknown 0.0% (0)",
            "128b: 0/0",
            "mnemonics: vfmadd213sd=200, vfmadd132sd=70",
        ] {
            assert!(
                expanded.contains(expected),
                "missing `{expected}` in:\n{expanded}"
            );
        }

        // With active filter: %Filt replaces %SIMD and Whole-binary diagnostics appears.
        let filtered_cfg = AuditConfig {
            filter: FilterSpec::default().arith().no_zero(),
            ..Default::default()
        };
        let filtered = report_document(
            &report,
            &filtered_cfg,
            Layout::from_widths(Some(80), None, None, false),
        )
        .unwrap()
        .into_text(false);
        assert!(filtered.contains("%Filt"), "{filtered}");
        assert!(
            filtered.contains("-> 24,826 matched (4.5% SIMD | 0.14% all)"),
            "{filtered}"
        );
        assert!(
            filtered.contains("Whole-binary diagnostics (independent of active filters):"),
            "{filtered}"
        );
        assert!(!filtered.contains("Opmask"), "{filtered}");
        for line in filtered.lines() {
            assert!(
                text_width(line) <= 80,
                "filtered line exceeds 80 cols: {line}"
            );
        }
    }

    #[test]
    fn zero_hazards_zero_crossings_and_huge_table_counts_stay_within_80_columns() {
        let mut report = AuditReport {
            binary: "huge.exe".into(),
            format: BinaryFormat::Pe64,
            ..Default::default()
        };
        let mut tensor = super::super::model::SimdTensor::default();
        tensor.0[SimdWidth::W128 as usize][OpClass::Move as usize][0][Encoding::Legacy as usize] =
            12_400_000;
        report.stats = serde_json::from_value(serde_json::json!({
            "simd": {
                "tensor": tensor,
                "by_isa": [null, null, null, null, null]
            },
            "isa": { "counts": [50_000_000, 0, 0, 0, 0] },
            "fp_precision": { "by_width": [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], "unknown": [0, 0, 0, 0] },
            "fma": { "scalar": 0, "w128": 0, "w256": 0, "w512": 0, "by_mnemonic": {}, "fma3_by_width": [0, 0, 0, 0] },
            "unfused": { "adjacent": [0, 0, 0, 0], "windowed": [0, 0, 0, 0] },
            "hazards": {
                "sse_avx_hazards": 0,
                "vzeroupper": 7,
                "vzeroall": 0,
                "div_sqrt": 0,
                "gather_scatter": 0,
                "horiz_ops": 0,
                "gpr_vec_cross": 0,
                "fp_int_cross": 0
            }
        }))
        .unwrap();
        let plain = report_document(
            &report,
            &AuditConfig::default(),
            Layout::from_widths(Some(80), None, None, false),
        )
        .unwrap()
        .into_text(false);
        for line in plain.lines() {
            assert!(text_width(line) <= 80, "line exceeds 80 cols: {line}");
        }
        assert!(plain.contains("12.4M"), "{plain}");
        assert!(
            plain.contains("FMA (w=8)  : 0 fused / 0 unfused\n"),
            "{plain}"
        );
        assert!(
            plain.contains("Hazards    : none (vzeroupper=7)\n"),
            "{plain}"
        );
        assert!(!plain.contains("Crossings"), "{plain}");
        assert!(!plain.contains("512-bit"), "{plain}");
        assert!(!plain.contains("Opmask"), "{plain}");
    }
}
