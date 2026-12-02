use super::model::{
    AnalysisStats, AuditConfig, AuditReport, BinaryFormat, Encoding, FilterSpec, FpPrecision,
    IsaGen, MatrixAxis, MemMode, OpClass, SimdAggregate, SimdWidth,
};
use regex::Regex;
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

fn demangled(name: &str) -> String {
    if let Ok(value) = rustc_demangle::try_demangle(name) {
        format!("{value:#}")
    } else if let Ok(value) =
        msvc_demangler::demangle(name, msvc_demangler::DemangleFlags::NAME_ONLY)
    {
        value
    } else if let Ok(symbol) = cpp_demangle::Symbol::new(name.as_bytes()) {
        symbol
            .demangle(&cpp_demangle::DemangleOptions::default())
            .unwrap_or_else(|_| name.to_owned())
    } else {
        name.to_owned()
    }
}

fn selected_stats(
    report: &AuditReport,
    config: &AuditConfig,
) -> Result<Option<(AnalysisStats, usize)>, String> {
    if config.sym.is_none() && config.crate_prefix.is_none() {
        return Ok(None);
    }
    let regex = config
        .sym
        .as_deref()
        .map(Regex::new)
        .transpose()
        .map_err(|e| format!("invalid --sym regex: {e}"))?;
    let mut stats = AnalysisStats::default();
    let mut count = 0;
    for function in &report.functions {
        let name = demangled(&function.full_name);
        let namespace = if function.crate_or_ns.is_empty() {
            name.split("::")
                .next()
                .unwrap_or(&name)
                .split('.')
                .next()
                .unwrap_or(&name)
        } else {
            &function.crate_or_ns
        };
        if regex
            .as_ref()
            .is_some_and(|r| !r.is_match(&name) && !r.is_match(&function.raw_name))
            || config
                .crate_prefix
                .as_ref()
                .is_some_and(|p| !namespace.starts_with(p))
        {
            continue;
        }
        stats.merge(&function.stats);
        count += 1;
    }
    Ok(Some((stats, count)))
}

pub(super) fn render_report(report: &AuditReport, config: &AuditConfig) -> Result<String, String> {
    let selected = selected_stats(report, config)?;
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
    let mut out = String::new();
    let _ = writeln!(
        out,
        "=== cargo-fma audit: {} ({:.2}ms via iced-x86 | {fmt}) ===",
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
    let _ = writeln!(
        out,
        "  FMA3 TOTAL         : {} ({:.3}%) [scalar={}, 128b={}, 256b={}, 512b={}]",
        fm.total(),
        pct(fm.total(), scope_total),
        fm.scalar,
        fm.w128,
        fm.w256,
        fm.w512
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
    let spills = stats
        .simd
        .sum(&FilterSpec::default().with_mem(MemMode::StackSpill));
    let h = &stats.hazards;
    let _ = writeln!(
        out,
        "  Spills & Hazards   : spills={spills} (SIMD stack accesses) | SSE<->AVX={} | vzeroupper={} | vhadd={} | div/sqrt={} | gather/scatter={} | gpr<->vec={} | fp<->int={}",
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
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::model::{FunctionReport, SimdInstruction};
    use super::*;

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
}
