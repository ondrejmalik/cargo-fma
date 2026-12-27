use super::model::{BinaryFormat, FunctionSpan, LoadedImage};
use super::{loader, presentation};
use iced_x86::{
    Code, Decoder, DecoderOptions, Encoder, EncodingKind, FlowControl, Instruction, OpKind,
};
use serde::Serialize;
use std::fmt::Write;
use std::path::Path;

const HELP: &str = "Usage: cargo fma optimize <binary> --analyze [--cpu znver2] [--top N] [--json]
Scan x86-64 PE, ELF and COFF for XMM register copies followed by PADDD or duplicate unpack.
SSE2 PSHUFD preserves upper lanes. AVX VPADDD requires locally zero or unobserved upper lanes.
Static analysis only. No rewriting or execution.
--top limits ranked functions (default 10). Totals cover all decoded spans.
";

#[derive(Default, Serialize)]
struct Totals {
    legacy_xmm: usize,
    register_copies: usize,
    register_paddd: usize,
    pairs: usize,
    unknown_upper: usize,
    interior_entry: usize,
    candidates: usize,
    shuffle_candidates: usize,
    potential_bytes_saved: usize,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum UpperEvidence {
    Preserved,
    ZeroBefore,
    ClearedBeforeRead,
}

#[derive(Serialize)]
struct Candidate {
    rva: u64,
    upper_evidence: UpperEvidence,
    original: String,
    replacement: String,
    original_bytes: Vec<u8>,
    replacement_bytes: Vec<u8>,
}

#[derive(Serialize)]
struct Function {
    rva: u64,
    name: Option<String>,
    candidates: Vec<Candidate>,
}

#[derive(Serialize)]
struct Report {
    format: BinaryFormat,
    cpu: &'static str,
    totals: Totals,
    functions: Vec<Function>,
}

fn register_copy(i: &Instruction) -> bool {
    use Code::*;
    matches!(
        i.code(),
        Movdqa_xmm_xmmm128
            | Movdqa_xmmm128_xmm
            | Movdqu_xmm_xmmm128
            | Movdqu_xmmm128_xmm
            | Movaps_xmm_xmmm128
            | Movaps_xmmm128_xmm
            | Movups_xmm_xmmm128
            | Movups_xmmm128_xmm
            | Movapd_xmm_xmmm128
            | Movapd_xmmm128_xmm
            | Movupd_xmm_xmmm128
            | Movupd_xmmm128_xmm
    ) && i.op0_register().is_xmm()
        && i.op1_register().is_xmm()
        && i.op0_register() != i.op1_register()
}

fn cleared_mask(i: &Instruction) -> Option<u16> {
    match i.code() {
        Code::VEX_Vzeroupper | Code::VEX_Vzeroall => Some(u16::MAX),
        Code::VEX_Vmovdqa_xmm_xmmm128
        | Code::VEX_Vmovdqu_xmm_xmmm128
        | Code::VEX_Vpaddd_xmm_xmm_xmmm128 => Some(1 << i.op0_register().number()),
        _ => None,
    }
}

fn upper_zero_after(i: &Instruction, known: u16) -> u16 {
    if i.is_invalid() || i.flow_control() != FlowControl::Next || i.is_save_restore_instruction() {
        return 0;
    }
    if i.encoding() == EncodingKind::Legacy {
        return known;
    }
    cleared_mask(i).map_or(0, |mask| known | mask)
}

fn upper_dead_after(span: &FunctionSpan) -> Vec<u16> {
    let effects: Vec<_> = decode(span)
        .into_iter()
        .map(|i| {
            if (0..i.op_count()).any(|n| i.op_kind(n) != OpKind::Register) {
                return None;
            }
            if register_copy(&i)
                || matches!(i.code(), Code::Paddd_xmm_xmmm128 | Code::Psubd_xmm_xmmm128)
            {
                return Some(0);
            }
            cleared_mask(&i)
        })
        .collect();
    let mut dead = 0;
    let mut after = vec![0; effects.len()];
    for (index, effect) in effects.into_iter().enumerate().rev() {
        after[index] = dead;
        dead = effect.map_or(0, |mask| dead | mask);
    }
    after
}

#[derive(Clone, Copy)]
enum Fold {
    Add,
    Shuffle(u32),
}

fn fold(mov: &Instruction, op: &Instruction) -> Option<Fold> {
    let dst = mov.op0_register();
    let rhs = op.op1_register();
    if op.op0_register() != dst || !rhs.is_xmm() {
        return None;
    }
    if op.code() == Code::Paddd_xmm_xmmm128 {
        return Some(Fold::Add);
    }
    if rhs != dst && rhs != mov.op1_register() {
        return None;
    }
    Some(Fold::Shuffle(match op.code() {
        Code::Punpckldq_xmm_xmmm128 => 0x50,
        Code::Punpckhdq_xmm_xmmm128 => 0xfa,
        Code::Punpcklqdq_xmm_xmmm128 => 0x44,
        Code::Punpckhqdq_xmm_xmmm128 => 0xee,
        _ => return None,
    }))
}

fn candidate(
    span: &FunctionSpan,
    base: u64,
    mov: &Instruction,
    op: &Instruction,
    rule: Fold,
    upper_evidence: UpperEvidence,
) -> Result<Candidate, String> {
    let dst = mov.op0_register();
    let src = mov.op1_register();
    let replacement = match rule {
        Fold::Add => {
            let rhs = if op.op1_register() == dst {
                src
            } else {
                op.op1_register()
            };
            Instruction::with3(Code::VEX_Vpaddd_xmm_xmm_xmmm128, dst, src, rhs)
        }
        Fold::Shuffle(mask) => Instruction::with3(Code::Pshufd_xmm_xmmm128_imm8, dst, src, mask),
    }
    .map_err(|e| e.to_string())?;
    let mut encoder = Encoder::new(64);
    encoder
        .encode(&replacement, mov.ip())
        .map_err(|e| e.to_string())?;
    let start = (mov.ip() - span.start_va) as usize;
    Ok(Candidate {
        rva: mov.ip() - base,
        upper_evidence,
        original: format!("{mov} ; {op}"),
        replacement: replacement.to_string(),
        original_bytes: span.bytes[start..start + mov.len() + op.len()].to_vec(),
        replacement_bytes: encoder.take_buffer(),
    })
}

fn decode(span: &FunctionSpan) -> Decoder<'_> {
    Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE)
}

fn entry_points(image: &LoadedImage) -> Vec<u64> {
    let mut targets: Vec<_> = image.native_symbols.keys().copied().collect();
    for span in &image.functions {
        for i in decode(span) {
            if matches!(
                i.op0_kind(),
                OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
            ) {
                targets.push(i.near_branch_target());
            }
        }
    }
    targets.sort_unstable();
    targets.dedup();
    targets
}

fn analyze(image: &LoadedImage, top: usize) -> Result<Report, String> {
    let mut totals = Totals::default();
    let mut functions = Vec::new();
    let targets = entry_points(image);
    for span in &image.functions {
        let mut entries = targets[targets.partition_point(|&ip| ip < span.start_va)..]
            .iter()
            .peekable();
        let mut known = 0u16;
        let mut previous: Option<(Instruction, bool)> = None;
        let mut candidates = Vec::new();
        let mut dead = None;
        for (index, i) in decode(span).into_iter().enumerate() {
            let mut entry = false;
            let mut interior = false;
            while let Some(&ip) = entries.next_if(|&&ip| ip < i.next_ip()) {
                entry = true;
                interior |= ip != i.ip();
            }
            if entry {
                known = 0;
            }
            if i.encoding() == EncodingKind::Legacy
                && (0..i.op_count()).any(|n| i.op_register(n).is_xmm())
            {
                totals.legacy_xmm += 1;
            }
            if i.code() == Code::Paddd_xmm_xmmm128 && i.op1_register().is_xmm() {
                totals.register_paddd += 1;
            }
            if let Some((mov, mid_copy)) = previous
                && let Some(rule) = fold(&mov, &i)
            {
                totals.pairs += 1;
                if mid_copy || entry {
                    totals.interior_entry += 1;
                } else {
                    let mask = 1 << i.op0_register().number();
                    let evidence = match rule {
                        Fold::Shuffle(_) => Some(UpperEvidence::Preserved),
                        Fold::Add if known & mask != 0 => Some(UpperEvidence::ZeroBefore),
                        Fold::Add
                            if dead.get_or_insert_with(|| upper_dead_after(span))[index] & mask
                                != 0 =>
                        {
                            Some(UpperEvidence::ClearedBeforeRead)
                        }
                        Fold::Add => None,
                    };
                    if let Some(evidence) = evidence {
                        let c = candidate(span, image.image_base, &mov, &i, rule, evidence)?;
                        totals.candidates += 1;
                        totals.shuffle_candidates += usize::from(matches!(rule, Fold::Shuffle(_)));
                        totals.potential_bytes_saved +=
                            c.original_bytes.len() - c.replacement_bytes.len();
                        candidates.push(c);
                    } else {
                        totals.unknown_upper += 1;
                    }
                }
            }
            known = if interior {
                0
            } else {
                upper_zero_after(&i, known)
            };
            previous = if register_copy(&i) {
                totals.register_copies += 1;
                Some((i, interior))
            } else {
                None
            };
        }
        if !candidates.is_empty() {
            functions.push(Function {
                rva: span.start_va - image.image_base,
                name: span.raw_name.clone(),
                candidates,
            });
        }
    }
    functions.sort_unstable_by_key(|f| (std::cmp::Reverse(f.candidates.len()), f.rva));
    functions.truncate(top);
    Ok(Report {
        format: image.format,
        cpu: "znver2",
        totals,
        functions,
    })
}

fn render(report: &Report) -> String {
    let t = &report.totals;
    let mut out = format!(
        "Static SIMD candidates | {:?} | {} | no rewriting\nLegacy XMM: {}   register copies: {}   register PADDD: {}\nPairs: {}   unknown upper lanes: {}   interior entries: {}\nCandidates: {} ({} PSHUFD, {} VPADDD)   potential savings before padding: {} instructions, {} bytes\n",
        report.format,
        report.cpu,
        t.legacy_xmm,
        t.register_copies,
        t.register_paddd,
        t.pairs,
        t.unknown_upper,
        t.interior_entry,
        t.candidates,
        t.shuffle_candidates,
        t.candidates - t.shuffle_candidates,
        t.candidates,
        t.potential_bytes_saved
    );
    for f in &report.functions {
        let _ = writeln!(
            out,
            "\n{:#x} {} ({} candidates)",
            f.rva,
            presentation::safe_inline(f.name.as_deref().unwrap_or("<unnamed>")),
            f.candidates.len()
        );
        for c in &f.candidates {
            let _ = writeln!(out, "  {:#x}  {} -> {}", c.rva, c.original, c.replacement);
        }
    }
    out
}

pub(crate) fn run_cli(args: &[String]) -> Result<(), String> {
    let mut path = None;
    let mut top = 10;
    let mut json = false;
    let mut analyze_only = false;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                return presentation::write_output(std::io::stdout().lock(), HELP, Ok(()));
            }
            "--analyze" => analyze_only = true,
            "--json" => json = true,
            "--top" => {
                top = args
                    .next()
                    .and_then(|n| n.parse().ok())
                    .filter(|n| *n > 0)
                    .ok_or("--top requires a positive integer")?
            }
            "--cpu" => {
                if args.next().map(String::as_str) != Some("znver2") {
                    return Err("only --cpu znver2 is supported".into());
                }
            }
            s if !s.starts_with('-') && path.is_none() => path = Some(Path::new(s)),
            _ => return Err(format!("unexpected optimize argument: {arg}")),
        }
    }
    let Some(path) = path.filter(|_| analyze_only) else {
        return Err(HELP.into());
    };
    let image = loader::load_image(path, false)?;
    if !matches!(
        image.format,
        BinaryFormat::Pe64 | BinaryFormat::Elf | BinaryFormat::Coff
    ) {
        return Err("optimize requires a native PE64, ELF or COFF file".into());
    }
    let report = analyze(&image, top)?;
    let output = if json {
        serde_json::to_string(&report).map_err(|e| e.to_string())? + "\n"
    } else {
        render(&report)
    };
    presentation::write_output(std::io::stdout().lock(), &output, Ok(()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CLEAR: &[u8] = &[0xc5, 0xf8, 0x77];
    const COPY: &[u8] = &[0x66, 0x0f, 0x6f, 0xc1];
    const ADD: &[u8] = &[0x66, 0x0f, 0xfe, 0xc2];

    fn scan(parts: &[&[u8]]) -> Report {
        let bytes = parts.concat();
        let image = LoadedImage {
            image_base: 0x140000000,
            format: BinaryFormat::Pe64,
            functions: vec![FunctionSpan {
                start_va: 0x140001000,
                end_va: 0x140001000 + bytes.len() as u64,
                bytes,
                ..Default::default()
            }],
            ..Default::default()
        };
        analyze(&image, 10).unwrap()
    }

    #[test]
    fn emits_exact_bytes_and_rva() {
        let report = scan(&[CLEAR, COPY, ADD, COPY, ADD]);
        assert_eq!(report.totals.candidates, 2);
        assert_eq!(report.totals.potential_bytes_saved, 8);
        let c = &report.functions[0].candidates[0];
        assert_eq!(c.rva, 0x1003);
        assert_eq!(c.original_bytes, [COPY, ADD].concat());
        assert_eq!(c.replacement_bytes, [0xc5, 0xf1, 0xfe, 0xc2]);
    }

    #[test]
    fn doubling_uses_the_copied_value_twice() {
        let report = scan(&[CLEAR, COPY, &[0x66, 0x0f, 0xfe, 0xc0]]);
        let c = &report.functions[0].candidates[0];
        assert_eq!(c.replacement_bytes, [0xc5, 0xf1, 0xfe, 0xc1]);
    }

    #[test]
    fn no_assumptions_at_entry_or_after_clobbers() {
        for prefix in [
            &[][..],
            &[0xc5, 0xf9, 0x6f, 0xda],
            &[0xc5, 0xf8, 0x77, 0xc5, 0xfd, 0x6f, 0xc1],
            &[0xc5, 0xf8, 0x77, 0xe8, 0, 0, 0, 0],
            &[0xc5, 0xf8, 0x77, 0x0f, 0xae, 0x28],
        ] {
            let report = scan(&[prefix, COPY, ADD]);
            assert_eq!(report.totals.unknown_upper, 1);
            assert!(report.functions.is_empty());
        }
        let report = scan(&[&[0xc5, 0xf9, 0x6f, 0xc1], COPY, ADD]);
        assert_eq!(report.totals.candidates, 1);
    }

    #[test]
    fn direct_entries_split_the_pair_even_from_later_code() {
        for offset in [0xf7, 0xfa, 0xfc] {
            let report = scan(&[CLEAR, COPY, ADD, &[0xeb, offset]]);
            assert_eq!(report.totals.interior_entry, 1);
            assert_eq!(report.totals.candidates, 0);
        }
        let report = scan(&[CLEAR, COPY, ADD, &[0xeb, 0xf6]]);
        assert_eq!(report.totals.unknown_upper, 1);
    }

    #[test]
    fn later_clear_must_reach_the_right_register_before_any_barrier() {
        let report = scan(&[COPY, ADD, COPY, ADD, CLEAR]);
        assert_eq!(report.totals.candidates, 2);
        assert!(
            report.functions[0]
                .candidates
                .iter()
                .all(|c| matches!(c.upper_evidence, UpperEvidence::ClearedBeforeRead))
        );
        assert_eq!(
            scan(&[COPY, ADD, &[0xc5, 0xf9, 0x6f, 0xc1]])
                .totals
                .candidates,
            1
        );
        assert_eq!(
            scan(&[COPY, ADD, &[0xc5, 0xf9, 0x6f, 0xd1]])
                .totals
                .candidates,
            0
        );
        for barrier in [
            &[0xc5, 0xfd, 0x7f, 0x00][..],
            &[0xc5, 0xfd, 0xfe, 0xc8],
            &[0xc5, 0xf9, 0x6f, 0x01],
            &[0x66, 0x0f, 0xfe, 0x02],
            &[0x0f, 0x58, 0xc1],
            &[0x75, 0x03],
            &[0xe8, 0, 0, 0, 0],
            &[0xc3],
            &[0x0f, 0x0b],
        ] {
            let report = scan(&[COPY, ADD, barrier, CLEAR]);
            assert_eq!(report.totals.unknown_upper, 1, "{barrier:x?}");
            assert!(report.functions.is_empty());
        }
    }

    #[test]
    fn legacy_unpack_folds_preserve_upper_lanes_and_permute_the_original_source() {
        for (opcode, lanes) in [
            (0x62, [0, 0, 1, 1]),
            (0x6a, [2, 2, 3, 3]),
            (0x6c, [0, 1, 0, 1]),
            (0x6d, [2, 3, 2, 3]),
        ] {
            for rm in [0xc0, 0xc1] {
                let report = scan(&[COPY, &[0x66, 0x0f, opcode, rm]]);
                assert_eq!(report.totals.shuffle_candidates, 1);
                let c = &report.functions[0].candidates[0];
                assert!(matches!(c.upper_evidence, UpperEvidence::Preserved));
                assert_eq!(&c.replacement_bytes[..4], &[0x66, 0x0f, 0x70, 0xc1]);
                let selector = c.replacement_bytes[4];
                assert_eq!([0, 2, 4, 6].map(|shift| (selector >> shift) & 3u8), lanes);
            }
            for rm in [0xc2, 0x02, 0xd1] {
                assert_eq!(
                    scan(&[COPY, &[0x66, 0x0f, opcode, rm]]).totals.candidates,
                    0
                );
            }
        }
        let split = scan(&[COPY, &[0x66, 0x0f, 0x6d, 0xc1, 0xeb, 0xfa]]);
        assert_eq!(split.totals.interior_entry, 1);
        assert!(split.functions.is_empty());
    }

    #[test]
    fn ignores_memory_partial_copies_wrong_destinations_and_gaps() {
        for bytes in [
            &[0x66, 0x0f, 0x6f, 0x01][..],
            &[0xf3, 0x0f, 0x10, 0xc1],
            &[0x0f, 0x28, 0xd1],
            &[0x0f, 0x28, 0xc0],
            &[0x0f, 0x28, 0xc1, 0x90],
        ] {
            assert_eq!(scan(&[CLEAR, bytes, ADD]).totals.pairs, 0);
        }
        assert_eq!(
            scan(&[CLEAR, COPY, &[0x66, 0x0f, 0xfe, 0x02]]).totals.pairs,
            0
        );
    }
}
