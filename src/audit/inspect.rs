//! Option A assembly viewer and static annotated fallback.
//!
//! Registered as a child of analyze so the opt-in inspector can reuse its
//! exact instruction classifiers and CFG without changing the audit hot path.
use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use iced_x86::{
    Decoder, DecoderOptions, EncodingKind, Formatter, Instruction, IntelFormatter, MemorySize,
    OpKind,
};
use regex::Regex;

use crate::audit::model::{
    AuditConfig, CallAbi, DbgHelpConfig, FunctionReport, LoadedImage, SymbolOrigin,
};

pub(in crate::audit) struct InspectOptions<'a> {
    pub fma_obj: Option<&'a Path>,
    pub mca: bool,
    pub mcpu: &'a str,
    pub fast_mode_hint: bool,
    pub audit: &'a AuditConfig,
}

fn names(function: &FunctionReport) -> [&str; 3] {
    [
        &function.short_name,
        &function.full_name,
        &function.raw_name,
    ]
}

fn display_name(name: &str, origin: SymbolOrigin) -> Cow<'_, str> {
    if origin == SymbolOrigin::DbgHelp && !name.starts_with('~') {
        return format!("~{name}").into();
    }
    name.into()
}

fn function_rva(function: &FunctionReport, image_base: u64) -> Result<u64, String> {
    function
        .start_va
        .checked_sub(image_base)
        .ok_or_else(|| "function VA precedes image base".into())
}

fn unique_match<'a>(
    mut matches: impl Iterator<Item = &'a FunctionReport>,
    image_base: u64,
    query: &str,
) -> Result<Option<&'a FunctionReport>, String> {
    let first = matches.next();
    if let Some(second) = matches.next() {
        let mut error = format!("ambiguous function query '{query}'; select a candidate by RVA:");
        for function in first.into_iter().chain([second]).chain(matches) {
            let rva = function_rva(function, image_base)?;
            let name = display_name(&function.full_name, function.symbol_origin);
            let _ = write!(
                error,
                "\n  0x{rva:x}  {name} ({:?})",
                function.symbol_origin
            );
        }
        return Err(error);
    }
    Ok(first)
}

/// Resolve against precisely the filtered, sorted list supplied by the renderer.
/// Exact names take precedence over literal substrings, then regular expressions.
pub(in crate::audit) fn resolve_query<'a>(
    ranked: &[&'a FunctionReport],
    image_base: u64,
    query: &str,
) -> Result<&'a FunctionReport, String> {
    let missing = || format!("no function matched '{query}'");
    if let Some(rank) = query.strip_prefix('#') {
        return rank
            .parse::<usize>()
            .ok()
            .and_then(|n| n.checked_sub(1))
            .and_then(|n| ranked.get(n).copied())
            .ok_or_else(missing);
    }
    if let Some(hex) = query
        .strip_prefix("0x")
        .or_else(|| query.strip_prefix("0X"))
    {
        let rva =
            u64::from_str_radix(hex, 16).map_err(|_| format!("invalid function RVA '{query}'"))?;
        let va = image_base.checked_add(rva).ok_or_else(missing)?;
        return ranked
            .iter()
            .copied()
            .find(|f| f.start_va == va)
            .ok_or_else(missing);
    }
    let literal = query.trim_start_matches('~');
    if literal.is_empty() {
        return Err(missing());
    }
    let functions = || ranked.iter().copied();
    for exact in [true, false] {
        let matches = functions().filter(|f| {
            names(f).into_iter().any(|name| {
                let name = name.trim_start_matches('~');
                if exact {
                    name == literal
                } else {
                    name.contains(literal)
                }
            })
        });
        if let Some(f) = unique_match(matches, image_base, query)? {
            return Ok(f);
        }
    }
    let regex = Regex::new(query).map_err(|e| format!("invalid inspect regex '{query}': {e}"))?;
    let matches = functions().filter(|f| {
        names(f).into_iter().any(|name| {
            regex.is_match(name)
                || (f.symbol_origin == SymbolOrigin::DbgHelp
                    && regex.is_match(name.trim_start_matches('~')))
        })
    });
    unique_match(matches, image_base, query)?.ok_or_else(missing)
}

fn native_symbol(function: &FunctionReport) -> bool {
    matches!(
        function.symbol_origin,
        SymbolOrigin::Native | SymbolOrigin::Pdb
    )
}

fn artifact(binary: &Path, explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(path) = explicit {
        if !path.is_file() {
            return Err(format!("assembly object not found: {}", path.display()));
        }
        return Ok(path.to_owned());
    }
    let sibling = binary.with_extension("fma.o");
    Ok(if sibling.is_file() {
        sibling
    } else {
        binary.to_owned()
    })
}

// Compare the raw and demangled spellings the external viewer can search.
// In particular, different Rust hashes can produce the same short selector.
fn bridge_name_matches(raw: &str, selector: &str) -> bool {
    use msvc_demangler::DemangleFlags;

    raw.contains(selector)
        || rustc_demangle::try_demangle(raw)
            .is_ok_and(|name| format!("{name:#}").contains(selector))
        || msvc_demangler::demangle(raw, DemangleFlags::COMPLETE)
            .is_ok_and(|name| name.contains(selector))
        || cpp_demangle::Symbol::new(raw.as_bytes()).is_ok_and(|symbol| {
            symbol
                .demangle(&cpp_demangle::DemangleOptions::default())
                .is_ok_and(|name| name.contains(selector))
        })
}

fn native_names(image: &LoadedImage) -> impl Iterator<Item = (u64, &str)> {
    image
        .native_symbols
        .iter()
        .map(|(&va, name)| (va, name.as_str()))
        .chain(image.functions.iter().filter_map(|span| {
            let name = span.raw_name.as_deref()?;
            let indexed_name = image.native_symbols.get(&span.start_va).map(String::as_str);
            (indexed_name != Some(name)).then_some((span.start_va, name))
        }))
}

fn bridge_ambiguity(
    image: &LoadedImage,
    function: &FunctionReport,
    selected_va: u64,
) -> Result<(), String> {
    if let Some((other_va, _)) = native_names(image).find(|&(va, name)| {
        va != selected_va
            && (name == function.raw_name || bridge_name_matches(name, &function.short_name))
    }) {
        let coordinate = other_va.checked_sub(image.image_base).map_or_else(
            || format!("VA {other_va:#x}"),
            |rva| format!("RVA {rva:#x}"),
        );
        return Err(format!(
            "cargo asm selector '{}' also matches a symbol at {coordinate}",
            function.short_name
        ));
    }
    Ok(())
}

fn check_bridge_artifact(
    binary: &Path,
    path: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
) -> Result<(), String> {
    if function.short_name.is_empty() || function.raw_name.is_empty() {
        return Err("cargo asm requires a usable symbol name".into());
    }
    bridge_ambiguity(image, function, function.start_va)?;
    let alternate;
    let image = if path == binary {
        image
    } else {
        alternate = crate::audit::loader::load_image(path, false)
            .map_err(|error| format!("could not verify symbols in {}: {error}", path.display()))?;
        &alternate
    };
    let selected_va = native_names(image)
        .find(|&(va, name)| {
            name == function.raw_name && (path != binary || va == function.start_va)
        })
        .map(|(va, _)| va)
        .ok_or_else(|| {
            format!(
                "cargo asm symbol '{}' could not be verified in {}",
                function.short_name,
                path.display()
            )
        })?;
    if path != binary {
        bridge_ambiguity(image, function, selected_va)?;
    }
    Ok(())
}

fn bridge_args(
    path: &Path,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Vec<std::ffi::OsString> {
    let mut args = vec![
        "asm".into(),
        "--file".into(),
        path.as_os_str().to_owned(),
        "--intel".into(),
    ];
    if opts.mca {
        // cargo-show-asm's -M value starts with a dash; '=' is required by its parser.
        args.extend([
            "--mca".into(),
            format!("-M=-mcpu={}", opts.mcpu).into(),
            "-M=-bottleneck-analysis".into(),
        ]);
    }
    args.extend(["--".into(), function.short_name.clone().into()]);
    args
}

// Quote for the native interactive shell (PowerShell on Windows, POSIX elsewhere).
// The external process itself always receives OS strings directly, never shell text.
fn quote(value: &str) -> String {
    if !value.is_empty()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_./:-=,".contains(&b))
    {
        return value.to_owned();
    }
    if cfg!(windows) {
        format!("'{}'", value.replace('\'', "''"))
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

fn command_line(args: &[std::ffi::OsString]) -> String {
    let mut out = String::from("cargo");
    for arg in args {
        out.push(' ');
        out.push_str(&quote(&arg.to_string_lossy()));
    }
    out
}

fn audit_command(
    binary: &Path,
    function: &FunctionReport,
    image_base: u64,
    opts: &InspectOptions<'_>,
    action: &str,
) -> Result<String, String> {
    // Names (including inferred and JIT names) can collide, and ranks change
    // with sorting and filtering. The image-relative start address identifies
    // this span in the same audited artifact regardless of the displayed list.
    let rva = function_rva(function, image_base)?;
    let binary_arg = if binary.as_os_str().as_encoded_bytes().starts_with(b"-") {
        // Keep a relative path that looks like a flag positional.
        Path::new(".").join(binary).into_os_string()
    } else {
        binary.as_os_str().to_owned()
    };
    let mut args = vec!["fma".into(), "audit".into(), binary_arg];
    if let Some(pdb) = &opts.audit.pdb {
        args.extend(["--pdb".into(), pdb.as_os_str().to_owned()]);
    }
    if let Some(dbghelp) = &opts.audit.dbghelp {
        args.push("--dbghelp".into());
        if let DbgHelpConfig::Explicit(path) = dbghelp {
            args.push(path.as_os_str().to_owned());
        }
        if opts.audit.dbghelp_no_map {
            args.push("--dbghelp-no-map".into());
        }
        if opts.audit.dbghelp_fuzzy {
            args.push("--dbghelp-fuzzy".into());
        }
    }
    args.extend([
        "--fma-window".into(),
        opts.audit.fma_window.to_string().into(),
        "--mcpu".into(),
        opts.mcpu.into(),
    ]);
    if action == "--inspect"
        && let Some(path) = opts.fma_obj
    {
        args.extend(["--fma-obj".into(), path.as_os_str().to_owned()]);
    }
    if action == "--mca-detail"
        && let Some(tool) = &opts.audit.llvm_mca
    {
        args.extend(["--llvm-mca".into(), tool.as_os_str().to_owned()]);
    }
    args.extend([action.into(), format!("0x{rva:x}").into()]);
    Ok(command_line(&args))
}

/// Exact inspection of a row in the audited artifact, independent of filters and rank.
pub(in crate::audit) fn inspect_replay_command(
    binary: &Path,
    function: &FunctionReport,
    image_base: u64,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    audit_command(binary, function, image_base, opts, "--inspect")
}

/// Exact built-in MCA detail for a row in the audited artifact.
pub(in crate::audit) fn mca_replay_command(
    binary: &Path,
    function: &FunctionReport,
    image_base: u64,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    audit_command(binary, function, image_base, opts, "--mca-detail")
}

fn fast_command(function: &FunctionReport, cpu: &str) -> String {
    command_line(&[
        "asm".into(),
        "--release".into(),
        format!("--target-cpu={cpu}").into(),
        "-C=llvm-args=-fp-contract=fast".into(),
        "--rust".into(),
        "--intel".into(),
        "--".into(),
        function.short_name.clone().into(),
    ])
}

/// Print exact replay commands in the same order as the displayed rows.
pub(in crate::audit) fn print_asm_commands(
    binary: &Path,
    ranked: &[&FunctionReport],
    image_base: u64,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    artifact(binary, opts.fma_obj)?;
    let mut out = String::from("  Function replay commands (copy to run):\n");
    let mut name_counts = HashMap::new();
    if opts.fast_mode_hint {
        for function in ranked {
            *name_counts
                .entry(function.short_name.as_str())
                .or_insert(0usize) += 1;
        }
    }
    for function in ranked {
        let _ = writeln!(
            out,
            "    $ {}",
            inspect_replay_command(binary, function, image_base, opts)?
        );
        if opts.mca {
            let _ = writeln!(
                out,
                "    $ {}",
                mca_replay_command(binary, function, image_base, opts)?
            );
        }
        if native_symbol(function)
            && !function.short_name.is_empty()
            && name_counts.get(function.short_name.as_str()) == Some(&1)
        {
            let _ = writeln!(
                out,
                "    Fast-mode source hint: $ {}",
                fast_command(function, opts.mcpu)
            );
        }
    }
    Ok(out)
}

/// Return an actual tool result, or a diagnostic explaining why we fall back.
/// No target code is executed; only cargo-show-asm's static file mode is used.
fn run_bridge(
    path: &Path,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    let args = bridge_args(path, function, opts);
    let output = Command::new("cargo")
        .args(&args)
        .output()
        .map_err(|e| format!("cargo asm could not start: {e}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() || stdout.trim().is_empty() {
        let detail = stderr
            .lines()
            .find(|line| !line.trim().is_empty())
            .or_else(|| stdout.lines().find(|line| !line.trim().is_empty()))
            .unwrap_or("no assembly output");
        return Err(format!("cargo asm ({}): {detail}", output.status));
    }
    let mut result = stdout.into_owned();
    if !stderr.trim().is_empty() {
        let _ = writeln!(result, "\n  cargo asm diagnostics:\n{stderr}");
    }
    Ok(result)
}

/// Inspect the selected function from the original audit image; the optional
/// object is only passed to the symbol-aware external viewer. Its addresses
/// cannot be assumed to match those of the linked binary.
pub(in crate::audit) fn inspect_function(
    binary: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    inspect_with_bridge(binary, image, function, opts, run_bridge)
}

fn inspect_with_bridge(
    binary: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
    bridge: impl FnOnce(&Path, &FunctionReport, &InspectOptions<'_>) -> Result<String, String>,
) -> Result<String, String> {
    let path = artifact(binary, opts.fma_obj)?;
    if opts.mca
        && let Some(tool) = opts.audit.llvm_mca.as_deref()
    {
        crate::audit::mca::discover_llvm_mca(Some(tool))?;
    }
    let rva = function_rva(function, image.image_base)?;
    let origin = function.symbol_origin;
    let inferred = if origin == SymbolOrigin::DbgHelp {
        " (inferred)"
    } else {
        ""
    };
    let mut out = format!(
        "=== cargo-fma audit --inspect: {} (rva=0x{rva:06x} | origin={origin:?}{inferred}) ===\n",
        binary.display()
    );
    if native_symbol(function) {
        if let Err(reason) = check_bridge_artifact(binary, &path, image, function) {
            let _ = writeln!(out, "  {reason}");
        } else {
            let _ = writeln!(
                out,
                "  [Option A] Spawning: {}",
                command_line(&bridge_args(&path, function, opts))
            );
            match bridge(&path, function, opts) {
                Ok(assembly) => {
                    if opts.mca {
                        // Some versions accept but ignore MCA flags in file mode.
                        let command = mca_replay_command(binary, function, image.image_base, opts)?;
                        let _ = writeln!(
                            out,
                            "  MCA flags forwarded. For built-in MCA results:\n    $ {command}"
                        );
                    }
                    out.push_str(&assembly);
                    return Ok(out);
                }
                Err(error) => {
                    let _ = writeln!(
                        out,
                        "  {error}\n  Hint: cargo install cargo-show-asm --features disasm"
                    );
                }
            }
        }
    }
    if opts.mca {
        let command = mca_replay_command(binary, function, image.image_base, opts)?;
        return Err(format!(
            "{out}Annotated inspection cannot run llvm-mca. Use --mca-detail for the same selector:\n    $ {command}"
        ));
    }
    let _ = writeln!(
        out,
        "  [Option A Fallback] Using annotated iced-x86 disassembler (audited image).\n"
    );
    out.push_str(&annotated_disassembly(
        image,
        function,
        opts.audit.fma_window,
    )?);
    Ok(out)
}

fn string_hash(value: &str) -> u64 {
    value.bytes().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn indexed_string(bytes: &[u8], hash: u64) -> Option<String> {
    // Both ASCII and UTF-16LE index entries hash the logical UTF-8 bytes.
    // Matching that hash prevents choosing an ASCII prefix of a wide literal.
    // Bound the display, not the hash validation, and escape terminal controls.
    let display = |value: &str| {
        let truncated: String = value.chars().take(256).collect();
        if truncated.len() < value.len() {
            format!("# {truncated:?}...")
        } else {
            format!("# {value:?}")
        }
    };
    if let Some(end) = bytes.iter().position(|&byte| byte == 0)
        && let Ok(value) = std::str::from_utf8(&bytes[..end])
        && !value.is_empty()
        && string_hash(value) == hash
    {
        return Some(display(value));
    }
    let mut words = Vec::new();
    for &pair in bytes.as_chunks::<2>().0 {
        let word = u16::from_le_bytes(pair);
        if word == 0 {
            let value = String::from_utf16(&words).ok()?;
            return (!value.is_empty() && string_hash(&value) == hash).then(|| display(&value));
        }
        words.push(word);
    }
    None
}

fn data_comment(image: &LoadedImage, instr: &Instruction) -> Option<String> {
    if !instr.is_ip_rel_memory_operand() {
        return None;
    }
    let va = instr.ip_rel_memory_address();
    let (&base, section) = image.rdata_bytes.range(..=va).next_back()?;
    let offset = usize::try_from(va.checked_sub(base)?).ok()?;
    let bytes = section.get(offset..)?;
    let size = instr.memory_size();
    let width = match size.element_type() {
        MemorySize::Float32 => 4,
        MemorySize::Float64 => 8,
        _ => {
            return image
                .rdata_strings
                .get(&va)
                .and_then(|&hash| indexed_string(bytes, hash));
        }
    };
    let values = bytes.get(..size.size())?;
    let count = values.len() / width;
    if count == 0 {
        return None;
    }
    let elements: Vec<_> = values
        .chunks_exact(width)
        .map(|part| {
            if width == 4 {
                format!(
                    "{:?}",
                    f32::from_le_bytes(part.try_into().expect("four-byte chunk"))
                )
            } else {
                format!(
                    "{:?}",
                    f64::from_le_bytes(part.try_into().expect("eight-byte chunk"))
                )
            }
        })
        .collect();
    let ty = if width == 4 { "f32" } else { "f64" };
    Some(if count == 1 {
        format!("# {ty} = {}", elements[0])
    } else if elements.iter().all(|element| *element == elements[0]) {
        format!("# {ty}x{count} = {}", elements[0])
    } else {
        format!("# {ty}x{count} = [{}]", elements.join(", "))
    })
}

fn vector_register_capacity(instructions: &[Instruction]) -> u8 {
    // EVEX vector operands can address 32 vector registers even at 128/256
    // bits. Look for actual vector operands, including VSIB indexes.
    if instructions.iter().any(|instr| {
        instr.encoding() == EncodingKind::EVEX
            && (instr.memory_index().is_vector_register()
                || (0..instr.op_count()).any(|i| {
                    instr.op_kind(i) == OpKind::Register
                        && instr.op_register(i).is_vector_register()
                }))
    }) {
        32
    } else {
        16
    }
}

fn annotated_disassembly(
    image: &LoadedImage,
    function: &FunctionReport,
    window: usize,
) -> Result<String, String> {
    let span = image
        .functions
        .iter()
        .find(|span| span.start_va == function.start_va && span.end_va == function.end_va)
        .ok_or_else(|| format!("function bytes unavailable at {:#x}", function.start_va))?;
    let instructions: Vec<_> =
        Decoder::with_ip(64, &span.bytes, span.start_va, DecoderOptions::NONE)
            .into_iter()
            .collect();
    let annotations = instruction_annotations(&instructions, image, window);
    let mut formatter = IntelFormatter::new();
    let formatting = formatter.options_mut();
    formatting.set_first_operand_char_index(10);
    formatting.set_space_after_operand_separator(true);
    formatting.set_space_between_memory_add_operators(true);
    formatting.set_rip_relative_addresses(true);
    formatting.set_hex_prefix("0x");
    formatting.set_hex_suffix("");
    formatting.set_uppercase_hex(false);
    let pressure = if let Some(pressure) = &function.pressure {
        Some(pressure.clone())
    } else {
        // Inspect is opt-in; calculate pressure for this span only if the
        // caller did not already request it in the whole-image audit.
        super::Worker::new()
            .analyze::<true>(image, span, window)?
            .pressure
    };
    let mut out = format!(
        "  {}: // {} insns",
        display_name(&function.short_name, function.symbol_origin),
        function.stats.total_instructions()
    );
    if let Some(p) = &pressure {
        let capacity = vector_register_capacity(&instructions);
        let _ = write!(
            out,
            " | Peak Vec={}/{capacity} (Loop {}) | Spills={} direct + {} folded",
            p.peak_vec, p.loop_peak_vec, p.direct_spills, p.folded_spills
        );
        match image.abi {
            CallAbi::Win64 => {
                let _ = write!(
                    out,
                    " | Win64: {} volatile low 128-bit lanes, XMM6-XMM15 nonvolatile, upper vector bits volatile",
                    capacity - 10
                );
            }
            CallAbi::SysV => out.push_str(" | SysV: all vector registers volatile"),
            CallAbi::Unknown => out.push_str(" | ABI unknown"),
        }
    }
    out.push('\n');
    let mut text = String::new();
    for (instr, annotation) in instructions.iter().zip(annotations) {
        let offset = usize::try_from(
            instr
                .ip()
                .checked_sub(span.start_va)
                .ok_or("instruction VA precedes span")?,
        )
        .map_err(|_| "instruction offset overflow")?;
        let bytes = span
            .bytes
            .get(
                offset
                    ..offset
                        .checked_add(instr.len())
                        .ok_or("instruction length overflow")?,
            )
            .ok_or("instruction bytes outside span")?;
        if annotation.block_start {
            let _ = writeln!(out, "  .L{:x}:", instr.ip());
        }
        let hex = bytes
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(" ");
        text.clear();
        if instr.is_invalid() {
            text.push_str("<invalid/inline data>");
        } else {
            formatter.format(instr, &mut text);
        }
        let _ = write!(out, "    0x{:016x}  {:<44} {:<46}", instr.ip(), hex, text);
        if annotation.loop_depth != 0 {
            let _ = write!(out, " [L{}]", annotation.loop_depth);
        }
        for tag in annotation.tags {
            let _ = write!(out, " [{tag}]");
        }
        if let Some(comment) = data_comment(image, instr) {
            let _ = write!(out, " {comment}");
        }
        out.push('\n');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audit::model::FunctionSpan;

    fn function(va: u64, name: &str, origin: SymbolOrigin) -> FunctionReport {
        FunctionReport {
            start_va: va,
            end_va: va + 1,
            short_name: name.into(),
            full_name: name.into(),
            raw_name: name.into(),
            symbol_origin: origin,
            ..Default::default()
        }
    }

    #[test]
    fn queries_follow_ranking_and_image_base() {
        let a = function(0x140001000, "math::transform", SymbolOrigin::Native);
        let b = function(0x140002000, "~math::rotate", SymbolOrigin::DbgHelp);
        let ranked = [&b, &a];
        assert_eq!(
            resolve_query(&ranked, 0x140000000, "#1").unwrap().start_va,
            b.start_va
        );
        assert_eq!(
            resolve_query(&ranked, 0x140000000, "0x1000")
                .unwrap()
                .start_va,
            a.start_va
        );
        assert_eq!(
            resolve_query(&ranked, 0x140000000, "transform")
                .unwrap()
                .start_va,
            a.start_va
        );
        assert_eq!(
            resolve_query(&ranked, 0x140000000, "math::rot.*")
                .unwrap()
                .start_va,
            b.start_va
        );
        for bad in ["#0", "#3", "0x1001", "unknown", "", "~"] {
            assert!(resolve_query(&ranked, 0x140000000, bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn ambiguous_names_list_all_candidate_rvas() {
        let base = 0x400000;
        let mut a = function(base + 0x10, "math::rotate", SymbolOrigin::Native);
        a.full_name = "math::rotate::h1234567890abcdef".into();
        let b = function(base + 0x20, "~math::rotate", SymbolOrigin::DbgHelp);
        let c = function(base + 0x30, "math::rotate_wide", SymbolOrigin::Pdb);
        let ranked = [&c, &b, &a];
        for (query, expected) in [
            ("math::rotate", &[0x20, 0x10][..]),
            ("rotate", &[0x30, 0x20, 0x10][..]),
            ("^math::rotate(_wide)?$", &[0x30, 0x20, 0x10][..]),
            ("^math::rotate$", &[0x20, 0x10][..]),
        ] {
            let error = resolve_query(&ranked, base, query).unwrap_err();
            assert!(error.contains("ambiguous"), "{error}");
            let candidates: Vec<_> = error.lines().skip(1).collect();
            assert_eq!(candidates.len(), expected.len(), "{error}");
            for (candidate, rva) in candidates.iter().zip(expected) {
                assert!(candidate.starts_with(&format!("  0x{rva:x}  ")), "{error}");
            }
            assert!(error.contains("~math::rotate (DbgHelp)"), "{error}");
        }
        assert!(std::ptr::eq(
            resolve_query(&ranked, base, &a.full_name).unwrap(),
            &a
        ));
        assert!(std::ptr::eq(
            resolve_query(&ranked, base, "0x20").unwrap(),
            &b
        ));
    }

    #[test]
    fn commands_keep_origins_flags_and_mca_parser_syntax() {
        let a = function(1, "math::transform", SymbolOrigin::Pdb);
        let b = function(2, "~math::rotate<T>", SymbolOrigin::DbgHelp);
        let audit = AuditConfig {
            dbghelp: Some(DbgHelpConfig::Auto),
            dbghelp_fuzzy: true,
            ..Default::default()
        };
        let opts = InspectOptions {
            fma_obj: None,
            mca: true,
            mcpu: "znver2",
            fast_mode_hint: true,
            audit: &audit,
        };
        let binary = Path::new("a b.exe");
        let commands = print_asm_commands(binary, &[&a, &b], 0, &opts).unwrap();
        let bridge = command_line(&bridge_args(binary, &a, &opts));
        assert_eq!(
            bridge,
            "cargo asm --file 'a b.exe' --intel --mca -M=-mcpu=znver2 -M=-bottleneck-analysis -- math::transform"
        );
        assert!(
            commands.contains("cargo fma audit 'a b.exe' --dbghelp --dbghelp-fuzzy --fma-window 8 --mcpu znver2 --inspect 0x2"),
            "{commands}"
        );
        assert!(commands.contains("--inspect 0x1"), "{commands}");
        assert!(commands.contains("--mca-detail 0x1"), "{commands}");
        assert!(commands.contains("--mca-detail 0x2"), "{commands}");
        assert!(commands.contains("cargo asm --release --target-cpu=znver2 -C=llvm-args=-fp-contract=fast --rust --intel -- math::transform"), "{commands}");
        assert!(!commands.contains("~math"));
    }

    #[test]
    fn exact_replay_covers_every_row_and_preserves_audit_options() {
        let binary = Path::new("image 'nightly'.exe");
        let audit = AuditConfig {
            pdb: Some("symbols with spaces.pdb".into()),
            dbghelp: Some(DbgHelpConfig::Explicit("debug provider.dll".into())),
            dbghelp_no_map: true,
            dbghelp_fuzzy: true,
            fma_window: 21,
            llvm_mca: Some("tool directory/llvm-mca".into()),
            ..Default::default()
        };
        let opts = InspectOptions {
            fma_obj: None,
            mca: true,
            mcpu: "skylake-avx512",
            fast_mode_hint: false,
            audit: &audit,
        };
        let base = 0x1000;
        let functions = [
            function(base + 4, "math::same", SymbolOrigin::Native),
            function(base + 2, "math::same", SymbolOrigin::Pdb),
            function(base + 1, "~same", SymbolOrigin::DbgHelp),
            function(base + 3, "sub_3", SymbolOrigin::Synthetic),
            function(base + 5, "Jit::Same", SymbolOrigin::RyuJit),
        ];
        let ranked: Vec<_> = functions.iter().collect();
        let commands = print_asm_commands(binary, &ranked, base, &opts).unwrap();
        let lines: Vec<_> = commands.lines().skip(1).collect();
        assert_eq!(lines.len(), 2 * ranked.len());
        let quoted_binary = if cfg!(windows) {
            "'image ''nightly''.exe'"
        } else {
            "'image '\\''nightly'\\''.exe'"
        };
        for (pair, function) in lines.as_chunks::<2>().0.iter().zip(ranked.iter().copied()) {
            for (line, flag) in pair.iter().zip(["--inspect", "--mca-detail"]) {
                assert!(
                    line.starts_with(&format!("    $ cargo fma audit {quoted_binary} --pdb 'symbols with spaces.pdb' --dbghelp 'debug provider.dll' --dbghelp-no-map --dbghelp-fuzzy --fma-window 21 --mcpu skylake-avx512")),
                    "{line}"
                );
                let (args, selector) = line.rsplit_once(&format!(" {flag} ")).unwrap();
                assert_eq!(
                    args.contains("--llvm-mca 'tool directory/llvm-mca'"),
                    flag == "--mca-detail"
                );
                assert!(std::ptr::eq(
                    resolve_query(&ranked, base, selector).unwrap(),
                    function
                ));
            }
        }
        let opts = InspectOptions {
            fma_obj: Some(Path::new("object file.fma.o")),
            ..opts
        };
        assert!(
            inspect_replay_command(binary, ranked[0], base, &opts)
                .unwrap()
                .ends_with("--fma-obj 'object file.fma.o' --inspect 0x4")
        );
        assert!(
            mca_replay_command(binary, ranked[0], base, &opts)
                .unwrap()
                .ends_with("--llvm-mca 'tool directory/llvm-mca' --mca-detail 0x4")
        );
        let dash_path = Path::new("-image.exe");
        let positional = Path::new(".").join(dash_path);
        assert!(
            inspect_replay_command(dash_path, ranked[0], base, &opts)
                .unwrap()
                .starts_with(&format!(
                    "cargo fma audit {} ",
                    quote(positional.to_str().unwrap())
                ))
        );
    }

    #[test]
    fn fallback_commands_round_trip_duplicate_function_identity() {
        let base = 0x140000000;
        let audit = AuditConfig::default();
        let opts = InspectOptions {
            fma_obj: None,
            mca: false,
            mcpu: "znver2",
            fast_mode_hint: false,
            audit: &audit,
        };
        for origin in [
            SymbolOrigin::DbgHelp,
            SymbolOrigin::RyuJit,
            SymbolOrigin::Synthetic,
        ] {
            let a = function(base, "~same::method", origin);
            let b = function(base + 0x100, "~same::method", origin);
            let image = LoadedImage {
                image_base: base,
                functions: vec![
                    FunctionSpan {
                        start_va: a.start_va,
                        end_va: a.end_va,
                        bytes: vec![0x90],
                        ..Default::default()
                    },
                    FunctionSpan {
                        start_va: b.start_va,
                        end_va: b.end_va,
                        bytes: vec![0xc3],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            let binary = Path::new("duplicate.asm");
            let displayed = [&b, &a];
            let commands = print_asm_commands(binary, &displayed, base, &opts).unwrap();
            let selectors: Vec<_> = commands
                .lines()
                .filter_map(|line| line.split_once(" --inspect ").map(|(_, selector)| selector))
                .collect();
            assert_eq!(selectors, ["0x100", "0x0"], "{commands}");
            // Replaying the actual emitted selectors in a new ranking or a
            // reduced result set must never select the other same-name span.
            for (selector, expected) in selectors.iter().zip(displayed) {
                for ranking in [[&a, &b], [&b, &a]] {
                    let resolved = resolve_query(&ranking, base, selector).unwrap();
                    assert!(std::ptr::eq(resolved, expected));
                    let out = inspect_function(binary, &image, resolved, &opts).unwrap();
                    let bytes = if expected.start_va == a.start_va {
                        "90"
                    } else {
                        "c3"
                    };
                    assert!(
                        out.contains(&format!("0x{:016x}  {bytes}", expected.start_va)),
                        "{out}"
                    );
                }
                assert!(std::ptr::eq(
                    resolve_query(&[expected], base, selector).unwrap(),
                    expected
                ));
                let other = if std::ptr::eq(expected, &a) { &b } else { &a };
                assert!(resolve_query(&[other], base, selector).is_err());
            }
        }
    }

    #[test]
    fn fallback_rva_selectors_use_checked_full_width_addresses() {
        let audit = AuditConfig::default();
        let opts = InspectOptions {
            fma_obj: None,
            mca: false,
            mcpu: "znver2",
            fast_mode_hint: false,
            audit: &audit,
        };
        let binary = Path::new("large.exe");
        let base = 0x1000;
        let f = function(u64::MAX - 1, "#1", SymbolOrigin::Synthetic);
        let command = print_asm_commands(binary, &[&f], base, &opts).unwrap();
        let (_, selector) = command.trim_end().split_once(" --inspect ").unwrap();
        assert_eq!(selector, "0xffffffffffffeffe");
        assert!(std::ptr::eq(
            resolve_query(&[&f], base, selector).unwrap(),
            &f
        ));
        assert!(std::ptr::eq(
            resolve_query(&[&f], base, "0XFFFFFFFFFFFFEFFE").unwrap(),
            &f
        ));
        for invalid in [
            "0x",
            "0xgg",
            "0x10000000000000000",
            "0xffffffffffffffff",
            "0x1",
        ] {
            assert!(resolve_query(&[&f], base, invalid).is_err(), "{invalid}");
        }
        let before_base = function(base - 1, "bad", SymbolOrigin::Synthetic);
        assert!(print_asm_commands(binary, &[&before_base], base, &opts).is_err());
    }

    #[test]
    fn annotated_fallback_shows_real_bytes_and_float_comment() {
        // mulps xmm0, [rip + 0x19]; addps xmm1,xmm0; ret
        let bytes = vec![0x0f, 0x59, 0x05, 0x19, 0, 0, 0, 0x0f, 0x58, 0xc8, 0xc3];
        let mut image = LoadedImage::default();
        image.functions.push(FunctionSpan {
            start_va: 0x1000,
            end_va: 0x100b,
            bytes,
            ..Default::default()
        });
        image
            .rdata_bytes
            .insert(0x1020, 0.5f32.to_le_bytes().repeat(4));
        let mut f = function(0x1000, "sub_1000", SymbolOrigin::Synthetic);
        f.end_va = 0x100b;
        let out = annotated_disassembly(&image, &f, 8).unwrap();
        assert!(
            out.contains("0x0000000000001000") && out.contains("0f 59 05 19 00 00 00"),
            "{out}"
        );
        assert!(
            out.contains("mulps     xmm0, [rip + 0x19]")
                && out.contains("[UNFUSED-FMA]")
                && out.contains("# f32x4 = 0.5"),
            "{out}"
        );
    }

    #[test]
    fn disassembly_reports_vector_capacity_and_abi_from_the_audited_span() {
        let binary = Path::new("program.exe");
        let audit = AuditConfig::default();
        let opts = InspectOptions {
            fma_obj: None,
            mca: false,
            mcpu: "skylake-avx512",
            fast_mode_hint: false,
            audit: &audit,
        };
        let vex = &[0xc5, 0xf8, 0x58, 0xc1, 0xc3]; // vaddps xmm0,xmm0,xmm1; ret
        let evex = &[0x62, 0xf1, 0x7c, 0x08, 0x58, 0xc1, 0xc3]; // EVEX.128 vaddps
        let mask_only = &[0xc5, 0xf8, 0x90, 0xca, 0xc3]; // kmovw k1,k2; ret
        for (bytes, abi, capacity, convention) in [
            (&vex[..], CallAbi::Win64, 16, "Win64: 6 volatile"),
            (&evex[..], CallAbi::Win64, 32, "Win64: 22 volatile"),
            (
                &evex[..],
                CallAbi::SysV,
                32,
                "SysV: all vector registers volatile",
            ),
            (&vex[..], CallAbi::Unknown, 16, "ABI unknown"),
            (
                &mask_only[..],
                CallAbi::SysV,
                16,
                "SysV: all vector registers volatile",
            ),
        ] {
            let mut f = function(0x1000, "math::inferred", SymbolOrigin::DbgHelp);
            f.end_va = f.start_va + bytes.len() as u64;
            let image = LoadedImage {
                abi,
                functions: vec![FunctionSpan {
                    start_va: f.start_va,
                    end_va: f.end_va,
                    bytes: bytes.to_vec(),
                    ..Default::default()
                }],
                ..Default::default()
            };
            let output = inspect_function(binary, &image, &f, &opts).unwrap();
            assert!(output.contains("origin=DbgHelp (inferred)"), "{output}");
            assert!(output.contains("  ~math::inferred:"), "{output}");
            assert!(output.contains(&format!("/{capacity} (Loop ")), "{output}");
            assert_eq!(output.contains("[EVEX]"), capacity == 32, "{output}");
            assert!(output.contains(convention), "{output}");
        }
    }

    #[test]
    fn string_comments_use_original_data_not_hash() {
        let instr = Decoder::with_ip(
            64,
            &[0x48, 0x8d, 0x05, 0x19, 0, 0, 0],
            0x1000,
            DecoderOptions::NONE,
        )
        .decode();
        let mut image = LoadedImage::default();
        image.rdata_strings.insert(0x1020, string_hash("transform"));
        image.rdata_bytes.insert(0x1020, b"transform\0".to_vec());
        assert_eq!(
            data_comment(&image, &instr).as_deref(),
            Some("# \"transform\"")
        );
        image.rdata_strings.insert(0x1020, string_hash("rotate"));
        image.rdata_bytes.insert(
            0x1020,
            "rotate"
                .encode_utf16()
                .chain([0])
                .flat_map(u16::to_le_bytes)
                .collect(),
        );
        assert_eq!(
            data_comment(&image, &instr).as_deref(),
            Some("# \"rotate\"")
        );
        image.rdata_strings.insert(0x1020, string_hash("日本語"));
        image.rdata_bytes.insert(
            0x1020,
            "日本語"
                .encode_utf16()
                .chain([0])
                .flat_map(u16::to_le_bytes)
                .collect(),
        );
        assert_eq!(
            data_comment(&image, &instr).as_deref(),
            Some("# \"日本語\"")
        );
    }

    #[test]
    fn bridge_success_and_failure_preserve_origin_and_fallback() {
        let audit = AuditConfig::default();
        let opts = InspectOptions {
            fma_obj: None,
            mca: true,
            mcpu: "znver2",
            fast_mode_hint: false,
            audit: &audit,
        };
        let image = LoadedImage {
            image_base: 0x1000,
            native_symbols: [(0x1000, "math::transform".into())].into(),
            functions: vec![FunctionSpan {
                start_va: 0x1000,
                end_va: 0x1001,
                bytes: vec![0xc3],
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut f = function(0x1000, "math::transform", SymbolOrigin::Pdb);
        let binary = Path::new("example.exe");
        let output = inspect_with_bridge(binary, &image, &f, &opts, |path, selected, _| {
            assert_eq!(path, binary);
            assert_eq!(selected.short_name, "math::transform");
            Ok("actual external assembly\n".into())
        })
        .unwrap();
        assert!(output.contains("origin=Pdb") && output.contains("actual external assembly"));
        assert!(output.contains("MCA flags forwarded") && !output.contains("Option A Fallback"));
        let error = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Err("cargo asm requires disasm feature".into())
        })
        .unwrap_err();
        assert!(error.contains("cargo asm requires disasm feature"));
        assert!(error.contains("cargo install cargo-show-asm --features disasm"));
        assert!(error.contains("--mca-detail"));
        let opts = InspectOptions { mca: false, ..opts };
        let output = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Err("cargo asm requires disasm feature".into())
        })
        .unwrap();
        assert!(output.contains("cargo asm requires disasm feature"));
        assert!(output.contains("cargo install cargo-show-asm --features disasm"));
        assert!(
            output.contains("Option A Fallback")
                && output.contains("ret")
                && output.contains("Peak Vec=0")
        );
        f.symbol_origin = SymbolOrigin::RyuJit;
        // This path must not invoke cargo at all.
        let output = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            panic!("RyuJIT must use the built-in disassembler");
        })
        .unwrap();
        assert!(output.contains("origin=RyuJit") && !output.contains("Spawning:"));
        assert_eq!(inspect_function(binary, &image, &f, &opts).unwrap(), output);
    }

    #[test]
    fn colliding_native_selectors_skip_external_viewer_for_exact_rva() {
        let opts = InspectOptions {
            fma_obj: None,
            mca: false,
            mcpu: "znver2",
            fast_mode_hint: false,
            audit: &AuditConfig::default(),
        };
        let base = 0x1000;
        let start = base + 0x10;
        let mut f = function(start, "math::rotate", SymbolOrigin::Native);
        f.raw_name = "_ZN4math6rotate17h1234567890abcdefE".into();
        for collision in [
            f.raw_name.as_str(),
            "_ZN4math6rotate17hfedcba0987654321E",
            "math::rotate_wide",
        ] {
            let image = LoadedImage {
                image_base: base,
                native_symbols: [(start, f.raw_name.clone()), (base + 0x20, collision.into())]
                    .into(),
                functions: vec![FunctionSpan {
                    start_va: start,
                    end_va: start + 1,
                    bytes: vec![0xc3],
                    ..Default::default()
                }],
                ..Default::default()
            };
            let selected = resolve_query(&[&f], base, "0x10").unwrap();
            let output = inspect_with_bridge(
                Path::new("program.exe"),
                &image,
                selected,
                &opts,
                |_, _, _| panic!("ambiguous selector {collision} must use audited bytes"),
            )
            .unwrap();
            assert!(
                output.contains("also matches a symbol at RVA 0x20"),
                "{output}"
            );
            assert!(output.contains("Option A Fallback"), "{output}");
            assert!(output.contains("0x0000000000001010  c3"), "{output}");
        }
    }

    #[test]
    fn selects_only_the_matching_sibling_or_explicit_object() {
        let dir = std::env::temp_dir().join(format!(
            "cargo-fma-inspect-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        struct Scratch(PathBuf);
        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let scratch = Scratch(dir);
        let binary = scratch.0.join("program.exe");
        let sibling = scratch.0.join("program.fma.o");
        let unrelated = scratch.0.join("unrelated.fma.o");
        std::fs::write(&unrelated, []).unwrap();
        assert_eq!(artifact(&binary, None).unwrap(), binary);
        std::fs::write(&sibling, []).unwrap();
        assert_eq!(artifact(&binary, None).unwrap(), sibling);
        assert_eq!(artifact(&binary, Some(&unrelated)).unwrap(), unrelated);
        assert!(artifact(&binary, Some(&scratch.0.join("missing.o"))).is_err());

        let image = LoadedImage::default();
        let f = function(0x2000, "rotate", SymbolOrigin::Pdb);
        assert!(
            check_bridge_artifact(&binary, &binary, &image, &f)
                .unwrap_err()
                .contains("could not be verified")
        );
        assert!(
            check_bridge_artifact(&binary, &unrelated, &image, &f)
                .unwrap_err()
                .contains("could not verify symbols")
        );
        // COFF .text with two one-byte functions under distinct symbol names.
        let mut object = vec![0; 102];
        object[0..2].copy_from_slice(&0x8664u16.to_le_bytes());
        object[2..4].copy_from_slice(&1u16.to_le_bytes());
        object[8..12].copy_from_slice(&62u32.to_le_bytes());
        object[12..16].copy_from_slice(&2u32.to_le_bytes());
        object[20..25].copy_from_slice(b".text");
        object[36..40].copy_from_slice(&2u32.to_le_bytes());
        object[40..44].copy_from_slice(&60u32.to_le_bytes());
        object[56..60].copy_from_slice(&0x6000_0020u32.to_le_bytes());
        object[60..62].copy_from_slice(&[0xc3, 0xc3]);
        for (at, offset, name) in [(62, 0u32, *b"rotate"), (80, 1, *b"update")] {
            object[at..at + 6].copy_from_slice(&name);
            object[at + 8..at + 12].copy_from_slice(&offset.to_le_bytes());
            object[at + 12..at + 14].copy_from_slice(&1u16.to_le_bytes());
            object[at + 14..at + 16].copy_from_slice(&0x20u16.to_le_bytes());
            object[at + 16] = 2;
        }
        object[98..102].copy_from_slice(&4u32.to_le_bytes());
        std::fs::write(&sibling, &object).unwrap();
        check_bridge_artifact(&binary, &sibling, &image, &f).unwrap();

        object[80..86].copy_from_slice(b"rotate");
        std::fs::write(&sibling, &object).unwrap();
        assert!(
            check_bridge_artifact(&binary, &sibling, &image, &f)
                .unwrap_err()
                .contains("also matches a symbol")
        );
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct InstructionAnnotation {
    loop_depth: usize,
    block_start: bool,
    tags: Vec<&'static str>,
}

/// Cold analysis of the selected span, using the same classification and CFG
/// primitives as the audit. No annotation state is retained by ordinary audits.
fn instruction_annotations(
    instructions: &[iced_x86::Instruction],
    image: &super::LoadedImage,
    fma_window: usize,
) -> Vec<InstructionAnnotation> {
    use super::{
        AnalysisStats, IsaGen, MemMode, OpClass, SimdInstruction, SimdWidth, basic_blocks,
        callee_save_sites, classify_op, explicit_stack_access, fp_precision, instruction_encoding,
        instruction_isa, is_div_sqrt, is_fma3, is_gpr_vec_transfer, is_internal_target, is_padding,
        mark_loops, memory_mode, record_fma, scalar_stack_op, simd_width, wide_avx,
    };
    use iced_x86::{EncodingKind, FlowControl, InstructionInfoFactory, Mnemonic, OpKind};

    let mut annotations = vec![InstructionAnnotation::default(); instructions.len()];
    let mut blocks = basic_blocks(instructions, true);
    mark_loops(&mut blocks);
    for block in &blocks {
        annotations[block.start].block_start = true;
        for annotation in &mut annotations[block.start..block.end] {
            annotation.loop_depth = block.loop_depth;
        }
    }

    let (save_sites, _, _, _) = callee_save_sites(instructions, &blocks, image.abi);
    let mut factory = InstructionInfoFactory::new();
    let mut mul_defs = [None; 32];
    let mut stats = AnalysisStats::default();
    for (index, instr) in instructions.iter().enumerate() {
        let tags = &mut annotations[index].tags;
        if instr.is_invalid() {
            mul_defs.fill(None);
            continue;
        }
        if instr.flow_control() != FlowControl::Next {
            mul_defs.fill(None);
        }
        if is_padding(instr.mnemonic()) {
            continue;
        }

        if instruction_isa(instr) == IsaGen::V3 {
            tags.push("V3");
        }
        if instr.encoding() == EncodingKind::EVEX {
            tags.push("EVEX");
        }
        if save_sites[index] {
            // These are matched saves and restores from the CFG, not arbitrary
            // stack moves or every instruction in the entry and exit blocks.
            let save = instr.mnemonic() == Mnemonic::Push || instr.op0_kind() == OpKind::Memory;
            tags.push(if save { "PROLOGUE" } else { "EPILOGUE" });
        }

        let width = simd_width(instr);
        let info = factory.info(instr);
        let op = if let (Some(width), Some(enc)) = (width, instruction_encoding(instr)) {
            let precision = fp_precision(instr.mnemonic());
            let class = classify_op(instr, precision);
            let simd = SimdInstruction {
                width,
                op: class,
                mem: memory_mode(info),
                enc,
                precision,
            };
            // record_fma tracks both adjacency and windowed dependencies, with
            // precise register alias, operand access and clobber semantics.
            let before = (
                stats.unfused.adjacent_total(),
                stats.unfused.windowed_total(),
            );
            record_fma(
                instr,
                info,
                &mut stats,
                &mut mul_defs,
                simd,
                index,
                fma_window,
            );
            if before
                != (
                    stats.unfused.adjacent_total(),
                    stats.unfused.windowed_total(),
                )
            {
                tags.push("UNFUSED-FMA");
            }

            if is_fma3(instr) {
                tags.push("FMA3");
            }
            if class == OpClass::ZeroIdiom {
                tags.push("ZERO-IDIOM");
            }
            if is_div_sqrt(instr.mnemonic()) {
                tags.push("DIV/SQRT");
            }
            if is_gpr_vec_transfer(instr.mnemonic())
                && (0..instr.op_count())
                    .any(|i| instr.op_kind(i) == OpKind::Register && instr.op_register(i).is_gpr())
            {
                tags.push("GPR<->VEC");
            }
            Some(class)
        } else {
            if width.is_some() || instr.is_save_restore_instruction() {
                mul_defs.fill(None);
            }
            scalar_stack_op(instr)
        };

        if !save_sites[index]
            && explicit_stack_access(instr)
            && memory_mode(info) == MemMode::StackSpill
        {
            match op {
                Some(OpClass::Move) => tags.push("SPILL"),
                Some(OpClass::FpArith | OpClass::IntArith | OpClass::Logic | OpClass::CmpCvt) => {
                    tags.push("FOLDED-SPILL");
                }
                _ => {}
            }
        }

        match instr.mnemonic() {
            Mnemonic::Vzeroupper => {
                for def in &mut mul_defs {
                    if def.is_some_and(|d| matches!(d.width, SimdWidth::W256 | SimdWidth::W512)) {
                        *def = None;
                    }
                }
            }
            Mnemonic::Vzeroall => mul_defs.fill(None),
            _ => {}
        }
    }

    // Match avx_hazards: a block's last state-changing instruction determines
    // its output, or it passes through its input. Seed all locally dirty
    // blocks, including disconnected code, then join predecessor states by OR.
    let clears_upper = |instr: &iced_x86::Instruction| {
        instr.is_invalid() || matches!(instr.mnemonic(), Mnemonic::Vzeroupper | Mnemonic::Vzeroall)
    };
    let mut incoming = vec![false; blocks.len()];
    let mut work = Vec::new();
    let transfers: Vec<_> = blocks
        .iter()
        .enumerate()
        .map(|(index, block)| {
            let transfer = instructions[block.start..block.end]
                .iter()
                .rev()
                .find_map(|instr| {
                    if clears_upper(instr) {
                        Some(false)
                    } else if wide_avx(instr) {
                        Some(true)
                    } else {
                        None
                    }
                });
            if transfer == Some(true) {
                work.push(index);
            }
            transfer
        })
        .collect();
    while let Some(index) = work.pop() {
        for successor in blocks[index].successors.into_iter().flatten() {
            if !incoming[successor] {
                incoming[successor] = true;
                if transfers[successor].is_none() {
                    work.push(successor);
                }
            }
        }
    }

    // Once the fixed point is known, tag each hazard site exactly once.
    for (index, block) in blocks.iter().enumerate() {
        let mut dirty = incoming[index];
        for (instr, annotation) in instructions[block.start..block.end]
            .iter()
            .zip(&mut annotations[block.start..block.end])
        {
            if clears_upper(instr) {
                dirty = false;
                continue;
            }
            if dirty {
                let legacy_sse = instr.encoding() == EncodingKind::Legacy
                    && simd_width(instr).is_some_and(|width| width != SimdWidth::Mask);
                let external_call = match instr.flow_control() {
                    FlowControl::IndirectCall => true,
                    FlowControl::Call => {
                        let target = instr.near_branch_target();
                        image.iat_thunks.contains_key(&target) || !is_internal_target(image, target)
                    }
                    _ => false,
                };
                if legacy_sse || external_call || instr.flow_control() == FlowControl::Return {
                    annotation.tags.push("SSE-AVX-HAZARD");
                }
            }
            dirty |= wide_avx(instr);
        }
    }
    annotations
}

#[cfg(test)]
mod annotation_tests {
    use super::instruction_annotations;
    use crate::audit::model::{CallAbi, LoadedImage};
    use iced_x86::{Decoder, DecoderOptions};

    fn annotations(bytes: &[u8], abi: CallAbi, window: usize) -> Vec<super::InstructionAnnotation> {
        let instructions: Vec<_> = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE)
            .into_iter()
            .collect();
        instruction_annotations(
            &instructions,
            &LoadedImage {
                abi,
                ..LoadedImage::default()
            },
            window,
        )
    }

    #[test]
    fn loop_depth_and_block_starts_match_analyzer_cfg() {
        // nop; outer: nop; inner: dec eax; jnz inner; dec ecx; jnz outer; ret
        let code = [
            0x90, 0x90, 0xff, 0xc8, 0x75, 0xfc, 0xff, 0xc9, 0x75, 0xf7, 0xc3,
        ];
        let a = annotations(&code, CallAbi::SysV, 8);
        assert_eq!(
            a.iter().map(|x| x.loop_depth).collect::<Vec<_>>(),
            [0, 1, 2, 2, 1, 1, 0]
        );
        assert_eq!(
            a.iter().map(|x| x.block_start).collect::<Vec<_>>(),
            [true, true, true, false, true, false, true]
        );
    }

    #[test]
    fn annotations_distinguish_fma_spill_zero_and_transfer() {
        let code = [
            0xc5, 0xfc, 0x58, 0xc1, // vaddps ymm0,ymm0,ymm1
            0x0f, 0x59, 0x4c, 0x24, 0x20, // mulps xmm1,[rsp+32]
            0x90, // nop
            0x0f, 0x58, 0xca, // addps xmm1,xmm2
            0x0f, 0x29, 0x4c, 0x24, 0x20, // movaps [rsp+32],xmm1
            0xc5, 0xf8, 0x77, // vzeroupper
            0xc5, 0xf8, 0x57, 0xc0, // vxorps xmm0,xmm0,xmm0
            0xc4, 0xe2, 0x75, 0xa8, 0xc2, // vfmadd213ps ymm0,ymm1,ymm2
            0xc5, 0xfd, 0xd7, 0xc1, // vpmovmskb eax,ymm1
            0x0f, 0x5e, 0xc1, // divps xmm0,xmm1
            0xc3,
        ];
        let a = annotations(&code, CallAbi::SysV, 8);
        assert!(a[0].tags.contains(&"V3"));
        assert!(a[1].tags.contains(&"FOLDED-SPILL"));
        assert!(a[1].tags.contains(&"SSE-AVX-HAZARD"));
        assert!(!a[1].tags.contains(&"UNFUSED-FMA"));
        assert!(a[3].tags.contains(&"UNFUSED-FMA"));
        assert!(a[4].tags.contains(&"SPILL"));
        assert!(!a[4].tags.contains(&"FOLDED-SPILL"));
        assert!(!a[5].tags.contains(&"SSE-AVX-HAZARD"));
        assert!(a[6].tags.contains(&"ZERO-IDIOM"));
        assert!(a[7].tags.contains(&"FMA3"));
        assert!(a[8].tags.contains(&"GPR<->VEC"));
        assert!(a[9].tags.contains(&"DIV/SQRT"));
        let narrow = annotations(&code, CallAbi::SysV, 1);
        assert!(!narrow[3].tags.contains(&"UNFUSED-FMA"));
    }

    #[test]
    fn fma3_annotations_distinguish_vex_and_evex_from_fma4_and_4fmaps() {
        let code = [
            0xc4, 0xe2, 0x75, 0xa8, 0xc2, // vfmadd213ps ymm
            0xc4, 0xe3, 0xf1, 0x68, 0xc3, 0x20, // vfmaddps xmm (FMA4)
            0x62, 0xf2, 0x75, 0x48, 0xb8, 0xc2, // vfmadd231ps zmm
            0x62, 0xf6, 0x76, 0x48, 0x56, 0xc2, // vfmaddcph zmm
            0x62, 0xf2, 0x5f, 0x48, 0x9a, 0x00, // v4fmaddps zmm
            0xc3,
        ];
        let tagged: Vec<_> = annotations(&code, CallAbi::SysV, 8)
            .iter()
            .map(|annotation| annotation.tags.contains(&"FMA3"))
            .collect();
        assert_eq!(tagged, [true, false, true, true, false, false]);
    }

    #[test]
    fn branch_join_hazard_clears_and_counts_each_site_once() {
        // test eax,eax; jz join; vaddps ymm0,ymm0,ymm1;
        // join: addps xmm0,xmm1; vzeroupper; addps xmm0,xmm1; ret
        let code = [
            0x85, 0xc0, 0x74, 0x04, 0xc5, 0xfc, 0x58, 0xc1, 0x0f, 0x58, 0xc1, 0xc5, 0xf8, 0x77,
            0x0f, 0x58, 0xc1, 0xc3,
        ];
        let a = annotations(&code, CallAbi::SysV, 8);
        let sites: Vec<_> = a
            .iter()
            .enumerate()
            .filter_map(|(i, x)| x.tags.contains(&"SSE-AVX-HAZARD").then_some(i))
            .collect();
        assert_eq!(sites, [3]);
    }

    #[test]
    fn loop_backedge_propagates_dirty_state_to_earlier_instruction() {
        // loop: addps xmm0,xmm1; vaddps ymm0,ymm0,ymm1; jnz loop; ret
        let code = [0x0f, 0x58, 0xc1, 0xc5, 0xfc, 0x58, 0xc1, 0x75, 0xf7, 0xc3];
        let a = annotations(&code, CallAbi::SysV, 8);
        assert!(a[0].tags.contains(&"SSE-AVX-HAZARD"));
        assert!(a[3].tags.contains(&"SSE-AVX-HAZARD"));
        assert!(!a[1].tags.contains(&"SSE-AVX-HAZARD"));
        assert!(!a[2].tags.contains(&"SSE-AVX-HAZARD"));
        assert_eq!(a[0].loop_depth, 1);
        assert_eq!(a[3].loop_depth, 0);
    }

    #[test]
    fn matched_nonvolatile_save_and_restore_are_not_spills() {
        // sub rsp,40; movaps [rsp+16],xmm6; add rsp,0;
        // movaps xmm6,[rsp+16]; add rsp,40; ret
        let code = [
            0x48, 0x83, 0xec, 0x28, 0x0f, 0x29, 0x74, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x00, 0x0f,
            0x28, 0x74, 0x24, 0x10, 0x48, 0x83, 0xc4, 0x28, 0xc3,
        ];
        let win = annotations(&code, CallAbi::Win64, 8);
        let sysv = annotations(&code, CallAbi::SysV, 8);
        for i in [1, 3] {
            assert!(!win[i].tags.contains(&"SPILL"));
            assert!(sysv[i].tags.contains(&"SPILL"));
        }
        assert!(win[1].tags.contains(&"PROLOGUE"));
        assert!(win[3].tags.contains(&"EPILOGUE"));
        assert!(!sysv[1].tags.contains(&"PROLOGUE"));
        assert!(!sysv[3].tags.contains(&"EPILOGUE"));
    }

    #[test]
    fn evex_and_clobber_annotations_are_exact() {
        // mulps xmm0,xmm1; xorps xmm0,xmm0; addps xmm0,xmm1;
        // vaddps zmm0,zmm0,zmm1; ret
        let code = [
            0x0f, 0x59, 0xc1, 0x0f, 0x57, 0xc0, 0x0f, 0x58, 0xc1, 0x62, 0xf1, 0x7c, 0x48, 0x58,
            0xc1, 0xc3,
        ];
        let a = annotations(&code, CallAbi::SysV, 8);
        assert!(a[1].tags.contains(&"ZERO-IDIOM"));
        assert!(!a[2].tags.contains(&"UNFUSED-FMA"));
        assert!(a[3].tags.contains(&"EVEX"));
        assert!(!a[3].tags.contains(&"V3"));
        assert!(a[4].tags.contains(&"SSE-AVX-HAZARD"));
    }
}
