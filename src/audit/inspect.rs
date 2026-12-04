//! Option A assembly viewer and static annotated fallback.
//!
//! Registered as a child of analyze so the opt-in inspector can reuse its
//! exact instruction classifiers and CFG without changing the audit hot path.
use std::borrow::Cow;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::process::Command;

use iced_x86::{
    Decoder, DecoderOptions, EncodingKind, Formatter, Instruction, IntelFormatter, MemorySize,
    Mnemonic, OpKind,
};
use object::{Object, ObjectSection, ObjectSymbol, SectionKind, SymbolKind};
use regex::Regex;

use crate::audit::model::{
    AuditConfig, CallAbi, DbgHelpConfig, FunctionReport, FunctionSpan, LoadedImage, SymbolOrigin,
};

pub(in crate::audit) struct InspectOptions<'a> {
    pub fma_obj: Option<&'a Path>,
    pub mca: bool,
    pub mcpu: &'a str,
    pub fast_mode_hint: bool,
    pub audit: &'a AuditConfig,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::audit) enum InspectRole {
    Text,
    Heading,
    Symbol(SymbolOrigin),
    BlockLabel,
    Address,
    Bytes,
    Instruction,
    LoopDepth,
    Annotation(AnnotationTag),
    Comment,
    Command,
    Diagnostic,
    ExternalDiagnostic,
    ExternalAssembly,
}

#[derive(Default)]
pub(in crate::audit) struct InspectDocument {
    text: String,
    spans: Vec<(InspectRole, Range<usize>)>,
}

impl InspectDocument {
    fn write_span(&mut self, role: InspectRole, args: std::fmt::Arguments<'_>) {
        let start = self.text.len();
        let _ = self.text.write_fmt(args);
        self.spans.push((role, start..self.text.len()));
    }

    // Keep trusted line separators out of interpolated text spans. The
    // terminal renderer must escape even trailing newlines in inline values.
    fn write_line(&mut self, role: InspectRole, args: std::fmt::Arguments<'_>) {
        self.write_span(role, args);
        self.write_span(InspectRole::Text, format_args!("\n"));
    }

    pub(in crate::audit) fn spans(&self) -> impl Iterator<Item = (InspectRole, &str)> {
        self.spans
            .iter()
            .map(|(role, range)| (*role, &self.text[range.clone()]))
    }

    fn plain_text(&self) -> String {
        self.spans().map(|(_, text)| text).collect()
    }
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

#[derive(Debug)]
struct BridgeBody {
    address: u64,
    bytes: Vec<u8>,
}

fn function_span<'a>(
    image: &'a LoadedImage,
    function: &FunctionReport,
) -> Result<&'a FunctionSpan, String> {
    image
        .functions
        .iter()
        .find(|span| span.start_va == function.start_va && span.end_va == function.end_va)
        .ok_or_else(|| format!("function bytes unavailable at {:#x}", function.start_va))
}

fn check_bridge_artifact(
    binary: &Path,
    path: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
) -> Result<BridgeBody, String> {
    if function.short_name.is_empty() || function.raw_name.is_empty() {
        return Err("cargo asm requires a usable symbol name".into());
    }
    bridge_ambiguity(image, function, function.start_va)?;
    let read_error = |error: &dyn std::fmt::Display| {
        format!("could not verify symbols in {}: {error}", path.display())
    };
    let unverified = || {
        format!(
            "cargo asm symbol '{}' could not be verified in {}",
            function.short_name,
            path.display()
        )
    };
    let bytes = std::fs::read(path).map_err(|error| read_error(&error))?;
    let file = object::File::parse(bytes.as_slice()).map_err(|error| read_error(&error))?;
    if file.architecture() != object::Architecture::X86_64 || !file.is_little_endian() {
        return Err(unverified());
    }
    // PE symbol addresses add a section RVA and a COFF symbol offset to
    // the image base in object 0.36. Guard both additions before reading them.
    if file.format() == object::BinaryFormat::Pe
        && file
            .relative_address_base()
            .checked_add(2 * u64::from(u32::MAX))
            .is_none()
    {
        return Err(unverified());
    }

    // The audit index keeps one name per VA. Check all definitions, including
    // aliases and distinct relocatable sections that share an address.
    let is_code = |symbol: &object::Symbol<'_, '_>| {
        symbol.kind() == SymbolKind::Text && symbol.is_definition()
    };
    let mut selected: Option<object::Symbol<'_, '_>> = None;
    for (regular, symbol) in file
        .symbols()
        .map(|symbol| (true, symbol))
        .chain(file.dynamic_symbols().map(|symbol| (false, symbol)))
        .filter(|(_, symbol)| is_code(symbol))
    {
        let name = symbol.name().map_err(|error| read_error(&error))?;
        if name != function.raw_name && !bridge_name_matches(name, &function.short_name) {
            continue;
        }
        if let Some(first) = &selected {
            // A linked image can repeat a definition in .dynsym and .symtab.
            if !regular
                && first.section_index() == symbol.section_index()
                && first.address() == symbol.address()
            {
                continue;
            }
            return Err(format!(
                "cargo asm selector '{}' also matches a symbol at object address {:#x} in {:?}",
                function.short_name,
                symbol.address(),
                symbol.section_index()
            ));
        }
        // cargo-show-asm selects from the regular symbol table.
        if regular {
            selected = Some(symbol);
        }
    }

    let selected = selected.ok_or_else(unverified)?;
    let name = selected.name().map_err(|error| read_error(&error))?;
    if name != function.raw_name || !bridge_name_matches(name, &function.short_name) {
        return Err(unverified());
    }
    let section_index = selected.section_index().ok_or_else(unverified)?;
    let section = file
        .section_by_index(section_index)
        .map_err(|error| read_error(&error))?;
    if section.kind() != SectionKind::Text {
        return Err(unverified());
    }
    let address = selected.address();
    let section_end = section
        .address()
        .checked_add(section.size())
        .ok_or_else(unverified)?;
    let size = if selected.size() == 0 {
        // Size-less symbols are bounded by the next code symbol in the
        // section, or by the end of the section.
        file.symbols()
            .filter(is_code)
            .filter(|symbol| symbol.section_index() == Some(section_index))
            .map(|symbol| symbol.address())
            .filter(|&next| address < next && next < section_end)
            .min()
            .unwrap_or(section_end)
            .checked_sub(address)
            .ok_or_else(unverified)?
    } else {
        selected.size()
    };
    if size == 0
        || !address
            .checked_add(size)
            .is_some_and(|end| end <= section_end)
    {
        return Err(unverified());
    }
    let body = section
        .data_range(address, size)
        .map_err(|error| read_error(&error))?
        .ok_or_else(unverified)?;

    if path == binary {
        let span = function_span(image, function)?;
        let audited_address = if file.kind() == object::ObjectKind::Relocatable {
            // The loader assigns synthetic VAs. Identify the section before
            // translating the raw symbol's section-relative offset.
            let name = section.name().map_err(|error| read_error(&error))?;
            let data = section.data().map_err(|error| read_error(&error))?;
            let mut matching = image
                .text_sections
                .iter()
                .filter(|text| text.name == name && text.bytes == data);
            let text = matching.next().ok_or_else(unverified)?;
            if matching.next().is_some() {
                return Err(unverified());
            }
            address
                .checked_sub(section.address())
                .and_then(|offset| text.start_va.checked_add(offset))
                .ok_or_else(unverified)?
        } else {
            address
        };
        if audited_address != function.start_va || body != span.bytes {
            return Err(unverified());
        }
    }
    Ok(BridgeBody {
        address,
        bytes: body.to_vec(),
    })
}

fn path_arg(path: &Path) -> std::ffi::OsString {
    if path.as_os_str().as_encoded_bytes().starts_with(b"-") {
        Path::new(".").join(path).into_os_string()
    } else {
        path.as_os_str().to_owned()
    }
}

fn bridge_args(
    path: &Path,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Vec<std::ffi::OsString> {
    let mut args = vec![
        "asm".into(),
        "--file".into(),
        path_arg(path),
        "--intel".into(),
        "--no-color".into(),
    ];
    if opts.mca {
        // cargo-show-asm's -M value starts with a dash; '=' is required by its parser.
        args.extend([
            "--mca".into(),
            format!("-M=-mcpu={}", opts.mcpu).into(),
            "-M=-bottleneck-analysis".into(),
        ]);
        if let Some(width) = opts.audit.mca_dispatch_width {
            args.push(format!("-M=-dispatch={width}").into());
        }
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
        let mut quoted = String::from("'");
        for ch in value.chars() {
            // PowerShell treats each typographic apostrophe as a delimiter.
            if matches!(ch, '\'' | '‘' | '’' | '‚' | '‛') {
                quoted.push(ch);
            }
            quoted.push(ch);
        }
        quoted.push('\'');
        quoted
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
    let mut args = vec!["fma".into(), "audit".into(), path_arg(binary)];
    if let Some(pdb) = &opts.audit.pdb {
        args.extend(["--pdb".into(), path_arg(pdb)]);
    }
    if let Some(dbghelp) = &opts.audit.dbghelp {
        args.push("--dbghelp".into());
        if let DbgHelpConfig::Explicit(path) = dbghelp {
            args.push(path_arg(path));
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
        args.extend(["--fma-obj".into(), path_arg(path)]);
    }
    if action == "--mca-detail" {
        if let Some(tool) = &opts.audit.llvm_mca {
            args.extend(["--llvm-mca".into(), path_arg(tool)]);
        }
        if let Some(width) = opts.audit.mca_dispatch_width {
            args.extend(["--mca-dispatch-width".into(), width.to_string().into()]);
        }
        if opts.audit.mca_all_loops {
            args.push("--mca-all-loops".into());
        } else {
            // A loop selector is specific to one function. For an automatic
            // summary selection, retain the actual modeled loop when known.
            let loop_rva = opts.audit.mca_loop.or_else(|| {
                function.mca.as_ref().and_then(|metrics| {
                    (metrics.region_is_loop == Some(true)
                        && metrics.mcpu == opts.mcpu
                        && opts
                            .audit
                            .mca_dispatch_width
                            .is_none_or(|width| metrics.dispatch_width == Some(width)))
                    .then_some(metrics.region_rva)
                    .flatten()
                })
            });
            if let Some(rva) = loop_rva.filter(|&rva| {
                image_base
                    .checked_add(rva)
                    .is_some_and(|va| (function.start_va..function.end_va).contains(&va))
            }) {
                args.extend(["--mca-loop".into(), format!("0x{rva:x}").into()]);
            }
        }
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

fn fast_command(cpu: &str) -> String {
    command_line(&[
        "fma".into(),
        "fast".into(),
        "--cpu".into(),
        cpu.into(),
        "--".into(),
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
    }
    if opts.fast_mode_hint && !ranked.is_empty() {
        let _ = writeln!(
            out,
            "    Fast-mode source rebuild (from Rust project root; append Cargo build args; not exact audited RVA): $ {}",
            fast_command(opts.mcpu)
        );
    }
    Ok(out)
}

struct BridgeOutput {
    assembly: String,
    diagnostics: String,
}

/// Return an actual tool result, or a diagnostic explaining why we fall back.
/// No target code is executed; only cargo-show-asm's static file mode is used.
fn run_bridge(
    path: &Path,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Result<BridgeOutput, String> {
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
    Ok(BridgeOutput {
        assembly: stdout.into_owned(),
        diagnostics: stderr.into_owned(),
    })
}

impl BridgeBody {
    fn verifies(&self, assembly: &str) -> bool {
        let mut offset = 0;
        // cargo-show-asm file mode prints an address and hex bytes before
        // each instruction. Require contiguous coverage of the entire body.
        for line in assembly
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
        {
            let Some((label, rest)) = line.split_once(':') else {
                return false;
            };
            if rest.is_empty()
                && label
                    .strip_prefix(".L")
                    .is_some_and(|id| id.parse::<usize>().is_ok())
            {
                continue;
            }
            let address = u64::from_str_radix(label, 16).ok();
            if address.is_none() || address != self.address.checked_add(offset as u64) {
                return false;
            }
            let Some((hex, instruction)) = rest.trim_start().split_once("  ") else {
                return false;
            };
            if hex.is_empty() || instruction.trim().is_empty() {
                return false;
            }
            for byte in hex.split_ascii_whitespace() {
                let Some(&expected) = self.bytes.get(offset) else {
                    return false;
                };
                if byte.len() != 2 || u8::from_str_radix(byte, 16) != Ok(expected) {
                    return false;
                }
                offset += 1;
            }
        }
        offset == self.bytes.len()
    }
}

/// Inspect the selected function from the original audit image; the optional
/// object is only passed to the symbol-aware external viewer. Its addresses
/// cannot be assumed to match those of the linked binary.
#[cfg(test)]
pub(in crate::audit) fn inspect_function(
    binary: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Result<String, String> {
    Ok(inspect_document(binary, image, function, opts)?.plain_text())
}

pub(in crate::audit) fn inspect_document(
    binary: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
) -> Result<InspectDocument, String> {
    inspect_with_bridge(binary, image, function, opts, run_bridge)
}

fn inspect_with_bridge(
    binary: &Path,
    image: &LoadedImage,
    function: &FunctionReport,
    opts: &InspectOptions<'_>,
    bridge: impl FnOnce(&Path, &FunctionReport, &InspectOptions<'_>) -> Result<BridgeOutput, String>,
) -> Result<InspectDocument, String> {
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
    let mut out = InspectDocument::default();
    out.write_span(
        InspectRole::Heading,
        format_args!(
            "=== cargo-fma audit --inspect: {} (rva=0x{rva:06x} | ",
            binary.display()
        ),
    );
    out.write_span(
        InspectRole::Symbol(origin),
        format_args!("origin={origin:?}{inferred}"),
    );
    out.write_line(InspectRole::Heading, format_args!(") ==="));
    if native_symbol(function) {
        match check_bridge_artifact(binary, &path, image, function) {
            Err(reason) => out.write_line(InspectRole::Diagnostic, format_args!("  {reason}")),
            Ok(body) => {
                out.write_span(
                    InspectRole::Heading,
                    format_args!("  [Option A] Spawning: "),
                );
                out.write_line(
                    InspectRole::Command,
                    format_args!("{}", command_line(&bridge_args(&path, function, opts))),
                );
                match bridge(&path, function, opts) {
                    Ok(output) if body.verifies(&output.assembly) => {
                        if opts.mca {
                            // Some versions accept but ignore MCA flags in file mode.
                            let command =
                                mca_replay_command(binary, function, image.image_base, opts)?;
                            out.write_span(
                                InspectRole::Text,
                                format_args!(
                                    "  MCA flags forwarded to cargo asm (whole function; loop selection is not forwarded). For built-in MCA results:\n    $ "
                                ),
                            );
                            out.write_line(InspectRole::Command, format_args!("{command}"));
                        }
                        out.write_span(
                            InspectRole::ExternalAssembly,
                            format_args!("{}", output.assembly),
                        );
                        if !output.diagnostics.trim().is_empty() {
                            out.write_span(InspectRole::Text, format_args!("\n"));
                            out.write_line(
                                InspectRole::Diagnostic,
                                format_args!("  cargo asm diagnostics:"),
                            );
                            out.write_line(
                                InspectRole::ExternalDiagnostic,
                                format_args!("{}", output.diagnostics),
                            );
                        }
                        return Ok(out);
                    }
                    Ok(_) => out.write_line(
                        InspectRole::Diagnostic,
                        format_args!(
                            "  cargo asm output could not be verified against the selected body"
                        ),
                    ),
                    Err(error) => {
                        out.write_line(InspectRole::Diagnostic, format_args!("  {error}"));
                        out.write_line(
                            InspectRole::Diagnostic,
                            format_args!("  Hint: cargo install cargo-show-asm --features disasm"),
                        );
                    }
                }
            }
        }
    }
    if opts.mca {
        let command = mca_replay_command(binary, function, image.image_base, opts)?;
        return Err(format!(
            "{}Annotated inspection cannot run llvm-mca. Use --mca-detail for the same selector:\n    $ {command}",
            out.plain_text()
        ));
    }
    out.write_line(
        InspectRole::Heading,
        format_args!(
            "  [Option A Fallback] Using annotated iced-x86 disassembler (audited image)."
        ),
    );
    out.write_span(InspectRole::Text, format_args!("\n"));
    annotated_disassembly(&mut out, image, function, opts.audit.fma_window)?;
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
    // The string index is heuristic: integer constants and vector masks can
    // also decode as printable UTF-16. Only annotate a string when the
    // instruction takes its address, rather than loading or storing data.
    if instr.mnemonic() == Mnemonic::Lea {
        return image
            .rdata_strings
            .get(&va)
            .and_then(|&hash| indexed_string(bytes, hash));
    }
    let size = instr.memory_size();
    let width = match size.element_type() {
        MemorySize::Float32 => 4,
        MemorySize::Float64 => 8,
        _ => return None,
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
    out: &mut InspectDocument,
    image: &LoadedImage,
    function: &FunctionReport,
    window: usize,
) -> Result<(), String> {
    let span = function_span(image, function)?;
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
    out.write_span(
        InspectRole::Symbol(function.symbol_origin),
        format_args!(
            "  {}:",
            display_name(&function.short_name, function.symbol_origin)
        ),
    );
    let mut summary = format!(" // {} insns", function.stats.total_instructions());
    if let Some(p) = &pressure {
        let capacity = vector_register_capacity(&instructions);
        let _ = write!(
            summary,
            " | Peak Vec={}/{capacity} (Loop {}) | Spills={} direct + {} folded",
            p.peak_vec, p.loop_peak_vec, p.direct_spills, p.folded_spills
        );
        match image.abi {
            CallAbi::Win64 => {
                let _ = write!(
                    summary,
                    " | Win64: {} volatile low 128-bit lanes, XMM6-XMM15 nonvolatile, upper vector bits volatile",
                    capacity - 10
                );
            }
            CallAbi::SysV => summary.push_str(" | SysV: all vector registers volatile"),
            CallAbi::Unknown => summary.push_str(" | ABI unknown"),
        }
    }
    out.write_line(InspectRole::Comment, format_args!("{summary}"));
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
            out.write_line(
                InspectRole::BlockLabel,
                format_args!("  .L{:x}:", instr.ip()),
            );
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
        out.write_span(
            InspectRole::Address,
            format_args!("    0x{:016x}  ", instr.ip()),
        );
        out.write_span(InspectRole::Bytes, format_args!("{hex:<44} "));
        out.write_span(InspectRole::Instruction, format_args!("{text:<46}"));
        if annotation.loop_depth != 0 {
            out.write_span(
                InspectRole::LoopDepth,
                format_args!(" [L{}]", annotation.loop_depth),
            );
        }
        for tag in annotation.tags {
            out.write_span(
                InspectRole::Annotation(tag),
                format_args!(" [{}]", tag.label()),
            );
        }
        if let Some(comment) = data_comment(image, instr) {
            out.write_span(InspectRole::Comment, format_args!(" {comment}"));
        }
        out.write_span(InspectRole::Text, format_args!("\n"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            Self::new_in(&std::env::temp_dir(), &NEXT)
        }

        fn new_in(parent: &Path, next: &AtomicUsize) -> Self {
            loop {
                let id = next.fetch_add(1, Ordering::Relaxed);
                let dir = parent.join(format!("cargo-fma-inspect-{}-{id}", std::process::id()));
                match std::fs::create_dir(&dir) {
                    Ok(()) => return Self(dir),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!(
                        "could not create scratch directory {}: {error}",
                        dir.display()
                    ),
                }
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn scratch_directories_are_unique_and_skip_existing_owners() {
        let parent = Scratch::new();
        let existing = Scratch::new_in(&parent.0, &AtomicUsize::new(0));
        let marker = existing.0.join("owner");
        std::fs::write(&marker, b"existing owner").unwrap();
        // Restart the counter to simulate a stale directory from a reused PID.
        let next = AtomicUsize::new(0);
        let allocated = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..16)
                .map(|_| scope.spawn(|| Scratch::new_in(&parent.0, &next)))
                .collect();
            handles
                .into_iter()
                .map(|h| h.join().unwrap())
                .collect::<Vec<_>>()
        });
        let paths: std::collections::HashSet<_> = allocated.iter().map(|s| &s.0).collect();
        assert_eq!(paths.len(), allocated.len());
        assert!(!paths.contains(&existing.0));
        assert!(paths.iter().all(|path| path.is_dir()));
        drop(allocated);
        assert_eq!(std::fs::read(marker).unwrap(), b"existing owner");
    }

    fn static_pe() -> Vec<u8> {
        // One file-backed byte of .text and a COFF symbol naming that byte.
        let mut pe = vec![0; 0x416];
        pe[..2].copy_from_slice(b"MZ");
        pe[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        pe[0x80..0x84].copy_from_slice(b"PE\0\0");
        pe[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
        pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
        pe[0x8c..0x90].copy_from_slice(&0x400u32.to_le_bytes());
        pe[0x90..0x94].copy_from_slice(&1u32.to_le_bytes());
        pe[0x94..0x96].copy_from_slice(&0xf0u16.to_le_bytes());
        pe[0x96..0x98].copy_from_slice(&0x22u16.to_le_bytes());
        let opt = 0x98;
        pe[opt..opt + 2].copy_from_slice(&0x20bu16.to_le_bytes());
        pe[opt + 24..opt + 32].copy_from_slice(&0x140000000u64.to_le_bytes());
        for (offset, value) in [
            (16, 0x1000u32),
            (20, 0x1000),
            (32, 0x1000),
            (36, 0x200),
            (56, 0x2000),
            (60, 0x200),
            (108, 16),
        ] {
            pe[opt + offset..opt + offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        pe[0x188..0x18d].copy_from_slice(b".text");
        for (offset, value) in [
            (8, 1u32),
            (12, 0x1000),
            (16, 0x200),
            (20, 0x200),
            (36, 0x6000_0020),
        ] {
            pe[0x188 + offset..0x18c + offset].copy_from_slice(&value.to_le_bytes());
        }
        pe[0x200] = 0xc3;
        pe[0x400..0x406].copy_from_slice(b"rotate");
        pe[0x40c..0x410].copy_from_slice(&[1, 0, 0x20, 0]);
        pe[0x410] = 2;
        pe[0x412..0x416].copy_from_slice(&4u32.to_le_bytes());
        pe
    }

    fn static_elf(duplicate: bool) -> Vec<u8> {
        // ELF64 ET_REL with two distinct bodies and optional exact_rotate
        // alias behind first_other at offset zero. All symbols are STT_FUNC.
        let mut elf = vec![0; 0x240];
        elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        elf[16..20].copy_from_slice(&[1, 0, 0x3e, 0]);
        elf[20] = 1;
        elf[40..48].copy_from_slice(&0x100u64.to_le_bytes());
        elf[52..54].copy_from_slice(&64u16.to_le_bytes());
        elf[58..64].copy_from_slice(&[64, 0, 5, 0, 4, 0]);
        elf[0x40..0x45].copy_from_slice(&[0x31, 0xc0, 0xc3, 0x90, 0xc3]);
        let names = b"\0first_other\0exact_rotate\0";
        elf[0xb0..0xb0 + names.len()].copy_from_slice(names);
        let sections = b"\0.text\0.symtab\0.strtab\0.shstrtab\0";
        elf[0xd0..0xd0 + sections.len()].copy_from_slice(sections);
        let mut symbols = vec![(1u32, 0u64, 3u64), (13, 4, 1)];
        if duplicate {
            symbols.insert(1, (13, 0, 3));
        }
        for (index, &(name, value, size)) in symbols.iter().enumerate() {
            let at = 0x50 + (index + 1) * 24;
            elf[at..at + 4].copy_from_slice(&name.to_le_bytes());
            elf[at + 4..at + 8].copy_from_slice(&[2, 0, 1, 0]);
            elf[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
            elf[at + 16..at + 24].copy_from_slice(&size.to_le_bytes());
        }
        let sym_count = symbols.len() as u32 + 1;
        for (index, (name, kind, flags, offset, size, align)) in [
            (1u32, 1u32, 6u64, 0x40u64, 5u64, 1u64),
            (7, 2, 0, 0x50, 24 * u64::from(sym_count), 8),
            (15, 3, 0, 0xb0, names.len() as u64, 1),
            (23, 3, 0, 0xd0, sections.len() as u64, 1),
        ]
        .into_iter()
        .enumerate()
        {
            let at = 0x100 + (index + 1) * 64;
            elf[at..at + 4].copy_from_slice(&name.to_le_bytes());
            elf[at + 4..at + 8].copy_from_slice(&kind.to_le_bytes());
            elf[at + 8..at + 16].copy_from_slice(&flags.to_le_bytes());
            elf[at + 24..at + 32].copy_from_slice(&offset.to_le_bytes());
            elf[at + 32..at + 40].copy_from_slice(&size.to_le_bytes());
            elf[at + 48..at + 56].copy_from_slice(&align.to_le_bytes());
            if kind == 2 {
                elf[at + 40..at + 44].copy_from_slice(&3u32.to_le_bytes());
                elf[at + 44..at + 48].copy_from_slice(&sym_count.to_le_bytes());
                elf[at + 56..at + 64].copy_from_slice(&24u64.to_le_bytes());
            }
        }
        elf
    }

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
            "cargo asm --file 'a b.exe' --intel --no-color --mca -M=-mcpu=znver2 -M=-bottleneck-analysis -- math::transform"
        );
        assert!(
            commands.contains("cargo fma audit 'a b.exe' --dbghelp --dbghelp-fuzzy --fma-window 8 --mcpu znver2 --inspect 0x2"),
            "{commands}"
        );
        assert!(commands.contains("--inspect 0x1"), "{commands}");
        assert!(commands.contains("--mca-detail 0x1"), "{commands}");
        assert!(commands.contains("--mca-detail 0x2"), "{commands}");
        assert!(
            commands.contains("cargo fma fast --cpu znver2 --"),
            "{commands}"
        );
        assert!(commands.contains("not exact audited RVA"), "{commands}");
        assert_eq!(commands.matches("cargo fma fast").count(), 1);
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
    fn mca_replay_preserves_dispatch_and_loop_selection() {
        let binary = Path::new("example.exe");
        let base = 0x140000000;
        let mut f = function(base + 0x100, "same", SymbolOrigin::Native);
        f.end_va = base + 0x140;
        for (mca_loop, mca_all_loops, expected) in [
            (Some(0x120), false, "--mca-loop 0x120"),
            (None, true, "--mca-all-loops"),
        ] {
            let audit = AuditConfig {
                mca_dispatch_width: Some(4),
                mca_loop,
                mca_all_loops,
                ..Default::default()
            };
            let opts = InspectOptions {
                fma_obj: None,
                mca: true,
                mcpu: "znver2",
                fast_mode_hint: false,
                audit: &audit,
            };
            assert!(
                mca_replay_command(binary, &f, base, &opts)
                    .unwrap()
                    .ends_with(&format!(
                        "--mca-dispatch-width 4 {expected} --mca-detail 0x100"
                    ))
            );
            let inspect = inspect_replay_command(binary, &f, base, &opts).unwrap();
            assert!(!inspect.contains("--mca-"), "{inspect}");
            assert!(inspect.ends_with("--inspect 0x100"));
            assert_eq!(
                command_line(&bridge_args(binary, &f, &opts)),
                "cargo asm --file example.exe --intel --no-color --mca -M=-mcpu=znver2 -M=-bottleneck-analysis -M=-dispatch=4 -- same"
            );
            let opts = InspectOptions { mca: false, ..opts };
            assert_eq!(
                command_line(&bridge_args(binary, &f, &opts)),
                "cargo asm --file example.exe --intel --no-color -- same"
            );
        }
    }

    #[test]
    fn mca_replay_scopes_loop_selector_to_function_and_preserves_modeled_loop() {
        let binary = Path::new("example.exe");
        let base = 0x140000000;
        let mut a = function(base + 0x100, "a", SymbolOrigin::Native);
        a.end_va = base + 0x140;
        let b = function(base + 0x140, "b", SymbolOrigin::Native);
        a.mca = Some(crate::audit::model::McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: Some(4),
            region_rva: Some(0x110),
            region_is_loop: Some(true),
            ipc: 2.0,
            block_rthroughput: 1.0,
            total_uops: 100,
            bottleneck: None,
        });
        for (mca_loop, mca_all_loops, expected) in [
            (None, false, "--mca-loop 0x110 --mca-detail 0x100"),
            (Some(0x100), false, "--mca-loop 0x100 --mca-detail 0x100"),
            (Some(0x120), false, "--mca-loop 0x120 --mca-detail 0x100"),
            (Some(0x140), false, "--mca-detail 0x100"),
            (Some(u64::MAX), false, "--mca-detail 0x100"),
            (None, true, "--mca-all-loops --mca-detail 0x100"),
        ] {
            let audit = AuditConfig {
                mca_loop,
                mca_all_loops,
                ..Default::default()
            };
            let opts = InspectOptions {
                fma_obj: None,
                mca: true,
                mcpu: "znver2",
                fast_mode_hint: false,
                audit: &audit,
            };
            let command = mca_replay_command(binary, &a, base, &opts).unwrap();
            assert!(command.ends_with(expected), "{command}");
            assert_eq!(
                command.contains("--mca-loop"),
                expected.contains("--mca-loop")
            );
            if mca_loop != Some(0x140) {
                let command = mca_replay_command(binary, &b, base, &opts).unwrap();
                assert!(!command.contains("--mca-loop"), "{command}");
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn powershell_replays_smart_quotes_and_option_like_paths() {
        fn shell_args(command: &str) -> Vec<String> {
            let script = format!(
                "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); \
                function cargo {{ [Console]::Write(($args -join [char]0)) }}; {command}"
            );
            let result = Command::new("powershell.exe")
                .args(["-NoProfile", "-NonInteractive", "-Command", &script])
                .output()
                .unwrap();
            assert!(
                result.status.success(),
                "{}",
                String::from_utf8_lossy(&result.stderr)
            );
            String::from_utf8(result.stdout)
                .unwrap()
                .split('\0')
                .map(str::to_owned)
                .collect()
        }

        let scratch = Scratch::new();
        let target = Path::new("--image 'nightly'.exe");
        std::fs::write(scratch.0.join(target), static_pe()).unwrap();
        let image = crate::audit::loader::load_image(&scratch.0.join(target), false).unwrap();
        let f = function(image.image_base + 0x1000, "rotate", SymbolOrigin::Native);
        let audit = AuditConfig {
            pdb: Some("-custom ’symbols’.pdb".into()),
            ..Default::default()
        };
        for name in ["smart’quote.o", "--mixed‘’‚‛' apostrophes.o"] {
            let object = Path::new(name);
            std::fs::write(scratch.0.join(object), static_elf(false)).unwrap();
            let opts = InspectOptions {
                fma_obj: Some(object),
                mca: false,
                mcpu: "znver2",
                fast_mode_hint: false,
                audit: &audit,
            };
            let replay = inspect_replay_command(target, &f, image.image_base, &opts).unwrap();
            let args = shell_args(&replay);
            assert_eq!(args[..2], ["fma", "audit"]);
            let (binary, config) = crate::audit::parse_args(&args[2..]).unwrap();
            assert_eq!(binary.as_os_str(), path_arg(target));
            assert_eq!(
                config.pdb.unwrap().as_os_str(),
                path_arg(audit.pdb.as_deref().unwrap())
            );
            let object_arg = config.fma_obj.as_deref().unwrap();
            assert_eq!(object_arg.as_os_str(), path_arg(object));
            assert_eq!(
                std::fs::read(scratch.0.join(object_arg)).unwrap(),
                static_elf(false)
            );
            let replay_image =
                crate::audit::loader::load_image(&scratch.0.join(binary), false).unwrap();
            let ranked = [&f];
            assert!(std::ptr::eq(
                resolve_query(
                    &ranked,
                    replay_image.image_base,
                    config.inspect.as_deref().unwrap()
                )
                .unwrap(),
                &f
            ));

            let args = bridge_args(object, &f, &opts);
            assert_eq!(
                shell_args(&command_line(&args)),
                args.iter()
                    .map(|arg| arg.to_str().unwrap())
                    // PowerShell consumes the terminator for the capture function.
                    .filter(|&arg| arg != "--")
                    .collect::<Vec<_>>()
            );
        }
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
        let mut document = InspectDocument::default();
        annotated_disassembly(&mut document, &image, &f, 8).unwrap();
        let spans: Vec<_> = document.spans().collect();
        for (role, expected) in [
            (InspectRole::Symbol(SymbolOrigin::Synthetic), "sub_1000:"),
            (InspectRole::BlockLabel, ".L1000:"),
            (InspectRole::Address, "0x0000000000001000"),
            (InspectRole::Bytes, "0f 59 05 19 00 00 00"),
            (InspectRole::Instruction, "mulps     xmm0, [rip + 0x19]"),
            (
                InspectRole::Annotation(AnnotationTag::UnfusedFma),
                "[UNFUSED-FMA]",
            ),
            (InspectRole::Comment, "# f32x4 = 0.5"),
        ] {
            assert!(
                spans
                    .iter()
                    .any(|&(r, text)| r == role && text.trim() == expected),
                "{spans:?}"
            );
        }
        let out = document.plain_text();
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
    fn numeric_memory_operands_do_not_inherit_heuristic_string_comments() {
        let mut image = LoadedImage::default();
        // A scalar integer mask may be indexed as a one-character wide
        // string, and a vector mask can contain an entire printable run.
        for (constant, indexed) in [
            (0xffu32.to_le_bytes().to_vec(), "ÿ"),
            (b"ABCD\0".to_vec(), "ABCD"),
            (
                [0x65e5u16, 0x672c, 0x8a9e, 0]
                    .into_iter()
                    .flat_map(u16::to_le_bytes)
                    .collect(),
                "日本語",
            ),
        ] {
            let mut constant = constant;
            constant.resize(32, 0);
            image.rdata_strings.insert(0x1020, string_hash(indexed));
            image.rdata_bytes.insert(0x1020, constant);
            for bytes in [
                &[0x8b, 0x05, 0x1a, 0, 0, 0][..],             // mov eax,[rip+0x1a]
                &[0x89, 0x05, 0x1a, 0, 0, 0][..],             // mov [rip+0x1a],eax
                &[0xc5, 0xfd, 0x6f, 0x05, 0x18, 0, 0, 0][..], // vmovdqa ymm0,[rip+0x18]
                &[0xc4, 0xe2, 0x7d, 0x00, 0x05, 0x17, 0, 0, 0][..], // vpshufb ymm0,ymm0,[rip+0x17]
            ] {
                let instr = Decoder::with_ip(64, bytes, 0x1000, DecoderOptions::NONE).decode();
                assert!(!instr.is_invalid());
                assert_eq!(instr.ip_rel_memory_address(), 0x1020);
                assert_eq!(data_comment(&image, &instr), None, "{instr:?}");
            }
        }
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
        let scratch = Scratch::new();
        let binary = &scratch.0.join("example.exe");
        std::fs::write(binary, static_pe()).unwrap();
        let image = crate::audit::loader::load_image(binary, false).unwrap();
        let mut f = function(image.image_base + 0x1000, "rotate", SymbolOrigin::Pdb);
        let assembly = "140001000: c3  ret\n";
        let output = inspect_with_bridge(binary, &image, &f, &opts, |path, selected, _| {
            assert_eq!(path, binary);
            assert_eq!(selected.short_name, "rotate");
            Ok(BridgeOutput {
                assembly: assembly.into(),
                diagnostics: String::new(),
            })
        })
        .unwrap()
        .plain_text();
        assert!(output.contains("origin=Pdb") && output.contains(assembly));
        assert!(output.contains("MCA flags forwarded") && !output.contains("Option A Fallback"));
        assert!(output.contains("whole function; loop selection is not forwarded"));
        let error = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Err("cargo asm requires disasm feature".into())
        })
        .err()
        .unwrap();
        assert!(error.contains("cargo asm requires disasm feature"));
        assert!(error.contains("cargo install cargo-show-asm --features disasm"));
        assert!(error.contains("--mca-detail"));
        let opts = InspectOptions { mca: false, ..opts };
        let output = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Err("cargo asm requires disasm feature".into())
        })
        .unwrap()
        .plain_text();
        assert!(output.contains("cargo asm requires disasm feature"));
        assert!(output.contains("cargo install cargo-show-asm --features disasm"));
        assert!(
            output.contains("Option A Fallback")
                && output.contains("ret")
                && output.contains("Peak Vec=0")
        );
        let hostile_error = "bridge failed\n[FMA3]\u{1b}[2J\n";
        let document = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Err(hostile_error.into())
        })
        .unwrap();
        let spans: Vec<_> = document.spans().collect();
        let diagnostic = spans
            .iter()
            .position(|(role, text)| {
                *role == InspectRole::Diagnostic && text.contains(hostile_error)
            })
            .unwrap();
        assert_eq!(spans[diagnostic + 1], (InspectRole::Text, "\n"));
        let rendered = crate::audit::render::inspection_document(&document).into_text(false);
        assert!(rendered.contains(concat!(
            r"  bridge failed\n[FMA3]\u{1b}[2J\n",
            "\n  Hint: cargo install cargo-show-asm --features disasm\n"
        )));
        assert!(!rendered.contains("\n[FMA3]"));
        assert!(rendered.contains("\n  [Option A Fallback]"));

        let document = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            Ok(BridgeOutput {
                assembly: assembly.into(),
                diagnostics: "first diagnostic\nsecond\u{1b}[2J\n".into(),
            })
        })
        .unwrap();
        let rendered = crate::audit::render::inspection_document(&document).into_text(false);
        assert!(rendered.contains(concat!(
            "\n  cargo asm diagnostics:\nfirst diagnostic\n",
            r"second\u{1b}[2J",
            "\n\n"
        )));
        assert!(!rendered.contains('\x1b'));
        for assembly in [
            "140001001: c3  ret\n",
            "140001000: 90  nop\n",
            "140001000: c3  ret\n140001001: 90  nop\n",
        ] {
            let output = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
                Ok(BridgeOutput {
                    assembly: assembly.into(),
                    diagnostics: String::new(),
                })
            })
            .unwrap()
            .plain_text();
            assert!(
                output.contains("output could not be verified against the selected body"),
                "{output}"
            );
            assert!(output.contains("0x0000000140001000  c3"), "{output}");
            assert!(!output.contains(assembly), "{output}");
        }
        f.symbol_origin = SymbolOrigin::RyuJit;
        // This path must not invoke cargo at all.
        let output = inspect_with_bridge(binary, &image, &f, &opts, |_, _, _| {
            panic!("RyuJIT must use the built-in disassembler");
        })
        .unwrap()
        .plain_text();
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
            .unwrap()
            .plain_text();
            assert!(
                output.contains("also matches a symbol at RVA 0x20"),
                "{output}"
            );
            assert!(output.contains("Option A Fallback"), "{output}");
            assert!(output.contains("0x0000000000001010  c3"), "{output}");
        }
    }

    #[test]
    fn alternate_elf_rejects_duplicate_hidden_behind_an_alias() {
        let scratch = Scratch::new();
        let binary = scratch.0.join("audited.o");
        let alternate = scratch.0.join("alternate.o");
        std::fs::write(&binary, static_elf(false)).unwrap();
        std::fs::write(&alternate, static_elf(true)).unwrap();
        let image = crate::audit::loader::load_image(&binary, false).unwrap();
        let alternate_image = crate::audit::loader::load_image(&alternate, false).unwrap();
        let f = function(0x1004, "exact_rotate", SymbolOrigin::Native);
        let ranked = [&f];
        let selected = resolve_query(&ranked, image.image_base, "0x1004").unwrap();
        // The previous preflight saw only first_other at 0x1000 and accepted this.
        assert_eq!(alternate_image.native_symbols[&0x1000], "first_other");
        assert_eq!(alternate_image.native_symbols[&0x1004], "exact_rotate");
        assert!(bridge_ambiguity(&alternate_image, selected, f.start_va).is_ok());
        let opts = InspectOptions {
            fma_obj: Some(&alternate),
            mca: false,
            mcpu: "znver2",
            fast_mode_hint: false,
            audit: &AuditConfig::default(),
        };
        let document = inspect_with_bridge(&binary, &image, selected, &opts, |_, _, _| {
            panic!("duplicate exact_rotate definitions must skip the viewer")
        })
        .unwrap();
        let output = document.plain_text();
        assert!(
            output.contains("also matches a symbol at object address 0x4"),
            "{output}"
        );
        assert!(output.contains("Option A Fallback"), "{output}");
        assert!(output.contains("0x0000000000001004  c3"), "{output}");
        assert!(!output.contains("0x0000000000001000  31 c0"), "{output}");

        std::fs::write(&alternate, static_elf(false)).unwrap();
        let body = check_bridge_artifact(&binary, &alternate, &image, selected).unwrap();
        assert_eq!(body.address, 4);
        assert_eq!(body.bytes, [0xc3]);
        assert!(body.verifies("       4: c3  ret\n"));
        assert!(!body.verifies(
            "       0: 31 c0  xor eax, eax\n       2: c3     ret\n       4: c3     ret\n"
        ));
    }

    #[test]
    fn selects_only_the_matching_sibling_or_explicit_object() {
        let scratch = Scratch::new();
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
                .contains("could not verify symbols")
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::audit) enum AnnotationTag {
    V3,
    Evex,
    Prologue,
    Epilogue,
    UnfusedFma,
    Fma3,
    ZeroIdiom,
    DivSqrt,
    GprVecTransfer,
    Spill,
    FoldedSpill,
    SseAvxHazard,
}

impl AnnotationTag {
    fn label(self) -> &'static str {
        match self {
            Self::V3 => "V3",
            Self::Evex => "EVEX",
            Self::Prologue => "PROLOGUE",
            Self::Epilogue => "EPILOGUE",
            Self::UnfusedFma => "UNFUSED-FMA",
            Self::Fma3 => "FMA3",
            Self::ZeroIdiom => "ZERO-IDIOM",
            Self::DivSqrt => "DIV/SQRT",
            Self::GprVecTransfer => "GPR<->VEC",
            Self::Spill => "SPILL",
            Self::FoldedSpill => "FOLDED-SPILL",
            Self::SseAvxHazard => "SSE-AVX-HAZARD",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct InstructionAnnotation {
    loop_depth: usize,
    block_start: bool,
    tags: Vec<AnnotationTag>,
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
    use AnnotationTag as Tag;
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
            tags.push(Tag::V3);
        }
        if instr.encoding() == EncodingKind::EVEX {
            tags.push(Tag::Evex);
        }
        if save_sites[index] {
            // These are matched saves and restores from the CFG, not arbitrary
            // stack moves or every instruction in the entry and exit blocks.
            let save = instr.mnemonic() == Mnemonic::Push || instr.op0_kind() == OpKind::Memory;
            tags.push(if save { Tag::Prologue } else { Tag::Epilogue });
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
                tags.push(Tag::UnfusedFma);
            }

            if is_fma3(instr) {
                tags.push(Tag::Fma3);
            }
            if class == OpClass::ZeroIdiom {
                tags.push(Tag::ZeroIdiom);
            }
            if is_div_sqrt(instr.mnemonic()) {
                tags.push(Tag::DivSqrt);
            }
            if is_gpr_vec_transfer(instr.mnemonic())
                && (0..instr.op_count())
                    .any(|i| instr.op_kind(i) == OpKind::Register && instr.op_register(i).is_gpr())
            {
                tags.push(Tag::GprVecTransfer);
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
                Some(OpClass::Move) => tags.push(Tag::Spill),
                Some(OpClass::FpArith | OpClass::IntArith | OpClass::Logic | OpClass::CmpCvt) => {
                    tags.push(Tag::FoldedSpill);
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
                    annotation.tags.push(Tag::SseAvxHazard);
                }
            }
            dirty |= wide_avx(instr);
        }
    }
    annotations
}

#[cfg(test)]
mod annotation_tests {
    use super::{AnnotationTag as Tag, instruction_annotations};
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
        assert!(a[0].tags.contains(&Tag::V3));
        assert!(a[1].tags.contains(&Tag::FoldedSpill));
        assert!(a[1].tags.contains(&Tag::SseAvxHazard));
        assert!(!a[1].tags.contains(&Tag::UnfusedFma));
        assert!(a[3].tags.contains(&Tag::UnfusedFma));
        assert!(a[4].tags.contains(&Tag::Spill));
        assert!(!a[4].tags.contains(&Tag::FoldedSpill));
        assert!(!a[5].tags.contains(&Tag::SseAvxHazard));
        assert!(a[6].tags.contains(&Tag::ZeroIdiom));
        assert!(a[7].tags.contains(&Tag::Fma3));
        assert!(a[8].tags.contains(&Tag::GprVecTransfer));
        assert!(a[9].tags.contains(&Tag::DivSqrt));
        let narrow = annotations(&code, CallAbi::SysV, 1);
        assert!(!narrow[3].tags.contains(&Tag::UnfusedFma));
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
            .map(|annotation| annotation.tags.contains(&Tag::Fma3))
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
            .filter_map(|(i, x)| x.tags.contains(&Tag::SseAvxHazard).then_some(i))
            .collect();
        assert_eq!(sites, [3]);
    }

    #[test]
    fn loop_backedge_propagates_dirty_state_to_earlier_instruction() {
        // loop: addps xmm0,xmm1; vaddps ymm0,ymm0,ymm1; jnz loop; ret
        let code = [0x0f, 0x58, 0xc1, 0xc5, 0xfc, 0x58, 0xc1, 0x75, 0xf7, 0xc3];
        let a = annotations(&code, CallAbi::SysV, 8);
        assert!(a[0].tags.contains(&Tag::SseAvxHazard));
        assert!(a[3].tags.contains(&Tag::SseAvxHazard));
        assert!(!a[1].tags.contains(&Tag::SseAvxHazard));
        assert!(!a[2].tags.contains(&Tag::SseAvxHazard));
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
            assert!(!win[i].tags.contains(&Tag::Spill));
            assert!(sysv[i].tags.contains(&Tag::Spill));
        }
        assert!(win[1].tags.contains(&Tag::Prologue));
        assert!(win[3].tags.contains(&Tag::Epilogue));
        assert!(!sysv[1].tags.contains(&Tag::Prologue));
        assert!(!sysv[3].tags.contains(&Tag::Epilogue));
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
        assert!(a[1].tags.contains(&Tag::ZeroIdiom));
        assert!(!a[2].tags.contains(&Tag::UnfusedFma));
        assert!(a[3].tags.contains(&Tag::Evex));
        assert!(!a[3].tags.contains(&Tag::V3));
        assert!(a[4].tags.contains(&Tag::SseAvxHazard));
    }
}
