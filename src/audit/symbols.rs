//! Resolve existing function spans without changing their boundaries or executing the target.
use super::model::{
    AuditReport, BinaryFormat, FunctionReport, FunctionSpan, LoadedImage, SymbolOrigin,
};
use object::{Object, read::pe::PeFile64};
use pdb::{FallibleIterator, SymbolData};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Eq, PartialEq)]
pub(super) struct SymbolOptions {
    pub pdb: Option<PathBuf>,
    pub dbghelp: Option<DbgHelpPath>,
    pub dbghelp_no_map: bool,
    pub dbghelp_fuzzy: bool,
}

#[derive(Debug, Clone, Eq, PartialEq)]
pub(super) enum DbgHelpPath {
    Auto,
    Explicit(PathBuf),
}

type Names = BTreeMap<u64, String>;

pub(super) fn resolve_symbols(
    path: &Path,
    image: &LoadedImage,
    report: &mut AuditReport,
    options: &SymbolOptions,
) -> Result<(), String> {
    #[cfg(not(windows))]
    if options.dbghelp.is_some() {
        return Err("--dbghelp is supported only on Windows".into());
    }
    let pdb = pdb_names(path, image, options.pdb.as_deref())?;
    // The analyzer can discard or reorder reports; use the original span at its VA.
    let spans: BTreeMap<_, _> = image.functions.iter().map(|s| (s.start_va, s)).collect();
    #[cfg(windows)]
    let (inferred, diagnostics) = if let Some(dll) = &options.dbghelp {
        let unresolved = report.functions.iter().filter_map(|f| {
            let span = spans.get(&f.start_va).copied();
            (native_name(image, span, f.start_va).is_none() && !pdb.contains_key(&f.start_va))
                .then_some(f.start_va)
        });
        let mut diagnostics = windows::Diagnostics::default();
        let inferred = windows::resolve(path, image, dll, options, unresolved, &mut diagnostics)
            .inspect_err(|_| {
                diagnostics.report_queries(path, options);
                eprintln!("warning: DbgHelp resolution failed for {path:?}");
            })?;
        (inferred, Some(diagnostics))
    } else {
        (Names::new(), None)
    };
    #[cfg(not(windows))]
    let inferred = Names::new();

    for function in &mut report.functions {
        apply_name(
            function,
            image,
            spans.get(&function.start_va).copied(),
            &pdb,
            &inferred,
        );
    }
    #[cfg(windows)]
    if let Some(diagnostics) = diagnostics {
        diagnostics.report_queries(path, options);
        diagnostics.report_coverage(&report.functions);
    }
    Ok(())
}

fn native_name<'a>(
    image: &'a LoadedImage,
    span: Option<&'a FunctionSpan>,
    address: u64,
) -> Option<&'a str> {
    image
        .native_symbols
        .get(&address)
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            span.and_then(|s| s.raw_name.as_deref())
                .filter(|s| !s.is_empty())
        })
}

fn apply_name(
    function: &mut FunctionReport,
    image: &LoadedImage,
    span: Option<&FunctionSpan>,
    pdb: &Names,
    inferred: &Names,
) {
    let address = function.start_va;
    let (name, origin) = if let Some(name) = native_name(image, span, address) {
        let origin = if image.format == BinaryFormat::RyuJit {
            SymbolOrigin::RyuJit
        } else {
            SymbolOrigin::Native
        };
        (name.to_owned(), origin)
    } else if let Some(name) = pdb.get(&address) {
        (name.clone(), SymbolOrigin::Pdb)
    } else if let Some(name) = inferred.get(&address) {
        (name.clone(), SymbolOrigin::DbgHelp)
    } else {
        (
            format!("sub_{:08x}", address.saturating_sub(image.image_base)),
            SymbolOrigin::Synthetic,
        )
    };
    let (full, short, namespace) = demangle(&name);
    let prefix = if origin == SymbolOrigin::DbgHelp {
        "~"
    } else {
        ""
    };
    function.raw_name = name;
    function.full_name = format!("{prefix}{full}");
    function.short_name = format!("{prefix}{short}");
    function.crate_or_ns = if origin == SymbolOrigin::Synthetic {
        "unknown".to_owned()
    } else {
        namespace
    };
    function.symbol_origin = origin;
}

fn strip_hash(name: &str) -> &str {
    if let Some((head, tail)) = name.rsplit_once("::h")
        && tail.len() == 16
        && tail
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return head;
    }
    name
}

fn matching_angle_close(s: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '<' => depth += 1,
            '>' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_as(s: &str) -> Option<(&str, &str)> {
    let bytes = s.as_bytes();
    let mut angle = 0usize;
    let mut paren = 0usize;
    let mut bracket = 0usize;
    for (idx, ch) in s.char_indices() {
        match ch {
            '<' => angle += 1,
            '>' => angle = angle.saturating_sub(1),
            '(' => paren += 1,
            ')' => paren = paren.saturating_sub(1),
            '[' => bracket += 1,
            ']' => bracket = bracket.saturating_sub(1),
            ' ' if angle == 0
                && paren == 0
                && bracket == 0
                && bytes.get(idx..idx + 4) == Some(b" as ") =>
            {
                return Some((&s[..idx], &s[idx + 4..]));
            }
            _ => {}
        }
    }
    None
}

fn leading_rust_crate(mut s: &str) -> Option<&str> {
    loop {
        s = s.trim_start();
        if let Some(rest) = s
            .strip_prefix('<')
            .or_else(|| s.strip_prefix('&'))
            .or_else(|| s.strip_prefix("*const "))
            .or_else(|| s.strip_prefix("*mut "))
            .or_else(|| s.strip_prefix("mut "))
            .or_else(|| s.strip_prefix("dyn "))
            .or_else(|| s.strip_prefix("impl "))
        {
            s = rest;
            continue;
        }
        if let Some(after_tick) = s.strip_prefix('\'')
            && let Some((_, rest)) = after_tick.split_once(' ')
        {
            s = rest;
            continue;
        }
        break;
    }
    let (head, _) = s.split_once("::")?;
    let head = head.trim();
    if !head.is_empty()
        && head
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        Some(head)
    } else {
        None
    }
}

fn extract_namespace(qualified: &str) -> String {
    let trimmed = qualified.trim();
    let trimmed = trimmed.strip_prefix("enum2$").unwrap_or(trimmed);
    if trimmed.starts_with('<')
        && let Some(close) = matching_angle_close(trimmed)
    {
        let inner = &trimmed[1..close];
        if let Some((self_ty, trait_ty)) = split_top_level_as(inner)
            && let Some(ns) = leading_rust_crate(self_ty).or_else(|| leading_rust_crate(trait_ty))
        {
            return ns.to_owned();
        }
        if let Some(ns) = leading_rust_crate(inner) {
            return ns.to_owned();
        }
        if let Some(tail) = trimmed[close + 1..].strip_prefix("::")
            && let Some(ns) = leading_rust_crate(tail)
        {
            return ns.to_owned();
        }
    }
    // Exclude parameter text; a .NET method may use dots for namespaces and
    // colons for the method separator. Rust v0's alternate rendering also
    // removes crate disambiguators.
    let head = trimmed.split('(').next().unwrap_or(trimmed).trim();
    let ns = head.split("::").next().unwrap_or(head);
    let ns = ns.split('.').next().unwrap_or(ns);
    let ns = ns.split(':').next().unwrap_or(ns);
    ns.trim().to_owned()
}

fn demangle(raw: &str) -> (String, String, String) {
    use msvc_demangler::DemangleFlags as Flags;
    let (full, short, qualified) = if let Ok(rust) = rustc_demangle::try_demangle(raw) {
        let full = rust.to_string();
        let short = format!("{rust:#}");
        (full, short.clone(), short)
    } else if let Ok(full) = msvc_demangler::demangle(raw, Flags::COMPLETE) {
        let qualified =
            msvc_demangler::demangle(raw, Flags::NAME_ONLY).unwrap_or_else(|_| full.clone());
        (full.clone(), full, qualified)
    } else if let Ok(symbol) = cpp_demangle::Symbol::new(raw.as_bytes())
        && let Ok(full) = symbol.demangle(&cpp_demangle::DemangleOptions::default())
    {
        let qualified = symbol
            .demangle(
                &cpp_demangle::DemangleOptions::default()
                    .no_return_type()
                    .no_params(),
            )
            .unwrap_or_else(|_| full.clone());
        (full.clone(), full, qualified)
    } else {
        (raw.to_owned(), raw.to_owned(), raw.to_owned())
    };
    let short = strip_hash(&short).to_owned();
    let namespace = extract_namespace(&qualified);
    (full, short, namespace)
}

#[derive(Debug)]
struct Rsds {
    guid: [u8; 16],
    age: u32,
    path: String,
}

fn rsds(path: &Path) -> Result<Option<Rsds>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let pe = PeFile64::parse(bytes.as_slice()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(pe
        .pdb_info()
        .map_err(|e| format!("PE CodeView: {e}"))?
        .map(|info| Rsds {
            guid: info.guid(),
            age: info.age(),
            path: String::from_utf8_lossy(info.path()).into_owned(),
        }))
}

fn pdb_candidates(binary: &Path, embedded: &str) -> Vec<PathBuf> {
    if embedded.is_empty() {
        return Vec::new();
    }
    // RSDS always describes a Windows path; a Linux host must recognize its
    // backslashes when looking for a copied PDB beside the binary.
    let basename = embedded.rsplit(['\\', '/']).next().unwrap_or(embedded);
    let parent = binary.parent().unwrap_or_else(|| Path::new("."));
    let embedded_path = PathBuf::from(embedded);
    let mut candidates = Vec::new();
    if !basename.is_empty() {
        candidates.push(parent.join(basename));
    }
    if !candidates.contains(&embedded_path) {
        candidates.push(embedded_path);
    }
    candidates
}

fn pdb_names(path: &Path, image: &LoadedImage, explicit: Option<&Path>) -> Result<Names, String> {
    if image.format != BinaryFormat::Pe64 {
        return if explicit.is_some() {
            Err("--pdb requires a PE64 binary with CodeView RSDS identity".into())
        } else {
            Ok(Names::new())
        };
    }
    let identity = rsds(path)?;
    if let Some(pdb) = explicit {
        let identity = identity
            .as_ref()
            .ok_or("--pdb requires CodeView RSDS identity to verify the PDB")?;
        return read_pdb_names(pdb, image.image_base, identity);
    }
    if let Some(identity) = identity {
        for candidate in pdb_candidates(path, &identity.path) {
            if let Ok(names) = read_pdb_names(&candidate, image.image_base, &identity) {
                return Ok(names);
            }
        }
    }
    Ok(Names::new())
}

fn read_pdb_names(path: &Path, base: u64, identity: &Rsds) -> Result<Names, String> {
    let error = |e: pdb::Error| format!("PDB {}: {e}", path.display());
    let file = File::open(path).map_err(|e| format!("PDB {}: {e}", path.display()))?;
    let mut pdb = pdb::PDB::open(file).map_err(error)?;
    let info = pdb.pdb_information().map_err(error)?;
    let debug = pdb.debug_information().map_err(error)?;
    // The info-stream age can increase when post-processing a matching PDB.
    // The original linker age (if present) must equal the image's RSDS age.
    if info.guid.to_bytes_le() != identity.guid
        || info.age < identity.age
        || debug.age().is_some_and(|age| age != identity.age)
    {
        return Err(format!(
            "PDB {} does not match PE CodeView GUID/age",
            path.display()
        ));
    }

    let map = pdb.address_map().map_err(error)?;
    let mut names = Names::new();
    let globals = pdb.global_symbols().map_err(error)?;
    collect_pdb(globals.iter(), &map, base, &mut names).map_err(error)?;

    // Procedure records are generally in per-compiland streams. Public
    // names come first so mangled public identities remain usable by cargo asm.
    let mut modules = debug.modules().map_err(error)?;
    while let Some(module) = modules.next().map_err(error)? {
        if let Some(info) = pdb.module_info(&module).map_err(error)? {
            collect_pdb(info.symbols().map_err(error)?, &map, base, &mut names).map_err(error)?;
        }
    }
    Ok(names)
}

fn collect_pdb(
    mut symbols: pdb::SymbolIter<'_>,
    map: &pdb::AddressMap<'_>,
    base: u64,
    names: &mut Names,
) -> pdb::Result<()> {
    while let Some(symbol) = symbols.next()? {
        let (offset, name) = match symbol.parse() {
            Ok(SymbolData::Public(s)) if s.code || s.function => (s.offset, s.name),
            Ok(SymbolData::Procedure(s)) => (s.offset, s.name),
            Ok(_) | Err(pdb::Error::UnimplementedSymbolKind(_)) => continue,
            Err(e) => return Err(e),
        };
        if let Some(rva) = offset.to_rva(map)
            && let Some(va) = base.checked_add(u64::from(rva.0))
            && !name.as_bytes().is_empty()
        {
            names
                .entry(va)
                .or_insert_with(|| name.to_string().into_owned());
        }
    }
    Ok(())
}

#[cfg(windows)]
mod windows {
    use super::*;
    use libloading::os::windows::Library;
    use std::{
        error::Error as _,
        ffi::{OsString, c_void},
        mem::size_of,
        os::windows::{
            ffi::{OsStrExt, OsStringExt},
            fs::OpenOptionsExt,
            io::AsRawHandle,
        },
        ptr,
    };
    use windows_sys::Win32::{
        Foundation::{FreeLibrary, HANDLE, HMODULE},
        System::{
            LibraryLoader::{
                DONT_RESOLVE_DLL_REFERENCES, GetModuleFileNameW, LOAD_LIBRARY_AS_IMAGE_RESOURCE,
                LoadLibraryExW,
            },
            Threading::GetCurrentProcess,
        },
    };

    // SAFETY: SDK SymInitializeW signature; caller supplies a valid session and wide string.
    type SymInitialize = unsafe extern "system" fn(HANDLE, *const u16, i32) -> i32;
    // SAFETY: SDK SymCleanup signature; caller supplies an initialized session.
    type SymCleanup = unsafe extern "system" fn(HANDLE) -> i32;
    // SAFETY: SDK SymLoadModuleExW signature; caller supplies live strings and session.
    type SymLoadModule = unsafe extern "system" fn(
        HANDLE,
        HANDLE,
        *const u16,
        *const u16,
        u64,
        u32,
        *const c_void,
        u32,
    ) -> u64;
    // SAFETY: SDK SymFromAddrW signature; caller supplies writable displacement and symbol buffer.
    type SymFromAddr = unsafe extern "system" fn(HANDLE, u64, *mut u64, *mut SymbolInfo<1>) -> i32;

    // FILE_ID_INFO identifies the file on its volume even through hard links.
    #[repr(C)]
    #[derive(Default, Eq, PartialEq)]
    struct FileIdInfo {
        volume_serial_number: u64,
        file_id: [u8; 16],
    }

    #[link(name = "kernel32")]
    // SAFETY: declarations match the Windows SDK ABIs.
    unsafe extern "system" {
        fn GetFileInformationByHandleEx(
            file: HANDLE,
            class: i32,
            info: *mut c_void,
            size: u32,
        ) -> i32;
        fn GetSystemDirectoryW(path: *mut u16, size: u32) -> u32;
    }

    fn file_identity(file: &File) -> Result<FileIdInfo, String> {
        const FILE_ID_INFO_CLASS: i32 = 18;
        let mut info = FileIdInfo::default();
        // SAFETY: file owns a live handle; info is writable and sized for FILE_ID_INFO.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(),
                FILE_ID_INFO_CLASS,
                (&mut info as *mut FileIdInfo).cast(),
                size_of::<FileIdInfo>() as u32,
            )
        };
        if ok == 0 {
            return Err(win_error("GetFileInformationByHandleEx"));
        }
        Ok(info)
    }

    fn open_for_reading(path: &Path) -> Result<File, String> {
        // Deny deletion and writes while the provider and target are in use.
        std::fs::OpenOptions::new()
            .read(true)
            .share_mode(1) // FILE_SHARE_READ
            .open(path)
            .map_err(|e| format!("DbgHelp {path:?}: {e}"))
    }

    fn distinct_files(provider: &Path, binary: &Path) -> Result<(File, File), String> {
        let provider_file = open_for_reading(provider)?;
        let binary_file = open_for_reading(binary)?;
        if file_identity(&provider_file)? == file_identity(&binary_file)? {
            return Err("DbgHelp provider must not be the audited target".into());
        }
        Ok((provider_file, binary_file))
    }

    const MAX_NAME: usize = 2048;

    #[derive(Debug, Default, PartialEq, Eq)]
    struct QueryTally {
        queried: usize,
        resolved: usize,
        rejected_displacement: usize,
        failed: usize,
        invalid: usize,
        invalid_addresses: usize,
    }

    impl QueryTally {
        fn query_address(&mut self, address: u64, image_base: u64, base: u64) -> Option<u64> {
            let query = address
                .checked_sub(image_base)
                .and_then(|rva| base.checked_add(rva));
            if query.is_none() {
                self.invalid_addresses += 1;
            }
            query
        }

        fn record(&mut self, ok: bool, displacement: u64, fuzzy: bool, len: usize) -> bool {
            self.queried += 1;
            if !ok {
                self.failed += 1;
            } else if !fuzzy && displacement != 0 {
                self.rejected_displacement += 1;
            } else if !(1..MAX_NAME).contains(&len) {
                self.invalid += 1;
            } else {
                self.resolved += 1;
                return true;
            }
            false
        }
    }

    #[derive(Debug, Default, PartialEq, Eq)]
    struct SymbolCoverage {
        native: usize,
        pdb: usize,
        dbghelp: usize,
        ryu_jit: usize,
        synthetic: usize,
    }

    impl SymbolCoverage {
        fn count(functions: &[FunctionReport]) -> Self {
            let mut coverage = Self::default();
            for f in functions {
                match f.symbol_origin {
                    SymbolOrigin::Native => coverage.native += 1,
                    SymbolOrigin::Pdb => coverage.pdb += 1,
                    SymbolOrigin::DbgHelp => coverage.dbghelp += 1,
                    SymbolOrigin::RyuJit => coverage.ryu_jit += 1,
                    SymbolOrigin::Synthetic => coverage.synthetic += 1,
                }
            }
            coverage
        }
    }

    #[derive(Default)]
    pub(super) struct Diagnostics {
        provider: Option<PathBuf>,
        queries: QueryTally,
    }

    impl Diagnostics {
        pub(super) fn report_queries(&self, binary: &Path, options: &SymbolOptions) {
            let provider = self
                .provider
                .as_ref()
                .map_or_else(|| "unavailable".to_owned(), |path| format!("{path:?}"));
            let mapping = if options.dbghelp_no_map {
                "no-map"
            } else {
                "mapped"
            };
            let matching = if options.dbghelp_fuzzy {
                "fuzzy"
            } else {
                "exact"
            };
            let q = &self.queries;
            eprintln!(
                "DbgHelp target={binary:?} provider={provider} mode={mapping}/{matching} queried={} resolved={} rejected_nonzero_displacement={} failed={} invalid={} invalid_addresses={}",
                q.queried,
                q.resolved,
                q.rejected_displacement,
                q.failed,
                q.invalid,
                q.invalid_addresses
            );
        }

        pub(super) fn report_coverage(&self, functions: &[FunctionReport]) {
            let coverage = SymbolCoverage::count(functions);
            eprintln!(
                "DbgHelp symbol origins total={} native={} pdb={} dbghelp={} ryu_jit={} synthetic={}",
                functions.len(),
                coverage.native,
                coverage.pdb,
                coverage.dbghelp,
                coverage.ryu_jit,
                coverage.synthetic
            );
            if coverage.dbghelp == 0 {
                if self.queries.queried == 0 && self.queries.invalid_addresses == 0 {
                    eprintln!(
                        "warning: DbgHelp supplied zero inferred names (no functions needed a lookup)"
                    );
                } else {
                    eprintln!("warning: DbgHelp supplied zero inferred names");
                }
            }
        }
    }

    // SYMBOL_INFOW has a trailing flexible buffer (Name[1] in the SDK).
    // The one-element form supplies SizeOfStruct; the larger form provides
    // actual storage for MaxNameLen UTF-16 code units.
    #[repr(C)]
    struct SymbolInfo<const N: usize> {
        size_of_struct: u32,
        type_index: u32,
        reserved: [u64; 2],
        index: u32,
        size: u32,
        mod_base: u64,
        flags: u32,
        value: u64,
        address: u64,
        register: u32,
        scope: u32,
        tag: u32,
        name_len: u32,
        max_name_len: u32,
        name: [u16; N],
    }

    impl SymbolInfo<MAX_NAME> {
        fn new() -> Self {
            Self {
                size_of_struct: size_of::<SymbolInfo<1>>() as u32,
                type_index: 0,
                reserved: [0; 2],
                index: 0,
                size: 0,
                mod_base: 0,
                flags: 0,
                value: 0,
                address: 0,
                register: 0,
                scope: 0,
                tag: 0,
                name_len: 0,
                max_name_len: MAX_NAME as u32,
                name: [0; MAX_NAME],
            }
        }
    }

    struct MappedImage(HMODULE);

    impl Drop for MappedImage {
        fn drop(&mut self) {
            // SAFETY: this is the original tagged handle returned by
            // LoadLibraryExW, owned by this guard and released exactly once.
            unsafe { FreeLibrary(self.0) };
        }
    }

    struct Session<'a> {
        process: HANDLE,
        cleanup: SymCleanup,
        _library: &'a Library,
    }

    impl Drop for Session<'_> {
        fn drop(&mut self) {
            // SAFETY: SymInitializeW succeeded for this handle, and the borrowed
            // library keeps the cleanup function loaded until this guard drops.
            unsafe { (self.cleanup)(self.process) };
        }
    }

    fn wide(path: &Path) -> Result<Vec<u16>, String> {
        let mut units: Vec<_> = path.as_os_str().encode_wide().collect();
        if units.contains(&0) {
            return Err(format!("DbgHelp path contains NUL: {path:?}"));
        }
        units.push(0);
        Ok(units)
    }

    fn system_directory() -> Option<PathBuf> {
        let mut path = [0; 260];
        // SAFETY: path is a writable UTF-16 buffer with the supplied capacity.
        let len = unsafe { GetSystemDirectoryW(path.as_mut_ptr(), path.len() as u32) } as usize;
        if (1..path.len()).contains(&len) {
            return Some(OsString::from_wide(&path[..len]).into());
        }
        None
    }

    fn find_provider(
        cwd: &Path,
        binary: &Path,
        executable: Option<&Path>,
        path_dirs: impl IntoIterator<Item = PathBuf>,
        system_dir: Option<PathBuf>,
        mut is_file: impl FnMut(&Path) -> bool,
    ) -> Option<PathBuf> {
        [
            Some(cwd),
            binary.parent(),
            executable.and_then(Path::parent),
        ]
        .into_iter()
        .flatten()
        .map(Path::to_path_buf)
        .chain(path_dirs)
        .chain(system_dir)
        .map(|dir| dir.join("dbghelp.dll"))
        .find(|path| is_file(path))
    }

    fn canonicalize(path: &Path) -> Result<PathBuf, String> {
        std::fs::canonicalize(path).map_err(|e| format!("DbgHelp {path:?}: {e}"))
    }

    fn dll_path(binary: &Path, requested: &DbgHelpPath) -> Result<PathBuf, String> {
        if let DbgHelpPath::Explicit(path) = requested {
            // An explicit path bypasses discovery and the implicit loader search order.
            return canonicalize(path);
        }
        let cwd = std::env::current_dir().map_err(|e| format!("DbgHelp CWD: {e}"))?;
        let executable = std::env::current_exe().ok();
        let path = std::env::var_os("PATH");
        find_provider(
            &cwd,
            binary,
            executable.as_deref(),
            path.as_ref().into_iter().flat_map(std::env::split_paths),
            system_directory(),
            |candidate| candidate.is_file(),
        )
            .ok_or_else(|| {
                "dbghelp.dll not found in CWD, target directory, cargo-fma executable directory, PATH or System32".to_owned()
            })
            .and_then(|path| canonicalize(&path))
    }

    fn loaded_provider_path(module: HMODULE) -> Result<PathBuf, String> {
        let mut path = vec![0; 260];
        loop {
            // SAFETY: module is kept loaded by the caller and path is writable
            // for the supplied number of UTF-16 code units.
            let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) }
                as usize;
            if len == 0 {
                return Err(win_error("GetModuleFileNameW"));
            }
            if len < path.len() {
                return canonicalize(&PathBuf::from(OsString::from_wide(&path[..len])));
            }
            if path.len() == 32_768 {
                return Err("DbgHelp loaded provider path exceeds the Windows path limit".into());
            }
            path.resize((path.len() * 2).min(32_768), 0);
        }
    }

    fn win_error(operation: &str) -> String {
        format!("DbgHelp {operation}: {}", std::io::Error::last_os_error())
    }

    pub(super) fn resolve(
        binary: &Path,
        image: &LoadedImage,
        requested: &DbgHelpPath,
        options: &SymbolOptions,
        addresses: impl Iterator<Item = u64>,
        diagnostics: &mut Diagnostics,
    ) -> Result<Names, String> {
        if image.format != BinaryFormat::Pe64 {
            return Err("--dbghelp requires a PE64 binary".into());
        }
        // DbgHelp maintains process-global state and is not thread-safe.
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _lock = LOCK.lock().map_err(|_| "DbgHelp session lock poisoned")?;
        let dll = dll_path(binary, requested)?;
        let binary = canonicalize(binary)?;
        let (provider_file, _binary_file) = distinct_files(&dll, &binary)?;
        // SAFETY: --dbghelp opts in to executing the selected provider.
        // The guarded file identities rule out loading a direct target alias.
        let library = unsafe { Library::new(&dll) }.map_err(|e| {
            let detail = e
                .source()
                .map_or_else(|| e.to_string(), ToString::to_string);
            format!("DbgHelp could not load provider {dll:?}: {detail}")
        })?;
        let module = library.into_raw();
        // SAFETY: into_raw transferred ownership of the live library to this
        // scope. Restore the RAII guard before any operations that can fail.
        let library = unsafe { Library::from_raw(module) };
        let loaded_path = diagnostics
            .provider
            .insert(loaded_provider_path(module as HMODULE)?)
            .as_path();
        if loaded_path != dll
            && file_identity(&open_for_reading(loaded_path)?)? != file_identity(&provider_file)?
        {
            return Err(format!(
                "DbgHelp loaded provider {loaded_path:?} instead of {dll:?}"
            ));
        }
        // SAFETY: these names and signatures match the DbgHelp SDK ABI; the
        // library remains alive for all calls and the cleanup guard.
        let (initialize, cleanup, load, from_addr) = unsafe {
            (
                *library
                    .get::<SymInitialize>(b"SymInitializeW\0")
                    .map_err(|e| {
                        format!("DbgHelp provider {loaded_path:?} is missing SymInitializeW: {e}")
                    })?,
                *library.get::<SymCleanup>(b"SymCleanup\0").map_err(|e| {
                    format!("DbgHelp provider {loaded_path:?} is missing SymCleanup: {e}")
                })?,
                *library
                    .get::<SymLoadModule>(b"SymLoadModuleExW\0")
                    .map_err(|e| {
                        format!("DbgHelp provider {loaded_path:?} is missing SymLoadModuleExW: {e}")
                    })?,
                *library.get::<SymFromAddr>(b"SymFromAddrW\0").map_err(|e| {
                    format!("DbgHelp provider {loaded_path:?} is missing SymFromAddrW: {e}")
                })?,
            )
        };
        let image_path = wide(&binary)?;
        let search = wide(binary.parent().unwrap_or_else(|| Path::new(".")))?;
        let (mapping, process, base) = if options.dbghelp_no_map {
            (None, 0x1337usize as HANDLE, image.image_base)
        } else {
            // SAFETY: the filename is NUL terminated, null hFile is required,
            // and the flags prevent target initialization or import resolution.
            let module = unsafe {
                LoadLibraryExW(
                    image_path.as_ptr(),
                    ptr::null_mut(),
                    LOAD_LIBRARY_AS_IMAGE_RESOURCE | DONT_RESOLVE_DLL_REFERENCES,
                )
            };
            if module.is_null() {
                return Err(win_error("LoadLibraryExW"));
            }
            // SAFETY: GetCurrentProcess yields a pseudo-handle, which is not
            // owned and must not be closed.
            let process = unsafe { GetCurrentProcess() };
            (
                Some(MappedImage(module)),
                process,
                (module as usize & !0x3) as u64,
            )
        };
        let _mapping = mapping;
        // SAFETY: search is NUL terminated, process is the agreed session
        // identity, and invade-process is false.
        if unsafe { initialize(process, search.as_ptr(), 0) } == 0 {
            return Err(win_error("SymInitializeW"));
        }
        let _session = Session {
            process,
            cleanup,
            _library: &library,
        };
        let size = u32::try_from(image.image_size)
            .map_err(|_| "DbgHelp image exceeds 32-bit module size")?;
        // SAFETY: valid initialized session, live NUL-terminated image path,
        // known module base/size and null optional parameters.
        let loaded = unsafe {
            load(
                process,
                ptr::null_mut(),
                image_path.as_ptr(),
                ptr::null(),
                base,
                size,
                ptr::null(),
                0,
            )
        };
        if loaded == 0 {
            return Err(win_error("SymLoadModuleExW"));
        }
        if loaded != base {
            return Err(format!(
                "DbgHelp returned unexpected module base {loaded:#x}, expected {base:#x}"
            ));
        }
        let mut result = Names::new();
        for address in addresses {
            let Some(query) = diagnostics
                .queries
                .query_address(address, image.image_base, base)
            else {
                continue;
            };
            let mut symbol = SymbolInfo::<MAX_NAME>::new();
            let mut displacement = 0u64;
            // SAFETY: initialized session, writable displacement and an
            // aligned SYMBOL_INFOW buffer with the advertised name capacity.
            let ok = unsafe {
                from_addr(
                    process,
                    query,
                    &mut displacement,
                    (&mut symbol as *mut SymbolInfo<MAX_NAME>).cast(),
                )
            };
            let len = symbol.name_len as usize;
            if diagnostics
                .queries
                .record(ok != 0, displacement, options.dbghelp_fuzzy, len)
            {
                let name = String::from_utf16_lossy(&symbol.name[..len]);
                result.insert(address, name);
            }
        }
        Ok(result)
    }

    #[cfg(test)]
    #[test]
    fn provider_search_precedence() {
        let dirs = ["cwd", "target", "fma", "path1", "path2", "system32"];
        let providers = dirs.map(|dir| Path::new(dir).join("dbghelp.dll"));
        let binary = Path::new("target").join("target.exe");
        let executable = Path::new("fma").join("cargo-fma.exe");
        for first in 0..=providers.len() {
            let mut visited = Vec::new();
            let result = find_provider(
                Path::new("cwd"),
                &binary,
                Some(&executable),
                [PathBuf::from("path1"), PathBuf::from("path2")],
                Some("system32".into()),
                |candidate| {
                    visited.push(candidate.to_path_buf());
                    providers[first..].iter().any(|path| path == candidate)
                },
            );
            assert_eq!(result.as_ref(), providers.get(first));
            assert_eq!(visited, providers[..(first + 1).min(providers.len())]);
        }
    }

    #[cfg(test)]
    #[test]
    fn lookup_tally_preserves_exact_and_fuzzy_matching() {
        let mut tally = QueryTally::default();
        assert_eq!(tally.query_address(0x1020, 0x1000, 0x2000), Some(0x2020));
        assert_eq!(tally.query_address(0xfff, 0x1000, 0x2000), None);
        assert_eq!(tally.query_address(0x1020, 0x1000, u64::MAX), None);
        assert!(tally.record(true, 0, false, 1));
        assert!(!tally.record(true, 16, false, 1));
        assert!(tally.record(true, 16, true, MAX_NAME - 1));
        assert!(!tally.record(false, 16, false, 0));
        assert!(!tally.record(true, 0, false, 0));
        assert!(!tally.record(true, 16, true, MAX_NAME));
        assert_eq!(
            tally,
            QueryTally {
                queried: 6,
                resolved: 2,
                rejected_displacement: 1,
                failed: 1,
                invalid: 2,
                invalid_addresses: 2,
            }
        );
    }

    #[cfg(test)]
    #[test]
    fn coverage_counts_final_symbol_origins() {
        let functions = [
            SymbolOrigin::Native,
            SymbolOrigin::Pdb,
            SymbolOrigin::DbgHelp,
            SymbolOrigin::RyuJit,
            SymbolOrigin::Synthetic,
            SymbolOrigin::Synthetic,
        ]
        .map(|symbol_origin| FunctionReport {
            symbol_origin,
            ..Default::default()
        });
        assert_eq!(
            SymbolCoverage::count(&functions),
            SymbolCoverage {
                native: 1,
                pdb: 1,
                dbghelp: 1,
                ryu_jit: 1,
                synthetic: 2,
            }
        );
    }

    #[cfg(test)]
    #[test]
    fn sdk_symbol_info_layout() {
        assert_eq!(size_of::<SymbolInfo<1>>(), 88);
        assert_eq!(std::mem::offset_of!(SymbolInfo<1>, name), 84);
        assert_eq!(std::mem::offset_of!(SymbolInfo<MAX_NAME>, name), 84);
        assert_eq!(size_of::<FileIdInfo>(), 24);
    }

    #[cfg(test)]
    #[test]
    fn provider_hard_link_to_target_is_rejected() {
        let dir = std::env::temp_dir().join(format!(
            "cargo-fma-provider-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let target = dir.join("target.dll");
        let alias = dir.join("dbghelp.dll");
        let other = dir.join("other.dll");
        std::fs::write(&target, b"target").unwrap();
        std::fs::hard_link(&target, &alias).unwrap();
        std::fs::write(&other, b"target").unwrap();
        let rejected = distinct_files(&alias, &target).unwrap_err();
        let accepted = distinct_files(&other, &target).is_ok();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(rejected.contains("must not be the audited target"));
        assert!(accepted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn priority_and_inferred_prefix() {
        let mut image = LoadedImage {
            format: BinaryFormat::Pe64,
            image_base: 0x140000000,
            ..Default::default()
        };
        let va = image.image_base + 0x1234;
        let mut f = FunctionReport {
            start_va: va,
            ..Default::default()
        };
        let pdb = Names::from([(va, "pdb::name".into())]);
        let dbg = Names::from([(va, "proxy::name".into())]);
        image.native_symbols.insert(va, "native::name".into());
        apply_name(&mut f, &image, None, &pdb, &dbg);
        assert_eq!(
            (f.symbol_origin, f.raw_name.as_str()),
            (SymbolOrigin::Native, "native::name")
        );
        image.format = BinaryFormat::RyuJit;
        apply_name(&mut f, &image, None, &pdb, &dbg);
        assert_eq!(f.symbol_origin, SymbolOrigin::RyuJit);
        image.format = BinaryFormat::Pe64;
        image.native_symbols.clear();
        let span = FunctionSpan {
            start_va: va,
            raw_name: Some("chained::name".into()),
            ..Default::default()
        };
        apply_name(&mut f, &image, Some(&span), &pdb, &dbg);
        assert_eq!(
            (f.symbol_origin, f.raw_name.as_str()),
            (SymbolOrigin::Native, "chained::name")
        );
        apply_name(&mut f, &image, None, &pdb, &dbg);
        assert_eq!(
            (f.symbol_origin, f.raw_name.as_str()),
            (SymbolOrigin::Pdb, "pdb::name")
        );
        apply_name(&mut f, &image, None, &Names::new(), &dbg);
        assert_eq!(
            (f.symbol_origin, f.raw_name.as_str()),
            (SymbolOrigin::DbgHelp, "proxy::name")
        );
        assert_eq!(f.full_name, "~proxy::name");
        assert_eq!(f.short_name, "~proxy::name");
        assert_eq!(f.crate_or_ns, "proxy");
        apply_name(&mut f, &image, None, &Names::new(), &Names::new());
        assert_eq!(
            (f.symbol_origin, f.raw_name.as_str(), f.crate_or_ns.as_str()),
            (SymbolOrigin::Synthetic, "sub_00001234", "unknown")
        );
    }

    #[test]
    fn universal_demangling() {
        let (full, short, namespace) = demangle("_ZN3foo3bar17h0123456789abcdefE");
        assert_eq!(full, "foo::bar::h0123456789abcdef");
        assert_eq!(short, "foo::bar");
        assert_eq!(namespace, "foo");
        let (full, _, namespace) = demangle("?bar@foo@@YAXH@Z");
        assert!(full.contains("foo::bar"), "{full}");
        assert_eq!(namespace, "foo");
        let (full, _, namespace) = demangle("_ZN3foo3barEi");
        assert_eq!(full, "foo::bar(int)");
        assert_eq!(namespace, "foo");
        let (full, short, namespace) = demangle("Game.Transform:Update()");
        assert_eq!(full, "Game.Transform:Update()");
        assert_eq!(full, short);
        assert_eq!(namespace, "Game");
        // .NET RyuJIT method without dotted namespace uses single colon.
        assert_eq!(demangle("Program:Transform(Vector4)").2, "Program");
        assert_eq!(demangle("Program:Main()").2, "Program");
        assert_eq!(
            demangle("Interop+Kernel32:GetFileType").2,
            "Interop+Kernel32"
        );
        // Rust trait-impl wrappers normalize to the underlying crate name.
        assert_eq!(
            extract_namespace("<regex_automata::meta::Regex as core::clone::Clone>::clone"),
            "regex_automata"
        );
        assert_eq!(
            extract_namespace("<&mut std::io::Stdout as core::fmt::Write>::write_str"),
            "std"
        );
        assert_eq!(
            extract_namespace("<[u8] as scroll::ctx::TryFromCtx>::try_from_ctx"),
            "scroll"
        );
        assert_eq!(
            extract_namespace("<cargo_fma::audit::model::FpPrecisionMix>::packed_scalar_ratio"),
            "cargo_fma"
        );
        assert_eq!(
            extract_namespace("enum2$<core::option::Option<u32>>::unwrap"),
            "core"
        );
        assert_eq!(
            extract_namespace(
                "<<alloc::vec::Vec<u8> as core::ops::Deref>::Target as core::fmt::Debug>::fmt"
            ),
            "alloc"
        );
        assert_eq!(strip_hash("foo::h0123456789abcde"), "foo::h0123456789abcde");
        assert_eq!(
            strip_hash("foo::h0123456789abcdef::bar"),
            "foo::h0123456789abcdef::bar"
        );
    }

    #[test]
    fn rsds_candidates_check_binary_directory_first() {
        let binary = Path::new("rel/game.exe");
        let candidates = pdb_candidates(binary, r"C:\build\game.pdb");
        assert_eq!(candidates[0], Path::new("rel").join("game.pdb"));
        assert_eq!(candidates[1], Path::new(r"C:\build\game.pdb"));
    }

    #[cfg(not(windows))]
    #[test]
    fn dbghelp_on_non_windows_is_an_error() {
        let options = SymbolOptions {
            dbghelp: Some(DbgHelpPath::Auto),
            ..Default::default()
        };
        let error = resolve_symbols(
            Path::new("unused"),
            &LoadedImage::default(),
            &mut AuditReport::default(),
            &options,
        )
        .unwrap_err();
        assert!(error.contains("only on Windows"));
    }
}
