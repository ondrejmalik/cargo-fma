use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use crate::ir::{RewriteConfig, find_llvm_tool, rewrite_and_compile_lto_bc};

fn read_response_file(path: &Path) -> Result<(String, bool), String> {
    let bytes =
        fs::read(path).map_err(|e| format!("read response file {}: {e}", path.display()))?;
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        // UTF-16LE with BOM (common for rustc on Windows MSVC)
        let (chunks, _) = bytes[2..].as_chunks::<2>();
        let mut u16s = Vec::with_capacity(chunks.len());
        for &chunk in chunks {
            u16s.push(u16::from_le_bytes(chunk));
        }
        let s =
            String::from_utf16(&u16s).map_err(|e| format!("UTF-16 response file decode: {e}"))?;
        Ok((s, true))
    } else {
        let s = String::from_utf8_lossy(&bytes).into_owned();
        Ok((s, false))
    }
}

fn write_response_file(path: &Path, content: &str, utf16le: bool) -> Result<(), String> {
    if utf16le {
        let mut bytes = Vec::with_capacity(2 + content.len() * 2);
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        for u in content.encode_utf16() {
            bytes.extend_from_slice(&u.to_le_bytes());
        }
        fs::write(path, bytes).map_err(|e| format!("write response file {}: {e}", path.display()))
    } else {
        fs::write(path, content.as_bytes())
            .map_err(|e| format!("write response file {}: {e}", path.display()))
    }
}

/// Parse a response file into tokens (respecting double-quoted paths).
fn tokenize_response(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    for ch in text.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            c if c.is_whitespace() && !in_quotes => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn find_sibling_lto_bc(obj_path: &Path) -> Option<PathBuf> {
    let ext = obj_path.extension()?.to_str()?;
    if ext != "o" && ext != "obj" {
        return None;
    }
    let stem = obj_path.with_extension("");
    let after_restriction = PathBuf::from(format!("{}.lto.after-restriction.bc", stem.display()));
    if after_restriction.is_file() {
        return Some(after_restriction);
    }
    let lto_input = PathBuf::from(format!("{}.lto.input.bc", stem.display()));
    if lto_input.is_file() {
        return Some(lto_input);
    }
    None
}

fn maybe_rewrite_object(arg: &str, cfg: &RewriteConfig<'_>) -> Result<Option<String>, String> {
    let trimmed = arg.trim_matches('"');
    let obj_path = Path::new(trimmed);
    let Some(bc_path) = find_sibling_lto_bc(obj_path) else {
        return Ok(None);
    };
    let stem = obj_path.with_extension("");
    let new_obj = PathBuf::from(format!("{}.fma.o", stem.display()));
    eprintln!(
        "[cargo-fma] intercepted Fat-LTO object: {}",
        obj_path.display()
    );
    rewrite_and_compile_lto_bc(&bc_path, &new_obj, cfg)?;
    Ok(Some(new_obj.to_string_lossy().into_owned()))
}

fn quote_if_needed(s: &str) -> String {
    if s.contains(' ') || s.contains('\t') {
        format!("\"{s}\"")
    } else {
        s.to_string()
    }
}

fn resolve_real_linker(sysroot: &Path, host: &str) -> Result<(PathBuf, Vec<String>), String> {
    if let Ok(custom) = env::var("CARGO_FMA_REAL_LINKER")
        && !custom.trim().is_empty()
    {
        return Ok((PathBuf::from(custom), Vec::new()));
    }
    if cfg!(windows) {
        // Prefer rustup's bundled rust-lld.exe -flavor link (always installed with rustc on MSVC).
        if let Ok(rust_lld) = find_llvm_tool(sysroot, host, "rust-lld") {
            return Ok((rust_lld, vec!["-flavor".into(), "link".into()]));
        }
        return Ok((PathBuf::from("lld-link.exe"), Vec::new()));
    }
    Ok((PathBuf::from("cc"), Vec::new()))
}

pub fn run_linker_wrapper() -> ExitCode {
    let sysroot = match env::var("CARGO_FMA_SYSROOT") {
        Ok(s) => PathBuf::from(s),
        Err(_) => {
            eprintln!("[cargo-fma] internal error: CARGO_FMA_SYSROOT missing");
            return ExitCode::FAILURE;
        }
    };
    let host = env::var("CARGO_FMA_HOST").unwrap_or_else(|_| "x86_64-pc-windows-msvc".into());
    let cpu = env::var("CARGO_FMA_CPU").unwrap_or_else(|_| "x86-64-v3".into());
    let flags_raw = env::var("CARGO_FMA_FLAGS").unwrap_or_else(|_| "reassoc,contract".into());
    let flags_vec: Vec<&str> = flags_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    let strip_debug = env::var("CARGO_FMA_STRIP_DEBUG")
        .map(|v| v != "0")
        .unwrap_or(true);
    let keep_temps = env::var("CARGO_FMA_KEEP_TEMPS")
        .map(|v| v == "1")
        .unwrap_or(false);
    let opt_passes = env::var("CARGO_FMA_OPT_PASSES").unwrap_or_else(|_| "lto<O3>".into());

    let cfg = RewriteConfig {
        sysroot: &sysroot,
        host: &host,
        cpu: &cpu,
        flags: &flags_vec,
        strip_debug,
        keep_temps,
        opt_passes: &opt_passes,
    };

    let raw_args: Vec<String> = env::args().skip(1).collect();
    let mut final_args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut rewritten_count = 0usize;

    for arg in raw_args {
        if let Some(rsp_str) = arg.strip_prefix('@') {
            let rsp_path = Path::new(rsp_str);
            if rsp_path.is_file() {
                match read_response_file(rsp_path) {
                    Ok((content, is_utf16)) => {
                        let tokens = tokenize_response(&content);
                        let mut modified = false;
                        let mut new_tokens = Vec::with_capacity(tokens.len());
                        for tok in tokens {
                            match maybe_rewrite_object(&tok, &cfg) {
                                Ok(Some(new_obj)) => {
                                    new_tokens.push(quote_if_needed(&new_obj));
                                    modified = true;
                                    rewritten_count += 1;
                                }
                                Ok(None) => new_tokens.push(quote_if_needed(&tok)),
                                Err(e) => {
                                    eprintln!("{e}");
                                    return ExitCode::FAILURE;
                                }
                            }
                        }
                        if modified {
                            let new_rsp = PathBuf::from(format!("{}.fma", rsp_path.display()));
                            let sep = if cfg!(windows) { "\r\n" } else { "\n" };
                            if let Err(e) =
                                write_response_file(&new_rsp, &new_tokens.join(sep), is_utf16)
                            {
                                eprintln!("{e}");
                                return ExitCode::FAILURE;
                            }
                            final_args.push(format!("@{}", new_rsp.display()));
                            continue;
                        }
                    }
                    Err(e) => {
                        eprintln!("{e}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            final_args.push(arg);
        } else {
            match maybe_rewrite_object(&arg, &cfg) {
                Ok(Some(new_obj)) => {
                    final_args.push(new_obj);
                    rewritten_count += 1;
                }
                Ok(None) => final_args.push(arg),
                Err(e) => {
                    eprintln!("{e}");
                    return ExitCode::FAILURE;
                }
            }
        }
    }

    if rewritten_count == 0 {
        eprintln!(
            "[cargo-fma] note: no Fat-LTO bitcode sibling found; passing through to linker unchanged"
        );
    }

    let (linker, prefix_args) = match resolve_real_linker(&sysroot, &host) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::FAILURE;
        }
    };

    let status = Command::new(&linker)
        .args(&prefix_args)
        .args(&final_args)
        .status();

    match status {
        Ok(s) if s.success() => ExitCode::SUCCESS,
        Ok(s) => {
            eprintln!(
                "[cargo-fma] real linker ({}) exited with {s}",
                linker.display()
            );
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!(
                "[cargo-fma] failed to invoke real linker ({}): {e}",
                linker.display()
            );
            ExitCode::FAILURE
        }
    }
}
