use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

const FAST_MATH_TOKENS: &[&str] = &[
    "fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc",
];

/// Patch a single LLVM IR line, injecting `flags` (e.g. &["reassoc", "contract"])
/// onto `fadd`, `fsub`, `fmul`, `fdiv` instructions if not already `fast`.
/// Returns `Some(patched_line)` if modified, or `None` if unchanged.
fn patch_ir_line(line: &str, flags: &[&str]) -> Option<String> {
    // Fast reject: almost all lines are not FP binary ops.
    let eq_pos = line.find(" = f")?;
    let lhs = &line[..eq_pos];
    let trimmed_lhs = lhs.trim_start();
    if !trimmed_lhs.starts_with('%') {
        return None;
    }

    let after_eq = &line[eq_pos + 3..]; // starts at 'f'
    let op_len = if after_eq.starts_with("fadd ")
        || after_eq.starts_with("fsub ")
        || after_eq.starts_with("fmul ")
        || after_eq.starts_with("fdiv ")
    {
        4
    } else {
        return None;
    };

    let prefix_end = eq_pos + 3 + op_len;
    let rest = &line[prefix_end..];

    // Scan any existing fast-math flags immediately after the opcode.
    let mut cursor = 0usize;
    let mut existing: Vec<&str> = Vec::new();
    let bytes = rest.as_bytes();
    while cursor < bytes.len() {
        // skip ASCII spaces
        let ws_start = cursor;
        while cursor < bytes.len() && bytes[cursor] == b' ' {
            cursor += 1;
        }
        if cursor == ws_start || cursor >= bytes.len() {
            cursor = ws_start;
            break;
        }
        let tok_start = cursor;
        while cursor < bytes.len()
            && bytes[cursor] != b' '
            && bytes[cursor] != b'\r'
            && bytes[cursor] != b'\n'
        {
            cursor += 1;
        }
        let tok = &rest[tok_start..cursor];
        if FAST_MATH_TOKENS.contains(&tok) {
            existing.push(tok);
        } else {
            cursor = ws_start;
            break;
        }
    }

    if existing.contains(&"fast") {
        return None;
    }

    let mut to_add: Vec<&str> = Vec::new();
    for &fl in flags {
        if !existing.contains(&fl) {
            to_add.push(fl);
        }
    }
    if to_add.is_empty() {
        return None;
    }

    let mut out = String::with_capacity(line.len() + 24);
    out.push_str(&line[..prefix_end + cursor]);
    for fl in to_add {
        out.push(' ');
        out.push_str(fl);
    }
    out.push_str(&rest[cursor..]);
    Some(out)
}

pub fn inject_ir_file(ll_in: &Path, ll_out: &Path, flags: &[&str]) -> Result<(u64, u64), String> {
    let fin = File::open(ll_in).map_err(|e| format!("open {}: {e}", ll_in.display()))?;
    let fout = File::create(ll_out).map_err(|e| format!("create {}: {e}", ll_out.display()))?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, fin);
    let mut writer = BufWriter::with_capacity(4 * 1024 * 1024, fout);

    let mut line = String::with_capacity(512);
    let mut patched = 0u64;
    let mut total_fp = 0u64;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read IR: {e}"))?;
        if n == 0 {
            break;
        }
        if line.contains(" = f") {
            // Check whether it's an FP binary op even if already flagged
            let is_fp_op = line.contains(" = fadd ")
                || line.contains(" = fsub ")
                || line.contains(" = fmul ")
                || line.contains(" = fdiv ");
            if is_fp_op {
                total_fp += 1;
            }
            if let Some(new_line) = patch_ir_line(&line, flags) {
                writer
                    .write_all(new_line.as_bytes())
                    .map_err(|e| format!("write IR: {e}"))?;
                patched += 1;
                continue;
            }
        }
        writer
            .write_all(line.as_bytes())
            .map_err(|e| format!("write IR: {e}"))?;
    }
    writer.flush().map_err(|e| format!("flush IR: {e}"))?;
    Ok((patched, total_fp))
}

pub fn find_llvm_tool(sysroot: &Path, host: &str, name: &str) -> Result<PathBuf, String> {
    let exe_name = if cfg!(windows) {
        format!("{name}.exe")
    } else {
        name.to_string()
    };
    let candidate = sysroot
        .join("lib")
        .join("rustlib")
        .join(host)
        .join("bin")
        .join(&exe_name);
    if candidate.is_file() {
        return Ok(candidate);
    }
    Err(format!(
        "LLVM tool '{exe_name}' not found at {}.\nRun: rustup component add llvm-tools",
        candidate.display()
    ))
}

pub fn run_checked(cmd: &mut Command, step: &str) -> Result<(), String> {
    let status = cmd
        .status()
        .map_err(|e| format!("[cargo-fma] failed to spawn {step}: {e}"))?;
    if !status.success() {
        return Err(format!("[cargo-fma] {step} failed with status {status}"));
    }
    Ok(())
}

pub struct RewriteConfig<'a> {
    pub sysroot: &'a Path,
    pub host: &'a str,
    pub cpu: &'a str,
    pub flags: &'a [&'a str],
    pub strip_debug: bool,
    pub keep_temps: bool,
    pub opt_passes: &'a str,
}

fn llc_relocation_model(host: &str) -> Option<&'static str> {
    host.split('-')
        .any(|component| component == "linux")
        .then_some("pic")
}

/// Takes a Fat-LTO bitcode file (`*.lto.after-restriction.bc`), injects IR fast-math flags,
/// runs `opt -passes=lto<O3>` and `llc -O3 -filetype=obj`, and writes `obj_out`.
pub fn rewrite_and_compile_lto_bc(
    bc_in: &Path,
    obj_out: &Path,
    cfg: &RewriteConfig<'_>,
) -> Result<(), String> {
    let opt = find_llvm_tool(cfg.sysroot, cfg.host, "opt")?;
    let llvm_dis = find_llvm_tool(cfg.sysroot, cfg.host, "llvm-dis")?;
    let llc = find_llvm_tool(cfg.sysroot, cfg.host, "llc")?;

    let stem = obj_out.with_extension("");
    let bc_nodbg = PathBuf::from(format!("{}.nodbg.bc", stem.display()));
    let ll_base = PathBuf::from(format!("{}.base.ll", stem.display()));
    let ll_mod = PathBuf::from(format!("{}.fma.ll", stem.display()));
    let bc_opt = PathBuf::from(format!("{}.opt.bc", stem.display()));

    let total_t0 = Instant::now();

    let dis_input = if cfg.strip_debug {
        let t0 = Instant::now();
        eprintln!("[cargo-fma] stripping debug metadata from LTO bitcode...");
        run_checked(
            Command::new(&opt)
                .arg("--strip-debug")
                .arg(bc_in)
                .arg("-o")
                .arg(&bc_nodbg),
            "opt --strip-debug",
        )?;
        eprintln!(
            "[cargo-fma] strip-debug done in {:.1}s",
            t0.elapsed().as_secs_f64()
        );
        bc_nodbg.as_path()
    } else {
        bc_in
    };

    let t0 = Instant::now();
    eprintln!("[cargo-fma] disassembling bitcode to LLVM IR...");
    run_checked(
        Command::new(&llvm_dis)
            .arg(dis_input)
            .arg("-o")
            .arg(&ll_base),
        "llvm-dis",
    )?;
    eprintln!(
        "[cargo-fma] llvm-dis done in {:.1}s",
        t0.elapsed().as_secs_f64()
    );

    let t0 = Instant::now();
    let (patched, total_fp) = inject_ir_file(&ll_base, &ll_mod, cfg.flags)?;
    eprintln!(
        "[cargo-fma] injected [{}] onto {patched}/{total_fp} FP ops in {:.2}s",
        cfg.flags.join(" "),
        t0.elapsed().as_secs_f64()
    );

    if !cfg.keep_temps {
        let _ = std::fs::remove_file(&ll_base);
        if cfg.strip_debug {
            let _ = std::fs::remove_file(&bc_nodbg);
        }
    }

    let t0 = Instant::now();
    eprintln!(
        "[cargo-fma] optimizing IR with opt -passes={} -mcpu={}...",
        cfg.opt_passes, cfg.cpu
    );
    run_checked(
        Command::new(&opt)
            .arg(format!("-passes={}", cfg.opt_passes))
            .arg(format!("-mcpu={}", cfg.cpu))
            .arg(&ll_mod)
            .arg("-o")
            .arg(&bc_opt),
        "opt",
    )?;
    eprintln!("[cargo-fma] opt done in {:.1}s", t0.elapsed().as_secs_f64());

    if !cfg.keep_temps {
        let _ = std::fs::remove_file(&ll_mod);
    }

    let t0 = Instant::now();
    eprintln!(
        "[cargo-fma] lowering to machine code with llc -O3 -mcpu={}...",
        cfg.cpu
    );
    let mut llc_cmd = Command::new(&llc);
    llc_cmd.arg("-O3").arg(format!("-mcpu={}", cfg.cpu));
    if let Some(relocation_model) = llc_relocation_model(cfg.host) {
        llc_cmd.arg(format!("-relocation-model={relocation_model}"));
    }
    run_checked(
        llc_cmd
            .arg("-filetype=obj")
            .arg(&bc_opt)
            .arg("-o")
            .arg(obj_out),
        "llc",
    )?;
    eprintln!(
        "[cargo-fma] llc done in {:.1}s (total IR pipeline: {:.1}s)",
        t0.elapsed().as_secs_f64(),
        total_t0.elapsed().as_secs_f64()
    );

    if !cfg.keep_temps {
        let _ = std::fs::remove_file(&bc_opt);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uses_pic_relocations_for_linux_only() {
        assert_eq!(
            llc_relocation_model("x86_64-unknown-linux-gnu"),
            Some("pic")
        );
        assert_eq!(llc_relocation_model("x86_64-pc-windows-msvc"), None);
    }

    #[test]
    fn patches_plain_and_partial_flags() {
        assert_eq!(
            patch_ir_line("  %3 = fadd float %1, %2\n", &["reassoc", "contract"]).as_deref(),
            Some("  %3 = fadd reassoc contract float %1, %2\n")
        );
        assert_eq!(
            patch_ir_line("  %x = fmul nnan double %a, %b\n", &["reassoc", "contract"]).as_deref(),
            Some("  %x = fmul nnan reassoc contract double %a, %b\n")
        );
        assert_eq!(
            patch_ir_line("  %x = fsub fast float %a, %b\n", &["reassoc", "contract"]),
            None
        );
        assert_eq!(
            patch_ir_line("  %x = fadd contract float %a, %b\n", &["contract"]),
            None
        );
    }
}
