use std::collections::HashMap;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use crate::ir::find_llvm_tool;

const NON_VEX_V_PREFIX: &[&str] = &[
    "verr", "verw", "vmcall", "vmlaunch", "vmresume", "vmxoff", "vmxon", "vmclear", "vmptrld",
    "vmptrst", "vmread", "vmwrite", "vmfunc", "vmmcall", "vmload", "vmsave", "vmrun", "vmgexit",
];

const YMM_MEM_ONLY: &[&str] = &[
    "vmovdqu",
    "vmovdqa",
    "vmovups",
    "vmovaps",
    "vmovntdq",
    "vmovntps",
    "vmovntpd",
    "vmovapd",
    "vmovupd",
    "vzeroupper",
    "vzeroall",
    "vinserti128",
    "vextracti128",
    "vinsertf128",
    "vextractf128",
    "vbroadcastss",
    "vbroadcastsd",
    "vpbroadcastb",
    "vpbroadcastw",
    "vpbroadcastd",
    "vpbroadcastq",
    "vbroadcasti128",
    "vbroadcastf128",
    "vpxor",
    "vxorps",
    "vxorpd",
    "vmovntdqa",
];

fn is_vex(mn: &str) -> bool {
    mn.starts_with('v') && !NON_VEX_V_PREFIX.iter().any(|p| mn.starts_with(p))
}

fn is_fma(mn: &str) -> bool {
    mn.starts_with("vfmadd")
        || mn.starts_with("vfmsub")
        || mn.starts_with("vfnmadd")
        || mn.starts_with("vfnmsub")
}

fn find_objdump(sysroot: &Path, host: &str) -> PathBuf {
    if let Ok(p) = find_llvm_tool(sysroot, host, "llvm-objdump") {
        return p;
    }
    PathBuf::from(if cfg!(windows) {
        "llvm-objdump.exe"
    } else {
        "llvm-objdump"
    })
}

pub fn run_audit(sysroot: &Path, host: &str, binary: &Path) -> Result<(), String> {
    if !binary.is_file() {
        return Err(format!("binary not found: {}", binary.display()));
    }
    let objdump = find_objdump(sysroot, host);
    let t0 = Instant::now();

    let mut child = Command::new(&objdump)
        .args([
            "-d",
            "--x86-asm-syntax=intel",
            "--no-show-raw-insn",
            "--no-leading-addr",
        ])
        .arg(binary)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn {}: {e}", objdump.display()))?;

    let stdout = child
        .stdout
        .take()
        .ok_or("failed to capture llvm-objdump stdout")?;
    let mut reader = BufReader::with_capacity(4 * 1024 * 1024, stdout);
    let mut line = String::with_capacity(256);

    let mut total = 0u64;
    let mut v128_s = 0u64;
    let mut v128_p = 0u64;
    let mut v256_fp = 0u64;
    let mut v256_int = 0u64;
    let mut v256_mem = 0u64;
    let mut evex = 0u64;
    let mut leg = 0u64;
    let mut fma_s = 0u64;
    let mut fma_128 = 0u64;
    let mut fma_256 = 0u64;
    let mut unfused_s = 0u64;
    let mut unfused_128 = 0u64;
    let mut unfused_256 = 0u64;
    let mut vzeroupper = 0u64;
    let mut vhadd = 0u64;
    let mut fma_counts: HashMap<String, u64> = HashMap::new();

    let mut prev_mn = String::new();
    let mut prev_ymm = false;

    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| format!("read objdump: {e}"))?;
        if n == 0 {
            break;
        }
        let s = line.trim();
        if s.is_empty()
            || s.ends_with(':')
            || s.contains("file format")
            || s.starts_with("Disassembly")
        {
            continue;
        }
        let mut parts = s.splitn(2, char::is_whitespace);
        let mut mn = parts.next().unwrap_or("");
        let mut ops = parts.next().unwrap_or("").trim();
        if matches!(
            mn,
            "int3" | "nop" | "data16" | "cs" | "ds" | "es" | "fs" | "gs" | "ss"
        ) {
            continue;
        }
        if matches!(mn, "lock" | "rep" | "repe" | "repne") && !ops.is_empty() {
            let mut p2 = ops.splitn(2, char::is_whitespace);
            mn = p2.next().unwrap_or("");
            ops = p2.next().unwrap_or("").trim();
        }
        total += 1;
        let has_ymm = ops.contains("ymm");
        let has_zmm = ops.contains("zmm") || ops.contains("{k");

        if has_zmm {
            evex += 1;
        } else if is_vex(mn) {
            if mn == "vzeroupper" {
                vzeroupper += 1;
            } else if matches!(mn, "vhaddps" | "vhsubps" | "vhaddpd" | "vhsubpd") {
                vhadd += 1;
            }
            if is_fma(mn) {
                *fma_counts.entry(mn.to_string()).or_insert(0) += 1;
                if has_ymm {
                    fma_256 += 1;
                } else if mn.ends_with("ss") || mn.ends_with("sd") {
                    fma_s += 1;
                } else {
                    fma_128 += 1;
                }
            }
            if has_ymm {
                if YMM_MEM_ONLY.contains(&mn) {
                    v256_mem += 1;
                } else if mn.starts_with("vp") {
                    v256_int += 1;
                } else {
                    v256_fp += 1;
                }
            } else if (mn.ends_with("ss") || mn.ends_with("sd")) && !mn.starts_with("vbroadcast") {
                v128_s += 1;
            } else {
                v128_p += 1;
            }
        } else if ops.contains("xmm") {
            leg += 1;
        }

        if matches!(prev_mn.as_str(), "vmulss" | "vmulsd")
            && matches!(mn, "vaddss" | "vsubss" | "vaddsd" | "vsubsd")
        {
            unfused_s += 1;
        } else if matches!(prev_mn.as_str(), "vmulps" | "vmulpd")
            && matches!(mn, "vaddps" | "vsubps" | "vaddpd" | "vsubpd")
        {
            if prev_ymm && has_ymm {
                unfused_256 += 1;
            } else {
                unfused_128 += 1;
            }
        }

        prev_mn.clear();
        prev_mn.push_str(mn);
        prev_ymm = has_ymm;
    }

    let _ = child.wait();

    let denom = total.max(1) as f64;
    let v128_tot = v128_s + v128_p;
    let v256_tot = v256_fp + v256_int + v256_mem;
    let fma_tot = fma_s + fma_128 + fma_256;
    let fma_packed = fma_128 + fma_256;
    let ratio_str = if fma_s > 0 {
        format!("{:.2}:1", fma_packed as f64 / fma_s as f64)
    } else if fma_packed > 0 {
        "inf:1".to_string()
    } else {
        "0:0".to_string()
    };

    let mut top_fma: Vec<(&String, &u64)> = fma_counts.iter().collect();
    top_fma.sort_by(|a, b| b.1.cmp(a.1));

    println!(
        "=== cargo-fma audit: {} ({:.1}s) ===",
        binary.display(),
        t0.elapsed().as_secs_f64()
    );
    println!("  Total instructions : {total}");
    println!(
        "  VEX 128-bit (xmm)  : {v128_tot} ({:.3}%) [scalar={v128_s}, packed={v128_p}]",
        100.0 * v128_tot as f64 / denom
    );
    println!(
        "  VEX 256-bit (ymm)  : {v256_tot} ({:.3}%) [fp={v256_fp} ({:.4}%), int={v256_int}, mem={v256_mem}]",
        100.0 * v256_tot as f64 / denom,
        100.0 * v256_fp as f64 / denom
    );
    println!(
        "  Legacy SSE (xmm)   : {leg} ({:.4}%) | EVEX/AVX-512: {evex}",
        100.0 * leg as f64 / denom
    );
    println!(
        "  FMA3 TOTAL         : {fma_tot} ({:.4}%) [scalar={fma_s}, 128b={fma_128}, 256b={fma_256}]",
        100.0 * fma_tot as f64 / denom
    );
    println!("  Packed:Scalar FMA  : {ratio_str}");
    println!("  Adjacent unfused   : scalar={unfused_s}, xmm={unfused_128}, ymm={unfused_256}");
    println!("  vzeroupper         : {vzeroupper} | vhadd/vhsub: {vhadd}");
    if !top_fma.is_empty() {
        let top_str: Vec<String> = top_fma
            .into_iter()
            .take(8)
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        println!("  Top FMA3           : {}", top_str.join(", "));
    }
    Ok(())
}
