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

fn is_hex_byte(token: &str) -> bool {
    token.len() == 2 && token.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_instruction_line(line: &str) -> Option<(&str, &str, bool)> {
    let s = line.trim();
    let mut tokens = s.split_whitespace().peekable();
    let first = tokens.next()?;
    let (mn, is_evex) = if is_hex_byte(first) {
        let is_evex = first.eq_ignore_ascii_case("62");
        while tokens.next_if(|token| is_hex_byte(token)).is_some() {}
        (tokens.next()?, is_evex)
    } else {
        (first, false)
    };
    let ops_start = s.find(mn)? + mn.len();
    Some((mn, s[ops_start..].trim(), is_evex))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EvexWidth {
    Xmm,
    Ymm,
    Zmm,
    Other,
}

fn evex_width(ops: &str) -> EvexWidth {
    if ops.contains("zmm") {
        EvexWidth::Zmm
    } else if ops.contains("ymm") {
        EvexWidth::Ymm
    } else if ops.contains("xmm") {
        EvexWidth::Xmm
    } else {
        EvexWidth::Other
    }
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
        .args(["-d", "--x86-asm-syntax=intel", "--no-leading-addr"])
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
    let mut evex_xmm = 0u64;
    let mut evex_ymm = 0u64;
    let mut evex_zmm = 0u64;
    let mut evex_other = 0u64;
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
        let Some((mut mn, mut ops, is_evex)) = parse_instruction_line(s) else {
            continue;
        };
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

        if is_evex {
            match evex_width(ops) {
                EvexWidth::Xmm => evex_xmm += 1,
                EvexWidth::Ymm => evex_ymm += 1,
                EvexWidth::Zmm => evex_zmm += 1,
                EvexWidth::Other => evex_other += 1,
            }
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
    let avx512 = evex_xmm + evex_ymm + evex_zmm + evex_other;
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
        "  Legacy SSE (xmm)   : {leg} ({:.4}%)",
        100.0 * leg as f64 / denom
    );
    println!(
        "  AVX-512 (EVEX)     : {avx512} ({:.4}%) [xmm={evex_xmm}, ymm={evex_ymm}, zmm={evex_zmm}, other={evex_other}]",
        100.0 * avx512 as f64 / denom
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifies_evex_with_xmm_ymm_and_zmm_operands() {
        for line in [
            "62 f1 7c 08 58 c1 vaddps xmm0, xmm0, xmm1",
            "62 f1 7c 28 58 c1 vaddps ymm0, ymm0, ymm1",
            "62 f1 7c 48 58 c1 vaddps zmm0, zmm0, zmm1",
        ] {
            let (_, _, is_evex) = parse_instruction_line(line).unwrap();
            assert!(is_evex, "expected EVEX encoding: {line}");
        }
    }

    #[test]
    fn groups_evex_instructions_by_vector_width() {
        assert_eq!(evex_width("xmm0, xmm0, xmm1"), EvexWidth::Xmm);
        assert_eq!(evex_width("ymm0, ymm0, ymm1"), EvexWidth::Ymm);
        assert_eq!(evex_width("zmm0, zmm0, zmm1"), EvexWidth::Zmm);
        assert_eq!(evex_width("k1, k2"), EvexWidth::Other);
    }

    #[test]
    fn distinguishes_vex_and_legacy_encodings() {
        assert!(
            !parse_instruction_line("c5 f8 58 c1 vaddps xmm0, xmm0, xmm1")
                .unwrap()
                .2
        );
        assert!(
            !parse_instruction_line("0f 58 c1 addps xmm0, xmm1")
                .unwrap()
                .2
        );
    }
}
