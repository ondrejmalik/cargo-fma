//! Profile ingestion supporting both normalized `ProfileData` and native `zen2top.exe` JSON.

use std::path::Path;

use serde::Deserialize;

use crate::optimize::model::{ProfileData, ProfileRegion};

#[derive(Debug, Deserialize)]
struct Zen2TopReport {
    meta: Option<Zen2TopMeta>,
    target: Option<Zen2TopTarget>,
    summary: Option<Zen2TopSummary>,
    profiler: Option<Zen2TopProfiler>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopMeta {
    schema_version: Option<u32>,
    profiler_status: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopTarget {
    name: Option<String>,
    base_va: Option<u64>,
    sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopSummary {
    pipeline_stalls: Option<Zen2TopPipelineStalls>,
    backend_queues6: Option<Zen2TopBackendQueues>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopPipelineStalls {
    frontend_pct: Option<f64>,
    backend_lower_pct: Option<f64>,
    backend_upper_pct: Option<f64>,
    backend_af_pct: Option<f64>,
    speculation_ops_pct: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopBackendQueues {
    int_misc_pct: Option<f64>,
    alu_pct: Option<f64>,
    load_queue_pct: Option<f64>,
    store_queue_pct: Option<f64>,
    fp_sched_pct: Option<f64>,
    prf_pct: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopProfiler {
    on_cpu_top: Option<Vec<Zen2TopSample>>,
}

#[derive(Debug, Deserialize)]
struct Zen2TopSample {
    module: Option<String>,
    name: String,
    #[serde(default)]
    self_pct: f64,
    #[serde(default)]
    samples: u64,
    rva: Option<u64>,
    va: Option<u64>,
}

/// Load a profile JSON file (normalized `ProfileData` OR native `zen2top.exe` report),
/// validating module name/hash against the target binary when present.
pub fn load_profile(
    path: &Path,
    expected_module: Option<&str>,
    expected_sha256: Option<&str>,
    image_base: u64,
) -> Result<ProfileData, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read profile {}: {e}", path.display()))?;
    parse_profile_json(&text, expected_module, expected_sha256, image_base)
}

/// Parse profile JSON from either normalized `ProfileData` schema or `zen2top.exe --json-report`.
pub fn parse_profile_json(
    json: &str,
    expected_module: Option<&str>,
    expected_sha256: Option<&str>,
    image_base: u64,
) -> Result<ProfileData, String> {
    let value: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("invalid profile JSON: {e}"))?;

    let mut profile = if value.get("regions").is_some() {
        serde_json::from_value::<ProfileData>(value)
            .map_err(|e| format!("invalid normalized ProfileData JSON: {e}"))?
    } else if value.get("profiler").is_some() || value.get("meta").is_some() {
        let report: Zen2TopReport = serde_json::from_value(value)
            .map_err(|e| format!("invalid zen2top JSON report: {e}"))?;
        convert_zen2top(report, expected_module, image_base)?
    } else {
        return Err(
            "unrecognized profile JSON schema (expected `regions` or zen2top `profiler`/`meta`)"
                .into(),
        );
    };

    validate_module_identity(&profile, expected_module, expected_sha256)?;

    // Normalize any runtime VAs >= image_base down to RVAs when image_base is known.
    if image_base != 0 {
        for region in &mut profile.regions {
            if region.rva >= image_base {
                region.rva -= image_base;
            }
        }
    }

    Ok(profile)
}

fn convert_zen2top(
    report: Zen2TopReport,
    expected_module: Option<&str>,
    image_base: u64,
) -> Result<ProfileData, String> {
    let schema_version = report
        .meta
        .as_ref()
        .and_then(|m| m.schema_version)
        .unwrap_or(1);
    if let Some(status) = report
        .meta
        .as_ref()
        .and_then(|m| m.profiler_status.as_deref())
        && status == "capture_aborted"
    {
        return Err("zen2top profiler capture was aborted (no valid samples)".into());
    }

    let module_name = report.target.as_ref().and_then(|t| t.name.clone());
    let module_sha256 = report.target.as_ref().and_then(|t| t.sha256.clone());
    let base_va = report
        .target
        .as_ref()
        .and_then(|t| t.base_va)
        .unwrap_or(image_base);

    let filter_mod = expected_module
        .or(module_name.as_deref())
        .map(file_basename);

    let (frontend_share, agu_share, branch_share, hint) =
        classify_zen2top_bottleneck(report.summary.as_ref());

    let mut regions = Vec::new();
    if let Some(samples) = report.profiler.and_then(|p| p.on_cpu_top) {
        for entry in samples {
            if let Some(target_mod) = filter_mod
                && let Some(entry_mod) = entry.module.as_deref()
                && !file_basename(entry_mod).eq_ignore_ascii_case(target_mod)
            {
                continue;
            }
            let Some(rva) = resolve_entry_rva(&entry, base_va) else {
                continue;
            };
            regions.push(ProfileRegion {
                rva,
                samples: entry.samples,
                cpu_share: (entry.self_pct / 100.0).clamp(0.0, 1.0),
                frontend_stall_share: frontend_share,
                agu_stall_share: agu_share,
                branch_miss_share: branch_share,
                bottleneck_hint: hint.clone(),
            });
        }
    }

    Ok(ProfileData {
        schema_version,
        cpu: Some("znver2".into()),
        module_name,
        module_sha256,
        regions,
    })
}

fn resolve_entry_rva(entry: &Zen2TopSample, base_va: u64) -> Option<u64> {
    if let Some(rva) = entry.rva {
        return Some(rva);
    }
    if let Some(va) = entry.va {
        return Some(if base_va != 0 && va >= base_va {
            va - base_va
        } else {
            va
        });
    }
    // Native zen2top Raw tier encodes symbol name as "<module>!0x<HEX_RVA>".
    let hex_part = entry
        .name
        .split_once("!0x")
        .or_else(|| entry.name.split_once("!0X"))
        .map(|(_, h)| h)?;
    let addr = u64::from_str_radix(hex_part.trim(), 16).ok()?;
    Some(if base_va != 0 && addr >= base_va {
        addr - base_va
    } else {
        addr
    })
}

/// Classify dominant bottleneck hint (`frontend`, `agu`, `dependency`, `fp`, `memory`).
pub fn classify_bottleneck_shares(
    frontend_pct: Option<f64>,
    agu_pct: Option<f64>,
    dependency_pct: Option<f64>,
    fp_pct: Option<f64>,
    memory_pct: Option<f64>,
) -> Option<String> {
    let candidates = [
        ("frontend", frontend_pct.unwrap_or(0.0)),
        ("agu", agu_pct.unwrap_or(0.0)),
        ("dependency", dependency_pct.unwrap_or(0.0)),
        ("fp", fp_pct.unwrap_or(0.0)),
        ("memory", memory_pct.unwrap_or(0.0)),
    ];
    candidates
        .into_iter()
        .filter(|(_, pct)| *pct > 0.0)
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(label, _)| label.to_owned())
}

fn classify_zen2top_bottleneck(
    summary: Option<&Zen2TopSummary>,
) -> (Option<f64>, Option<f64>, Option<f64>, Option<String>) {
    let Some(s) = summary else {
        return (None, None, None, None);
    };
    let ps = s.pipeline_stalls.as_ref();
    let bq = s.backend_queues6.as_ref();

    let frontend_pct = ps.and_then(|p| p.frontend_pct);
    let branch_pct = ps.and_then(|p| p.speculation_ops_pct);
    let agu_pct = bq
        .map(|q| q.load_queue_pct.unwrap_or(0.0) + q.store_queue_pct.unwrap_or(0.0))
        .filter(|v| *v > 0.0)
        .or_else(|| ps.and_then(|p| p.backend_upper_pct));
    let memory_pct = ps.and_then(|p| p.backend_af_pct);
    let fp_pct = bq.and_then(|q| q.fp_sched_pct);
    let dep_pct = bq
        .map(|q| {
            q.prf_pct.unwrap_or(0.0) + q.alu_pct.unwrap_or(0.0) + q.int_misc_pct.unwrap_or(0.0)
        })
        .filter(|v| *v > 0.0)
        .or_else(|| ps.and_then(|p| p.backend_lower_pct));

    let hint = classify_bottleneck_shares(frontend_pct, agu_pct, dep_pct, fp_pct, memory_pct);
    (
        frontend_pct.map(|v| (v / 100.0).clamp(0.0, 1.0)),
        agu_pct.map(|v| (v / 100.0).clamp(0.0, 1.0)),
        branch_pct.map(|v| (v / 100.0).clamp(0.0, 1.0)),
        hint,
    )
}

fn validate_module_identity(
    profile: &ProfileData,
    expected_module: Option<&str>,
    expected_sha256: Option<&str>,
) -> Result<(), String> {
    if let (Some(exp), Some(got)) = (expected_module, profile.module_name.as_deref()) {
        let exp_base = file_basename(exp);
        let got_base = file_basename(got);
        if !exp_base.eq_ignore_ascii_case(got_base) {
            return Err(format!(
                "profile module mismatch: profile is for '{got_base}', target binary is '{exp_base}'"
            ));
        }
    }
    if let (Some(exp_hash), Some(got_hash)) = (expected_sha256, profile.module_sha256.as_deref())
        && !got_hash.is_empty()
        && !exp_hash.eq_ignore_ascii_case(got_hash)
    {
        return Err(format!(
            "profile SHA-256 mismatch: profile has {got_hash}, target binary is {exp_hash}"
        ));
    }
    Ok(())
}

fn file_basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_zen2top_schema_and_filters_module() {
        let json = r#"{
            "meta": { "schema_version": 1, "profiler_status": "measured" },
            "target": { "name": "probe2.exe", "pid": 4242, "exited_early": false },
            "summary": {
                "pipeline_stalls": {
                    "frontend_pct": 12.5,
                    "backend_lower_pct": 18.0,
                    "backend_upper_pct": 10.0,
                    "backend_af_pct": 31.0,
                    "speculation_ops_pct": 4.2
                },
                "backend_queues6": {
                    "load_queue_pct": 22.0,
                    "store_queue_pct": 5.0,
                    "fp_sched_pct": 8.0,
                    "prf_pct": 6.0,
                    "alu_pct": 4.0,
                    "int_misc_pct": 2.0
                }
            },
            "profiler": {
                "on_cpu_top": [
                    { "module": "probe2.exe", "name": "probe2.exe!0x1044", "tier": "Raw", "self_pct": 19.78, "samples": 384 },
                    { "module": "ntoskrnl.exe", "name": "ntoskrnl.exe!0x9000", "tier": "Raw", "self_pct": 12.0, "samples": 200 }
                ]
            }
        }"#;

        let profile = parse_profile_json(json, Some("C:\\tmp\\probe2.exe"), None, 0x1_4000_0000)
            .expect("should parse zen2top schema");
        assert_eq!(profile.module_name.as_deref(), Some("probe2.exe"));
        assert_eq!(profile.regions.len(), 1);
        let r = &profile.regions[0];
        assert_eq!(r.rva, 0x1044);
        assert_eq!(r.samples, 384);
        assert!((r.cpu_share - 0.1978).abs() < 1e-4);
        assert_eq!(r.bottleneck_hint.as_deref(), Some("memory"));
    }

    #[test]
    fn rejects_aborted_capture_and_module_mismatch() {
        let aborted = r#"{
            "meta": { "schema_version": 1, "profiler_status": "capture_aborted" },
            "target": { "name": "probe2.exe" }
        }"#;
        assert!(parse_profile_json(aborted, None, None, 0).is_err());

        let valid = r#"{
            "schema_version": 1,
            "module_name": "other.exe",
            "regions": [{ "rva": 4160, "samples": 100, "cpu_share": 0.5 }]
        }"#;
        assert!(parse_profile_json(valid, Some("probe2.exe"), None, 0).is_err());
    }

    #[test]
    fn normalizes_va_to_rva_and_checks_hash() {
        let json = r#"{
            "schema_version": 1,
            "module_name": "app.exe",
            "module_sha256": "abcd",
            "regions": [{ "rva": 5368713284, "samples": 50, "cpu_share": 0.25 }]
        }"#;
        let profile =
            parse_profile_json(json, Some("app.exe"), Some("ABCD"), 0x1_4000_0000).unwrap();
        assert_eq!(profile.regions[0].rva, 0x1044);
        assert!(parse_profile_json(json, Some("app.exe"), Some("9999"), 0x1_4000_0000).is_err());
    }
}
