//! Shared data model for `cargo-fma-opt`.
//!
//! These types define the contract between binary IR/liveness analysis,
//! Zen 2 cost modeling, proof verification, rewriting, profiling, and
//! CLI report rendering.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// Floating-point and algebraic rewrite strictness mode.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OptMode {
    /// Preserve exact bit-level architectural semantics (including IEEE 754 rounding).
    #[default]
    Strict,
    /// Permit contracted FP rewrites (e.g. FMA contraction) where rounding may differ.
    Contract,
}

impl OptMode {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Contract => "contract",
        }
    }
}

/// Identifier for an optimization pass.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassId {
    SseToVex,
    CopyElim,
    Zeroing,
    RdataZeroIdiom,
    DeadWrite,
    Addressing,
    RedundantTest,
    MacroFusion,
    MemoryFold,
    SpillElim,
    VhaddRewrite,
    VzeroupperElim,
    FmaContract,
    Schedule,
    Superopt,
}

impl PassId {
    pub const ALL: &'static [Self] = &[
        Self::SseToVex,
        Self::CopyElim,
        Self::Zeroing,
        Self::RdataZeroIdiom,
        Self::DeadWrite,
        Self::Addressing,
        Self::RedundantTest,
        Self::MacroFusion,
        Self::MemoryFold,
        Self::SpillElim,
        Self::VhaddRewrite,
        Self::VzeroupperElim,
        Self::FmaContract,
        Self::Schedule,
        Self::Superopt,
    ];

    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::SseToVex => "sse-to-vex",
            Self::CopyElim => "copy-elim",
            Self::Zeroing => "zeroing",
            Self::RdataZeroIdiom => "rdata-zero-idiom",
            Self::DeadWrite => "dead-write",
            Self::Addressing => "addressing",
            Self::RedundantTest => "redundant-test",
            Self::MacroFusion => "macro-fusion",
            Self::MemoryFold => "memory-fold",
            Self::SpillElim => "spill-elim",
            Self::VhaddRewrite => "vhadd-rewrite",
            Self::VzeroupperElim => "vzeroupper-elim",
            Self::FmaContract => "fma-contract",
            Self::Schedule => "schedule",
            Self::Superopt => "superopt",
        }
    }

    pub fn from_slug(slug: &str) -> Option<Self> {
        match slug.trim().to_ascii_lowercase().as_str() {
            "sse-to-vex" | "sse_to_vex" => Some(Self::SseToVex),
            "copy-elim" | "copy_elim" => Some(Self::CopyElim),
            "zeroing" => Some(Self::Zeroing),
            "rdata-zero-idiom" | "rdata_zero_idiom" => Some(Self::RdataZeroIdiom),
            "dead-write" | "dead_write" => Some(Self::DeadWrite),
            "addressing" => Some(Self::Addressing),
            "redundant-test" | "redundant_test" => Some(Self::RedundantTest),
            "macro-fusion" | "macro_fusion" => Some(Self::MacroFusion),
            "memory-fold" | "memory_fold" => Some(Self::MemoryFold),
            "spill-elim" | "spill_elim" => Some(Self::SpillElim),
            "vhadd-rewrite" | "vhadd_rewrite" => Some(Self::VhaddRewrite),
            "vzeroupper-elim" | "vzeroupper_elim" => Some(Self::VzeroupperElim),
            "fma-contract" | "fma_contract" => Some(Self::FmaContract),
            "schedule" => Some(Self::Schedule),
            "superopt" => Some(Self::Superopt),
            _ => None,
        }
    }

    pub const fn requires_contract(&self) -> bool {
        matches!(self, Self::FmaContract)
    }
}

/// Fail-closed reason why a candidate rewrite was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExclusionReason {
    UpperLanesLive,
    FlagsLive,
    UnknownControlFlow,
    InteriorTarget,
    MemoryAliasUncertainty,
    UnsupportedSemantics,
    AlignmentOrTrap,
    UnwindMetadata,
    RelocationProtected,
    SizeGrowth,
    NoZen2Gain,
    RequiresContractMode,
    InsufficientProof,
}

impl ExclusionReason {
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::UpperLanesLive => "upper-lanes-live",
            Self::FlagsLive => "flags-live",
            Self::UnknownControlFlow => "unknown-control-flow",
            Self::InteriorTarget => "interior-target",
            Self::MemoryAliasUncertainty => "memory-alias-uncertainty",
            Self::UnsupportedSemantics => "unsupported-semantics",
            Self::AlignmentOrTrap => "alignment-or-trap",
            Self::UnwindMetadata => "unwind-metadata",
            Self::RelocationProtected => "relocation-protected",
            Self::SizeGrowth => "size-growth",
            Self::NoZen2Gain => "no-zen2-gain",
            Self::RequiresContractMode => "requires-contract-mode",
            Self::InsufficientProof => "insufficient-proof",
        }
    }
}

/// Outcome of semantic equivalence verification.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VerificationStatus {
    Proven,
    Counterexample,
    Timeout,
    Unsupported,
    Unknown,
    TestedOnly,
}

/// Machine-checkable evidence accompanying a candidate transformation.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct ProofEvidence {
    pub status: VerificationStatus,
    pub rule_id: String,
    pub method: String,
    pub preconditions: Vec<String>,
    pub counterexample: Option<String>,
}

/// Estimated AMD Zen 2 execution cost for an instruction sequence.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Zen2Cost {
    pub instructions: u32,
    pub bytes: u32,
    pub mops: f64,
    pub uops: f64,
    pub critical_path_cycles: f64,
    pub rthroughput: f64,
    pub agu_pressure: f64,
    pub alu_pressure: f64,
    pub fpu_mul_pressure: f64,
    pub fpu_add_pressure: f64,
    pub macro_fused_pairs: u32,
    pub sse_avx_transitions: u32,
    pub microcoded_ops: u32,
}

/// Before/after Zen 2 cost pair for a candidate rewrite.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Zen2CostDelta {
    pub before: Zen2Cost,
    pub after: Zen2Cost,
}

impl Zen2CostDelta {
    /// Returns `true` when `after` strictly improves at least one primary
    /// Zen 2 metric without regressing any of them.
    pub fn is_improvement(&self) -> bool {
        const EPS: f64 = 1e-6;
        let b = &self.before;
        let a = &self.after;
        let strictly_better = a.microcoded_ops < b.microcoded_ops
            || a.sse_avx_transitions < b.sse_avx_transitions
            || a.critical_path_cycles + EPS < b.critical_path_cycles
            || a.rthroughput + EPS < b.rthroughput
            || a.mops + EPS < b.mops
            || a.uops + EPS < b.uops
            || a.macro_fused_pairs > b.macro_fused_pairs
            || a.bytes < b.bytes;
        let no_regression = a.microcoded_ops <= b.microcoded_ops
            && a.sse_avx_transitions <= b.sse_avx_transitions
            && a.critical_path_cycles <= b.critical_path_cycles + EPS
            && a.rthroughput <= b.rthroughput + EPS
            && a.mops <= b.mops + EPS
            && a.uops <= b.uops + EPS
            && a.macro_fused_pairs >= b.macro_fused_pairs
            && a.bytes <= b.bytes;
        strictly_better && no_regression
    }
}

/// Encoded fixed-address replacement bytes for a patch site.
#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct EncodedPatch {
    pub rva: u64,
    pub orig_bytes: Vec<u8>,
    pub new_bytes: Vec<u8>,
    pub orig_asm: String,
    pub new_asm: String,
}

/// A single candidate transformation discovered by an optimization pass.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub id: u64,
    pub function_rva: u64,
    pub start_rva: u64,
    pub end_rva: u64,
    pub pass: PassId,
    pub rule_id: String,
    pub description: String,
    pub orig_bytes: Vec<u8>,
    pub new_bytes: Vec<u8>,
    pub orig_asm: String,
    pub new_asm: String,
    pub bytes_saved: i32,
    pub cost_delta: Option<Zen2CostDelta>,
    pub proof: Option<ProofEvidence>,
    pub excluded: Option<ExclusionReason>,
}

/// Serializable patch plan consumed by the fail-closed binary rewriter.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TransformPlan {
    pub schema_version: u32,
    pub binary_path: String,
    pub binary_sha256: String,
    pub cpu: String,
    pub mode: OptMode,
    pub patches: Vec<Candidate>,
    pub rejected_summary: BTreeMap<String, u64>,
}

/// Per-function optimizer findings and statistics.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct FunctionOptReport {
    pub function_rva: u64,
    pub name: Option<String>,
    pub instructions: u64,
    pub legacy_simd: u64,
    pub vex_simd: u64,
    pub evex_simd: u64,
    pub spills: u64,
    pub vhadd: u64,
    pub vzeroupper: u64,
    pub candidates: Vec<Candidate>,
    pub exclusions: BTreeMap<String, u64>,
    pub profile_samples: u64,
}

/// Top-level optimizer analysis report.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct OptimizeReport {
    pub schema_version: u32,
    pub binary_path: String,
    pub format: String,
    pub cpu: String,
    pub mode: OptMode,
    pub elapsed_ms: f64,
    pub total_instructions: u64,
    pub total_functions: u64,
    pub total_blocks: u64,
    pub legacy_simd: u64,
    pub vex_simd: u64,
    pub evex_simd: u64,
    pub total_spills: u64,
    pub total_vhadd: u64,
    pub total_vzeroupper: u64,
    pub rdata_zero_loads: u64,
    pub candidates_by_pass: BTreeMap<String, u64>,
    pub exclusions: BTreeMap<String, u64>,
    pub functions_with_candidates: usize,
    pub functions: Vec<FunctionOptReport>,
    pub notes: Vec<String>,
}

/// Normalized hardware profile sample bucket for an RVA region.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileRegion {
    pub rva: u64,
    pub samples: u64,
    pub cpu_share: f64,
    pub frontend_stall_share: Option<f64>,
    pub agu_stall_share: Option<f64>,
    pub branch_miss_share: Option<f64>,
    pub bottleneck_hint: Option<String>,
}

/// Normalized profile dataset guiding hot-function prioritization.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ProfileData {
    pub schema_version: u32,
    pub cpu: Option<String>,
    pub module_name: Option<String>,
    pub module_sha256: Option<String>,
    pub regions: Vec<ProfileRegion>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_mode_defaults_to_strict() {
        assert_eq!(OptMode::default(), OptMode::Strict);
        assert_eq!(OptMode::Strict.as_str(), "strict");
        assert_eq!(OptMode::Contract.as_str(), "contract");
    }

    #[test]
    fn pass_id_round_trips_slugs_and_contract_flag() {
        assert_eq!(PassId::ALL.len(), 15);
        for &pass in PassId::ALL {
            assert_eq!(PassId::from_slug(pass.as_str()), Some(pass));
            let snake = pass.as_str().replace('-', "_");
            assert_eq!(PassId::from_slug(&snake), Some(pass));
            assert_eq!(pass.requires_contract(), pass == PassId::FmaContract);
        }
        assert_eq!(PassId::from_slug("unknown-pass"), None);
    }

    #[test]
    fn cost_delta_improvement_checks_non_regression() {
        let base = Zen2Cost {
            instructions: 2,
            bytes: 8,
            mops: 2.0,
            uops: 2.0,
            critical_path_cycles: 4.0,
            rthroughput: 1.0,
            agu_pressure: 0.0,
            alu_pressure: 1.0,
            fpu_mul_pressure: 0.0,
            fpu_add_pressure: 0.0,
            macro_fused_pairs: 0,
            sse_avx_transitions: 0,
            microcoded_ops: 0,
        };
        let mut better = base.clone();
        better.bytes = 5;
        better.mops = 1.0;
        better.uops = 1.0;
        assert!(
            Zen2CostDelta {
                before: base.clone(),
                after: better.clone(),
            }
            .is_improvement()
        );
        assert!(
            !Zen2CostDelta {
                before: base.clone(),
                after: base.clone(),
            }
            .is_improvement()
        );
        let mut mixed = better;
        mixed.critical_path_cycles = 5.0;
        assert!(
            !Zen2CostDelta {
                before: base,
                after: mixed,
            }
            .is_improvement()
        );
    }

    #[test]
    fn serde_round_trip_plan_and_profile() {
        let plan = TransformPlan {
            schema_version: 1,
            binary_path: "sample.exe".into(),
            binary_sha256: "abc".into(),
            cpu: "znver2".into(),
            mode: OptMode::Strict,
            patches: vec![Candidate {
                id: 1,
                function_rva: 0x1000,
                start_rva: 0x1010,
                end_rva: 0x1015,
                pass: PassId::Zeroing,
                rule_id: "mov-zero-to-xor32".into(),
                description: "Replace mov eax, 0 with xor eax, eax".into(),
                orig_bytes: vec![0xb8, 0, 0, 0, 0],
                new_bytes: vec![0x31, 0xc0],
                orig_asm: "mov eax, 0".into(),
                new_asm: "xor eax, eax".into(),
                bytes_saved: 3,
                cost_delta: None,
                proof: Some(ProofEvidence {
                    status: VerificationStatus::Proven,
                    rule_id: "mov-zero-to-xor32".into(),
                    method: "symbolic-bv".into(),
                    preconditions: vec!["flags-dead".into()],
                    counterexample: None,
                }),
                excluded: None,
            }],
            rejected_summary: BTreeMap::from([(
                ExclusionReason::FlagsLive.as_str().to_string(),
                2,
            )]),
        };
        let json = serde_json::to_string(&plan).expect("serialize plan");
        let back: TransformPlan = serde_json::from_str(&json).expect("deserialize plan");
        assert_eq!(back, plan);

        let profile = ProfileData {
            schema_version: 1,
            cpu: Some("znver2".into()),
            module_name: Some("sample.exe".into()),
            module_sha256: None,
            regions: vec![ProfileRegion {
                rva: 0x1000,
                samples: 42,
                cpu_share: 0.25,
                frontend_stall_share: Some(0.1),
                agu_stall_share: None,
                branch_miss_share: Some(0.02),
                bottleneck_hint: Some("frontend".into()),
            }],
        };
        let json = serde_json::to_string(&profile).expect("serialize profile");
        let back: ProfileData = serde_json::from_str(&json).expect("deserialize profile");
        assert_eq!(back, profile);
    }
}
