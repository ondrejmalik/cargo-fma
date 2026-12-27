//! Cross-image static matching and candidate-minus-baseline deltas.
//! Addresses identify rows within an image, never matches across images.
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::path::PathBuf;

use regex::Regex;
use serde::{Deserialize, Serialize};

use super::{
    AnalysisStats, AuditReport, BinaryFormat, CallAbi, FilterSpec, FunctionReport, IsaGen,
    MatchFingerprint, McaMetrics, OpClass, SortKey, SymbolOrigin,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum MatchTier {
    #[serde(rename = "T1:name")]
    Name,
    #[serde(rename = "T2:anchor")]
    Anchor,
    #[serde(rename = "T3:cfg+const")]
    CfgConst,
}

impl MatchTier {
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Name => "[T1:name]",
            Self::Anchor => "[T2:anchor]",
            Self::CfgConst => "[T3:cfg+const]",
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct FunctionIdentity {
    pub start_va: u64,
    pub end_va: u64,
    pub raw_name: String,
    pub full_name: String,
    pub short_name: String,
    pub symbol_origin: SymbolOrigin,
}

impl From<&FunctionReport> for FunctionIdentity {
    fn from(f: &FunctionReport) -> Self {
        Self {
            start_va: f.start_va,
            end_va: f.end_va,
            raw_name: f.raw_name.clone(),
            full_name: f.full_name.clone(),
            short_name: f.short_name.clone(),
            symbol_origin: f.symbol_origin,
        }
    }
}

impl FunctionIdentity {
    fn matches_symbol(&self, regex: &Regex) -> bool {
        let matches_name = |name: &str| {
            regex.is_match(name)
                || (self.symbol_origin == SymbolOrigin::DbgHelp
                    && name.strip_prefix('~').is_some_and(|n| regex.is_match(n)))
        };
        matches_name(&self.full_name)
            || matches_name(&self.short_name)
            || regex.is_match(&self.raw_name)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct CountDelta {
    pub baseline: u64,
    pub candidate: u64,
    /// Full signed difference, without wrapping at the u64 boundary.
    pub delta: i128,
}

impl CountDelta {
    fn new(baseline: u64, candidate: u64) -> Self {
        Self {
            baseline,
            candidate,
            delta: i128::from(candidate) - i128::from(baseline),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FloatDelta {
    pub baseline: f64,
    pub candidate: f64,
    pub delta: f64,
}

impl FloatDelta {
    fn between(baseline: f64, candidate: f64) -> Option<Self> {
        let delta = candidate - baseline;
        (baseline.is_finite() && candidate.is_finite() && delta.is_finite()).then_some(Self {
            baseline,
            candidate,
            delta,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BinaryIdentity {
    pub binary: PathBuf,
    pub format: BinaryFormat,
    pub abi: CallAbi,
    pub image_base: u64,
    pub image_size: u64,
    pub decode_ms: f64,
}

impl From<&AuditReport> for BinaryIdentity {
    fn from(r: &AuditReport) -> Self {
        Self {
            binary: r.binary.clone(),
            format: r.format,
            abi: r.abi,
            image_base: r.image_base,
            image_size: r.image_size,
            decode_ms: r.decode_ms,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BinaryDelta {
    pub insns: CountDelta,
    pub text_bytes: CountDelta,
    /// Undefined for an empty baseline rather than inventing a denominator.
    pub text_percent: Option<f64>,
    pub isa: BTreeMap<IsaGen, CountDelta>,
    /// Three-operand FMA instructions (not the aggregate FMA4/4FMAPS count).
    pub fma: CountDelta,
    pub unfused: CountDelta,
    pub spills: Option<CountDelta>,
    pub hazards: CountDelta,
    pub packed_fp: CountDelta,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FunctionDelta {
    pub baseline: FunctionIdentity,
    pub candidate: FunctionIdentity,
    pub tier: MatchTier,
    pub insns: CountDelta,
    pub fma: CountDelta,
    pub unfused: CountDelta,
    pub spills: Option<CountDelta>,
    #[serde(default)]
    pub direct_spills: Option<CountDelta>,
    #[serde(default)]
    pub folded_spills: Option<CountDelta>,
    /// Always measured for new reports; absent in historical JSON.
    #[serde(default)]
    pub gpr_vec_cross: Option<CountDelta>,
    pub packed_fp: CountDelta,
    /// Peak live vector registers in a loop, as shown by the prototype.
    pub loop_peak_vec: Option<CountDelta>,
    /// IPC is comparable only for the same CPU and dispatch-width setting.
    pub ipc: Option<FloatDelta>,
    #[serde(default)]
    pub total_uops: Option<CountDelta>,
    #[serde(default)]
    pub block_rthroughput: Option<FloatDelta>,
    /// Per-side modeled region and metrics, even if a delta is unavailable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_mca: Option<McaMetrics>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_mca: Option<McaMetrics>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DiffReport {
    pub baseline: BinaryIdentity,
    pub candidate: BinaryIdentity,
    pub summary: BinaryDelta,
    /// Regex applied to the function rows, not the binary-wide summary.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol_filter: Option<String>,
    pub pairs: Vec<FunctionDelta>,
    pub unmatched_baseline: Vec<FunctionIdentity>,
    pub unmatched_candidate: Vec<FunctionIdentity>,
}

fn packed_fp(s: &AnalysisStats) -> u64 {
    s.simd
        .sum(&FilterSpec::default().packed().with_op(OpClass::FpArith))
}

fn spills(f: &FunctionReport) -> Option<u64> {
    f.pressure
        .as_ref()
        .map(|p| p.direct_spills + p.folded_spills)
}

fn all_spills(r: &AuditReport) -> Option<u64> {
    r.functions.iter().try_fold(0u64, |sum, f| {
        // A span with no counted instructions cannot contribute a spill.
        sum.checked_add(if f.stats.total_instructions() == 0 {
            0
        } else {
            spills(f)?
        })
    })
}

fn optional_delta(a: Option<u64>, b: Option<u64>) -> Option<CountDelta> {
    Some(CountDelta::new(a?, b?))
}

impl BinaryDelta {
    fn between(a: &AuditReport, b: &AuditReport) -> Self {
        let text_bytes = CountDelta::new(a.text_bytes, b.text_bytes);
        Self {
            insns: CountDelta::new(a.stats.total_instructions(), b.stats.total_instructions()),
            text_bytes,
            text_percent: match a.text_bytes {
                0 => None,
                bytes => Some(text_bytes.delta as f64 * 100.0 / bytes as f64),
            },
            isa: IsaGen::ALL
                .into_iter()
                .map(|g| {
                    (
                        g,
                        CountDelta::new(a.stats.isa.count(g), b.stats.isa.count(g)),
                    )
                })
                .collect(),
            fma: CountDelta::new(a.stats.fma.fma3_total(), b.stats.fma.fma3_total()),
            unfused: CountDelta::new(
                a.stats.unfused.windowed_total(),
                b.stats.unfused.windowed_total(),
            ),
            spills: optional_delta(all_spills(a), all_spills(b)),
            hazards: CountDelta::new(
                a.stats.hazards.sse_avx_hazards,
                b.stats.hazards.sse_avx_hazards,
            ),
            packed_fp: CountDelta::new(packed_fp(&a.stats), packed_fp(&b.stats)),
        }
    }
}

impl FunctionDelta {
    fn between(a: &FunctionReport, b: &FunctionReport, tier: MatchTier) -> Self {
        let mca = a
            .mca
            .as_ref()
            .zip(b.mca.as_ref())
            .filter(|(a, b)| a.mcpu == b.mcpu && a.dispatch_width == b.dispatch_width);
        Self {
            baseline: a.into(),
            candidate: b.into(),
            tier,
            insns: CountDelta::new(a.stats.total_instructions(), b.stats.total_instructions()),
            fma: CountDelta::new(a.stats.fma.total(), b.stats.fma.total()),
            unfused: CountDelta::new(
                a.stats.unfused.windowed_total(),
                b.stats.unfused.windowed_total(),
            ),
            spills: optional_delta(spills(a), spills(b)),
            direct_spills: optional_delta(
                a.pressure.as_ref().map(|p| p.direct_spills),
                b.pressure.as_ref().map(|p| p.direct_spills),
            ),
            folded_spills: optional_delta(
                a.pressure.as_ref().map(|p| p.folded_spills),
                b.pressure.as_ref().map(|p| p.folded_spills),
            ),
            gpr_vec_cross: Some(CountDelta::new(
                a.stats.hazards.gpr_vec_cross,
                b.stats.hazards.gpr_vec_cross,
            )),
            packed_fp: CountDelta::new(packed_fp(&a.stats), packed_fp(&b.stats)),
            loop_peak_vec: optional_delta(
                a.pressure.as_ref().map(|p| u64::from(p.loop_peak_vec)),
                b.pressure.as_ref().map(|p| u64::from(p.loop_peak_vec)),
            ),
            ipc: mca.and_then(|(a, b)| FloatDelta::between(a.ipc, b.ipc)),
            total_uops: mca.map(|(a, b)| CountDelta::new(a.total_uops, b.total_uops)),
            block_rthroughput: mca
                .and_then(|(a, b)| FloatDelta::between(a.block_rthroughput, b.block_rthroughput)),
            baseline_mca: a.mca.clone(),
            candidate_mca: b.mca.clone(),
        }
    }
}

fn authoritative(f: &FunctionReport) -> bool {
    matches!(f.symbol_origin, SymbolOrigin::Native | SymbolOrigin::Pdb) && !f.short_name.is_empty()
}

fn insn_count(f: &FunctionReport) -> u64 {
    f.fingerprint
        .as_ref()
        .map_or_else(|| f.stats.total_instructions(), |fp| fp.insn_count)
}

/// Within a symbol group choose the nearest instruction count without
/// constructing a Cartesian product of overloaded/monomorphized names.
fn nearest(group: &BTreeSet<(u64, usize)>, count: u64) -> Option<(u64, usize)> {
    let above = group.range((count, 0)..).next().copied();
    let below = group
        .range(..(count, 0))
        .next_back()
        .and_then(|&(n, _)| group.range((n, 0)..).next().copied());
    above
        .into_iter()
        .chain(below)
        .min_by_key(|&(n, i)| (n.abs_diff(count), i))
}

struct Matches {
    baseline: Vec<bool>,
    candidate: Vec<bool>,
    pairs: Vec<(usize, usize, MatchTier)>,
}

impl Matches {
    fn new(a: usize, b: usize) -> Self {
        Self {
            baseline: vec![false; a],
            candidate: vec![false; b],
            pairs: Vec::new(),
        }
    }

    fn add(&mut self, a: usize, b: usize, tier: MatchTier) {
        debug_assert!(!self.baseline[a] && !self.candidate[b]);
        self.baseline[a] = true;
        self.candidate[b] = true;
        self.pairs.push((a, b, tier));
    }

    fn name_pass<'a, K: Ord>(
        &mut self,
        a: &'a [FunctionReport],
        b: &'a [FunctionReport],
        key: impl Fn(&'a FunctionReport) -> K,
    ) {
        let mut groups = BTreeMap::<K, BTreeSet<(u64, usize)>>::new();
        for (i, f) in b.iter().enumerate() {
            if !self.candidate[i] && authoritative(f) {
                groups.entry(key(f)).or_default().insert((insn_count(f), i));
            }
        }
        for (i, f) in a.iter().enumerate() {
            if self.baseline[i] || !authoritative(f) {
                continue;
            }
            if let Some(group) = groups.get_mut(&key(f))
                && let Some(chosen) = nearest(group, insn_count(f))
            {
                group.remove(&chosen);
                self.add(i, chosen.1, MatchTier::Name);
            }
        }
    }

    /// Global highest-score greedy matching. Keep only the best currently
    /// available edge per baseline in the heap; if another row claims its
    /// candidate, recompute that row. This avoids quadratic edge storage.
    fn scored_pass(
        &mut self,
        tier: MatchTier,
        candidates: impl Fn(usize, &mut Vec<usize>),
        score: impl Fn(usize, usize) -> Option<f64>,
    ) {
        let mut scratch = Vec::new();
        let mut heap = BinaryHeap::new();
        let best = |a: usize, used: &[bool], scratch: &mut Vec<usize>| {
            scratch.clear();
            candidates(a, scratch);
            scratch.sort_unstable();
            scratch.dedup();
            scratch
                .iter()
                .copied()
                .filter(|&b| !used[b])
                .filter_map(|b| {
                    Some(Edge {
                        score: score(a, b)?,
                        a,
                        b,
                    })
                })
                .max()
        };
        for a in 0..self.baseline.len() {
            if !self.baseline[a]
                && let Some(edge) = best(a, &self.candidate, &mut scratch)
            {
                heap.push(edge);
            }
        }
        while let Some(edge) = heap.pop() {
            if self.candidate[edge.b] {
                if let Some(next) = best(edge.a, &self.candidate, &mut scratch) {
                    heap.push(next);
                }
            } else {
                self.add(edge.a, edge.b, tier);
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Edge {
    score: f64,
    a: usize,
    b: usize,
}

impl Ord for Edge {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.a.cmp(&self.a))
            .then_with(|| other.b.cmp(&self.b))
    }
}

impl PartialOrd for Edge {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Edge {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Edge {}

/// Empty evidence contributes zero, not an artificial perfect match.
fn jaccard<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> f64 {
    let shared = a.intersection(b).count();
    let union = a.len() + b.len() - shared;
    if union == 0 {
        0.0
    } else {
        shared as f64 / union as f64
    }
}

fn shape_ratio(a: u64, b: u64) -> f64 {
    if a == b {
        1.0
    } else {
        a.min(b) as f64 / a.max(b) as f64
    }
}

fn anchor_score(a: &FunctionReport, b: &FunctionReport) -> Option<f64> {
    let (x, y) = (a.fingerprint.as_ref()?, b.fingerprint.as_ref()?);
    if x.bb_count == 0 || y.bb_count == 0 || shape_ratio(x.bb_count, y.bb_count) < 0.5 {
        return None;
    }
    let inferred_eq = a.symbol_origin == SymbolOrigin::DbgHelp
        && b.symbol_origin == SymbolOrigin::DbgHelp
        && !a.full_name.is_empty()
        && a.full_name == b.full_name;
    let score = 0.5 * jaccard(&x.rdata_string_hashes, &y.rdata_string_hashes)
        + 0.3 * jaccard(&x.iat_calls, &y.iat_calls)
        + 0.2 * f64::from(inferred_eq);
    (score >= 0.5).then_some(score)
}

fn math_kernel(f: &MatchFingerprint) -> bool {
    f.bb_count != 0
        && !f.fp_const_hashes.is_empty()
        && f.rdata_string_hashes.is_empty()
        && f.iat_calls.is_empty()
}

fn cfg_score(a: &FunctionReport, b: &FunctionReport) -> Option<f64> {
    let (x, y) = (a.fingerprint.as_ref()?, b.fingerprint.as_ref()?);
    if !math_kernel(x) || !math_kernel(y) {
        return None;
    }
    let constants = jaccard(&x.fp_const_hashes, &y.fp_const_hashes);
    if constants == 0.0 {
        return None;
    }
    // Equal weight for constant evidence and CFG shape; equal weight for
    // each shape component. Instruction count is deliberately not a shape
    // component: FMA contraction changes it without changing the CFG.
    let shape = (shape_ratio(x.bb_count, y.bb_count)
        + shape_ratio(x.loop_count, y.loop_count)
        + shape_ratio(x.call_count, y.call_count))
        / 3.0;
    let score = (constants + shape) / 2.0;
    (score >= 0.7).then_some(score)
}

impl DiffReport {
    pub fn compare(a: &AuditReport, b: &AuditReport) -> Self {
        let (af, bf) = (&a.functions, &b.functions);
        let mut matches = Matches::new(af.len(), bf.len());
        // Reserve exact full names before resolving the remaining short-name
        // collisions by nearest instruction count.
        matches.name_pass(af, bf, |f| (f.short_name.as_str(), f.full_name.as_str()));
        matches.name_pass(af, bf, |f| f.short_name.as_str());

        let mut strings = BTreeMap::<u64, Vec<usize>>::new();
        let mut imports = BTreeMap::<&str, Vec<usize>>::new();
        for (i, f) in bf.iter().enumerate() {
            if !matches.candidate[i]
                && let Some(fp) = &f.fingerprint
            {
                for &hash in &fp.rdata_string_hashes {
                    strings.entry(hash).or_default().push(i);
                }
                for name in &fp.iat_calls {
                    imports.entry(name.as_str()).or_default().push(i);
                }
            }
        }
        matches.scored_pass(
            MatchTier::Anchor,
            |i, out| {
                if let Some(fp) = &af[i].fingerprint {
                    for hash in &fp.rdata_string_hashes {
                        if let Some(rows) = strings.get(hash) {
                            out.extend(rows);
                        }
                    }
                    for name in &fp.iat_calls {
                        if let Some(rows) = imports.get(name.as_str()) {
                            out.extend(rows);
                        }
                    }
                }
            },
            |i, j| anchor_score(&af[i], &bf[j]),
        );
        let mut constants = BTreeMap::<u64, Vec<usize>>::new();
        for (i, f) in bf.iter().enumerate() {
            if !matches.candidate[i]
                && let Some(fp) = &f.fingerprint
                && math_kernel(fp)
            {
                for &hash in &fp.fp_const_hashes {
                    constants.entry(hash).or_default().push(i);
                }
            }
        }
        matches.scored_pass(
            MatchTier::CfgConst,
            |i, out| {
                if let Some(fp) = &af[i].fingerprint
                    && math_kernel(fp)
                {
                    for hash in &fp.fp_const_hashes {
                        if let Some(rows) = constants.get(hash) {
                            out.extend(rows);
                        }
                    }
                }
            },
            |i, j| cfg_score(&af[i], &bf[j]),
        );
        let mut report = Self {
            baseline: a.into(),
            candidate: b.into(),
            summary: BinaryDelta::between(a, b),
            symbol_filter: None,
            pairs: matches
                .pairs
                .into_iter()
                .map(|(i, j, tier)| FunctionDelta::between(&af[i], &bf[j], tier))
                .collect(),
            unmatched_baseline: af
                .iter()
                .zip(matches.baseline)
                .filter(|(_, used)| !used)
                .map(|(f, _)| f.into())
                .collect(),
            unmatched_candidate: bf
                .iter()
                .zip(matches.candidate)
                .filter(|(_, used)| !used)
                .map(|(f, _)| f.into())
                .collect(),
        };
        report.sort_by_key(|p| Some(p.fma.delta.unsigned_abs()));
        report
    }

    /// Restrict function rows after global matching, preserving the original
    /// pair even when only one side's name matches. Binary totals are unchanged.
    /// Apply to a fresh comparison; rows removed by a filter cannot be restored.
    pub fn filter_symbols(&mut self, pattern: Option<&str>) -> Result<(), String> {
        let Some(pattern) = pattern else {
            return Ok(());
        };
        let regex = Regex::new(pattern).map_err(|e| format!("invalid --sym regex: {e}"))?;
        self.pairs
            .retain(|p| p.baseline.matches_symbol(&regex) || p.candidate.matches_symbol(&regex));
        self.unmatched_baseline.retain(|f| f.matches_symbol(&regex));
        self.unmatched_candidate
            .retain(|f| f.matches_symbol(&regex));
        self.symbol_filter = Some(pattern.to_owned());
        Ok(())
    }

    fn sort_by_key(&mut self, key: impl Fn(&FunctionDelta) -> Option<u128>) {
        self.pairs.sort_by(|a, b| {
            key(b)
                .cmp(&key(a))
                .then_with(|| a.baseline.start_va.cmp(&b.baseline.start_va))
                .then_with(|| a.candidate.start_va.cmp(&b.candidate.start_va))
        });
    }

    /// Rank by magnitude, not sign, as in the prototype's default FMA
    /// ranking. Unmeasured pressure/spills always sort last.
    pub fn sort(&mut self, sort: SortKey) -> Result<(), String> {
        match sort {
            SortKey::FmaDelta => self.sort_by_key(|p| Some(p.fma.delta.unsigned_abs())),
            SortKey::UnfusedDelta => self.sort_by_key(|p| Some(p.unfused.delta.unsigned_abs())),
            SortKey::PackedFpDelta => self.sort_by_key(|p| Some(p.packed_fp.delta.unsigned_abs())),
            SortKey::SpillDelta => self.sort_by_key(|p| p.spills.map(|v| v.delta.unsigned_abs())),
            SortKey::InsnDelta => self.sort_by_key(|p| Some(p.insns.delta.unsigned_abs())),
            SortKey::PressureDelta => {
                self.sort_by_key(|p| p.loop_peak_vec.map(|v| v.delta.unsigned_abs()))
            }
            _ => return Err(format!("sort {sort:?} is not a diff sort key")),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        AuditConfig, Encoding, FpPrecision, FunctionSpan, LoadedImage, MemMode, RegisterPressure,
        SimdInstruction, SimdWidth,
    };
    use super::*;
    use crate::audit::analyze::analyze_image;

    fn function(
        va: u64,
        short: &str,
        full: &str,
        origin: SymbolOrigin,
        insns: u64,
    ) -> FunctionReport {
        let mut f = FunctionReport {
            start_va: va,
            end_va: va + 16,
            raw_name: full.into(),
            short_name: short.into(),
            full_name: full.into(),
            symbol_origin: origin,
            fingerprint: Some(MatchFingerprint {
                bb_count: 2,
                insn_count: insns,
                ..Default::default()
            }),
            ..Default::default()
        };
        for _ in 0..insns {
            f.stats.record_instruction(IsaGen::V1, None);
        }
        f
    }

    fn report(functions: Vec<FunctionReport>) -> AuditReport {
        let mut r = AuditReport {
            functions,
            ..Default::default()
        };
        for f in &r.functions {
            r.stats.merge(&f.stats);
        }
        r
    }

    #[test]
    fn names_reserve_full_matches_then_choose_nearest_and_never_promote_inferred_names() {
        let a = report(vec![
            function(1, "overload", "a::overload", SymbolOrigin::Native, 10),
            function(2, "overload", "b::overload", SymbolOrigin::Pdb, 12),
            function(3, "~name", "~name", SymbolOrigin::DbgHelp, 10),
            function(4, "sub_4", "sub_4", SymbolOrigin::Synthetic, 10),
        ]);
        let b = report(vec![
            function(101, "overload", "b::overload", SymbolOrigin::Native, 10),
            function(102, "overload", "c::overload", SymbolOrigin::Pdb, 30),
            function(103, "overload", "d::overload", SymbolOrigin::Native, 11),
            function(104, "~name", "~name", SymbolOrigin::DbgHelp, 10),
            function(4, "sub_4", "sub_4", SymbolOrigin::Synthetic, 10),
        ]);
        let d = DiffReport::compare(&a, &b);
        assert_eq!(d.pairs.len(), 2);
        assert!(d.pairs.iter().all(|p| p.tier == MatchTier::Name));
        assert_eq!(d.pairs[0].candidate.start_va, 103);
        assert_eq!(d.pairs[1].candidate.start_va, 101);
        assert_eq!(d.unmatched_baseline.len(), 2);
        assert_eq!(d.unmatched_candidate.len(), 3);
    }

    fn anchors(va: u64, strings: &[u64], imports: &[&str], blocks: u64) -> FunctionReport {
        let mut f = function(va, "stripped", "stripped", SymbolOrigin::Synthetic, 4);
        let fp = f.fingerprint.as_mut().unwrap();
        fp.rdata_string_hashes = strings.iter().copied().collect();
        fp.iat_calls = imports.iter().map(|x| (*x).to_owned()).collect();
        fp.bb_count = blocks;
        f
    }

    #[test]
    fn symbol_filter_keeps_global_matches_and_filters_unmatched_sides() {
        let mut old = anchors(1, &[1], &[], 2);
        old.full_name = "ns::old_kernel".into();
        old.short_name = "old_kernel".into();
        let mut new = anchors(101, &[1], &[], 2);
        new.full_name = "ns::new_kernel".into();
        new.short_name = "new_kernel".into();
        let a = report(vec![
            old,
            function(
                2,
                "kernel_removed",
                "kernel_removed",
                SymbolOrigin::Native,
                4,
            ),
            function(3, "unrelated", "unrelated", SymbolOrigin::Native, 8),
            function(4, "gone", "gone", SymbolOrigin::Native, 16),
        ]);
        let b = report(vec![
            new,
            function(102, "kernel_added", "kernel_added", SymbolOrigin::Native, 6),
            function(103, "unrelated", "unrelated", SymbolOrigin::Native, 10),
            function(104, "extra", "extra", SymbolOrigin::Native, 20),
        ]);
        let original = DiffReport::compare(&a, &b);
        let mut d = original.clone();
        d.filter_symbols(None).unwrap();
        assert_eq!(d, original);
        assert!(d.filter_symbols(Some("[")).is_err());
        assert_eq!(d, original);

        d.filter_symbols(Some("kernel")).unwrap();
        assert_eq!(d.symbol_filter.as_deref(), Some("kernel"));
        let json = serde_json::to_value(&d).unwrap();
        assert_eq!(json["symbol_filter"], "kernel");
        assert_eq!(serde_json::from_value::<DiffReport>(json).unwrap(), d);
        assert!(
            serde_json::to_value(&original)
                .unwrap()
                .get("symbol_filter")
                .is_none()
        );
        assert_eq!(d.summary, original.summary);
        assert_eq!(d.pairs.len(), 1);
        assert_eq!(d.pairs[0].tier, MatchTier::Anchor);
        assert_eq!(d.pairs[0].baseline.start_va, 1);
        assert_eq!(d.pairs[0].candidate.start_va, 101);
        assert_eq!(d.unmatched_baseline.len(), 1);
        assert_eq!(d.unmatched_baseline[0].start_va, 2);
        assert_eq!(d.unmatched_candidate.len(), 1);
        assert_eq!(d.unmatched_candidate[0].start_va, 102);

        for pattern in ["^ns::old_kernel$", "^new_kernel$"] {
            let mut d = original.clone();
            d.filter_symbols(Some(pattern)).unwrap();
            assert_eq!(d.pairs.len(), 1);
            assert_eq!(d.pairs[0].candidate.start_va, 101);
            assert!(d.unmatched_baseline.is_empty());
            assert!(d.unmatched_candidate.is_empty());
        }
        let mut d = original;
        d.filter_symbols(Some("^absent$")).unwrap();
        assert!(d.pairs.is_empty());
        assert!(d.unmatched_baseline.is_empty());
        assert!(d.unmatched_candidate.is_empty());
    }

    #[test]
    fn symbol_filter_matches_raw_names_and_normalizes_inferred_names() {
        let mut inferred = function(1, "~kernel", "~ns::kernel", SymbolOrigin::DbgHelp, 4);
        inferred.raw_name = "raw_kernel".into();
        let a = report(vec![inferred]);
        let b = report(vec![]);
        for pattern in ["^kernel$", "^ns::kernel$", "^~kernel$", "^raw_kernel$"] {
            let mut d = DiffReport::compare(&a, &b);
            d.filter_symbols(Some(pattern)).unwrap();
            assert_eq!(d.unmatched_baseline.len(), 1, "{pattern}");
        }
    }

    #[test]
    fn anchor_matching_is_global_greedy_with_shape_threshold_and_no_empty_evidence() {
        let a = report(vec![
            anchors(1, &[1, 2], &["import"], 2),
            anchors(2, &[1], &["import"], 2),
            anchors(3, &[], &[], 2),
            anchors(4, &[4], &["other"], 2),
        ]);
        let b = report(vec![
            anchors(101, &[1], &["import"], 2),
            anchors(102, &[1, 2, 3], &["import"], 2),
            anchors(103, &[], &[], 2),
            anchors(104, &[4], &["other"], 5),
        ]);
        let d = DiffReport::compare(&a, &b);
        assert_eq!(d.pairs.len(), 2);
        assert_eq!(d.pairs[0].candidate.start_va, 102);
        assert_eq!(d.pairs[1].candidate.start_va, 101);
        assert!(d.pairs.iter().all(|p| p.tier == MatchTier::Anchor));
        assert_eq!(d.unmatched_baseline.len(), 2);
        assert_eq!(d.unmatched_candidate.len(), 2);
    }

    #[test]
    fn inferred_full_name_is_only_a_bonus_to_shared_anchors() {
        let mut a = anchors(1, &[], &["import"], 2);
        let mut b = anchors(2, &[], &["import"], 2);
        a.symbol_origin = SymbolOrigin::DbgHelp;
        b.symbol_origin = SymbolOrigin::DbgHelp;
        a.full_name = "~ns::kernel".into();
        b.full_name = a.full_name.clone();
        assert_eq!(anchor_score(&a, &b), Some(0.5));
        b.fingerprint.as_mut().unwrap().iat_calls.clear();
        assert_eq!(anchor_score(&a, &b), None);
    }

    fn image(va: u64, data_va: u64, code: Vec<u8>) -> LoadedImage {
        LoadedImage {
            format: BinaryFormat::Pe64,
            abi: CallAbi::Win64,
            image_base: va,
            rdata_bytes: BTreeMap::from([(data_va, 1.25f32.to_le_bytes().to_vec())]),
            functions: vec![FunctionSpan {
                start_va: va,
                end_va: va + code.len() as u64,
                bytes: code,
                ..Default::default()
            }],
            ..Default::default()
        }
    }

    fn rip(code: &mut Vec<u8>, opcode: &[u8], va: u64, target: u64) {
        code.extend_from_slice(opcode);
        let next = va + code.len() as u64 + 4;
        let rel = i32::try_from(i128::from(target) - i128::from(next)).unwrap();
        code.extend_from_slice(&rel.to_le_bytes());
    }

    #[test]
    fn decoded_stripped_math_matches_across_actual_fma_contraction() {
        // vmulss xmm0,xmm0,xmm1; vaddss xmm0,xmm0,[rip+constant]; ret
        let mut a = vec![0xc5, 0xfa, 0x59, 0xc1];
        rip(&mut a, &[0xc5, 0xfa, 0x58, 0x05], 0x1000, 0x3000);
        a.push(0xc3);
        // vfmadd213ss xmm0,xmm1,[rip+constant]; ret
        let mut b = Vec::new();
        rip(&mut b, &[0xc4, 0xe2, 0x71, 0xa9, 0x05], 0x6000, 0x9100);
        b.push(0xc3);
        let a_image = image(0x1000, 0x3000, a);
        let b_image = image(0x6000, 0x9100, b);
        let config = AuditConfig {
            diff: true,
            ..Default::default()
        };
        let mut a = analyze_image(&a_image, &config).unwrap();
        let mut b = analyze_image(&b_image, &config).unwrap();
        // Timing is nondeterministic and JSON float parsing need not preserve
        // every last bit; use exactly representable timing fixtures.
        a.decode_ms = 1.0;
        b.decode_ms = 2.0;
        let fa = a.functions[0].fingerprint.as_ref().unwrap();
        let fb = b.functions[0].fingerprint.as_ref().unwrap();
        assert_eq!(fa.fp_const_hashes.len(), 1);
        assert_eq!(fa.fp_const_hashes, fb.fp_const_hashes);
        assert_eq!(
            (fa.bb_count, fa.loop_count, fa.call_count, fa.insn_count),
            (1, 0, 0, 3)
        );
        assert_eq!(
            (fb.bb_count, fb.loop_count, fb.call_count, fb.insn_count),
            (1, 0, 0, 2)
        );
        assert_ne!(a.functions[0].short_name, b.functions[0].short_name);
        let d = DiffReport::compare(&a, &b);
        assert_eq!(d.pairs.len(), 1);
        let p = &d.pairs[0];
        assert_eq!(p.tier, MatchTier::CfgConst);
        assert_eq!((p.insns.delta, p.fma.delta, p.unfused.delta), (-1, 1, -1));
        assert_eq!(d.summary.insns.delta, -1);
        assert_eq!(d.summary.fma.delta, 1);
        assert_eq!(d.summary.unfused.delta, -1);
        assert!(p.ipc.is_none());
        assert!(p.spills.is_some());
        assert!(d.unmatched_baseline.is_empty() && d.unmatched_candidate.is_empty());
        let serialized = serde_json::to_string(&d).unwrap();
        let restored: DiffReport = serde_json::from_str(&serialized).unwrap();
        assert_eq!(restored, d);
    }

    #[test]
    fn binary_fma3_delta_excludes_decoded_fma4_but_function_fma_is_aggregate() {
        let fma3 = [0xc4, 0xe2, 0x71, 0xa8, 0xc2]; // vfmadd213ps
        let fma4 = [0xc4, 0xe3, 0xf1, 0x68, 0xc3, 0x20]; // vfmaddps
        let extra_fma3 = [0xc4, 0xe2, 0x71, 0xb9, 0xc2]; // vfmadd231ss
        let make_report = |instructions: &[&[u8]]| {
            let mut code: Vec<u8> = instructions
                .iter()
                .flat_map(|x| x.iter().copied())
                .collect();
            code.push(0xc3);
            let mut loaded = image(0x1000, 0x3000, code);
            loaded.functions[0].raw_name = Some("kernel".into());
            analyze_image(
                &loaded,
                &AuditConfig {
                    diff: true,
                    ..Default::default()
                },
            )
            .unwrap()
        };
        let a = make_report(&[&fma3]);
        let b = make_report(&[&fma3, &fma4]);
        let c = make_report(&[&fma3, &fma4, &extra_fma3]);
        let wide_vex = [0xc4, 0xe2, 0x75, 0xa8, 0xc2]; // vfmadd213ps ymm
        let evex = [0x62, 0xf2, 0x75, 0x48, 0xb8, 0xc2]; // vfmadd231ps zmm
        let complex = [0x62, 0xf6, 0x76, 0x48, 0x56, 0xc2]; // vfmaddcph zmm
        let four_vectors = [0x62, 0xf2, 0x5f, 0x48, 0x9a, 0x00]; // v4fmaddps
        let mixed = make_report(&[
            &fma3,
            &fma4,
            &extra_fma3,
            &wide_vex,
            &evex,
            &complex,
            &four_vectors,
        ]);
        assert_eq!(mixed.stats.fma.total(), 7);
        assert_eq!(mixed.stats.fma.fma3_by_width, [1, 1, 1, 2]);
        let text = crate::audit::render::render_report(&mixed, &AuditConfig::default()).unwrap();
        assert!(
            text.contains("FMA (w=8)  : 5 fused / 0 unfused (100.0% rate, 0 adj)"),
            "{text}"
        );
        assert!(
            text.contains("[s: 1/0, 128b: 1/0, 256b: 1/0, 512b: 2/0]"),
            "{text}"
        );
        let json = crate::audit::render::render_json(&mixed, &AuditConfig::default()).unwrap();
        let json: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(json["fma3_total"], 5);
        assert_eq!(
            json["stats"]["fma"]["fma3_by_width"],
            serde_json::json!([1, 1, 1, 2])
        );
        assert_eq!(json["stats"]["fma"]["w128"], 2);
        assert_eq!(b.stats.fma.by_mnemonic.get("vfmaddps"), Some(&1));
        assert_eq!(b.stats.fma.total(), 2);
        let d = DiffReport::compare(&a, &b);
        assert_eq!(d.summary.fma, CountDelta::new(1, 1));
        assert_eq!(d.pairs[0].fma, CountDelta::new(1, 2));
        assert_eq!(
            DiffReport::compare(&b, &c).summary.fma,
            CountDelta::new(1, 2)
        );
        assert_eq!(
            DiffReport::compare(&c, &b).summary.fma,
            CountDelta::new(2, 1)
        );
    }

    #[test]
    fn decoded_stripped_anchors_match_across_relocation_and_thunk_encoding() {
        let fixture = |va, data, thunk, indirect| {
            let mut code = Vec::new();
            rip(&mut code, &[0x48, 0x8d, 0x0d], va, data);
            rip(
                &mut code,
                if indirect { &[0xff, 0x15] } else { &[0xe8] },
                va,
                thunk,
            );
            code.push(0xc3);
            let mut img = image(va, data, code);
            img.rdata_strings.insert(data, 0x1234);
            img.iat_thunks.insert(thunk, "example!function".into());
            img
        };
        let config = AuditConfig {
            diff: true,
            ..Default::default()
        };
        let a = analyze_image(&fixture(0x1000, 0x3000, 0x4000, false), &config).unwrap();
        let b = analyze_image(&fixture(0x5000, 0x9000, 0xb000, true), &config).unwrap();
        for r in [&a, &b] {
            let fp = r.functions[0].fingerprint.as_ref().unwrap();
            assert_eq!(fp.rdata_string_hashes, BTreeSet::from([0x1234]));
            assert_eq!(fp.iat_calls, BTreeSet::from(["example!function".into()]));
            assert_eq!((fp.bb_count, fp.call_count, fp.insn_count), (2, 1, 3));
        }
        let d = DiffReport::compare(&a, &b);
        assert_eq!(d.pairs.len(), 1);
        assert_eq!(d.pairs[0].tier, MatchTier::Anchor);
    }

    #[test]
    fn fingerprint_is_opt_in_and_counts_loops_and_only_complete_data_loads() {
        let va = 0x1000;
        let data = 0x3000;
        let mut code = Vec::new();
        // movss xmm0,[rip+data]; movsd xmm1,[rip+data+8];
        // movaps xmm2,[rip+data+16]; truncated movaps xmm3,[rip+data+32].
        rip(&mut code, &[0xf3, 0x0f, 0x10, 0x05], va, data);
        rip(&mut code, &[0xf2, 0x0f, 0x10, 0x0d], va, data + 8);
        rip(&mut code, &[0x0f, 0x28, 0x15], va, data + 16);
        rip(&mut code, &[0x0f, 0x28, 0x1d], va, data + 32);
        // Store to a different complete location, not a constant read.
        rip(&mut code, &[0xf3, 0x0f, 0x11, 0x05], va, data + 4);
        // dec ecx; jnz back to dec; ret
        code.extend_from_slice(&[0xff, 0xc9, 0x75, 0xfc, 0xc3]);
        let mut img = image(va, data, code);
        img.rdata_bytes.insert(data, (1..=35).collect());
        img.rdata_strings.insert(data + 4, 123); // store, not string reference
        let ordinary = analyze_image(&img, &AuditConfig::default()).unwrap();
        let pressure = analyze_image(
            &img,
            &AuditConfig {
                pressure: true,
                ..Default::default()
            },
        )
        .unwrap();
        let diff = analyze_image(
            &img,
            &AuditConfig {
                diff: true,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(ordinary.stats, diff.stats);
        assert!(ordinary.functions[0].fingerprint.is_none());
        assert!(ordinary.functions[0].pressure.is_none());
        assert!(pressure.functions[0].fingerprint.is_none());
        assert!(pressure.functions[0].pressure.is_some());
        assert_eq!(pressure.functions[0].pressure, diff.functions[0].pressure);
        assert_eq!(pressure.stats, diff.stats);
        let fp = diff.functions[0].fingerprint.as_ref().unwrap();
        assert_eq!(fp.fp_const_hashes.len(), 3);
        assert!(fp.rdata_string_hashes.is_empty());
        assert_eq!(
            (fp.bb_count, fp.loop_count, fp.call_count, fp.insn_count),
            (3, 1, 0, 8)
        );
    }

    #[test]
    fn deltas_cover_whole_binary_optional_metrics_and_all_sort_keys() {
        let mut a = function(1, "kernel", "kernel", SymbolOrigin::Native, 2);
        let mut b = function(10, "kernel", "kernel", SymbolOrigin::Pdb, 1);
        a.stats.fma.w128 = 4;
        b.stats.fma.w512 = 1;
        a.stats.fma.fma3_by_width[SimdWidth::W128 as usize] = 4;
        b.stats.fma.fma3_by_width[SimdWidth::W512 as usize] = 1;
        a.stats.fma.by_mnemonic.insert("vfmadd132ps".into(), 4);
        b.stats.fma.by_mnemonic.insert("vfmadd231ps".into(), 1);
        a.stats.unfused.windowed[1] = 3;
        b.stats.unfused.windowed[3] = 5;
        a.stats.hazards.sse_avx_hazards = 2;
        a.stats.hazards.gpr_vec_cross = 8;
        b.stats.hazards.gpr_vec_cross = 3;
        a.stats.record_instruction(
            IsaGen::V3,
            Some(SimdInstruction {
                width: SimdWidth::W128,
                op: OpClass::FpArith,
                mem: MemMode::RegOnly,
                enc: Encoding::Vex,
                precision: Some(FpPrecision::F32),
            }),
        );
        a.pressure = Some(RegisterPressure {
            direct_spills: 2,
            folded_spills: 1,
            loop_peak_vec: 8,
            ..Default::default()
        });
        b.pressure = Some(RegisterPressure {
            direct_spills: 1,
            loop_peak_vec: 3,
            ..Default::default()
        });
        let mca = |ipc| McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: None,
            region_rva: None,
            region_is_loop: None,
            ipc,
            block_rthroughput: 1.0,
            total_uops: 1,
            bottleneck: None,
        };
        a.mca = Some(mca(1.0));
        b.mca = Some(mca(2.5));
        let c = function(2, "other", "other", SymbolOrigin::Native, 10);
        let e = function(20, "other", "other", SymbolOrigin::Native, 1);
        let mut ar = report(vec![a, c]);
        let mut br = report(vec![b, e]);
        ar.text_bytes = 200;
        br.text_bytes = 100;
        let mut d = DiffReport::compare(&ar, &br);
        assert_eq!(d.summary.text_percent, Some(-50.0));
        assert_eq!(d.summary.fma.delta, -3);
        assert_eq!(d.summary.unfused.delta, 2);
        assert_eq!(d.summary.hazards.delta, -2);
        assert_eq!(d.summary.packed_fp.delta, -1);
        assert_eq!(d.summary.isa[&IsaGen::V3].delta, -1);
        assert!(d.summary.spills.is_none()); // one function was not analyzed
        assert_eq!(d.pairs[0].spills.unwrap().delta, -2);
        assert_eq!(d.pairs[0].direct_spills, Some(CountDelta::new(2, 1)));
        assert_eq!(d.pairs[0].folded_spills, Some(CountDelta::new(1, 0)));
        assert_eq!(d.pairs[0].gpr_vec_cross, Some(CountDelta::new(8, 3)));
        assert_eq!(d.pairs[0].loop_peak_vec.unwrap().delta, -5);
        assert_eq!(d.pairs[0].ipc.unwrap().delta, 1.5);
        assert_eq!(d.pairs[0].total_uops, Some(CountDelta::new(1, 1)));
        assert_eq!(d.pairs[0].block_rthroughput.unwrap().delta, 0.0);
        for key in [
            SortKey::FmaDelta,
            SortKey::UnfusedDelta,
            SortKey::PackedFpDelta,
            SortKey::SpillDelta,
            SortKey::PressureDelta,
        ] {
            d.sort(key).unwrap();
            assert_eq!(d.pairs[0].baseline.start_va, 1);
        }
        d.sort(SortKey::InsnDelta).unwrap();
        assert_eq!(d.pairs[0].baseline.start_va, 2);
        assert!(d.sort(SortKey::Insns).is_err());
        assert_eq!(CountDelta::new(u64::MAX, 0).delta, -i128::from(u64::MAX));
    }

    #[test]
    fn ipc_delta_requires_equal_cpu_and_dispatch_width_setting() {
        let mut a = function(1, "kernel", "kernel", SymbolOrigin::Native, 4);
        let mut b = function(2, "kernel", "kernel", SymbolOrigin::Native, 4);
        let metrics = |mcpu: &str, dispatch_width, ipc| McaMetrics {
            mcpu: mcpu.into(),
            dispatch_width,
            region_rva: Some(0x1000),
            region_is_loop: Some(true),
            ipc,
            block_rthroughput: 1.0,
            total_uops: 1,
            bottleneck: None,
        };
        a.mca = Some(metrics("znver2", Some(6), 1.0));
        for (cpu, width, expected) in [
            ("znver2", Some(6), Some(1.0)),
            ("znver2", Some(4), None),
            ("znver2", None, None),
            ("znver3", Some(6), None),
        ] {
            let mut candidate = metrics(cpu, width, 2.0);
            candidate.region_rva = Some(0x2000);
            candidate.total_uops = 4;
            candidate.block_rthroughput = 2.5;
            b.mca = Some(candidate);
            let delta = FunctionDelta::between(&a, &b, MatchTier::Name);
            assert_eq!(delta.ipc.map(|ipc| ipc.delta), expected);
            assert_eq!(delta.baseline_mca, a.mca);
            assert_eq!(delta.candidate_mca, b.mca);
            assert_eq!(delta.total_uops, expected.map(|_| CountDelta::new(1, 4)));
            assert_eq!(
                delta.block_rthroughput.map(|d| d.delta),
                expected.map(|_| 1.5)
            );
        }
        b.mca = Some(metrics("znver2", Some(6), f64::NAN));
        b.mca.as_mut().unwrap().block_rthroughput = f64::INFINITY;
        let delta = FunctionDelta::between(&a, &b, MatchTier::Name);
        assert!(delta.ipc.is_none());
        assert!(delta.block_rthroughput.is_none());
        assert!(delta.direct_spills.is_none());
        assert!(delta.folded_spills.is_none());
    }

    #[test]
    fn diff_json_preserves_selected_regions_and_accepts_older_rows() {
        let mut a = function(1, "kernel", "kernel", SymbolOrigin::Native, 4);
        let b = function(2, "kernel", "kernel", SymbolOrigin::Native, 4);
        a.mca = Some(McaMetrics {
            mcpu: "znver2".into(),
            dispatch_width: Some(6),
            region_rva: Some(0x1234),
            region_is_loop: Some(true),
            ipc: 2.0,
            block_rthroughput: 1.0,
            total_uops: 4,
            bottleneck: None,
        });
        let delta = FunctionDelta::between(&a, &b, MatchTier::Name);
        assert!(delta.ipc.is_none());
        assert_eq!(delta.baseline_mca, a.mca);
        assert!(delta.candidate_mca.is_none());
        let mut json = serde_json::to_value(&delta).unwrap();
        assert_eq!(json["baseline_mca"]["region_rva"], 0x1234);
        assert_eq!(json["baseline_mca"]["region_is_loop"], true);
        assert_eq!(json["baseline_mca"]["dispatch_width"], 6);
        assert_eq!(
            serde_json::from_value::<FunctionDelta>(json.clone()).unwrap(),
            delta
        );
        for field in [
            "direct_spills",
            "folded_spills",
            "gpr_vec_cross",
            "total_uops",
            "block_rthroughput",
            "baseline_mca",
            "candidate_mca",
        ] {
            json.as_object_mut().unwrap().remove(field);
        }
        let legacy = serde_json::from_value::<FunctionDelta>(json).unwrap();
        assert!(legacy.direct_spills.is_none());
        assert!(legacy.folded_spills.is_none());
        assert!(legacy.gpr_vec_cross.is_none());
        assert!(legacy.total_uops.is_none());
        assert!(legacy.block_rthroughput.is_none());
        assert!(legacy.baseline_mca.is_none());
        assert!(legacy.candidate_mca.is_none());
    }
}
