//! Microarchitectural cost modeling and llvm-mca verification wrappers for AMD Zen 2.

pub mod mca;
pub mod zen2;

pub use mca::{McaPairDelta, McaRegionSummary, compare_with_mca, is_mca_improvement};
pub use zen2::{compare_sequences, estimate_sequence, is_pareto_better, zen2_profitable};
