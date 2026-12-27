//! Equivalence verification for candidate machine-code transformations.

pub mod symbolic;

pub use symbolic::{VerifyLiveness, verify_candidate};
