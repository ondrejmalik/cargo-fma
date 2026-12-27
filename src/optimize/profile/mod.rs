//! Hardware profiler ingestion for profile-guided Zen 2 optimization.

pub mod zen2top;

pub use zen2top::{classify_bottleneck_shares, load_profile, parse_profile_json};
