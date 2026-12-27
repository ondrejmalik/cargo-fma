//! Fixed-address PE64 binary rewriter and safe x86-64 instruction encoder.

pub mod encoder;
pub mod pe;

pub use encoder::{emit_zen2_nops, encode_instructions, relocate_rip_relative, verify_nop_padding};
pub use pe::{apply_plan_to_pe, load_plan, save_plan, sha256_hex};
