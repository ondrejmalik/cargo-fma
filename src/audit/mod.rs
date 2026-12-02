mod analyze;
mod loader;
#[expect(
    dead_code,
    reason = "Later audit stages consume the remaining shared model"
)]
mod model;
mod render;

use model::{AuditConfig, Encoding, IsaGen, MatrixAxis, MemMode, OpClass, SimdWidth};
use regex::Regex;
use std::path::{Path, PathBuf};

fn axis(value: &str) -> Result<MatrixAxis, String> {
    match value {
        "width" => Ok(MatrixAxis::Width),
        "op" => Ok(MatrixAxis::Op),
        "mem" => Ok(MatrixAxis::Mem),
        "enc" => Ok(MatrixAxis::Enc),
        _ => Err(format!(
            "invalid matrix axis: {value}; expected width,op,mem,enc"
        )),
    }
}

fn parse_args(args: &[String]) -> Result<(PathBuf, AuditConfig), String> {
    let mut config = AuditConfig::default();
    let mut path = None;
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        let f = config.filter;
        config.filter = match arg.as_str() {
            "--scalar" => f.with_width(SimdWidth::Scalar),
            "--128" => f.with_width(SimdWidth::W128),
            "--256" => f.with_width(SimdWidth::W256),
            "--512" => f.with_width(SimdWidth::W512),
            "--mask" => f.with_width(SimdWidth::Mask),
            "--packed" => f.packed(),
            "--fp" => f.with_op(OpClass::FpArith),
            "--int" => f.with_op(OpClass::IntArith),
            "--logic" => f.with_op(OpClass::Logic),
            "--zero" => f.with_op(OpClass::ZeroIdiom),
            "--shuffle" => f.with_op(OpClass::Shuffle),
            "--mov" => f.with_op(OpClass::Move),
            "--cvt" => f.with_op(OpClass::CmpCvt),
            "--arith" => f.arith(),
            "--compute" => f.compute(),
            "--no-zero" => f.no_zero(),
            "--no-mov" => f.no_mov(),
            "--reg" => f.with_mem(MemMode::RegOnly),
            "--mem" => f.memory(),
            "--load" => f.with_mem(MemMode::MemLoad),
            "--store" => f.with_mem(MemMode::MemStore),
            "--spill" => f.with_mem(MemMode::StackSpill),
            "--leg" => f.with_encoding(Encoding::Legacy),
            "--vex" => f.with_encoding(Encoding::Vex),
            "--evex" => f.with_encoding(Encoding::Evex),
            "--isa" | "--matrix" | "--fma-window" | "--sym" | "--crate" => {
                let value = args
                    .next()
                    .filter(|v| !v.starts_with("--") && !v.is_empty())
                    .ok_or_else(|| format!("{arg} requires a value"))?;
                match arg.as_str() {
                    "--isa" => f.with_isa(match value.as_str() {
                        "v1" => IsaGen::V1,
                        "v2" => IsaGen::V2,
                        "v3" => IsaGen::V3,
                        "v4" => IsaGen::V4,
                        "ext" => IsaGen::Ext,
                        _ => return Err(format!("invalid ISA generation: {value}")),
                    }),
                    "--matrix" => {
                        let (a, b) = value
                            .split_once(',')
                            .ok_or("--matrix requires two comma-separated axes")?;
                        let (a, b) = (axis(a)?, axis(b)?);
                        if a == b {
                            return Err("--matrix requires two distinct axes".into());
                        }
                        config.matrix = Some((a, b));
                        f
                    }
                    "--fma-window" => {
                        config.fma_window = value
                            .parse()
                            .map_err(|_| format!("invalid FMA window: {value}"))?;
                        f
                    }
                    "--sym" => {
                        Regex::new(value).map_err(|e| format!("invalid --sym regex: {e}"))?;
                        config.sym = Some(value.clone());
                        f
                    }
                    "--crate" => {
                        config.crate_prefix = Some(value.clone());
                        f
                    }
                    _ => unreachable!(),
                }
            }
            "--" => {
                let value = args.next().ok_or("-- requires a binary path")?;
                if path.is_some() || args.next().is_some() {
                    return Err("audit accepts exactly one binary path".into());
                }
                path = Some(PathBuf::from(value));
                break;
            }
            _ if arg.starts_with('-') => return Err(format!("unknown audit option: {arg}")),
            _ => {
                if path.replace(PathBuf::from(arg)).is_some() {
                    return Err("audit accepts exactly one binary path".into());
                }
                f
            }
        };
    }
    Ok((
        path.ok_or("usage: cargo fma audit <binary_or_object_path> [OPTIONS]")?,
        config,
    ))
}

pub fn run_cli(args: &[String]) -> Result<(), String> {
    let (path, config) = parse_args(args)?;
    run_audit(&path, &config)
}

pub fn run_default(path: &Path) -> Result<(), String> {
    run_audit(path, &AuditConfig::default())
}

fn run_audit(path: &Path, config: &AuditConfig) -> Result<(), String> {
    if !path.is_file() {
        return Err(format!("binary not found: {}", path.display()));
    }
    let image = loader::load_image(path)?;
    let mut report = analyze::analyze_image(&image, config)?;
    report.binary = path.to_path_buf();
    print!("{}", render::render_report(&report, config)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(flags: &str) -> Result<(PathBuf, AuditConfig), String> {
        parse_args(
            &flags
                .split_whitespace()
                .map(str::to_owned)
                .collect::<Vec<_>>(),
        )
    }
    #[test]
    fn all_flags_compose_and_repeat() {
        let (_, c) = parse("x --scalar --128 --256 --512 --mask --packed --fp --int --logic --zero --shuffle --mov --cvt --arith --compute --no-zero --no-mov --reg --mem --load --store --spill --leg --vex --evex --isa v1 --isa v2 --isa v3 --isa v4 --isa ext --matrix width,op --fma-window 4 --sym foo.* --crate foo").unwrap();
        assert_eq!(c.filter.widths, 31);
        assert_eq!(c.filter.ops, 127);
        assert_eq!(
            c.filter.negate_ops,
            OpClass::ZeroIdiom.bit() | OpClass::Move.bit()
        );
        assert_eq!(c.filter.mem, 15);
        assert_eq!(c.filter.encs, 7);
        assert_eq!(c.filter.isa_gens, 31);
        assert_eq!(c.matrix, Some((MatrixAxis::Width, MatrixAxis::Op)));
        assert_eq!(c.fma_window, 4);
        assert_eq!(c.sym.as_deref(), Some("foo.*"));
        assert_eq!(c.crate_prefix.as_deref(), Some("foo"));
        let (_, c) = parse("--fp --arith --no-zero x").unwrap();
        assert_eq!(
            c.filter.ops,
            OpClass::FpArith.bit() | OpClass::IntArith.bit()
        );
    }
    #[test]
    fn invalid_arguments_are_not_silently_ignored() {
        for args in [
            "",
            "x y",
            "x --unknown",
            "x --isa",
            "x --isa v5",
            "x --matrix width,width",
            "x --matrix width,foo",
            "x --matrix width,op,mem",
            "x --fma-window -1",
            "x --sym [",
            "x --crate --fp",
        ] {
            assert!(parse(args).is_err(), "{args}");
        }
        assert_eq!(parse("x").unwrap().1, AuditConfig::default());
    }
}
