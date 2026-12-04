//! Process-level CLI parity regressions. Real PTY interaction is covered by
//! scripts/headless_e2e.py using the same executable.
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "cargo-fma-cli-parity-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn fixture(&self) -> PathBuf {
        let path = self.0.join("O'Brien duplicate.asm");
        fs::write(
            &path,
            concat!(
                "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n",
                "B801000000 mov eax,1\n83C001 add eax,1\n83C002 add eax,2\n83C003 add eax,3\nC3 ret\n",
                "; Total bytes of code 15\n",
                "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n",
                "0F59C2 mulps xmm0,xmm2\n0F58C3 addps xmm0,xmm3\nC3 ret\n",
                "; Total bytes of code 7\n"
            ),
        )
        .unwrap();
        path
    }

    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_cargo-fma"));
        cmd.current_dir(&self.0)
            .env_remove("NO_COLOR")
            .env_remove("TERM")
            .env_remove("COLUMNS")
            .env_remove("CARGO_FMA_OSC52");
        cmd
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn checked(output: Output) -> String {
    assert!(
        output.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn audit(scratch: &Scratch, path: &Path) -> Command {
    let mut cmd = scratch.command();
    cmd.arg("audit").arg(path);
    cmd
}

fn json_metrics(output: Output) -> serde_json::Value {
    let stdout = checked(output);
    assert!(!stdout.contains('\x1b'), "ANSI in JSON: {stdout}");
    let mut report: serde_json::Value = serde_json::from_str(&stdout).unwrap();
    // Decode time is deliberately variable; the report data must agree.
    report.as_object_mut().unwrap().remove("decode_ms");
    report
}

#[test]
fn redirected_color_json_and_gate_contract() {
    let scratch = Scratch::new();
    let fixture = scratch.fixture();
    for (mode, no_color, term, expected) in [
        ("auto", None, "xterm", false),
        ("auto", Some(""), "xterm", false),
        ("auto", Some("1"), "xterm", false),
        ("always", Some("1"), "dumb", true),
        ("never", None, "xterm", false),
    ] {
        let mut cmd = audit(&scratch, &fixture);
        cmd.args(["--top", "2", "--color", mode]).env("TERM", term);
        if let Some(value) = no_color {
            cmd.env("NO_COLOR", value);
        }
        let text = checked(cmd.output().unwrap());
        assert_eq!(text.contains('\x1b'), expected, "{mode}: {text}");
    }

    let always = json_metrics(
        audit(&scratch, &fixture)
            .args(["--json", "--color", "always"])
            .env("NO_COLOR", "1")
            .env("TERM", "dumb")
            .output()
            .unwrap(),
    );
    let never = json_metrics(
        audit(&scratch, &fixture)
            .args(["--json", "--color", "never"])
            .output()
            .unwrap(),
    );
    assert_eq!(always, never);
    let output = audit(&scratch, &fixture)
        .args(["--json", "--color=always", "--fail-on-unfused", "0"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!output.stdout.contains(&0x1b));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(report["unfused_windowed_total"].as_u64().unwrap() > 0);
    assert!(String::from_utf8_lossy(&output.stderr).contains("observed"));
    let rejected = audit(&scratch, &fixture)
        .arg("--interactive")
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("terminal"));
}

#[test]
fn exact_replay_survives_rank_and_layout_changes() {
    let scratch = Scratch::new();
    let fixture = scratch.fixture();
    for (sort, selectors) in [("insns", ["0x0", "0x10"]), ("packed-fp", ["0x10", "0x0"])] {
        let report = checked(
            audit(&scratch, &fixture)
                .args([
                    "--top",
                    "2",
                    "--sort",
                    sort,
                    "--width",
                    "42",
                    "--print-asm-cmds",
                    "--color=never",
                ])
                .env("COLUMNS", "160")
                .output()
                .unwrap(),
        );
        let actual: Vec<&str> = report
            .lines()
            .filter_map(|line| line.split_once(" --inspect ").map(|(_, rva)| rva))
            .collect();
        assert_eq!(actual, selectors, "{report}");
        for (rva, bytes) in [("0x0", "b8 01 00 00 00"), ("0x10", "0f 59 c2")] {
            let inspection = checked(
                audit(&scratch, &fixture)
                    .args([
                        "--sort",
                        sort,
                        "--inspect",
                        rva,
                        "--width",
                        "200",
                        "--color=never",
                    ])
                    .output()
                    .unwrap(),
            );
            assert!(inspection.contains(bytes), "{inspection}");
            assert!(inspection.contains("origin=RyuJit"), "{inspection}");
        }
    }

    let narrow = checked(
        audit(&scratch, &fixture)
            .args(["--top", "2", "--width", "42", "--print-asm-cmds"])
            .env("COLUMNS", "160")
            .output()
            .unwrap(),
    );
    let wide = checked(
        audit(&scratch, &fixture)
            .args(["--top", "2", "--width", "160", "--print-asm-cmds"])
            .env("COLUMNS", "42")
            .output()
            .unwrap(),
    );
    assert!(narrow.lines().count() > wide.lines().count());
}

#[test]
fn completion_candidates_match_real_parser_values_and_paths() {
    let scratch = Scratch::new();
    let _fixture = scratch.fixture();
    for (args, expected) in [
        (vec!["audit", "--inter"], "--interactive"),
        (vec!["audit", "--color=a"], "--color=always"),
        (vec!["audit", "--width", "8"], "80"),
        (vec!["audit", "--top", "1"], "10"),
        (vec!["audit", "--fma-window", "1"], "16"),
        (vec!["audit", "O'B"], "O'Brien duplicate.asm"),
    ] {
        let response = checked(
            scratch
                .command()
                .arg("__complete")
                .args(args)
                .output()
                .unwrap(),
        );
        assert!(
            response.lines().any(|line| line == expected),
            "{expected}: {response}"
        );
    }
}
