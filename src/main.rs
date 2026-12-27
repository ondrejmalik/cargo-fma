mod audit;
mod ir;
mod linker;
mod optimize;

use std::env;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::{Command, ExitCode};

const GENERAL_HELP: &str = r#"cargo-fma — Global FMA3 contraction & IR fast-math optimizer for any Rust project

USAGE:
    cargo fma <SUBCOMMAND> [OPTIONS] [-- <CARGO_ARGS>...]

SUBCOMMANDS:
    fast       Method 1: build with `-C target-cpu=<cpu> -C llvm-args=-fp-contract=fast`
    contract   Method 2a: Fat-LTO + inject LLVM IR `contract` on all FP ops & relink
    nuclear    Method 2b: Fat-LTO + inject LLVM IR `reassoc contract` on all FP ops & relink
    audit      Disassemble a binary/object and report SSE, VEX 128/256, EVEX/AVX-512, and FMA3
               Run cargo fma audit --help for audit options.
    optimize   Analyze and rewrite Windows PE64 binaries for AMD Zen 2 (fail-closed, fixed-address)
               Run cargo fma optimize --help for optimizer options.
    completions bash|powershell
               Emit shell completion definitions for cargo-fma and cargo fma.

OPTIONS (for fast / contract / nuclear):
    --cpu <CPU>          Target CPU passed to rustc/opt/llc (default: x86-64-v3; supports `native`)
    --profile <PROF>     Cargo profile (default: release)
    --fast-math          (nuclear) Inject full `fast` IR flag instead of `reassoc contract`
    --linker <PATH>      Override real linker forwarded to by wrapper (default: rust-lld / cc)
    --keep-debug         Do not run `opt --strip-debug` before IR rewrite (slower, larger temps)
    --keep-temps         Keep intermediate .ll/.bc files for inspection
    --audit <PATH>       Automatically run `cargo fma audit <PATH>` after a successful build
    --audit-top <N>      Rank the top N functions in the post-build audit (requires --audit)
    --audit-mca          Model the post-build audit's top functions with llvm-mca (requires --audit)
    -V, --version        Show version
    -h, --help           Show this help

EXAMPLES:
    cargo fma fast -- --bin my_app
    cargo fma nuclear --cpu native -- --profile release --bin my_app
    cargo fma nuclear --profile extreme -- -p horizon-client --bin horizon-client
"#;

const AUDIT_HELP: &str = r#"cargo-fma audit — Static SIMD, FMA, and instruction analysis

USAGE:
    cargo fma audit <BINARY_OR_OBJECT> [OPTIONS]
    cargo fma audit --diff <BASE> <NEW> [OPTIONS]

FILTERS:
    --scalar --128 --256 --512 --mask --packed
    --fp --int --logic --zero --shuffle --mov --cvt --arith --compute --no-zero --no-mov
    --reg --mem --load --store --spill
    --leg --vex --evex --isa <v1|v2|v3|v4|ext> (repeatable)
    Filters OR within an axis and AND across axes.

VIEWS AND ANALYSIS:
    --matrix <width|op|mem|enc>,<width|op|mem|enc>
    --fma-window <N>     Maximum mul-to-add/sub instruction distance (default: 8)
    --vex-opportunities  Static SSE copy folds, assumptions and exact RVAs
                        One-shot view with --top N and/or --json. Requires no AVX host.
    --sym <REGEX>        Select functions by symbol
    --crate <PREFIX>     Select functions by namespace prefix
    --top <N>            Rank and display the top N functions
    --sort <KEY>         insns|filtered|packed-fp|fma|unfused|spills|pressure|vex|legacy|hazards
                        Default: filtered with SIMD/ISA filters, otherwise packed-fp
    --pressure           Show register pressure and spills (implies --top 5 if omitted)
    --by-crate           Aggregate by resolved crate or namespace
    --pdb <PATH>         Use an explicit PDB file
    --dbghelp [PATH]     Resolve remaining symbols with Windows DbgHelp (optional DLL path)
    --dbghelp-no-map     Disable image mapping in DbgHelp
    --dbghelp-fuzzy      Permit fuzzy DbgHelp symbol matching
    --mca               Model the top functions with llvm-mca (implies --top 5)
    --mca-detail <QUERY> Show llvm-mca bottleneck analysis and timeline
    --mca-loop <0xRVA>  Model an exact natural-loop header with --mca or --mca-detail
    --mca-all-loops     Show detail for every modelable loop (requires --mca-detail)
    --mca-dispatch-width <N> Override LLVM's modeled dispatch width (positive integer)
    --mcpu <CPU>        Scheduling model (default: znver2; --cpu alias for hints)
    --llvm-mca <PATH>   Override llvm-mca executable discovery
    --inspect <QUERY>   Inspect a function by #rank, 0xRVA or symbol (alias --asm)
    --fma-obj <PATH>    Override assembly bridge object selection
    --print-asm-cmds    Print copyable commands for displayed functions
    --fast-mode-hint    Include a source rebuild hint, separate from exact RVA replay
    --diff <BASE> <NEW>  Compare two binaries (candidate minus baseline, binary-wide)
                        --sym filters matched/unmatched function rows, not binary totals or gates.
    --sort <KEY>        Diff keys: fma-delta|unfused-delta|packed-fp-delta|spill-delta|insn-delta|pressure-delta
                        Diff default: fma-delta; --top limits text rows, not JSON pairs.

OUTPUT:
    --color <WHEN>      auto|always|never (default: auto). Auto honors NO_COLOR and TERM=dumb.
    --width <COLUMNS>   Override text width (default: stdout terminal, COLUMNS, or 80).
    --expanded         Show full function names, RVAs, and detailed SIMD and FP breakdowns.
    --interactive      Optional native terminal session with paging; requires terminal
                        stdin and stdout. Incompatible with JSON and threshold gates.
    --json              Export structured audit or diff metrics to stdout
                        Single-binary JSON includes top 5 functions unless --top is supplied.
                        JSON takes precedence over matrix, crate rollups, and presentation options.
    --fail-on-unfused <MAX> Fail if binary-wide windowed unfused FMA exceeds MAX
    --fail-on-hazards <MAX> Fail if binary-wide SSE/AVX hazards exceed MAX
                        Diff gates check the candidate, not the signed delta.
    -h, --help          Show audit help.

INTERACTIVE SESSION:
    Up/Down: one line; wheel: three lines; PageUp/PageDown: page; Home/End: boundaries.
    Tab/Shift-Tab: select action; Enter or click a rank/name/metric: open exact binary and RVA.
    / and n/N: search; b/Esc: back; : opens command prompt (Tab completes); Ctrl-P/N: history.
    y: copy full report as plain text; c: copy/print exact replay command.
    Native Windows clipboard when available; CARGO_FMA_OSC52=1 opts in to OSC52.
    CARGO_FMA_CLIPBOARD=0 disables clipboard integration; plain text fallback remains.
    ? : help; q/Ctrl-C: quit. No shell execution from navigation.
    Commands: inspect QUERY, mca-detail QUERY, audit [PATH] [OPTIONS],
              preset pressure|matrix|mca, preset diff BASE NEW, back, help, quit.

EXAMPLES:
    cargo fma audit target/release/my_app.exe
    cargo fma audit my_app --top 10 --pressure --expanded
    cargo fma audit --diff base.exe new.exe --top 10 --sort fma-delta
    cargo fma audit new.exe --json --fail-on-unfused 0 --fail-on-hazards 0
    cargo fma audit my_app --top 10 --mca --interactive
"#;

const OPTIMIZE_HELP: &str = r#"cargo-fma optimize — Fail-closed fixed-address PE64 optimizer for AMD Zen 2

USAGE:
    cargo fma optimize <BINARY> [OPTIONS]

OPTIONS:
    --analyze              Run machine-level IR/CFG/liveness analysis (default)
    --inspect <0xRVA>      Inspect a single function by hexadecimal RVA
    --passes <CSV>         Comma-separated pass list (e.g. sse_to_vex,zeroing,addressing)
    --mode <strict|contract> Semantic mode (default: strict; FMA requires contract)
    --cpu <CPU>            Target CPU model (default: znver2)
    --top <N>              Number of top functions to display (default: 10)
    --json                 Emit structured JSON report or apply manifest
    --verify               Verify candidate transformations before emitting plan
    --plan <PATH>          Write serialized TransformPlan JSON to PATH
    --apply <PLAN|auto>    Apply verified TransformPlan (or auto-plan) to --output
    --output <PATH>        Output PE64 path (never overwrites input in-place)
    --mca                  Cross-check candidates with llvm-mca when available
    --profile <PATH>       Load zen2top.exe JSON report or normalized ProfileData JSON
    --budget <MS>          Time budget in milliseconds for search/superopt
    -h, --help             Show optimize help.
"#;

const BASH_COMPLETIONS: &str = r###"# cargo-fma completion (Bash). Source this generated script.
# Preserve an existing function-based Cargo completion for other subcommands.
_cargo_fma_previous_spec=$(complete -p cargo 2>/dev/null || :)
if [[ $_cargo_fma_previous_spec =~ -F[[:space:]]+([a-zA-Z0-9_.:-]+) ]] &&
   [[ ${BASH_REMATCH[1]} != _cargo_fma_complete ]]; then
    _cargo_fma_previous=${BASH_REMATCH[1]}
fi
unset _cargo_fma_previous_spec
_cargo_fma_complete() {
    local start=1 word i candidate trim='' logical='' pending=0
    local -a words=() invoke=(cargo-fma)
    COMPREPLY=()
    if [[ ${COMP_WORDS[0]##*/} == cargo || ${COMP_WORDS[0]##*/} == cargo.exe ]]; then
        if [[ ${COMP_WORDS[1]-} != fma || $COMP_CWORD -lt 2 ]]; then
            if [[ -n ${_cargo_fma_previous-} ]] && declare -F "$_cargo_fma_previous" >/dev/null; then
                "$_cargo_fma_previous" "$@"
            elif (( COMP_CWORD == 1 )) && [[ fma == "${COMP_WORDS[1]-}"* ]]; then
                COMPREPLY=(fma)
            fi
            return
        fi
        start=2
        invoke=("${COMP_WORDS[0]}" fma)
    else
        invoke=("${COMP_WORDS[0]}")
    fi
    # Bash splits = and : by default, even within native option/path tokens.
    # Rejoin these word breaks for the backend and return just the suffix
    # readline is replacing. Never evaluate candidate strings as shell code.
    for ((i=start; i<=COMP_CWORD; i++)); do
        word=${COMP_WORDS[i]-}
        if [[ $word == = || $word == : ]] && (( ${#words[@]} > 0 )); then
            logical=${words[${#words[@]}-1]}$word
            words[${#words[@]}-1]=$logical
            pending=1
            if (( i == COMP_CWORD )); then trim=$logical; fi
        elif (( pending )); then
            if (( i == COMP_CWORD )); then trim=$logical; fi
            words[${#words[@]}-1]+=$word
            pending=0
        else
            words+=("$word")
        fi
    done
    while IFS= read -r candidate; do
        candidate=${candidate%$'\r'}
        [[ -n $candidate ]] || continue
        if [[ -n $trim ]]; then
            [[ $candidate == "$trim"* ]] || continue
            candidate=${candidate#"$trim"}
        fi
        COMPREPLY+=("$candidate")
    done < <("${invoke[@]}" __complete "${words[@]}" 2>/dev/null)
    compopt -o filenames 2>/dev/null || :
}
complete -o default -F _cargo_fma_complete cargo-fma cargo-fma.exe cargo cargo.exe
"###;

const POWERSHELL_COMPLETIONS: &str = r###"# cargo-fma completion (PowerShell). Dot-source this generated script.
$CargoFmaCompleter = {
    param($wordToComplete, $commandAst, $cursorPosition)
    $elements = @($commandAst.CommandElements)
    if ($elements.Count -eq 0) { return }
    $exe = $elements[0].Value
    if (-not $exe) { return }
    $isCargo = [IO.Path]::GetFileNameWithoutExtension($exe) -ieq 'cargo'
    $words = [System.Collections.Generic.List[string]]::new()
    foreach ($element in ($elements | Select-Object -Skip 1)) {
        if ($element.Extent.StartOffset -ge $cursorPosition) { break }
        if ($element -is [System.Management.Automation.Language.StringConstantExpressionAst] -or
            ($element -is [System.Management.Automation.Language.ExpandableStringExpressionAst] -and
             $element.NestedExpressions.Count -eq 0)) {
            $value = $element.Value
        } elseif ($element -is [System.Management.Automation.Language.CommandParameterAst] -or
                  $element -is [System.Management.Automation.Language.ConstantExpressionAst]) {
            $value = $element.Extent.Text
        } else {
            # Dynamic arguments are not evaluated by a completer.
            return
        }
        if ($element.Extent.EndOffset -gt $cursorPosition) {
            $value = $wordToComplete.Trim("'").Trim('"')
        }
        $words.Add([string]$value)
    }
    if ($isCargo) {
        if ($words.Count -eq 0 -or $words[0] -cne 'fma') { return }
        $words.RemoveAt(0)
    }
    $invokeArgs = @('__complete')
    if ([string]::IsNullOrEmpty($wordToComplete)) {
        # Windows PowerShell's legacy native argv conversion drops empty args.
        $invokeArgs += '--empty-prefix'
    }
    $invokeArgs += $words.ToArray()
    if ($isCargo) { $invokeArgs = @('fma') + $invokeArgs }
    & $exe @invokeArgs 2>$null | ForEach-Object {
        $candidate = [string]$_
        if (-not $candidate) { return }
        $replacement = $candidate
        if ($candidate -notmatch '^[a-zA-Z0-9_./:=,+\\-]+$') {
            $replacement = "'" + ($candidate -replace "['‘’‚‛]", '$0$0') + "'"
        }
        [System.Management.Automation.CompletionResult]::new(
            $replacement, $candidate, 'ParameterValue', $candidate)
    }
}
Register-ArgumentCompleter -Native -CommandName cargo-fma,cargo-fma.exe,cargo,cargo.exe -ScriptBlock $CargoFmaCompleter
"###;

fn emit_completions(args: &[String]) -> Result<(), String> {
    match args {
        [shell] if shell == "bash" => print_help(BASH_COMPLETIONS),
        [shell] if shell == "powershell" => print_help(POWERSHELL_COMPLETIONS),
        _ => Err("usage: cargo fma completions bash|powershell".into()),
    }
}

fn complete_arguments(args: &[String]) -> Result<(), String> {
    let mut args = args.to_vec();
    if args.first().is_some_and(|arg| arg == "--empty-prefix") {
        args.remove(0);
        args.push(String::new());
    }
    let candidates = if args.len() <= 1 {
        let prefix = args.first().map_or("", String::as_str);
        [
            "audit",
            "optimize",
            "fast",
            "contract",
            "nuclear",
            "completions",
            "help",
        ]
        .into_iter()
        .filter(|arg| arg.starts_with(prefix))
        .map(str::to_owned)
        .collect()
    } else if args[0] == "completions" && args.len() == 2 {
        ["bash", "powershell"]
            .into_iter()
            .filter(|arg| arg.starts_with(&args[1]))
            .map(str::to_owned)
            .collect()
    } else {
        audit::complete_cli(&args)
    };
    let mut text = String::new();
    for candidate in candidates {
        if !candidate.is_empty() && !audit::presentation::has_terminal_controls(&candidate) {
            use std::fmt::Write as _;
            let _ = writeln!(text, "{candidate}");
        }
    }
    print_help(&text)
}

fn print_help(text: &str) -> Result<(), String> {
    audit::presentation::write_output(std::io::stdout().lock(), text, Ok(()))
}

fn rustc_sysroot_and_host() -> Result<(PathBuf, String), String> {
    let sysroot_out = Command::new("rustc")
        .args(["--print", "sysroot"])
        .output()
        .map_err(|e| format!("failed to run rustc --print sysroot: {e}"))?;
    if !sysroot_out.status.success() {
        return Err("rustc --print sysroot failed".into());
    }
    let sysroot = PathBuf::from(String::from_utf8_lossy(&sysroot_out.stdout).trim());

    let vv_out = Command::new("rustc")
        .arg("-vV")
        .output()
        .map_err(|e| format!("failed to run rustc -vV: {e}"))?;
    let vv = String::from_utf8_lossy(&vv_out.stdout);
    let host = vv
        .lines()
        .find_map(|l| l.strip_prefix("host: ").map(|s| s.trim().to_string()))
        .ok_or("could not parse host triple from rustc -vV")?;

    Ok((sysroot, host))
}

fn build_encoded_rustflags(extra: &[String]) -> String {
    let mut flags: Vec<String> = Vec::new();
    if let Ok(enc) = env::var("CARGO_ENCODED_RUSTFLAGS") {
        if !enc.is_empty() {
            flags.extend(enc.split('\x1f').map(String::from));
        }
    } else if let Ok(raw) = env::var("RUSTFLAGS") {
        flags.extend(raw.split_whitespace().map(String::from));
    }
    flags.extend(extra.iter().cloned());
    flags.join("\x1f")
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BuildMode {
    Fast,
    Contract,
    Nuclear,
}

fn run_build(mode: BuildMode, args: &[String]) -> Result<(), String> {
    let (sysroot, host) = rustc_sysroot_and_host()?;

    let mut cpu = "x86-64-v3".to_string();
    let mut profile: Option<String> = None;
    let mut full_fast_math = false;
    let mut real_linker: Option<String> = None;
    let mut strip_debug = true;
    let mut keep_temps = false;
    let mut audit_path: Option<PathBuf> = None;
    let mut audit_top: Option<usize> = None;
    let mut audit_mca = false;
    let mut cargo_args: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--" => {
                cargo_args.extend_from_slice(&args[i + 1..]);
                break;
            }
            "--cpu" => {
                i += 1;
                cpu = args.get(i).ok_or("--cpu requires a value")?.clone();
            }
            "--profile" => {
                i += 1;
                profile = Some(args.get(i).ok_or("--profile requires a value")?.clone());
            }
            "--fast-math" => full_fast_math = true,
            "--linker" => {
                i += 1;
                real_linker = Some(args.get(i).ok_or("--linker requires a value")?.clone());
            }
            "--keep-debug" => strip_debug = false,
            "--keep-temps" => keep_temps = true,
            "--audit" => {
                i += 1;
                audit_path = Some(PathBuf::from(args.get(i).ok_or("--audit requires a path")?));
            }
            "--audit-top" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or("--audit-top requires a positive integer")?;
                audit_top = Some(
                    value
                        .parse::<usize>()
                        .ok()
                        .filter(|n| *n > 0)
                        .ok_or("--audit-top requires a positive integer")?,
                );
            }
            "--audit-mca" => audit_mca = true,
            "-h" | "--help" => {
                return print_help(GENERAL_HELP);
            }
            other => {
                // Forward unrecognized cargo flags directly (e.g. -p, --bin, --features, --target-dir)
                cargo_args.push(other.to_string());
            }
        }
        i += 1;
    }

    if audit_path.is_none() && (audit_top.is_some() || audit_mca) {
        return Err("--audit-top and --audit-mca require --audit <PATH>".into());
    }

    // Check if user already passed --release or --profile in cargo_args
    let mut profile_in_cargo: Option<String> = None;
    let mut idx = 0;
    while idx < cargo_args.len() {
        if cargo_args[idx] == "--profile" {
            if let Some(p) = cargo_args.get(idx + 1) {
                profile_in_cargo = Some(p.clone());
            }
            idx += 2;
            continue;
        } else if let Some(p) = cargo_args[idx].strip_prefix("--profile=") {
            profile_in_cargo = Some(p.to_string());
        } else if cargo_args[idx] == "--release" && profile_in_cargo.is_none() {
            profile_in_cargo = Some("release".to_string());
        }
        idx += 1;
    }

    let has_profile_in_cargo = profile_in_cargo.is_some();
    let effective_profile = profile
        .clone()
        .or(profile_in_cargo)
        .unwrap_or_else(|| "release".to_string());

    let encoded_rustflags = build_encoded_rustflags(&[
        "-C".into(),
        format!("target-cpu={cpu}"),
        "-C".into(),
        "llvm-args=-fp-contract=fast".into(),
    ]);

    let mut cmd = Command::new("cargo");
    match mode {
        BuildMode::Fast => {
            cmd.arg("build");
            if let Some(ref p) = profile {
                cmd.args(["--profile", p]);
            } else if !has_profile_in_cargo {
                cmd.arg("--release");
            }
            cmd.args(&cargo_args);
            cmd.env("CARGO_ENCODED_RUSTFLAGS", &encoded_rustflags);
            cmd.env_remove("RUSTFLAGS");

            eprintln!(
                "[cargo-fma] Mode: fast (-C target-cpu={cpu} -C llvm-args=-fp-contract=fast)"
            );
        }
        BuildMode::Contract | BuildMode::Nuclear => {
            // Verify rustup llvm-tools exist up front before spending time compiling!
            ir::find_llvm_tool(&sysroot, &host, "opt")?;
            ir::find_llvm_tool(&sysroot, &host, "llvm-dis")?;
            ir::find_llvm_tool(&sysroot, &host, "llc")?;

            let self_exe =
                env::current_exe().map_err(|e| format!("cannot locate cargo-fma binary: {e}"))?;

            let ir_flags = match (mode, full_fast_math) {
                (BuildMode::Contract, _) => "contract",
                (BuildMode::Nuclear, false) => "reassoc,contract",
                (BuildMode::Nuclear, true) => "fast",
                _ => unreachable!(),
            };

            cmd.arg("rustc");
            if let Some(ref p) = profile {
                cmd.args(["--profile", p]);
            } else if !has_profile_in_cargo {
                cmd.arg("--release");
            }
            // Force Fat LTO + CGU=1 across the whole crate graph so rustc embeds bitcode and produces one merged LTO module
            cmd.args([
                "--config",
                &format!("profile.{effective_profile}.lto=\"fat\""),
                "--config",
                &format!("profile.{effective_profile}.codegen-units=1"),
            ]);
            cmd.args(&cargo_args);
            cmd.arg("--");
            cmd.args(["-C", "save-temps"]);
            cmd.args(["-C", &format!("linker={}", self_exe.display())]);
            if cfg!(windows) && host.contains("msvc") {
                cmd.args(["-C", "linker-flavor=msvc"]);
            }

            cmd.env("CARGO_ENCODED_RUSTFLAGS", &encoded_rustflags);
            cmd.env_remove("RUSTFLAGS");
            cmd.env("CARGO_FMA_WRAPPER", "1");
            cmd.env("CARGO_FMA_SYSROOT", &sysroot);
            cmd.env("CARGO_FMA_HOST", &host);
            cmd.env("CARGO_FMA_CPU", &cpu);
            cmd.env("CARGO_FMA_FLAGS", ir_flags);
            cmd.env("CARGO_FMA_STRIP_DEBUG", if strip_debug { "1" } else { "0" });
            cmd.env("CARGO_FMA_KEEP_TEMPS", if keep_temps { "1" } else { "0" });
            if let Some(rl) = real_linker {
                cmd.env("CARGO_FMA_REAL_LINKER", rl);
            }

            eprintln!(
                "[cargo-fma] Mode: {} (cpu={cpu}, IR flags=[{ir_flags}], Fat LTO via linker wrapper)",
                if mode == BuildMode::Contract {
                    "contract"
                } else {
                    "nuclear"
                }
            );
        }
    }

    let status = cmd
        .status()
        .map_err(|e| format!("failed to run cargo: {e}"))?;
    if !status.success() {
        return Err(format!("cargo exited with {status}"));
    }

    if let Some(bin) = audit_path {
        if audit_top.is_none() && !audit_mca {
            audit::run_default(&bin)?;
        } else {
            let mut args = Vec::new();
            if let Some(top) = audit_top {
                args.extend(["--top".to_owned(), top.to_string()]);
            }
            if audit_mca {
                args.push("--mca".to_owned());
            }
            // Treat the audit target as a literal path, even if it starts with '-'.
            args.extend(["--".to_owned(), bin.to_string_lossy().into_owned()]);
            audit::run_cli(&args)?;
        }
    }

    Ok(())
}

fn main() -> ExitCode {
    // Transparent linker wrapper mode (invoked by rustc during `cargo fma nuclear` / `contract`)
    if env::var("CARGO_FMA_WRAPPER").as_deref() == Ok("1") {
        return linker::run_linker_wrapper();
    }

    let mut args: Vec<String> = env::args().skip(1).collect();
    // When invoked as `cargo fma ...`, Cargo passes `"fma"` as argv[1].
    if args.first().map(String::as_str) == Some("fma") {
        args.remove(0);
    }

    if matches!(args.first().map(String::as_str), Some("-V" | "--version")) {
        println!("cargo-fma {}", env!("CARGO_PKG_VERSION"));
        return ExitCode::SUCCESS;
    }

    let res = match args.split_first().map(|(sub, rest)| (sub.as_str(), rest)) {
        None | Some(("-h" | "--help" | "help", _)) => print_help(GENERAL_HELP),
        Some(("fast", rest)) => run_build(BuildMode::Fast, rest),
        Some(("contract", rest)) => run_build(BuildMode::Contract, rest),
        Some(("nuclear", rest)) => run_build(BuildMode::Nuclear, rest),
        Some(("completions", rest)) => emit_completions(rest),
        Some(("__complete", rest)) => complete_arguments(rest),
        Some(("audit", rest)) => {
            if rest
                .iter()
                .take_while(|arg| arg.as_str() != "--")
                .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
            {
                print_help(AUDIT_HELP)
            } else {
                audit::run_cli(rest)
            }
        }
        Some(("optimize", rest)) => {
            if rest
                .iter()
                .take_while(|arg| arg.as_str() != "--")
                .any(|arg| matches!(arg.as_str(), "-h" | "--help"))
            {
                print_help(OPTIMIZE_HELP)
            } else {
                optimize::run_cli(rest)
            }
        }
        Some((other, _)) => Err(format!(
            "unknown subcommand '{other}'. Run `cargo fma --help`."
        )),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(
                std::io::stderr().lock(),
                "error: {}",
                audit::presentation::safe_block(&e)
            );
            ExitCode::FAILURE
        }
    }
}
