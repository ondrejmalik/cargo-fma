//! Semantic audit text and terminal presentation.
use std::borrow::Cow;
use std::ffi::OsStr;
use std::fmt::{self, Write as _};
use std::io::{self, IsTerminal};
use std::path::Path;

const FALLBACK_WIDTH: usize = 80;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ColorChoice {
    #[default]
    Auto,
    Always,
    Never,
}

impl ColorChoice {
    pub(crate) fn for_stdout(self, json: bool) -> bool {
        self.enabled(
            json,
            io::stdout().is_terminal(),
            std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty()),
            std::env::var_os("TERM").as_deref() == Some(OsStr::new("dumb")),
        )
    }

    fn enabled(self, json: bool, terminal: bool, no_color: bool, dumb: bool) -> bool {
        !json
            && match self {
                Self::Always => true,
                Self::Never => false,
                Self::Auto => terminal && !no_color && !dumb,
            }
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout {
    pub(crate) width: usize,
    pub(crate) expanded: bool,
}

impl Layout {
    pub(crate) fn for_stdout(explicit: Option<usize>, expanded: bool) -> Self {
        let columns = std::env::var("COLUMNS").ok();
        // A pipe/redirect must not consult the terminal attached to stdin.
        // Explicit width wins; otherwise use the actual stdout terminal.
        let terminal = if explicit.is_none() && io::stdout().is_terminal() {
            stdout_terminal_size().map(|(cols, _)| usize::from(cols))
        } else {
            None
        };
        Self::from_widths(explicit, terminal, columns.as_deref(), expanded)
    }

    pub(crate) fn from_widths(
        explicit: Option<usize>,
        terminal: Option<usize>,
        columns: Option<&str>,
        expanded: bool,
    ) -> Self {
        let width = explicit
            .filter(|&n| n > 0)
            .or_else(|| terminal.filter(|&n| n > 0))
            .or_else(|| columns?.parse().ok().filter(|&n| n > 0))
            .unwrap_or(FALLBACK_WIDTH);
        Self { width, expanded }
    }
}

#[cfg(unix)]
fn terminal_size_for(fd: impl std::os::fd::AsFd) -> Option<(u16, u16)> {
    let size = rustix::termios::tcgetwinsize(fd).ok()?;
    (size.ws_col != 0 && size.ws_row != 0).then_some((size.ws_col, size.ws_row))
}

pub(super) fn stdout_terminal_size() -> Option<(u16, u16)> {
    if !io::stdout().is_terminal() {
        return None;
    }
    #[cfg(unix)]
    {
        terminal_size_for(io::stdout())
    }
    #[cfg(not(unix))]
    {
        crossterm::terminal::size().ok()
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Style {
    #[default]
    Plain,
    Heading,
    Label,
    Muted,
    Emphasis,
    Positive,
    Warning,
    Negative,
    Inferred,
}

impl Style {
    pub(crate) fn sgr(self, actionable: bool) -> &'static str {
        match (self, actionable) {
            (Self::Plain, false) => "",
            (Self::Plain, true) => "\x1b[4m",
            (Self::Heading, _) => "\x1b[1;34m",
            (Self::Label, _) => "\x1b[1;36m",
            (Self::Muted, _) => "\x1b[2m",
            (Self::Emphasis, false) => "\x1b[1m",
            (Self::Emphasis, true) => "\x1b[1;4m",
            (Self::Positive, _) => "\x1b[32m",
            (Self::Warning, _) => "\x1b[33m",
            (Self::Negative, _) => "\x1b[31m",
            (Self::Inferred, false) => "\x1b[35m",
            (Self::Inferred, true) => "\x1b[4;35m",
        }
    }
}

/// Keep the original path and full-width RVA for replay, independent of how
/// the name is displayed or how the functions were ranked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FunctionTarget<'a> {
    pub(crate) binary: &'a Path,
    pub(crate) rva: u64,
}

impl<'a> FunctionTarget<'a> {
    pub(crate) fn from_va(binary: &'a Path, start_va: u64, image_base: u64) -> Option<Self> {
        Some(Self {
            binary,
            rva: start_va.checked_sub(image_base)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActionTarget<'a> {
    Inspect(FunctionTarget<'a>),
    McaDetail {
        function: FunctionTarget<'a>,
        mcpu: &'a str,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Span<'a> {
    pub(crate) text: &'a str,
    pub(crate) style: Style,
    pub(crate) action: Option<ActionTarget<'a>>,
}

/// Keep text contiguous for plain output. Only styled or actionable runs
/// need metadata, and the same runs are available to non-ANSI consumers.
#[derive(Default)]
pub(crate) struct Document<'a> {
    text: String,
    marks: Vec<Mark<'a>>,
}

struct Mark<'a> {
    range: std::ops::Range<usize>,
    style: Style,
    action: Option<ActionTarget<'a>>,
}

impl<'a> Document<'a> {
    pub(crate) fn append(&mut self, mut other: Self) {
        let offset = self.text.len();
        self.text.push_str(&other.text);
        for mark in &mut other.marks {
            mark.range.start += offset;
            mark.range.end += offset;
        }
        self.marks.append(&mut other.marks);
    }

    /// Append trusted text. Escape external values before formatting them
    /// into a span.
    pub(crate) fn span(
        &mut self,
        style: Style,
        action: Option<ActionTarget<'a>>,
        text: fmt::Arguments<'_>,
    ) {
        let start = self.text.len();
        let _ = self.text.write_fmt(text);
        let end = self.text.len();
        if start != end && (style != Style::Plain || action.is_some()) {
            self.marks.push(Mark {
                range: start..end,
                style,
                action,
            });
        }
    }

    pub(crate) fn spans(&self) -> impl Iterator<Item = Span<'_>> {
        let plain = |text| Span {
            text,
            style: Style::Plain,
            action: None,
        };
        let mut end = 0;
        let tail = self.marks.last().map_or(0, |mark| mark.range.end);
        self.marks
            .iter()
            .flat_map(move |mark| {
                let gap = plain(&self.text[end..mark.range.start]);
                end = mark.range.end;
                [
                    gap,
                    Span {
                        text: &self.text[mark.range.clone()],
                        style: mark.style,
                        action: mark.action,
                    },
                ]
            })
            .chain(std::iter::once(plain(&self.text[tail..])))
            .filter(|span| !span.text.is_empty())
    }

    pub(crate) fn wrapped_line(&mut self, style: Style, width: usize, indent: usize, text: &str) {
        self.wrapped_span(style, None, width, indent, 0, text);
        let _ = self.write_char('\n');
    }

    /// Append to a line with `used` visible cells, then return the last line's
    /// occupied width. Only the original text carries a style or action.
    pub(crate) fn wrapped_span(
        &mut self,
        style: Style,
        action: Option<ActionTarget<'a>>,
        width: usize,
        indent: usize,
        mut used: usize,
        mut text: &str,
    ) -> usize {
        let indent = indent.min(width.saturating_sub(2));
        let text_cells = text_width(text);
        if text_cells <= width.saturating_sub(used) {
            self.span(style, action, format_args!("{text}"));
            return used + text_cells;
        }

        while !text.is_empty() {
            let mut cells = used;
            let mut word_seen = false;
            let mut space = None;
            let mut end = text.len();
            for (unit, unit_cells) in display_units(text) {
                let next = cells + unit_cells;
                let whitespace = text[unit.start..].starts_with(char::is_whitespace);
                if next > width {
                    (end, cells) = if whitespace {
                        (unit.start, cells)
                    } else {
                        space.unwrap_or((unit.start, cells))
                    };
                    break;
                }
                cells = next;
                if whitespace && word_seen {
                    space = Some((unit.end, cells));
                }
                word_seen |= !whitespace;
            }
            if end == 0
                && used == indent
                && let Some((unit, unit_cells)) = display_units(text).next()
            {
                // A glyph wider than the whole terminal still needs a line.
                end = unit.end;
                cells += unit_cells;
            }
            let (fragment, rest) = text.split_at(end);
            self.span(style, action, format_args!("{fragment}"));
            if rest.is_empty() {
                return cells;
            }
            let _ = write!(self, "\n{:indent$}", "");
            used = indent;
            text = rest;
        }
        used
    }

    pub(crate) fn into_text(self, color: bool) -> String {
        if !color {
            return self.text;
        }
        let mut text = String::with_capacity(self.text.len());
        for span in self.spans() {
            let sgr = span.style.sgr(span.action.is_some());
            text.push_str(sgr);
            text.push_str(span.text);
            if !sgr.is_empty() {
                text.push_str("\x1b[0m");
            }
        }
        text
    }
}

impl fmt::Write for Document<'_> {
    fn write_str(&mut self, text: &str) -> fmt::Result {
        self.text.write_str(text)
    }
}

fn terminal_control(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061c}' | '\u{200e}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}'
        )
}

pub(crate) fn has_terminal_controls(text: &str) -> bool {
    text.chars().any(terminal_control)
}

fn escape_controls(text: &str, allow_newline: bool) -> Cow<'_, str> {
    let escape = |ch| terminal_control(ch) && !(allow_newline && ch == '\n');
    let Some((first, _)) = text.char_indices().find(|&(_, ch)| escape(ch)) else {
        return Cow::Borrowed(text);
    };
    let mut safe = String::with_capacity(text.len());
    safe.push_str(&text[..first]);
    for ch in text[first..].chars() {
        if escape(ch) {
            safe.extend(ch.escape_default());
        } else {
            safe.push(ch);
        }
    }
    Cow::Owned(safe)
}

pub(crate) fn safe_inline(text: &str) -> Cow<'_, str> {
    escape_controls(text, false)
}

/// Preserve line structure in legacy formatters and tool results.
pub(crate) fn safe_block(text: &str) -> Cow<'_, str> {
    escape_controls(text, true)
}

pub(crate) fn safe_legacy_output(text: String, preserve_newlines: bool) -> String {
    match escape_controls(&text, preserve_newlines) {
        Cow::Borrowed(_) => text,
        Cow::Owned(safe) => safe,
    }
}

/// JSON already escapes ASCII C0 controls in strings. Escape any remaining
/// terminal controls with JSON's Unicode escapes to retain the original value.
pub(crate) fn safe_json(json: String) -> String {
    let escape = |ch| ch != '\n' && terminal_control(ch);
    let Some((first, _)) = json.char_indices().find(|&(_, ch)| escape(ch)) else {
        return json;
    };
    let mut safe = String::with_capacity(json.len());
    safe.push_str(&json[..first]);
    for ch in json[first..].chars() {
        if escape(ch) {
            for unit in ch.encode_utf16(&mut [0; 2]) {
                let _ = write!(safe, "\\u{unit:04x}");
            }
        } else {
            safe.push(ch);
        }
    }
    safe
}

// Terminal cell estimates for common combining marks, East Asian wide
// characters and default emoji presentation, including BMP emoji.
fn char_width(ch: char) -> usize {
    match ch {
        '\u{0300}'..='\u{036f}' | '\u{200d}' | '\u{20e3}' | '\u{fe00}'..='\u{fe0f}' => 0,
        '\u{1100}'..='\u{115f}'
        | '\u{231a}'..='\u{231b}'
        | '\u{23e9}'..='\u{23ec}'
        | '\u{23f0}'
        | '\u{23f3}'
        | '\u{25fd}'..='\u{25fe}'
        | '\u{2614}'..='\u{2615}'
        | '\u{2648}'..='\u{2653}'
        | '\u{267f}'
        | '\u{2693}'
        | '\u{26a1}'
        | '\u{26aa}'..='\u{26ab}'
        | '\u{26bd}'..='\u{26be}'
        | '\u{26c4}'..='\u{26c5}'
        | '\u{26ce}'
        | '\u{26d4}'
        | '\u{26ea}'
        | '\u{26f2}'..='\u{26f3}'
        | '\u{26f5}'
        | '\u{26fa}'
        | '\u{26fd}'
        | '\u{2705}'
        | '\u{270a}'..='\u{270b}'
        | '\u{2728}'
        | '\u{274c}'
        | '\u{274e}'
        | '\u{2753}'..='\u{2755}'
        | '\u{2757}'
        | '\u{2795}'..='\u{2797}'
        | '\u{27b0}'
        | '\u{27bf}'
        | '\u{2b1b}'..='\u{2b1c}'
        | '\u{2b50}'
        | '\u{2b55}'
        | '\u{2e80}'..='\u{a4cf}'
        | '\u{ac00}'..='\u{d7a3}'
        | '\u{f900}'..='\u{faff}'
        | '\u{fe10}'..='\u{fe6f}'
        | '\u{ff01}'..='\u{ff60}'
        | '\u{ffe0}'..='\u{ffe6}'
        | '\u{16fe0}'..='\u{18dff}'
        | '\u{1aff0}'..='\u{1b2ff}'
        | '\u{1f004}'
        | '\u{1f0cf}'
        | '\u{1f18e}'
        | '\u{1f191}'..='\u{1f19a}'
        | '\u{1f1e6}'..='\u{1f251}'
        | '\u{1f300}'..='\u{1faff}'
        | '\u{20000}'..='\u{3fffd}' => 2,
        _ => 1,
    }
}

// Keep combining marks and variation selectors with their base when slicing.
pub(crate) fn display_units(
    text: &str,
) -> impl Iterator<Item = (std::ops::Range<usize>, usize)> + '_ {
    let mut chars = text.char_indices().peekable();
    std::iter::from_fn(move || {
        let (start, ch) = chars.next()?;
        let mut cells = char_width(ch);
        while let Some(&(_, mark)) = chars.peek() {
            if char_width(mark) != 0 {
                break;
            }
            if matches!(mark, '\u{fe0f}' | '\u{20e3}') {
                cells = cells.max(2);
            }
            chars.next();
        }
        let end = chars.peek().map_or(text.len(), |&(i, _)| i);
        Some((start..end, cells))
    })
}

pub(crate) fn text_width(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        display_units(text).map(|(_, cells)| cells).sum()
    }
}

pub(crate) fn truncate_middle(text: &str, width: usize) -> Cow<'_, str> {
    let cells = text_width(text);
    if cells <= width {
        return Cow::Borrowed(text);
    }
    if width <= 3 {
        return Cow::Borrowed(&"..."[..width]);
    }
    let head_budget = (width - 3) / 2;
    let tail_budget = width - 3 - head_budget;
    let mut head = 0;
    let mut tail = text.len();
    let mut prefix = 0;
    for (unit, unit_cells) in display_units(text) {
        if cells - prefix <= tail_budget {
            tail = unit.start;
            break;
        }
        prefix += unit_cells;
        if prefix <= head_budget {
            head = unit.end;
        }
    }
    Cow::Owned(format!("{}...{}", &text[..head], &text[tail..]))
}

pub(crate) fn write_output(
    mut out: impl io::Write,
    text: &str,
    gate: Result<(), String>,
) -> Result<(), String> {
    match out.write_all(text.as_bytes()).and_then(|()| out.flush()) {
        Ok(()) => gate,
        Err(error) if error.kind() == io::ErrorKind::BrokenPipe => gate,
        Err(error) => {
            let output = format!("could not write stdout: {error}");
            Err(match gate {
                Ok(()) => output,
                Err(gate) => format!("{gate}; {output}"),
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn terminal_color_uses_explicit_choices_and_keeps_json_plain() {
        assert!(ColorChoice::Auto.enabled(false, true, false, false));
        assert!(!ColorChoice::Auto.enabled(false, false, false, false));
        assert!(!ColorChoice::Auto.enabled(false, true, true, false));
        assert!(!ColorChoice::Auto.enabled(false, true, false, true));
        assert!(ColorChoice::Always.enabled(false, false, true, true));
        assert!(!ColorChoice::Never.enabled(false, true, false, false));
        assert!(!ColorChoice::Always.enabled(true, true, false, false));
    }

    #[test]
    fn layout_prefers_explicit_width_and_rejects_unusable_fallbacks() {
        let width =
            |explicit, terminal, columns| Layout::from_widths(explicit, terminal, columns, true);
        assert_eq!(width(Some(42), Some(90), Some("110")).width, 42);
        assert_eq!(width(None, Some(90), Some("110")).width, 90);
        assert_eq!(width(None, None, Some("110")).width, 110);
        for columns in [None, Some(""), Some("0"), Some("not a number")] {
            assert_eq!(width(None, Some(0), columns).width, FALLBACK_WIDTH);
        }
        assert!(width(None, None, None).expanded);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn terminal_size_is_specific_to_the_requested_pty() {
        use rustix::fs::{Mode, OFlags, open};
        use rustix::pty::{OpenptFlags, grantpt, openpt, ptsname, unlockpt};
        use rustix::termios::{Winsize, tcsetwinsize};
        let make_terminal = |cols, rows| {
            let master = openpt(OpenptFlags::RDWR | OpenptFlags::NOCTTY).unwrap();
            grantpt(&master).unwrap();
            unlockpt(&master).unwrap();
            let name = ptsname(&master, Vec::new()).unwrap();
            let slave = open(
                name.as_c_str(),
                OFlags::RDWR | OFlags::NOCTTY,
                Mode::empty(),
            )
            .unwrap();
            tcsetwinsize(
                &slave,
                Winsize {
                    ws_col: cols,
                    ws_row: rows,
                    ws_xpixel: 0,
                    ws_ypixel: 0,
                },
            )
            .unwrap();
            (master, slave)
        };
        let (_input_master, input) = make_terminal(43, 19);
        let (_output_master, output) = make_terminal(119, 31);
        assert_eq!(terminal_size_for(&input), Some((43, 19)));
        assert_eq!(terminal_size_for(&output), Some((119, 31)));
        let width = Layout::from_widths(
            None,
            terminal_size_for(&output).map(|s| usize::from(s.0)),
            Some("80"),
            false,
        );
        assert_eq!(width.width, 119);
    }

    #[test]
    fn styles_preserve_plain_text_and_escape_untrusted_controls() {
        let make_document = || {
            let mut out = Document::default();
            let safe = safe_inline("界\u{1b}[2J\r\n\t\u{9b}4m\u{202e}");
            let _ = out.write_str("before ");
            out.span(Style::Heading, None, format_args!("{safe}"));
            let _ = out.write_str(" after\n");
            out
        };
        let plain = make_document().into_text(false);
        let styled = make_document().into_text(true);
        assert_eq!(
            plain,
            "before 界\\u{1b}[2J\\r\\n\\t\\u{9b}4m\\u{202e} after\n"
        );
        assert_eq!(
            styled.replace("\x1b[1;34m", "").replace("\x1b[0m", ""),
            plain
        );
        assert_eq!(text_width("界e\u{301}"), 3);
        assert_eq!(text_width("✈️8️⃣⌚️"), 6);
        let short = truncate_middle("界界界abcdef", 9);
        assert!(short.starts_with("界") && short.ends_with("def"));
        assert!(text_width(&short) <= 9);
        assert_eq!(safe_legacy_output("one\ntwo\r".into(), true), "one\ntwo\\r");
        assert_eq!(
            safe_legacy_output("one\ntwo\r".into(), false),
            "one\\ntwo\\r"
        );
    }

    #[test]
    fn json_escapes_terminal_controls_without_changing_values() {
        let value = "target\u{1b}[2J\r\n\u{9b}4m\u{7f}\u{202e}";
        let json = safe_json(serde_json::to_string_pretty(&[value]).unwrap());
        assert!(json.contains(r"\u009b") && json.contains(r"\u202e"));
        assert!(!json.contains(['\u{1b}', '\u{9b}', '\u{7f}', '\u{202e}']));
        assert_eq!(serde_json::from_str::<Vec<String>>(&json).unwrap(), [value]);
    }

    #[test]
    fn broken_pipe_preserves_gate_failure_on_write_and_flush() {
        struct Failure {
            on_flush: bool,
            kind: io::ErrorKind,
        }

        impl io::Write for Failure {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.on_flush {
                    Ok(buf.len())
                } else {
                    Err(self.kind.into())
                }
            }

            fn flush(&mut self) -> io::Result<()> {
                if self.on_flush {
                    Err(self.kind.into())
                } else {
                    Ok(())
                }
            }
        }

        for on_flush in [false, true] {
            let closed = || Failure {
                on_flush,
                kind: io::ErrorKind::BrokenPipe,
            };
            assert_eq!(write_output(closed(), "report\n", Ok(())), Ok(()));
            let gate = Err("--fail-on-unfused exceeded".to_owned());
            assert_eq!(write_output(closed(), "report\n", gate.clone()), gate);
        }
        let failed = Failure {
            on_flush: false,
            kind: io::ErrorKind::PermissionDenied,
        };
        let error = write_output(failed, "report\n", Err("gate failed".into())).unwrap_err();
        assert!(error.contains("gate failed") && error.contains("could not write stdout"));
    }
}
