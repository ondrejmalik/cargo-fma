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
        Self::from_widths(explicit, None, columns.as_deref(), expanded)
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
    fn sgr(self, actionable: bool) -> &'static str {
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
        if text_width(text) <= width {
            self.span(style, None, format_args!("{text}"));
        } else {
            let content = text.trim_start();
            let mut used = text.len() - content.len();
            let _ = write!(self, "{:used$}", "");
            let mut first = true;
            for word in content.split_whitespace() {
                let cells = text_width(word);
                if !first {
                    if used + cells + 1 > width {
                        let _ = write!(self, "\n{:indent$}", "");
                        used = indent;
                    } else {
                        let _ = self.write_char(' ');
                        used += 1;
                    }
                }
                self.span(style, None, format_args!("{word}"));
                used += cells;
                first = false;
            }
        }
        let _ = self.write_char('\n');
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

// Approximate terminal cells without a platform dependency. Keep the ASCII
// fast path and account for common combining marks and wide symbols.
fn char_width(ch: char) -> usize {
    match ch {
        '\u{0300}'..='\u{036f}' | '\u{200d}' | '\u{fe00}'..='\u{fe0f}' => 0,
        '\u{1100}'..='\u{115f}'
        | '\u{2e80}'..='\u{a4cf}'
        | '\u{ac00}'..='\u{d7a3}'
        | '\u{f900}'..='\u{faff}'
        | '\u{fe10}'..='\u{fe6f}'
        | '\u{ff01}'..='\u{ff60}'
        | '\u{ffe0}'..='\u{ffe6}'
        | '\u{1f300}'..='\u{1faff}'
        | '\u{20000}'..='\u{3fffd}' => 2,
        _ => 1,
    }
}

pub(crate) fn text_width(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().map(char_width).sum()
    }
}

pub(crate) fn truncate_middle(text: &str, width: usize) -> Cow<'_, str> {
    if text_width(text) <= width {
        return Cow::Borrowed(text);
    }
    if width <= 3 {
        return Cow::Borrowed(&"..."[..width]);
    }
    let head_budget = (width - 3) / 2;
    let tail_budget = width - 3 - head_budget;
    let bound = |sum: &mut usize, ch| {
        *sum += char_width(ch);
        *sum
    };
    let head = text
        .char_indices()
        .scan(0, |sum, (i, ch)| Some((i, bound(sum, ch))))
        .find(|&(_, cells)| cells > head_budget)
        .map_or(text.len(), |(i, _)| i);
    let tail = text
        .char_indices()
        .rev()
        .scan(0, |sum, (i, ch)| Some((i, bound(sum, ch))))
        .take_while(|&(_, cells)| cells <= tail_budget)
        .last()
        .map_or(text.len(), |(i, _)| i);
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
