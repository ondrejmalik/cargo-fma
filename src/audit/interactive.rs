//! Opt-in, main-screen terminal pages. No shell is invoked by navigation.
use std::{
    collections::{HashMap, VecDeque},
    io::{self, IsTerminal, Write},
    path::PathBuf,
    time::Duration,
};

#[cfg(not(windows))]
use crossterm::terminal;
use crossterm::{
    Command as _, cursor,
    event::{
        self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEvent, KeyEventKind,
        KeyModifiers, MouseButton, MouseEventKind,
    },
    execute,
};

use super::presentation::{
    ActionTarget, Document, Style, display_units, safe_block, safe_inline, stdout_terminal_size,
};

mod history;
use history::History;

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(super) enum OwnedAction {
    Inspect {
        binary: PathBuf,
        rva: u64,
    },
    McaDetail {
        binary: PathBuf,
        rva: u64,
        mcpu: String,
    },
}

impl From<ActionTarget<'_>> for OwnedAction {
    fn from(target: ActionTarget<'_>) -> Self {
        match target {
            ActionTarget::Inspect(function) => Self::Inspect {
                binary: function.binary.to_owned(),
                rva: function.rva,
            },
            ActionTarget::McaDetail { function, mcpu } => Self::McaDetail {
                binary: function.binary.to_owned(),
                rva: function.rva,
                mcpu: mcpu.to_owned(),
            },
        }
    }
}

impl OwnedAction {
    fn description(&self) -> String {
        match self {
            Self::Inspect { binary, rva } => {
                format!(
                    "Inspect 0x{rva:x} {}",
                    safe_inline(&binary.to_string_lossy())
                )
            }
            Self::McaDetail { binary, rva, mcpu } => format!(
                "MCA 0x{rva:x} ({}) {}",
                safe_inline(mcpu),
                safe_inline(&binary.to_string_lossy())
            ),
        }
    }
}

#[derive(Clone)]
struct OwnedSpan {
    text: String,
    style: Style,
    action: Option<usize>,
}

#[derive(Clone)]
pub(super) struct OwnedDocument {
    spans: Vec<OwnedSpan>,
    actions: Vec<OwnedAction>,
}

impl OwnedDocument {
    pub(super) fn from_document(document: &Document<'_>) -> Self {
        let mut actions = Vec::new();
        let mut ids = HashMap::new();
        let spans = document
            .spans()
            .map(|span| OwnedSpan {
                // Keep structural newlines; never allow a span to move the
                // terminal cursor or supply its own escape sequence.
                text: safe_block(span.text).into_owned(),
                style: span.style,
                action: span.action.map(|target| {
                    let action = OwnedAction::from(target);
                    *ids.entry(action.clone()).or_insert_with(|| {
                        let id = actions.len();
                        actions.push(action);
                        id
                    })
                }),
            })
            .collect();
        Self { spans, actions }
    }

    /// Copy the logical report, not its viewport, ANSI styles or selection gutter.
    fn plain_text(&self) -> String {
        self.spans.iter().map(|span| span.text.as_str()).collect()
    }
}

pub(super) enum CommandOutcome {
    Redraw,
    Quit,
    Message(String),
}

pub(super) trait Session {
    fn frame(&mut self, cols: usize) -> Result<OwnedDocument, String>;
    fn activate(&mut self, action: &OwnedAction) -> Result<(), String>;
    fn command(&mut self, input: &str) -> Result<CommandOutcome, String>;
    fn complete(&self, input: &str) -> Vec<String>;
    fn replay(&self, action: &OwnedAction) -> Result<String, String>;
    fn color(&self) -> bool;
}

// A two-cell plain-text selection gutter, plus one unused physical column
// to prevent auto-wrap when the terminal is at the right margin.
const GUTTER: usize = 2;
const HELP: &str = "Up/Down: line | wheel: 3 lines | PgUp/PgDn: page | Home/End: start/end | Tab/Shift-Tab: select | Enter/click: open | /: search, n/N: next/prev | y: copy report | c: replay/copy | b/Esc: back | :: command | Ctrl-P/N: history | ?: help | q/Ctrl-C: quit";
const OSC52_ENV: &str = "CARGO_FMA_OSC52";
const CLIPBOARD_ENV: &str = "CARGO_FMA_CLIPBOARD";

struct Run {
    text: String,
    style: Style,
    action: Option<usize>,
}

#[derive(Debug, PartialEq, Eq)]
struct Hit {
    start: usize,
    end: usize,
    action: usize,
}

#[derive(Default)]
struct Line {
    runs: Vec<Run>,
    hits: Vec<Hit>,
    cells: usize,
}

impl Line {
    fn push(&mut self, text: &str, cells: usize, style: Style, action: Option<usize>) {
        // Only glyph cells are hit targets. Spaces (including table padding)
        // and zero-width standalone combining marks cannot activate anything.
        let action = action.filter(|_| cells != 0 && !text.chars().all(char::is_whitespace));
        if let Some(action) = action {
            let start = GUTTER + self.cells;
            let end = start + cells;
            if let Some(last) = self.hits.last_mut()
                && last.end == start
                && last.action == action
            {
                last.end = end;
            } else {
                self.hits.push(Hit { start, end, action });
            }
        }
        if let Some(last) = self.runs.last_mut()
            && last.style == style
            && last.action == action
        {
            last.text.push_str(text);
        } else {
            self.runs.push(Run {
                text: text.to_owned(),
                style,
                action,
            });
        }
        self.cells += cells;
    }

    fn plain(&self) -> String {
        self.runs.iter().map(|run| run.text.as_str()).collect()
    }

    fn hit(&self, column: usize) -> Option<usize> {
        self.hits
            .iter()
            .find(|hit| (hit.start..hit.end).contains(&column))
            .map(|hit| hit.action)
    }

    fn write(&self, out: &mut impl Write, selected: Option<usize>, color: bool) -> io::Result<()> {
        let selected_line = selected.is_some_and(|id| self.hits.iter().any(|hit| hit.action == id));
        out.write_all(if selected_line { b"> " } else { b"  " })?;
        for run in &self.runs {
            let active = run.action.is_some() && run.action == selected;
            let sgr = if color {
                run.style.sgr(run.action.is_some())
            } else {
                ""
            };
            out.write_all(sgr.as_bytes())?;
            if color && active {
                out.write_all(b"\x1b[7m")?;
            }
            out.write_all(run.text.as_bytes())?;
            if !sgr.is_empty() || (color && active) {
                out.write_all(b"\x1b[0m")?;
            }
        }
        out.write_all(b"\r\n")
    }
}

fn wrap(document: &OwnedDocument, cols: usize) -> Vec<Line> {
    let width = cols.saturating_sub(GUTTER + 1).max(2);
    let mut lines = vec![Line::default()];
    for span in &document.spans {
        for part in span.text.split_inclusive('\n') {
            let (text, newline) = part
                .strip_suffix('\n')
                .map_or((part, false), |text| (text, true));
            for (unit, cells) in display_units(text) {
                let current = lines.last_mut().expect("at least one line");
                if current.cells != 0 && current.cells + cells > width {
                    lines.push(Line::default());
                }
                lines.last_mut().expect("at least one line").push(
                    &text[unit],
                    cells,
                    span.style,
                    span.action,
                );
            }
            if newline {
                lines.push(Line::default());
            }
        }
    }
    // A terminal newline ends a line; it doesn't introduce another page.
    if lines.len() > 1 && lines.last().is_some_and(|line| line.runs.is_empty()) {
        lines.pop();
    }
    lines
}

struct Pager {
    document: OwnedDocument,
    lines: Vec<Line>,
    first: usize,
    capacity: usize,
    selected: Option<usize>,
    search_match: Option<(String, usize)>,
}

impl Pager {
    fn new(document: OwnedDocument, cols: usize, rows: usize) -> Self {
        let lines = wrap(&document, cols);
        let mut page = Self {
            document,
            lines,
            first: 0,
            capacity: rows.saturating_sub(3).max(1),
            selected: None,
            search_match: None,
        };
        page.choose_first();
        page
    }

    fn visible(&self) -> &[Line] {
        &self.lines[self.first..self.lines.len().min(self.first + self.capacity)]
    }

    fn targets(&self) -> Vec<usize> {
        let mut ids = Vec::new();
        for hit in self.visible().iter().flat_map(|line| &line.hits) {
            if !ids.contains(&hit.action) {
                ids.push(hit.action);
            }
        }
        ids
    }

    fn choose_first(&mut self) {
        self.selected = self.targets().first().copied();
    }

    fn last_first(&self) -> usize {
        self.lines.len().saturating_sub(self.capacity)
    }

    fn scroll_to(&mut self, first: usize) -> bool {
        let first = first.min(self.last_first());
        if first == self.first {
            return false;
        }
        self.first = first;
        self.search_match = None;
        if !self.selected.is_some_and(|id| self.targets().contains(&id)) {
            self.choose_first();
        }
        true
    }

    fn scroll(&mut self, forward: bool, count: usize) -> bool {
        let first = if forward {
            self.first.saturating_add(count)
        } else {
            self.first.saturating_sub(count)
        };
        self.scroll_to(first)
    }

    fn move_page(&mut self, forward: bool) -> bool {
        self.scroll(forward, self.capacity)
    }

    fn select(&mut self, forward: bool) -> bool {
        let targets = self.targets();
        let current = self
            .selected
            .and_then(|id| targets.iter().position(|&x| x == id));
        let next = match (current, forward) {
            (Some(index), true) => targets.get(index + 1).copied(),
            (Some(index), false) => index.checked_sub(1).map(|i| targets[i]),
            (None, true) => targets.first().copied(),
            (None, false) => targets.last().copied(),
        };
        if let Some(next) = next {
            self.selected = Some(next);
            self.search_match = None;
            return true;
        }

        // Skip action-free rows and repeated fragments of currently visible
        // actions, rather than paging through unrelated text. Keep the newly
        // selected action on screen with the smallest necessary scroll.
        let next = if forward {
            self.lines
                .iter()
                .enumerate()
                .skip(self.first + self.capacity)
                .find_map(|(row, line)| {
                    line.hits
                        .iter()
                        .find(|hit| !targets.contains(&hit.action))
                        .map(|hit| (row, hit.action))
                })
        } else {
            self.lines[..self.first]
                .iter()
                .enumerate()
                .rev()
                .find_map(|(row, line)| {
                    line.hits
                        .iter()
                        .rev()
                        .find(|hit| !targets.contains(&hit.action))
                        .map(|hit| (row, hit.action))
                })
        };
        let Some((row, id)) = next else {
            return false;
        };
        self.scroll_to(if forward {
            (row + 1).saturating_sub(self.capacity)
        } else {
            row
        });
        self.selected = Some(id);
        self.search_match = None;
        true
    }

    fn search(&mut self, needle: &str, forward: bool) -> bool {
        if needle.is_empty() {
            return false;
        }
        let query = needle.to_lowercase();
        let count = self.lines.len();
        // Remember the actual matched row, which can be below the top of
        // the final full viewport. Repeated searches must still advance.
        let start = self
            .search_match
            .as_ref()
            .filter(|(prior, _)| prior == &query)
            .map_or(self.first, |(_, row)| *row);
        for offset in 1..=count {
            let index = if forward {
                (start + offset) % count
            } else {
                (start + count - offset) % count
            };
            if self.lines[index].plain().to_lowercase().contains(&query) {
                self.scroll_to(index);
                self.search_match = Some((query, index));
                self.selected = self.lines[index].hits.first().map(|hit| hit.action);
                if self.selected.is_none() {
                    self.choose_first();
                }
                return true;
            }
        }
        false
    }

    fn selected_action(&self) -> Option<&OwnedAction> {
        self.selected.and_then(|id| self.document.actions.get(id))
    }

    fn replace(&mut self, document: OwnedDocument, cols: usize, rows: usize, preserve: bool) {
        let old_action = preserve.then(|| self.selected_action().cloned()).flatten();
        let old_first = if preserve { self.first } else { 0 };
        *self = Self::new(document, cols, rows);
        self.first = old_first.min(self.last_first());
        if let Some(action) = old_action
            && let Some(id) = self.document.actions.iter().position(|a| *a == action)
        {
            if !self.targets().contains(&id)
                && let Some(row) = self
                    .lines
                    .iter()
                    .position(|line| line.hits.iter().any(|hit| hit.action == id))
            {
                self.first = row.min(self.last_first());
            }
            if self.targets().contains(&id) {
                self.selected = Some(id);
                return;
            }
        }
        self.choose_first();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Geometry {
    cols: u16,
    rows: u16,
}

impl Geometry {
    fn read() -> Result<Self, String> {
        let (cols, rows) = stdout_terminal_size().ok_or("cannot determine stdout terminal size")?;
        if cols < 8 || rows < 4 {
            return Err("interactive terminal needs at least 8 columns and 4 rows".into());
        }
        Ok(Self { cols, rows })
    }

    fn width(self) -> usize {
        usize::from(self.cols) - 1
    }
}

#[derive(Clone, Copy, Debug)]
struct VisiblePage {
    geometry: Geometry,
    cursor: (u16, u16),
    first_row: u16,
    line_count: usize,
}

impl VisiblePage {
    fn measured(geometry: Geometry, cursor: (u16, u16), line_count: usize) -> Result<Self, String> {
        let offset = u16::try_from(line_count + 1).map_err(|_| "page too tall")?;
        let first_row = cursor
            .1
            .checked_sub(offset)
            .ok_or("terminal page is not fully visible")?;
        if cursor.0 >= geometry.cols || cursor.1 >= geometry.rows {
            return Err("terminal cursor is outside the visible viewport".into());
        }
        Ok(Self {
            geometry,
            cursor,
            first_row,
            line_count,
        })
    }

    fn hit(&self, pager: &Pager, col: u16, row: u16) -> Option<usize> {
        if col >= self.geometry.cols - 1 || row >= self.geometry.rows {
            return None;
        }
        let index = usize::from(row.checked_sub(self.first_row)?);
        if index >= self.line_count {
            return None;
        }
        pager.visible().get(index)?.hit(usize::from(col))
    }
}

fn truncate(text: &str, width: usize) -> &str {
    let mut cells = 0;
    let mut end = 0;
    for (unit, count) in display_units(text) {
        if cells + count > width {
            break;
        }
        cells += count;
        end = unit.end;
    }
    &text[..end]
}

fn line(out: &mut impl Write, text: &str, width: usize) -> io::Result<()> {
    out.write_all(truncate(text, width).as_bytes())?;
    out.write_all(b"\r\n")
}

fn is_pointer(event: &Event) -> bool {
    matches!(
        event,
        Event::Mouse(mouse)
            if !matches!(mouse.kind, MouseEventKind::ScrollUp | MouseEventKind::ScrollDown)
    )
}

fn discard_stale_pointer_events(pending: &mut VecDeque<Event>) -> Result<(), String> {
    pending.retain(|event| !is_pointer(event));
    // Clicks already queued before a replacement page is printed refer to
    // the old page. Keep keyboard, resize and scroll navigation events.
    // Bound the drain so mouse motion cannot stall rendering indefinitely.
    for _ in 0..256 {
        if !event::poll(Duration::ZERO).map_err(|e| format!("poll terminal events: {e}"))? {
            break;
        }
        let next = event::read().map_err(|e| format!("read terminal event: {e}"))?;
        if !is_pointer(&next) {
            pending.push_back(next);
        }
    }
    Ok(())
}

fn draw_page(
    pager: &Pager,
    geometry: Geometry,
    color: bool,
    pending: &mut VecDeque<Event>,
) -> Result<VisiblePage, String> {
    discard_stale_pointer_events(pending)?;
    let mut out = io::stdout();
    let width = geometry.width();
    let visible = pager.visible();
    let result = (|| -> io::Result<()> {
        // Append a page to the existing main screen, keeping previous
        // pages in scrollback. Pad before short pages so the new prompt
        // is at the bottom of the viewport, including native Windows
        // consoles whose cursor position may be buffer-relative before
        // the first scroll. No screen clear, alternate buffer or cursor
        // visibility changes.
        out.write_all(b"\r\n")?;
        for _ in visible.len()..pager.capacity {
            out.write_all(b"\r\n")?;
        }
        line(
            &mut out,
            &format!(
                "-- lines {}-{} of {} --",
                pager.first + 1,
                pager.first + visible.len(),
                pager.lines.len()
            ),
            width,
        )?;
        for row in visible {
            row.write(&mut out, pager.selected, color)?;
        }
        let status = pager.selected_action().map_or_else(
            || "No action on this page".to_owned(),
            |action| format!("Selected: {}", action.description()),
        );
        line(&mut out, &status, width)?;
        out.write_all(
            truncate(
                "audit> Tab/select  Enter/open  y/copy  :/command  ?/help  q/quit",
                width,
            )
            .as_bytes(),
        )?;
        out.flush()
    })();
    result.map_err(|e| format!("write terminal page: {e}"))?;
    let position =
        cursor::position().map_err(|e| format!("terminal cursor position unavailable: {e}"))?;
    VisiblePage::measured(geometry, position, visible.len())
}

// The input console mode saved by crossterm's Windows mouse capture must
// be the original one, not a separately enabled raw mode. On POSIX, the
// raw-mode and mouse operations are reversed during cleanup.
struct TerminalGuard {
    mouse: bool,
    #[cfg(unix)]
    raw: bool,
}

impl TerminalGuard {
    fn enter() -> Result<Self, String> {
        let mut guard = Self {
            mouse: false,
            #[cfg(unix)]
            raw: false,
        };
        #[cfg(unix)]
        {
            if !terminal::is_raw_mode_enabled().map_err(|e| format!("terminal mode: {e}"))? {
                terminal::enable_raw_mode()
                    .map_err(|e| format!("enable raw terminal input: {e}"))?;
                guard.raw = true;
            }
        }
        // Mark before issuing the command: even a partially successful
        // enable must be paired with a best-effort disable on failure.
        guard.mouse = true;
        execute!(io::stdout(), EnableMouseCapture)
            .map_err(|e| format!("enable terminal mouse input: {e}"))?;
        Ok(guard)
    }

    fn restore(&mut self) -> Result<(), String> {
        let mut error = None;
        if self.mouse {
            match execute!(io::stdout(), DisableMouseCapture) {
                Ok(()) => self.mouse = false,
                Err(e) => error = Some(format!("restore mouse input: {e}")),
            }
        }
        #[cfg(unix)]
        if self.raw {
            match terminal::disable_raw_mode() {
                Ok(()) => self.raw = false,
                Err(e) => {
                    let message = format!("restore raw terminal input: {e}");
                    error =
                        Some(error.map_or(message.clone(), |prior| format!("{prior}; {message}")));
                }
            }
        }
        error.map_or(Ok(()), Err)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = self.restore();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptKind {
    Command,
    Search,
}

struct Prompt {
    kind: PromptKind,
    input: String,
    caret: usize,
    history_index: Option<usize>,
    draft: String,
    completions: Vec<String>,
    completion_index: Option<usize>,
    completion_prefix: String,
    menu_rows: u16,
}

impl Prompt {
    fn new(kind: PromptKind) -> Self {
        Self {
            kind,
            input: String::new(),
            caret: 0,
            history_index: None,
            draft: String::new(),
            completions: Vec::new(),
            completion_index: None,
            completion_prefix: String::new(),
            menu_rows: 0,
        }
    }

    fn replace(&mut self, value: String) {
        self.input = value;
        self.caret = self.input.len();
    }

    fn edited(&mut self) {
        self.history_index = None;
        self.completions.clear();
        self.completion_index = None;
    }

    fn previous_char(&self) -> usize {
        self.input[..self.caret]
            .char_indices()
            .last()
            .map_or(0, |(index, _)| index)
    }

    fn next_char(&self) -> usize {
        self.input[self.caret..]
            .chars()
            .next()
            .map_or(self.caret, |ch| self.caret + ch.len_utf8())
    }

    fn history(&mut self, history: &[String], previous: bool) {
        if self.kind != PromptKind::Command || history.is_empty() {
            return;
        }
        self.completions.clear();
        self.completion_index = None;
        if previous {
            let index = if let Some(index) = self.history_index {
                index.saturating_sub(1)
            } else {
                self.draft = self.input.clone();
                history.len() - 1
            };
            self.history_index = Some(index);
            self.replace(history[index].clone());
        } else if let Some(index) = self.history_index {
            if index + 1 < history.len() {
                self.history_index = Some(index + 1);
                self.replace(history[index + 1].clone());
            } else {
                self.history_index = None;
                self.replace(self.draft.clone());
            }
        }
    }

    fn refresh_completions(&mut self, session: &impl Session) {
        self.completion_index = None;
        self.completions = if self.kind == PromptKind::Command && self.caret == self.input.len() {
            session.complete(&self.input)
        } else {
            Vec::new()
        };
        // Show just the token being completed when the previous command
        // prefix is common to all candidates. Long combined filters must
        // not hide their distinguishing suffix off the right edge.
        self.completion_prefix.clear();
        if let Some((index, _)) = self.input.rmatch_indices(char::is_whitespace).next() {
            let end = index + self.input[index..].chars().next().unwrap().len_utf8();
            let prefix = &self.input[..end];
            if self
                .completions
                .iter()
                .all(|candidate| candidate.starts_with(prefix))
            {
                self.completion_prefix.push_str(prefix);
            }
        }
    }

    fn complete(&mut self, session: &impl Session, reverse: bool) {
        if self.kind != PromptKind::Command || self.caret != self.input.len() {
            return;
        }
        if self.completions.is_empty() {
            self.refresh_completions(session);
            if self.completions.is_empty() {
                return;
            }
        }
        let len = self.completions.len();
        let index = match (self.completion_index, reverse) {
            (None, false) => 0,
            (None, true) => len - 1,
            (Some(index), false) => (index + 1) % len,
            (Some(index), true) => (index + len - 1) % len,
        };
        self.completion_index = Some(index);
        self.replace(self.completions[index].clone());
        self.history_index = None;
    }

    fn key(&mut self, key: KeyEvent, history: &[String], session: &impl Session) {
        let altgr = altgr_text(key);
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL) && !altgr;
        let before = (self.input.clone(), self.caret);
        match key.code {
            KeyCode::Up | KeyCode::Char('p') if ctrl || key.code == KeyCode::Up => {
                self.history(history, true)
            }
            KeyCode::Down | KeyCode::Char('n') if ctrl || key.code == KeyCode::Down => {
                self.history(history, false)
            }
            KeyCode::Tab | KeyCode::BackTab => self.complete(
                session,
                key.code == KeyCode::BackTab || key.modifiers.contains(KeyModifiers::SHIFT),
            ),
            KeyCode::Left => self.caret = self.previous_char(),
            KeyCode::Right => self.caret = self.next_char(),
            KeyCode::Home => self.caret = 0,
            KeyCode::End => self.caret = self.input.len(),
            KeyCode::Backspace if self.caret != 0 => {
                let previous = self.previous_char();
                self.input.drain(previous..self.caret);
                self.caret = previous;
                self.edited();
            }
            KeyCode::Delete if self.caret < self.input.len() => {
                self.input.drain(self.caret..self.next_char());
                self.edited();
            }
            KeyCode::Char(ch)
                if (altgr || (!ctrl && !key.modifiers.contains(KeyModifiers::ALT)))
                    && !ch.is_control() =>
            {
                self.input.insert(self.caret, ch);
                self.caret += ch.len_utf8();
                self.edited();
            }
            _ => {}
        }
        let history_key = matches!(key.code, KeyCode::Up | KeyCode::Down)
            || (ctrl && matches!(key.code, KeyCode::Char('p' | 'n')));
        if !history_key
            && !matches!(key.code, KeyCode::Tab | KeyCode::BackTab)
            && (self.input != before.0 || self.caret != before.1)
        {
            self.refresh_completions(session);
        }
    }

    fn menu_lines(&self, rows: usize) -> Vec<String> {
        if rows == 0 || self.completions.is_empty() {
            return Vec::new();
        }
        let count = self.completions.len();
        let capacity = rows.saturating_sub(1).max(1);
        let selected = self.completion_index.unwrap_or(0);
        let start = selected.saturating_sub(capacity - 1);
        let end = (start + capacity).min(count);
        let mut lines = Vec::new();
        if rows > 1 {
            lines.push(format!(
                "Completion {}/{} · Tab / Shift-Tab",
                selected + 1,
                count
            ));
        }
        for index in start..end {
            let marker = if self.completion_index == Some(index) {
                ">"
            } else {
                " "
            };
            let candidate = &self.completions[index];
            let label = candidate
                .strip_prefix(&self.completion_prefix)
                .unwrap_or(candidate);
            lines.push(format!("{marker} {}", safe_inline(label)));
        }
        lines
    }

    fn draw(&mut self, geometry: Geometry) -> Result<(), String> {
        let mut out = io::stdout();
        let prefix = if self.kind == PromptKind::Search {
            "/ "
        } else {
            ": "
        };
        let width = geometry.width();
        // Reserve a small strip in the normal scrollback instead of covering
        // report rows. Subsequent keystrokes rewrite only that strip.
        let rows = if self.kind == PromptKind::Command {
            geometry.rows.saturating_sub(4).min(8)
        } else {
            0
        };
        if rows > 0 {
            let result = (|| -> io::Result<()> {
                if self.menu_rows == 0 {
                    for _ in 0..rows {
                        out.write_all(b"\r\n")?;
                    }
                    self.menu_rows = rows;
                }
                execute!(out, cursor::MoveUp(rows))?;
                let lines = self.menu_lines(usize::from(rows));
                for index in 0..usize::from(rows) {
                    write!(out, "\r{:width$}\r", "")?;
                    if let Some(text) = index
                        .checked_sub(usize::from(rows).saturating_sub(lines.len()))
                        .and_then(|i| lines.get(i))
                    {
                        out.write_all(truncate(text, width).as_bytes())?;
                    }
                    out.write_all(b"\r\n")?;
                }
                Ok(())
            })();
            result.map_err(|e| format!("write completion menu: {e}"))?;
        }
        let before = safe_inline(&self.input[..self.caret]);
        let after = safe_inline(&self.input[self.caret..]);
        let available = width - prefix.len();
        let before_cells: usize = display_units(&before).map(|(_, n)| n).sum();
        let mut start = 0;
        let mut left = before_cells;
        for (unit, cells) in display_units(&before) {
            if left <= available {
                break;
            }
            start = unit.end;
            left -= cells;
        }
        let before = &before[start..];
        let after = truncate(&after, available - left);
        // Rewrite only the prompt row, including its previous contents.
        // Reprint the prefix to put the insertion caret in the right cell.
        write!(
            out,
            "\r{:width$}\r{prefix}{before}{after}\r{prefix}{before}",
            ""
        )
        .and_then(|()| out.flush())
        .map_err(|e| format!("write terminal prompt: {e}"))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Key {
    ScrollUp,
    ScrollDown,
    SelectPrevious,
    SelectNext,
    PageUp,
    PageDown,
    Home,
    End,
    Open,
    Prompt,
    Search,
    SearchNext,
    SearchPrevious,
    Copy,
    CopyReport,
    Back,
    Help,
    History(bool),
    Quit,
    Ignore,
}

fn pressed(key: KeyEvent) -> bool {
    key.kind != KeyEventKind::Release
}

// Windows exposes AltGr (including characters synthesized by ConPTY on
// international layouts) as Ctrl+Alt. Crossterm loses the left/right modifier
// distinction, so allow printable text with both modifiers in the prompt.
fn altgr_text(key: KeyEvent) -> bool {
    cfg!(windows)
        && key
            .modifiers
            .contains(KeyModifiers::CONTROL | KeyModifiers::ALT)
        && matches!(key.code, KeyCode::Char(ch) if !ch.is_control())
}

fn interrupt(key: KeyEvent) -> bool {
    key.modifiers.contains(KeyModifiers::CONTROL)
        && matches!(key.code, KeyCode::Char('c' | 'C' | 'd' | 'D'))
}

fn navigation(key: KeyEvent) -> Key {
    if !pressed(key) {
        return Key::Ignore;
    }
    if interrupt(key) {
        return Key::Quit;
    }
    if key.modifiers.contains(KeyModifiers::CONTROL) {
        return match key.code {
            KeyCode::Char('p' | 'P') => Key::History(true),
            KeyCode::Char('n' | 'N') => Key::History(false),
            _ => Key::Ignore,
        };
    }
    if key.modifiers.contains(KeyModifiers::ALT) {
        return Key::Ignore;
    }
    match key.code {
        KeyCode::Up => Key::ScrollUp,
        KeyCode::Down => Key::ScrollDown,
        KeyCode::Tab if key.modifiers.contains(KeyModifiers::SHIFT) => Key::SelectPrevious,
        KeyCode::Tab => Key::SelectNext,
        KeyCode::BackTab => Key::SelectPrevious,
        KeyCode::PageUp => Key::PageUp,
        KeyCode::PageDown => Key::PageDown,
        KeyCode::Home => Key::Home,
        KeyCode::End => Key::End,
        KeyCode::Enter => Key::Open,
        KeyCode::Char(':') => Key::Prompt,
        KeyCode::Char('/') => Key::Search,
        KeyCode::Char('n') => Key::SearchNext,
        KeyCode::Char('N') => Key::SearchPrevious,
        KeyCode::Char('c') => Key::Copy,
        KeyCode::Char('y') => Key::CopyReport,
        KeyCode::Char('b') | KeyCode::Esc => Key::Back,
        KeyCode::Char('?') => Key::Help,
        KeyCode::Char('q') => Key::Quit,
        _ => Key::Ignore,
    }
}

fn message(text: &str) -> Result<(), String> {
    // Printing on a fresh line preserves scrollback and allows the entire
    // command or diagnostic to remain manually copyable. No width truncation.
    let mut out = io::stdout();
    write!(out, "\r\n{}\r\n", safe_block(text).replace('\n', "\r\n"))
        .and_then(|()| out.flush())
        .map_err(|e| format!("write terminal message: {e}"))
}

// Keep diagnostics and the complete replay command on screen until the
// user chooses to return. The previous page's hit map is inactive here.
fn read_event(pending: &mut VecDeque<Event>) -> Result<Event, String> {
    if let Some(event) = pending.pop_front() {
        Ok(event)
    } else {
        event::read().map_err(|e| format!("read terminal event: {e}"))
    }
}

fn acknowledge(pending: &mut VecDeque<Event>) -> Result<bool, String> {
    message("Enter/Esc: return to report | q/Ctrl-C: quit")?;
    loop {
        if let Event::Key(key) = read_event(pending)?
            && pressed(key)
        {
            if interrupt(key) || key.code == KeyCode::Char('q') {
                return Ok(false);
            }
            if matches!(key.code, KeyCode::Enter | KeyCode::Esc) {
                return Ok(true);
            }
        }
    }
}

fn notice(text: &str, pending: &mut VecDeque<Event>) -> Result<bool, String> {
    message(text)?;
    acknowledge(pending)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ClipboardMode {
    Disabled,
    Native,
    Osc52,
    Unavailable,
}

fn clipboard_mode(disabled: bool, osc52: bool, native: bool) -> ClipboardMode {
    if disabled {
        ClipboardMode::Disabled
    } else if osc52 {
        ClipboardMode::Osc52
    } else if native {
        ClipboardMode::Native
    } else {
        ClipboardMode::Unavailable
    }
}

/// Return true only if a native clipboard write actually succeeded. OSC52
/// cannot acknowledge delivery, so always retain a plain-text fallback.
fn request_copy(text: &str) -> Result<bool, String> {
    let mode = clipboard_mode(
        std::env::var_os(CLIPBOARD_ENV).as_deref() == Some(std::ffi::OsStr::new("0")),
        std::env::var_os(OSC52_ENV).as_deref() == Some(std::ffi::OsStr::new("1")),
        cfg!(windows),
    );
    match mode {
        ClipboardMode::Disabled => {
            message("Clipboard integration disabled; use the printed text.")?
        }
        ClipboardMode::Unavailable => message(
            "No native clipboard integration; set CARGO_FMA_OSC52=1 in a compatible terminal or use the printed text.",
        )?,
        ClipboardMode::Native => {
            #[cfg(windows)]
            {
                // The Windows-only safe wrapper owns the native clipboard
                // handle. No subprocess, target execution, or local unsafe.
                match clipboard_win::set_clipboard_string(text) {
                    Ok(()) => {
                        message("Copied to Windows clipboard.")?;
                        return Ok(true);
                    }
                    Err(error) => message(&format!(
                        "Windows clipboard copy failed ({error:?}); use the printed text."
                    ))?,
                }
            }
        }
        ClipboardMode::Osc52 => {
            let mut sequence = String::new();
            let encoded = crossterm::clipboard::CopyToClipboard::to_clipboard_from(text.as_bytes());
            let sent = encoded.write_ansi(&mut sequence).is_ok() && {
                let mut out = io::stdout();
                out.write_all(sequence.as_bytes())
                    .and_then(|()| out.flush())
                    .is_ok()
            };
            if sent {
                message("OSC52 copy requested; terminal support/permission determines success.")?;
            } else {
                message("OSC52 copy request failed; use the printed text.")?;
            }
        }
    }
    Ok(false)
}

fn copy_replay(command: &str) -> Result<(), String> {
    let printable = safe_inline(command);
    message(&format!(
        "Replay command{}:\n{printable}",
        if printable.as_ref() == command {
            ""
        } else {
            " (control characters escaped)"
        }
    ))?;
    // Do not put terminal controls from an untrusted path on the clipboard.
    if printable.as_ref() == command {
        request_copy(command)?;
    } else {
        message("Clipboard copy skipped because the command contains control characters.")?;
    }
    Ok(())
}

fn copy_report(document: &OwnedDocument) -> Result<(), String> {
    let text = document.plain_text();
    if !request_copy(&text)? {
        message(&format!(
            "Report (plain text):\n{}\nEnd of report.",
            text.trim_end_matches('\n')
        ))?;
    }
    Ok(())
}

fn execute_command(
    session: &mut impl Session,
    pager: &mut Pager,
    geometry: Geometry,
    input: &str,
    pending: &mut VecDeque<Event>,
) -> Result<bool, String> {
    match session.command(input) {
        Ok(CommandOutcome::Quit) => Ok(false),
        Ok(CommandOutcome::Redraw) => {
            pager.replace(
                session.frame(usize::from(geometry.cols))?,
                usize::from(geometry.cols),
                usize::from(geometry.rows),
                false,
            );
            Ok(true)
        }
        Ok(CommandOutcome::Message(text)) | Err(text) => notice(&text, pending),
    }
}

fn activate(
    session: &mut impl Session,
    pager: &mut Pager,
    geometry: Geometry,
    id: usize,
    pending: &mut VecDeque<Event>,
) -> Result<bool, String> {
    let Some(action) = pager.document.actions.get(id).cloned() else {
        return Ok(true);
    };
    match session.activate(&action) {
        Ok(()) => {
            pager.replace(
                session.frame(usize::from(geometry.cols))?,
                usize::from(geometry.cols),
                usize::from(geometry.rows),
                false,
            );
            Ok(true)
        }
        Err(error) => notice(&error, pending),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MousePress {
    action: usize,
    column: u16,
    row: u16,
}

impl MousePress {
    fn matching_release(self, hit: Option<usize>, column: u16, row: u16) -> Option<usize> {
        (hit == Some(self.action) && column == self.column && row == self.row)
            .then_some(self.action)
    }
}

fn run_pages(session: &mut impl Session, mut geometry: Geometry) -> Result<(), String> {
    let mut pager = Pager::new(
        session.frame(usize::from(geometry.cols))?,
        usize::from(geometry.cols),
        usize::from(geometry.rows),
    );
    let mut pending = VecDeque::new();
    let mut active = draw_page(&pager, geometry, session.color(), &mut pending)?;
    let mut prompt: Option<Prompt> = None;
    let mut history = History::load();
    let mut search = String::new();
    let mut mouse_press: Option<MousePress> = None;
    loop {
        let event = read_event(&mut pending)?;
        // Resize events are not trusted as the actual dimensions; query the
        // terminal before dispatching any queued mouse event.
        let current = Geometry::read()?;
        if current != geometry || matches!(event, Event::Resize(_, _)) {
            mouse_press = None;
            geometry = current;
            pager.replace(
                session.frame(usize::from(geometry.cols))?,
                usize::from(geometry.cols),
                usize::from(geometry.rows),
                true,
            );
            active = draw_page(&pager, geometry, session.color(), &mut pending)?;
            if let Some(prompt) = &mut prompt {
                prompt.menu_rows = 0;
                prompt.draw(geometry)?;
            }
            continue;
        }
        if let Some(edit) = &mut prompt {
            mouse_press = None;
            let Event::Key(key) = event else { continue };
            if !pressed(key) {
                continue;
            }
            if interrupt(key) && !altgr_text(key) {
                return Ok(());
            }
            match key.code {
                KeyCode::Esc => {
                    prompt = None;
                    active = draw_page(&pager, geometry, session.color(), &mut pending)?;
                }
                KeyCode::Enter => {
                    let completed = prompt.take().expect("prompt active");
                    let input = completed.input;
                    if completed.kind == PromptKind::Search {
                        search = input;
                        if !pager.search(&search, true)
                            && !notice("No matching report line.", &mut pending)?
                        {
                            return Ok(());
                        }
                    } else if !input.trim().is_empty() {
                        history.record(&input);
                        if !execute_command(session, &mut pager, geometry, &input, &mut pending)? {
                            return Ok(());
                        }
                    }
                    let current = Geometry::read()?;
                    if current != geometry {
                        geometry = current;
                        pager.replace(
                            session.frame(usize::from(geometry.cols))?,
                            usize::from(geometry.cols),
                            usize::from(geometry.rows),
                            true,
                        );
                    }
                    active = draw_page(&pager, geometry, session.color(), &mut pending)?;
                }
                _ => {
                    edit.key(key, history.entries(), session);
                    edit.draw(geometry)?;
                }
            }
            continue;
        }

        // A click is a matching press and release on the same live glyph.
        // Drag, movement, scrolling, keyboard input, or another button
        // invalidates the pending press before any action can dispatch.
        if !matches!(
            event,
            Event::Mouse(mouse)
                if matches!(mouse.kind, MouseEventKind::Up(MouseButton::Left))
        ) {
            mouse_press = None;
        }
        let redraw = match event {
            Event::Mouse(mouse) => match mouse.kind {
                MouseEventKind::Down(MouseButton::Left) => {
                    // Viewport scrolling or a cursor move invalidates the
                    // old geometry. Never activate a target from stale
                    // coordinates; redraw instead.
                    let pos =
                        cursor::position().map_err(|e| format!("terminal cursor position: {e}"))?;
                    if pos != active.cursor || Geometry::read()? != active.geometry {
                        true
                    } else if let Some(id) = active.hit(&pager, mouse.column, mouse.row) {
                        mouse_press = Some(MousePress {
                            action: id,
                            column: mouse.column,
                            row: mouse.row,
                        });
                        false
                    } else {
                        false
                    }
                }
                MouseEventKind::Up(MouseButton::Left) => {
                    let Some(press) = mouse_press.take() else {
                        continue;
                    };
                    let pos =
                        cursor::position().map_err(|e| format!("terminal cursor position: {e}"))?;
                    if pos != active.cursor || Geometry::read()? != active.geometry {
                        true
                    } else if let Some(id) = press.matching_release(
                        active.hit(&pager, mouse.column, mouse.row),
                        mouse.column,
                        mouse.row,
                    ) {
                        if !activate(session, &mut pager, geometry, id, &mut pending)? {
                            return Ok(());
                        }
                        true
                    } else {
                        false
                    }
                }
                MouseEventKind::ScrollUp => pager.scroll(false, 3),
                MouseEventKind::ScrollDown => pager.scroll(true, 3),
                _ => false,
            },
            Event::Key(key) => match navigation(key) {
                Key::ScrollUp => pager.scroll(false, 1),
                Key::ScrollDown => pager.scroll(true, 1),
                Key::SelectPrevious => pager.select(false),
                Key::SelectNext => pager.select(true),
                Key::PageUp => pager.move_page(false),
                Key::PageDown => pager.move_page(true),
                Key::Home => pager.scroll_to(0),
                Key::End => pager.scroll_to(pager.last_first()),
                Key::Open => {
                    if let Some(id) = pager.selected {
                        if !activate(session, &mut pager, geometry, id, &mut pending)? {
                            return Ok(());
                        }
                        true
                    } else {
                        let mut edit = Prompt::new(PromptKind::Command);
                        edit.refresh_completions(session);
                        prompt = Some(edit);
                        false
                    }
                }
                Key::Prompt | Key::Search | Key::History(_) => {
                    let action = navigation(key);
                    let mut edit = Prompt::new(if action == Key::Search {
                        PromptKind::Search
                    } else {
                        PromptKind::Command
                    });
                    if let Key::History(previous) = action {
                        edit.history(history.entries(), previous);
                    } else {
                        edit.refresh_completions(session);
                    }
                    prompt = Some(edit);
                    false
                }
                Key::SearchNext | Key::SearchPrevious => {
                    if !pager.search(&search, navigation(key) == Key::SearchNext)
                        && !notice(
                            "No matching report line. Use / to enter a search.",
                            &mut pending,
                        )?
                    {
                        return Ok(());
                    }
                    true
                }
                Key::Copy => {
                    if let Some(action) = pager.selected_action() {
                        match session.replay(action) {
                            Ok(command) => copy_replay(&command)?,
                            Err(error) => message(&error)?,
                        }
                    } else {
                        message("No selected action to replay.")?;
                    }
                    if !acknowledge(&mut pending)? {
                        return Ok(());
                    }
                    true
                }
                Key::CopyReport => {
                    copy_report(&pager.document)?;
                    if !acknowledge(&mut pending)? {
                        return Ok(());
                    }
                    true
                }
                Key::Back => {
                    if !execute_command(session, &mut pager, geometry, "back", &mut pending)? {
                        return Ok(());
                    }
                    true
                }
                Key::Help => {
                    if !notice(
                        &format!(
                            "{HELP}\nType : for session commands. Live completion appears above the input; Tab/Shift-Tab cycle candidates, Enter runs the command. Up/Down or Ctrl-P/N recall command history. Native Windows clipboard is used by default; set {OSC52_ENV}=1 to request OSC52 instead, or {CLIPBOARD_ENV}=0 to disable clipboard writes."
                        ),
                        &mut pending,
                    )? {
                        return Ok(());
                    }
                    true
                }
                Key::Quit => return Ok(()),
                Key::Ignore => false,
            },
            _ => false,
        };
        if let Some(edit) = &mut prompt {
            edit.draw(geometry)?;
        } else if redraw {
            mouse_press = None;
            // A resize may have occurred while the session was producing
            // the new report. Reflow before drawing and binding hit cells.
            let current = Geometry::read()?;
            if current != geometry {
                geometry = current;
                pager.replace(
                    session.frame(usize::from(geometry.cols))?,
                    usize::from(geometry.cols),
                    usize::from(geometry.rows),
                    true,
                );
            }
            active = draw_page(&pager, geometry, session.color(), &mut pending)?;
        }
    }
}

pub(super) fn run(session: &mut impl Session) -> Result<(), String> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(
            "interactive audit requires terminal stdin and stdout (no pipes or redirects)".into(),
        );
    }
    if std::env::var_os("TERM").as_deref() == Some(std::ffi::OsStr::new("dumb")) {
        return Err("interactive audit requires a terminal other than TERM=dumb".into());
    }
    #[cfg(unix)]
    {
        let input = rustix::termios::ttyname(io::stdin(), Vec::new())
            .map_err(|e| format!("resolve input terminal: {e}"))?;
        let output = rustix::termios::ttyname(io::stdout(), Vec::new())
            .map_err(|e| format!("resolve output terminal: {e}"))?;
        if input != output {
            return Err("interactive audit requires stdin and stdout on the same terminal".into());
        }
    }
    let geometry = Geometry::read()?;
    let mut guard = TerminalGuard::enter()?;
    let result = run_pages(session, geometry);
    // Return a restoration error if cleanup fails, without masking an
    // earlier error. Drop retries any unfinished restoration on unwind.
    let restored = guard.restore();
    let newline = message("");
    let errors = [result, restored, newline]
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

#[cfg(test)]
mod tests {
    use super::super::presentation::FunctionTarget;
    use super::*;
    use std::path::Path;

    fn document() -> OwnedDocument {
        let mut doc = Document::default();
        let inspect = ActionTarget::Inspect(FunctionTarget {
            binary: Path::new("candidate.exe"),
            rva: 0x1234,
        });
        let mca = ActionTarget::McaDetail {
            function: FunctionTarget {
                binary: Path::new("candidate.exe"),
                rva: 0x1234,
            },
            mcpu: "znver2",
        };
        doc.span(Style::Plain, None, format_args!("  "));
        doc.span(
            Style::Emphasis,
            Some(inspect),
            format_args!("1 A界e\u{301}  "),
        );
        doc.span(Style::Plain, None, format_args!(" "));
        doc.span(Style::Label, Some(mca), format_args!("2.1"));
        doc.span(
            Style::Plain,
            None,
            format_args!("\nsecond line\nthird line\nfourth line\n"),
        );
        OwnedDocument::from_document(&doc)
    }

    #[test]
    fn hit_cells_exclude_padding_and_preserve_wide_combining_glyphs() {
        let pager = Pager::new(document(), 30, 8);
        let page = VisiblePage::measured(Geometry { cols: 30, rows: 8 }, (7, 7), 4).unwrap();
        let row = page.first_row;
        assert_eq!(page.hit(&pager, 3, row), None);
        assert_eq!(page.hit(&pager, 4, row), Some(0)); // rank
        assert_eq!(page.hit(&pager, 5, row), None); // whitespace
        assert_eq!(page.hit(&pager, 6, row), Some(0)); // A
        assert_eq!(page.hit(&pager, 7, row), Some(0)); // both cells of 界
        assert_eq!(page.hit(&pager, 8, row), Some(0));
        assert_eq!(page.hit(&pager, 9, row), Some(0)); // e + combining mark
        for column in 10..13 {
            assert_eq!(page.hit(&pager, column, row), None);
        }
        assert_eq!(page.hit(&pager, 13, row), Some(1));
        assert_eq!(page.hit(&pager, 13, row - 1), None); // header
        assert_eq!(page.hit(&pager, 13, 6), None); // status
        assert_eq!(page.hit(&pager, 29, row), None); // margin
        assert_eq!(
            pager.document.actions[1],
            OwnedAction::McaDetail {
                binary: PathBuf::from("candidate.exe"),
                rva: 0x1234,
                mcpu: "znver2".into()
            }
        );
    }

    #[test]
    fn mouse_release_must_match_the_pressed_action_and_glyph() {
        let press = MousePress {
            action: 2,
            column: 7,
            row: 3,
        };
        assert_eq!(press.matching_release(Some(2), 7, 3), Some(2));
        assert_eq!(press.matching_release(Some(2), 8, 3), None);
        assert_eq!(press.matching_release(Some(2), 7, 4), None);
        assert_eq!(press.matching_release(Some(1), 7, 3), None);
        assert_eq!(press.matching_release(None, 7, 3), None);
    }

    #[test]
    fn wrapped_lines_fit_physical_width_with_selection_and_no_ansi_count() {
        let pager = Pager::new(document(), 8, 6);
        for row in &pager.lines {
            assert!(row.cells + GUTTER < 8);
            for hit in &row.hits {
                assert!(hit.start >= GUTTER && hit.end < 8);
            }
            let mut plain = Vec::new();
            row.write(&mut plain, Some(0), false).unwrap();
            let text = std::str::from_utf8(&plain)
                .unwrap()
                .trim_end_matches("\r\n");
            assert!(!text.contains('\x1b'));
            assert_eq!(
                display_units(text).map(|(_, width)| width).sum::<usize>(),
                row.cells + GUTTER
            );
        }
        assert!(pager.lines.len() > 4);
        assert!(
            pager
                .lines
                .iter()
                .any(|row| row.hits.iter().any(|hit| hit.action == 1))
        );
    }

    #[test]
    fn pager_keyboard_selection_and_search_only_use_visible_targets() {
        let mut pager = Pager::new(document(), 30, 5);
        assert_eq!(pager.selected, Some(0));
        assert!(pager.select(true));
        assert_eq!(pager.selected, Some(1));
        assert!(!pager.select(true)); // no other action in the report
        assert!(pager.move_page(true));
        assert_eq!(pager.selected, None);
        assert_eq!(pager.first, 2);
        let page = VisiblePage::measured(Geometry { cols: 30, rows: 5 }, (6, 4), 2).unwrap();
        assert_eq!(page.hit(&pager, 4, page.first_row), None);
        assert!(pager.select(false));
        assert_eq!(pager.selected, Some(1));
        assert!(pager.search("THIRD", true));
        assert_eq!(pager.first, 2);
        assert!(pager.search("second", false));
        assert_eq!(pager.first, 1);
        pager.replace(document(), 12, 6, true);
        assert!(pager.visible().len() <= 3);
    }

    #[test]
    fn line_scrolling_clamps_and_retains_only_visible_selection() {
        let mut pager = Pager::new(document(), 30, 5);
        assert!(pager.select(true));
        assert_eq!(pager.selected, Some(1));
        assert!(pager.scroll(true, 1));
        assert_eq!(pager.first, 1);
        assert_eq!(pager.selected, None);
        assert!(pager.scroll(true, 3));
        assert_eq!(pager.first, 2);
        assert!(!pager.scroll(true, 1));
        assert!(pager.select(false));
        assert_eq!(pager.first, 0);
        assert_eq!(pager.selected, Some(1));
        assert!(!pager.scroll(false, 1));
        assert!(pager.scroll_to(usize::MAX));
        assert_eq!(pager.first, 2);
        assert!(pager.search("line", true)); // fourth line is below the clamped viewport start
        assert_eq!(pager.search_match.as_ref().map(|(_, row)| *row), Some(3));
        assert!(pager.search("line", true));
        assert_eq!(pager.search_match.as_ref().map(|(_, row)| *row), Some(1));
    }

    #[test]
    fn selection_skips_blank_pages_and_wrapped_duplicate_actions() {
        let mut doc = Document::default();
        let target = |rva| {
            ActionTarget::Inspect(FunctionTarget {
                binary: Path::new("x.exe"),
                rva,
            })
        };
        doc.span(
            Style::Label,
            Some(target(1)),
            format_args!("first-action-spanning-more-than-a-line"),
        );
        doc.span(
            Style::Plain,
            None,
            format_args!("\nplain\nplain\nplain\nplain\n"),
        );
        doc.span(Style::Label, Some(target(2)), format_args!("last-action\n"));
        let mut pager = Pager::new(OwnedDocument::from_document(&doc), 16, 5);
        assert_eq!(pager.selected, Some(0));
        assert!(pager.select(true));
        assert_eq!(pager.selected, Some(1));
        assert!(pager.targets().contains(&1));
        assert!(pager.select(false));
        assert_eq!(pager.selected, Some(0));
        assert!(pager.targets().contains(&0));
    }

    #[test]
    fn report_copy_uses_logical_sanitized_text_and_explicit_backend_policy() {
        let mut doc = Document::default();
        doc.span(Style::Label, None, format_args!("very long text\n"));
        doc.span(Style::Plain, None, format_args!("bad\x1b[2J\u{0}\nlast\n"));
        let pager = Pager::new(OwnedDocument::from_document(&doc), 8, 4);
        let plain = pager.document.plain_text();
        assert_eq!(plain, "very long text\nbad\\u{1b}[2J\\u{0}\nlast\n");
        assert!(!plain.contains('\x1b'));
        assert_eq!(clipboard_mode(true, true, true), ClipboardMode::Disabled);
        assert_eq!(clipboard_mode(false, true, true), ClipboardMode::Osc52);
        assert_eq!(clipboard_mode(false, false, true), ClipboardMode::Native);
        assert_eq!(
            clipboard_mode(false, false, false),
            ClipboardMode::Unavailable
        );
    }

    struct Fake;

    impl Session for Fake {
        fn frame(&mut self, _cols: usize) -> Result<OwnedDocument, String> {
            Ok(document())
        }
        fn activate(&mut self, _action: &OwnedAction) -> Result<(), String> {
            Ok(())
        }
        fn command(&mut self, _input: &str) -> Result<CommandOutcome, String> {
            Ok(CommandOutcome::Redraw)
        }
        fn complete(&self, input: &str) -> Vec<String> {
            if input == "au" {
                vec!["audit one".into(), "audit two".into()]
            } else {
                Vec::new()
            }
        }
        fn replay(&self, _action: &OwnedAction) -> Result<String, String> {
            Ok("exact command".into())
        }
        fn color(&self) -> bool {
            false
        }
    }

    #[test]
    fn prompt_live_menu_is_bounded_and_tab_selects_visible_candidate() {
        let mut prompt = Prompt::new(PromptKind::Command);
        for ch in ['a', 'u'] {
            prompt.key(
                KeyEvent::new(KeyCode::Char(ch), KeyModifiers::NONE),
                &[],
                &Fake,
            );
        }
        assert_eq!(prompt.input, "au");
        assert_eq!(prompt.completions, ["audit one", "audit two"]);
        assert_eq!(prompt.menu_lines(0), Vec::<String>::new());
        assert_eq!(prompt.menu_lines(1), ["  audit one"]);
        assert_eq!(prompt.menu_lines(3).len(), 3);
        prompt.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &[], &Fake);
        assert_eq!(prompt.input, "audit one");
        assert_eq!(prompt.menu_lines(1), ["> audit one"]);
        prompt.key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE), &[], &Fake);
        assert_eq!(prompt.input, "audit two");
        assert_eq!(prompt.menu_lines(1), ["> audit two"]);
        prompt.key(
            KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE),
            &[],
            &Fake,
        );
        assert!(prompt.menu_lines(3).is_empty());
    }

    #[test]
    fn prompt_completions_are_whole_input_replacements_and_history_restores_draft() {
        let mut prompt = Prompt::new(PromptKind::Command);
        prompt.replace("au".into());
        prompt.complete(&Fake, false);
        assert_eq!(prompt.input, "audit one");
        prompt.complete(&Fake, false);
        assert_eq!(prompt.input, "audit two");
        prompt.complete(&Fake, true);
        assert_eq!(prompt.input, "audit one");
        let history = vec!["first".into(), "second".into()];
        prompt.history(&history, true);
        assert_eq!(prompt.input, "second");
        prompt.history(&history, true);
        assert_eq!(prompt.input, "first");
        prompt.history(&history, false);
        prompt.history(&history, false);
        assert_eq!(prompt.input, "audit one");
        prompt.replace("é界".into());
        prompt.key(
            KeyEvent::new(KeyCode::Backspace, KeyModifiers::NONE),
            &history,
            &Fake,
        );
        assert_eq!(prompt.input, "é");
    }

    #[cfg(windows)]
    #[test]
    fn windows_prompt_accepts_altgr_text_and_keeps_ctrl_history() {
        let mut prompt = Prompt::new(PromptKind::Search);
        let history = vec!["previous".into()];
        let altgr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        let hash = KeyEvent::new(KeyCode::Char('#'), altgr);
        assert!(altgr_text(hash));
        prompt.key(hash, &history, &Fake);
        prompt.key(
            KeyEvent::new(KeyCode::Char('1'), KeyModifiers::SHIFT),
            &history,
            &Fake,
        );
        assert_eq!(prompt.input, "#1");

        let mut prompt = Prompt::new(PromptKind::Command);
        prompt.key(KeyEvent::new(KeyCode::Char('p'), altgr), &history, &Fake);
        assert_eq!(prompt.input, "p");
        prompt.key(
            KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL),
            &history,
            &Fake,
        );
        assert_eq!(prompt.input, "previous");
        let quit = KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert!(interrupt(quit));
        assert!(!altgr_text(quit));
    }

    #[test]
    fn keyboard_release_is_ignored_and_ctrl_history_is_distinct_from_quit() {
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE)),
            Key::ScrollUp
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE)),
            Key::ScrollDown
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE)),
            Key::SelectNext
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::BackTab, KeyModifiers::SHIFT)),
            Key::SelectPrevious
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Tab, KeyModifiers::SHIFT)),
            Key::SelectPrevious
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Home, KeyModifiers::NONE)),
            Key::Home
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::End, KeyModifiers::NONE)),
            Key::End
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Char('y'), KeyModifiers::NONE)),
            Key::CopyReport
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Char(':'), KeyModifiers::NONE)),
            Key::Prompt
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)),
            Key::Open
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::CONTROL)),
            Key::History(true)
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Char('n'), KeyModifiers::CONTROL)),
            Key::History(false)
        );
        assert_eq!(
            navigation(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL)),
            Key::Quit
        );
        assert_eq!(
            navigation(KeyEvent::new_with_kind(
                KeyCode::Enter,
                KeyModifiers::NONE,
                KeyEventKind::Release
            )),
            Key::Ignore
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_pty_cli_roundtrip() {
        const CHILD: &str = "CARGO_FMA_PTY_CHILD";
        if let Some(fixture) = std::env::var_os(CHILD) {
            let args = [
                fixture.to_string_lossy().into_owned(),
                "--top".into(),
                "2".into(),
                "--sort".into(),
                "insns".into(),
                "--interactive".into(),
                "--color=never".into(),
            ];
            super::super::run_cli(&args).unwrap();
            return;
        }

        let script = r###"
#!/usr/bin/env python3
"""Real Linux PTY #61 test body, embedded into the Rust test by make script."""
import codecs, fcntl, os, pty, re, select, signal, struct, subprocess, sys, tempfile, termios, time
from pathlib import Path

COLS, ROWS = 160, 40

def exercise(exe, name, fixture, key):
    master, slave = pty.openpty()
    child = None
    transcript = bytearray()
    grid = [[" "] * COLS for _ in range(ROWS)]
    x = y = queries = 0
    wrap = False
    pending = ""
    decoder = codecs.getincrementaldecoder("utf-8")()
    modes = set()
    last_output = time.monotonic()
    before = termios.tcgetattr(slave)

    def send(data):
        deadline = time.monotonic() + 2
        while data:
            assert time.monotonic() < deadline, "PTY write timed out"
            if select.select([], [master], [], .05)[1]:
                try:
                    data = data[os.write(master, data):]
                except BlockingIOError:
                    pass

    def lf():
        nonlocal y, wrap
        wrap = False
        if y == ROWS - 1:
            grid.pop(0)
            grid.append([" "] * COLS)
        else:
            y += 1

    def feed(block):
        nonlocal x, y, wrap, pending, queries
        s = pending + decoder.decode(block)
        i = 0
        while i < len(s):
            ch = s[i]
            if ch == "\x1b":
                m = re.match(r"\x1b\[([0-?]*[ -/]*)([@-~])", s[i:])
                if not m:
                    # An incomplete CSI may span reads. Fail on any complete
                    # unknown escape rather than deriving false coordinates.
                    assert s[i:].startswith("\x1b[") or s[i:] == "\x1b", repr(s[i:])
                    break
                param, op = m.groups()
                if op == "n" and param == "6":
                    queries += 1
                    send(f"\x1b[{y+1};{x+1}R".encode())
                elif op in "hl" and param.startswith("?"):
                    for mode in param[1:].split(";"):
                        if op == "h":
                            modes.add(mode)
                        else:
                            modes.discard(mode)
                elif op == "m":
                    pass
                elif op == "K" and param in ("", "0"):
                    grid[y][x:] = [" "] * (COLS-x)
                elif op == "K" and param == "2":
                    grid[y] = [" "] * COLS
                else:
                    raise AssertionError(f"unhandled terminal control {param!r}{op}")
                i += m.end()
                continue
            if ch == "\r":
                x, wrap = 0, False
            elif ch == "\n":
                lf()
            elif ch == "\b":
                x, wrap = max(0, x-1), False
            elif ch >= " " and ch != "\x7f":
                if wrap:
                    x = 0
                    lf()
                grid[y][x] = ch
                if x == COLS-1:
                    wrap = True
                else:
                    x += 1
            i += 1
        pending = s[i:]
        assert len(pending) < 1024, repr(pending)

    def read():
        nonlocal last_output
        if select.select([master], [], [], .05)[0]:
            try:
                block = os.read(master, 8192)
            except BlockingIOError:
                return
            transcript.extend(block)
            assert len(transcript) < 2**20, "PTY output budget exceeded"
            feed(block)
            last_output = time.monotonic()

    def lines():
        return ["".join(row).rstrip() for row in grid]

    def frame(old_queries, predicate):
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            read()
            screen = lines()
            if (queries > old_queries and screen[-1].startswith("audit>") and predicate(screen)
                    and time.monotonic() - last_output >= .15):
                return screen
            assert child.poll() is None, "\n".join(screen)
        raise AssertionError("frame deadline\n" + "\n".join(lines()))

    def contains(screen, needle):
        return any(needle in line for line in screen)

    def cell(screen, rank, name_cell=False):
        found = [(i, m) for i, line in enumerate(screen)
                 if (m := re.search(rf"#{rank}\s+(\S+)", line)) and "|" in line]
        assert len(found) == 1, (found, screen)
        row, m = found[0]
        col = m.start(1) if name_cell else m.start()
        return col, row

    def mouse(pos, op="M", button=0):
        col, row = pos
        send(f"\x1b[<{button};{col+1};{row+1}{op}".encode())

    def unchanged(screen, expect_query=False):
        # A press on an actionable glyph asks the real terminal for its
        # cursor. Wait for that query and a quiet interval before release.
        start = queries
        deadline = time.monotonic() + (5 if expect_query else .3)
        while time.monotonic() < deadline:
            read()
            assert lines() == screen, ("unexpected activation", lines())
            if expect_query and queries > start and time.monotonic() - last_output >= .15:
                return
        assert not expect_query or queries > start, "mouse press was not processed"

    def table(screen):
        return all(any(re.search(rf"#{rank}\s+\S+", line) and "|" in line
                       for line in screen) for rank in (1, 2))

    def report_page(old):
        screen = frame(old, lambda s: not contains(s, "--inspect:"))
        if not table(screen):
            old = queries
            send(b"/#1\r")
            screen = frame(old, table)
        assert table(screen), screen
        return screen

    def click(screen, rank, name_cell=False):
        pos = cell(screen, rank, name_cell)
        mouse(pos)
        unchanged(screen, expect_query=True)
        old = queries
        mouse(pos, "m")
        return old

    try:
        fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", ROWS, COLS, 0, 0))
        os.set_blocking(master, False)
        def attach():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)
        env = dict(os.environ, TERM="xterm-256color", CARGO_FMA_PTY_CHILD=str(fixture))
        env.pop("NO_COLOR", None)
        env.pop("CARGO_FMA_OSC52", None)
        env["CARGO_FMA_CLIPBOARD"] = "0"
        child = subprocess.Popen([exe, "--exact", name, "--nocapture", "--test-threads=1"],
                                 stdin=slave, stdout=slave, stderr=slave, env=env,
                                 preexec_fn=attach)
        report = report_page(0)
        assert "1006" in modes, modes
        if key == b"q":
            rank = cell(report, 1)
            mouse(rank, "m")  # release without preceding press
            unchanged(report)
            gutter = (0, rank[1])
            mouse(gutter)
            unchanged(report, expect_query=True)
            mouse(gutter, "m")
            unchanged(report)
            mouse(rank)
            unchanged(report, expect_query=True)
            mouse((rank[0] + 1, rank[1]), button=32)  # left-button drag
            mouse(rank, "m")
            unchanged(report)
            old = click(report, 1)
            inspected = frame(old, lambda s: contains(s, "rva=0x000010"))
            assert contains(inspected, "mulps"), inspected
            old = queries
            send(b"b")
            report = report_page(old)
            old = click(report, 2, name_cell=True)
            inspected = frame(old, lambda s: contains(s, "rva=0x000000"))
            assert contains(inspected, "addps") and not contains(inspected, "mulps"), inspected
            old = queries
            send(b"b")
            report = report_page(old)
            assert contains(report, "Selected: Inspect 0x10"), report
            old = queries
            send(b"\t")
            frame(old, lambda s: contains(s, "Selected: Inspect 0x0"))
            old = queries
            send(b"\r")
            frame(old, lambda s: contains(s, "rva=0x000000"))
        send(key)
        deadline = time.monotonic() + 10
        while child.poll() is None and time.monotonic() < deadline:
            read()
        assert child.poll() == 0, f"child exit {child.poll()}\n" + "\n".join(lines())
        # Drain pending mouse-mode disable controls before comparing.
        while select.select([master], [], [], .05)[0]:
            assert time.monotonic() < deadline, "drain deadline"
            read()
        assert before == termios.tcgetattr(slave), "termios not restored"
        assert not modes.intersection({"1000", "1002", "1003", "1005", "1006", "1015"}), modes
    except BaseException:
        print(transcript.decode("utf-8", "replace"), file=sys.stderr)
        raise
    finally:
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
        os.close(master)
        os.close(slave)

with tempfile.TemporaryDirectory(prefix="cargo-fma-linux-pty-") as tmp:
    fixture = Path(tmp) / "duplicate.asm"
    fixture.write_text(
        "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n"
        "0F58C1 addps xmm0,xmm1\nC3 ret\n; Total bytes of code 4\n"
        "; Assembly listing for method Fixture.Duplicate:Kernel() (FullOpts)\n"
        "0F59C2 mulps xmm0,xmm2\n0F58C3 addps xmm0,xmm3\nC3 ret\n; Total bytes of code 7\n",
        encoding="ascii")
    exercise(sys.argv[1], sys.argv[2], fixture, b"q")
    exercise(sys.argv[1], sys.argv[2], fixture, b"\x03")
print("real Linux PTY: rendered rank/name click, keyboard identity, q/Ctrl-C cleanup PASS")
"###;
        let output = std::process::Command::new("python3")
            .arg("-c")
            .arg(script)
            .arg(std::env::current_exe().unwrap())
            .arg("audit::interactive::tests::linux_pty_cli_roundtrip")
            .output()
            .expect("python3 is required for Linux PTY acceptance");
        assert!(
            output.status.success(),
            "Linux PTY acceptance failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}
