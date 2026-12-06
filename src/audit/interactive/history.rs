//! Best-effort, per-user command history. Never executes saved input.
use std::{
    env, fs,
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

const LIMIT: usize = 500;
const MAX_ENTRY_BYTES: usize = 4096;
const MAX_FILE_BYTES: u64 = 5 * 1024 * 1024;
static TEMP_ID: AtomicU64 = AtomicU64::new(0);

pub(super) struct History {
    path: Option<PathBuf>,
    entries: Vec<String>,
}

fn history_path() -> Option<PathBuf> {
    if let Some(value) = env::var_os("CARGO_FMA_HISTORY") {
        return (!value.is_empty() && value != "0").then(|| PathBuf::from(value));
    }
    let nonempty = |key| env::var_os(key).filter(|value| !value.is_empty());
    #[cfg(windows)]
    let directory = nonempty("LOCALAPPDATA").map(PathBuf::from);
    #[cfg(not(windows))]
    let directory = nonempty("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|path| path.is_absolute())
        .or_else(|| nonempty("HOME").map(|home| PathBuf::from(home).join(".local/state")));
    directory.map(|directory| directory.join("cargo-fma").join("history.json"))
}

fn valid(input: &str) -> bool {
    !input.trim().is_empty()
        && input.len() <= MAX_ENTRY_BYTES
        && !input.chars().any(char::is_control)
}

fn append(entries: &mut Vec<String>, input: &str) {
    if valid(input) && entries.last().is_none_or(|last| last != input) {
        entries.push(input.to_owned());
        if entries.len() > LIMIT {
            entries.drain(..entries.len() - LIMIT);
        }
    }
}

fn read(path: &Path) -> Vec<String> {
    let Ok(file) = fs::File::open(path) else {
        return Vec::new();
    };
    let mut bytes = Vec::new();
    if file
        .take(MAX_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .is_err()
        || bytes.len() as u64 > MAX_FILE_BYTES
    {
        return Vec::new();
    }
    let Ok(saved) = serde_json::from_slice::<Vec<String>>(&bytes) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for entry in saved {
        append(&mut entries, &entry);
    }
    entries
}

fn save(path: &Path, entries: &[String]) -> std::io::Result<()> {
    if let Some(parent) = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        fs::create_dir_all(parent)?;
    }
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut temporary = path.as_os_str().to_os_string();
    temporary.push(format!(
        ".{}.{}.tmp",
        std::process::id(),
        TEMP_ID.fetch_add(1, Ordering::Relaxed)
    ));
    let temporary = PathBuf::from(temporary);
    let mut file = options.open(&temporary)?;
    let result = (|| {
        serde_json::to_writer(&mut file, entries)?;
        file.flush()?;
        drop(file);
        fs::rename(&temporary, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result
}

impl History {
    pub(super) fn load() -> Self {
        Self::at(history_path())
    }

    fn at(path: Option<PathBuf>) -> Self {
        let entries = path.as_deref().map_or_else(Vec::new, read);
        Self { path, entries }
    }

    pub(super) fn entries(&self) -> &[String] {
        &self.entries
    }

    pub(super) fn record(&mut self, input: &str) {
        if !valid(input) || self.entries.last().is_some_and(|last| last == input) {
            return;
        }
        append(&mut self.entries, input);
        if let Some(path) = &self.path {
            // Read the latest disk history before appending, so successive
            // writes from other sessions are normally retained. Simultaneous
            // writes are best effort; readers always see a whole file.
            let mut latest = read(path);
            append(&mut latest, input);
            let _ = save(path, &latest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_and_consecutive_duplicates_are_ignored() {
        let mut history = History::at(None);
        for i in 0..(LIMIT + 3) {
            let input = format!("top {i}");
            history.record(&input);
            history.record(&input);
        }
        history.record("");
        history.record("a\nb");
        history.record(&"x".repeat(MAX_ENTRY_BYTES + 1));
        assert_eq!(history.entries().len(), LIMIT);
        assert_eq!(history.entries()[0], "top 3");
        assert_eq!(history.entries().last().unwrap(), "top 502");
    }

    #[test]
    fn history_roundtrips_and_merges_sequential_sessions() {
        let dir = env::temp_dir().join(format!(
            "cargo-fma-history-test-{}-{}",
            std::process::id(),
            TEMP_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let path = dir.join("history.json");
        let mut first = History::at(Some(path.clone()));
        first.record("sym 'with spaces'");
        let mut second = History::at(Some(path.clone()));
        assert_eq!(second.entries(), ["sym 'with spaces'"]);
        second.record("sort packed-fp");
        first.record("crate foo");
        assert_eq!(
            History::at(Some(path.clone())).entries(),
            ["sym 'with spaces'", "sort packed-fp", "crate foo"]
        );
        fs::write(&path, "corrupt").unwrap();
        assert!(History::at(Some(path)).entries().is_empty());
        fs::remove_dir_all(dir).unwrap();
    }
}
