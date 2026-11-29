//! Every Rust file under a crate's `src` is declared by a module, so none is
//! skipped by the compiler: an undeclared test file never runs, and an
//! undeclared source file goes stale unseen.

use std::path::{Path, PathBuf};

/// The files `dir` holds, recursively.
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Whether `text` declares module `name`, as `mod name` or through `#[path]`.
fn declares(text: &str, name: &str, file_name: &str) -> bool {
    text.lines().any(|line| {
        let line = line.trim();
        let declared = line.split_once("mod ").is_some_and(|(before, rest)| {
            !before.contains("//")
                && (before.is_empty() || before.ends_with(' ') || before.ends_with(')'))
                && rest.trim_start().strip_prefix(name).is_some_and(|tail| {
                    tail.starts_with(';') || tail.starts_with(" {") || tail.starts_with('{')
                })
        });
        declared || (line.starts_with("#[path") && line.contains(file_name))
    })
}

/// The files that would declare `file`: its directory's `mod.rs`, `lib.rs` or
/// `main.rs`, or the `<dir>.rs` beside its directory.
fn declaring_files(file: &Path) -> Vec<PathBuf> {
    let dir = file.parent().expect("a file is in a directory");
    let mut out: Vec<PathBuf> = ["mod.rs", "lib.rs", "main.rs"]
        .iter()
        .map(|n| dir.join(n))
        .collect();
    out.push(dir.with_extension("rs"));
    out
}

#[test]
fn every_source_file_is_declared_by_a_module() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(&crates).unwrap().flatten() {
        rust_files(&entry.path().join("src"), &mut files);
    }
    assert!(files.len() > 100, "found only {} source files", files.len());

    let mut undeclared = Vec::new();
    for file in &files {
        let file_name = file.file_name().unwrap().to_string_lossy().to_string();
        let roots = ["lib.rs", "main.rs", "mod.rs", "build.rs"];
        let in_bin = file.components().any(|c| c.as_os_str() == "bin");
        if roots.contains(&file_name.as_str()) || in_bin {
            continue;
        }
        let name = file_name.trim_end_matches(".rs");
        let found = declaring_files(file).iter().any(|parent| {
            std::fs::read_to_string(parent).is_ok_and(|text| declares(&text, name, &file_name))
        });
        if !found {
            undeclared.push(
                file.strip_prefix(&crates)
                    .unwrap_or(file)
                    .display()
                    .to_string(),
            );
        }
    }
    undeclared.sort();
    assert!(
        undeclared.is_empty(),
        "no module declares these files, so they are never compiled:\n{}",
        undeclared.join("\n")
    );
}

#[test]
fn reads_module_declarations() {
    assert!(declares("mod tests;", "tests", "tests.rs"));
    assert!(declares("#[cfg(test)]\nmod tests;", "tests", "tests.rs"));
    assert!(declares("pub mod lookup2;", "lookup2", "lookup2.rs"));
    assert!(declares("pub(crate) mod cache {", "cache", "cache.rs"));
    assert!(declares("#[path = \"x/q.rs\"]\nmod q;", "q", "q.rs"));
    assert!(!declares("mod tests_more;", "tests", "tests.rs"));
    assert!(!declares("// mod tests is gone", "tests", "tests.rs"));
    assert!(!declares("// mod tests;", "tests", "tests.rs"));
    assert!(!declares("use crate::lookup2;", "lookup2", "lookup2.rs"));
}
