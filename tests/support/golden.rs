//! Golden files and the pinned model files they were made from.
//!
//! A test that compares against PyTorch reads its golden values with
//! [`load`], from `tests/golden/<name>.json` at the repository root. The files
//! a golden value was computed from are named in the golden file by Hugging
//! Face repo, commit and file name, and [`path`] turns such an entry into a
//! local path, downloading the files the first time into
//! `~/.cache/kjarni-test-models` and reusing them afterwards. Nothing is
//! skipped: a missing golden file or a failed download fails the test.
//!
//! Include it in an integration test with
//!
//! ```ignore
//! #[path = "../../../tests/support/golden.rs"]
//! mod golden;
//! ```
//!
//! How to add a test that uses it: `TESTING.md`.
#![allow(dead_code)]

use std::path::{Path, PathBuf};

use serde_json::Value;

/// The repository root: the first folder above this crate holding `Cargo.lock`.
pub fn repo_root() -> PathBuf {
    let mut dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    while !dir.join("Cargo.lock").exists() {
        assert!(
            dir.pop(),
            "no Cargo.lock above {}",
            env!("CARGO_MANIFEST_DIR")
        );
    }
    dir
}

/// `tests/golden/<name>.json`.
pub fn load(name: &str) -> Value {
    let file = repo_root()
        .join("tests/golden")
        .join(format!("{name}.json"));
    let text = std::fs::read_to_string(&file).unwrap_or_else(|e| {
        panic!(
            "{}: {e}. Golden files are committed; regenerate one with \
             `python scripts/references/make.py` (see TESTING.md).",
            file.display()
        )
    });
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", file.display()))
}

/// A local path for a golden file's path entry:
///
/// - `{"folder": [{"repo", "revision", "files"}, ...]}`: a folder holding those
///   files, the first source holding a name winning;
/// - `{"file": {"repo", "revision", "path"}}`: one file;
/// - `{"repo_path": "crates/..."}`: a file in this repository.
pub fn path(entry: &Value) -> PathBuf {
    if let Some(sources) = entry.get("folder") {
        folder(sources)
    } else if let Some(f) = entry.get("file") {
        file(str_of(f, "repo"), str_of(f, "revision"), str_of(f, "path"))
    } else if let Some(p) = entry.get("repo_path") {
        repo_root().join(p.as_str().expect("repo_path is a string"))
    } else {
        panic!("not a path entry: {entry}")
    }
}

/// One file of a Hugging Face repo at a commit, downloaded once.
pub fn file(repo: &str, revision: &str, name: &str) -> PathBuf {
    let dest = cache()
        .join(repo.replace('/', "--"))
        .join(revision)
        .join(name);
    if !dest.exists() {
        download(repo, revision, name, &dest);
    }
    dest
}

/// Files of one repo at a commit, in a folder of their own.
pub fn model(repo: &str, revision: &str, files: &[&str]) -> PathBuf {
    folder(&serde_json::json!([{ "repo": repo, "revision": revision, "files": files }]))
}

/// A folder of the files the sources name, linked from the download cache.
fn folder(sources: &Value) -> PathBuf {
    let sources = sources.as_array().expect("folder is a list of sources");
    let dir = cache().join("folders").join(format!(
        "{:016x}",
        fnv1a(serde_json::to_string(sources).unwrap().as_bytes())
    ));
    if dir.join(".complete").exists() {
        return dir;
    }
    // Built under a name of its own, then renamed into place, so tests running
    // in parallel never see, or delete, each other's half-built folder.
    let building = unique(&dir);
    std::fs::create_dir_all(&building).unwrap();
    for source in sources {
        let (repo, revision) = (str_of(source, "repo"), str_of(source, "revision"));
        for name in source["files"].as_array().expect("files is a list") {
            let name = name.as_str().expect("a file name");
            let target = building.join(name);
            if target.exists() {
                continue;
            }
            link(&file(repo, revision, name), &target);
        }
    }
    std::fs::write(building.join(".complete"), b"").unwrap();
    // A folder only ever arrives whole, by this rename, so one already in
    // place is another test's finished copy and stays: the rename fails.
    if std::fs::rename(&building, &dir).is_ok() {
        return dir;
    }
    let _ = std::fs::remove_dir_all(&building);
    assert!(
        dir.join(".complete").exists(),
        "{} is not a finished folder; delete it",
        dir.display()
    );
    dir
}

/// `<path>.<pid>-<n>`: a name no other test, thread or process is using.
fn unique(path: &Path) -> PathBuf {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    PathBuf::from(format!("{}.{}-{n}", path.display(), std::process::id()))
}

fn cache() -> PathBuf {
    let home = std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .expect("HOME is set");
    PathBuf::from(home).join(".cache/kjarni-test-models")
}

fn str_of<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("missing \"{key}\" in {v}"))
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

fn link(src: &Path, dst: &Path) {
    #[cfg(unix)]
    std::os::unix::fs::symlink(src, dst).unwrap();
    #[cfg(not(unix))]
    std::fs::copy(src, dst).map(|_| ()).unwrap();
}

/// The token Hugging Face's own tools use, for gated repositories.
fn hf_token() -> Option<String> {
    if let Ok(t) = std::env::var("HF_TOKEN") {
        return Some(t);
    }
    let home = std::env::var_os("HOME")?;
    std::fs::read_to_string(Path::new(&home).join(".cache/huggingface/token"))
        .ok()
        .map(|t| t.trim().to_string())
}

/// Downloads to a part file of its own, then renames, so an interrupted
/// download is never mistaken for a finished one, and tests downloading the
/// same file in parallel each rename a whole copy. Runs on its own thread: the blocking
/// client can't run inside a test's async runtime.
fn download(repo: &str, revision: &str, name: &str, dest: &Path) {
    let url = format!("https://huggingface.co/{repo}/resolve/{revision}/{name}");
    let (dest, url2) = (dest.to_path_buf(), url.clone());
    let result = std::thread::spawn(move || -> Result<(), String> {
        std::fs::create_dir_all(dest.parent().unwrap()).map_err(|e| e.to_string())?;
        let client = reqwest::blocking::Client::builder()
            .timeout(None)
            .build()
            .map_err(|e| e.to_string())?;
        let mut req = client.get(&url2);
        if let Some(token) = hf_token() {
            req = req.bearer_auth(token);
        }
        let mut resp = req.send().map_err(|e| e.to_string())?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {}", resp.status()));
        }
        let expected = resp.content_length();
        let part = PathBuf::from(format!("{}.part", unique(&dest).display()));
        let mut out = std::fs::File::create(&part).map_err(|e| e.to_string())?;
        let got = resp.copy_to(&mut out).map_err(|e| e.to_string())?;
        if let Some(n) = expected
            && n != got
        {
            return Err(format!("got {got} of {n} bytes"));
        }
        std::fs::rename(&part, &dest).map_err(|e| e.to_string())
    })
    .join()
    .expect("download thread panicked");
    if let Err(e) = result {
        panic!("downloading {url}: {e}");
    }
}
