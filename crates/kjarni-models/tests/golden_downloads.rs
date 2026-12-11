//! The test-model cache under tests running in parallel: each test that needs a
//! file or folder no one has fetched yet downloads or builds its own copy and
//! renames it into place, so none sees another's half-written one.

#[path = "../../../tests/support/golden.rs"]
mod golden;

use serde_json::json;

const REPO: &str = "olafuraron/all-MiniLM-L6-v2-q8";
const REVISION: &str = "6f7b1896d2b3acca2d78b58354cbb0b56e658adf";

#[test]
fn parallel_first_downloads_all_get_the_whole_file() {
    // .gitattributes is used by no other test, so it can be removed to make
    // every thread below start from a cold cache.
    let cached = golden::file(REPO, REVISION, ".gitattributes");
    let expected = std::fs::read(&cached).unwrap();
    std::fs::remove_file(&cached).unwrap();
    let entry =
        json!({"folder": [{"repo": REPO, "revision": REVISION, "files": [".gitattributes"]}]});
    let folder = golden::path(&entry);
    std::fs::remove_dir_all(&folder).unwrap();

    let threads: Vec<_> = (0..8)
        .map(|_| {
            let entry = entry.clone();
            std::thread::spawn(move || {
                let file = golden::file(REPO, REVISION, ".gitattributes");
                let folder = golden::path(&entry);
                (
                    std::fs::read(file).unwrap(),
                    std::fs::read(folder.join(".gitattributes")).unwrap(),
                )
            })
        })
        .collect();
    for t in threads {
        let (file, linked) = t.join().expect("a thread failed");
        assert_eq!(file, expected);
        assert_eq!(linked, expected);
    }
    let parent = cached.parent().unwrap();
    let leftovers: Vec<_> = std::fs::read_dir(parent)
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.starts_with(".gitattributes."))
        .collect();
    assert!(leftovers.is_empty(), "part files left: {leftovers:?}");
}
