use super::*;

const RERANKER: &str = "minilm-l6-v2-cross-encoder";

fn write(dir: &Path, name: &str, text: &str) {
    let path = dir.join(name);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn names(found: &FolderResults) -> Vec<String> {
    found
        .results
        .iter()
        .map(|h| h.source.file_name().unwrap().to_string_lossy().into_owned())
        .collect()
}

/// A second search after files change updates the index rather than
/// rebuilding it, and finds what was written since.
#[tokio::test(flavor = "multi_thread")]
async fn follows_edits_to_the_folder() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().canonicalize().unwrap();
    write(&notes, "boat.md", "The ferry leaves the harbour at nine.");
    write(&notes, "bread.md", "Knead the dough and let it rise.");
    let search = FolderSearch::new().cache_dir(cache.path());

    let first = search
        .search(&notes, "when does the ferry go", 1)
        .await
        .unwrap();
    assert_eq!(first.update, Some(IndexUpdate::Built { files: 2 }));
    assert_eq!(names(&first), ["boat.md"]);
    assert_eq!(first.indexed_folder, notes);

    let unchanged = search.search(&notes, "baking", 1).await.unwrap();
    assert_eq!(unchanged.update, None);

    write(&notes, "bread.md", "Rye bread needs a sourdough starter.");
    write(&notes, "bike.md", "Pump the bicycle tyres every week.");
    let updated = search.search(&notes, "sourdough starter", 1).await.unwrap();
    assert_eq!(
        updated.update,
        Some(IndexUpdate::Updated {
            added: 1,
            changed: 1,
            removed: 0
        })
    );
    assert_eq!(names(&updated), ["bread.md"]);
    assert!(updated.results[0].text.contains("Rye bread"));

    std::fs::remove_file(notes.join("boat.md")).unwrap();
    let removed = search.search(&notes, "ferry harbour", 3).await.unwrap();
    assert_eq!(
        removed.update,
        Some(IndexUpdate::Updated {
            added: 0,
            changed: 0,
            removed: 1
        })
    );
    assert!(!names(&removed).contains(&"boat.md".to_string()));
}

/// A folder inside an indexed one is searched through the parent's index,
/// and only its own files come back.
#[tokio::test(flavor = "multi_thread")]
async fn a_subfolder_uses_its_parents_index() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    write(
        &root,
        "travel/boat.md",
        "The ferry leaves the harbour at nine.",
    );
    write(
        &root,
        "travel/train.md",
        "The night train to the coast is slow.",
    );
    write(
        &root,
        "kitchen/bread.md",
        "Knead the dough and let it rise.",
    );
    let search = FolderSearch::new().cache_dir(cache.path());

    search.search(&root, "anything", 1).await.unwrap();
    let travel = root.join("travel");
    let found = search.search(&travel, "baking bread", 5).await.unwrap();
    assert_eq!(found.indexed_folder, root);
    assert_eq!(found.update, None);
    let mut got = names(&found);
    got.sort();
    assert_eq!(got, ["boat.md", "train.md"]);
    assert!(!search.index_path(&travel).exists());
}

/// With a reranker, the hits carry the cross-encoder's scores for the query
/// and passage, best first.
#[tokio::test(flavor = "multi_thread")]
async fn reranks_with_the_cross_encoder() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().canonicalize().unwrap();
    write(&notes, "boat.md", "The ferry leaves the harbour at nine.");
    write(&notes, "bread.md", "Knead the dough and let it rise.");
    write(&notes, "bike.md", "Pump the bicycle tyres every week.");
    let search = FolderSearch::new()
        .cache_dir(cache.path())
        .reranker(RERANKER);
    let query = "what time does the boat sail";

    let found = search.search(&notes, query, 3).await.unwrap();
    assert_eq!(names(&found)[0], "boat.md");

    let reranker = crate::reranker::Reranker::builder(RERANKER)
        .quiet(true)
        .build()
        .await
        .unwrap();
    for hit in &found.results {
        let direct = reranker.rerank(query, &[hit.text.as_str()]).await.unwrap();
        // Scored alone, a pair has no padding beside it; the scores agree to rounding.
        let diff = (hit.score - direct[0].score).abs();
        assert!(
            diff <= 1e-5 * direct[0].score.abs().max(1.0),
            "{}",
            hit.source.display()
        );
    }
    assert!(found.results.windows(2).all(|w| w[0].score >= w[1].score));
}

/// A folder over the limit is refused before any model loads, naming its
/// largest subfolders with their document counts.
#[tokio::test]
async fn a_folder_with_too_many_documents_names_smaller_ones() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().canonicalize().unwrap();
    for i in 0..3 {
        write(&root, &format!("notes/{i}.md"), "a note");
    }
    write(&root, "code/main.rs", "fn main() {}");
    write(&root, "photos/cat.jpg", "not text");
    write(&root, "top.txt", "at the top");
    let search = FolderSearch::new().cache_dir(cache.path()).max_documents(4);

    let err = search.search(&root, "x", 1).await.unwrap_err().to_string();
    let expected = format!(
        "{} holds 5 documents, more than the 4 a search indexes at once. \
         Search a folder inside it instead; the largest are {} (3), {} (1).",
        root.display(),
        root.join("notes").display(),
        root.join("code").display()
    );
    assert_eq!(err, expected);
    assert!(!search.index_path(&root).exists());
}

#[test]
fn scan_counts_what_the_indexer_would_read() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    write(d, "a.md", "one");
    let before = scan(d, DEFAULT_MODEL);
    assert_eq!(before.documents, 1);
    assert!(before.documents_by_subfolder.is_empty());

    // Excluded and hidden folders count for nothing.
    write(d, "target/debug/x.rs", "generated");
    write(d, ".git/HEAD", "ref");
    let hidden = scan(d, DEFAULT_MODEL);
    assert_eq!(hidden.stamp, before.stamp);
    assert_eq!(hidden.documents, 1);

    // A photo changes the stamp but is no document; a note in a subfolder is both.
    write(d, "pics/cat.jpg", "jpeg");
    let photo = scan(d, DEFAULT_MODEL);
    assert_ne!(photo.stamp, before.stamp);
    assert_eq!(photo.documents, 1);
    write(d, "pics/notes/b.md", "two");
    let note = scan(d, DEFAULT_MODEL);
    assert_eq!(note.documents, 2);
    assert_eq!(note.documents_by_subfolder.get("pics"), Some(&1));

    assert_ne!(scan(d, "other-model").stamp, note.stamp);
}

/// Recordings count as documents, whatever their size, only when they are
/// transcribed, and turning transcription on or off changes the stamp.
#[test]
fn scan_counts_recordings_when_they_are_transcribed() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    write(d, "a.md", "one");
    write(d, "talks/standup.mp3", "mp3");
    let video = std::fs::File::create(d.join("talks/demo.mp4")).unwrap();
    video.set_len(MAX_FILE_BYTES + 1).unwrap();

    let text_only = scan(d, DEFAULT_MODEL);
    assert_eq!(text_only.documents, 1);
    let with_audio = scan_with(d, DEFAULT_MODEL, Some(DEFAULT_TRANSCRIPTION_MODEL));
    assert_eq!(with_audio.documents, 3);
    assert_eq!(with_audio.documents_by_subfolder.get("talks"), Some(&2));
    assert_ne!(with_audio.stamp, text_only.stamp);
    assert_ne!(
        scan_with(d, DEFAULT_MODEL, Some("qwen3-asr-0.6b")).stamp,
        with_audio.stamp
    );
}

#[test]
fn times_read_as_a_clock() {
    assert_eq!(clock(0.0), "0:00");
    assert_eq!(clock(9.99), "0:09");
    assert_eq!(clock(761.4), "12:41");
    assert_eq!(clock(3723.0), "1:02:03");
    assert_eq!(clock(-1.0), "0:00");
    assert_eq!(place(Some(3), None), ", page 3");
    assert_eq!(place(None, Some(761.4)), " at 12:41");
    assert_eq!(place(None, None), "");
}

/// Recordings in a folder are transcribed on its first search: a phrase
/// spoken in one is found, with when it is spoken, as is speech in a video.
/// An unchanged recording is not transcribed again, and with recordings off
/// only the note is searched.
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires model weights"]
async fn finds_what_is_said_in_recordings_and_when() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let folder = dir.path().canonicalize().unwrap();
    for name in ["gettysburg_40s.mp3", "speech_video.webm"] {
        std::fs::copy(fixtures.join(name), folder.join(name)).unwrap();
    }
    write(
        &folder,
        "notes.md",
        "Bring the projector to the meeting room.",
    );
    let search = FolderSearch::new().cache_dir(cache.path());

    let found = search
        .search(&folder, "a new nation conceived in liberty", 1)
        .await
        .unwrap();
    assert_eq!(found.update, Some(IndexUpdate::Built { files: 3 }));
    assert_eq!(names(&found), ["gettysburg_40s.mp3"]);
    let hit = &found.results[0];
    assert!(hit.text.contains("conceived in liberty"), "{}", hit.text);
    let (start, end) = (hit.start.unwrap(), hit.end.unwrap());
    // The passage starts where whisper-small hears "a new nation", 29 s in,
    // as passages span at most 30 s.
    assert!(
        (25.0..32.0).contains(&start) && end <= 41.0,
        "{start}..{end}"
    );
    assert_eq!(hit.place(), format!(" at {}", clock(start)));

    let found = search
        .search(&folder, "ask not what your country can do for you", 1)
        .await
        .unwrap();
    assert_eq!(found.update, None);
    assert_eq!(names(&found), ["speech_video.webm"]);
    assert!(found.results[0].start.unwrap() < 5.0);
    assert!(found.results[0].place().starts_with(" at 0:"));

    let text_only = FolderSearch::new().cache_dir(cache.path()).audio(false);
    let found = text_only.search(&folder, "liberty", 3).await.unwrap();
    assert_eq!(names(&found), ["notes.md"]);
    assert_eq!(found.results[0].start, None);
}

#[test]
fn helpers() {
    assert!(wildcard("*.min.js", "app.min.js") && !wildcard("*.min.js", "app.js"));
    assert!(wildcard("target", "target") && !wildcard("target", "targets"));
    assert_eq!(folder_key(Path::new("/a")), folder_key(Path::new("/a")));
    assert_ne!(folder_key(Path::new("/a")), folder_key(Path::new("/b")));
    assert_eq!(within(Path::new("/home/me/notes")), "/home/me/notes/**");
    assert!(within_is_literal(Path::new(r"\\?\C:\Users\me\notes")));
    assert!(!within_is_literal(Path::new("/home/me/[draft]")));
    assert_eq!(
        IndexUpdate::Updated {
            added: 1,
            changed: 2,
            removed: 3
        }
        .describe(Path::new("/n")),
        "Updated the index of /n: 1 new, 2 changed, 3 removed"
    );
}

/// An index is listed with its folder, and forgetting the folder deletes the
/// index but not the files; a forgotten folder is indexed afresh next time.
#[tokio::test(flavor = "multi_thread")]
async fn lists_and_forgets_indexes() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().canonicalize().unwrap();
    write(&notes, "boat.md", "The ferry leaves the harbour at nine.");
    write(&notes, "bread.md", "Knead the dough and let it rise.");
    let search = FolderSearch::new().cache_dir(cache.path());
    assert_eq!(search.indexes().unwrap(), []);

    search.search(&notes, "ferry", 1).await.unwrap();
    let listed = search.indexes().unwrap();
    assert_eq!(listed.len(), 1);
    let only = &listed[0];
    assert_eq!(only.folder.as_deref(), Some(notes.as_path()));
    assert_eq!(only.index, search.index_path(&notes));
    assert_eq!(only.documents, 2);
    assert_eq!(only.model, DEFAULT_MODEL);
    assert!(only.bytes > 0);
    assert!(only.updated > 1_700_000_000);

    // Another spelling of the same folder finds the same index.
    assert!(search.forget(&notes.join(".")).await.unwrap());
    assert_eq!(search.indexes().unwrap(), []);
    assert!(notes.join("boat.md").exists(), "the files stay");
    let leftovers: Vec<_> = std::fs::read_dir(cache.path()).unwrap().collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
    assert!(!search.forget(&notes).await.unwrap());

    let again = search.search(&notes, "ferry", 1).await.unwrap();
    assert_eq!(again.update, Some(IndexUpdate::Built { files: 2 }));
}

/// A folder that was moved away can still be forgotten by its old path.
#[tokio::test(flavor = "multi_thread")]
async fn forgets_a_folder_that_no_longer_exists() {
    let cache = tempfile::tempdir().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let notes = dir.path().canonicalize().unwrap().join("notes");
    write(&notes, "boat.md", "The ferry leaves the harbour at nine.");
    let search = FolderSearch::new().cache_dir(cache.path());
    search.search(&notes, "ferry", 1).await.unwrap();

    std::fs::rename(&notes, notes.with_file_name("moved")).unwrap();
    assert!(search.forget(&notes).await.unwrap());
    assert_eq!(search.indexes().unwrap(), []);
}

/// An index from before folders were recorded is listed without one.
#[test]
fn an_index_without_its_folder_is_listed_without_one() {
    let cache = tempfile::tempdir().unwrap();
    let index = cache.path().join("0123456789abcdef");
    std::fs::create_dir_all(&index).unwrap();
    std::fs::write(
        index.join("config.json"),
        r#"{"embedding_model":"minilm-l6-v2"}"#,
    )
    .unwrap();
    std::fs::create_dir_all(cache.path().join("not-an-index")).unwrap();
    let listed = FolderSearch::new()
        .cache_dir(cache.path())
        .indexes()
        .unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].folder, None);
    assert_eq!(listed[0].model, "minilm-l6-v2");
    assert_eq!(listed[0].documents, 0);
}
