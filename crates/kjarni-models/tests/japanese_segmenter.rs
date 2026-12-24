//! nagisa's word segmenter against nagisa 0.3.2 itself: `words` gives
//! `nagisa.tagging(text).words` for every line of
//! `fixtures/japanese_segmenter.jsonl`, which `japanese_segmenter_reference.py`
//! writes from the FLEURS ja_jp dev transcripts.

use kjarni_models::text::japanese::JapaneseSegmenter;

#[tokio::test]
#[ignore = "downloads nagisa-ja (13 MB)"]
async fn words_are_nagisas() {
    let segmenter = JapaneseSegmenter::from_registry(None, true).await.unwrap();
    let fixture = include_str!("fixtures/japanese_segmenter.jsonl");
    let mut lines = 0;
    for line in fixture.lines() {
        let row: serde_json::Value = serde_json::from_str(line).unwrap();
        let text = row["text"].as_str().unwrap();
        let want: Vec<&str> = row["words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|w| w.as_str().unwrap())
            .collect();
        assert_eq!(segmenter.words(text), want, "{text}");
        // Each word's span is where it is written, in order.
        let spans = segmenter.word_spans(text);
        assert_eq!(spans.len(), want.len(), "{text}");
        assert!(spans.windows(2).all(|w| w[0].end <= w[1].start), "{text}");
        lines += 1;
    }
    assert!(lines > 250, "{lines} lines");
}

#[tokio::test]
#[ignore = "downloads nagisa-ja (13 MB)"]
async fn spans_are_where_the_words_are_written() {
    let segmenter = JapaneseSegmenter::from_registry(None, true).await.unwrap();
    let text = "ｶﾀｶﾅの半角とＡＢＣ";
    let written: Vec<&str> = segmenter
        .word_spans(text)
        .into_iter()
        .map(|r| &text[r])
        .collect();
    assert_eq!(
        segmenter.words(text),
        ["カタカナ", "の", "半角", "と", "ABC"]
    );
    assert_eq!(written, ["ｶﾀｶﾅ", "の", "半角", "と", "ＡＢＣ"]);
}

/// The aligner's Japanese words are nagisa's, less punctuation, and their
/// spans cover the transcript.
#[tokio::test]
#[ignore = "downloads nagisa-ja (13 MB)"]
async fn the_aligner_reads_nagisas_words() {
    use kjarni_models::models::qwen3_asr::aligner::split_japanese_words;
    let segmenter = JapaneseSegmenter::from_registry(None, true).await.unwrap();
    let text = "日本には約7,000の島々があり、その最大は本州列島で、";
    let words = split_japanese_words(text, &segmenter);
    let read: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
    assert_eq!(
        read,
        [
            "日本", "に", "は", "約", "7", "0", "0", "0", "の", "島々", "が", "あり", "その",
            "最大", "は", "本州", "列島", "で"
        ]
    );
    let joined: String = words.iter().map(|w| &text[w.span.clone()]).collect();
    assert_eq!(joined, text);
    assert_eq!(&text[words[4].span.clone()], "7,");
}
