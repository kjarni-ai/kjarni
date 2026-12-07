//! Does prefix reuse actually reach the public API, and is it invisible?
//!
//! `PrefixCache` and `run_generation_loop_with_cache` were measured in
//! kjarni-models: a 2048 token prompt on Qwen2.5-0.5B costs 15.96s cold and 0.49s
//! with 1984 tokens already cached. But `Chat` and `Generator` both reach
//! generation through `DecoderGenerator::stream`, which passed `None` for the
//! cache regardless, so none of that saving was reachable without calling the
//! low-level loop by hand. These drive the public builder instead.
//!
//! Everything here is greedy. `temperature(0.0)` alone still samples: only
//! `greedy()` also sets `do_sample = false`, and under sampling two runs differ
//! for reasons that have nothing to do with the cache.

use kjarni::generator::Generator;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// What the prefix cache logged it reused: one entry per prompt,
/// `(reused, prompt length)`. Generation logs from its own thread, so entries
/// are not tied to a test; the tests here take [`SERIAL`] so only one runs at
/// a time.
static REUSED: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());

/// Held by every test in this file for its whole run.
static SERIAL: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

struct ReuseLog;

impl log::Log for ReuseLog {
    fn enabled(&self, m: &log::Metadata) -> bool {
        m.level() <= log::Level::Debug
    }

    fn log(&self, record: &log::Record) {
        let text = record.args().to_string();
        let Some(rest) = text.strip_prefix("prefix cache: reused ") else {
            return;
        };
        let mut words = rest.split_whitespace();
        let reused = words.next().and_then(|w| w.parse().ok());
        let total = words.nth(1).and_then(|w| w.parse().ok());
        if let (Some(reused), Some(total)) = (reused, total) {
            REUSED.lock().unwrap().push((reused, total));
        }
    }

    fn flush(&self) {}
}

/// Starts recording, and returns everything recorded so far.
fn reused_so_far() -> Vec<(usize, usize)> {
    static INSTALLED: OnceLock<()> = OnceLock::new();
    INSTALLED.get_or_init(|| {
        log::set_logger(&ReuseLog).expect("no other logger in this test binary");
        log::set_max_level(log::LevelFilter::Debug);
    });
    REUSED.lock().unwrap().clone()
}

/// A long shared head is the point: a second prompt sharing it should prefill
/// only the differing tail. Short prompts hide the saving in noise.
fn shared_document() -> String {
    "The following is a reference document about geography. \
     Paris is the capital of France. Berlin is the capital of Germany. \
     Rome is the capital of Italy. Madrid is the capital of Spain. "
        .repeat(12)
}

async fn generator(prefix_cache: bool) -> Generator {
    let mut b = Generator::builder("qwen2.5-0.5b-instruct")
        .greedy()
        .max_tokens(8);
    if prefix_cache {
        b = b.prefix_cache(true);
    }
    b.build().await.expect("build generator")
}

/// The property that matters: a warm cache must be a pure speedup. Same prompt,
/// same greedy decode, same text, whether or not a previous call left a prefix
/// behind. A cache that changes the answer is worse than no cache.
#[tokio::test]
#[cfg_attr(
    debug_assertions,
    ignore = "decoder generation is orders of magnitude slower unoptimised; run with --release"
)]
async fn reuse_is_faster_and_does_not_change_the_answer() {
    let _serial = SERIAL.lock().await;
    let shared = shared_document();
    let first_prompt = format!("{shared}\nQ: What is the capital of France?\nA:");
    let second_prompt = format!("{shared}\nQ: What is the capital of Italy?\nA:");

    // Reference: the second prompt answered with no cache at all.
    let reference = generator(false)
        .await
        .generate(&second_prompt)
        .await
        .expect("reference generation");

    let cached = generator(true).await;

    let cold_start = Instant::now();
    cached
        .generate(&first_prompt)
        .await
        .expect("first generation");
    let cold = cold_start.elapsed();

    let warm_start = Instant::now();
    let warm_answer = cached
        .generate(&second_prompt)
        .await
        .expect("second generation");
    let warm = warm_start.elapsed();

    println!("cold {cold:?}, warm {warm:?}");
    println!("reference: {reference:?}\nwarm:      {warm_answer:?}");

    assert!(
        !reference.trim().is_empty(),
        "reference generation was empty"
    );
    assert_eq!(
        reference.trim(),
        warm_answer.trim(),
        "reusing a prefix changed the answer"
    );

    // Deliberately loose: this asserts the prefix was reused at all, not any
    // particular speedup, so a busy machine cannot make it flake.
    assert!(
        warm < cold,
        "warm call ({warm:?}) was not faster than cold ({cold:?}), prefix likely not reused"
    );
}

/// A cold cache must behave exactly like no cache, which is what makes the option
/// safe to turn on without re-validating output.
#[tokio::test]
#[cfg_attr(
    debug_assertions,
    ignore = "decoder generation is orders of magnitude slower unoptimised; run with --release"
)]
async fn a_cold_cache_matches_no_cache() {
    let _serial = SERIAL.lock().await;
    let prompt = format!(
        "{}\nQ: What is the capital of Spain?\nA:",
        shared_document()
    );

    let without = generator(false)
        .await
        .generate(&prompt)
        .await
        .expect("plain generation");
    let with = generator(true)
        .await
        .generate(&prompt)
        .await
        .expect("cached generation");

    assert_eq!(
        without.trim(),
        with.trim(),
        "prefix caching changed the answer on a cold cache"
    );
}

/// A prompt that shares nothing with what the cache holds must not inherit it.
#[tokio::test]
#[cfg_attr(
    debug_assertions,
    ignore = "decoder generation is orders of magnitude slower unoptimised; run with --release"
)]
async fn a_diverging_prompt_does_not_inherit_the_cache() {
    let _serial = SERIAL.lock().await;
    let warmed = format!(
        "{}\nQ: What is the capital of France?\nA:",
        shared_document()
    );
    let unrelated = "Q: Write one sentence about the ocean.\nA:";

    let reference = generator(false)
        .await
        .generate(unrelated)
        .await
        .expect("reference generation");

    let cached = generator(true).await;
    cached.generate(&warmed).await.expect("warm the cache");
    let after = cached
        .generate(unrelated)
        .await
        .expect("generation after warming");

    println!("reference: {reference:?}\nafter:     {after:?}");
    assert_eq!(
        reference.trim(),
        after.trim(),
        "an unrelated prompt inherited the warmed cache"
    );
}

/// The headline case: a conversation re-sends its whole transcript every turn, so
/// turn N normally pays to prefill everything said before it.
///
/// Each turn after the first must reuse at least the whole previous prompt, as
/// the cache logs it, and the answers must be identical with and without the
/// cache. The turn times are printed, not asserted.
#[tokio::test]
#[cfg_attr(
    debug_assertions,
    ignore = "decoder generation is orders of magnitude slower unoptimised; run with --release"
)]
async fn a_conversation_only_prefills_the_new_turn() {
    let _serial = SERIAL.lock().await;
    use kjarni::chat::Chat;

    let system = "You are a helpful assistant. ".to_string()
        + &"Answer briefly and accurately using the reference below. \
            Paris is the capital of France. Berlin is the capital of Germany. \
            Rome is the capital of Italy. Madrid is the capital of Spain. "
            .repeat(10);

    let questions = [
        "What is the capital of France?",
        "And Germany?",
        "And Italy?",
    ];

    let mut answers: Vec<Vec<String>> = Vec::new();
    let mut reuse_per_turn: Vec<(usize, usize)> = Vec::new();

    for cached in [false, true] {
        let mut builder = Chat::builder("qwen2.5-0.5b-instruct")
            .system(&system)
            .greedy()
            .max_tokens(12);
        if cached {
            builder = builder.prefix_cache(true);
        }
        let chat = builder.build().await.expect("build chat");
        let mut conversation = chat.conversation();

        let mut said = Vec::new();
        let mut took = Vec::new();
        for q in questions {
            let before = reused_so_far().len();
            let start = Instant::now();
            let answer = conversation.send(q).await.expect("send turn");
            took.push(start.elapsed());
            said.push(answer.trim().to_string());
            if cached {
                let logged = reused_so_far();
                assert_eq!(logged.len(), before + 1, "one reuse entry per cached turn");
                reuse_per_turn.push(logged[before]);
            }
        }
        println!("cached={cached}: {took:?} {said:?}");
        if cached {
            println!("reused (tokens, of prompt): {reuse_per_turn:?}");
        }
        answers.push(said);
    }

    // Reuse must be invisible in the output, whatever it does to the clock.
    assert_eq!(
        answers[0], answers[1],
        "prefix caching changed a conversation's answers"
    );

    // Each later turn reuses at least the whole previous prompt: the system
    // prompt and every earlier turn are already in the cache. Counted, not
    // timed, so a busy machine cannot make this pass or fail.
    let reuse = &reuse_per_turn;
    assert_eq!(reuse[0].0, 0, "turn 1 found something in a fresh cache");
    for turn in 1..questions.len() {
        let (reused, _) = reuse[turn];
        let (_, previous_prompt) = reuse[turn - 1];
        assert!(
            reused >= previous_prompt,
            "turn {} reused {reused} tokens; the previous prompt alone was {previous_prompt}",
            turn + 1
        );
    }
}

/// The generated token ids for each prompt, in order, from one generator.
async fn token_ids(generator: &Generator, prompts: &[String]) -> Vec<Vec<u32>> {
    use futures::StreamExt;
    let mut all = Vec::new();
    for prompt in prompts {
        let mut stream = generator.stream(prompt).await.expect("start stream");
        let mut ids = Vec::new();
        while let Some(token) = stream.next().await {
            ids.push(token.expect("token").id);
        }
        all.push(ids);
    }
    all
}

/// Prompts that each extend the previous one by a little, as a conversation
/// does, so every call after the first prefills a short tail after a cached
/// prefix. The first set keeps the whole context under 128 tokens, the second
/// goes well past it: the CPU attends to a short context and a long one by
/// different paths.
fn growing_prompts(head: &str) -> Vec<String> {
    let mut prompt = head.to_string();
    let mut prompts = Vec::new();
    for q in [
        "Q: What is the capital of France?\nA:",
        " Paris.\nQ: And of Germany?\nA:",
        " Berlin.\nQ: And of Italy?\nA:",
        " Rome.\nQ: And of Spain?\nA:",
    ] {
        prompt.push_str(q);
        prompts.push(prompt.clone());
    }
    prompts
}

async fn assert_reuse_gives_the_same_tokens(gpu: bool) {
    let _serial = SERIAL.lock().await;
    for head in [
        "Answer in one word.\n".to_string(),
        format!("{}\n", shared_document()),
    ] {
        let prompts = growing_prompts(&head);
        let build = |cache: bool| {
            let mut b = Generator::builder("qwen2.5-0.5b-instruct")
                .greedy()
                .max_tokens(8)
                .quiet();
            b = if gpu { b.gpu() } else { b.cpu() };
            if cache {
                b = b.prefix_cache(true);
            }
            b.build()
        };
        // Without the cache, each prompt on a fresh generator.
        let plain = build(false).await.expect("build generator");
        let mut want = Vec::new();
        for p in &prompts {
            want.extend(token_ids(&plain, std::slice::from_ref(p)).await);
        }
        let before = reused_so_far().len();
        let cached = build(true).await.expect("build generator");
        let got = token_ids(&cached, &prompts).await;
        assert_eq!(
            got,
            want,
            "prefix reuse changed the generated tokens (gpu: {gpu}, head of {} bytes)",
            head.len()
        );
        // Every call after the first reused a prefix, so the test exercised reuse.
        let logged = &reused_so_far()[before..];
        assert_eq!(logged.len(), prompts.len());
        assert!(
            logged[1..].iter().all(|&(reused, _)| reused > 0),
            "a later prompt reused nothing: {logged:?}"
        );
    }
}

/// Reuse must not change a single generated token, on a short context and a
/// long one. Compared as token ids, not text.
#[tokio::test]
#[cfg_attr(
    debug_assertions,
    ignore = "decoder generation is orders of magnitude slower unoptimised; run with --release"
)]
async fn reuse_gives_the_same_tokens_on_the_cpu() {
    assert_reuse_gives_the_same_tokens(false).await;
}

#[tokio::test]
#[ignore = "needs a GPU"]
async fn reuse_gives_the_same_tokens_on_the_gpu() {
    assert_reuse_gives_the_same_tokens(true).await;
}
