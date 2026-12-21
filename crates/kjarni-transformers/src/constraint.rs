//! Constrained decoding: at every step the logits of tokens that cannot
//! continue a grammar are set to minus infinity, so whatever the model writes
//! matches it. A JSON schema, any JSON object, or a Lark grammar can be asked
//! for, and the grammar engine is [llguidance](https://github.com/guidance-ai/llguidance).
//!
//! Building the token table for a vocabulary takes a moment, so it is done
//! once per tokenizer by [`ConstraintCompiler`] and shared; each generation
//! then starts a cheap [`ConstrainedOutput`] from it.
//!
//! The browser build leaves the grammar engine out, which would add 1.5 MB
//! to it: there an output constraint is refused.

use serde_json::{Value as Json, json};

#[cfg(not(target_arch = "wasm32"))]
pub use engine::{ConstrainedOutput, ConstraintCompiler};
#[cfg(target_arch = "wasm32")]
pub use unsupported::{ConstrainedOutput, ConstraintCompiler};

/// What the output must match.
#[derive(Clone, Debug, PartialEq)]
pub enum OutputConstraint {
    /// Any JSON object.
    JsonObject,
    /// JSON valid under this JSON Schema.
    JsonSchema(Json),
    /// A grammar in llguidance's Lark dialect, which can embed JSON schemas
    /// with `%json { ... }`.
    Lark(String),
}

/// A JSON schema or grammar the grammar engine does not take, with its reason.
/// Generation fails with it before any of the prompt is run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InvalidConstraint(pub String);

impl std::fmt::Display for InvalidConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "invalid output constraint: {}", self.0)
    }
}

impl std::error::Error for InvalidConstraint {}

impl OutputConstraint {
    /// The same constraint for a reply that opens inside a `<think>` block:
    /// free reasoning up to `</think>`, then the output. A Lark grammar is
    /// returned as it is, since it can say what it allows before itself.
    pub fn after_thinking(self) -> Self {
        let body = match &self {
            Self::JsonObject => json!({"type": "object"}),
            Self::JsonSchema(schema) => schema.clone(),
            Self::Lark(_) => return self,
        };
        Self::Lark(format!(
            "start: think WS answer\nthink[lazy]: TEXT \"</think>\"\nTEXT: /(.|\\n)*/\nWS: /[ \\t\\n]*/\nanswer: %json {}\n",
            compact(body)
        ))
    }
}

/// JSON written as Python's `json.dumps` writes it, `{"a": 1, "b": [2, 3]}`:
/// the spacing chat templates show the model, and with no room for runs of
/// whitespace that a small model can fall into. A schema that sets its own
/// `x-guidance` options keeps them.
pub(crate) fn compact(mut schema: Json) -> Json {
    if let Json::Object(map) = &mut schema {
        map.entry("x-guidance").or_insert_with(|| {
            json!({
                "whitespace_flexible": false,
                "item_separator": ", ",
                "key_separator": ": ",
            })
        });
    }
    schema
}

#[cfg(not(target_arch = "wasm32"))]
mod engine {
    use std::sync::Arc;

    use anyhow::{Result, anyhow};
    use llguidance::api::TopLevelGrammar;
    use llguidance::{Matcher, ParserFactory};
    use ndarray::Array1;
    use serde_json::{Value as Json, json};
    use tokenizers::Tokenizer;
    use toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

    use super::{InvalidConstraint, OutputConstraint, compact};

    fn grammar(constraint: &OutputConstraint) -> TopLevelGrammar {
        match constraint {
            OutputConstraint::JsonObject => {
                TopLevelGrammar::from_json_schema(compact(json!({"type": "object"})))
            }
            OutputConstraint::JsonSchema(schema) => {
                TopLevelGrammar::from_json_schema(compact(schema.clone()))
            }
            OutputConstraint::Lark(grammar) => TopLevelGrammar::from_lark(grammar.clone()),
        }
    }

    /// The vocabulary of one tokenizer, prepared for constraining. Cheap to
    /// share; build it once per model.
    pub struct ConstraintCompiler {
        factory: ParserFactory,
        words: Arc<Vec<Vec<u8>>>,
    }

    impl std::fmt::Debug for ConstraintCompiler {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("ConstraintCompiler").finish_non_exhaustive()
        }
    }

    impl ConstraintCompiler {
        /// Prepares `tokenizer`'s vocabulary. `n_vocab` is the length of the
        /// model's logits, which can be larger than the tokenizer's vocabulary;
        /// the extra ids are never allowed. `stop_tokens` end the output once the
        /// grammar is complete.
        pub fn new(tokenizer: &Tokenizer, n_vocab: usize, stop_tokens: &[u32]) -> Result<Self> {
            let first_stop = *stop_tokens
                .iter()
                .min()
                .ok_or_else(|| anyhow!("constrained decoding needs a stop token"))?;
            let tokenizer_json: Json = serde_json::from_str(
                &tokenizer
                    .to_string(false)
                    .map_err(|e| anyhow!("serialising the tokenizer: {e}"))?,
            )?;
            let mut words = llguidance::token_bytes_from_tokenizer_json(&tokenizer_json)?;
            if words.len() > n_vocab {
                return Err(anyhow!(
                    "tokenizer has {} tokens but the model only {n_vocab}",
                    words.len()
                ));
            }
            // Ids the model has logits for but the tokenizer never produces, and
            // gaps in the id range, become special tokens no grammar can reach.
            for (id, word) in words.iter_mut().enumerate() {
                if word.is_empty() {
                    *word = unreachable_token(id);
                }
            }
            while words.len() < n_vocab {
                words.push(unreachable_token(words.len()));
            }

            let info = TokRxInfo::new(n_vocab as u32, first_stop);
            let mut stops: Vec<TokenId> = stop_tokens.to_vec();
            stops.sort_unstable();
            stops.dedup();
            let trie = TokTrie::from(&info, &words).with_eos_tokens(&stops);
            let env: TokEnv = Arc::new(Env {
                trie,
                tokenizer: tokenizer.clone(),
            });
            let mut factory = ParserFactory::new_simple(&env)?;
            factory.quiet();
            Ok(Self {
                factory,
                words: Arc::new(words),
            })
        }

        /// Starts constraining one output to `constraint`. Fails with
        /// [`InvalidConstraint`] when the schema or grammar is invalid.
        pub fn start(&self, constraint: &OutputConstraint) -> Result<ConstrainedOutput> {
            let parser = self.factory.create_parser(grammar(constraint));
            let matcher = Matcher::new(parser);
            if let Some(e) = matcher.get_error() {
                return Err(InvalidConstraint(e).into());
            }
            Ok(ConstrainedOutput {
                matcher,
                words: self.words.clone(),
                json: (!matches!(constraint, OutputConstraint::Lark(_))).then(JsonState::default),
            })
        }
    }

    /// Where a JSON output stands: how deeply nested, and whether inside a
    /// string. Followed byte by byte, which is enough for closing mode.
    #[derive(Debug, Default, Clone, Copy)]
    struct JsonState {
        depth: i32,
        in_string: bool,
        escaped: bool,
    }

    impl JsonState {
        fn after(mut self, bytes: &[u8]) -> Self {
            for &b in bytes {
                if self.in_string {
                    match (self.escaped, b) {
                        (true, _) => self.escaped = false,
                        (false, b'\\') => self.escaped = true,
                        (false, b'"') => self.in_string = false,
                        _ => {}
                    }
                } else {
                    match b {
                        b'"' => self.in_string = true,
                        b'{' | b'[' => self.depth += 1,
                        b'}' | b']' => self.depth -= 1,
                        _ => {}
                    }
                }
            }
            self
        }

        /// How far a token's bytes take the output towards finished, which
        /// closing mode maximises: strings closed, nesting closed and members
        /// finished, less nesting opened; then closing over moving on; then
        /// ending outside a string; then the longer token, which writes more
        /// of what the grammar requires in one step.
        fn progress(self, bytes: &[u8]) -> (i32, i32, bool, usize) {
            let (mut steps, mut closed) = (0, 0);
            let mut state = self;
            for &b in bytes {
                let before = state;
                state = state.after(&[b]);
                if before.in_string && !state.in_string {
                    steps += 1;
                } else if state.depth < before.depth {
                    steps += 1;
                    closed += 1;
                } else if state.depth > before.depth {
                    steps -= 1;
                } else if b == b',' && !before.in_string {
                    steps += 1;
                }
            }
            (steps, closed, !state.in_string, bytes.len())
        }
    }

    fn unreachable_token(id: usize) -> Vec<u8> {
        let mut word = format!(".<[{id}]>").into_bytes();
        word[0] = TokTrie::SPECIAL_TOKEN_MARKER;
        word
    }

    /// The vocabulary as llguidance sees it.
    struct Env {
        trie: TokTrie,
        tokenizer: Tokenizer,
    }

    impl TokenizerEnv for Env {
        fn tok_trie(&self) -> &TokTrie {
            &self.trie
        }

        fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
            self.trie.tokenize_with_greedy_fallback(s, |text| {
                self.tokenizer
                    .encode(text, false)
                    .map(|e| e.get_ids().to_vec())
                    .unwrap_or_default()
            })
        }
    }

    /// One output being constrained: mask the logits, sample, then
    /// [`accept`](Self::accept) the token, every step.
    pub struct ConstrainedOutput {
        matcher: Matcher,
        words: Arc<Vec<Vec<u8>>>,
        /// For a JSON output, where it stands; `None` for a Lark grammar.
        json: Option<JsonState>,
    }

    impl ConstrainedOutput {
        /// Sets the logit of every token that cannot continue the grammar to
        /// minus infinity. Once the grammar is complete only stop tokens remain.
        pub fn mask(&mut self, logits: &mut Array1<f32>) -> Result<()> {
            let allowed = self
                .matcher
                .compute_mask_or_eos()
                .map_err(|e| anyhow!("output constraint: {e}"))?;
            for (id, logit) in logits.iter_mut().enumerate() {
                if !allowed.is_allowed(id as TokenId) {
                    *logit = f32::NEG_INFINITY;
                }
            }
            Ok(())
        }

        /// [`mask`](Self::mask), then of the tokens left, keeps those that go
        /// furthest towards finishing a JSON output: closing strings and
        /// nesting and finishing members, without opening more nesting. Used
        /// near the end of the token budget, so the output finishes rather
        /// than stop half written, as an unbounded number or string under
        /// sampling would. A Lark grammar is masked as `mask` does.
        pub fn mask_closing(&mut self, logits: &mut Array1<f32>) -> Result<()> {
            self.mask(logits)?;
            let Some(state) = self.json else {
                return Ok(());
            };
            let progress = |id: usize| {
                let word = self.words.get(id).map(Vec::as_slice).unwrap_or(&[]);
                state.progress(word)
            };
            let Some(best) = logits
                .iter()
                .enumerate()
                .filter(|(_, l)| l.is_finite())
                .map(|(id, _)| progress(id))
                .max()
            else {
                return Ok(());
            };
            for (id, logit) in logits.iter_mut().enumerate() {
                if logit.is_finite() && progress(id) != best {
                    *logit = f32::NEG_INFINITY;
                }
            }
            Ok(())
        }

        /// Records the sampled token.
        pub fn accept(&mut self, token: u32) -> Result<()> {
            if let (Some(state), Some(word)) = (self.json, self.words.get(token as usize)) {
                self.json = Some(state.after(word));
            }
            self.matcher
                .consume_token(token)
                .map_err(|e| anyhow!("output constraint: {e}"))
        }

        /// Whether the output so far is a complete match.
        pub fn is_complete(&mut self) -> bool {
            self.matcher.is_accepting().unwrap_or(false)
        }
    }
}

/// The browser build's stand-ins: preparing a vocabulary fails, so no
/// constrained output is ever started.
#[cfg(target_arch = "wasm32")]
mod unsupported {
    use anyhow::{Result, anyhow};
    use ndarray::Array1;
    use tokenizers::Tokenizer;

    use super::OutputConstraint;

    #[derive(Debug)]
    pub struct ConstraintCompiler;

    impl ConstraintCompiler {
        pub fn new(_: &Tokenizer, _: usize, _: &[u32]) -> Result<Self> {
            Err(anyhow!(
                "constrained output is not available in the browser build"
            ))
        }

        pub fn start(&self, _: &OutputConstraint) -> Result<ConstrainedOutput> {
            Err(anyhow!(
                "constrained output is not available in the browser build"
            ))
        }
    }

    /// Never built: [`ConstraintCompiler::new`] always fails here.
    pub enum ConstrainedOutput {}

    impl ConstrainedOutput {
        pub fn mask(&mut self, _: &mut Array1<f32>) -> Result<()> {
            match *self {}
        }

        pub fn accept(&mut self, _: u32) -> Result<()> {
            match *self {}
        }

        pub fn mask_closing(&mut self, _: &mut Array1<f32>) -> Result<()> {
            match *self {}
        }

        pub fn is_complete(&mut self) -> bool {
            match *self {}
        }
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use ndarray::Array1;
    use std::str::FromStr;
    use tokenizers::Tokenizer;

    /// One token per JSON character, plus a few multi-character ones, and a
    /// stop token last. Byte-level, as llguidance reads it: every character
    /// here is its own byte-level form but the space, `Ġ`.
    fn json_tokenizer() -> (Tokenizer, u32) {
        let mut words: Vec<String> = "{}[]\":,.-+eE0123456789abcdefghijklmnopqrstuvwxyz"
            .chars()
            .map(String::from)
            .collect();
        // The byte-level form of a space.
        words.push("\u{120}".into());
        // Pieces a real tokenizer has as one token, so the output's fixed
        // parts cost what they would with one.
        words.extend(
            [
                "12",
                "345",
                "6789",
                "\"}",
                "\",",
                "ab",
                "\",\u{120}\"",
                "\":\u{120}",
                "name",
                "population",
                "tags",
                "\u{120}\"",
            ]
            .map(String::from),
        );
        let eos = words.len() as u32;
        let vocab: serde_json::Map<String, Json> = words
            .iter()
            .enumerate()
            .map(|(i, w)| (w.clone(), json!(i)))
            .chain([("</s>".to_string(), json!(eos))])
            .collect();
        let json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [{
                "id": eos, "content": "</s>", "single_word": false, "lstrip": false,
                "rstrip": false, "normalized": false, "special": true
            }],
            "normalizer": null,
            // Byte-level, then the multi-character pieces or else each
            // character alone, so `encode`, which llguidance uses for the
            // grammar's literal text, tokenizes it as a real tokenizer would.
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "ByteLevel", "add_prefix_space": false,
                 "trim_offsets": false, "use_regex": false},
                {"type": "Split",
                 "pattern": {"Regex": "name|population|tags|\":\u{120}|\",\u{120}\"|\u{120}\"|."},
                 "behavior": "Isolated", "invert": false}
            ]},
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel", "add_prefix_space": false,
                "trim_offsets": false, "use_regex": false
            },
            "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "</s>"}
        });
        (Tokenizer::from_str(&json.to_string()).unwrap(), eos)
    }

    /// Greedy decoding with a "model" that always wants one more digit: the
    /// worst case for an unbounded number. Closing mode in the last
    /// `reserve` steps, when `reserve` is set.
    fn run(constraint: &OutputConstraint, budget: usize, reserve: Option<usize>) -> String {
        let (tokenizer, eos) = json_tokenizer();
        let n_vocab = eos as usize + 1;
        let compiler = ConstraintCompiler::new(&tokenizer, n_vocab, &[eos]).unwrap();
        let mut out = compiler.start(constraint).unwrap();
        let mut text = String::new();
        for step in 0..budget {
            // Digits score highest, then letters, then everything else.
            let mut logits = Array1::from_shape_fn(n_vocab, |id| {
                let w = tokenizer.id_to_token(id as u32).unwrap_or_default();
                if w.chars().all(|c| c.is_ascii_digit()) {
                    3.0 + w.len() as f32
                } else if w.chars().all(|c| c.is_ascii_alphabetic()) {
                    2.0
                } else {
                    0.0
                }
            });
            let left = budget - step;
            if reserve.is_some_and(|r| left <= r) {
                out.mask_closing(&mut logits).unwrap();
            } else {
                out.mask(&mut logits).unwrap();
            }
            let token = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap();
            if token == eos {
                break;
            }
            out.accept(token).unwrap();
            text.push_str(
                &tokenizer
                    .id_to_token(token)
                    .unwrap()
                    .replace('\u{120}', " "),
            );
        }
        text
    }

    fn schema() -> OutputConstraint {
        OutputConstraint::JsonSchema(json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "population": {"type": "number"},
                "tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["name", "population", "tags"],
            "additionalProperties": false
        }))
    }

    /// Without closing mode, the number never ends and the budget runs out
    /// with the object open: the failure this guards against.
    #[test]
    fn an_unbounded_number_runs_past_the_budget_unsteered() {
        let text = run(&schema(), 80, None);
        assert!(
            text.starts_with("{\"name\": \"") && text.ends_with("6789"),
            "{text}"
        );
        assert!(serde_json::from_str::<Json>(&text).is_err(), "{text}");
    }

    /// With the last steps in closing mode, the same output finishes and
    /// parses, at every budget whose reserve holds the members still to come.
    #[test]
    fn closing_mode_finishes_the_output_within_the_budget() {
        for budget in 64..200 {
            let reserve = crate::decoder::generator::closing_reserve(budget);
            let text = run(&schema(), budget, Some(reserve));
            let value: Json = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("budget {budget}: {e}: {text}"));
            assert!(value["population"].is_number(), "{text}");
            assert!(value["tags"].is_array(), "{text}");
        }
    }

    /// An invalid schema or grammar is told apart from other failures, with
    /// the engine's reason.
    #[test]
    fn an_invalid_schema_or_grammar_says_why() {
        let (tokenizer, eos) = json_tokenizer();
        let compiler = ConstraintCompiler::new(&tokenizer, eos as usize + 1, &[eos]).unwrap();
        for (constraint, reason) in [
            (
                OutputConstraint::JsonSchema(json!({"type": "nonsense"})),
                "nonsense",
            ),
            (OutputConstraint::Lark("start: missing".into()), "missing"),
        ] {
            let Err(e) = compiler.start(&constraint) else {
                panic!("{constraint:?} was accepted");
            };
            let invalid = e.downcast_ref::<InvalidConstraint>().expect("its type");
            assert!(invalid.0.contains(reason), "{invalid}");
        }
        assert!(compiler.start(&schema()).is_ok());
    }

    /// Closing mode only narrows what the grammar allows: an object that
    /// needs more members is not closed early.
    #[test]
    fn closing_mode_never_breaks_the_grammar() {
        for budget in 32..60 {
            let text = run(&schema(), budget, Some(budget));
            let value: Json = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("budget {budget}: {e}: {text}"));
            assert_eq!(value.as_object().unwrap().len(), 3, "{text}");
        }
    }
}
