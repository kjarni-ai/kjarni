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

    use super::{OutputConstraint, compact};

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
            Ok(Self { factory })
        }

        /// Starts constraining one output to `constraint`. Fails when the schema
        /// or grammar is invalid.
        pub fn start(&self, constraint: &OutputConstraint) -> Result<ConstrainedOutput> {
            let parser = self.factory.create_parser(grammar(constraint));
            let matcher = Matcher::new(parser);
            if let Some(e) = matcher.get_error() {
                return Err(anyhow!("invalid output constraint: {e}"));
            }
            Ok(ConstrainedOutput { matcher })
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

        /// Records the sampled token.
        pub fn accept(&mut self, token: u32) -> Result<()> {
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

        pub fn is_complete(&mut self) -> bool {
            match *self {}
        }
    }
}
