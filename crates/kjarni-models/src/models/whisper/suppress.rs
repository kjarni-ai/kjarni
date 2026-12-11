//! Tokens Whisper never emits: OpenAI's `non_speech_tokens`, the
//! `suppress_tokens` of every Whisper `generation_config.json`.

use tokenizers::Tokenizer;

/// Symbols that are not speech, alone or after a space.
const SYMBOLS: &[&str] = &[
    "\"",
    "#",
    "(",
    ")",
    "*",
    "+",
    "/",
    ":",
    ";",
    "<",
    "=",
    ">",
    "@",
    "[",
    "\\",
    "]",
    "^",
    "_",
    "`",
    "{",
    "|",
    "}",
    "~",
    "「",
    "」",
    "『",
    "』",
    "<<",
    ">>",
    "<<<",
    ">>>",
    "--",
    "---",
    "-(",
    "-[",
    "('",
    "(\"",
    "((",
    "))",
    "(((",
    ")))",
    "[[",
    "]]",
    "{{",
    "}}",
    "♪♪",
    "♪♪♪",
];

/// Music symbols: their first token is suppressed even when they take more.
const MUSIC: &[&str] = &["♩", "♪", "♫", "♬", "♭", "♮", "♯"];

/// What greedy decoding may not pick.
#[derive(Debug, Clone, Default)]
pub(super) struct Suppressed {
    /// Indexed by token id; ids past the end are allowed.
    tokens: Vec<bool>,
    /// A lone space, which may not open a transcript (`begin_suppress_tokens`).
    blank: Option<u32>,
}

impl Suppressed {
    /// The non-speech tokens of `tokenizer`, as OpenAI's tokenizer.py
    /// finds them: each symbol, with and without a leading space, that is a
    /// single token, the first token of each music symbol, and " -" and " '".
    pub(super) fn from_tokenizer(tokenizer: &Tokenizer) -> Self {
        let encode = |s: &str| {
            tokenizer
                .encode(s, false)
                .map(|e| e.get_ids().to_vec())
                .unwrap_or_default()
        };
        let mut ids: Vec<u32> = Vec::new();
        for s in [" -", " '"] {
            ids.extend(encode(s).first());
        }
        for (symbols, music) in [(SYMBOLS, false), (MUSIC, true)] {
            for s in symbols {
                for tokens in [encode(s), encode(&format!(" {s}"))] {
                    if tokens.len() == 1 || (music && !tokens.is_empty()) {
                        ids.push(tokens[0]);
                    }
                }
            }
        }
        let mut tokens = vec![false; ids.iter().max().map_or(0, |&m| m as usize + 1)];
        for id in ids {
            tokens[id as usize] = true;
        }
        let blank = encode(" ");
        Self {
            tokens,
            blank: (blank.len() == 1).then(|| blank[0]),
        }
    }

    /// Whether `id` may not be picked at all.
    pub(super) fn always(&self, id: u32) -> bool {
        self.tokens.get(id as usize).copied().unwrap_or(false)
    }

    /// Whether `id` may not open a transcript.
    pub(super) fn at_start(&self, id: u32) -> bool {
        self.blank == Some(id) || self.always(id)
    }

    /// The suppressed ids, in order.
    #[cfg(test)]
    pub(super) fn ids(&self) -> Vec<u32> {
        (0..self.tokens.len() as u32)
            .filter(|&i| self.always(i))
            .collect()
    }

    #[cfg(test)]
    pub(super) fn of(ids: &[u32]) -> Self {
        let mut tokens = vec![false; ids.iter().max().map_or(0, |&m| m as usize + 1)];
        for &id in ids {
            tokens[id as usize] = true;
        }
        Self {
            tokens,
            blank: Some(220),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The text ids of `suppress_tokens` in the generation_config.json of
    /// openai/whisper-small and openai/whisper-large-v3, which are the same.
    const HF_SUPPRESS: &[u32] = &[
        1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63, 90, 91, 92, 93, 359,
        503, 522, 542, 873, 893, 902, 918, 922, 931, 1350, 1853, 1982, 2460, 2627, 3246, 3253,
        3268, 3536, 3846, 3961, 4183, 4667, 6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938,
        12033, 12331, 12562, 13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
        21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470, 36865, 42863, 47425,
        49870, 50254,
    ];

    #[test]
    #[ignore = "needs whisper-small and whisper-large-v3-turbo in the local model cache"]
    fn the_non_speech_tokens_are_the_generation_configs() {
        let cache = kjarni_transformers::models::get_default_cache_dir();
        for model in ["openai_whisper-small", "openai_whisper-large-v3-turbo"] {
            let tokenizer = Tokenizer::from_file(cache.join(model).join("tokenizer.json")).unwrap();
            let suppressed = Suppressed::from_tokenizer(&tokenizer);
            assert_eq!(suppressed.ids(), HF_SUPPRESS, "{model}");
            // begin_suppress_tokens is [220, <|endoftext|>].
            assert!(
                suppressed.at_start(220) && !suppressed.always(220),
                "{model}"
            );
        }
    }
}
