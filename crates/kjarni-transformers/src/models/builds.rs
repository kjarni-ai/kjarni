//! The builds a registry model runs from, its original weights and its GGUF,
//! and the names that pick one: `qwen3.5-4b` lets Kjarni choose,
//! `qwen3.5-4b-gguf` (or `-q4`) is the GGUF and `qwen3.5-4b-full` the original
//! weights.

use super::registry::ModelType;
use std::path::Path;

/// Which weights of a registry model to run.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub enum WeightsBuild {
    /// Kjarni's choice: the model's [default build](ModelType::default_build)
    /// when it is on disk, else the build on disk closest to the original
    /// weights, else the default build, downloaded.
    #[default]
    Auto,
    /// The original weights, as the model's maker published them.
    Full,
    /// The model's GGUF.
    Gguf,
}

/// A GGUF a registry model can run from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GgufBuild {
    pub url: &'static str,
    /// The file's size in bytes.
    pub bytes: u64,
    /// Its quantisation, as llama.cpp names it.
    pub quant: &'static str,
}

/// The file a GGUF is kept in, in the model's cache folder.
pub const GGUF_FILE: &str = "model.gguf";

/// Name endings that pick a build. The quantisation endings pick the GGUF
/// only when it is that quantisation.
const FULL_SUFFIXES: [&str; 1] = ["-full"];
const GGUF_SUFFIXES: [&str; 1] = ["-gguf"];

impl ModelType {
    /// The model's GGUF, if it has one.
    pub fn gguf(&self) -> Option<GgufBuild> {
        let url = self.info().paths.gguf_url?;
        let bytes = match self {
            Self::Qwen2_5_0_5B_Instruct => 491_400_032,
            Self::Qwen2_5_1_5B_Instruct => 1_117_320_736,
            Self::Qwen3_5_0_8B => 532_517_120,
            Self::Qwen3_5_2B => 1_280_835_840,
            Self::Qwen3_5_4B => 2_740_937_888,
            Self::Qwen3_5_9B => 5_680_522_464,
            Self::Qwen3_5_27B => 16_740_812_704,
            Self::Qwen3_5_35B_A3B => 22_016_023_168,
            Self::Llama3_2_1B_Instruct => 807_694_464,
            Self::Llama3_2_3B_Instruct => 2_019_377_696,
            Self::Phi3_5_Mini_Instruct => 2_393_232_672,
            Self::Mistral7B_v0_3_Instruct => 4_372_812_000,
            Self::Llama3_1_8B_Instruct => 4_920_739_232,
            Self::DeepSeek_R1_Distill_Llama_8B => 4_920_737_216,
            // A GGUF added without its size: the full weights' size is an
            // overestimate, never a surprise.
            _ => self.info().size_mb as u64 * 1_000_000,
        };
        let quant = if url.to_ascii_lowercase().contains("q4_k_m") {
            "Q4_K_M"
        } else {
            "GGUF"
        };
        Some(GgufBuild { url, bytes, quant })
    }

    /// The build a plain name downloads when none is on disk: the GGUF, when
    /// the model has one, else the original weights.
    pub fn default_build(&self) -> WeightsBuild {
        if self.gguf().is_some() {
            WeightsBuild::Gguf
        } else {
            WeightsBuild::Full
        }
    }

    /// The builds the model has, closest to the original weights first.
    pub fn builds(&self) -> Vec<WeightsBuild> {
        let mut builds = vec![WeightsBuild::Full];
        if self.gguf().is_some() {
            builds.push(WeightsBuild::Gguf);
        }
        builds
    }

    /// Whether `model_dir` holds everything `build` loads from.
    pub fn has_build(&self, model_dir: &Path, build: WeightsBuild) -> bool {
        match build {
            WeightsBuild::Full => self.has_files(model_dir),
            WeightsBuild::Gguf => {
                self.gguf().is_some()
                    && model_dir.join(GGUF_FILE).is_file()
                    && model_dir.join("config.json").is_file()
                    && (self.info().paths.tokenizer_url.is_none()
                        || crate::tokenizer::has_tokenizer(model_dir))
            }
            WeightsBuild::Auto => self
                .builds()
                .into_iter()
                .any(|b| self.has_build(model_dir, b)),
        }
    }

    /// The build `choice` runs from, given what `model_dir` holds: an explicit
    /// choice is itself (the GGUF falls back to the original weights for a
    /// model without one); [`WeightsBuild::Auto`] is the default build if it is
    /// on disk, else the build on disk closest to the original weights, else
    /// the default build.
    pub fn resolve_build(&self, model_dir: &Path, choice: WeightsBuild) -> WeightsBuild {
        match choice {
            WeightsBuild::Full => WeightsBuild::Full,
            WeightsBuild::Gguf if self.gguf().is_some() => WeightsBuild::Gguf,
            WeightsBuild::Gguf => WeightsBuild::Full,
            WeightsBuild::Auto => {
                let default = self.default_build();
                if self.has_build(model_dir, default) {
                    return default;
                }
                self.builds()
                    .into_iter()
                    .find(|&b| self.has_build(model_dir, b))
                    .unwrap_or(default)
            }
        }
    }

    /// About how many bytes downloading `build` takes.
    pub fn build_download_bytes(&self, build: WeightsBuild) -> u64 {
        match build {
            WeightsBuild::Gguf => match self.gguf() {
                Some(g) => g.bytes,
                None => self.info().size_mb as u64 * 1_000_000,
            },
            WeightsBuild::Full => self.info().size_mb as u64 * 1_000_000,
            WeightsBuild::Auto => self.build_download_bytes(self.default_build()),
        }
    }

    /// The registry model and build a name picks: `qwen3.5-4b` is
    /// [`WeightsBuild::Auto`], `qwen3.5-4b-full` the original weights, and
    /// `qwen3.5-4b-gguf` or `qwen3.5-4b-q4` (the GGUF's quantisation, here
    /// Q4_K_M, in short or in full) the GGUF. An ending that names a build the
    /// model does not have is no model.
    pub fn parse_name(name: &str) -> Option<(ModelType, WeightsBuild)> {
        if let Some(model) = Self::from_base_name(name) {
            return Some((model, WeightsBuild::Auto));
        }
        let lower = name.to_lowercase();
        for suffix in FULL_SUFFIXES {
            if let Some(model) = lower.strip_suffix(suffix).and_then(Self::from_base_name) {
                return Some((model, WeightsBuild::Full));
            }
        }
        // `-gguf`, or the GGUF's quantisation: `-q4_k_m`, `-q4-k-m` or `-q4`.
        for (base, ending) in (1..lower.len())
            .filter(|&i| lower.as_bytes()[i] == b'-')
            .map(|i| (&lower[..i], &lower[i + 1..]))
        {
            // A shorter name can be a model too: `qwen2.5-1.5b` in
            // `qwen2.5-1.5b-instruct-gguf`.
            let Some((model, gguf)) = Self::from_base_name(base).and_then(|m| Some((m, m.gguf()?)))
            else {
                continue;
            };
            let quant = gguf.quant.to_lowercase();
            let short = quant.split('_').next().unwrap_or(&quant);
            let named = GGUF_SUFFIXES.iter().any(|s| &s[1..] == ending)
                || ending == quant
                || ending == quant.replace('_', "-")
                || (ending == short && short != "gguf");
            if named {
                return Some((model, WeightsBuild::Gguf));
            }
        }
        None
    }

    /// The name that picks `build` of this model.
    pub fn build_name(&self, build: WeightsBuild) -> String {
        match build {
            WeightsBuild::Auto => self.cli_name().to_string(),
            WeightsBuild::Full => format!("{}{}", self.cli_name(), FULL_SUFFIXES[0]),
            WeightsBuild::Gguf => format!("{}{}", self.cli_name(), GGUF_SUFFIXES[0]),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(dir: &Path, name: &str) {
        std::fs::write(dir.join(name), b"x").unwrap();
    }

    /// A cache folder with the files a build is recognised by.
    fn folder(full: bool, gguf: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        touch(dir.path(), "config.json");
        touch(dir.path(), "tokenizer.json");
        if full {
            touch(dir.path(), "model.safetensors");
        }
        if gguf {
            touch(dir.path(), GGUF_FILE);
        }
        dir
    }

    #[test]
    fn a_name_picks_the_model_and_its_build() {
        let q = ModelType::Qwen3_5_4B;
        assert_eq!(
            ModelType::parse_name("qwen3.5-4b"),
            Some((q, WeightsBuild::Auto))
        );
        assert_eq!(
            ModelType::parse_name("qwen3.5-4b-full"),
            Some((q, WeightsBuild::Full))
        );
        for gguf in [
            "qwen3.5-4b-gguf",
            "qwen3.5-4b-q4",
            "Qwen3.5-4B-Q4_K_M",
            "qwen3.5-4b-q4-k-m",
        ] {
            assert_eq!(
                ModelType::parse_name(gguf),
                Some((q, WeightsBuild::Gguf)),
                "{gguf}"
            );
        }
        // A quantisation the model has no GGUF in, and a GGUF of a model with none.
        assert_eq!(ModelType::parse_name("qwen3.5-4b-q8"), None);
        assert_eq!(ModelType::parse_name("minilm-l6-v2-gguf"), None);
        assert_eq!(
            ModelType::parse_name("minilm-l6-v2-full"),
            Some((ModelType::MiniLML6V2, WeightsBuild::Full))
        );
        // Aliases keep working, with an ending too.
        assert_eq!(
            ModelType::parse_name("qwen2.5-1.5b-gguf"),
            Some((ModelType::Qwen2_5_1_5B_Instruct, WeightsBuild::Gguf))
        );
        assert_eq!(
            ModelType::parse_name("qwen2.5-1.5b-instruct-gguf"),
            Some((ModelType::Qwen2_5_1_5B_Instruct, WeightsBuild::Gguf))
        );
        assert_eq!(
            ModelType::parse_name("qwen3.5-35b-a3b-q4"),
            Some((ModelType::Qwen3_5_35B_A3B, WeightsBuild::Gguf))
        );
        assert_eq!(ModelType::from_cli_name("qwen3.5-4b-gguf"), Some(q));
        assert_eq!(q.build_name(WeightsBuild::Gguf), "qwen3.5-4b-gguf");
        assert_eq!(q.build_name(WeightsBuild::Full), "qwen3.5-4b-full");
    }

    #[test]
    fn a_plain_name_uses_what_is_on_disk_and_else_downloads_the_gguf() {
        let q = ModelType::Qwen3_5_4B;
        let resolve = |full, gguf| q.resolve_build(folder(full, gguf).path(), WeightsBuild::Auto);
        assert_eq!(resolve(false, false), WeightsBuild::Gguf);
        assert_eq!(resolve(false, true), WeightsBuild::Gguf);
        assert_eq!(resolve(true, false), WeightsBuild::Full);
        assert_eq!(resolve(true, true), WeightsBuild::Gguf);

        // An explicit build is itself, whatever is on disk.
        let only_gguf = folder(false, true);
        assert_eq!(
            q.resolve_build(only_gguf.path(), WeightsBuild::Full),
            WeightsBuild::Full
        );
        let only_full = folder(true, false);
        assert_eq!(
            q.resolve_build(only_full.path(), WeightsBuild::Gguf),
            WeightsBuild::Gguf
        );

        // A model without a GGUF always runs its original weights.
        let m = ModelType::MiniLML6V2;
        assert_eq!(m.default_build(), WeightsBuild::Full);
        assert_eq!(
            m.resolve_build(folder(false, false).path(), WeightsBuild::Auto),
            WeightsBuild::Full
        );
        assert_eq!(
            m.resolve_build(folder(false, false).path(), WeightsBuild::Gguf),
            WeightsBuild::Full
        );
    }

    #[test]
    fn a_build_is_on_disk_only_with_its_config_and_tokenizer() {
        let q = ModelType::Qwen3_5_4B;
        let gguf_only = tempfile::tempdir().unwrap();
        touch(gguf_only.path(), GGUF_FILE);
        assert!(!q.has_build(gguf_only.path(), WeightsBuild::Gguf));
        touch(gguf_only.path(), "config.json");
        touch(gguf_only.path(), "tokenizer.json");
        assert!(q.has_build(gguf_only.path(), WeightsBuild::Gguf));
        assert!(!q.has_build(gguf_only.path(), WeightsBuild::Full));
        assert!(q.has_build(gguf_only.path(), WeightsBuild::Auto));
        // A GGUF still downloading is not there yet.
        let partial = folder(false, false);
        touch(partial.path(), "model.gguf.part");
        assert!(!q.has_build(partial.path(), WeightsBuild::Auto));
    }

    #[test]
    fn the_download_size_is_the_build_that_would_be_fetched() {
        let q = ModelType::Qwen3_5_4B;
        assert_eq!(q.build_download_bytes(WeightsBuild::Gguf), 2_740_937_888);
        assert_eq!(q.build_download_bytes(WeightsBuild::Auto), 2_740_937_888);
        assert_eq!(q.build_download_bytes(WeightsBuild::Full), 9_300_000_000);
        assert_eq!(q.gguf().unwrap().quant, "Q4_K_M");
    }

    /// Every model with a GGUF has its real size, not the fallback.
    #[test]
    fn every_gguf_has_its_size() {
        for m in ModelType::all() {
            if let Some(g) = m.gguf() {
                assert_ne!(
                    g.bytes,
                    m.info().size_mb as u64 * 1_000_000,
                    "{}",
                    m.cli_name()
                );
                assert!(
                    g.bytes < m.info().size_mb as u64 * 1_000_000,
                    "{}",
                    m.cli_name()
                );
            }
        }
    }
}
