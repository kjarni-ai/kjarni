//! What a loaded model runs from, for showing to the person running it.

use std::path::{Path, PathBuf};

use kjarni_transformers::models::{GGUF_FILE, ModelType, WeightsBuild};
use kjarni_transformers::traits::Device;

/// The weights a model was loaded from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedWeights {
    /// The name that loads exactly these weights again: a registry model's
    /// build name, such as `qwen3.5-4b-gguf`, or the folder or file name.
    pub name: String,
    /// Whether they are a GGUF.
    pub gguf: bool,
    /// Their precision on disk: a GGUF's quantisation, such as `Q4_K_M`, or
    /// the original weights' type, such as `BF16`. Empty when unknown.
    pub precision: String,
    /// The file or folder they were read from.
    pub path: PathBuf,
    /// Their size on disk in bytes.
    pub bytes: u64,
    pub device: Device,
    /// Why these weights or this device were loaded in place of the ones asked
    /// for, when the model was allowed to fall back to fit in memory.
    pub fallback: Option<String>,
}

impl LoadedWeights {
    /// `build` of a registry model, which `model_dir` holds.
    pub fn of_registry(
        model: ModelType,
        model_dir: &Path,
        build: WeightsBuild,
        device: Device,
    ) -> Self {
        let gguf = build == WeightsBuild::Gguf;
        let (path, precision) = if gguf {
            (
                model_dir.join(GGUF_FILE),
                model.gguf().map_or(String::new(), |g| g.quant.to_string()),
            )
        } else {
            (model_dir.to_path_buf(), config_precision(model_dir))
        };
        Self {
            name: model.build_name(build),
            gguf,
            precision,
            bytes: crate::context::weight_bytes(model_dir, gguf),
            path,
            device,
            fallback: None,
        }
    }

    /// A folder or a file given by path. `prefer_gguf` picks the GGUF in a
    /// folder that holds both.
    pub fn of_path(path: &Path, prefer_gguf: bool, device: Device) -> Self {
        let bytes = crate::context::weight_bytes(path, prefer_gguf);
        let gguf_file = path.extension().is_some_and(|e| e == "gguf");
        // A folder runs its GGUF when asked to, or when it has nothing else.
        let gguf = gguf_file
            || path.is_dir()
                && has_ext(path, "gguf")
                && (prefer_gguf || !has_ext(path, "safetensors"));
        let precision = if gguf_file {
            quant_in_name(path)
        } else if gguf {
            String::new()
        } else {
            config_precision(path)
        };
        Self {
            name: path
                .file_name()
                .map_or(String::new(), |n| n.to_string_lossy().into_owned()),
            gguf,
            precision,
            path: path.to_path_buf(),
            bytes,
            device,
            fallback: None,
        }
    }

    /// One line for a person: `qwen3.5-4b-gguf · Q4_K_M GGUF · 2.6 GB · CPU`.
    pub fn summary(&self) -> String {
        let device = if self.device.is_gpu() { "GPU" } else { "CPU" };
        format!("{} · {device}", self.describe())
    }

    /// [`Self::summary`] without the device: `qwen3.5-4b-gguf · Q4_K_M GGUF · 2.6 GB`.
    pub fn describe(&self) -> String {
        let format = match (self.gguf, self.precision.is_empty()) {
            (true, true) => "GGUF".to_string(),
            (true, false) => format!("{} GGUF", self.precision),
            (false, true) => "full weights".to_string(),
            (false, false) => format!("{} full weights", self.precision),
        };
        format!(
            "{} · {} · {:.1} GB",
            self.name,
            format,
            self.bytes as f64 / 1_073_741_824.0,
        )
    }
}

fn has_ext(dir: &Path, ext: &str) -> bool {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .any(|e| e.path().extension().is_some_and(|x| x == ext))
}

/// A llama.cpp quantisation named in a GGUF's file name, such as `Q4_K_M` in
/// `Qwen3.5-4B-Q4_K_M.gguf`.
fn quant_in_name(path: &Path) -> String {
    let stem = path
        .file_stem()
        .map_or(String::new(), |s| s.to_string_lossy().to_uppercase());
    stem.split(['-', '.'])
        .rev()
        .find(|part| {
            let p = part.as_bytes();
            (p.first() == Some(&b'Q') || part.starts_with("IQ"))
                && p.iter().skip(1).any(u8::is_ascii_digit)
                || matches!(*part, "F16" | "BF16" | "F32")
        })
        .map_or(String::new(), str::to_string)
}

/// The type the original weights are stored in, from `config.json`
/// (`torch_dtype`, or `dtype`, at the top or in `text_config`).
fn config_precision(dir: &Path) -> String {
    let Some(config) = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    else {
        return String::new();
    };
    let dtype = ["torch_dtype", "dtype"].iter().find_map(|key| {
        config
            .get(key)
            .or_else(|| config.get("text_config").and_then(|c| c.get(key)))
            .and_then(|v| v.as_str())
    });
    match dtype {
        Some("bfloat16") => "BF16".into(),
        Some("float16") => "F16".into(),
        Some("float32") => "F32".into(),
        Some(other) => other.to_uppercase(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_gguf_says_its_quantisation_and_full_weights_their_type() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"text_config": {"dtype": "bfloat16"}}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join(GGUF_FILE), vec![0u8; 1000]).unwrap();
        std::fs::write(dir.path().join("model.safetensors"), vec![0u8; 3000]).unwrap();

        let q = ModelType::Qwen3_5_4B;
        let gguf = LoadedWeights::of_registry(q, dir.path(), WeightsBuild::Gguf, Device::Cpu);
        assert_eq!(gguf.name, "qwen3.5-4b-gguf");
        assert_eq!(
            (gguf.gguf, gguf.precision.as_str(), gguf.bytes),
            (true, "Q4_K_M", 1000)
        );
        assert_eq!(gguf.path, dir.path().join(GGUF_FILE));
        assert_eq!(
            gguf.summary(),
            "qwen3.5-4b-gguf · Q4_K_M GGUF · 0.0 GB · CPU"
        );

        let full = LoadedWeights::of_registry(q, dir.path(), WeightsBuild::Full, Device::Wgpu);
        assert_eq!(full.name, "qwen3.5-4b-full");
        assert_eq!(
            (full.gguf, full.precision.as_str(), full.bytes),
            (false, "BF16", 3000)
        );
        assert_eq!(
            full.summary(),
            "qwen3.5-4b-full · BF16 full weights · 0.0 GB · GPU"
        );
    }

    #[test]
    fn a_gguf_file_by_path_is_named_by_its_file() {
        assert_eq!(
            quant_in_name(Path::new("/m/Qwen3.5-4B-Q4_K_M.gguf")),
            "Q4_K_M"
        );
        assert_eq!(
            quant_in_name(Path::new("llama-3.2-1b-instruct.IQ2_XS.gguf")),
            "IQ2_XS"
        );
        assert_eq!(quant_in_name(Path::new("phi-f16.gguf")), "F16");
        assert_eq!(quant_in_name(Path::new("model.gguf")), "");
        let w = LoadedWeights::of_path(
            Path::new("/nowhere/Qwen3.5-4B-Q4_K_M.gguf"),
            false,
            Device::Cpu,
        );
        assert_eq!(
            (w.name.as_str(), w.gguf, w.precision.as_str()),
            ("Qwen3.5-4B-Q4_K_M.gguf", true, "Q4_K_M")
        );
    }
}
