//! The `.kjq` container format.
//!
//! A single self-contained file holding a model's config, tokenizer and tensors,
//! with the tensors optionally stored as int8 plus a per-tensor scale. It exists
//! because shipping a model to a browser over the network is dominated by transfer
//! size: `all-MiniLM-L6-v2` is 88 MB as f32 safetensors and 23 MB as `.kjq`, and it
//! arrives as one request instead of three.
//!
//! Quantization here is a *transport* concern, not a runtime one. Tensors are
//! dequantized back to f32 while unpacking, so nothing downstream needs int8
//! kernels and numerical behaviour matches the f32 model exactly to within the
//! quantization error already baked into the file.
//!
//! ```text
//! magic     "KJQ1"                     4 bytes
//! config    u32 length + JSON
//! tokenizer u32 length + JSON
//! tensors   u32 count, then per tensor:
//!             u32 name length + name
//!             u32 rank + u32 per dimension
//!             u8  storage
//!             0: f32 per element
//!             1: KJQ1: f32 scale + i8 per element
//!                KJQ8: BlockQ8_0 over the rows, kept quantised
//!             2: KJQ8: f16 per element, widened to f32
//!             3: KJQ8: BlockQ8_0 over the flattened tensor, any rank,
//!                dequantised to f32
//! ```
//!
//! Storage 2 and 3 let a model keep the layers that int8 harms in f16 and
//! block-quantise the rest, convolutions included. Kokoro is stored this way:
//! its duration predictor stays f16 and its audio decoder is block-quantised.

use anyhow::{Result, anyhow};

/// How a `.kjq` file stored its tensors.
///
/// Two encodings share the container, told apart by the magic bytes. `KJQ1` keeps
/// one scale per tensor and is dequantised here, which suits small encoders where
/// f32 matmul is faster and the memory never mattered. `KJQ8` keeps
/// GGUF-compatible `BlockQ8_0` and is handed through untouched, because
/// materialising a 0.5B decoder as f32 needs 1.98GB and wasm32 caps a single
/// allocation at 2GB.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KjqEncoding {
    /// Per-tensor int8, dequantised to f32 on read.
    Kjq1,
    /// Block-quantised, kept quantised in memory.
    Kjq8,
}

/// A `.kjq` file unpacked into the pieces the loaders expect.
#[derive(Debug)]
pub struct KjqUnpacked {
    /// Which encoding the file used.
    pub encoding: KjqEncoding,
    /// Tensors re-encoded as safetensors bytes. Empty for `Kjq8`.
    pub safetensors: Vec<u8>,
    /// Block-quantised tensors, populated only for `Kjq8`.
    ///
    /// safetensors has no dtype that can describe `BlockQ8_0`, so these travel
    /// beside it rather than inside it: the name, the logical `[out, in]` shape,
    /// and the block bytes exactly as they were written.
    pub blocks: Vec<KjqBlockTensor>,
    /// The model's `config.json`.
    pub config_json: String,
    /// The model's `tokenizer.json`.
    pub tokenizer_json: String,
}

/// One block-quantised tensor from a `KJQ8` file.
#[derive(Debug)]
pub struct KjqBlockTensor {
    pub name: String,
    /// The logical shape, `[out_features, in_features]`, not the block count.
    pub shape: [usize; 2],
    /// `BlockQ8_0` bytes: an f16 scale then 32 int8 values, repeated.
    pub bytes: Vec<u8>,
}

/// Whether `data` starts like a `.kjq` file, of either encoding.
pub fn is_kjq(data: &[u8]) -> bool {
    matches!(data.get(0..4), Some(b"KJQ1" | b"KJQ8"))
}

fn read_u32(data: &[u8], cursor: &mut usize) -> Result<u32> {
    if *cursor + 4 > data.len() {
        return Err(anyhow!("truncated .kjq: expected a u32 at offset {cursor}"));
    }
    let v = u32::from_le_bytes([
        data[*cursor],
        data[*cursor + 1],
        data[*cursor + 2],
        data[*cursor + 3],
    ]);
    *cursor += 4;
    Ok(v)
}

fn read_str(data: &[u8], cursor: &mut usize, what: &str) -> Result<String> {
    let len = read_u32(data, cursor)? as usize;
    if *cursor + len > data.len() {
        return Err(anyhow!("truncated .kjq: {what} claims {len} bytes"));
    }
    let s = std::str::from_utf8(&data[*cursor..*cursor + len])
        .map_err(|e| anyhow!("invalid UTF-8 in {what}: {e}"))?
        .to_string();
    *cursor += len;
    Ok(s)
}

/// Where a tensor's values are in a `.kjq` file, and how they are stored.
enum Payload<'a> {
    /// Little-endian f32, as they will be in the safetensors file.
    F32(&'a [u8]),
    /// One int8 per value, times `scale`.
    Int8 { scale: f32, q: &'a [u8] },
    /// Little-endian f16.
    F16(&'a [u8]),
    /// BlockQ8_0 blocks, widened to f32 on load.
    Blocks(&'a [u8]),
}

/// Unpack a `.kjq` file.
///
/// Tensors are dequantized to f32 and re-encoded as safetensors so the result can
/// go through the same loading path as any other model. That costs one extra copy
/// of the weights in memory; a zero-copy `WeightLoader` reading `.kjq` directly
/// would avoid it, and can replace this without changing callers.
pub fn unpack(data: &[u8]) -> Result<KjqUnpacked> {
    let mut cursor = 0usize;

    let encoding = match data.get(0..4) {
        Some(b"KJQ1") => KjqEncoding::Kjq1,
        Some(b"KJQ8") => KjqEncoding::Kjq8,
        _ => {
            return Err(anyhow!(
                "not a .kjq file: expected magic \"KJQ1\" or \"KJQ8\", found {:?}",
                &data[..data.len().min(4)]
            ));
        }
    };
    cursor += 4;

    let config_json = read_str(data, &mut cursor, "config")?;
    let tokenizer_json = read_str(data, &mut cursor, "tokenizer")?;

    let num_tensors = read_u32(data, &mut cursor)? as usize;

    // First the table: each tensor's name, shape and where its payload is.
    // Nothing is decoded until every f32 size is known, so the safetensors
    // file can be allocated once at its exact size and each tensor decoded
    // straight into its place. In the browser, memory once grown is never
    // given back, so a buffer grown by doubling, or a second copy made to
    // serialize it, would stay part of the page.
    let mut table: Vec<(String, Vec<usize>, Payload<'_>)> = Vec::with_capacity(num_tensors);
    let mut blocks: Vec<KjqBlockTensor> = Vec::new();
    let take = |cursor: &mut usize,
                len: usize,
                name: &str,
                what: &str|
     -> Result<std::ops::Range<usize>> {
        if *cursor + len > data.len() {
            return Err(anyhow!(
                "truncated .kjq: tensor '{name}' needs {len} bytes of {what}, {} remain",
                data.len() - *cursor
            ));
        }
        let range = *cursor..*cursor + len;
        *cursor += len;
        Ok(range)
    };

    for i in 0..num_tensors {
        let name = read_str(data, &mut cursor, &format!("tensor {i} name"))?;

        let rank = read_u32(data, &mut cursor)? as usize;
        let mut shape = Vec::with_capacity(rank);
        let mut numel = 1usize;
        for _ in 0..rank {
            let dim = read_u32(data, &mut cursor)? as usize;
            numel = numel
                .checked_mul(dim)
                .ok_or_else(|| anyhow!("tensor '{name}' has an implausible element count"))?;
            shape.push(dim);
        }

        if cursor >= data.len() {
            return Err(anyhow!(
                "truncated .kjq: tensor '{name}' has no storage flag"
            ));
        }
        let storage = data[cursor];
        cursor += 1;
        let quantized = storage != 0;

        let payload = if encoding == KjqEncoding::Kjq8 && storage >= 2 {
            match storage {
                2 => Payload::F16(&data[take(&mut cursor, numel * 2, &name, "f16")?]),
                3 => {
                    if !numel.is_multiple_of(32) {
                        return Err(anyhow!(
                            "tensor '{name}' is block-quantised but has {numel} elements, \
                             not a multiple of 32"
                        ));
                    }
                    Payload::Blocks(&data[take(&mut cursor, numel / 32 * 34, &name, "blocks")?])
                }
                other => {
                    return Err(anyhow!(
                        "tensor '{name}' uses storage {other}, which this version of \
                         Kjarni cannot read"
                    ));
                }
            }
        } else if quantized && encoding == KjqEncoding::Kjq8 {
            // BlockQ8_0: one f16 scale plus 32 int8 values per block, copied out
            // verbatim. Dequantising here would defeat the entire point of the
            // encoding, so the bytes travel to the loader as they are.
            let cols = *shape.last().unwrap_or(&0);
            if cols == 0 || cols % 32 != 0 {
                return Err(anyhow!(
                    "tensor '{name}' is marked block-quantised but its last dimension \
                     ({cols}) is not a multiple of 32"
                ));
            }
            let len = numel / 32 * 34;
            if cursor + len > data.len() {
                return Err(anyhow!(
                    "truncated .kjq: tensor '{name}' needs {len} bytes of blocks, {} remain",
                    data.len() - cursor
                ));
            }
            blocks.push(KjqBlockTensor {
                name,
                shape: [shape[0], cols],
                bytes: data[cursor..cursor + len].to_vec(),
            });
            cursor += len;
            continue;
        } else if quantized {
            if cursor + 4 > data.len() {
                return Err(anyhow!("truncated .kjq: tensor '{name}' has no scale"));
            }
            let scale = f32::from_le_bytes([
                data[cursor],
                data[cursor + 1],
                data[cursor + 2],
                data[cursor + 3],
            ]);
            cursor += 4;
            if cursor + numel > data.len() {
                return Err(anyhow!(
                    "truncated .kjq: tensor '{name}' needs {numel} bytes, {} remain",
                    data.len() - cursor
                ));
            }
            let q = &data[cursor..cursor + numel];
            cursor += numel;
            Payload::Int8 { scale, q }
        } else {
            let byte_len = numel * 4;
            if cursor + byte_len > data.len() {
                return Err(anyhow!(
                    "truncated .kjq: tensor '{name}' needs {byte_len} bytes, {} remain",
                    data.len() - cursor
                ));
            }
            let raw = &data[cursor..cursor + byte_len];
            cursor += byte_len;
            Payload::F32(raw)
        };
        table.push((name, shape, payload));
    }

    // The safetensors header: every tensor as F32, in file order, back to back.
    let mut header = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, _) in &table {
        let len = shape.iter().product::<usize>() * 4;
        header.insert(
            name.clone(),
            serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [offset, offset + len] }),
        );
        offset += len;
    }
    let mut header = serde_json::to_vec(&serde_json::Value::Object(header))?;
    // Padded with spaces to a multiple of 8, as safetensors pads it, so the
    // tensors start aligned.
    header.resize(header.len().next_multiple_of(8), b' ');

    let mut safetensors = Vec::with_capacity(8 + header.len() + offset);
    safetensors.extend_from_slice(&(header.len() as u64).to_le_bytes());
    safetensors.extend_from_slice(&header);
    drop(header);
    for (_, _, payload) in &table {
        match *payload {
            Payload::F32(raw) => safetensors.extend_from_slice(raw),
            Payload::Int8 { scale, q } => {
                for &q in q {
                    safetensors.extend_from_slice(&((q as i8) as f32 * scale).to_le_bytes());
                }
            }
            Payload::F16(raw) => {
                for c in raw.as_chunks::<2>().0 {
                    let v = half::f16::from_le_bytes(*c).to_f32();
                    safetensors.extend_from_slice(&v.to_le_bytes());
                }
            }
            Payload::Blocks(raw) => {
                for block in raw.chunks_exact(34) {
                    let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
                    for &q in &block[2..] {
                        safetensors.extend_from_slice(&((q as i8) as f32 * scale).to_le_bytes());
                    }
                }
            }
        }
    }
    debug_assert_eq!(safetensors.len(), safetensors.capacity());

    Ok(KjqUnpacked {
        encoding,
        blocks,
        safetensors,
        config_json,
        tokenizer_json,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a `.kjq` byte stream, mirroring whatever the exporter writes.
    fn build(
        config: &str,
        tokenizer: &str,
        tensors: &[(&str, Vec<usize>, TensorPayload)],
    ) -> Vec<u8> {
        build_as(b"KJQ1", config, tokenizer, tensors)
    }

    fn build_as(
        magic: &[u8; 4],
        config: &str,
        tokenizer: &str,
        tensors: &[(&str, Vec<usize>, TensorPayload)],
    ) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(magic);
        out.extend_from_slice(&(config.len() as u32).to_le_bytes());
        out.extend_from_slice(config.as_bytes());
        out.extend_from_slice(&(tokenizer.len() as u32).to_le_bytes());
        out.extend_from_slice(tokenizer.as_bytes());
        out.extend_from_slice(&(tensors.len() as u32).to_le_bytes());

        for (name, shape, payload) in tensors {
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for d in shape {
                out.extend_from_slice(&(*d as u32).to_le_bytes());
            }
            match payload {
                TensorPayload::F32(v) => {
                    out.push(0);
                    for f in v {
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
                TensorPayload::Q8 { scale, values } => {
                    out.push(1);
                    out.extend_from_slice(&scale.to_le_bytes());
                    for q in values {
                        out.push(*q as u8);
                    }
                }
                TensorPayload::F16(v) => {
                    out.push(2);
                    for f in v {
                        out.extend_from_slice(&half::f16::from_f32(*f).to_le_bytes());
                    }
                }
                TensorPayload::Blocks(blocks) => {
                    out.push(3);
                    for (scale, values) in blocks {
                        out.extend_from_slice(&half::f16::from_f32(*scale).to_le_bytes());
                        for q in values {
                            out.push(*q as u8);
                        }
                    }
                }
                TensorPayload::Storage(flag) => out.push(*flag),
            }
        }
        out
    }

    enum TensorPayload {
        F32(Vec<f32>),
        Q8 {
            scale: f32,
            values: Vec<i8>,
        },
        /// Storage 2.
        F16(Vec<f32>),
        /// Storage 3: one (scale, 32 values) per block.
        Blocks(Vec<(f32, Vec<i8>)>),
        /// A bare storage byte with no data after it.
        Storage(u8),
    }

    #[test]
    fn widens_f16_tensors_to_f32() {
        // Each value is exact in f16, so widening must give it back exactly.
        let values = vec![1.5f32, -2.25, 0.0, 65504.0, 0.000_061_035_156];
        let bytes = build_as(
            b"KJQ8",
            "{}",
            "{}",
            &[("a", vec![5], TensorPayload::F16(values.clone()))],
        );

        let out = unpack(&bytes).unwrap();
        assert_eq!(tensor_f32(&out, "a"), values);
        assert!(out.blocks.is_empty());
    }

    #[test]
    fn dequantises_blocks_over_a_tensor_of_any_rank() {
        // A [2, 4, 8] convolution weight: 64 elements, two blocks, and a last
        // dimension of 8 that the row-blocked storage would refuse.
        let first: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();
        let second: Vec<i8> = (0..32).map(|i| i as i8 * 4 - 64).collect();
        let bytes = build_as(
            b"KJQ8",
            "{}",
            "{}",
            &[(
                "conv.weight",
                vec![2, 4, 8],
                TensorPayload::Blocks(vec![(0.5, first.clone()), (0.25, second.clone())]),
            )],
        );

        let out = unpack(&bytes).unwrap();
        let st = safetensors::SafeTensors::deserialize(&out.safetensors).unwrap();
        assert_eq!(st.tensor("conv.weight").unwrap().shape(), &[2, 4, 8]);
        let got = tensor_f32(&out, "conv.weight");
        assert_eq!(got[0], -8.0);
        assert_eq!(got[31], 7.5);
        assert_eq!(got[32], -16.0);
        assert_eq!(got[63], 15.0);
        assert!(out.blocks.is_empty());
    }

    /// Every storage in one file widens into one safetensors buffer of exactly
    /// its size, with each tensor where its header says. In the browser a
    /// buffer grown by doubling keeps its slack for good.
    #[test]
    fn unpacks_every_storage_into_one_buffer_of_its_exact_size() {
        let exact = |out: &KjqUnpacked, values: usize| {
            assert_eq!(out.safetensors.capacity(), out.safetensors.len());
            let header = u64::from_le_bytes(out.safetensors[..8].try_into().unwrap()) as usize;
            assert_eq!(header % 8, 0, "the tensors start 8-byte aligned");
            assert_eq!(out.safetensors.len(), 8 + header + values * 4);
        };

        let kjq1 = build(
            "{}",
            "{}",
            &[
                ("f32", vec![3], TensorPayload::F32(vec![1.5, -2.0, 3.25])),
                (
                    "int8",
                    vec![2],
                    TensorPayload::Q8 {
                        scale: 0.5,
                        values: vec![-4, 6],
                    },
                ),
            ],
        );
        let out = unpack(&kjq1).unwrap();
        exact(&out, 3 + 2);
        assert_eq!(tensor_f32(&out, "f32"), vec![1.5, -2.0, 3.25]);
        assert_eq!(tensor_f32(&out, "int8"), vec![-2.0, 3.0]);

        let blocks: Vec<i8> = (0..32).map(|i| i as i8 - 16).collect();
        let kjq8 = build_as(
            b"KJQ8",
            "{}",
            "{}",
            &[
                ("f32", vec![3], TensorPayload::F32(vec![1.5, -2.0, 3.25])),
                ("f16", vec![2], TensorPayload::F16(vec![0.5, -1.0])),
                (
                    "blocks",
                    vec![32],
                    TensorPayload::Blocks(vec![(0.25, blocks)]),
                ),
            ],
        );
        let out = unpack(&kjq8).unwrap();
        exact(&out, 3 + 2 + 32);
        assert_eq!(tensor_f32(&out, "f32"), vec![1.5, -2.0, 3.25]);
        assert_eq!(tensor_f32(&out, "f16"), vec![0.5, -1.0]);
        let widened = tensor_f32(&out, "blocks");
        assert_eq!((widened[0], widened[31]), (-4.0, 3.75));
    }

    #[test]
    fn refuses_blocks_that_do_not_divide_the_tensor() {
        let bytes = build_as(
            b"KJQ8",
            "{}",
            "{}",
            &[("odd", vec![3, 11], TensorPayload::Storage(3))],
        );
        let err = unpack(&bytes).unwrap_err().to_string();
        assert!(err.contains("33 elements"), "{err}");
    }

    #[test]
    fn refuses_a_storage_it_does_not_know() {
        let bytes = build_as(
            b"KJQ8",
            "{}",
            "{}",
            &[("future", vec![32], TensorPayload::Storage(7))],
        );
        let err = unpack(&bytes).unwrap_err().to_string();
        assert!(err.contains("storage 7"), "{err}");
    }

    fn tensor_f32(unpacked: &KjqUnpacked, name: &str) -> Vec<f32> {
        let st = safetensors::SafeTensors::deserialize(&unpacked.safetensors).unwrap();
        let view = st.tensor(name).unwrap();
        view.data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    #[test]
    fn unpacks_config_and_tokenizer() {
        let bytes = build(r#"{"hidden_size":8}"#, r#"{"version":"1.0"}"#, &[]);
        let out = unpack(&bytes).unwrap();

        assert_eq!(out.config_json, r#"{"hidden_size":8}"#);
        assert_eq!(out.tokenizer_json, r#"{"version":"1.0"}"#);
    }

    #[test]
    fn passes_unquantized_tensors_through_unchanged() {
        let values = vec![1.5f32, -2.25, 0.0, 4.75];
        let bytes = build(
            "{}",
            "{}",
            &[("a", vec![2, 2], TensorPayload::F32(values.clone()))],
        );

        let out = unpack(&bytes).unwrap();
        assert_eq!(tensor_f32(&out, "a"), values);
    }

    #[test]
    fn dequantizes_int8_tensors_by_their_scale() {
        // The point of the format: int8 on the wire, f32 in memory.
        let scale = 0.5f32;
        let bytes = build(
            "{}",
            "{}",
            &[(
                "w",
                vec![4],
                TensorPayload::Q8 {
                    scale,
                    values: vec![2, -4, 0, 127],
                },
            )],
        );

        let out = unpack(&bytes).unwrap();
        assert_eq!(tensor_f32(&out, "w"), vec![1.0, -2.0, 0.0, 63.5]);
    }

    #[test]
    fn preserves_shape_and_multiple_tensors() {
        let bytes = build(
            "{}",
            "{}",
            &[
                ("first", vec![2, 3], TensorPayload::F32(vec![0.0; 6])),
                (
                    "second",
                    vec![3],
                    TensorPayload::Q8 {
                        scale: 1.0,
                        values: vec![1, 2, 3],
                    },
                ),
            ],
        );

        let out = unpack(&bytes).unwrap();
        let st = safetensors::SafeTensors::deserialize(&out.safetensors).unwrap();

        assert_eq!(st.tensor("first").unwrap().shape(), &[2, 3]);
        assert_eq!(st.tensor("second").unwrap().shape(), &[3]);
        assert_eq!(tensor_f32(&out, "second"), vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn rejects_a_file_that_is_not_kjq() {
        let err = unpack(b"NOPE and then some").unwrap_err().to_string();
        assert!(err.contains("KJQ1"), "unhelpful error: {err}");
    }

    #[test]
    fn rejects_truncation_rather_than_reading_past_the_end() {
        let full = build(
            "{}",
            "{}",
            &[("w", vec![4], TensorPayload::F32(vec![1.0, 2.0, 3.0, 4.0]))],
        );

        // Chop the last tensor's data in half.
        let truncated = &full[..full.len() - 8];
        let err = unpack(truncated).unwrap_err().to_string();
        assert!(err.contains("truncated"), "unhelpful error: {err}");
    }
}
