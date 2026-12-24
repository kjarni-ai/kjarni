//! The embedding lookup over each table format it reads, against the table
//! on the CPU: F32 and BF16 rows as they are, Q4_K and Q8_0 rows as the CPU
//! dequantises them, and an id at or past the end of the vocabulary as zeros.

use std::borrow::Cow;

use anyhow::Result;
use ndarray::{Array2, Array3, arr2};

use super::*;
use crate::WgpuContext;
use crate::tensor::raw_tensor::TensorView;

/// Looks `ids` up in `table` on the GPU.
async fn look_up(
    context: &Arc<WgpuContext>,
    table: &GpuTensor,
    ids: &Array2<u32>,
    hidden: usize,
) -> Result<Array3<f32>> {
    let ids_gpu = GpuTensor::from_ndarray(context, ids)?;
    let (batch, seq) = ids.dim();
    let output = GpuTensor::zeros(context, vec![batch, seq, hidden], DType::F32, "out")?;
    let mut encoder = crate::gpu::GpuEncoder::from_encoder(
        context.device.create_command_encoder(&Default::default()),
    );
    GpuLookup2::new(context).encode(&mut encoder, table, &ids_gpu, &output);
    context.queue.submit(Some(encoder.finish()));
    output.to_ndarray_3d().await
}

/// The largest difference between `got` and `table`'s rows at `ids`, zeros for
/// an id past the table.
fn worst(got: &Array3<f32>, table: &Array2<f32>, ids: &Array2<u32>) -> f32 {
    let mut worst = 0.0f32;
    for ((b, s), &id) in ids.indexed_iter() {
        for c in 0..table.ncols() {
            let want = table.get((id as usize, c)).copied().unwrap_or(0.0);
            worst = worst.max((got[[b, s, c]] - want).abs());
        }
    }
    worst
}

/// A table of distinct values: row r, column c holds r + c / 1000.
fn distinct(vocab: usize, hidden: usize) -> Array2<f32> {
    Array2::from_shape_fn((vocab, hidden), |(r, c)| r as f32 + c as f32 / 1000.0)
}

#[ignore = "GPU required"]
#[tokio::test]
async fn f32_rows_are_copied_exactly() -> Result<()> {
    let context = WgpuContext::new().await?;
    let table = distinct(6, 5);
    let ids = arr2(&[[0, 5, 2], [3, 6, 9]]);
    let got = look_up(
        &context,
        &GpuTensor::from_ndarray(&context, &table)?,
        &ids,
        5,
    )
    .await?;
    assert_eq!(worst(&got, &table, &ids), 0.0);
    Ok(())
}

/// BF16 holds two values per word, so an odd row width puts rows across word
/// boundaries. The table has an even number of values, as the upload pads a
/// buffer to whole words.
#[ignore = "GPU required"]
#[tokio::test]
async fn bf16_rows_widen_exactly() -> Result<()> {
    let context = WgpuContext::new().await?;
    let (vocab, hidden) = (6usize, 5usize);
    let bf16: Vec<half::bf16> = distinct(vocab, hidden)
        .iter()
        .map(|&x| half::bf16::from_f32(x))
        .collect();
    let table = Array2::from_shape_vec((vocab, hidden), bf16.iter().map(|x| x.to_f32()).collect())?;
    let view = TensorView {
        name: "bf16 table".into(),
        bytes: Cow::Borrowed(bytemuck::cast_slice(&bf16)),
        shape: vec![vocab, hidden],
        dtype: DType::BF16,
    };
    let gpu = GpuTensor::from_raw(&context, &view, "bf16 table")?;
    let ids = arr2(&[[5, 1, 0, 6], [2, 5, 4, 100]]);
    let got = look_up(&context, &gpu, &ids, hidden).await?;
    assert_eq!(worst(&got, &table, &ids), 0.0);
    Ok(())
}

/// Rows of a packed Q4_K table, looked up on the GPU, against the same blocks
/// dequantised on the CPU: every sub-block of a block, scales past the 6-bit
/// split that sub-blocks 4..7 reassemble, and an id past the vocabulary.
#[ignore = "GPU required"]
#[tokio::test]
async fn q4_k_rows_match_the_cpu_dequantise() -> Result<()> {
    use crate::cpu::kernels::dequantize::dequantize_q4_k_block;
    use crate::cpu::kernels::q_common::BlockQ4_K;

    let context = WgpuContext::new().await?;
    let (vocab, hidden) = (40usize, 512usize);
    let per_row = hidden / 256;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut byte = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 32) as u8
    };
    let blocks: Vec<BlockQ4_K> = (0..vocab * per_row)
        .map(|i| BlockQ4_K {
            d: half::f16::from_f32(0.01 + i as f32 * 1e-4),
            dmin: half::f16::from_f32(0.005 + i as f32 * 5e-5),
            scales: std::array::from_fn(|_| byte()),
            qs: std::array::from_fn(|_| byte()),
        })
        .collect();
    let mut table = Array2::<f32>::zeros((vocab, hidden));
    for (i, b) in blocks.iter().enumerate() {
        let (row, col) = (i / per_row, (i % per_row) * 256);
        let mut out = [0.0f32; 256];
        dequantize_q4_k_block(b, &mut out);
        table
            .slice_mut(ndarray::s![row, col..col + 256])
            .assign(&ndarray::ArrayView1::from(&out[..]));
    }

    let view = TensorView {
        name: "q4_k table".into(),
        bytes: Cow::Borrowed(bytemuck::cast_slice(&blocks)),
        shape: vec![vocab, hidden],
        dtype: DType::Q4_K,
    };
    let table_gpu = GpuTensor::from_raw(&context, &view, "q4_k table")?;
    let ids: Array2<u32> = arr2(&[[0, 39, 7, 40], [21, 1, 39, 500]]);
    let got = look_up(&context, &table_gpu, &ids, hidden).await?;
    let worst = worst(&got, &table, &ids);
    assert!(worst <= 1e-6, "differs from the CPU by {worst:e}");
    Ok(())
}

/// Rows of a Q8_0 table in the GPU's 9-word layout, looked up on the GPU,
/// against the same blocks dequantised on the CPU: every byte position of a
/// word, negative and positive weights, and an id past the vocabulary.
#[ignore = "GPU required"]
#[tokio::test]
async fn q8_0_rows_match_the_cpu_dequantise() -> Result<()> {
    use crate::cpu::kernels::dequantize::dequantize_q8_0_block;
    use crate::cpu::kernels::q_common::BlockQ8_0;
    use crate::gpu::tensor::repack_q8_0;

    let context = WgpuContext::new().await?;
    let (vocab, hidden) = (40usize, 96usize);
    let per_row = hidden / 32;
    let blocks: Vec<BlockQ8_0> = (0..vocab * per_row)
        .map(|i| BlockQ8_0 {
            d: half::f16::from_f32(0.01 + i as f32 * 1e-4),
            qs: std::array::from_fn(|j| ((i * 37 + j * 11) % 256) as u8 as i8),
        })
        .collect();
    let mut table = Array2::<f32>::zeros((vocab, hidden));
    for (i, b) in blocks.iter().enumerate() {
        let (row, col) = (i / per_row, (i % per_row) * 32);
        let mut out = [0.0f32; 32];
        dequantize_q8_0_block(b, &mut out);
        table
            .slice_mut(ndarray::s![row, col..col + 32])
            .assign(&ndarray::ArrayView1::from(&out[..]));
    }
    assert!(table.iter().any(|&v| v < 0.0) && table.iter().any(|&v| v > 0.0));

    let view = TensorView {
        name: "q8_0 table".into(),
        bytes: Cow::Owned(repack_q8_0(&blocks)),
        shape: vec![vocab, hidden],
        dtype: DType::Q8_0,
    };
    let table_gpu = GpuTensor::from_raw(&context, &view, "q8_0 table")?;
    let ids: Array2<u32> = arr2(&[[0, 39, 7, 40], [21, 1, 39, 500]]);
    let got = look_up(&context, &table_gpu, &ids, hidden).await?;
    let worst = worst(&got, &table, &ids);
    assert!(worst == 0.0, "differs from the CPU by {worst:e}");
    Ok(())
}
