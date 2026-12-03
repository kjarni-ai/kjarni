//! The recurrent half of a hybrid decoder's cache on the GPU: state buffers
//! that every token is folded into, as Gated DeltaNet's convolution window and
//! delta-rule state are.
//!
//! A KV cache can be cut back to any length. A recurrent state cannot, so this
//! keeps copies of it at chosen lengths (snapshots), and a cut back is exact
//! only to one of those or to the start. A forward pass decides where they are
//! taken: at the end of a prefill, and just before it, as the CPU's hybrid
//! cache does.
//!
//! Speculative decoding cuts back after every pass. With rewind points on, a
//! pass also writes the states after each of its last few tokens into one
//! buffer per state, the trail, and a cut back to any of those is a copy.

use std::sync::Arc;

use anyhow::Result;

use crate::WgpuContext;
use crate::gpu::{DType, GpuTensor};

struct Snapshot {
    len: usize,
    states: Vec<GpuTensor>,
}

pub struct GpuRecurrentState {
    context: Arc<WgpuContext>,
    shapes: Vec<Vec<usize>>,
    states: Vec<GpuTensor>,
    snapshots: Vec<Snapshot>,
    /// Buffers of dropped snapshots, reused for the next ones.
    spare: Vec<Vec<GpuTensor>>,
    max_snapshots: usize,
    /// Set when cut back to a length no snapshot holds; a forward pass must
    /// refuse to run from a state at the wrong position.
    broken: Option<usize>,
    /// How many tokens the live states hold. The KV end can move past it and
    /// back without them changing.
    live_len: usize,
    /// How many of a pass's last positions to keep the states after.
    rewind_points: usize,
    /// One buffer per state with room for `rewind_points` copies of it.
    trail: Vec<GpuTensor>,
    /// The trail holds the states after `trail_start`, `trail_start + 1`, ...
    /// tokens, `trail_count` of them.
    trail_start: usize,
    trail_count: usize,
}

impl GpuRecurrentState {
    /// Zeroed f32 states of `shapes`, keeping at most `max_snapshots` copies.
    pub fn new(
        context: &Arc<WgpuContext>,
        shapes: Vec<Vec<usize>>,
        max_snapshots: usize,
    ) -> Result<Self> {
        let states = Self::allocate(context, &shapes, "recurrent state")?;
        Ok(Self {
            context: context.clone(),
            shapes,
            states,
            snapshots: Vec::new(),
            spare: Vec::new(),
            max_snapshots,
            broken: None,
            live_len: 0,
            rewind_points: 0,
            trail: Vec::new(),
            trail_start: 0,
            trail_count: 0,
        })
    }

    fn allocate(
        context: &Arc<WgpuContext>,
        shapes: &[Vec<usize>],
        label: &str,
    ) -> Result<Vec<GpuTensor>> {
        shapes
            .iter()
            .map(|shape| GpuTensor::zeros(context, shape.clone(), DType::F32, label))
            .collect()
    }

    /// Keeps the states after each of a pass's last `points` tokens.
    pub fn keep_rewind_points(&mut self, points: usize) {
        if points != self.rewind_points {
            self.trail.clear();
            self.trail_count = 0;
        }
        self.rewind_points = points;
    }

    /// For a pass of `seq` tokens, the first count of them to keep the states
    /// after and how many, ending one before the pass does; `None` when rewind
    /// points are off or the pass is a single token.
    pub fn rewind_range(&self, seq: usize) -> Option<(usize, usize)> {
        let from = seq.saturating_sub(self.rewind_points).max(1);
        (self.rewind_points > 0 && from < seq).then(|| (from, seq - from))
    }

    /// The trail's buffers, made on first use, for a pass to write into.
    pub fn trail_buffers(&mut self) -> Result<Vec<GpuTensor>> {
        if self.trail.is_empty() {
            let points = self.rewind_points.max(1);
            self.trail = self
                .shapes
                .iter()
                .map(|shape| {
                    let numel: usize = shape.iter().product();
                    GpuTensor::zeros(
                        &self.context,
                        vec![points * numel],
                        DType::F32,
                        "recurrent trail",
                    )
                })
                .collect::<Result<_>>()?;
        }
        Ok(self.trail.clone())
    }

    /// Records that the pass just encoded wrote the states after `start`,
    /// `start + 1`, ... tokens into the trail, `count` of them.
    pub fn set_trail(&mut self, start: usize, count: usize) {
        self.trail_start = start;
        self.trail_count = count;
    }

    /// Records that a pass took the live states to `len` tokens.
    pub fn advanced_to(&mut self, len: usize) {
        self.live_len = len;
    }

    fn in_trail(&self, len: usize) -> bool {
        self.trail_count > 0 && len >= self.trail_start && len < self.trail_start + self.trail_count
    }

    /// The live states, in the order of their shapes.
    pub fn states(&self) -> &[GpuTensor] {
        &self.states
    }

    /// Fails if a cut back left the states at the wrong position.
    pub fn check_usable(&self) -> Result<()> {
        match self.broken {
            Some(len) => anyhow::bail!(
                "the recurrent state cannot be cut back to {len} tokens; start from an empty cache"
            ),
            None => Ok(()),
        }
    }

    /// Buffers shaped like the states, for a pass to write a snapshot into;
    /// [`keep`](Self::keep) them once the pass is encoded. Their contents are
    /// whatever an earlier snapshot left.
    pub fn take_slot(&mut self) -> Result<Vec<GpuTensor>> {
        match self.spare.pop() {
            Some(slot) => Ok(slot),
            None => Self::allocate(&self.context, &self.shapes, "recurrent snapshot"),
        }
    }

    /// Records `states` as the state after `len` tokens, dropping the oldest
    /// snapshot when there are too many.
    pub fn keep(&mut self, len: usize, states: Vec<GpuTensor>) {
        if let Some(i) = self.snapshots.iter().position(|s| s.len == len) {
            let old = self.snapshots.remove(i);
            self.spare.push(old.states);
        }
        if self.snapshots.len() == self.max_snapshots {
            let old = self.snapshots.remove(0);
            self.spare.push(old.states);
        }
        self.snapshots.push(Snapshot { len, states });
    }

    /// Encodes a copy of the live states as the snapshot after `len` tokens.
    pub fn snapshot(&mut self, encoder: &mut crate::gpu::GpuEncoder, len: usize) -> Result<()> {
        let slot = self.take_slot()?;
        for (from, to) in self.states.iter().zip(&slot) {
            encoder.copy_buffer_to_buffer(from.buffer(), 0, to.buffer(), 0, from.buffer().size());
        }
        self.keep(len, slot);
        Ok(())
    }

    /// The longest length of at most `len` the states can be cut back to,
    /// with `current` tokens in them now.
    pub fn reusable_prefix(&self, _current: usize, len: usize) -> usize {
        if len >= self.live_len {
            return self.live_len;
        }
        let trail = (self.trail_count > 0 && len >= self.trail_start)
            .then(|| len.min(self.trail_start + self.trail_count - 1));
        self.snapshots
            .iter()
            .map(|s| s.len)
            .filter(|&l| l <= len)
            .chain(trail)
            .max()
            .unwrap_or(0)
    }

    /// Moves the states from `current` tokens to `len`: to the start, or back
    /// to a snapshot. Anywhere else marks them unusable.
    pub fn set_len(&mut self, current: usize, len: usize) {
        if len == current && self.broken.is_none() {
            return;
        }
        if len == 0 {
            self.clear();
            return;
        }
        if len == self.live_len {
            self.broken = None;
            return;
        }
        if len < self.live_len && self.in_trail(len) {
            let slot = (len - self.trail_start) as u64;
            let mut encoder =
                crate::gpu::GpuEncoder::from_encoder(self.context.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("restore recurrent trail"),
                    },
                ));
            for (from, to) in self.trail.iter().zip(&self.states) {
                let size = to.buffer().size();
                encoder.copy_buffer_to_buffer(from.buffer(), slot * size, to.buffer(), 0, size);
            }
            self.context.queue.submit(Some(encoder.finish()));
            self.trail_count = len - self.trail_start + 1;
            self.forget_after(len);
            self.live_len = len;
            self.broken = None;
            return;
        }
        if len < self.live_len
            && let Some(i) = self.snapshots.iter().position(|s| s.len == len)
        {
            let mut encoder =
                crate::gpu::GpuEncoder::from_encoder(self.context.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("restore recurrent snapshot"),
                    },
                ));
            for (from, to) in self.snapshots[i].states.iter().zip(&self.states) {
                encoder.copy_buffer_to_buffer(
                    from.buffer(),
                    0,
                    to.buffer(),
                    0,
                    from.buffer().size(),
                );
            }
            self.context.queue.submit(Some(encoder.finish()));
            self.forget_after(len);
            // Trail entries past `len` are gone with the snapshots.
            self.trail_count = self
                .trail_count
                .min((len + 1).saturating_sub(self.trail_start));
            self.live_len = len;
            self.broken = None;
            return;
        }
        self.broken = Some(len);
    }

    /// Drops snapshots past `len`: they belong to a continuation that is gone.
    fn forget_after(&mut self, len: usize) {
        let (kept, dropped): (Vec<_>, Vec<_>) =
            self.snapshots.drain(..).partition(|s| s.len <= len);
        self.snapshots = kept;
        self.spare.extend(dropped.into_iter().map(|s| s.states));
    }

    /// Zeroes the states and forgets every snapshot.
    pub fn clear(&mut self) {
        let mut encoder =
            crate::gpu::GpuEncoder::from_encoder(self.context.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("clear recurrent state"),
                },
            ));
        for state in &self.states {
            encoder.clear_buffer(state.buffer(), 0, None);
        }
        self.context.queue.submit(Some(encoder.finish()));
        self.spare
            .extend(self.snapshots.drain(..).map(|s| s.states));
        self.broken = None;
        self.live_len = 0;
        self.trail_count = 0;
    }

    /// A copy with buffers of its own.
    pub fn deep_clone(&self) -> Self {
        let copy = |states: &[GpuTensor]| -> Vec<GpuTensor> {
            states
                .iter()
                .map(|t| t.deep_clone("recurrent state copy"))
                .collect()
        };
        Self {
            context: self.context.clone(),
            shapes: self.shapes.clone(),
            states: copy(&self.states),
            snapshots: self
                .snapshots
                .iter()
                .map(|s| Snapshot {
                    len: s.len,
                    states: copy(&s.states),
                })
                .collect(),
            spare: Vec::new(),
            max_snapshots: self.max_snapshots,
            broken: self.broken,
            live_len: self.live_len,
            rewind_points: self.rewind_points,
            trail: copy(&self.trail),
            trail_start: self.trail_start,
            trail_count: self.trail_count,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::Cache;
    use crate::gpu::GpuKVCache;

    async fn cache(max_snapshots: usize) -> GpuKVCache {
        let ctx = WgpuContext::new().await.unwrap();
        let recurrent =
            GpuRecurrentState::new(&ctx, vec![vec![2], vec![1, 3]], max_snapshots).unwrap();
        GpuKVCache::new(&ctx, 1, 1, 1, 4, 64)
            .unwrap()
            .with_recurrent(recurrent)
    }

    /// Stands in for a forward pass of `n` tokens that leaves every state
    /// value at `value`.
    fn advance(c: &mut GpuKVCache, n: usize, value: f32) {
        let r = c.recurrent().unwrap();
        for state in r.states() {
            let values = vec![value; state.num_elements()];
            r.context
                .queue
                .write_buffer(state.buffer(), 0, bytemuck::cast_slice(&values));
        }
        c.increment_len(n);
    }

    async fn values(c: &GpuKVCache) -> (Vec<f32>, Vec<f32>) {
        let states = c.recurrent().unwrap().states();
        let a = states[0].to_ndarray_1d::<f32>().await.unwrap().to_vec();
        let b = states[1].to_ndarray_2d::<f32>().await.unwrap();
        (a, b.iter().copied().collect())
    }

    fn snapshot(c: &mut GpuKVCache) {
        let len = c.get_seq_length();
        let r = c.recurrent_mut().unwrap();
        let mut encoder = crate::gpu::GpuEncoder::from_encoder(
            r.context.device.create_command_encoder(&Default::default()),
        );
        r.snapshot(&mut encoder, len).unwrap();
        r.context.queue.submit(Some(encoder.finish()));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn cutting_back_to_a_snapshot_restores_the_states_taken_there() {
        let mut c = cache(8).await;
        advance(&mut c, 10, 1.5);
        snapshot(&mut c);
        advance(&mut c, 5, 7.0);
        assert_eq!(c.reusable_prefix(12), 10);
        assert_eq!(c.reusable_prefix(15), 15);

        c.set_seq_length(10);
        assert_eq!(c.get_seq_length(), 10);
        assert!(c.recurrent().unwrap().check_usable().is_ok());
        assert_eq!(values(&c).await, (vec![1.5; 2], vec![1.5; 3]));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn cutting_back_where_no_snapshot_is_refuses_until_cleared() {
        let mut c = cache(8).await;
        advance(&mut c, 10, 2.0);
        assert_eq!(c.reusable_prefix(9), 0);
        c.set_seq_length(4);
        assert!(c.recurrent().unwrap().check_usable().is_err());

        c.set_seq_length(0);
        assert!(c.recurrent().unwrap().check_usable().is_ok());
        assert_eq!(values(&c).await, (vec![0.0; 2], vec![0.0; 3]));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_oldest_snapshot_goes_first_and_later_ones_go_with_a_cut() {
        let mut c = cache(2).await;
        for step in 1..=3 {
            advance(&mut c, 1, step as f32);
            snapshot(&mut c);
        }
        assert_eq!(c.reusable_prefix(1), 0, "the first of three was dropped");
        assert_eq!(c.reusable_prefix(2), 2);

        c.set_seq_length(2);
        assert_eq!(values(&c).await, (vec![2.0; 2], vec![2.0; 3]));
        // The state at 3 belonged to the continuation that was cut.
        advance(&mut c, 2, 9.0);
        assert_eq!(c.reusable_prefix(3), 2);
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn a_pass_can_be_cut_back_to_any_rewind_point() {
        let mut c = cache(8).await;
        c.keep_rewind_points(4);
        advance(&mut c, 10, 1.0);
        // A pass of five tokens from 10 writes the states after 1 to 4 of
        // them into the trail, each filled with the length it stands for.
        let r = c.recurrent_mut().unwrap();
        let (from, count) = r.rewind_range(5).unwrap();
        assert_eq!((from, count), (1, 4));
        for (buffer, shape) in r.trail_buffers().unwrap().iter().zip(r.shapes.clone()) {
            let numel: usize = shape.iter().product();
            let values: Vec<f32> = (0..count)
                .flat_map(|i| vec![(10 + from + i) as f32; numel])
                .collect();
            r.context
                .queue
                .write_buffer(buffer.buffer(), 0, bytemuck::cast_slice(&values));
        }
        r.set_trail(10 + from, count);
        advance(&mut c, 5, 15.0);

        assert_eq!(c.reusable_prefix(13), 13);
        c.set_seq_length(13);
        assert!(c.recurrent().unwrap().check_usable().is_ok());
        assert_eq!(values(&c).await, (vec![13.0; 2], vec![13.0; 3]));
        c.set_seq_length(11);
        assert_eq!(values(&c).await, (vec![11.0; 2], vec![11.0; 3]));
        assert_eq!(c.reusable_prefix(14), 11, "points past a cut are gone");
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn the_kv_end_can_move_past_the_states_and_back() {
        let mut c = cache(8).await;
        advance(&mut c, 10, 3.0);
        c.set_seq_length(11);
        assert!(c.recurrent().unwrap().check_usable().is_err());
        c.set_seq_length(10);
        assert!(c.recurrent().unwrap().check_usable().is_ok());
        assert_eq!(values(&c).await, (vec![3.0; 2], vec![3.0; 3]));
    }

    #[tokio::test]
    #[ignore = "GPU required"]
    async fn a_clone_has_states_of_its_own() {
        let mut c = cache(8).await;
        advance(&mut c, 3, 4.0);
        let copy = c.clone_box();
        advance(&mut c, 1, 5.0);
        let copy = copy.as_any().downcast_ref::<GpuKVCache>().unwrap();
        assert_eq!(values(copy).await, (vec![4.0; 2], vec![4.0; 3]));
    }
}
