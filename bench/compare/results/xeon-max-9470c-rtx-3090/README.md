# Xeon Max 9470C and RTX 3090

Results for [#153](https://github.com/kjarni-ai/kjarni/issues/153) using the [benchmark scripts at 24c426b](https://github.com/kjarni-ai/kjarni/tree/24c426b33b7ec14c187ed855e4003e71cd7e74b2/bench/compare).

- Ubuntu 24.04.4 LTS, Xeon CPU Max 9470C (52 cores, 104 threads, four NUMA nodes), 64 GB RAM, RTX 3090 24 GB.
- Release build, Python 3.12.3, PyTorch 2.13.0 (CPU and cu130), Transformers 5.16.1, Sentence Transformers 6.0.1 and ONNX Runtime 1.31.0.

Run from `bench/compare` with the benchmark environments and model caches in place. Use a fresh results directory for each run. The scripts write into `results/`.

| File | How it was collected |
|---|---|
| encoders.json | CPU `run_encoders.py`, default and 8 threads, twice each. |
| encoders-tuned.json | Same sweep with the second setting changed to 52 threads for Kjarni and 104 for PyTorch. ONNX Runtime kept 8. |
| thread-scaling.json | Two fresh processes per thread count on MiniLM. Set `RAYON_NUM_THREADS` for Kjarni or `TORCH_THREADS` for PyTorch and run `python encoder_worker.py ENGINE embed-minilm` with the CPU environment. |
| numa.json | MiniLM placement tests described below. |
| matrix.json | GPU MiniLM only, using `ONLY=encoders DEVICES=gpu TASKS=embed-minilm python run_matrix.py`. Kjarni used Vulkan, PyTorch and ONNX Runtime used CUDA. |

The encoder and GPU tables use the fastest warmed batch of 64. The CPU sweep and scaling runs waited for low load averages. The GPU and fixed-thread placement tests used the instantaneous utilization checks in `wait_quiet`. All runs were serial at nice +10 on a shared host.

## NUMA

`best_threads_node0` repeats each engine's best thread count by mean minimum batch time with `numactl --cpunodebind=0 --membind=0`. Node 0 has only 26 logical CPUs, so these runs also measure oversubscription.

`fixed_13_threads` records five runs per placement. Prefix the worker command with `numactl` and the arguments in each row. For the memory comparison, hold CPUs 0–12 fixed and vary only `--membind`. For each run divide 64,000 by `batch_ms.median`, then take the median across runs. Kjarni measured 154.4 items/s locally and 148.6–152.9 items/s remotely.
