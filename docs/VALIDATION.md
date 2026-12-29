# Validation

Run with Mojo 1.3.0 on the target platform:

```sh
uv run python tools/check_all.py
uv run python tools/check_gpu.py --require-api metal --arch sm_86
```

Use `--require-api cuda` on NVIDIA and `--require-api hip` on AMD. Tests cover shapes, aliases, reductions,
lifetime rejection and independent NumPy/einops references. Reports and timings
are generated in `.build/reports`; failures cannot retain a successful receipt.

GPU checks cover strided/empty tensors, indexed operations, mask compaction,
queued lifetimes, MAX matmul and device-resident composition. Metal supports
Float32; CUDA also tests Float64. `--compile-only` checks GPU code generation
without hardware execution. NVIDIA matmul needs cuBLAS. Run
`uv run python tools/check_gpu.py --cuda-blas-missing` on a CUDA host without it.

`tools/check_static_index.py` compares static indices with einops and NumPy,
compiles custom kernels for sm_86, gfx942, gfx1100, gfx1201 and apple-m4 without
a GPU, and prints instruction counts next to hand-written indices. Counts are
static and are not run times; the Apple listing is LLVM IR.
Run `uv run mojo run -I src -I tests/reference benchmarks/static_index_benchmark.mojo`
to time both forms on the CPU. `check_gpu.py` runs the same kernels on hardware.

Historical [CPU and package checks](https://github.com/henlamp/axisweave-mojo/actions/runs/38909412932),
[Metal](evidence/020-metal.json) and [RTX 3070](evidence/020-cuda.json) reports
apply to their recorded revisions. `bb3e242` also passed native CUDA Float64,
MAX dispatch, DeviceGraph replay and MAX Graph checks. Requalify the release source.

`.build/reports/gpu-verification.json` records current input hashes and hardware identity;
precompiled-module runs require the matching compiler, source and binary hashes
from `build_packages.py` before and after execution.
`.build/reports/gpu-benchmark.json` separates warmed GPU execution from transfers and CPU
execution. Timings require `--benchmark`, have no pass threshold and imply no general speedup.
Use `--arch sm_86 --compiler-threads 1` for focused checks on a shared host.

Run `uv run mojo run --Werror -I src benchmarks/max_matmul_benchmark.mojo` for a warmed
generic-einsum/MAX matmul comparison on the current device.
`benchmarks/gpu_mask_benchmark.mojo` compares separate and fused gather/affine;
`benchmarks/gpu_dynamic_benchmark.mojo` separates metadata preparation and execution.
`uv run --with max==26.8.0 python tools/check_max_graph.py` checks the registered
operator on CPU and the available GPU against NumPy, including invalid indices.
Pass `--extension PATH` to test a precompiled Axisweave module.
