# Validation

Run `uv run python tools/check_all.py` on the target platform with Mojo 1.2.0.
The [earlier native checks](https://github.com/henlamp/axisweave-mojo/actions/runs/38909412932)
cover the recorded macOS/Linux sources, compilers and fresh Pixi consumers.

Checks compare einops/NumPy results, shapes, aliases, reductions and lifetime rejection.
Executable examples and installed consumers are checked separately.
Exact source identities, compiler versions and reports: [CI artifacts](https://github.com/henlamp/axisweave-mojo/actions/workflows/checks.yml).

`uv run python tools/check_gpu.py --require-api metal` requires real Apple GPU
execution and compares Float32 against CPU and independently generated NumPy/einops
fixtures, including strided/empty tensors, aliases and queued lifetimes. The sensor
pipeline checks device-resident composition; row gather/scatter, mask and segment
tests cover Float32 and CUDA Float64. Float64 on Metal remains unsupported.
The mask tests cover empty, partial-block and multi-level scan sizes; MAX
matmul tests compare CPU/GPU kernels with independent scalar multiplication.
`--compile-only` checks both index widths of transform and contraction kernels for
NVIDIA sm_80/sm_86/sm_90/sm_120 and records that no GPU executed. Normal CI uses this mode.
The manual GPU workflow requires a registered `metal` or `cuda` self-hosted runner.

Historical [Metal](evidence/020-metal.json) and [RTX 3070](evidence/020-cuda.json)
reports cover Float32 on their recorded source revisions. Development source
`bb3e242` passed native RTX 3070 Float32/Float64, indexed kernels, MAX dispatch,
DeviceGraph replay and Full MAX Graph checks. Requalify the exact release source.

`tests/gpu-verification.json` records current input hashes and hardware identity;
`tests/gpu-benchmark.json` separates warmed GPU execution from transfers and CPU
execution. Timings require `--benchmark`, have no pass threshold and imply no general speedup.
Use `--arch sm_86 --compiler-threads 1` for focused checks. Shared hosts still need
their own resource reservation and limits.
On NVIDIA, the matmul tests need cuBLAS available on the runtime library path.

Run `uv run mojo run --Werror -I src tests/max_matmul_benchmark.mojo` for a warmed
generic-einsum/MAX matmul comparison on the current device.
`tests/gpu_mask_benchmark.mojo` compares separate gather/affine with fused
execution using identical device buffers and outputs. Replay tests exercise
ordered Metal dispatch and CUDA capture on a CUDA host.
`uv run --with max==26.7.0 python tools/check_max_graph.py` checks the registered
operator on CPU and the available GPU against NumPy, including invalid indices.
Pass `--extension PATH` to test a precompiled Axisweave module.
`tests/gpu_dynamic_benchmark.mojo` measures device-metadata preparation and
subsequent index/segment execution; timings exclude host transfers.
