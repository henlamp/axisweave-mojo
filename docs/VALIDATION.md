# Tests and benchmarks

Run the CPU checks from the checkout with the locked Mojo toolchain:

```sh
uv run --locked python tools/check_all.py
```

The suite covers layouts, reductions, aliasing and lifetimes against NumPy and einops. Reports go to `.build/reports`.

## GPU

```sh
uv run --locked python tools/check_gpu.py --require-api metal
uv run --locked python tools/check_gpu.py --require-api cuda --arch sm_86
```

Run the command for your device. Use `--compile-only` to check code generation. Metal covers Float32 and CUDA also covers Float64. NVIDIA matmul needs cuBLAS. AMD HIP targets compile and hardware results remain open. [Platform details](COMPATIBILITY.md)

## Benchmarks

Add `--benchmark` to the GPU check to measure warm execution, transfers and CPU execution separately. For a warmed generic-einsum/MAX comparison on the current GPU:

```sh
uv run --locked mojo run --Werror -I src benchmarks/max_matmul_benchmark.mojo
```

[CPU and package checks](https://github.com/henlamp/axisweave-mojo/actions/runs/38909412932) · [Metal results](evidence/020-metal.json) · [RTX 3070 results](evidence/020-cuda.json)
