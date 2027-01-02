# Changelog

## 0.2.2

Clarify upstream attribution and document Modular trademarks.

## 0.2.1

Mojo 1.3.0 and MAX Core 26.8.0.
`StaticRecipe.source_index` and `batched_source_index` expose the compile-time
index math for caller-launched kernels, including reductions and an outermost
batch axis sized at run time. Compile checks cover NVIDIA, AMD and Apple targets;
AMD execution is unmeasured.
`StaticEinsum` provides the same index math for contractions, per operand.
`lengths` supplies static axis lengths from compile-time parameters.
Static index math needs fewer instructions and closes the CPU gap for axis lengths
that are not powers of two.
CPU transforms copy adjacent source axes as one block. Prepared dynamic transforms
and reductions walk their axes instead of recomputing each index. Results and
reduction order are unchanged.
Two-operand CPU contractions use a dedicated kernel with wider SIMD steps. The
summation order is unchanged, but fused multiply-add can change the last digits.

## 0.2.0

Mojo 1.2.0 and MAX Core 26.7.0. Indexed row gather, deterministic scatter,
mask selection and segmented sums on CPU and GPU. Reusable device plans with
host indices, masks and offsets. Explicit CUDA Float64 plans.
Device-resident stable mask compaction with capacity-bounded gather/scatter.
Opt-in MAX TileTensor matmul on CPU and GPU.
Plan-derived MAX dense contraction dispatch, fused masked affine gather and
fixed-allocation CUDA DeviceGraph replay with ordered execution on Metal.
Registered MAX Graph masked affine gather for fixed-capacity tensors.
Device-generated index lists and ragged segment offsets with queued validation;
stateless Mojo epilogues fused into transforms and reductions.

Linux x86-64 Conda packages, native installed-consumer checks and platform-bound
artifact verification. RTX 3070 Float32/Float64 CPU/NumPy parity checks; focused GPU test
targets and single-thread compilation, with benchmarks now opt-in.

## 0.1.0

Initial release. Named-axis transforms, reductions, contractions and borrowed views.
Float32 GPU transforms, numeric reductions and binary contractions; Apple Metal
parity checks and NVIDIA PTX compilation. Float64 CPU support is unchanged.
