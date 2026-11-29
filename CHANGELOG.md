# Changelog

## 0.2.0 (unreleased)

Mojo 1.2.0 and MAX Core 26.7.0. Indexed row gather, deterministic scatter,
mask compaction and segmented sums on CPU. Explicit CUDA Float64 plans.
Reusable device row plans for gather and deterministic scatter.

Linux x86-64 Conda packages, native installed-consumer checks and platform-bound
artifact verification. RTX 3070 Float32 CPU/NumPy parity checks; focused GPU test
targets and single-thread compilation, with benchmarks now opt-in.

## 0.1.0

Initial release. Named-axis transforms, reductions, contractions and borrowed views.
Float32 GPU transforms, numeric reductions and binary contractions; Apple Metal
parity checks and NVIDIA PTX compilation. Float64 CPU support is unchanged.
