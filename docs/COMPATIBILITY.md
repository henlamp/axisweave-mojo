# Compatibility

The development source API targets Axisweave on Mojo 1.2.0, macOS ARM64
and Linux x86-64. The compiler version is an exact dependency. A `.mojoc`
artifact belongs to the compiler that built it; another compiler needs a rebuild
and its own acceptance run.

## Axisweave

The contract includes named rearrangement/repetition, numeric and logical
reductions, native custom row callbacks, pack/unpack and inferred splits,
read-only dynamic/static views, named contractions, shape parsing and linear
inference with caller-owned weights and optional bias.

Float32/Float64 support the five numeric reductions and contractions. Int32,
Int64, UInt32 and UInt64 support sum/product/min/max; sum and product wrap at
the input width and integer mean is rejected. Bool and boolean Scalar support
any/all. Packing and views preserve defaultable, trivially register-passable
elements. Arithmetic on arbitrary records, autograd and framework adapters are outside this contract.

Shapes use nonnegative Int extents. Dynamic strides are nonnegative and count
elements. Empty products are independent of axis order. Logical axes and byte
extents must fit the checked integer bounds. Plans own metadata; views borrow
source storage through tracked origins. Returned shape spans are immutable.
Underscore-prefixed fields/modules and raw metadata constructors are internal.
Use the documented planning functions to construct dynamic recipes.

Caller outputs have exact planned lengths. Source/output overlap and overlapping
unpack destinations are rejected before writes. Structural/input failures leave
outputs unchanged. Custom callbacks may retain completed rows when a later
callback raises; the failing row remains unchanged. Non-reducing custom plans
retain identity semantics and do not call the reducer. Floating-point reductions
use the documented NaN and signed-zero rules, without a reproducibility promise
across different execution architectures.

## GPU execution

`axisweave.gpu.DeviceTransform` accepts an existing `TransformRecipe` and implements
Float32 rearrange/repeat and sum/mean/min/max/prod. `DeviceEinsum` accepts a binary
`EinsumRecipe`, including diagonals, ellipsis and broadcasting. Packing, custom
callbacks, logical/integer operations and contractions with other operand counts
remain CPU APIs. Explicit `DeviceTransform64` and `DeviceEinsum64`
target CUDA; the default plan still accepts only Float32 buffers. No narrowing or
automatic CPU fallback occurs. Apple Float64 remains in the CPU API.

`DeviceRows` and `DeviceRows64` upload validated host row indices or masks once.
Gather reads device buffers; scatter writes disjoint selected rows with
deterministic last-occurrence semantics. `DeviceSegments` and `DeviceSegments64`
sum contiguous segments using host offsets.

`DeviceMaskPlan` compacts device UInt8 masks into stable Int32 indices and a
device count using preallocated scan buffers. Gather/scatter operate on fixed
row capacity; unused gather rows are zero. `count_into` and `indices_into`
copy metadata into caller-owned device buffers. `axisweave.dynamic.DeviceIndexPlan`
and `DeviceSegmentPlan` snapshot arbitrary Int32 indices/offsets on-device.
Invalid metadata sets status 1 and prevents all destination writes; status 0
means valid. Duplicate scatter targets use the last index. Empty segments sum
and average to zero. `execute_fused_into` accepts a stateless compile-time Mojo
scalar function fused into transform/reduction output.

`axisweave.max_ops.max_matmul_into[m,n,k]` explicitly uses MAX's TileTensor
matmul with positive compile-time dimensions and exact Float32 buffers. GPU
execution permits MAX's default multiply precision, which can differ from
generic contractions. It performs no implicit CPU fallback.

`max_einsum_into` and `MaxDeviceEinsum` select dense MAX matmul for canonical
two-operand matrix plans with positive runtime dimensions; other layouts use
the generic contraction. This is an explicit opt-in to MAX's math policy.
`DeviceMaskPlan.gather_affine_into` fuses compaction and per-feature affine
normalization. `DeviceMaskReplay` binds fixed allocations and can capture the
scan/gather sequence on CUDA. Metal uses ordered dispatch; requesting capture
on it raises. CUDA capture was qualified on RTX 3070.

Full MAX Graph users can load the Axisweave package as a custom extension and
invoke `axisweave_masked_affine_gather`. It accepts device tensors for source,
indices, selected count, feature scale and bias. Invalid index/count data and
unused output rows yield zero rather than out-of-range memory access. The core
library only requires MAX Core; the Graph consumer uses the matching full MAX runtime.

The static index functions of `StaticRecipe` and `StaticEinsum` contain no device
API and can be called from caller-launched kernels. Compilation is checked for sm_86,
gfx942, gfx1100, gfx1201 and apple-m4. AMD has compilation checks only: no
execution or run time has been measured, and Axisweave has no HIP device plans.

GPU execution requires matching MAX Core (26.7.0 for Mojo 1.2.0), Metal or CUDA.
On CUDA, MAX matmul additionally requires a compatible cuBLAS shared library
on the runtime library search path. Dense MAX plans check the dependency before
execution; generic Axisweave kernels do not require it.
Plan construction uploads rank-sized metadata and synchronizes once. Calls accept
buffers from that exact context and enqueue work without host transfers. Synchronize
before host access. Input storage must stay unchanged until queued work completes.
Exact output lengths and source/output overlap, including sub-buffers, are checked
before writes. Output grids must fit 2^31-1 blocks of 128 threads. A driver or kernel failure can leave output incomplete.

Apple M4 Pro Float32 and NVIDIA RTX 3070 (sm_86) Float32/Float64 have native parity checks.
NVIDIA sm_80/sm_90/sm_120 have compilation checks; execution there remains unverified.
The RTX 3070 acceptance is a correctness check, not a performance benchmark.
Floating-point reductions/contractions can differ by rounding between backends;
NaN and signed-zero rules match the CPU contract. Generic kernels parallelize output rows;
the opt-in dense MAX path uses separate matmul kernels.
Validated small layouts use 32-bit indexing; larger metadata retains the 64-bit path.

## Compatibility

Patch releases preserve the documented API, ownership and error contracts.
Breaking changes in 0.x require a new minor version and migration instructions.
Internal symbols are not public API.

`tests/api` records public declarations and exports. `check_api.py` rejects drift;
baseline changes require a compatibility review.
