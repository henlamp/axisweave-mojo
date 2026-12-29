# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Explicit floating-point GPU execution. Requires the matching MAX Core SDK."""

from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
)
from std.collections import Dict, ImmSpan, List, Span, Optional
from std.sys.info import size_of
from .pattern import TransformRecipe, _validate_recipe, _product
from .contraction import EinsumRecipe
from .kinds import Reduction
from ._gpu_kernels import (
    _transform,
    _identity_value,
    _contract,
    _gather_rows,
    _scatter_rows,
    _segment_sum,
)
from .indexed import (
    _mask_indices,
    _row_extent,
    _validate_index,
    _validate_offsets,
)
from ._gpu_selection import (
    SCAN_BLOCK,
    _scan_block,
    _add_block_offsets,
    _compact_indices,
    _export_indices,
    _selected_rows,
    _selected_affine_rows,
)


comptime _BLOCK = 128


def _grid(count: Int) raises -> Int:
    var blocks = (count - 1) // _BLOCK + 1
    if count <= 0 or blocks > 2147483647:
        raise Error(
            "GPU output exceeds the portable one-dimensional grid limit"
        )
    return blocks


def _require_gpu[dtype: DType](ctx: DeviceContext) raises:
    comptime assert (
        dtype == .float32 or dtype == .float64
    ), "GPU buffers require Float32 or Float64"
    comptime if dtype == .float64:
        if ctx.api() != "cuda" and ctx.api() != "hip":
            raise Error("Float64 GPU execution requires CUDA or HIP")
    if ctx.api() != "metal" and ctx.api() != "cuda" and ctx.api() != "hip":
        raise Error("Axisweave GPU execution requires Metal, CUDA or HIP")


def _require_context[
    dtype: DType, //
](ctx: DeviceContext, buffer: DeviceBuffer[dtype]) raises:
    if buffer.context_unknown() != ctx.copy().into_unknown_target():
        raise Error("Device buffer belongs to another context")


def _require_indexed_io[
    dtype: DType, //
](
    ctx: DeviceContext,
    source: DeviceBuffer[dtype],
    destination: DeviceBuffer[dtype],
    source_count: Int,
    destination_count: Int,
) raises:
    _require_context(ctx, source)
    _require_context(ctx, destination)
    if len(source) != source_count or len(destination) != destination_count:
        raise Error("Device indexed operation extent mismatch")
    _require_disjoint(source, destination)


def _require_disjoint[
    dtype: DType, //
](source: DeviceBuffer[dtype], destination: DeviceBuffer[dtype]) raises:
    if len(source) == 0 or len(destination) == 0:
        return
    comptime element_bytes = size_of[Scalar[dtype]]()
    if (
        max(len(source), len(destination))
        > 9223372036854775807 // element_bytes
    ):
        raise Error("Device buffer byte extent overflows")
    var start = UInt(source.unsafe_ptr())
    var target = UInt(destination.unsafe_ptr())
    if start <= target:
        if target - start < UInt(len(source) * element_bytes):
            raise Error("Device source and destination overlap")
    elif start - target < UInt(len(destination) * element_bytes):
        raise Error("Device source and destination overlap")


def _narrow_metadata(values: Span[Int64, _]) -> Bool:
    for value in values:
        if value < 0 or value > 2147483647:
            return False
    return True


def _upload(
    ctx: DeviceContext, values: Span[Int64, _]
) raises -> DeviceBuffer[.int64]:
    var device = ctx.enqueue_create_buffer[.int64](len(values))
    if len(values) == 0:
        return device^
    ctx.enqueue_copy(dst_buf=device, src=values.as_imm())
    # Keep the borrowed host metadata alive until the queued copy completes.
    ctx.synchronize()
    return device^


struct TypedDeviceTransform[dtype: DType](Copyable):
    """Reusable floating-point transform/reduction on buffers from one GPU context.
    """

    var _ctx: DeviceContext[]
    var _recipe: TransformRecipe
    var _reduction: Reduction
    var _metadata: DeviceBuffer[.int64]
    var _narrow: Bool

    def __init__(
        out self,
        ctx: DeviceContext[],
        recipe: TransformRecipe,
        reduction: Reduction = .sum,
    ) raises:
        """Validate a CPU plan and upload its compact indexing metadata once."""
        _require_gpu[Self.dtype](ctx)
        var data = recipe._data.copy()
        _validate_recipe(data)
        if data.output_size > 0:
            _ = _grid(data.output_size)
        if data.operation == .reduce:
            if not reduction.supports[Self.dtype]():
                raise Error("GPU reductions require sum/mean/min/max/prod")
            if (
                data.reduction_size == 0
                and data.output_size > 0
                and (reduction == .min or reduction == .max)
            ):
                raise Error("Minimum or maximum of an empty reduction")
        self._ctx = ctx
        self._recipe = recipe.copy()
        self._reduction = reduction
        var values: List[Int64] = [
            Int64(len(data.output_axes)),
            Int64(len(data.reduced_axes)),
            Int64(data.input_offset),
            Int64(data.reduction_size),
        ]
        for axis in data.output_axes:
            values.append(Int64(data.axis_sizes[axis]))
            values.append(Int64(data.source_strides[axis]))
        for axis in data.reduced_axes:
            values.append(Int64(data.axis_sizes[axis]))
            values.append(Int64(data.source_strides[axis]))
        self._narrow = (
            data.output_size <= 2147483647
            and data.required_storage <= 2147483647
            and _narrow_metadata(Span(values))
        )
        self._metadata = _upload(ctx, Span(values))

    def output_shape(
        self,
    ) -> Span[Int, origin_of(self._recipe._data.output_shape)]:
        """Borrow the planned dimensions without mutable metadata access."""
        return self._recipe.output_shape()

    def execute(
        self, source: DeviceBuffer[Self.dtype]
    ) raises -> DeviceBuffer[Self.dtype]:
        """Allocate output and enqueue execution; no host transfer or CPU fallback.
        """
        _require_context(self._ctx, source)
        if len(source) < self._recipe._data.required_storage:
            raise Error("Device source is smaller than the required storage")
        var result = self._ctx.enqueue_create_buffer[Self.dtype](
            self._recipe.output_size()
        )
        self.execute_into(source, result)
        return result^

    def execute_into(
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Check contexts, extents and overlap before enqueuing any output writes.
        """
        self._execute[_identity_value[Self.dtype]](source, destination)

    def execute_fused_into[
        epilogue: def(Scalar[Self.dtype]) thin -> Scalar[Self.dtype]
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Fuse a stateless Mojo scalar operation chain into transform/reduction output.
        """
        self._execute[epilogue](source, destination)

    def _execute[
        epilogue: def(Scalar[Self.dtype]) thin -> Scalar[Self.dtype]
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        _require_context(self._ctx, source)
        _require_context(self._ctx, destination)
        if len(source) < self._recipe._data.required_storage:
            raise Error("Device source is smaller than the required storage")
        var count = self._recipe.output_size()
        if len(destination) != count:
            raise Error("Device destination length disagrees")
        _require_disjoint(source, destination)
        if count == 0:
            return
        if self._recipe.operation() != .reduce:
            self._launch[.sum, False, epilogue](source, destination, count)
        elif self._reduction == .sum:
            self._launch[.sum, True, epilogue](source, destination, count)
        elif self._reduction == .mean:
            self._launch[.mean, True, epilogue](source, destination, count)
        elif self._reduction == .min:
            self._launch[.min, True, epilogue](source, destination, count)
        elif self._reduction == .max:
            self._launch[.max, True, epilogue](source, destination, count)
        else:
            self._launch[.prod, True, epilogue](source, destination, count)

    def _launch[
        kind: Reduction,
        reducing: Bool,
        epilogue: def(Scalar[Self.dtype]) thin -> Scalar[Self.dtype],
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
        count: Int,
    ) raises:
        if self._narrow:
            self._enqueue[kind, reducing, True, epilogue](
                source, destination, count
            )
        else:
            self._enqueue[kind, reducing, False, epilogue](
                source, destination, count
            )

    def _enqueue[
        kind: Reduction,
        reducing: Bool,
        narrow: Bool,
        epilogue: def(Scalar[Self.dtype]) thin -> Scalar[Self.dtype],
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
        count: Int,
    ) raises:
        self._ctx.enqueue_function[
            _transform[kind, reducing, narrow, Self.dtype, epilogue]
        ](
            source,
            destination,
            self._metadata,
            Int64(count),
            grid_dim=_grid(count),
            block_dim=_BLOCK,
        )


struct TypedDeviceEinsum[dtype: DType](Copyable):
    """Reusable binary floating-point contraction, including diagonals and broadcasting.
    """

    var _ctx: DeviceContext[]
    var _recipe: EinsumRecipe
    var _metadata: DeviceBuffer[.int64]
    var _narrow: Bool
    var _output_count: Int
    var _left_count: Int
    var _right_count: Int

    def __init__(out self, ctx: DeviceContext[], recipe: EinsumRecipe) raises:
        """Validate a two-operand CPU contraction plan and upload its metadata.
        """
        _require_gpu[Self.dtype](ctx)
        var extents = recipe._extents()
        if extents[0] > 0:
            _ = _grid(extents[0])
        if len(recipe._shapes) != 2:
            raise Error("GPU contractions require exactly two operands")
        self._ctx = ctx
        self._recipe = recipe.copy()
        self._output_count = extents[0]
        self._left_count = _product(Span(recipe._shapes[0]))
        self._right_count = _product(Span(recipe._shapes[1]))
        var values: List[Int64] = [
            Int64(recipe._output_rank),
            Int64(len(recipe._sizes) - recipe._output_rank),
            Int64(extents[1]),
        ]
        for axis in range(len(recipe._sizes)):
            values.append(Int64(recipe._sizes[axis]))
            values.append(Int64(recipe._strides[0][axis]))
            values.append(Int64(recipe._strides[1][axis]))
        self._narrow = (
            self._output_count <= 2147483647
            and max(self._left_count, self._right_count) <= 2147483647
            and _narrow_metadata(Span(values))
        )
        self._metadata = _upload(ctx, Span(values))

    def output_shape(self) -> Span[Int, origin_of(self._recipe._sizes)]:
        """Borrow the contraction's output dimensions."""
        return self._recipe.output_shape()

    def execute(
        self, left: DeviceBuffer[Self.dtype], right: DeviceBuffer[Self.dtype]
    ) raises -> DeviceBuffer[Self.dtype]:
        """Allocate output and enqueue a binary contraction on the GPU."""
        self._validate(left, right)
        var result = self._ctx.enqueue_create_buffer[Self.dtype](
            self._output_count
        )
        self.execute_into(left, right, result)
        return result^

    def _validate(
        self, left: DeviceBuffer[Self.dtype], right: DeviceBuffer[Self.dtype]
    ) raises:
        _require_context(self._ctx, left)
        _require_context(self._ctx, right)
        if len(left) != self._left_count or len(right) != self._right_count:
            raise Error("GPU contraction source length disagrees")

    def execute_into(
        self,
        left: DeviceBuffer[Self.dtype],
        right: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Validate both sources and disjoint exact output before writing."""
        self._validate(left, right)
        _require_context(self._ctx, destination)
        if len(destination) != self._output_count:
            raise Error("GPU contraction destination length disagrees")
        _require_disjoint(left, destination)
        _require_disjoint(right, destination)
        if self._output_count == 0:
            return
        if self._narrow:
            self._enqueue[True](left, right, destination)
        else:
            self._enqueue[False](left, right, destination)

    def _enqueue[
        narrow: Bool
    ](
        self,
        left: DeviceBuffer[Self.dtype],
        right: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        self._ctx.enqueue_function[_contract[narrow, Self.dtype]](
            left,
            right,
            destination,
            self._metadata,
            Int64(self._output_count),
            grid_dim=_grid(self._output_count),
            block_dim=_BLOCK,
        )


comptime DeviceTransform = TypedDeviceTransform[.float32]
comptime DeviceEinsum = TypedDeviceEinsum[.float32]
comptime DeviceTransform64 = TypedDeviceTransform[.float64]
comptime DeviceEinsum64 = TypedDeviceEinsum[.float64]


struct TypedDeviceRows[dtype: DType](Copyable):
    """Reusable validated row-selection plan for device-owned tensors."""

    var _ctx: DeviceContext[]
    var _source_count: Int
    var _selected_count: Int
    var _scatter_count: Int
    var _width: Int
    var _indices: DeviceBuffer[.int64]
    var _pairs: DeviceBuffer[.int64]

    def __init__(
        out self,
        ctx: DeviceContext[],
        rows: Int,
        width: Int,
        indices: ImmSpan[Int, _],
    ) raises:
        """Validate host indices and upload compact metadata once."""
        _require_gpu[Self.dtype](ctx)
        self._ctx = ctx
        self._source_count = _row_extent(rows, width)
        self._selected_count = _row_extent(len(indices), width)
        self._width = width
        if self._selected_count:
            _ = _grid(self._selected_count)
        var order = List[Int64](capacity=len(indices))
        var last = Dict[Int, Int]()
        for i in range(len(indices)):
            var row = indices[i]
            _validate_index(row, rows)
            order.append(Int64(row))
            last[row] = i
        var pairs = List[Int64]()
        for i in range(len(indices)):
            var row = indices[i]
            if last[row] == i:
                pairs.append(Int64(i))
                pairs.append(Int64(row))
        self._scatter_count = len(last) * width
        self._indices = _upload(ctx, Span(order))
        self._pairs = _upload(ctx, Span(pairs))

    def __init__(
        out self, ctx: DeviceContext[], width: Int, mask: ImmSpan[Bool, _]
    ) raises:
        """Select rows by an immutable host mask; tensor values remain on device.
        """
        var indices = _mask_indices(mask)
        self = Self(ctx, len(mask), width, ImmSpan(indices))

    def gather(
        self, source: DeviceBuffer[Self.dtype]
    ) raises -> DeviceBuffer[Self.dtype]:
        """Allocate a gathered device buffer without downloading values."""
        _require_context(self._ctx, source)
        if len(source) != self._source_count:
            raise Error("Device row source extent mismatch")
        var output = self._ctx.enqueue_create_buffer[Self.dtype](
            self._selected_count
        )
        self.gather_into(source, output)
        return output^

    def gather_into(
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Gather rows into a disjoint, exact-size destination."""
        _require_indexed_io(
            self._ctx,
            source,
            destination,
            self._source_count,
            self._selected_count,
        )
        if self._selected_count:
            self._ctx.enqueue_function[_gather_rows[Self.dtype]](
                source,
                destination,
                self._indices,
                Int64(self._width),
                Int64(self._selected_count),
                grid_dim=_grid(self._selected_count),
                block_dim=_BLOCK,
            )

    def scatter_into(
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Replace selected rows; the last occurrence of a duplicate wins."""
        _require_indexed_io(
            self._ctx,
            source,
            destination,
            self._selected_count,
            self._source_count,
        )
        if self._scatter_count:
            self._ctx.enqueue_function[_scatter_rows[Self.dtype]](
                source,
                destination,
                self._pairs,
                Int64(self._width),
                Int64(self._scatter_count),
                grid_dim=_grid(self._scatter_count),
                block_dim=_BLOCK,
            )


struct TypedDeviceSegments[dtype: DType](Copyable):
    """Reusable contiguous segment-sum plan with device-resident tensor values.
    """

    var _ctx: DeviceContext[]
    var _source_count: Int
    var _count: Int
    var _width: Int
    var _offsets: DeviceBuffer[.int64]

    def __init__(
        out self,
        ctx: DeviceContext[],
        rows: Int,
        width: Int,
        offsets: ImmSpan[Int, _],
    ) raises:
        """Validate host offsets covering all rows and upload them once."""
        _require_gpu[Self.dtype](ctx)
        _validate_offsets(offsets, rows)
        self._ctx = ctx
        self._width = width
        self._source_count = _row_extent(rows, width)
        self._count = _row_extent(len(offsets) - 1, width)
        if self._count:
            _ = _grid(self._count)
        var metadata = List[Int64](capacity=len(offsets))
        for offset in offsets:
            metadata.append(Int64(offset))
        self._offsets = _upload(ctx, Span(metadata))

    def execute(
        self, source: DeviceBuffer[Self.dtype]
    ) raises -> DeviceBuffer[Self.dtype]:
        """Allocate segment totals on the device, zeroing empty segments."""
        _require_context(self._ctx, source)
        if len(source) != self._source_count:
            raise Error("Device segment source extent mismatch")
        var output = self._ctx.enqueue_create_buffer[Self.dtype](self._count)
        self.execute_into(source, output)
        return output^

    def execute_into(
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
    ) raises:
        """Write segment totals into disjoint, exact-size device storage."""
        _require_indexed_io(
            self._ctx, source, destination, self._source_count, self._count
        )
        if self._count:
            self._ctx.enqueue_function[_segment_sum[Self.dtype]](
                source,
                destination,
                self._offsets,
                Int64(self._width),
                Int64(self._count),
                grid_dim=_grid(self._count),
                block_dim=_BLOCK,
            )


comptime DeviceRows = TypedDeviceRows[.float32]
comptime DeviceRows64 = TypedDeviceRows[.float64]
comptime DeviceSegments = TypedDeviceSegments[.float32]
comptime DeviceSegments64 = TypedDeviceSegments[.float64]


struct DeviceMaskPlan(Movable):
    """Stable device-resident mask compaction with reusable bounded scratch."""

    var _ctx: DeviceContext[]
    var _rows: Int
    var _prefixes: List[DeviceBuffer[.int32]]
    var _totals: List[DeviceBuffer[.int32]]
    var _indices: DeviceBuffer[.int32]
    var _prepared: Bool

    def __init__(out self, ctx: DeviceContext[], rows: Int) raises:
        """Allocate scan levels and index capacity once; no per-select allocation.
        """
        _require_gpu[.float32](ctx)
        if rows < 0 or rows > 2147483647:
            raise Error("Mask capacity must fit Int32")
        self._ctx = ctx
        self._rows = rows
        self._prefixes = List[DeviceBuffer[.int32]]()
        self._totals = List[DeviceBuffer[.int32]]()
        self._indices = ctx.enqueue_create_buffer[.int32](rows)
        self._prepared = False
        var size = rows
        while size > 0:
            var blocks = (size - 1) // SCAN_BLOCK + 1
            self._prefixes.append(ctx.enqueue_create_buffer[.int32](size))
            self._totals.append(ctx.enqueue_create_buffer[.int32](blocks))
            if blocks == 1:
                break
            size = blocks
        if rows == 0:
            self._totals.append(ctx.enqueue_create_buffer[.int32](1))

    def select(mut self, mask: DeviceBuffer[.uint8]) raises:
        """Enqueue stable selection; nonzero bytes select a row."""
        _require_context(self._ctx, mask)
        if len(mask) != self._rows:
            raise Error("Device mask extent mismatch")
        self._prepared = False
        if self._rows == 0:
            self._totals[0].enqueue_fill(0)
        else:
            self._ctx.enqueue_function[_scan_block[.uint8, True]](
                mask,
                self._prefixes[0],
                self._totals[0],
                Int32(self._rows),
                grid_dim=len(self._totals[0]),
                block_dim=SCAN_BLOCK,
            )
            for level in range(1, len(self._prefixes)):
                self._ctx.enqueue_function[_scan_block[.int32, False]](
                    self._totals[level - 1],
                    self._prefixes[level],
                    self._totals[level],
                    Int32(len(self._prefixes[level])),
                    grid_dim=len(self._totals[level]),
                    block_dim=SCAN_BLOCK,
                )
            for level in range(len(self._prefixes) - 2, -1, -1):
                self._ctx.enqueue_function[_add_block_offsets](
                    self._prefixes[level],
                    self._prefixes[level + 1],
                    Int32(len(self._prefixes[level])),
                    grid_dim=len(self._totals[level]),
                    block_dim=SCAN_BLOCK,
                )
            self._ctx.enqueue_function[_compact_indices](
                mask,
                self._prefixes[0],
                self._indices,
                Int32(self._rows),
                grid_dim=_grid(self._rows),
                block_dim=_BLOCK,
            )
        self._prepared = True

    def _require_selected(self) raises:
        if not self._prepared:
            raise Error("Select a device mask first")

    def count_into(self, destination: DeviceBuffer[.int32]) raises:
        """Copy the selected row count into a one-element device buffer."""
        self._require_selected()
        _require_context(self._ctx, destination)
        if len(destination) != 1:
            raise Error("Device mask count requires one element")
        self._ctx.enqueue_copy(
            dst_buf=destination, src_buf=self._totals[len(self._totals) - 1]
        )

    def indices_into(self, destination: DeviceBuffer[.int32]) raises:
        """Copy stable indices to row capacity; unused entries are -1."""
        self._require_selected()
        _require_context(self._ctx, destination)
        if len(destination) != self._rows:
            raise Error("Device mask index extent mismatch")
        if self._rows:
            self._ctx.enqueue_function[_export_indices](
                self._indices,
                self._totals[len(self._totals) - 1],
                destination,
                Int32(self._rows),
                grid_dim=_grid(self._rows),
                block_dim=_BLOCK,
            )

    def _execute[
        dtype: DType, //, scatter: Bool
    ](
        self,
        source: DeviceBuffer[dtype],
        destination: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        self._require_selected()
        _require_gpu[dtype](self._ctx)
        var extent = _row_extent(self._rows, width)
        _require_indexed_io(self._ctx, source, destination, extent, extent)
        if extent:
            self._ctx.enqueue_function[_selected_rows[dtype, scatter]](
                source,
                destination,
                self._indices,
                self._totals[len(self._totals) - 1],
                Int64(width),
                Int64(extent),
                grid_dim=_grid(extent),
                block_dim=_BLOCK,
            )

    def gather_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        destination: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Compact rows into fixed-capacity destination; unused rows are zero.
        """
        self._execute[False](source, destination, width)

    def scatter_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        destination: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Scatter the compact selected prefix; unselected destination rows remain.
        """
        self._execute[True](source, destination, width)

    def gather_affine_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        destination: DeviceBuffer[dtype],
        scale: DeviceBuffer[dtype],
        bias: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Fuse selected-row compaction with per-feature scale and bias."""
        self._require_selected()
        _require_gpu[dtype](self._ctx)
        var extent = _row_extent(self._rows, width)
        _require_indexed_io(self._ctx, source, destination, extent, extent)
        _require_context(self._ctx, scale)
        _require_context(self._ctx, bias)
        if len(scale) != width or len(bias) != width:
            raise Error("Affine coefficient extent mismatch")
        _require_disjoint(scale, destination)
        _require_disjoint(bias, destination)
        if extent:
            self._ctx.enqueue_function[_selected_affine_rows[dtype]](
                source,
                destination,
                self._indices,
                self._totals[len(self._totals) - 1],
                scale,
                bias,
                Int64(width),
                Int64(extent),
                grid_dim=_grid(extent),
                block_dim=_BLOCK,
            )


struct DeviceMaskReplay(Movable):
    """Reusable mask-to-gather sequence over fixed device allocations.

    Capture on CUDA, or replay the same ordered direct dispatch on Metal.
    The buffers and scan scratch stay owned for the graph's lifetime.
    """

    var _ctx: DeviceContext[]
    var _plan: DeviceMaskPlan
    var _mask: DeviceBuffer[.uint8]
    var _source: DeviceBuffer[.float32]
    var _destination: DeviceBuffer[.float32]
    var _width: Int
    var _extent: Int
    var _graph: Optional[DeviceGraph]

    def __init__(
        out self,
        ctx: DeviceContext[],
        mask: DeviceBuffer[.uint8],
        source: DeviceBuffer[.float32],
        destination: DeviceBuffer[.float32],
        width: Int,
        *,
        capture: Bool = False,
    ) raises:
        """Bind a fixed mask, source, destination and capacity for repeated execution.
        """
        _require_gpu[.float32](ctx)
        _require_context(ctx, mask)
        var extent = _row_extent(len(mask), width)
        _require_indexed_io(ctx, source, destination, extent, extent)
        if capture and ctx.api() != "cuda":
            raise Error("Axisweave graph capture requires CUDA")
        self._ctx = ctx
        self._plan = DeviceMaskPlan(ctx, len(mask))
        self._mask = mask
        self._source = source
        self._destination = destination
        self._width = width
        self._extent = extent
        self._graph = None
        if capture and extent:
            self._capture()

    def _capture(mut self) raises:
        def build(mut builder: DeviceGraphBuilder) raises {imm}:
            var scan_mask = self._ctx.compile_function[
                _scan_block[.uint8, True]
            ]()
            var scan_counts = self._ctx.compile_function[
                _scan_block[.int32, False]
            ]()
            var add = self._ctx.compile_function[_add_block_offsets]()
            var compact = self._ctx.compile_function[_compact_indices]()
            var gather = self._ctx.compile_function[
                _selected_rows[.float32, False]
            ]()
            var node = builder.add_function(
                scan_mask,
                self._mask,
                self._plan._prefixes[0],
                self._plan._totals[0],
                Int32(self._plan._rows),
                grid_dim=len(self._plan._totals[0]),
                block_dim=SCAN_BLOCK,
            )
            for i in range(1, len(self._plan._prefixes)):
                node = builder.add_function(
                    scan_counts,
                    self._plan._totals[i - 1],
                    self._plan._prefixes[i],
                    self._plan._totals[i],
                    Int32(len(self._plan._prefixes[i])),
                    grid_dim=len(self._plan._totals[i]),
                    block_dim=SCAN_BLOCK,
                    dependencies=[node],
                )
            for i in range(len(self._plan._prefixes) - 2, -1, -1):
                node = builder.add_function(
                    add,
                    self._plan._prefixes[i],
                    self._plan._prefixes[i + 1],
                    Int32(len(self._plan._prefixes[i])),
                    grid_dim=len(self._plan._totals[i]),
                    block_dim=SCAN_BLOCK,
                    dependencies=[node],
                )
            node = builder.add_function(
                compact,
                self._mask,
                self._plan._prefixes[0],
                self._plan._indices,
                Int32(self._plan._rows),
                grid_dim=_grid(self._plan._rows),
                block_dim=_BLOCK,
                dependencies=[node],
            )
            _ = builder.add_function(
                gather,
                self._source,
                self._destination,
                self._plan._indices,
                self._plan._totals[len(self._plan._totals) - 1],
                Int64(self._width),
                Int64(self._extent),
                grid_dim=_grid(self._extent),
                block_dim=_BLOCK,
                dependencies=[node],
            )

        self._graph = DeviceGraph.create(self._ctx, build)

    def backend(self) -> String:
        """Report captured or ordered execution."""
        return "device_graph" if self._graph else "ordered"

    def replay(mut self) raises:
        """Consume the current device mask and source in queue order."""
        if self._graph:
            self._plan._prepared = False
            self._graph.value().replay()
            self._plan._prepared = True
        else:
            self._plan.select(self._mask)
            self._plan.gather_into(self._source, self._destination, self._width)

    def count_into(self, destination: DeviceBuffer[.int32]) raises:
        """Copy the last queued replay's selected count to device storage."""
        self._plan.count_into(destination)
