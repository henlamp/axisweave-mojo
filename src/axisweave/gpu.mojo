# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Explicit floating-point GPU execution. Requires the matching MAX Core SDK."""

from max.gpu.host import DeviceBuffer, DeviceContext
from std.collections import Dict, ImmSpan, List, Span
from std.sys.info import size_of
from .pattern import TransformRecipe, _validate_recipe, _product
from .contraction import EinsumRecipe
from .kinds import Reduction
from ._gpu_kernels import _transform, _contract, _gather_rows, _scatter_rows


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
        if ctx.api() != "cuda":
            raise Error("Float64 GPU execution requires CUDA")
    if ctx.api() != "metal" and ctx.api() != "cuda":
        raise Error("Axisweave GPU execution requires Metal or CUDA")


def _require_context[
    dtype: DType, //
](ctx: DeviceContext, buffer: DeviceBuffer[dtype]) raises:
    if buffer.context() != ctx:
        raise Error("Device buffer belongs to another context")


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

    var _ctx: DeviceContext
    var _recipe: TransformRecipe
    var _reduction: Reduction
    var _metadata: DeviceBuffer[.int64]
    var _narrow: Bool

    def __init__(
        out self,
        ctx: DeviceContext,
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
            self._launch[.sum, False](source, destination, count)
        elif self._reduction == .sum:
            self._launch[.sum, True](source, destination, count)
        elif self._reduction == .mean:
            self._launch[.mean, True](source, destination, count)
        elif self._reduction == .min:
            self._launch[.min, True](source, destination, count)
        elif self._reduction == .max:
            self._launch[.max, True](source, destination, count)
        else:
            self._launch[.prod, True](source, destination, count)

    def _launch[
        kind: Reduction, reducing: Bool
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
        count: Int,
    ) raises:
        if self._narrow:
            self._enqueue[kind, reducing, True](source, destination, count)
        else:
            self._enqueue[kind, reducing, False](source, destination, count)

    def _enqueue[
        kind: Reduction, reducing: Bool, narrow: Bool
    ](
        self,
        source: DeviceBuffer[Self.dtype],
        destination: DeviceBuffer[Self.dtype],
        count: Int,
    ) raises:
        self._ctx.enqueue_function[
            _transform[kind, reducing, narrow, Self.dtype]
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

    var _ctx: DeviceContext
    var _recipe: EinsumRecipe
    var _metadata: DeviceBuffer[.int64]
    var _narrow: Bool
    var _output_count: Int
    var _left_count: Int
    var _right_count: Int

    def __init__(out self, ctx: DeviceContext, recipe: EinsumRecipe) raises:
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

    var _ctx: DeviceContext
    var _source_count: Int
    var _selected_count: Int
    var _scatter_count: Int
    var _width: Int
    var _indices: DeviceBuffer[.int64]
    var _pairs: DeviceBuffer[.int64]

    def __init__(
        out self,
        ctx: DeviceContext,
        rows: Int,
        width: Int,
        indices: ImmSpan[Int, _],
    ) raises:
        """Validate host indices and upload compact metadata once."""
        _require_gpu[Self.dtype](ctx)
        if (
            rows < 0
            or width <= 0
            or max(rows, len(indices)) > 9223372036854775807 // width
        ):
            raise Error("Invalid device row dimensions")
        self._ctx = ctx
        self._source_count = rows * width
        self._selected_count = len(indices) * width
        self._width = width
        if self._selected_count:
            _ = _grid(self._selected_count)
        var order = List[Int64](capacity=len(indices))
        var last = Dict[Int, Int]()
        for i in range(len(indices)):
            var row = indices[i]
            if row < 0 or row >= rows:
                raise Error("Row index out of bounds")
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
        _require_context(self._ctx, source)
        _require_context(self._ctx, destination)
        if (
            len(source) != self._source_count
            or len(destination) != self._selected_count
        ):
            raise Error("Device row extent mismatch")
        _require_disjoint(source, destination)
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
        _require_context(self._ctx, source)
        _require_context(self._ctx, destination)
        if (
            len(source) != self._selected_count
            or len(destination) != self._source_count
        ):
            raise Error("Device row extent mismatch")
        _require_disjoint(source, destination)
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


comptime DeviceRows = TypedDeviceRows[.float32]
comptime DeviceRows64 = TypedDeviceRows[.float64]
