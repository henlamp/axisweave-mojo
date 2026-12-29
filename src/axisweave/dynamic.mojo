# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Device-produced index and segment plans with fail-before-write validation."""
from max.gpu.host import DeviceBuffer, DeviceContext
from .gpu import (
    _require_gpu,
    _require_context,
    _require_indexed_io,
    _grid,
    _BLOCK,
)
from .indexed import _row_extent
from ._dynamic_indices import (
    _validate_indices,
    _execute_indices,
    _validate_segments,
    _dynamic_segments,
)


struct _Validation(Movable):
    var ctx: DeviceContext[]
    var status: DeviceBuffer[.int32]
    var prepared: Bool

    def __init__(out self, ctx: DeviceContext[]) raises:
        self.ctx = ctx
        self.status = ctx.enqueue_create_buffer[.int32](1)
        self.prepared = False

    def reset(mut self):
        self.prepared = False

    def require_prepared(self) raises:
        if not self.prepared:
            raise Error("Prepare device metadata first")

    def status_into(self, output: DeviceBuffer[.int32]) raises:
        self.require_prepared()
        _require_context(self.ctx, output)
        if len(output) != 1:
            raise Error("Status requires one Int32")
        self.ctx.enqueue_copy(dst_buf=output, src_buf=self.status)


struct DeviceIndexPlan(Movable):
    """Arbitrary device indices; duplicate scatter targets use the last row.

    Preparation and validation are queued on one context. Invalid indices set
    device status 1 and prevent all destination writes; status 0 is valid.
    """

    var _check: _Validation
    var _rows: Int
    var _count: Int
    var _indices: DeviceBuffer[.int32]
    var _last: DeviceBuffer[.int32]

    def __init__(out self, ctx: DeviceContext[], rows: Int, count: Int) raises:
        """Allocate fixed row/index capacities and reusable mapping buffers."""
        _require_gpu[.float32](ctx)
        if min(rows, count) < 0 or max(rows, count) > 2147483647:
            raise Error("Index dimensions must fit Int32")
        self._check = _Validation(ctx)
        self._rows = rows
        self._count = count
        self._indices = ctx.enqueue_create_buffer[.int32](count)
        self._last = ctx.enqueue_create_buffer[.int32](rows)

    def prepare(mut self, indices: DeviceBuffer[.int32]) raises:
        """Snapshot and validate a device-generated index list without host readback.
        """
        var ctx = self._check.ctx
        _require_context(ctx, indices)
        if len(indices) != self._count:
            raise Error("Device index count mismatch")
        self._check.reset()
        self._check.status.enqueue_fill(0)
        if self._rows:
            self._last.enqueue_fill(-1)
        if self._count:
            ctx.enqueue_copy(dst_buf=self._indices, src_buf=indices)
            ctx.enqueue_function[_validate_indices](
                self._indices,
                self._last,
                self._check.status,
                Int32(self._rows),
                Int32(self._count),
                grid_dim=_grid(self._count),
                block_dim=_BLOCK,
            )
        self._check.prepared = True

    def status_into(self, output: DeviceBuffer[.int32]) raises:
        """Copy the validation result (0 valid, 1 invalid) to a device buffer.
        """
        self._check.status_into(output)

    def _execute[
        dtype: DType, //, scatter: Bool
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        self._check.require_prepared()
        var ctx = self._check.ctx
        _require_gpu[dtype](ctx)
        var rows = _row_extent(self._rows, width)
        var selected = _row_extent(self._count, width)
        var src_count = selected if scatter else rows
        var dst_count = rows if scatter else selected
        _require_indexed_io(ctx, source, output, src_count, dst_count)
        if dst_count:
            var mapping = self._last if scatter else self._indices
            ctx.enqueue_function[_execute_indices[dtype, scatter]](
                source,
                output,
                mapping,
                self._check.status,
                Int64(width),
                Int64(dst_count),
                grid_dim=_grid(dst_count),
                block_dim=_BLOCK,
            )

    def gather_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Gather device-selected rows in index order if metadata is valid."""
        self._execute[False](source, output, width)

    def scatter_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Scatter with deterministic last-wins semantics; other rows are unchanged.
        """
        self._execute[True](source, output, width)


struct DeviceSegmentPlan(Movable):
    """Device-produced ragged offsets spanning a fixed row capacity."""

    var _check: _Validation
    var _rows: Int
    var _segments: Int
    var _offsets: DeviceBuffer[.int32]

    def __init__(
        out self, ctx: DeviceContext[], rows: Int, segments: Int
    ) raises:
        """Allocate offset capacity once; offsets include zero and final row count.
        """
        _require_gpu[.float32](ctx)
        if min(rows, segments) < 0 or max(rows, segments) > 2147483647:
            raise Error("Segment dimensions must fit Int32")
        self._check = _Validation(ctx)
        self._rows = rows
        self._segments = segments
        self._offsets = ctx.enqueue_create_buffer[.int32](segments + 1)

    def prepare(mut self, offsets: DeviceBuffer[.int32]) raises:
        """Snapshot and validate device offsets, including monotonicity and coverage.
        """
        var ctx = self._check.ctx
        _require_context(ctx, offsets)
        if len(offsets) != len(self._offsets):
            raise Error("Device offset extent mismatch")
        self._check.reset()
        self._check.status.enqueue_fill(0)
        ctx.enqueue_copy(dst_buf=self._offsets, src_buf=offsets)
        ctx.enqueue_function[_validate_segments](
            self._offsets,
            self._check.status,
            Int32(self._rows),
            Int32(self._segments),
            grid_dim=_grid(self._segments + 1),
            block_dim=_BLOCK,
        )
        self._check.prepared = True

    def status_into(self, output: DeviceBuffer[.int32]) raises:
        """Copy device validation status; invalid metadata prevents all writes.
        """
        self._check.status_into(output)

    def _execute[
        dtype: DType, //, mean: Bool
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        self._check.require_prepared()
        var ctx = self._check.ctx
        _require_gpu[dtype](ctx)
        var extent = _row_extent(self._segments, width)
        _require_indexed_io(
            ctx, source, output, _row_extent(self._rows, width), extent
        )
        if extent:
            ctx.enqueue_function[_dynamic_segments[dtype, mean]](
                source,
                output,
                self._offsets,
                self._check.status,
                Int64(width),
                Int64(extent),
                grid_dim=_grid(extent),
                block_dim=_BLOCK,
            )

    def sum_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Sum device-generated segments; empty segments are zero."""
        self._execute[False](source, output, width)

    def mean_into[
        dtype: DType, //
    ](
        self,
        source: DeviceBuffer[dtype],
        output: DeviceBuffer[dtype],
        width: Int,
    ) raises:
        """Mean over segments; empty segments are explicitly zero."""
        self._execute[True](source, output, width)
