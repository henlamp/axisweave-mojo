# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import ImmSpan, Span, List
from std.testing import assert_equal, assert_true
from axisweave import plan, einsum_plan, Reduction
from axisweave.dynamic import DeviceIndexPlan, DeviceSegmentPlan
from axisweave.gpu import (
    DeviceTransform64,
    DeviceEinsum64,
    DeviceRows64,
    DeviceSegments64,
    DeviceMaskPlan,
)


def main() raises:
    var ctx = DeviceContext(api="cuda")
    var shape: List[Int] = [2, 2]
    var values: List[Float64] = [1, 1.0e-12, 2, 3]
    var source = ctx.enqueue_create_buffer[.float64](4)
    ctx.enqueue_copy(dst_buf=source, src=Span(values).as_imm())
    ctx.synchronize()
    var transpose = DeviceTransform64(ctx, plan("a b -> b a", Span(shape)))
    var transposed = transpose.execute(source)
    with transposed.map_to_host() as host:
        assert_equal(host[2], values[1])
    var sum_plan = DeviceTransform64(
        ctx, plan("a b -> a", Span(shape), .reduce), .sum
    )
    var sums = sum_plan.execute(source)
    with sums.map_to_host() as host:
        assert_true(abs(host[0] - (1.0 + 1.0e-12)) < 1.0e-15)
        assert_equal(host[1], 5)
    var shapes: List[List[Int]] = [shape.copy(), shape.copy()]
    var contraction = DeviceEinsum64(
        ctx, einsum_plan(Span(shapes), "a b, b c -> a c")
    )
    var product = contraction.execute(source, source)
    with product.map_to_host() as host:
        assert_true(abs(host[0] - (1.0 + 2.0e-12)) < 1.0e-15)
        assert_equal(host[3], 9.0 + 2.0e-12)
    var indices: List[Int] = [1, 0, 1]
    var rows = DeviceRows64(ctx, 2, 2, ImmSpan(indices))
    var gathered = rows.gather(source)
    with gathered.map_to_host() as host:
        assert_equal(host[0], 2)
        assert_equal(host[3], values[1])
    var updates: List[Float64] = [9, 10, 1, 1.0e-12, 11, 12.000000000001]
    var device_updates = ctx.enqueue_create_buffer[.float64](len(updates))
    ctx.enqueue_copy(dst_buf=device_updates, src=ImmSpan(updates))
    ctx.synchronize()
    rows.scatter_into(device_updates, source)
    with source.map_to_host() as host:
        assert_equal(host[1], values[1])
        assert_equal(host[2], 11)
        assert_equal(host[3], updates[5])
    var mask: List[Bool] = [False, True]
    var masked = DeviceRows64(ctx, 2, ImmSpan(mask)).gather(source)
    with masked.map_to_host() as host:
        assert_equal(host[1], updates[5])
    var offsets: List[Int] = [0, 0, 2]
    var segments = DeviceSegments64(ctx, 2, 2, ImmSpan(offsets))
    var totals = segments.execute(source)
    with totals.map_to_host() as host:
        assert_equal(host[0], 0)
        assert_equal(host[2], 12)
        assert_true(abs(host[3] - (12.0 + 2.0e-12)) < 1.0e-14)
    var flags: List[UInt8] = [0, 1]
    var device_mask = ctx.enqueue_create_buffer[.uint8](2)
    ctx.enqueue_copy(dst_buf=device_mask, src=ImmSpan(flags))
    ctx.synchronize()
    var selection = DeviceMaskPlan(ctx, 2)
    selection.select(device_mask)
    var selected = ctx.enqueue_create_buffer[.float64](4)
    selection.gather_into(source, selected, 2)
    with selected.map_to_host() as host:
        assert_equal(host[0], 11)
        assert_equal(host[1], updates[5])
        assert_equal(host[2], 0)
    var restored = ctx.enqueue_create_buffer[.float64](4)
    restored.enqueue_fill(-1)
    selection.scatter_into(selected, restored, 2)
    with restored.map_to_host() as host:
        assert_equal(host[0], -1)
        assert_equal(host[3], updates[5])
    var dynamic_indices = ctx.enqueue_create_buffer[.int32](1)
    dynamic_indices.enqueue_fill(1)
    var indexed = DeviceIndexPlan(ctx, 2, 1)
    indexed.prepare(dynamic_indices)
    var dynamic_output = ctx.enqueue_create_buffer[.float64](2)
    indexed.gather_into(source, dynamic_output, 2)
    with dynamic_output.map_to_host() as host:
        assert_equal(host[1], updates[5])
    var boundaries: List[Int32] = [0, 2]
    var dynamic_offsets = ctx.enqueue_create_buffer[.int32](2)
    ctx.enqueue_copy(dst_buf=dynamic_offsets, src=ImmSpan(boundaries))
    ctx.synchronize()
    var segments_plan = DeviceSegmentPlan(ctx, 2, 1)
    segments_plan.prepare(dynamic_offsets)
    segments_plan.sum_into(source, dynamic_output, 2)
    with dynamic_output.map_to_host() as host:
        assert_true(abs(host[1] - (12 + 2e-12)) < 1e-14)
