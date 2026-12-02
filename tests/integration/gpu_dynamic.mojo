# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from max.gpu import global_idx
from std.memory import Pointer
from std.collections import ImmSpan, List, Span
from std.testing import assert_equal
from axisweave.dynamic import DeviceIndexPlan, DeviceSegmentPlan
from axisweave import plan
from axisweave.gpu import DeviceTransform


@inline(.always)
def _epilogue(value: Float32) -> Float32:
    return max(Float32(0), value * 2 - 5)


def _indices(output: Pointer[Int32, MutAnyOrigin], invalid: Int32):
    var i = global_idx.x
    if i < 4:
        output[unsafe_offset=i] = Int32(
            2 if i == 0 or i == 3 else i - 1
        ) if invalid == 0 else Int32(-1 if i == 2 else 0)


def _offsets(output: Pointer[Int32, MutAnyOrigin], invalid: Int32):
    var i = global_idx.x
    if i < 4:
        output[unsafe_offset=i] = Int32(
            0 if i == 0 else (1 if i == 1 or i == 2 else 3)
        ) if invalid == 0 else Int32(9)


def main() raises:
    var ctx = DeviceContext()
    var input = ctx.enqueue_create_buffer[.float32](6)
    var values: List[Float32] = [1, 2, 3, 4, 5, 6]
    ctx.enqueue_copy(dst_buf=input, src=ImmSpan(values))
    ctx.synchronize()
    var indices = ctx.enqueue_create_buffer[.int32](4)
    var gathered = ctx.enqueue_create_buffer[.float32](8)
    var scattered = ctx.enqueue_create_buffer[.float32](6)
    var updates = ctx.enqueue_create_buffer[.float32](8)
    var update_values: List[Float32] = [10, 11, 20, 21, 30, 31, 40, 41]
    ctx.enqueue_copy(dst_buf=updates, src=ImmSpan(update_values))
    ctx.synchronize()
    var status = ctx.enqueue_create_buffer[.int32](1)
    var index_plan = DeviceIndexPlan(ctx, 3, 4)
    for invalid in [0, 1, 0]:
        ctx.enqueue_function[_indices](
            indices, Int32(invalid), grid_dim=1, block_dim=4
        )
        index_plan.prepare(indices)
        indices.enqueue_fill(-10)
        gathered.enqueue_fill(-99)
        scattered.enqueue_fill(-99)
        index_plan.gather_into(input, gathered, 2)
        index_plan.scatter_into(updates, scattered, 2)
        index_plan.status_into(status)
        with status.map_to_host() as host:
            assert_equal(host[0], Int32(invalid))
        var g: List[Float32] = [5, 6, 1, 2, 3, 4, 5, 6]
        var s: List[Float32] = [20, 21, 30, 31, 40, 41]
        with gathered.map_to_host() as host:
            for i in range(8):
                assert_equal(host[i], g[i] if invalid == 0 else Float32(-99))
        with scattered.map_to_host() as host:
            for i in range(6):
                assert_equal(host[i], s[i] if invalid == 0 else Float32(-99))
    var offsets = ctx.enqueue_create_buffer[.int32](4)
    var totals = ctx.enqueue_create_buffer[.float32](6)
    var means = ctx.enqueue_create_buffer[.float32](6)
    var segment_plan = DeviceSegmentPlan(ctx, 3, 3)
    for invalid in [0, 1, 0]:
        ctx.enqueue_function[_offsets](
            offsets, Int32(invalid), grid_dim=1, block_dim=4
        )
        segment_plan.prepare(offsets)
        offsets.enqueue_fill(-1)
        totals.enqueue_fill(-99)
        means.enqueue_fill(-99)
        segment_plan.sum_into(input, totals, 2)
        segment_plan.mean_into(input, means, 2)
        segment_plan.status_into(status)
        with status.map_to_host() as host:
            assert_equal(host[0], Int32(invalid))
        var expected: List[Float32] = [1, 2, 0, 0, 8, 10]
        var expected_mean: List[Float32] = [1, 2, 0, 0, 4, 5]
        with totals.map_to_host() as host:
            for i in range(6):
                assert_equal(
                    host[i], expected[i] if invalid == 0 else Float32(-99)
                )
        with means.map_to_host() as host:
            for i in range(6):
                assert_equal(
                    host[i], expected_mean[i] if invalid == 0 else Float32(-99)
                )
    var shape: List[Int] = [3, 2]
    var reduction = DeviceTransform(
        ctx, plan("rows cols -> rows", Span(shape), .reduce)
    )
    var reduced = ctx.enqueue_create_buffer[.float32](3)
    reduction.execute_fused_into[_epilogue](input, reduced)
    with reduced.map_to_host() as host:
        assert_equal(host[0], 1)
        assert_equal(host[1], 9)
        assert_equal(host[2], 17)
    print(
        "PASS device-generated indices, duplicate scatter, device offsets and"
        " fail-before-write status"
    )
