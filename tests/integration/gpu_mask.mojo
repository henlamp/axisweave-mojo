# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from max.gpu import global_idx
from std.collections import ImmSpan, List
from std.memory import Pointer
from std.testing import assert_equal, assert_true
from axisweave.gpu import DeviceMaskPlan


def _make_mask(mask: Pointer[UInt8, MutAnyOrigin], rows: Int32, mode: Int32):
    var i = global_idx.x
    if i < Int(rows):
        mask[unsafe_offset=i] = UInt8(
            3 if mode == 2
            or (mode == 0 and (i % 11 == 0 or i % 13 == 1)) else 0
        )


def check(ctx: DeviceContext[], rows: Int) raises:
    var plan = DeviceMaskPlan(ctx, rows)
    var mask = ctx.enqueue_create_buffer[.uint8](rows)
    var indices = ctx.enqueue_create_buffer[.int32](rows)
    var count = ctx.enqueue_create_buffer[.int32](1)
    var source = ctx.enqueue_create_buffer[.float32](rows * 3)
    var gathered = ctx.enqueue_create_buffer[.float32](rows * 3)
    var scattered = ctx.enqueue_create_buffer[.float32](rows * 3)
    var fused = ctx.enqueue_create_buffer[.float32](rows * 3)
    var scale = ctx.enqueue_create_buffer[.float32](3)
    var bias = ctx.enqueue_create_buffer[.float32](3)
    var scales: List[Float32] = [2, 3, 4]
    var biases: List[Float32] = [1, -1, 0]
    ctx.enqueue_copy(dst_buf=scale, src=ImmSpan(scales))
    ctx.enqueue_copy(dst_buf=bias, src=ImmSpan(biases))
    ctx.synchronize()
    var values = List[Float32](length=rows * 3, fill=0)
    for i in range(len(values)):
        values[i] = Float32(i + 1)
    if rows:
        ctx.enqueue_copy(dst_buf=source, src=ImmSpan(values))
        ctx.synchronize()
    for mode in range(3):
        var flags = List[UInt8](length=rows, fill=0)
        var expected = List[Int]()
        for i in range(rows):
            if mode == 2 or (mode == 0 and (i % 11 == 0 or i % 13 == 1)):
                flags[i] = 3
                expected.append(i)
        if rows:
            ctx.enqueue_function[_make_mask](
                mask,
                Int32(rows),
                Int32(mode),
                grid_dim=(rows + 127) // 128,
                block_dim=128,
            )
        plan.select(mask)
        plan.count_into(count)
        plan.indices_into(indices)
        plan.gather_into(source, gathered, 3)
        plan.gather_affine_into(source, fused, scale, bias, 3)
        if rows:
            scattered.enqueue_fill(-1)
        plan.scatter_into(gathered, scattered, 3)
        with count.map_to_host() as host:
            assert_equal(Int(host[0]), len(expected))
        if rows:
            with indices.map_to_host() as host:
                for i in range(rows):
                    assert_equal(
                        Int(host[i]), expected[i] if i < len(expected) else -1
                    )
            with gathered.map_to_host() as host:
                for i in range(rows * 3):
                    assert_equal(
                        host[i],
                        values[expected[i // 3] * 3 + i % 3] if i // 3
                        < len(expected) else Float32(0),
                    )
            with scattered.map_to_host() as host:
                for i in range(rows * 3):
                    assert_equal(
                        host[i], values[i] if flags[i // 3] else Float32(-1)
                    )
            with fused.map_to_host() as host:
                for i in range(rows * 3):
                    assert_equal(
                        host[i],
                        values[expected[i // 3] * 3 + i % 3] * scales[i % 3]
                        + biases[i % 3] if i // 3
                        < len(expected) else Float32(0),
                    )
        var rejected = False
        if rows:
            try:
                plan.gather_into(source, source, 3)
            except:
                rejected = True
            assert_true(rejected)


def main() raises:
    var ctx = DeviceContext()
    for rows in [0, 1, 127, 128, 129, 16385]:
        check(ctx, rows)
    print(
        "PASS hierarchical device mask compaction, gather/scatter and repeated"
        " selection"
    )
