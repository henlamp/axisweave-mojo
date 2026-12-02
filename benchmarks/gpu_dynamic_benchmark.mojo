# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.memory import Pointer
from std.testing import assert_equal
from std.time import perf_counter
from axisweave.dynamic import DeviceIndexPlan, DeviceSegmentPlan


def indices(output: Pointer[Int32, MutAnyOrigin], count: Int32, rows: Int32):
    var i = global_idx.x
    if i < Int(count):
        output[unsafe_offset=i] = Int32(i % Int(rows))


def offsets(output: Pointer[Int32, MutAnyOrigin], count: Int32):
    var i = global_idx.x
    if i < Int(count):
        output[unsafe_offset=i] = Int32(i * 4)


def main() raises:
    comptime rows = 65536
    comptime count = 131072
    comptime segments = rows // 4
    comptime width = 8
    comptime runs = 30
    var ctx = DeviceContext()
    var input = ctx.enqueue_create_buffer[.float32](rows * width)
    var ids = ctx.enqueue_create_buffer[.int32](count)
    var ranges = ctx.enqueue_create_buffer[.int32](segments + 1)
    var gathered = ctx.enqueue_create_buffer[.float32](count * width)
    var scattered = ctx.enqueue_create_buffer[.float32](rows * width)
    var reduced = ctx.enqueue_create_buffer[.float32](segments * width)
    input.enqueue_fill(2)
    ctx.enqueue_function[indices](
        ids, Int32(count), Int32(rows), grid_dim=count // 128, block_dim=128
    )
    ctx.enqueue_function[offsets](
        ranges,
        Int32(segments + 1),
        grid_dim=(segments + 128) // 128,
        block_dim=128,
    )
    var ip = DeviceIndexPlan(ctx, rows, count)
    var sp = DeviceSegmentPlan(ctx, rows, segments)
    for _ in range(5):
        ip.prepare(ids)
        ip.gather_into(input, gathered, width)
        ip.scatter_into(gathered, scattered, width)
        sp.prepare(ranges)
        sp.sum_into(input, reduced, width)
    ctx.synchronize()
    with scattered.map_to_host() as host:
        for i in range(rows * width):
            assert_equal(host[i], 2)
    with reduced.map_to_host() as host:
        for i in range(segments * width):
            assert_equal(host[i], 8)
    var start = perf_counter()
    for _ in range(runs):
        ip.prepare(ids)
        ip.gather_into(input, gathered, width)
        ip.scatter_into(gathered, scattered, width)
    ctx.synchronize()
    var index_ms = (perf_counter() - start) * 1000 / runs
    start = perf_counter()
    for _ in range(runs):
        sp.prepare(ranges)
        sp.sum_into(input, reduced, width)
    ctx.synchronize()
    print(
        "rows",
        rows,
        "indices",
        count,
        "width",
        width,
        "index_prepare_gather_scatter_ms",
        index_ms,
        "segment_prepare_sum_ms",
        (perf_counter() - start) * 1000 / runs,
    )
