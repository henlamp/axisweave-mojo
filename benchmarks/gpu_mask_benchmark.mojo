# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from std.memory import Pointer
from std.testing import assert_equal
from std.time import perf_counter
from axisweave.gpu import DeviceMaskPlan


def _half(mask: Pointer[UInt8, MutAnyOrigin], rows: Int32):
    var i = global_idx.x
    if i < Int(rows):
        mask[unsafe_offset=i] = UInt8(i % 2 == 0)


def _affine(
    source: Pointer[Float32, MutAnyOrigin],
    output: Pointer[Float32, MutAnyOrigin],
    count: Pointer[Int32, MutAnyOrigin],
    scale: Pointer[Float32, MutAnyOrigin],
    bias: Pointer[Float32, MutAnyOrigin],
    width: Int32,
    extent: Int32,
):
    var i = global_idx.x
    if i < Int(extent):
        var col = i % Int(width)
        output[unsafe_offset=i] = (
            source[unsafe_offset=i] * scale[unsafe_offset=col]
            + bias[unsafe_offset=col] if i // Int(width)
            < Int(count[unsafe_offset=0]) else 0
        )


def main() raises:
    comptime rows = 65536
    comptime width = 32
    comptime extent = rows * width
    comptime runs = 30
    var ctx = DeviceContext()
    var mask = ctx.enqueue_create_buffer[.uint8](rows)
    var source = ctx.enqueue_create_buffer[.float32](extent)
    var intermediate = ctx.enqueue_create_buffer[.float32](extent)
    var separate = ctx.enqueue_create_buffer[.float32](extent)
    var fused = ctx.enqueue_create_buffer[.float32](extent)
    var count = ctx.enqueue_create_buffer[.int32](1)
    var scale = ctx.enqueue_create_buffer[.float32](width)
    var bias = ctx.enqueue_create_buffer[.float32](width)
    source.enqueue_fill(2)
    scale.enqueue_fill(3)
    bias.enqueue_fill(1)
    ctx.enqueue_function[_half](
        mask, Int32(rows), grid_dim=rows // 128, block_dim=128
    )
    var plan = DeviceMaskPlan(ctx, rows)
    plan.select(mask)
    plan.count_into(count)
    for _ in range(5):
        plan.gather_into(source, intermediate, width)
        ctx.enqueue_function[_affine](
            intermediate,
            separate,
            count,
            scale,
            bias,
            Int32(width),
            Int32(extent),
            grid_dim=extent // 128,
            block_dim=128,
        )
        plan.gather_affine_into(source, fused, scale, bias, width)
    ctx.synchronize()
    with separate.map_to_host() as a:
        with fused.map_to_host() as b:
            for i in range(extent):
                assert_equal(a[i], b[i])
    for _ in range(3):
        var start = perf_counter()
        for _ in range(runs):
            plan.gather_into(source, intermediate, width)
            ctx.enqueue_function[_affine](
                intermediate,
                separate,
                count,
                scale,
                bias,
                Int32(width),
                Int32(extent),
                grid_dim=extent // 128,
                block_dim=128,
            )
        ctx.synchronize()
        var separate_ms = (perf_counter() - start) * 1000 / runs
        start = perf_counter()
        for _ in range(runs):
            plan.gather_affine_into(source, fused, scale, bias, width)
        ctx.synchronize()
        print(
            "rows",
            rows,
            "width",
            width,
            "separate_ms",
            separate_ms,
            "fused_ms",
            (perf_counter() - start) * 1000 / runs,
        )
