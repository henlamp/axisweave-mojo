# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Opt-in warmed comparison; no transfer or compilation time in the samples."""
from max.gpu.host import DeviceContext
from std.collections import List, Span
from std.time import perf_counter
from std.testing import assert_equal
from axisweave import einsum_plan
from axisweave.gpu import DeviceEinsum
from axisweave.max_ops import MaxDeviceEinsum


def main() raises:
    comptime N = 256
    comptime RUNS = 30
    var ctx = DeviceContext()
    var a = ctx.enqueue_create_buffer[.float32](N * N)
    var b = ctx.enqueue_create_buffer[.float32](N * N)
    var c = ctx.enqueue_create_buffer[.float32](N * N)
    var d = ctx.enqueue_create_buffer[.float32](N * N)
    a.enqueue_fill(0.25)
    b.enqueue_fill(0.5)
    var shapes: List[List[Int]] = [[N, N], [N, N]]
    var recipe = einsum_plan(Span(shapes), "i k, k j -> i j")
    var plan = DeviceEinsum(ctx, recipe)
    var optimized_plan = MaxDeviceEinsum(ctx, recipe)
    assert_equal(optimized_plan.backend(), "max_matmul")
    for _ in range(5):
        plan.execute_into(a, b, c)
        optimized_plan.execute_into(a, b, d)
    ctx.synchronize()
    with c.map_to_host() as got:
        for i in range(N * N):
            assert_equal(got[i], Float32(32))
    with d.map_to_host() as got:
        for i in range(N * N):
            assert_equal(got[i], Float32(32))
    print("backend", ctx.api(), "matrix", N, "iterations", RUNS)
    for _ in range(3):
        var start = perf_counter()
        for _ in range(RUNS):
            plan.execute_into(a, b, c)
        ctx.synchronize()
        var generic = perf_counter() - start
        start = perf_counter()
        for _ in range(RUNS):
            optimized_plan.execute_into(a, b, d)
        ctx.synchronize()
        var optimized = perf_counter() - start
        print(
            "generic_ms",
            generic * 1000 / RUNS,
            "max_ms",
            optimized * 1000 / RUNS,
        )
