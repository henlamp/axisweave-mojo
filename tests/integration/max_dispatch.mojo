# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import ImmSpan, List, Span
from std.testing import assert_equal
from axisweave import einsum_plan
from axisweave.max_ops import MaxDeviceEinsum, max_einsum_into


def check(
    ctx: DeviceContext[],
    pattern: String,
    shapes: List[List[Int]],
    count: Int,
    backend: String,
) raises:
    var a = List[Float32](length=6, fill=2)
    var b = List[Float32](length=6, fill=3)
    for i in range(6):
        a[i] = Float32(i + 1)
        b[i] = Float32(5 - i)
    var recipe = einsum_plan(Span(shapes), pattern)
    var operands: List[List[Float32]] = [a.copy(), b.copy()]
    var expected = recipe.execute(Span(operands))
    var result = List[Float32](length=count, fill=-1)
    max_einsum_into(recipe, ImmSpan(a), ImmSpan(b), Span(result))
    assert_equal(result, expected)
    var da = ctx.enqueue_create_buffer[.float32](6)
    var db = ctx.enqueue_create_buffer[.float32](6)
    var dc = ctx.enqueue_create_buffer[.float32](count)
    ctx.enqueue_copy(dst_buf=da, src=ImmSpan(a))
    ctx.enqueue_copy(dst_buf=db, src=ImmSpan(b))
    ctx.synchronize()
    var plan = MaxDeviceEinsum(ctx, recipe)
    assert_equal(plan.backend(), backend)
    plan.execute_into(da, db, dc)
    with dc.map_to_host() as host:
        for i in range(count):
            assert_equal(host[i], expected[i])


def main() raises:
    var ctx = DeviceContext()
    check(ctx, "m k, k n -> m n", [[2, 3], [3, 2]], 4, "max_matmul")
    check(ctx, "k m, k n -> m n", [[3, 2], [3, 2]], 4, "generic")
    check(ctx, "m k, m k -> m", [[2, 3], [2, 3]], 2, "generic")
    print("PASS plan-derived MAX dispatch and generic fallbacks")
