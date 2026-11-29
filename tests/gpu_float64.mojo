# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import Span, List
from std.testing import assert_equal, assert_true
from axisweave import plan, einsum_plan, Reduction
from axisweave.gpu import DeviceTransform64, DeviceEinsum64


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
