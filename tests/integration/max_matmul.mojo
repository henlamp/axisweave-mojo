# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import ImmSpan, List, Span
from std.testing import assert_equal, assert_true
from axisweave.max_ops import max_matmul_into


def check[m: Int, n: Int, k: Int](ctx: DeviceContext) raises:
    var a = List[Float32](length=m * k, fill=0)
    var b = List[Float32](length=k * n, fill=0)
    var c = List[Float32](length=m * n, fill=-1)
    for i in range(len(a)):
        a[i] = Float32(i % 17 - 8) / 8
    for i in range(len(b)):
        b[i] = Float32(i % 13 - 6) / 4
    var expected = List[Float32](length=m * n, fill=0)
    for row in range(m):
        for col in range(n):
            for inner in range(k):
                expected[row * n + col] += (
                    a[row * k + inner] * b[inner * n + col]
                )
    max_matmul_into[m, n, k](ImmSpan(a), ImmSpan(b), Span(c))
    assert_equal(c, expected)
    var da = ctx.enqueue_create_buffer[.float32](len(a))
    var db = ctx.enqueue_create_buffer[.float32](len(b))
    var dc = ctx.enqueue_create_buffer[.float32](len(c))
    ctx.enqueue_copy(dst_buf=da, src=ImmSpan(a))
    ctx.enqueue_copy(dst_buf=db, src=ImmSpan(b))
    ctx.synchronize()
    max_matmul_into[m, n, k](ctx, da, db, dc)
    with dc.map_to_host() as host:
        for i in range(len(c)):
            assert_equal(host[i], expected[i])
    var rejected = False
    var wrong = ctx.enqueue_create_buffer[.float32](len(c) + 1)
    try:
        max_matmul_into[m, n, k](ctx, da, db, wrong)
    except:
        rejected = True
    assert_true(rejected)


def main() raises:
    var ctx = DeviceContext()
    check[17, 13, 9](ctx)
    check[32, 32, 32](ctx)
    print("PASS native MAX TileTensor matmul CPU and GPU")
