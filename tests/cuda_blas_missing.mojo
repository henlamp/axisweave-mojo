# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.testing import assert_true
from axisweave.max_ops import max_matmul_into


def main() raises:
    with DeviceContext() as ctx:
        assert_true(ctx.api() == "cuda")
        var a = ctx.enqueue_create_buffer[.float32](4)
        var b = ctx.enqueue_create_buffer[.float32](4)
        var c = ctx.enqueue_create_buffer[.float32](4)
        var rejected = False
        try:
            max_matmul_into[2, 2, 2](ctx, a, b, c)
        except e:
            rejected = "CUDA BLAS" in String(e)
        assert_true(rejected)
        print("PASS CUDA matmul rejects missing BLAS without aborting")
