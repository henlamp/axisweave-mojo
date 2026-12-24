# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Run caller-owned index kernels on the device against plain host loops."""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.collections import ImmSpan, List
from std.testing import assert_true
from index_kernels import batched_kernel, matmul_kernel, pooling_kernel

comptime BLOCK = 128


def groups(count: Int) -> Int:
    return (count + BLOCK - 1) // BLOCK


def upload(
    ctx: DeviceContext, count: Int, scale: Int
) raises -> Tuple[List[Float32], DeviceBuffer[.float32]]:
    """Small integers keep every sum exact in Float32."""
    var values = List[Float32](length=count, fill=0)
    for i in range(count):
        values[i] = Float32((i * scale) % 251 - 125)
    var buffer = ctx.enqueue_create_buffer[.float32](count)
    ctx.enqueue_copy(dst_buf=buffer, src=ImmSpan(values))
    ctx.synchronize()
    return values^, buffer^


def check(
    output: DeviceBuffer[.float32],
    wanted: List[Float32],
    tolerance: Float32 = 0,
) raises:
    with output.map_to_host() as host:
        for i in range(len(wanted)):
            assert_true(abs(host[i] - wanted[i]) <= tolerance)


def check_images[Side: Int, Patch: Int](ctx: DeviceContext, batch: Int) raises:
    comptime grid = Side // Patch
    comptime image = Side * Side * 3
    var data = upload(ctx, batch * image, 7)
    ref values = data[0]
    var patches = List[Float32]()
    for b in range(batch):
        for gy in range(grid):
            for gx in range(grid):
                for y in range(Patch):
                    for x in range(Patch):
                        for c in range(3):
                            var line = (gy * Patch + y) * Side
                            var pixel = line + gx * Patch + x
                            patches.append(values[b * image + pixel * 3 + c])
    var output = ctx.enqueue_create_buffer[.float32](batch * image)
    ctx.enqueue_function[batched_kernel[Side, Patch]](
        data[1],
        output,
        Int64(batch),
        grid_dim=groups(batch * image),
        block_dim=BLOCK,
    )
    check(output, patches)

    comptime area = Patch * Patch
    var means = List[Float32]()
    for patch in range(grid * grid):
        for c in range(3):
            var total = Float32(0)
            for i in range(area):
                total += patches[(patch * area + i) * 3 + c]
            means.append(total / Float32(area))
    var pooled = ctx.enqueue_create_buffer[.float32](len(means))
    ctx.enqueue_function[pooling_kernel[Side, Patch]](
        data[1], pooled, grid_dim=groups(len(means)), block_dim=BLOCK
    )
    # Device division may round differently.
    check(pooled, means, 1e-4)


def check_matmul[
    Rows: Int, Inner: Int, Columns: Int
](ctx: DeviceContext) raises:
    var left = upload(ctx, Rows * Inner, 3)
    var right = upload(ctx, Inner * Columns, 5)
    var wanted = List[Float32]()
    for row in range(Rows):
        for column in range(Columns):
            var total = Float32(0)
            for k in range(Inner):
                total += (
                    left[0][row * Inner + k] * right[0][k * Columns + column]
                )
            wanted.append(total)
    var output = ctx.enqueue_create_buffer[.float32](len(wanted))
    ctx.enqueue_function[matmul_kernel[Rows, Inner, Columns]](
        left[1],
        right[1],
        output,
        grid_dim=groups(len(wanted)),
        block_dim=BLOCK,
    )
    check(output, wanted)


def main() raises:
    var ctx = DeviceContext()
    check_images[64, 16](ctx, 3)
    check_images[84, 14](ctx, 2)
    check_matmul[48, 32, 20](ctx)
    print("PASS static indices in caller-launched device kernels")
