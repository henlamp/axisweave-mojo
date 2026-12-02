# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.testing import assert_equal, assert_true
from axisweave.gpu import DeviceMaskReplay


def main() raises:
    var ctx = DeviceContext()
    var rows = 16385
    var mask = ctx.enqueue_create_buffer[.uint8](rows)
    var src = ctx.enqueue_create_buffer[.float32](rows * 2)
    var dst = ctx.enqueue_create_buffer[.float32](rows * 2)
    var count = ctx.enqueue_create_buffer[.int32](1)
    src.enqueue_fill(2)
    var replay = DeviceMaskReplay(
        ctx, mask, src, dst, 2, capture=ctx.api() == "cuda"
    )
    assert_equal(
        replay.backend(), "device_graph" if ctx.api() == "cuda" else "ordered"
    )
    for selected in [True, False, True]:
        mask.enqueue_fill(UInt8(selected))
        replay.replay()
        replay.count_into(count)
        with count.map_to_host() as host:
            assert_equal(host[0], Int32(rows if selected else 0))
        with dst.map_to_host() as host:
            assert_equal(host[0], Float32(2 if selected else 0))
            assert_equal(host[rows * 2 - 1], Float32(2 if selected else 0))
    if ctx.api() != "cuda":
        var rejected = False
        try:
            _ = DeviceMaskReplay(ctx, mask, src, dst, 2, capture=True)
        except:
            rejected = True
        assert_true(rejected)
    print("PASS mask replay", replay.backend())
