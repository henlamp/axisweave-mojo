# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import ImmSpan, Span, List
from std.testing import assert_equal, assert_true
from axisweave import gather_rows, scatter_rows_into
from axisweave.gpu import DeviceRows


def main() raises:
    var ctx = DeviceContext()
    var values: List[Float32] = [1, 2, 3, 4, 5, 6, 7, 8]
    var indices: List[Int] = [2, 0, 2]
    var source = ctx.enqueue_create_buffer[.float32](len(values))
    ctx.enqueue_copy(dst_buf=source, src=ImmSpan(values))
    ctx.synchronize()
    var plan = DeviceRows(ctx, 4, 2, ImmSpan(indices))
    var gathered = plan.gather(source)
    var expected = gather_rows(ImmSpan(values), ImmSpan(indices), 2)
    with gathered.map_to_host() as host:
        for i in range(len(expected)):
            assert_equal(host[i], expected[i])
    var updates: List[Float32] = [10, 11, 20, 21, 30, 31]
    var device_updates = ctx.enqueue_create_buffer[.float32](len(updates))
    ctx.enqueue_copy(dst_buf=device_updates, src=ImmSpan(updates))
    ctx.synchronize()
    plan.scatter_into(device_updates, source)
    scatter_rows_into(ImmSpan(updates), ImmSpan(indices), 2, Span(values))
    with source.map_to_host() as host:
        for i in range(len(values)):
            assert_equal(host[i], values[i])
    var empty_indices = List[Int]()
    var empty = DeviceRows(ctx, 4, 2, ImmSpan(empty_indices))
    var no_rows = empty.gather(source)
    assert_equal(len(no_rows), 0)
    empty.scatter_into(no_rows, source)
    indices[0] = 4
    var rejected = False
    try:
        _ = DeviceRows(ctx, 4, 2, ImmSpan(indices))
    except:
        rejected = True
    assert_true(rejected)
    print("PASS device row gather/scatter")
