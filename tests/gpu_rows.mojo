# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu.host import DeviceContext
from std.collections import ImmSpan, Span, List
from std.testing import assert_equal, assert_true
from axisweave import gather_rows, scatter_rows_into, masked_rows, segment_sum
from axisweave.gpu import DeviceRows, DeviceSegments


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
    var mask: List[Bool] = [False, True, False, True]
    var masked = DeviceRows(ctx, 2, ImmSpan(mask)).gather(source)
    var masked_expected = masked_rows(ImmSpan(values), ImmSpan(mask), 2)
    with masked.map_to_host() as host:
        for i in range(len(masked_expected)):
            assert_equal(host[i], masked_expected[i])
    var offsets: List[Int] = [0, 1, 1, 4]
    var segments = DeviceSegments(ctx, 4, 2, ImmSpan(offsets))
    var sums = segments.execute(source)
    var expected_sums = segment_sum(ImmSpan(values), ImmSpan(offsets), 2)
    with sums.map_to_host() as host:
        for i in range(len(expected_sums)):
            assert_equal(host[i], expected_sums[i])
    var identity_offsets: List[Int] = [0, 1, 2, 3, 4]
    var identity = DeviceSegments(ctx, 4, 2, ImmSpan(identity_offsets))
    var alias_rejected = False
    try:
        identity.execute_into(source, source)
    except:
        alias_rejected = True
    assert_true(alias_rejected)
    var zero_source = ctx.enqueue_create_buffer[.float32](0)
    var empty_offsets: List[Int] = [0, 0]
    var empty_segment = DeviceSegments(ctx, 0, 2, ImmSpan(empty_offsets))
    var zero_sum = empty_segment.execute(zero_source)
    with zero_sum.map_to_host() as host:
        assert_equal(host[0], 0)
        assert_equal(host[1], 0)
    offsets[1] = 5
    var invalid_offsets = False
    try:
        _ = DeviceSegments(ctx, 4, 2, ImmSpan(offsets))
    except:
        invalid_offsets = True
    assert_true(invalid_offsets)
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
    print("PASS device row gather/scatter, masks and segment sums")
