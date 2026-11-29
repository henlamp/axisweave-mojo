# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from std.collections import ImmSpan, List, Span
from std.testing import assert_equal, assert_true
from axisweave import gather_rows, scatter_rows_into, masked_rows, segment_sum


def main() raises:
    var values: List[Float64] = [1, 2, 3, 4, 5, 6]
    var indices: List[Int] = [2, 0, 2]
    var result = gather_rows(ImmSpan(values), ImmSpan(indices), 2)
    var expected: List[Float64] = [5, 6, 1, 2, 5, 6]
    assert_equal(result, expected)
    var dest = List[Float64](length=6, fill=-1)
    scatter_rows_into(ImmSpan(values), ImmSpan(indices), 2, Span(dest))
    var expected_dest: List[Float64] = [3, 4, -1, -1, 5, 6]
    assert_equal(dest, expected_dest)
    var mask: List[Bool] = [True, False, True]
    var expected_mask: List[Float64] = [1, 2, 5, 6]
    assert_equal(masked_rows(ImmSpan(values), ImmSpan(mask), 2), expected_mask)
    var offsets: List[Int] = [0, 2, 2, 3]
    var expected_sum: List[Float64] = [4, 6, 0, 0, 5, 6]
    assert_equal(
        segment_sum(ImmSpan(values), ImmSpan(offsets), 2), expected_sum
    )
    indices[2] = 3
    var rejected = False
    try:
        scatter_rows_into(ImmSpan(values), ImmSpan(indices), 2, Span(dest))
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(dest, expected_dest)
