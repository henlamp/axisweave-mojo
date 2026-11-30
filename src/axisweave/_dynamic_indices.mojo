# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from max.gpu import global_idx
from std.atomic import Atomic, Ordering
from std.memory import Pointer


def _validate_indices(
    indices: Pointer[Int32, MutAnyOrigin],
    last: Pointer[Int32, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
    rows: Int32,
    count: Int32,
):
    var i = global_idx.x
    if i >= Int(count):
        return
    var row = indices[unsafe_offset=i]
    if row < 0 or row >= rows:
        Atomic[Int32].max[ordering=Ordering.RELAXED](status, Int32(1))
    else:
        Atomic[Int32].max[ordering=Ordering.RELAXED](
            last.unsafe_offset(Int(row)), Int32(i)
        )


def _execute_indices[
    dtype: DType, scatter: Bool
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    mapping: Pointer[Int32, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
    width: Int64,
    extent: Int64,
):
    var i = global_idx.x
    if i >= Int(extent) or status[unsafe_offset=0] != 0:
        return
    var from_row = Int(mapping[unsafe_offset=i // Int(width)])
    if from_row >= 0:
        destination[unsafe_offset=i] = source[
            unsafe_offset=from_row * Int(width) + i % Int(width)
        ]


def _validate_segments(
    offsets: Pointer[Int32, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
    rows: Int32,
    segments: Int32,
):
    var i = global_idx.x
    if i > Int(segments):
        return
    var value = offsets[unsafe_offset=i]
    var invalid = (
        value < 0
        or value > rows
        or (i == 0 and value != 0)
        or (i == Int(segments) and value != rows)
    )
    if i > 0:
        invalid = invalid or value < offsets[unsafe_offset=i - 1]
    if invalid:
        Atomic[Int32].max[ordering=Ordering.RELAXED](status, Int32(1))


def _dynamic_segments[
    dtype: DType, mean: Bool
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    offsets: Pointer[Int32, MutAnyOrigin],
    status: Pointer[Int32, MutAnyOrigin],
    width: Int64,
    extent: Int64,
):
    var i = global_idx.x
    if i >= Int(extent) or status[unsafe_offset=0] != 0:
        return
    var segment = i // Int(width)
    var start = Int(offsets[unsafe_offset=segment])
    var end = Int(offsets[unsafe_offset=segment + 1])
    var value = Scalar[dtype](0)
    for row in range(start, end):
        value += source[unsafe_offset=row * Int(width) + i % Int(width)]
    comptime if mean:
        if end > start:
            value /= Scalar[dtype](end - start)
    destination[unsafe_offset=i] = value
