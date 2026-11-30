# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Precision-specialized kernels with compact Int64 metadata."""

from max.gpu import global_idx
from std.memory import Pointer
from .kinds import Reduction
from ._kernels import combine


@inline(.always)
def _offset[
    index_dtype: DType
](
    flat: Int,
    metadata: Pointer[Int64, MutAnyOrigin],
    start: Int,
    rank: Int,
    step: Int = 2,
    stride_column: Int = 1,
) -> Int:
    var result = Scalar[index_dtype](0)
    var remaining = Scalar[index_dtype](flat)
    for axis in range(rank - 1, -1, -1):
        var at = start + axis * step
        var size = Scalar[index_dtype](metadata[unsafe_offset=at])
        result += (remaining % size) * Scalar[index_dtype](
            metadata[unsafe_offset=at + stride_column]
        )
        remaining //= size
    return Int(result)


@inline(.always)
def _identity_value[dtype: DType](value: Scalar[dtype]) -> Scalar[dtype]:
    return value


def _transform[
    kind: Reduction,
    reducing: Bool,
    narrow: Bool,
    dtype: DType = .float32,
    epilogue: def(Scalar[dtype]) thin -> Scalar[dtype] = _identity_value[dtype],
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    metadata: Pointer[Int64, MutAnyOrigin],
    count: Int64,
):
    comptime index_dtype = DType.int32 if narrow else DType.int64
    var row = global_idx.x
    if row >= Int(count):
        return
    var output_rank = Int(metadata[unsafe_offset=0])
    var reduction_rank = Int(metadata[unsafe_offset=1])
    var total = Int(metadata[unsafe_offset=3])
    comptime if reducing:
        if total == 0:
            var empty = Scalar[dtype](1 if kind == .prod else 0)
            comptime if kind == .mean:
                empty /= Scalar[dtype](total)
            destination[unsafe_offset=row] = epilogue(empty)
            return
    var base = Int(metadata[unsafe_offset=2]) + _offset[index_dtype](
        row, metadata, 4, output_rank
    )
    comptime if not reducing:
        destination[unsafe_offset=row] = epilogue(source[unsafe_offset=base])
    else:
        var result = Scalar[dtype](1 if kind == .prod else 0)
        for r in range(total):
            var index = base + _offset[index_dtype](
                r, metadata, 4 + output_rank * 2, reduction_rank
            )
            result = combine[kind](result, source[unsafe_offset=index], r == 0)
        comptime if kind == .mean:
            result /= Scalar[dtype](total)
        destination[unsafe_offset=row] = epilogue(result)


def _contract[
    narrow: Bool, dtype: DType = .float32
](
    left: Pointer[Scalar[dtype], MutAnyOrigin],
    right: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    metadata: Pointer[Int64, MutAnyOrigin],
    count: Int64,
):
    comptime index_dtype = DType.int32 if narrow else DType.int64
    var row = global_idx.x
    if row >= Int(count):
        return
    var output_rank = Int(metadata[unsafe_offset=0])
    var reduction_rank = Int(metadata[unsafe_offset=1])
    var reduction_count = Int(metadata[unsafe_offset=2])
    if reduction_count == 0:
        destination[unsafe_offset=row] = 0
        return
    var left_base = _offset[index_dtype](row, metadata, 3, output_rank, 3, 1)
    var right_base = _offset[index_dtype](row, metadata, 3, output_rank, 3, 2)
    var start = 3 + output_rank * 3
    var result = Scalar[dtype](0)
    for r in range(reduction_count):
        var li = left_base + _offset[index_dtype](
            r, metadata, start, reduction_rank, 3, 1
        )
        var ri = right_base + _offset[index_dtype](
            r, metadata, start, reduction_rank, 3, 2
        )
        result += left[unsafe_offset=li] * right[unsafe_offset=ri]
    destination[unsafe_offset=row] = result


def _gather_rows[
    dtype: DType
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    indices: Pointer[Int64, MutAnyOrigin],
    width: Int64,
    count: Int64,
):
    var index = global_idx.x
    if index < Int(count):
        var row = Int(indices[unsafe_offset=index // Int(width)])
        destination[unsafe_offset=index] = source[
            unsafe_offset=row * Int(width) + index % Int(width)
        ]


def _scatter_rows[
    dtype: DType
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    pairs: Pointer[Int64, MutAnyOrigin],
    width: Int64,
    count: Int64,
):
    var index = global_idx.x
    if index < Int(count):
        var pair = (index // Int(width)) * 2
        var column = index % Int(width)
        var source_row = Int(pairs[unsafe_offset=pair])
        var target_row = Int(pairs[unsafe_offset=pair + 1])
        destination[unsafe_offset=target_row * Int(width) + column] = source[
            unsafe_offset=source_row * Int(width) + column
        ]


def _segment_sum[
    dtype: DType
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    offsets: Pointer[Int64, MutAnyOrigin],
    width: Int64,
    count: Int64,
):
    var index = global_idx.x
    if index < Int(count):
        var segment = index // Int(width)
        var column = index % Int(width)
        var start = Int(offsets[unsafe_offset=segment])
        var end = Int(offsets[unsafe_offset=segment + 1])
        var total = Scalar[dtype](0)
        for row in range(start, end):
            total += source[unsafe_offset=row * Int(width) + column]
        destination[unsafe_offset=index] = total
