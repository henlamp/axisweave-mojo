# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Indexed row operations on contiguous CPU tensors and ragged segments."""
from std.collections import ImmSpan, List, Span
from ._buffers import _copy_block, _require_disjoint


def _rows(length: Int, width: Int) raises -> Int:
    if width <= 0 or length % width != 0:
        raise Error("Invalid row width or incomplete row")
    return length // width


def _validate_indices(indices: ImmSpan[Int, _], rows: Int) raises:
    for i in range(len(indices)):
        if indices[i] < 0 or indices[i] >= rows:
            raise Error("Row index out of bounds")


def gather_rows[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _], indices: ImmSpan[Int, _], width: Int
) raises -> List[Scalar[dtype]]:
    """Gather whole rows in index order; duplicates are allowed."""
    var rows = _rows(len(source), width)
    _validate_indices(indices, rows)
    if len(indices) > 9223372036854775807 // width:
        raise Error("Gather output size overflows Int")
    var output = List[Scalar[dtype]](length=len(indices) * width, fill=0)
    for row in range(len(indices)):
        _copy_block(
            source, Span(output), indices[row] * width, row * width, width
        )
    return output^


def scatter_rows_into[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _],
    indices: ImmSpan[Int, _],
    width: Int,
    destination: Span[mut=True, Scalar[dtype], _],
) raises:
    """Replace selected rows. Repeated indices use the last source row."""
    var rows = _rows(len(destination), width)
    if _rows(len(source), width) != len(indices):
        raise Error("Index count does not match source rows")
    _validate_indices(indices, rows)
    _require_disjoint(source, destination)
    var order = List[Int](indices)
    for row in range(len(order)):
        _copy_block(source, destination, row * width, order[row] * width, width)


def masked_rows[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _], mask: ImmSpan[Bool, _], width: Int
) raises -> List[Scalar[dtype]]:
    """Compact rows in stable input order."""
    if _rows(len(source), width) != len(mask):
        raise Error("Mask length does not match source rows")
    var indices = List[Int]()
    for row in range(len(mask)):
        if mask[row]:
            indices.append(row)
    return gather_rows(source, ImmSpan(indices), width)


def segment_sum[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _], offsets: ImmSpan[Int, _], width: Int
) raises -> List[Scalar[dtype]]:
    """Sum contiguous row segments described by offsets; empty segments are zero.
    """
    comptime assert (
        dtype.is_floating_point()
    ), "Segment sums require floating point"
    var rows = _rows(len(source), width)
    if (
        len(offsets) == 0
        or offsets[0] != 0
        or offsets[len(offsets) - 1] != rows
    ):
        raise Error("Segment offsets must cover every source row")
    for i in range(1, len(offsets)):
        if offsets[i] < offsets[i - 1] or offsets[i] > rows:
            raise Error("Segment offsets must be nondecreasing")
    var count = len(offsets) - 1
    if count > 9223372036854775807 // width:
        raise Error("Segment output size overflows Int")
    var result = List[Scalar[dtype]](length=count * width, fill=0)
    for i in range(count):
        for row in range(offsets[i], offsets[i + 1]):
            for col in range(width):
                result[i * width + col] += source[row * width + col]
    return result^
