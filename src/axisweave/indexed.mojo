# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Indexed row operations on contiguous CPU tensors and ragged segments."""
from std.collections import ImmSpan, List, Span
from ._buffers import _copy_block, _require_disjoint


def _rows(length: Int, width: Int) raises -> Int:
    if width <= 0 or length % width != 0:
        raise Error("Invalid row width or incomplete row")
    return length // width


def _row_extent(rows: Int, width: Int) raises -> Int:
    if rows < 0 or width <= 0 or rows > 9223372036854775807 // width:
        raise Error("Invalid row dimensions or extent overflow")
    return rows * width


@inline(.always)
def _validate_index(index: Int, rows: Int) raises:
    if index < 0 or index >= rows:
        raise Error("Row index out of bounds")


def _validate_indices(indices: ImmSpan[Int, _], rows: Int) raises:
    for index in indices:
        _validate_index(index, rows)


def _mask_indices(mask: ImmSpan[Bool, _]) -> List[Int]:
    var indices = List[Int]()
    for row in range(len(mask)):
        if mask[row]:
            indices.append(row)
    return indices^


def _validate_offsets(offsets: ImmSpan[Int, _], rows: Int) raises:
    if (
        len(offsets) == 0
        or offsets[0] != 0
        or offsets[len(offsets) - 1] != rows
    ):
        raise Error("Segment offsets must cover every source row")
    for i in range(1, len(offsets)):
        if offsets[i] < offsets[i - 1] or offsets[i] > rows:
            raise Error("Segment offsets must be nondecreasing")


def gather_rows[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _], indices: ImmSpan[Int, _], width: Int
) raises -> List[Scalar[dtype]]:
    """Gather whole rows in index order; duplicates are allowed."""
    var rows = _rows(len(source), width)
    _validate_indices(indices, rows)
    return _gather_rows(source, indices, width)


def _gather_rows[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _], indices: ImmSpan[Int, _], width: Int
) raises -> List[Scalar[dtype]]:
    var output = List[Scalar[dtype]](
        length=_row_extent(len(indices), width), fill=0
    )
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
    var indices = _mask_indices(mask)
    return _gather_rows(source, ImmSpan(indices), width)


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
    _validate_offsets(offsets, rows)
    var count = len(offsets) - 1
    var result = List[Scalar[dtype]](length=_row_extent(count, width), fill=0)
    for i in range(count):
        for row in range(offsets[i], offsets[i + 1]):
            for col in range(width):
                result[i * width + col] += source[row * width + col]
    return result^
