# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Hierarchical stable compaction without host readback."""
from max.gpu import block_idx, global_idx, thread_idx
from max.gpu.sync import barrier
from std.memory import AddressSpace, Pointer, stack_allocation

comptime SCAN_BLOCK = 128


def _scan_block[
    dtype: DType, mask: Bool
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    prefix: Pointer[Int32, MutAnyOrigin],
    totals: Pointer[Int32, MutAnyOrigin],
    size: Int32,
):
    var lane = thread_idx.x
    var index = global_idx.x
    var shared = stack_allocation[
        SCAN_BLOCK, Int32, address_space=AddressSpace.SHARED
    ]()
    var value = Int32(0)
    if index < Int(size):
        comptime if mask:
            value = Int32(source[unsafe_offset=index] != 0)
        else:
            value = Int32(source[unsafe_offset=index])
    shared[unsafe_offset=lane] = value
    barrier()
    comptime for level in range(7):
        comptime step = 1 << level
        var next = shared[unsafe_offset=lane]
        if lane >= step:
            next += shared[unsafe_offset=lane - step]
        barrier()
        shared[unsafe_offset=lane] = next
        barrier()
    if index < Int(size):
        prefix[unsafe_offset=index] = shared[unsafe_offset=lane]
    if lane == SCAN_BLOCK - 1:
        totals[unsafe_offset=block_idx.x] = shared[unsafe_offset=lane]


def _add_block_offsets(
    prefix: Pointer[Int32, MutAnyOrigin],
    offsets: Pointer[Int32, MutAnyOrigin],
    size: Int32,
):
    var index = global_idx.x
    if index < Int(size) and block_idx.x > 0:
        prefix[unsafe_offset=index] += offsets[unsafe_offset=block_idx.x - 1]


def _compact_indices(
    mask: Pointer[UInt8, MutAnyOrigin],
    prefix: Pointer[Int32, MutAnyOrigin],
    indices: Pointer[Int32, MutAnyOrigin],
    size: Int32,
):
    var index = global_idx.x
    if index < Int(size) and mask[unsafe_offset=index] != 0:
        indices[unsafe_offset=Int(prefix[unsafe_offset=index]) - 1] = Int32(
            index
        )


def _export_indices(
    indices: Pointer[Int32, MutAnyOrigin],
    count: Pointer[Int32, MutAnyOrigin],
    output: Pointer[Int32, MutAnyOrigin],
    size: Int32,
):
    var index = global_idx.x
    if index < Int(size):
        output[unsafe_offset=index] = indices[
            unsafe_offset=index
        ] if index < Int(count[unsafe_offset=0]) else Int32(-1)


def _selected_rows[
    dtype: DType, scatter: Bool
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    indices: Pointer[Int32, MutAnyOrigin],
    count: Pointer[Int32, MutAnyOrigin],
    width: Int64,
    extent: Int64,
):
    var index = global_idx.x
    if index >= Int(extent):
        return
    var row = index // Int(width)
    if row < Int(count[unsafe_offset=0]):
        var selected = Int(indices[unsafe_offset=row]) * Int(
            width
        ) + index % Int(width)
        comptime if scatter:
            destination[unsafe_offset=selected] = source[unsafe_offset=index]
        else:
            destination[unsafe_offset=index] = source[unsafe_offset=selected]
    else:
        comptime if not scatter:
            destination[unsafe_offset=index] = 0


def _selected_affine_rows[
    dtype: DType
](
    source: Pointer[Scalar[dtype], MutAnyOrigin],
    destination: Pointer[Scalar[dtype], MutAnyOrigin],
    indices: Pointer[Int32, MutAnyOrigin],
    count: Pointer[Int32, MutAnyOrigin],
    scale: Pointer[Scalar[dtype], MutAnyOrigin],
    bias: Pointer[Scalar[dtype], MutAnyOrigin],
    width: Int64,
    extent: Int64,
):
    var index = global_idx.x
    if index >= Int(extent):
        return
    var row = index // Int(width)
    if row < Int(count[unsafe_offset=0]):
        var column = index % Int(width)
        var selected = Int(indices[unsafe_offset=row]) * Int(width) + column
        destination[unsafe_offset=index] = (
            source[unsafe_offset=selected] * scale[unsafe_offset=column]
            + bias[unsafe_offset=column]
        )
    else:
        destination[unsafe_offset=index] = 0
