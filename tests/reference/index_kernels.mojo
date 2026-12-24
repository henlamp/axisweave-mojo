# SPDX-License-Identifier: MIT
"""Caller-owned kernels shared by the compile check and the hardware check."""
from max.gpu import global_idx
from std.memory import Pointer
from axisweave import StaticEinsum, StaticRecipe
from static_index_checks import PatchRecipe, hand_index

comptime Buffer = Pointer[Float32, MutAnyOrigin]
comptime Matmul[Rows: Int, Inner: Int, Columns: Int] = StaticEinsum[
    "row k, k column -> row column",
    axes="row k column",
    lengths=[Rows, Inner, Columns],
]


def recipe_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    comptime Recipe = PatchRecipe[Side, Patch]
    var i = global_idx.x
    if i < Recipe.output_size:
        output[unsafe_offset=i] = source[unsafe_offset=Recipe.source_index(i)]


def hand_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    var i = global_idx.x
    if i < Side * Side * 3:
        output[unsafe_offset=i] = source[
            unsafe_offset=hand_index[Side, Patch](i)
        ]


def batched_kernel[
    Side: Int, Patch: Int
](source: Buffer, output: Buffer, batch: Int64):
    comptime Recipe = PatchRecipe[Side, Patch]
    var i = global_idx.x
    if i < Int(batch) * Recipe.output_size:
        output[unsafe_offset=i] = source[
            unsafe_offset=Recipe.batched_source_index(i)
        ]


def pooling_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    comptime Recipe = StaticRecipe[
        "(gy y) (gx x) c -> gy gx c",
        Side,
        Side,
        3,
        operation=.reduce,
        axes="y x",
        lengths=[Patch, Patch],
    ]
    var i = global_idx.x
    if i < Recipe.output_size:
        var total = Float32(0)
        for r in range(Recipe.reduction_size):
            total += source[unsafe_offset=Recipe.source_index(i, r)]
        output[unsafe_offset=i] = total / Float32(Recipe.reduction_size)


def matmul_kernel[
    Rows: Int, Inner: Int, Columns: Int
](left: Buffer, right: Buffer, output: Buffer):
    comptime Recipe = Matmul[Rows, Inner, Columns]
    var i = global_idx.x
    if i < Recipe.output_size:
        var total = Float32(0)
        for r in range(Recipe.reduction_size):
            total += (
                left[unsafe_offset=Recipe.source_index[0](i, r)]
                * right[unsafe_offset=Recipe.source_index[1](i, r)]
            )
        output[unsafe_offset=i] = total


def hand_matmul_kernel[
    Rows: Int, Inner: Int, Columns: Int
](left: Buffer, right: Buffer, output: Buffer):
    var i = global_idx.x
    if i < Rows * Columns:
        var row = i // Columns
        var column = i % Columns
        var total = Float32(0)
        for k in range(Inner):
            total += (
                left[unsafe_offset=row * Inner + k]
                * right[unsafe_offset=k * Columns + column]
            )
        output[unsafe_offset=i] = total
