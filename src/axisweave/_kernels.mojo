# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""CPU kernels with explicit captures and typed specialization.

Unchecked pointer access is internal and follows the public span-length checks.
Rows, affine extents and vector tails are derived from a validated recipe.
"""

from std.algorithm import vectorize
from std.collections import ImmSpan, Span
from std.sys import simd_width_of
from .kinds import Reduction
from .pattern import _RecipeData
from ._buffers import _copy_block, _copy_scalar_block


@inline(.always)
def combine[
    dtype: DType, //, kind: Reduction
](result: Scalar[dtype], value: Scalar[dtype], first: Bool) -> Scalar[dtype]:
    comptime if kind == .sum or kind == .mean:
        return result + value
    elif kind == .any:
        return result | value
    elif kind == .all:
        return result & value
    elif kind == .prod:
        return result * value
    else:
        if first or value != value:
            return value
        comptime if kind == .min:
            if value < result:
                return value
        else:
            if value > result:
                return value
        comptime if dtype == .float32 or dtype == .float64:
            if value == 0 and result == 0:
                comptime if kind == .min:
                    if Scalar[dtype](1) / value < 0:
                        return value
                else:
                    if Scalar[dtype](1) / value > 0:
                        return value
        return result


def affine_stride(recipe: _RecipeData, axes: Span[Int, _]) -> Int:
    """Return the flattened stride, or -1 for a non-affine index sequence."""
    var step = 0
    var expected = 0
    var found = False
    for i in range(len(axes) - 1, -1, -1):
        var axis = axes[i]
        if recipe.axis_sizes[axis] <= 1:
            continue
        if not found:
            step = recipe.source_strides[axis]
            expected = step
            found = True
        if recipe.source_strides[axis] != expected:
            return -1
        expected *= recipe.axis_sizes[axis]
    return step


@fieldwise_init
struct AxisRun(ImplicitlyCopyable):
    """An affine run over the innermost axes; `outer` leading axes remain."""

    var size: Int
    var stride: Int
    var outer: Int


def innermost_run(recipe: _RecipeData, axes: Span[Int, _]) -> AxisRun:
    """Merge innermost axes that advance through the source with one stride."""
    var run = AxisRun(1, 0, len(axes))
    while run.outer > 0:
        var axis = axes[run.outer - 1]
        var size = recipe.axis_sizes[axis]
        var stride = recipe.source_strides[axis]
        if size != 1:
            if run.size == 1:
                run.stride = stride
            elif stride != run.stride * run.size:
                break
            run.size *= size
        run.outer -= 1
    return run


def walk[
    Body: def(Int, Int) -> None, //
](
    recipe: _RecipeData,
    axes: Span[Int, _],
    levels: Int,
    start: Int,
    body: Body,
    position: Int = 0,
    level: Int = 0,
) -> Int:
    """Visit the leading axes in row-major order without allocating.

    Calls body(position, source_index) and returns the next position.
    """
    if level == levels:
        body(position, start)
        return position + 1
    var axis = axes[level]
    var stride = recipe.source_strides[axis]
    var next = position
    for i in range(recipe.axis_sizes[axis]):
        next = walk(
            recipe, axes, levels, start + i * stride, body, next, level + 1
        )
    return next


def copy_rows[
    Element: TrivialRegisterPassable, //
](
    recipe: _RecipeData,
    source: ImmSpan[Element, _],
    destination: Span[mut=True, Element, _],
):
    if recipe.output_size == 0:
        return
    var axes = Span(recipe.output_axes)
    var run = innermost_run(recipe, axes)

    def copy(row: Int, start: Int) {imm source, imm destination, var run}:
        _copy_block(
            source, destination, start, row * run.size, run.size, run.stride
        )

    _ = walk(recipe, axes, run.outer, recipe.input_offset, copy)


def copy_block[
    dtype: DType, //
](
    source: ImmSpan[Scalar[dtype], _],
    destination: Span[mut=True, Scalar[dtype], _],
    start: Int,
    target: Int,
    count: Int,
    stride: Int = 1,
):
    _copy_scalar_block(
        source.unsafe_ptr(),
        destination.unsafe_ptr(),
        start,
        target,
        count,
        stride,
    )


def scalar_reduce[
    dtype: DType, //, kind: Reduction
](
    recipe: _RecipeData,
    source: ImmSpan[Scalar[dtype], _],
    destination: Span[mut=True, Scalar[dtype], _],
):
    """Combine every row in the plan's row-major reduction order."""
    var reduced = Span(recipe.reduced_axes)
    var run = innermost_run(recipe, reduced)

    def row(
        out_index: Int, base: Int
    ) {imm recipe, imm source, imm destination, imm reduced, var run}:
        var result = Scalar[dtype](1 if kind == .prod or kind == .all else 0)

        def accumulate(
            block: Int, start: Int
        ) {imm source, mut result, var run}:
            # A local accumulator stays in a register across the run.
            var value = result
            for i in range(run.size):
                value = combine[kind](
                    value, source[start + i * run.stride], block + i == 0
                )
            result = value

        if recipe.reduction_size > 0:
            _ = walk(recipe, reduced, run.outer, base, accumulate)
        comptime if kind == .mean:
            result /= Scalar[dtype](recipe.reduction_size)
        destination[out_index] = result

    _ = walk(
        recipe,
        Span(recipe.output_axes),
        len(recipe.output_axes),
        recipe.input_offset,
        row,
    )


def execute_reduction[
    dtype: DType, //, kind: Reduction
](
    recipe: _RecipeData,
    source: ImmSpan[Scalar[dtype], _],
    destination: Span[mut=True, Scalar[dtype], _],
):
    if recipe.output_size == 0:
        return
    comptime if kind == .sum or kind == .mean:
        var output_stride = affine_stride(recipe, Span(recipe.output_axes))
        var reduction_stride = affine_stride(recipe, Span(recipe.reduced_axes))
        if (
            recipe.reduction_size > 0
            and output_stride >= 0
            and reduction_stride >= 0
        ):
            sum_rows[kind](
                source,
                destination,
                recipe.reduction_size,
                output_stride,
                reduction_stride,
                recipe.input_offset,
            )
            return
    scalar_reduce[kind](recipe, source, destination)


def sum_rows[
    dtype: DType, //, kind: Reduction
](
    source: ImmSpan[Scalar[dtype], _],
    destination: Span[mut=True, Scalar[dtype], _],
    count: Int,
    output_stride: Int,
    reduction_stride: Int,
    offset: Int = 0,
):
    comptime assert kind == .sum or kind == .mean
    var sp = source.unsafe_ptr().unsafe_offset(offset)
    var dp = destination.unsafe_ptr()

    def body[
        width: Int
    ](out_index: Int) {
        var sp,
        var dp,
        var count,
        var output_stride,
        var reduction_stride,
    }:
        var result = SIMD[dtype, width](0)
        for r in range(count):
            result += sp.unsafe_offset(
                out_index * output_stride + r * reduction_stride
            ).unsafe_strided_load[width=width](output_stride)
        comptime if kind == .mean:
            result /= SIMD[dtype, width](Scalar[dtype](count))
        dp.unsafe_store(out_index, result)

    vectorize[simd_width_of[dtype]()](len(destination), body)


def bool_reduce(
    recipe: _RecipeData,
    source: ImmSpan[Bool, _],
    destination: Span[mut=True, Bool, _],
    reduction: Reduction,
):
    """Reduce Bool rows with any/all; empty rows keep the identity."""
    var reduced = Span(recipe.reduced_axes)
    var run = innermost_run(recipe, reduced)
    var identity = reduction == .all

    def row(
        out_index: Int, base: Int
    ) {
        imm recipe,
        imm source,
        imm destination,
        imm reduced,
        var run,
        var identity,
    }:
        var result = identity

        def scan(
            block: Int, start: Int
        ) {imm source, mut result, var run, var identity}:
            # One value that differs from the identity decides the row.
            if result != identity:
                return
            for i in range(run.size):
                if source[start + i * run.stride] != identity:
                    result = not identity
                    return

        if recipe.reduction_size > 0:
            _ = walk(recipe, reduced, run.outer, base, scan)
        destination[out_index] = result

    if recipe.output_size > 0:
        _ = walk(
            recipe,
            Span(recipe.output_axes),
            len(recipe.output_axes),
            recipe.input_offset,
            row,
        )


def bool_rows[
    Index: def(Int, Int) -> Int, //
](
    source: ImmSpan[Bool, _],
    destination: Span[mut=True, Bool, _],
    count: Int,
    reduction: Reduction,
    index: Index,
):
    for row in range(len(destination)):
        var result = reduction == .all
        for r in range(count):
            var value = source[index(row, r)]
            result = (result or value) if reduction == .any else (
                result and value
            )
        destination[row] = result
