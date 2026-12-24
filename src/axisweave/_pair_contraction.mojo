# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Two-operand contraction kernel; accumulation order matches the generic path."""

from std.collections import ImmSpan, Span
from std.bit import log2_floor
from std.sys import simd_width_of


@fieldwise_init
struct _PairRun(ImplicitlyCopyable):
    """Merged innermost axes that are affine in both operands."""

    var size: Int
    var left: Int
    var right: Int
    var outer: Int


def _pair_run(
    sizes: Span[Int, _],
    left: Span[Int, _],
    right: Span[Int, _],
    first: Int,
    end: Int,
) -> _PairRun:
    var run = _PairRun(1, 0, 0, end)
    while run.outer > first:
        var axis = run.outer - 1
        var size = sizes[axis]
        if size != 1:
            if run.size == 1:
                run.left = left[axis]
                run.right = right[axis]
            elif (
                left[axis] != run.left * run.size
                or right[axis] != run.right * run.size
            ):
                break
            run.size *= size
        run.outer -= 1
    return run


@inline(.always)
def _load[
    dtype: DType, //, width: Int, step: Int
](source: ImmPointer[Scalar[dtype], _], offset: Int, stride: Int) -> SIMD[
    dtype, width
]:
    """Load lanes with a compile-time step of 0 or 1, or a run-time stride."""
    comptime if step == 0:
        return SIMD[dtype, width](source[unsafe_offset=offset])
    elif step == 1:
        return source.unsafe_offset(offset).unsafe_load[width=width]()
    else:
        return source.unsafe_offset(offset).unsafe_strided_load[width=width](
            stride
        )


@fieldwise_init
struct _PairKernel[
    dtype: DType,
    left_origin: Origin[mut=False],
    right_origin: Origin[mut=False],
    output_origin: Origin[mut=True],
    sizes_origin: Origin[mut=False],
    left_metadata: Origin[mut=False],
    right_metadata: Origin[mut=False],
](ImplicitlyCopyable):
    var left: ImmPointer[Scalar[Self.dtype], Self.left_origin]
    var right: ImmPointer[Scalar[Self.dtype], Self.right_origin]
    var output: MutPointer[Scalar[Self.dtype], Self.output_origin]
    var sizes: ImmSpan[Int, Self.sizes_origin]
    var left_strides: ImmSpan[Int, Self.left_metadata]
    var right_strides: ImmSpan[Int, Self.right_metadata]
    var output_rank: Int
    var row: _PairRun
    var sum: _PairRun

    def accumulate[
        width: Int, left_step: Int, right_step: Int
    ](
        self, level: Int, a: Int, b: Int, initial: SIMD[Self.dtype, width]
    ) -> SIMD[Self.dtype, width]:
        """Add products in row-major reduction order."""
        var result = initial
        if level == self.sum.outer:
            for r in range(self.sum.size):
                result += _load[width, left_step](
                    self.left, a + r * self.sum.left, self.row.left
                ) * _load[width, right_step](
                    self.right, b + r * self.sum.right, self.row.right
                )
            return result
        for i in range(self.sizes[level]):
            result = self.accumulate[width, left_step, right_step](
                level + 1,
                a + i * self.left_strides[level],
                b + i * self.right_strides[level],
                result,
            )
        return result

    def fill_row[
        left_step: Int, right_step: Int
    ](self, start: Int, a: Int, b: Int):
        """Step by four vectors to hide the add latency, then halve for tails.
        """
        comptime widest = 4 * simd_width_of[Self.dtype]()
        var i = 0
        comptime for halving in range(log2_floor(widest) + 1):
            comptime width = widest >> halving
            while i + width <= self.row.size:
                self.output.unsafe_offset(start + i).unsafe_store(
                    self.accumulate[width, left_step, right_step](
                        self.output_rank,
                        a + i * self.row.left,
                        b + i * self.row.right,
                        SIMD[Self.dtype, width](0),
                    )
                )
                i += width

    def rows[
        left_step: Int, right_step: Int
    ](self, level: Int, start: Int, a: Int, b: Int) -> Int:
        """Walk the leading output axes and return the next output position."""
        if level == self.row.outer:
            self.fill_row[left_step, right_step](start, a, b)
            return start + self.row.size
        var next = start
        for i in range(self.sizes[level]):
            next = self.rows[left_step, right_step](
                level + 1,
                next,
                a + i * self.left_strides[level],
                b + i * self.right_strides[level],
            )
        return next

    def run(self):
        """Select lane loads once; 2 stands for a run-time stride."""
        comptime for left_step in range(3):
            comptime for right_step in range(3):
                if (
                    min(self.row.left, 2) == left_step
                    and min(self.row.right, 2) == right_step
                ):
                    _ = self.rows[left_step, right_step](0, 0, 0, 0)


def contract_pair[
    dtype: DType, //
](
    left: ImmPointer[Scalar[dtype], _],
    right: ImmPointer[Scalar[dtype], _],
    output: MutPointer[Scalar[dtype], _],
    sizes: ImmSpan[Int, _],
    left_strides: ImmSpan[Int, _],
    right_strides: ImmSpan[Int, _],
    output_rank: Int,
):
    """Contract validated nonempty operands without allocating."""
    _PairKernel(
        left,
        right,
        output,
        sizes,
        left_strides,
        right_strides,
        output_rank,
        _pair_run(sizes, left_strides, right_strides, 0, output_rank),
        _pair_run(sizes, left_strides, right_strides, output_rank, len(sizes)),
    ).run()
