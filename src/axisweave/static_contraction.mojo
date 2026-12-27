# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Compile-time operand indices for contractions in caller-launched kernels."""

from std.collections import Array, List, Span
from .contraction import EinsumRecipe, _axes, einsum_plan
from .pattern import _product
from .static import _apply_terms, _array, _axis_lengths, _index_terms


struct _Contraction(Copyable):
    """Plain contraction metadata; an empty shape list marks a bad recipe."""

    var shapes: List[List[Int]]
    var sizes: List[Int]
    var strides: List[List[Int]]
    var output_rank: Int

    def __init__(out self):
        self.shapes = List[List[Int]]()
        self.sizes = List[Int]()
        self.strides = List[List[Int]]()
        self.output_rank = 0

    def __init__(out self, recipe: EinsumRecipe):
        self.shapes = recipe._shapes.copy()
        self.sizes = recipe._sizes.copy()
        self.strides = recipe._strides.copy()
        self.output_rank = recipe._output_rank

    def extent(self, first: Int, end: Int) -> Int:
        try:
            return _product(Span(self.sizes)[first:end])
        except:
            return 0

    def operand_size(self, operand: Int) -> Int:
        try:
            return _product(Span(self.shapes[operand]))
        except:
            return 0

    def terms(self, operand: Int, first: Int, end: Int) -> List[Int]:
        var axes = List[Int]()
        for axis in range(first, end):
            axes.append(axis)
        return _index_terms(self.sizes, self.strides[operand], axes)


def _plan_contraction[
    pattern: StringLiteral, axes: StringLiteral, lengths: List[Int]
]() -> _Contraction:
    try:
        var sizes = _axis_lengths(String(axes), materialize[lengths]())
        var shapes = List[List[Int]]()
        var used = List[String]()
        var inputs = String(String(pattern).split("->")[0])
        for term in inputs.split(","):
            var shape = List[Int]()
            for name in _axes(String(term)):
                if name == "...":
                    raise Error("Static contractions do not support ellipsis")
                if name not in sizes:
                    raise Error("Contraction axis without a length")
                shape.append(sizes[name])
                if name not in used:
                    used.append(name.copy())
            shapes.append(shape^)
        if len(used) != len(sizes):
            raise Error("A length was supplied for an unknown axis")
        return _Contraction(einsum_plan(Span(shapes), String(pattern)))
    except:
        return _Contraction()


def _checked_contraction[
    pattern: StringLiteral, axes: StringLiteral, lengths: List[Int]
]() -> _Contraction:
    comptime prepared = _plan_contraction[pattern, axes, lengths]()
    comptime assert (
        len(prepared.shapes) > 0
    ), "Invalid static contraction: check pattern, axes and lengths"
    return materialize[prepared]()


struct StaticEinsum[
    pattern: StringLiteral,
    axes: StringLiteral = "",
    lengths: List[Int] = List[Int](),
](ImplicitlyCopyable):
    """Compile-time index math for a named-axis contraction; it runs no kernel.

    Every axis needs a length, written as in StaticRecipe: axes="a=4 k=8" or
    axes="a k", lengths=[Rows, Inner]. Operand shapes follow from the pattern.
    Diagonals are supported; ellipsis and broadcasting of unit axes are not.
    """

    comptime _plan = _checked_contraction[
        Self.pattern, Self.axes, Self.lengths
    ]()
    comptime operand_count = len(Self._plan.shapes)
    comptime output_rank = Self._plan.output_rank
    comptime output_size = Self._plan.extent(0, Self.output_rank)
    comptime reduction_size = Self._plan.extent(
        Self.output_rank, len(Self._plan.sizes)
    )

    def __init__(out self):
        pass

    @staticmethod
    def output_shape() -> Array[Int, Self.output_rank]:
        """Materialize the output dimensions in pattern order."""
        comptime shape = _array[Self.output_rank](Self._plan.sizes)
        return materialize[shape]()

    @staticmethod
    @inline(.always)
    def operand_size[operand: Int]() -> Int:
        """Return the number of elements in one contiguous row-major operand."""
        comptime assert (
            0 <= operand < Self.operand_count
        ), "Contraction operand is out of range"
        comptime size = Self._plan.operand_size(operand)
        return size

    @staticmethod
    @inline(.always)
    def source_index[
        operand: Int
    ](output_index: Int, reduction_index: Int = 0) -> Int:
        """Map an output and reduction index to an element of one operand.

        Sum the operand products over reduction_index in [0, reduction_size).
        Summed axes run in row-major order of first appearance in the pattern.
        The function does not allocate, raise or query the platform. The caller
        must keep output_index in [0, output_size) and reduction_index in range:
        other values return an unspecified index.
        """
        comptime assert (
            0 <= operand < Self.operand_count
        ), "Contraction operand is out of range"
        comptime rank = Self.output_rank
        comptime output_terms = Self._plan.terms(operand, 0, rank)
        comptime reduction_terms = Self._plan.terms(
            operand, rank, len(Self._plan.sizes)
        )
        return _apply_terms[output_terms](output_index) + _apply_terms[
            reduction_terms
        ](reduction_index)
