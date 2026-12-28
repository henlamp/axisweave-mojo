# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT

"""Compile-time pattern and shape lowering."""

from std.collections import Array, Dict, ImmSpan, List, Span
from .kinds import Operation, Reduction
from ._kernels import (
    AxisRun,
    affine_stride,
    combine,
    copy_block,
    innermost_run,
    sum_rows,
)
from .pattern import _RecipeData, plan, _integer
from ._buffers import _require_disjoint, _copy_block


@fieldwise_init
struct _Prepared(Copyable):
    var recipe: _RecipeData
    var valid: Bool


def _axis_lengths(axes: String, lengths: List[Int]) raises -> Dict[String, Int]:
    """Read name=length entries; bare names take the next length in order."""
    var hints = Dict[String, Int]()
    var used = 0
    for entry in axes.split():
        var parts = String(entry).split("=")
        if len(parts) > 2:
            raise Error("Static axes use name=length or name entries")
        var name = String(parts[0])
        if name in hints:
            raise Error("Duplicate static axis length")
        if len(parts) == 2:
            hints[name] = _integer(String(parts[1]))
        else:
            if used == len(lengths):
                raise Error("Static axis name without a length")
            hints[name] = lengths[used]
            used += 1
    if used != len(lengths):
        raise Error("More static lengths than bare axis names")
    return hints^


def _make_static_plan[
    pattern: StringLiteral,
    operation: Operation,
    axes: StringLiteral,
    lengths: List[Int],
    *shape: Int,
]() -> _Prepared:
    var sizes = Array[Int, len(shape)]()
    comptime for i in range(len(shape)):
        sizes[i] = shape[i]
    try:
        var hints = _axis_lengths(String(axes), materialize[lengths]())
        return _Prepared(
            plan(String(pattern), Span(sizes), operation, hints)._data.copy(),
            True,
        )
    except:
        return _Prepared(_RecipeData(), False)


def _checked_plan[
    pattern: StringLiteral,
    operation: Operation,
    axes: StringLiteral,
    lengths: List[Int],
    *shape: Int,
]() -> _RecipeData:
    comptime prepared = _make_static_plan[
        pattern, operation, axes, lengths, *shape
    ]()
    comptime assert (
        prepared.valid
    ), "Invalid static einops recipe: check pattern, shape and axes"
    return materialize[prepared.recipe]()


def _array[count: Int](values: List[Int]) -> Array[Int, count]:
    var result = Array[Int, count]()
    comptime for i in range(count):
        result[i] = values[i]
    return result^


def _index_terms(
    sizes: List[Int], strides: List[Int], axes: List[Int]
) -> List[Int]:
    """Lower a row-major index over axes to (divisor, step) pairs.

    With q = index // divisor, the coordinate of axis j is
    q[j] - size[j] * q[j-1], so the source offset is the sum of
    q[j] * (stride[j] - size[j+1] * stride[j+1]). This needs no modulo, and
    axes that stay adjacent in the source cancel to a zero step.
    """
    var terms = List[Int]()
    for axis in axes:
        if sizes[axis] == 0:
            return terms^
    var divisor = 1
    var covered = 0
    for j in range(len(axes) - 1, -1, -1):
        var size = sizes[axes[j]]
        if size == 1:
            continue
        var stride = strides[axes[j]]
        if stride != covered:
            terms.append(divisor)
            terms.append(stride - covered)
        if j > 0:
            divisor *= size
            covered = stride * size
    return terms^


@inline(.always)
def _apply_terms[terms: List[Int]](index: Int) -> Int:
    var result = 0
    comptime for t in range(0, len(terms), 2):
        comptime divisor = UInt(terms[t])
        comptime step = terms[t + 1]
        # Unsigned division avoids the sign correction of floor division.
        result += Int(UInt(index) // divisor) * step
    return result


def _flat_output_step(plan: _RecipeData) -> Int:
    return affine_stride(plan, Span(plan.output_axes))


def _flat_reduction_step(plan: _RecipeData) -> Int:
    return affine_stride(plan, Span(plan.reduced_axes))


def _output_run(plan: _RecipeData) -> AxisRun:
    return innermost_run(plan, Span(plan.output_axes))


struct StaticRecipe[
    pattern: StringLiteral,
    *shape: Int,
    operation: Operation = .rearrange,
    axes: StringLiteral = "",
    lengths: List[Int] = List[Int](),
](ImplicitlyCopyable):
    """A zero-field recipe: parsing, validation and metadata run at compile time.

    Shape dimensions are variadic parameters. Named split/repeat lengths use
    axes="patch=2 copies=3". A bare name takes the next entry of lengths, which
    accepts compile-time parameters: axes="y x", lengths=[Patch, Patch].
    Runtime buffers are borrowed through checked spans.
    """

    comptime _plan = _checked_plan[
        Self.pattern, Self.operation, Self.axes, Self.lengths, *Self.shape
    ]()
    comptime input_size = Self._plan.input_size
    comptime output_size = Self._plan.output_size
    comptime output_rank = len(Self._plan.output_shape)
    comptime _output_shape = _array[Self.output_rank](Self._plan.output_shape)
    comptime _output_terms = _index_terms(
        Self._plan.axis_sizes, Self._plan.source_strides, Self._plan.output_axes
    )
    comptime _reduction_terms = _index_terms(
        Self._plan.axis_sizes,
        Self._plan.source_strides,
        Self._plan.reduced_axes,
    )
    comptime reduction_size = Self._plan.reduction_size
    comptime _output_step = _flat_output_step(Self._plan)
    comptime _reduction_step = _flat_reduction_step(Self._plan)
    comptime _affine_reduction = (
        Self.reduction_size > 0
        and Self._output_step >= 0
        and Self._reduction_step >= 0
    )
    comptime _run = _output_run(Self._plan)

    def __init__(out self):
        pass

    def output_shape(self) -> Array[Int, Self.output_rank]:
        """Materialize the compile-time output dimensions as a fixed-size array.
        """
        return materialize[Self._output_shape]()

    @staticmethod
    @inline(.always)
    def source_index(output_index: Int, reduction_index: Int = 0) -> Int:
        """Map a row-major output index to its source element index.

        For a reduction, reduction_index in [0, reduction_size) selects one of
        the source elements combined into that output, in row-major order of
        the removed axes. The element type is irrelevant. The function does not
        allocate, raise or query the platform, so it can run in GPU kernels.
        The caller must keep output_index in [0, output_size) and
        reduction_index in range: other values return an unspecified index.
        """
        return _apply_terms[Self._output_terms](output_index) + _apply_terms[
            Self._reduction_terms
        ](reduction_index)

    @staticmethod
    @inline(.always)
    def batched_source_index(
        output_index: Int, reduction_index: Int = 0
    ) -> Int:
        """Map an index when the recipe describes one item of a runtime batch.

        The batch is an extra outermost axis that input and output share
        unchanged. Its size is not needed: the caller must keep output_index in
        [0, batch * output_size) and reduction_index in [0, reduction_size).
        Batched source storage holds batch * input_size elements. As with
        source_index, nothing is checked.
        """
        comptime if Self.output_size == 0:
            return 0
        else:
            comptime size = UInt(Self.output_size)
            var index = UInt(output_index)
            return Int(index // size) * Self.input_size + Self.source_index(
                Int(index % size), reduction_index
            )

    @staticmethod
    @inline(.always)
    def _row_index(row: Int) -> Int:
        """Source position of the first element in a contiguous output run.

        CPU block copies recover coordinates instead of using _apply_terms:
        with power-of-two axes this reduces to shifts and masks.
        """
        var result = 0
        var remaining = UInt(row)
        comptime for j in range(Self._run.outer - 1, -1, -1):
            comptime axis = Self._plan.output_axes[j]
            comptime size = UInt(Self._plan.axis_sizes[axis])
            comptime stride = Self._plan.source_strides[axis]
            comptime if j == 0:
                result += Int(remaining) * stride
            else:
                result += Int(remaining % size) * stride
                remaining //= size
        return result

    def _validate_source[
        dtype: DType, //, reduction: Reduction
    ](self, source: ImmSpan[Scalar[dtype], _]) raises:
        if len(source) < Self.input_size:
            raise Error("Source buffer is smaller than the static input shape")
        comptime if Self.operation == .reduce:
            comptime assert reduction.supports[
                dtype
            ](), "Unsupported static reduction for this scalar DType"
            if (
                Self.reduction_size == 0
                and (reduction == .min or reduction == .max)
                and Self.output_size > 0
            ):
                raise Error("Minimum or maximum of an empty reduction")

    def execute_into[
        dtype: DType, //, reduction: Reduction = .sum
    ](
        self,
        source: ImmSpan[Scalar[dtype], _],
        destination: Span[mut=True, Scalar[dtype], _],
    ) raises:
        """Write to a disjoint exact-size buffer after validating the input."""
        self._validate_source[reduction](source)
        if len(destination) != Self.output_size:
            raise Error(
                "Destination length does not match the static output shape"
            )
        _require_disjoint(source, destination)
        self._execute_validated[reduction](source, destination)

    def _execute_validated[
        dtype: DType, //, reduction: Reduction
    ](
        self,
        source: ImmSpan[Scalar[dtype], _],
        destination: Span[mut=True, Scalar[dtype], _],
    ):
        comptime if Self.output_size == 0:
            return
        else:
            comptime if Self.operation != .reduce:
                comptime inner_size = Self._run.size
                comptime inner_stride = Self._run.stride
                for row in range(Self.output_size // inner_size):
                    var output_base = row * inner_size
                    copy_block(
                        source,
                        destination,
                        self._row_index(row),
                        output_base,
                        inner_size,
                        inner_stride,
                    )
            elif (
                reduction == .sum or reduction == .mean
            ) and Self._affine_reduction:
                sum_rows[reduction](
                    source,
                    destination,
                    Self.reduction_size,
                    Self._output_step,
                    Self._reduction_step,
                )
            else:
                for out_index in range(Self.output_size):
                    var result = Scalar[dtype](
                        1 if reduction == .prod or reduction == .all else 0
                    )
                    for r in range(Self.reduction_size):
                        result = combine[reduction](
                            result,
                            source[self.source_index(out_index, r)],
                            r == 0,
                        )
                    comptime if reduction == .mean:
                        result /= Scalar[dtype](Self.reduction_size)
                    destination[out_index] = result

    def execute[
        dtype: DType, //, reduction: Reduction = .sum
    ](self, source: ImmSpan[Scalar[dtype], _]) raises -> List[Scalar[dtype]]:
        """Validate the source and reduction before allocating output."""
        self._validate_source[reduction](source)
        var result = List[Scalar[dtype]](length=Self.output_size, fill=0)
        self._execute_validated[reduction](source, Span(result))
        return result^

    def _validate_bool_source[
        reduction: Reduction
    ](self, source: ImmSpan[Bool, _]) raises:
        if len(source) < Self.input_size:
            raise Error("Source buffer is smaller than the static input shape")
        comptime if Self.operation == .reduce:
            comptime assert reduction.supports[
                .bool
            ](), "Static Bool reductions require any or all"

    def _execute_bool[
        reduction: Reduction
    ](self, source: ImmSpan[Bool, _], destination: Span[mut=True, Bool, _]):
        comptime if Self.output_size == 0:
            return
        else:
            comptime if Self.operation != .reduce:
                comptime inner = Self._run.size
                for row in range(Self.output_size // inner):
                    var start = row * inner
                    _copy_block(
                        source,
                        destination,
                        Self._row_index(row),
                        start,
                        inner,
                        Self._run.stride,
                    )
            else:
                comptime identity = reduction == .all
                for row in range(Self.output_size):
                    var result = identity
                    for r in range(Self.reduction_size):
                        if source[Self.source_index(row, r)] != identity:
                            result = not identity
                            break
                    destination[row] = result

    def execute_into[
        reduction: Reduction = .any
    ](
        self, source: ImmSpan[Bool, _], destination: Span[mut=True, Bool, _]
    ) raises:
        """Write a static Bool transformation or any/all reduction into caller storage.
        """
        self._validate_bool_source[reduction](source)
        if len(destination) != Self.output_size:
            raise Error(
                "Destination length does not match the static output shape"
            )
        _require_disjoint(source, destination)
        self._execute_bool[reduction](source, destination)

    def execute[
        reduction: Reduction = .any
    ](self, source: ImmSpan[Bool, _]) raises -> List[Bool]:
        """Materialize a static Bool transformation or logical reduction."""
        self._validate_bool_source[reduction](source)
        var result = List[Bool](length=Self.output_size, fill=False)
        self._execute_bool[reduction](source, Span(result))
        return result^

    def view[
        Element: TrivialRegisterPassable & Defaultable,
        origin: Origin[mut=False],
        //,
    ](self, source: Span[Element, origin]) raises -> StaticTensorView[
        Self.pattern,
        *Self.shape,
        Element=Element,
        origin=origin,
        operation=Self.operation,
        axes=Self.axes,
        lengths=Self.lengths,
    ]:
        """Borrow a static rearrange or repeat; reduction views fail compilation.
        """
        comptime assert (
            Self.operation != .reduce
        ), "A reduction cannot be a static tensor view"
        return StaticTensorView[
            Self.pattern,
            *Self.shape,
            Element=Element,
            origin=origin,
            operation=Self.operation,
            axes=Self.axes,
            lengths=Self.lengths,
        ](source)


struct StaticTensorView[
    pattern: StringLiteral,
    *dimensions: Int,
    origin: Origin[mut=False],
    Element: TrivialRegisterPassable & Defaultable,
    operation: Operation = .rearrange,
    axes: StringLiteral = "",
    lengths: List[Int] = List[Int](),
](Sized, TrivialRegisterPassable):
    """Borrowed storage; no runtime shape lists or pattern dictionaries."""

    comptime Recipe = StaticRecipe[
        Self.pattern,
        *Self.dimensions,
        operation=Self.operation,
        axes=Self.axes,
        lengths=Self.lengths,
    ]
    var _source: Span[Self.Element, Self.origin]

    def __init__(out self, source: Span[Self.Element, Self.origin]) raises:
        comptime assert (
            Self.operation != .reduce
        ), "A reduction cannot be a static tensor view"
        if len(source) < Self.Recipe.input_size:
            raise Error("Source buffer is smaller than the static input shape")
        self._source = source

    def __len__(self) -> Int:
        return Self.Recipe.output_size

    def shape(self) -> Array[Int, Self.Recipe.output_rank]:
        """Materialize logical dimensions without a heap-backed shape list."""
        return materialize[Self.Recipe._output_shape]()

    @inline(.always)
    def __getitem__(self, index: Int) raises -> Self.Element:
        if index < 0 or index >= len(self):
            raise Error("Static view index is outside its logical shape")
        return self._source[Self.Recipe.source_index(index)]

    def materialize(self) raises -> List[Self.Element]:
        """Copy borrowed values into independent contiguous storage."""
        var result = List[Self.Element](length=len(self), fill=Self.Element())
        self._copy_into(Span(result))
        return result^

    def materialize_into(
        self, destination: Span[mut=True, Self.Element, _]
    ) raises:
        """Copy static logical values into a disjoint, exact-size caller buffer.
        """
        if len(destination) != len(self):
            raise Error("Static view destination length disagrees")
        _require_disjoint(self._source, destination)
        self._copy_into(destination)

    def _copy_into(self, destination: Span[mut=True, Self.Element, _]):
        comptime if Self.Recipe.output_size > 0:
            comptime inner = Self.Recipe._run.size
            for row in range(Self.Recipe.output_size // inner):
                var start = row * inner
                _copy_block(
                    self._source,
                    destination,
                    Self.Recipe._row_index(row),
                    start,
                    inner,
                    Self.Recipe._run.stride,
                )
