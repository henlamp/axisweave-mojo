# SPDX-License-Identifier: MIT
"""Exact buffer contracts against independently generated reference values."""
from std.collections import Array, Dict, ImmSpan, List, Span
from std.testing import assert_equal
from axisweave import (
    Operation,
    StaticRecipe,
    pack,
    packing_plan,
    plan,
    rearrange_view,
    repeat_view,
    unpack,
    unpacking_plan,
    view,
)


def check_exact_pack[
    T: TrivialRegisterPassable & Defaultable & Equatable & Writable,
    origin: Origin[mut=False],
    //,
](
    shapes: List[List[Int]],
    inputs: List[List[T]],
    wanted: List[T],
    pattern: String,
    packed_shape: List[Int],
    dimensions: List[List[Int]],
    lengths: List[Int],
    operands: ImmSpan[ImmSpan[T, origin], _],
) raises:
    var recipe = packing_plan(Span(shapes), pattern)
    assert_equal(recipe.pack(Span(inputs)), wanted)
    var target = List[T](length=len(wanted), fill=T())
    recipe.pack_into(Span(inputs), Span(target))
    assert_equal(target, wanted)
    assert_equal(recipe.pack(operands), wanted)
    recipe.pack_into(operands, Span(target))
    assert_equal(target, wanted)
    assert_equal(pack(ImmSpan(inputs), Span(shapes), pattern)[0], wanted)
    assert_equal(pack(operands, Span(shapes), pattern)[0], wanted)
    assert_equal(unpack(recipe, Span(target)), inputs)
    var borrowed = recipe.unpack_views(Span(target))
    var hints = dimensions.copy()
    hints[1][0] = -1
    var inferred = unpacking_plan(Span(packed_shape), Span(hints), pattern)
    assert_equal(inferred.unpack(Span(target)), inputs)
    var split = List[T](length=len(wanted), fill=T())
    var destinations = Array[Span[mut=True, T, origin_of(split)], 3]()
    var offset = 0
    for i in range(3):
        assert_equal(len(inputs[i]), lengths[i])
        destinations[i] = Span(split)[offset : offset + lengths[i]]
        assert_equal(borrowed[i].materialize(), inputs[i])
        assert_equal(List(borrowed[i].shape()), shapes[i])
        var direct = List[T](length=lengths[i], fill=T())
        borrowed[i].materialize_into(Span(direct))
        assert_equal(direct, inputs[i])
        offset += lengths[i]
    recipe.unpack_into(Span(target), Span(destinations))
    offset = 0
    for i in range(3):
        assert_equal(
            List(Span(split)[offset : offset + lengths[i]].as_imm()), inputs[i]
        )
        offset += lengths[i]


def check_exact_view[
    T: TrivialRegisterPassable & Defaultable & Equatable & Writable,
    pattern: StringLiteral,
    *dims: Int,
    operation: Operation,
    axes: StringLiteral,
](
    data: List[T],
    wanted: List[T],
    shape: List[Int],
    hints: Dict[String, Int],
    output_shape: List[Int],
) raises:
    var recipe = plan(String(pattern), Span(shape), operation, hints)
    var prepared = view(recipe, Span(data))
    comptime if operation == .rearrange:
        assert_equal(
            rearrange_view(
                Span(data), Span(shape), String(pattern), hints
            ).materialize(),
            wanted,
        )
    else:
        assert_equal(
            repeat_view(
                Span(data), Span(shape), String(pattern), hints
            ).materialize(),
            wanted,
        )
    assert_equal(prepared.materialize(), wanted)
    var borrowed = StaticRecipe[
        pattern, *dims, operation=operation, axes=axes
    ]().view(Span(data))
    assert_equal(borrowed.materialize(), wanted)
    var target = List[T](length=len(wanted), fill=T())
    prepared.materialize_into(Span(target))
    assert_equal(target, wanted)
    borrowed.materialize_into(Span(target))
    assert_equal(target, wanted)
    assert_equal(List(prepared.shape()), output_shape)
    assert_equal(List(borrowed.shape()), output_shape)
    for i in range(len(wanted)):
        assert_equal(prepared[i], wanted[i])
        assert_equal(borrowed[i], wanted[i])
