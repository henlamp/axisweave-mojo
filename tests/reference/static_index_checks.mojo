# SPDX-License-Identifier: MIT
"""Shared static-index checks and the patch layout used by test and benchmark."""
from std.collections import List, Span
from std.testing import assert_equal
from axisweave import Operation, StaticEinsum, StaticRecipe

comptime PatchRecipe[Side: Int, Patch: Int] = StaticRecipe[
    "(gy y) (gx x) c -> gy gx (y x c)",
    Side,
    Side,
    3,
    axes="y x",
    lengths=[Patch, Patch],
]


@inline(.always)
def hand_index[Side: Int, Patch: Int](i: Int) -> Int:
    """The usual hand-written form: recover each coordinate, then combine."""
    comptime grid = Side // Patch
    var c = i % 3
    var x = i // 3 % Patch
    var y = i // (3 * Patch) % Patch
    var gx = i // (3 * Patch * Patch) % grid
    var gy = i // (3 * Patch * Patch * grid)
    return ((gy * Patch + y) * Side + gx * Patch + x) * 3 + c


def check_recipe[
    pattern: StringLiteral,
    *dims: Int,
    operation: Operation,
    axes: StringLiteral,
    lengths: List[Int] = List[Int](),
](wanted: Span[Int, _], batched: Span[Int, _], batch: Int) raises:
    """Compare every index; wanted lists reduction indices innermost."""
    comptime Recipe = StaticRecipe[
        pattern, *dims, operation=operation, axes=axes, lengths=lengths
    ]
    comptime reduced = Recipe.reduction_size
    var label = String(pattern)
    assert_equal(Recipe.output_size * reduced, len(wanted), label)
    assert_equal(batch * Recipe.output_size * reduced, len(batched), label)
    for i in range(Recipe.output_size):
        for r in range(reduced):
            assert_equal(
                Recipe.source_index(i, r), wanted[i * reduced + r], label
            )
    for i in range(batch * Recipe.output_size):
        for r in range(reduced):
            assert_equal(
                Recipe.batched_source_index(i, r),
                batched[i * reduced + r],
                label,
            )
    comptime if operation != .reduce:
        # Block copies use a separate row index; it must agree.
        var source = List[Int](length=Recipe.input_size, fill=0)
        for i in range(len(source)):
            source[i] = i
        var copied = Recipe().view(Span(source)).materialize()
        assert_equal(len(copied), len(wanted), label)
        for i in range(len(copied)):
            assert_equal(copied[i], wanted[i], label)


def check_contraction[
    pattern: StringLiteral,
    operand: Int,
    axes: StringLiteral,
    lengths: List[Int] = List[Int](),
](wanted: Span[Int, _], size: Int) raises:
    """Compare one operand's index; reduction indices are innermost."""
    comptime Recipe = StaticEinsum[pattern, axes=axes, lengths=lengths]
    comptime reduced = Recipe.reduction_size
    var label = String(pattern)
    assert_equal(Recipe.operand_size[operand](), size, label)
    assert_equal(Recipe.output_size * reduced, len(wanted), label)
    for i in range(Recipe.output_size):
        for r in range(reduced):
            assert_equal(
                Recipe.source_index[operand](i, r),
                wanted[i * reduced + r],
                label,
            )
