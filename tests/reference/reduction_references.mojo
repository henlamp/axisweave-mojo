# SPDX-License-Identifier: MIT
from std.collections import Dict, List, Span
from std.math import sqrt
from std.testing import assert_equal, assert_true
from axisweave import (
    Reduction,
    ReductionValues,
    StaticRecipe,
    execute,
    execute_into,
    plan,
    reduce_custom,
    reduce_custom_into,
)


def variance[
    d: DType, s: Origin[mut=False], p: Origin[mut=False]
](row: ReductionValues[d, s, p]) raises -> Scalar[d]:
    var mean = Float64(0)
    var moment = Float64(0)
    for i in range(len(row)):
        var value = Float64(row[i])
        var delta = value - mean
        mean += delta / Float64(i + 1)
        moment += delta * (value - mean)
    return Scalar[d](moment / Float64(len(row)))


def nanmean[
    d: DType, s: Origin[mut=False], p: Origin[mut=False]
](row: ReductionValues[d, s, p]) raises -> Scalar[d]:
    var total = Float64(0)
    var count = 0
    for i in range(len(row)):
        var value = Float64(row[i])
        if value == value:
            total += value
            count += 1
    return Scalar[d](total / Float64(count))


def rms[
    d: DType, s: Origin[mut=False], p: Origin[mut=False]
](row: ReductionValues[d, s, p]) raises -> Scalar[d]:
    var total = Float64(0)
    for i in range(len(row)):
        var value = Float64(row[i])
        total += value * value
    return Scalar[d](sqrt(total / Float64(len(row))))


def check[
    d: DType, //
](actual: Span[Scalar[d], _], wanted: Span[Float64, _]) raises:
    assert_equal(len(actual), len(wanted))
    for i in range(len(wanted)):
        var value = Float64(actual[i])
        if wanted[i] != wanted[i]:
            assert_true(value != value)
        else:
            assert_true(abs(value - wanted[i]) <= 2e-5 * (1 + abs(wanted[i])))


def check_scalar[
    dtype: DType,
    pattern: StringLiteral,
    *dims: Int,
    reduction: Reduction,
    axes: StringLiteral,
    static_into: Bool,
](
    data: List[Scalar[dtype]],
    wanted: List[Scalar[dtype]],
    shape: List[Int],
    hints: Dict[String, Int],
) raises:
    var recipe = plan(String(pattern), Span(shape), .reduce, hints)
    assert_equal(execute(recipe, Span(data), reduction), wanted)
    var target = List[Scalar[dtype]](length=len(wanted), fill=0)
    execute_into(recipe, Span(data), Span(target), reduction)
    assert_equal(target, wanted)
    var static = StaticRecipe[pattern, *dims, operation=.reduce, axes=axes]()
    assert_equal(static.execute[reduction](Span(data)), wanted)
    comptime if static_into:
        static.execute_into[reduction](Span(data), Span(target))
        assert_equal(target, wanted)


def check_bool[
    pattern: StringLiteral,
    *dims: Int,
    reduction: Reduction,
    axes: StringLiteral,
](
    data: List[Bool],
    wanted: List[Bool],
    shape: List[Int],
    hints: Dict[String, Int],
) raises:
    var recipe = plan(String(pattern), Span(shape), .reduce, hints)
    assert_equal(execute(recipe, Span(data), reduction), wanted)
    var target = List[Bool](length=len(wanted), fill=False)
    execute_into(recipe, Span(data), Span(target), reduction)
    assert_equal(target, wanted)
    var static = StaticRecipe[pattern, *dims, operation=.reduce, axes=axes]()
    assert_equal(static.execute[reduction](Span(data)), wanted)
    static.execute_into[reduction](Span(data), Span(target))
    assert_equal(target, wanted)


def check_custom[
    dtype: DType, //, kind: StringLiteral
](
    data: List[Scalar[dtype]],
    wanted: List[Float64],
    shape: List[Int],
    pattern: String,
    hints: Dict[String, Int],
) raises:
    var recipe = plan(pattern, Span(shape), .reduce, hints)
    var target = List[Scalar[dtype]](length=len(wanted), fill=0)
    comptime if kind == "variance":
        var actual = reduce_custom(recipe, Span(data), variance)
        check(Span(actual), Span(wanted))
        reduce_custom_into(recipe, Span(data), Span(target), variance)
    elif kind == "nanmean":
        var actual = reduce_custom(recipe, Span(data), nanmean)
        check(Span(actual), Span(wanted))
        reduce_custom_into(recipe, Span(data), Span(target), nanmean)
    else:
        comptime assert kind == "rms"
        var actual = reduce_custom(recipe, Span(data), rms)
        check(Span(actual), Span(wanted))
        reduce_custom_into(recipe, Span(data), Span(target), rms)
    check(Span(target), Span(wanted))
