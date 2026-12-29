"""CPU time per source element for static and prepared dynamic transforms."""
from std.benchmark import keep
from std.collections import Dict, List, Span
from std.time import perf_counter_ns
from axisweave import Operation, Reduction, StaticRecipe, execute_into, plan


def compare[
    pattern: StringLiteral,
    Side: Int,
    Patch: Int,
    operation: Operation = .rearrange,
    reduction: Reduction = .sum,
](label: String) raises:
    comptime Recipe = StaticRecipe[
        pattern,
        Side,
        Side,
        3,
        operation=operation,
        axes="y x",
        lengths=[Patch, Patch],
    ]
    var lengths = Dict[String, Int]()
    lengths["y"] = Patch
    lengths["x"] = Patch
    var shape: List[Int] = [Side, Side, 3]
    var recipe = plan(String(pattern), Span(shape), operation, lengths)
    var source = List[Float32](length=Recipe.input_size, fill=1)
    var output = List[Float32](length=Recipe.output_size, fill=0)
    var fixed = Float64.max
    var dynamic = Float64.max
    for _ in range(300):
        var start = perf_counter_ns()
        Recipe().execute_into[reduction](Span(source), Span(output))
        keep(output[0])
        fixed = min(fixed, Float64(perf_counter_ns() - start))
        start = perf_counter_ns()
        execute_into(recipe, Span(source), Span(output), reduction)
        keep(output[0])
        dynamic = min(dynamic, Float64(perf_counter_ns() - start))
    var count = Float64(Recipe.input_size)
    print(
        label, "- static", fixed / count, "ns, dynamic", dynamic / count, "ns"
    )


def main() raises:
    comptime patches = "(gy y) (gx x) c -> gy gx (y x c)"
    comptime planar = "(gy y) (gx x) c -> gy gx c y x"
    comptime pooling = "(gy y) (gx x) c -> gy gx c"
    compare[patches, 64, 16]("patches 64/16")
    compare[patches, 84, 14]("patches 84/14")
    compare[planar, 64, 16]("planar patches 64/16")
    compare[pooling, 64, 16, .reduce, .mean]("mean pooling 64/16")
    compare[pooling, 64, 16, .reduce, .max]("max pooling 64/16")
