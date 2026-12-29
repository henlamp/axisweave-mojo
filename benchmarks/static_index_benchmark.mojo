"""CPU time per element: StaticRecipe.source_index against hand-written indices."""
from std.benchmark import keep
from std.collections import List
from std.time import perf_counter_ns
from static_index_checks import PatchRecipe, hand_index


def sample[
    index: def(Int) thin -> Int, count: Int
](source: List[Float32], mut output: List[Float32]) -> Float64:
    var start = perf_counter_ns()
    for _ in range(200):
        for i in range(count):
            output.unsafe_ptr()[unsafe_offset=i] = source.unsafe_ptr()[
                unsafe_offset=index(i)
            ]
        keep(output[count - 1])
    return Float64(perf_counter_ns() - start) / Float64(200 * count)


@inline(.always)
def recipe_index[Side: Int, Patch: Int](i: Int) -> Int:
    return PatchRecipe[Side, Patch].source_index(i)


def compare[Side: Int, Patch: Int]() raises:
    comptime count = Side * Side * 3
    var source = List[Float32](length=count, fill=1)
    var output = List[Float32](length=count, fill=0)
    var recipe = Float64.max
    var hand = Float64.max
    for _ in range(50):
        recipe = min(
            recipe, sample[recipe_index[Side, Patch], count](source, output)
        )
        hand = min(hand, sample[hand_index[Side, Patch], count](source, output))
    print(Side, "px, patch", Patch, "- recipe", recipe, "ns, hand", hand, "ns")


def main() raises:
    compare[64, 16]()
    compare[84, 14]()
