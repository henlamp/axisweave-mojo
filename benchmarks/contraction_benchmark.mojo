"""CPU time of prepared two-operand contractions for common layouts."""
from std.benchmark import keep
from std.collections import List, Span
from std.time import perf_counter_ns
from axisweave import einsum_plan


def sample(pattern: String, left: List[Int], right: List[Int]) raises:
    var shapes: List[List[Int]] = [left.copy(), right.copy()]
    var recipe = einsum_plan(Span(shapes), pattern)
    var inputs = List[List[Float32]]()
    for shape in shapes:
        var size = 1
        for length in shape:
            size *= length
        inputs.append(List[Float32](length=size, fill=0.5))
    var output = recipe.execute(Span(inputs))
    var best = Float64.max
    for _ in range(20):
        var start = perf_counter_ns()
        recipe.execute_into(Span(inputs), Span(output))
        keep(output[0])
        best = min(best, Float64(perf_counter_ns() - start))
    print(pattern, left, right, best / 1000, "us")


def main() raises:
    sample("a k, k b -> a b", [64, 64], [64, 64])
    sample("a k, k b -> a b", [256, 256], [256, 256])
    sample("a k, k b -> a b", [200, 300], [300, 37])
    sample("a k, b k -> a b", [128, 128], [128, 128])
    sample("n a k, n k b -> n a b", [8, 64, 64], [8, 64, 64])
    sample("a k l, k l b -> a b", [32, 16, 16], [16, 16, 64])
    sample("a, a ->", [65536], [65536])
