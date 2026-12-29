from std.origin import MutUntrackedOrigin
from std.collections import Array, List, Span

def dangling() -> Array[Span[mut=True, Float32, MutUntrackedOrigin], 1]:
    var data: List[Float32] = [1,2,3]
    var outputs: Array[type_of(Span(data)), 1] = [Span(data)]
    return outputs

def main():
    _ = dangling()
