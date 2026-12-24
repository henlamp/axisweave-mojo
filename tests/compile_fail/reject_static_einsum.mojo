"""Must fail at compile time: axis k has no length."""
from axisweave import StaticEinsum


def main():
    comptime Invalid = StaticEinsum["a k, k b -> a b", axes="a=2 b=3"]
    print(Invalid.source_index[0](0))
