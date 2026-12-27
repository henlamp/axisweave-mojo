"""Must fail at compile time even when only comptime fields are read."""
from axisweave import StaticEinsum


def main():
    comptime Invalid = StaticEinsum["a k, k b -> a b", axes="a=2 b=3"]
    print(Invalid.output_size)
