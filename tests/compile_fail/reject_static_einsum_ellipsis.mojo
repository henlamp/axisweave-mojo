"""Must fail at compile time: StaticEinsum does not support ellipsis."""
from axisweave import StaticEinsum


def main():
    comptime Invalid = StaticEinsum["... a -> ... a", axes="...=2 a=3"]
    print(Invalid.output_size)
