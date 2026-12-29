"""Must fail at compile time: seven elements cannot split into a*2."""
from axisweave import StaticRecipe


def main():
    print(StaticRecipe["(a b) -> a b", 7, axes="b=2"].output_size)
