"""Must fail at compile time: two bare axis names but only one length."""
from axisweave import StaticRecipe


def main():
    var invalid = StaticRecipe[
        "(a b) (c d) -> a b c d", 4, 6, axes="b d", lengths=[2]
    ]()
    print(invalid.output_size)
