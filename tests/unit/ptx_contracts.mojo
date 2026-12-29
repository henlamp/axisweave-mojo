# SPDX-License-Identifier: MIT
"""Check emitted device assembly without a Python parser."""
from std.sys import argv
from std.testing import assert_true


def occurrences(text: String, needle: String) -> Int:
    var count = 0
    var start = 0
    while True:
        var index = text.find(needle, start)
        if not index:
            return count
        count += 1
        start = index.value() + needle.byte_length()


def main() raises:
    var args = argv()
    assert_true(
        len(args) >= 5, "PTX FILE TARGET MINIMUM MAXIMUM [REQUIRED_TOKEN...]"
    )
    var assembly: String
    with open(args[1], "r") as stream:
        assembly = stream.read()
    assert_true(".target " + args[2] in assembly, "wrong PTX target")
    var count = occurrences(assembly, ".entry ")
    var minimum = Int(args[3])
    var maximum = Int(args[4])
    assert_true(
        count >= minimum and (maximum < 0 or count <= maximum),
        String("unexpected device entry count: ", count),
    )
    for i in range(5, len(args)):
        assert_true(
            args[i] in assembly, "missing required PTX token: " + args[i]
        )
