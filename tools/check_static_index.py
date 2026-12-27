"""Check static source indices against einops/NumPy and compile them for five GPUs."""

from __future__ import annotations

import json
import random
import re

import einops
import numpy as np
from _fixtures import append_case
from _support import (
    FIXTURES,
    MOJO,
    REPORTS,
    ROOT,
    reject,
    run,
    source_hash,
    write_report,
)

BATCH = 3

# operation, shape, pattern, axis lengths, axes removed by a reduction
CASES = [
    ("rearrange", [2, 3, 4], "a b c -> c a b", {}, ""),
    ("rearrange", [2, 3, 4], "a b c -> a b c", {}, ""),
    ("rearrange", [5], "a -> a", {}, ""),
    ("rearrange", [], "->", {}, ""),
    ("rearrange", [2, 3, 4, 2], "a ... z -> z ... a", {}, ""),
    ("rearrange", [6, 4], "(a b) c -> b c a", {"b": 3}, ""),
    ("rearrange", [2, 3, 4], "a b c -> (c a) b", {}, ""),
    ("rearrange", [2, 3, 4], "a b c -> (a b c)", {}, ""),
    ("rearrange", [8, 12, 3], "(gy y) (gx x) c -> gy gx (y x c)", {"y": 4, "x": 4}, ""),
    ("rearrange", [6, 9, 2], "(gy y) (gx x) c -> (gy gx) c y x", {"y": 2, "x": 3}, ""),
    ("rearrange", [4, 6, 3], "(gy gx) (y x c) p -> (gy y) (gx x) c p", {"gx": 2, "x": 3, "c": 1}, ""),
    ("rearrange", [1, 3, 1], "a b c -> c b a", {}, ""),
    ("rearrange", [1, 1], "a b -> (b a)", {}, ""),
    ("rearrange", [4, 5], "(a b) c -> c b a", {"b": 1}, ""),
    ("rearrange", [4, 5], "(a b) c -> c b a", {"b": 4}, ""),
    ("rearrange", [3, 1, 4], "a 1 c -> c 1 a", {}, ""),
    ("rearrange", [2, 0, 3], "a b c -> c b a", {}, ""),
    ("rearrange", [0], "a -> a", {}, ""),
    ("repeat", [2, 3], "a b -> b n a", {"n": 4}, ""),
    ("repeat", [2, 3], "a b -> (a n) (b m)", {"n": 2, "m": 3}, ""),
    ("repeat", [2, 3], "a b -> n a b", {"n": 2}, ""),
    ("repeat", [2, 3], "a b -> a b n", {"n": 1}, ""),
    ("repeat", [2, 3], "a b -> a n b", {"n": 0}, ""),
    ("repeat", [], "-> n", {"n": 5}, ""),
    ("reduce", [2, 3, 4], "a b c -> b", {}, "a c"),
    ("reduce", [2, 3, 4], "a b c -> c a", {}, "b"),
    ("reduce", [2, 3], "a b ->", {}, "a b"),
    ("reduce", [2, 3], "a b -> b a", {}, ""),
    ("reduce", [8, 12, 3], "(gy y) (gx x) c -> gy gx c", {"y": 4, "x": 4}, "y x"),
    ("reduce", [6, 2, 6], "(a b) c (d e) -> (d b)", {"b": 3, "e": 2}, "a c e"),
    ("reduce", [2, 1, 3], "a b c -> c", {}, "a b"),
    ("reduce", [2, 0, 3], "a b c -> c", {}, "a b"),
    ("reduce", [0, 3], "a b -> a", {}, "b"),
]  # fmt: skip


# pattern, axis lengths
CONTRACTIONS = [
    ("a k, k b -> a b", {"a": 2, "k": 3, "b": 4}),
    ("a k, b k -> b a", {"a": 2, "k": 3, "b": 4}),
    ("n a k, n k b -> n a b", {"n": 2, "a": 3, "k": 4, "b": 2}),
    ("n a k, k b -> n a b", {"n": 2, "a": 3, "k": 4, "b": 2}),
    ("a k l, l k b -> b a", {"a": 2, "k": 3, "l": 2, "b": 3}),
    ("a, b -> a b", {"a": 3, "b": 4}),
    ("a, a ->", {"a": 5}),
    ("a a -> a", {"a": 4}),
    ("a a, a b -> b", {"a": 3, "b": 2}),
    (", a -> a", {"a": 3}),
    ("a b, b c, c d -> a d", {"a": 2, "b": 3, "c": 2, "d": 3}),
    ("a k, k b -> a b", {"a": 1, "k": 1, "b": 4}),
    ("a k, k b -> a b", {"a": 2, "k": 0, "b": 3}),
    ("a k, k b -> a b", {"a": 0, "k": 2, "b": 3}),
]


def random_cases(count, seed=20261224):
    """Random axis orders over split inputs, with repeats and reductions."""
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        names = list("abcde"[: rng.randrange(1, 6)])
        sizes = {name: rng.choice((1, 1, 2, 3, 4)) for name in names}
        shape, left, lengths, at = [], [], {}, 0
        while at < len(names):
            group = names[at : at + rng.choice((1, 1, 2, 3))]
            at += len(group)
            shape.append(int(np.prod([sizes[name] for name in group])))
            left.append(" ".join(group) if len(group) == 1 else f"({' '.join(group)})")
            lengths.update({name: sizes[name] for name in group[1:]})
        operation = rng.choice(("rearrange", "repeat", "reduce"))
        output = names.copy()
        if operation == "repeat":
            output.append("n")
            lengths["n"] = rng.randrange(1, 4)
        elif operation == "reduce":
            output = [name for name in names if rng.randrange(2)]
        removed = " ".join(name for name in names if name not in output)
        rng.shuffle(output)
        if len(output) > 1 and rng.randrange(2):
            output[:2] = [f"({output[0]} {output[1]})"]
        pattern = " ".join(left) + " -> " + " ".join(output)
        cases.append((operation, shape, pattern, lengths, removed))
    return cases


def reference(operation, tensor, pattern, lengths, removed):
    """Source positions per output element; reductions add a trailing axis."""
    if operation == "repeat":
        return einops.repeat(tensor, pattern, **lengths).reshape(-1, 1)
    if operation == "reduce":
        # einops keeps the removed axes when they are named on the right side.
        wanted = einops.rearrange(tensor, f"{pattern} ({removed})", **lengths)
        return wanted.reshape(int(np.prod(wanted.shape[:-1])), wanted.shape[-1])
    return einops.rearrange(tensor, pattern, **lengths).reshape(-1, 1)


def operand_positions(pattern, lengths):
    """Index every operand with NumPy over output axes, then summed axes."""
    left, right = pattern.split("->")
    terms = [term.split() for term in left.split(",")]
    order = right.split()
    order += [name for name in dict.fromkeys(sum(terms, [])) if name not in order]
    grid = dict(zip(order, np.indices([lengths[name] for name in order]), strict=True))
    for term in terms:
        shape = [lengths[name] for name in term]
        operand = np.arange(int(np.prod(shape))).reshape(shape)
        if term:
            positions = operand[tuple(grid[name] for name in term)]
        else:
            positions = np.zeros([lengths[name] for name in order], dtype=int)
        yield operand.size, positions.reshape(-1)


def ints(values):
    return "[" + ", ".join(map(str, values)) + "]"


def length_forms(lengths):
    """Literal lengths and a lengths list must describe the same recipe."""
    literal = " ".join(f"{name}={size}" for name, size in lengths.items())
    forms = [f'axes="{literal}"']
    if lengths:
        names, sizes = " ".join(lengths), ints(lengths.values())
        forms.append(f'axes="{names}", lengths={sizes}')
    return forms


def index_fixture(cases):
    source = [
        "from std.collections import List, Span",
        "from static_index_checks import check_contraction, check_recipe",
    ]
    for number, (operation, shape, pattern, lengths, removed) in enumerate(cases):
        tensor = np.arange(int(np.prod(shape))).reshape(shape)
        stacked = np.arange(BATCH * tensor.size).reshape([BATCH, *shape])
        left, right = pattern.split("->")
        wanted = reference(operation, tensor, pattern, lengths, removed)
        batched = reference(
            operation, stacked, f"batch {left}-> batch {right}", lengths, removed
        )
        recipe = ", ".join([json.dumps(pattern), *map(str, shape)])
        recipe += f", operation=.{operation}"
        append_case(
            source,
            number,
            [
                f"var wanted: List[Int] = {ints(wanted.reshape(-1))}",
                f"var batched: List[Int] = {ints(batched.reshape(-1))}",
                *(
                    f"check_recipe[{recipe}, {form}](Span(wanted), Span(batched), {BATCH})"
                    for form in length_forms(lengths)
                ),
            ],
        )
    count = len(cases)
    for pattern, lengths in CONTRACTIONS:
        lines = []
        for operand, (size, wanted) in enumerate(operand_positions(pattern, lengths)):
            lines.append(f"var wanted{operand}: List[Int] = {ints(wanted)}")
            lines += [
                f'check_contraction["{pattern}", {operand}, {form}](Span(wanted{operand}), {size})'
                for form in length_forms(lengths)
            ]
        count = append_case(source, count, lines)
    source.append("\ndef main() raises:")
    source.extend(f"    case_{number}()" for number in range(count))
    return "\n".join(source) + "\n"


def instructions(target, assembly):
    """Count device instructions; Apple output is LLVM IR, not machine code."""
    lines = [line.strip() for line in assembly.splitlines()]
    if target.startswith("sm_"):
        return sum(
            line.endswith(";") and not line.startswith((".", "//")) for line in lines
        )
    if target.startswith("gfx"):
        pattern = r"(?!s_code_end)(s|v|ds|global|flat|scratch|buffer)_\w+"
        return sum(re.match(pattern, line) is not None for line in lines)
    body = re.search(r"^define .*?\{\n(.*?)^\}", assembly, re.DOTALL | re.MULTILINE)[1]
    return sum(
        bool(line.strip()) and not re.match(r"\s*(;|[\w.]+:)", line)
        for line in body.splitlines()
    )


def run_mojo(path, label, *arguments):
    include = ["-I", ROOT / "src", "-I", ROOT / "tests/reference"]
    return run([MOJO, "run", "--Werror", *include, path, *arguments], label)


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    cases = CASES + random_cases(40)
    fixture = FIXTURES / "static_index.mojo"
    fixture.write_text(index_fixture(cases))
    run_mojo(fixture, "static-index-references")
    print(
        f"PASS: {len(cases)} recipes match einops, {len(CONTRACTIONS)} contractions match NumPy",
        flush=True,
    )

    listing = run_mojo(
        ROOT / "tests/unit/static_index_kernels.mojo", "static-index-kernels", "--asm"
    )
    counts = {}
    for part in re.split(r"^===== ", listing, flags=re.MULTILINE)[1:]:
        header, assembly = part.split("\n", 1)
        target, kernel = header.split()
        counts.setdefault(kernel, {})[target] = instructions(target, assembly)
    targets = list(counts["recipe-64-16"])
    if len(targets) != 5 or not all(min(row.values()) > 0 for row in counts.values()):
        raise RuntimeError(f"Incomplete kernel listings: {counts}")
    print("Static instructions (apple-m4: LLVM IR)")
    print(f"{'kernel':16}" + "".join(f"{target:>10}" for target in targets))
    for kernel, row in counts.items():
        print(f"{kernel:16}" + "".join(f"{row[target]:10}" for target in targets))

    reject("reject_static_lengths.mojo", "Invalid static einops recipe")
    reject("reject_static_einsum.mojo", "Invalid static contraction")
    reject("reject_static_einsum_ellipsis.mojo", "Invalid static contraction")
    print("PASS: invalid static recipes and contractions are rejected", flush=True)
    write_report(
        REPORTS / "static-index-verification.json",
        {
            "status": "passed",
            "reference_recipes": len(cases),
            "reference_contractions": len(CONTRACTIONS),
            "einops": einops.__version__,
            "numpy": np.__version__,
            "instructions": counts,
            "hardware_execution": False,
            "source_sha256": source_hash("axisweave"),
        },
    )


if __name__ == "__main__":
    main()
