"""Exact einops references for element-preserving buffers and borrowed views."""

from __future__ import annotations

import itertools
import json

import einops
import numpy as np
from _fixtures import append_case, borrowed
from _fixtures import typed_list as literal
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


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261010)
    source = [
        """from std.collections import Array, ImmSpan, List, Span
from buffer_references import check_exact_pack, check_exact_view
"""
    ]
    count = 0
    packing = 0
    views = 0

    def case(lines):
        nonlocal count
        count = append_case(source, count, lines)

    def values(shape, scalar):
        result = rng.integers(0, 2, size=shape).astype(
            np.uint64 if scalar == "UInt64" else np.bool_
        )
        if scalar == "UInt64" and result.size:
            result.reshape(-1)[0] = np.iinfo(np.uint64).max
        return result

    for scalar, before, after, trial in itertools.product(
        ("Bool", "Scalar[.bool]", "UInt64"), range(3), range(3), range(3)
    ):
        shapes = [[2] * before + mid + [3] * after for mid in ([], [trial], [2, trial])]
        tensors = [values(shape, scalar) for shape in shapes]
        pattern = " ".join(
            [*(f"p{i}" for i in range(before)), "*", *(f"s{i}" for i in range(after))]
        )
        packed, dimensions = einops.pack(tensors, pattern)
        restored = einops.unpack(packed, dimensions, pattern)
        case(
            [
                f"var shapes: List[List[Int]] = {shapes}",
                f"var inputs: List[List[{scalar}]] = ["
                + ",".join(literal(t.reshape(-1), scalar) for t in tensors)
                + "]",
                f"var wanted: List[{scalar}] = {literal(packed.reshape(-1), scalar)}",
                borrowed(scalar, 3),
                f"check_exact_pack(shapes, inputs, wanted, {json.dumps(pattern)}, {list(packed.shape)}, {json.dumps(dimensions)}, {[int(t.size) for t in restored]}, Span(operands))",
            ]
        )
        packing += 1

    patterns = [
        ([2, 3], "row col -> col row", "rearrange", {}),
        ([2, 6], "row (a b) -> b row a", "rearrange", {"b": 2}),
        ([], "->", "rearrange", {}),
        ([0, 3], "row col -> col row", "rearrange", {}),
        ([2], "row -> copies row", "repeat", {"copies": 3}),
        ([2], "row -> row copies", "repeat", {"copies": 0}),
    ]
    for scalar, (shape, pattern, operation, hints) in itertools.product(
        ("Bool", "Scalar[.bool]", "UInt64"), patterns
    ):
        tensor = values(shape, scalar)
        wanted = getattr(einops, operation)(tensor, pattern, **hints)
        axes = " ".join(f"{k}={v}" for k, v in hints.items())
        parameters = json.dumps(pattern) + "".join(", " + str(d) for d in shape)
        case(
            [
                f"var data: List[{scalar}] = {literal(tensor.reshape(-1), scalar)}",
                f"var wanted: List[{scalar}] = {literal(wanted.reshape(-1), scalar)}",
                f"check_exact_view[{scalar}, {parameters}, operation=.{operation}, axes={json.dumps(axes)}](data, wanted, {shape}, {hints}, {list(wanted.shape)})",
            ]
        )
        views += 1
    source.append("\ndef main() raises:")
    source.extend(f"    case_{i}()" for i in range(count))
    source.append(
        f'    print("PASS: {packing} exact buffer and {views} view references")'
    )
    fixture = FIXTURES / "element_buffers.mojo"
    fixture.write_text("\n".join(source))
    print(
        run(
            [
                MOJO,
                "run",
                "--Werror",
                "-I",
                ROOT / "src",
                "-I",
                ROOT / "tests/reference",
                fixture,
            ],
            "element-buffers",
            timeout=600,
        )
    )
    print(
        run(
            [
                MOJO,
                "run",
                "--Werror",
                "-I",
                ROOT / "src",
                ROOT / "tests/unit/buffer_contracts.mojo",
            ],
            "buffer-contracts",
        )
    )
    reject("reject_bool_view_lifetime.mojo", "cannot implicitly convert")
    reject("reject_bool_unpack_lifetime.mojo", "cannot implicitly convert")
    reject("reject_static_bool_view_lifetime.mojo", "cannot implicitly convert")
    write_report(
        REPORTS / "element-buffers-verification.json",
        {
            "packing_cases": packing,
            "view_cases": views,
            "element_types": ["Bool", "Scalar[.bool]", "UInt64"],
            "einops": einops.__version__,
            "numpy": np.__version__,
            "source_sha256": source_hash("axisweave"),
        },
    )


if __name__ == "__main__":
    main()
