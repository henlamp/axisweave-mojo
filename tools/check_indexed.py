"""Compare indexed row operations with independent NumPy fixtures."""

import numpy as np
from _support import BUILD, MOJO, ROOT, run


def literal(values):
    return "[" + ", ".join(map(str, np.asarray(values).reshape(-1).tolist())) + "]"


def main():
    rng = np.random.default_rng(21020)
    lines = [
        "from std.collections import ImmSpan, List, Span",
        "from std.testing import assert_equal, assert_true",
        "from axisweave import gather_rows, scatter_rows_into, masked_rows, segment_sum",
        "def main() raises:",
    ]
    for case in range(64):
        rows, width = int(rng.integers(1, 10)), int(rng.integers(1, 7))
        values = (
            rng.integers(-20, 21, size=(rows, width))
            if case < 32
            else rng.normal(size=(rows, width))
            * np.power(10.0, rng.integers(-12, 13, size=(rows, width)))
        )
        indices = rng.integers(0, rows, size=rows)
        mask = rng.integers(0, 2, size=rows).astype(bool)
        offsets = np.sort(np.r_[0, rng.integers(0, rows + 1, size=4), rows])
        scattered = np.full_like(values, -999)
        for source, target in enumerate(indices):
            scattered[target] = values[source]
        sums = np.stack(
            [
                values[a:b].sum(axis=0)
                for a, b in zip(offsets[:-1], offsets[1:], strict=True)
            ]
        )
        for name, data, dtype in (
            ("v", values, "Float64"),
            ("i", indices, "Int"),
            ("m", mask, "Bool"),
            ("o", offsets, "Int"),
            ("g", values[indices], "Float64"),
            ("s", scattered, "Float64"),
            ("k", values[mask], "Float64"),
            ("r", sums, "Float64"),
        ):
            lines.append(f"    var {name}{case}: List[{dtype}] = {literal(data)}")
        tolerance = 1e-14 * (1 + np.abs(values).sum(axis=0))
        lines += [
            f"    var d{case} = List[Float64](length={rows * width}, fill=-999)",
            f"    assert_equal(gather_rows(ImmSpan(v{case}), ImmSpan(i{case}), {width}), g{case})",
            f"    scatter_rows_into(ImmSpan(v{case}), ImmSpan(i{case}), {width}, Span(d{case}))",
            f"    assert_equal(d{case}, s{case})",
            f"    assert_equal(masked_rows(ImmSpan(v{case}), ImmSpan(m{case}), {width}), k{case})",
            f"    var sums{case} = segment_sum(ImmSpan(v{case}), ImmSpan(o{case}), {width})",
            f"    var tolerance{case}: List[Float64] = {literal(tolerance)}",
            f"    for j in range(len(r{case})):",
            f"        assert_true(abs(sums{case}[j] - r{case}[j]) <= tolerance{case}[j % {width}])",
        ]
    source = BUILD / "indexed-oracle.mojo"
    source.write_text("\n".join(lines) + "\n")
    run([MOJO, "run", "--Werror", "-I", ROOT / "src", source], "indexed-numpy")
    print("PASS: 256 independent NumPy indexed-row references")


if __name__ == "__main__":
    main()
