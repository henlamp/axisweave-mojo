# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from std.collections import ImmSpan, List, Span
from std.testing import assert_equal, assert_true
from std.origin import ImmUntrackedOrigin, MutUntrackedOrigin
from axisweave.max_ops import max_matmul_into, max_einsum_into
from axisweave import einsum_plan


def main() raises:
    var a: List[Float32] = [1, 2, 3, 4, 5, 6]
    var b: List[Float32] = [7, 8, 9, 10, 11, 12]
    var c = List[Float32](length=4, fill=-1)
    max_matmul_into[2, 2, 3](ImmSpan(a), ImmSpan(b), Span(c))
    assert_equal(c, [Float32(58), 64, 139, 154])
    var shapes: List[List[Int]] = [[2, 3], [3, 2]]
    var recipe = einsum_plan(Span(shapes), "m k, k n -> m n")
    max_einsum_into(recipe, ImmSpan(a), ImmSpan(b), Span(c))
    assert_equal(c, [Float32(58), 64, 139, 154])
    var original = a.copy()
    var source = ImmSpan[Float32, ImmUntrackedOrigin](
        unsafe_ptr=a.unsafe_ptr()
        .as_imm()
        .unsafe_origin_cast[ImmUntrackedOrigin](),
        length=6,
    )
    var target = Span[Float32, MutUntrackedOrigin](
        unsafe_ptr=a.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
        length=4,
    )
    var rejected = False
    try:
        max_matmul_into[2, 2, 3](source, ImmSpan(b), target)
    except:
        rejected = True
    assert_true(rejected)
    assert_equal(a, original)
    print("PASS native MAX CPU matmul, exact extents and alias rejection")
