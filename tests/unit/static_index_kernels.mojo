"""Compile caller-owned kernels around static source indices for every target.

Needs no GPU: _compile_code only generates device code. With --asm the listing is
printed, so tools/check_static_index.py can count instructions.
"""
from max.gpu.host.compile import _compile_code, get_gpu_target
from std.collections import Array
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true
from index_kernels import (
    batched_kernel,
    hand_kernel,
    hand_matmul_kernel,
    matmul_kernel,
    pooling_kernel,
    recipe_kernel,
)
from static_index_checks import PatchRecipe, hand_index

comptime TARGETS: Array[StaticString, 5] = [
    "sm_86",
    "gfx942",
    "gfx1100",
    "gfx1201",
    "apple-m4",
]


def check[
    Kernel: TrivialRegisterPassable, //, kernel: Kernel, target: StaticString
](label: String, show: Bool) raises:
    var assembly = String(
        _compile_code[kernel, target=get_gpu_target[target]()]().asm
    )
    var name = String(target)
    var marker = String(".visible .entry")
    if name.startswith("gfx"):
        marker = "amdhsa-unknown-" + name
    elif name.startswith("apple"):
        marker = "air64-apple"
    assert_true(marker in assembly, label + " has no device entry: " + name)
    # Index math must inline completely: no allocator, no calls, no traps.
    for token in ["malloc", "KGEN_", "call.uni", "s_swappc", "llvm.trap"]:
        assert_false(String(token) in assembly, label + " calls " + token)
    if show:
        print("=====", name, label)
        print(assembly)


def check_layout[Side: Int, Patch: Int](show: Bool) raises:
    for i in range(Side * Side * 3):
        assert_equal(
            PatchRecipe[Side, Patch].source_index(i), hand_index[Side, Patch](i)
        )
    var size = String("-", Side, "-", Patch)
    comptime for t in range(len(TARGETS)):
        comptime target = TARGETS[t]
        check[recipe_kernel[Side, Patch], target]("recipe" + size, show)
        check[hand_kernel[Side, Patch], target]("hand" + size, show)
        check[batched_kernel[Side, Patch], target]("batched" + size, show)
        check[pooling_kernel[Side, Patch], target]("pooling" + size, show)


def check_matmul(show: Bool) raises:
    comptime for t in range(len(TARGETS)):
        comptime target = TARGETS[t]
        check[matmul_kernel[48, 32, 20], target]("matmul-48-32-20", show)
        check[hand_matmul_kernel[48, 32, 20], target]("handmul-48-32-20", show)


def main() raises:
    var show = len(argv()) > 1 and argv()[1] == "--asm"
    check_layout[64, 16](show)
    check_layout[84, 14](show)
    check_matmul(show)
    if not show:
        print("PASS: custom index kernels compile for all targets")
