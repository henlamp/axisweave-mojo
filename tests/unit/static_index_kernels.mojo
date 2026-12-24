"""Compile caller-owned kernels around StaticRecipe.source_index for every target.

Needs no GPU: _compile_code only generates device code. With --asm the listing is
printed, so tools/check_static_index.py can count instructions.
"""
from max.gpu import global_idx
from max.gpu.host.compile import _compile_code, get_gpu_target
from std.collections import Array
from std.memory import Pointer
from std.sys import argv
from std.testing import assert_equal, assert_false, assert_true
from axisweave import StaticRecipe
from static_index_checks import PatchRecipe, hand_index

comptime TARGETS: Array[StaticString, 5] = [
    "sm_86",
    "gfx942",
    "gfx1100",
    "gfx1201",
    "apple-m4",
]
comptime Buffer = Pointer[Float32, MutAnyOrigin]


def recipe_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    comptime Recipe = PatchRecipe[Side, Patch]
    var i = global_idx.x
    if i < Recipe.output_size:
        output[unsafe_offset=i] = source[unsafe_offset=Recipe.source_index(i)]


def hand_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    var i = global_idx.x
    if i < Side * Side * 3:
        output[unsafe_offset=i] = source[
            unsafe_offset=hand_index[Side, Patch](i)
        ]


def batched_kernel[
    Side: Int, Patch: Int
](source: Buffer, output: Buffer, batch: Int64):
    comptime Recipe = PatchRecipe[Side, Patch]
    var i = global_idx.x
    if i < Int(batch) * Recipe.output_size:
        output[unsafe_offset=i] = source[
            unsafe_offset=Recipe.batched_source_index(i)
        ]


def pooling_kernel[Side: Int, Patch: Int](source: Buffer, output: Buffer):
    comptime Recipe = StaticRecipe[
        "(gy y) (gx x) c -> gy gx c",
        Side,
        Side,
        3,
        operation=.reduce,
        axes="y x",
        lengths=[Patch, Patch],
    ]
    var i = global_idx.x
    if i < Recipe.output_size:
        var total = Float32(0)
        for r in range(Recipe.reduction_size):
            total += source[unsafe_offset=Recipe.source_index(i, r)]
        output[unsafe_offset=i] = total / Float32(Recipe.reduction_size)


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


def main() raises:
    var show = len(argv()) > 1 and argv()[1] == "--asm"
    check_layout[64, 16](show)
    check_layout[84, 14](show)
    if not show:
        print("PASS: custom index kernels compile for all targets")
