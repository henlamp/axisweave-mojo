# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""MAX graph extension for bounded device-generated row selection."""
import extensibility
from extensibility import Input, Output, Tensor, TileTensorable, foreach
from max.gpu.host import DeviceContext
from std.utils.coord import Coord


@extensibility.register("axisweave_masked_affine_gather")
struct MaskedAffineGather:
    """Fuse indexed gather and per-column affine normalization in MAX graphs."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        source: Some[Input & Tensor],
        indices: Some[Input & Tensor],
        count: Some[Input & Tensor],
        scale: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Gather a bounded prefix; invalid/unselected rows produce zero."""
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(source), TileTensorable)
        comptime assert conforms_to(type_of(indices), TileTensorable)
        comptime assert conforms_to(type_of(count), TileTensorable)
        comptime assert conforms_to(type_of(scale), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert (
            type_of(output).dtype == DType.float32 and type_of(output).rank == 2
        )
        comptime assert (
            type_of(source).dtype == DType.float32 and type_of(source).rank == 2
        )
        comptime assert (
            type_of(indices).dtype == DType.int32 and type_of(indices).rank == 1
        )
        comptime assert (
            type_of(count).dtype == DType.int32 and type_of(count).rank == 1
        )
        comptime assert (
            type_of(scale).dtype == DType.float32 and type_of(scale).rank == 1
        )
        comptime assert (
            type_of(bias).dtype == DType.float32 and type_of(bias).rank == 1
        )
        var capacity = Int(output.shape()[0])
        var columns = Int(output.shape()[1])
        var rows = Int(source.shape()[0])
        if (
            Int(source.shape()[1]) != columns
            or Int(indices.shape()[0]) != capacity
            or Int(count.shape()[0]) != 1
            or Int(scale.shape()[0]) != columns
            or Int(bias.shape()[0]) != columns
        ):
            raise Error("Masked affine tensor shapes disagree")
        comptime out_dtype = type_of(output).dtype
        var source_tile = source.to_tile_tensor[DType.float32]().as_imm()
        var indices_tile = indices.to_tile_tensor[DType.int32]().as_imm()
        var count_tile = count.to_tile_tensor[DType.int32]().as_imm()
        var scale_tile = scale.to_tile_tensor[DType.float32]().as_imm()
        var bias_tile = bias.to_tile_tensor[DType.float32]().as_imm()

        @inline(.always)
        def body[width: Int](idx: Coord) {var} -> SIMD[out_dtype, width]:
            comptime assert width == 1
            var row = Int(idx[0])
            var col = Int(idx[1])
            var selected_count = Int(count_tile.load[width=1](Coord(0)))
            if (
                selected_count < 0
                or selected_count > capacity
                or row >= selected_count
            ):
                return 0
            var selected = Int(indices_tile.load[width=1](Coord(row)))
            if selected < 0 or selected >= rows:
                return 0
            var value = source_tile.load[width=1](
                Coord(selected, col)
            ) * scale_tile.load[width=1](Coord(col)) + bias_tile.load[width=1](
                Coord(col)
            )
            return value.cast[out_dtype]()

        foreach[simd_width=1](body, output, ctx)
