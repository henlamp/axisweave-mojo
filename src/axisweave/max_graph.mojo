# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""MAX graph extension for bounded device-generated row selection."""
import extensibility
from extensibility import InputTensor, OutputTensor, foreach
from max.gpu.host import DeviceContext
from std.utils.coord import Coord


@extensibility.register("axisweave_masked_affine_gather")
struct MaskedAffineGather:
    """Fuse indexed gather and per-column affine normalization in MAX graphs."""

    @staticmethod
    def execute[
        target: StaticString
    ](
        output: OutputTensor[dtype=DType.float32, rank=2, ...],
        source: InputTensor[dtype=DType.float32, rank=2, ...],
        indices: InputTensor[dtype=DType.int32, rank=1, ...],
        count: InputTensor[dtype=DType.int32, rank=1, ...],
        scale: InputTensor[dtype=DType.float32, rank=1, ...],
        bias: InputTensor[dtype=DType.float32, rank=1, ...],
        ctx: DeviceContext,
    ) raises:
        """Gather a bounded prefix; invalid/unselected rows produce zero."""
        var capacity = output.shape()[0]
        var columns = output.shape()[1]
        var rows = source.shape()[0]
        if (
            source.shape()[1] != columns
            or indices.shape()[0] != capacity
            or count.shape()[0] != 1
            or scale.shape()[0] != columns
            or bias.shape()[0] != columns
        ):
            raise Error("Masked affine tensor shapes disagree")

        @inline(.always)
        def body[width: Int](idx: Coord) {var} -> SIMD[DType.float32, width]:
            comptime assert width == 1
            var row = Int(idx[0])
            var col = Int(idx[1])
            var selected_count = Int(count.load[1](Coord(0)))
            if (
                selected_count < 0
                or selected_count > capacity
                or row >= selected_count
            ):
                return 0
            var selected = Int(indices.load[1](Coord(row)))
            if selected < 0 or selected >= rows:
                return 0
            return source.load[1](Coord(selected, col)) * scale.load[1](
                Coord(col)
            ) + bias.load[1](Coord(col))

        foreach[target=target, simd_width=1](body, output, ctx)
