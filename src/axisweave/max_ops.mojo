# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Explicit MAX-backed dense operations using borrowed TileTensor layouts."""
from layout import TileTensor, row_major
from linalg.matmul import matmul
from max.gpu.host import DeviceBuffer, DeviceContext
from std.collections import ImmSpan, Span, Optional
from ._buffers import _require_disjoint
from .gpu import (
    _require_context,
    _require_disjoint as _require_device_disjoint,
    _require_gpu,
    DeviceEinsum,
)
from .indexed import _row_extent
from .contraction import EinsumRecipe
from ._sources import _PairSources
from .pattern import _product
from ._cuda_blas import _require_cuda_blas


def _dense_shape(recipe: EinsumRecipe) -> Tuple[Int, Int, Int]:
    # Sizes use output-axis order followed by reduction axes. Require exact
    # canonical strides and storage, not just compatible element counts.
    if (
        len(recipe._shapes) != 2
        or recipe._output_rank != 2
        or len(recipe._sizes) != 3
    ):
        return (0, 0, 0)
    var m = recipe._sizes[0]
    var n = recipe._sizes[1]
    var k = recipe._sizes[2]
    if (
        min(m, n, k) <= 0
        or len(recipe._shapes[0]) != 2
        or len(recipe._shapes[1]) != 2
    ):
        return (0, 0, 0)
    if (
        recipe._shapes[0][0] != m
        or recipe._shapes[0][1] != k
        or recipe._shapes[1][0] != k
        or recipe._shapes[1][1] != n
    ):
        return (0, 0, 0)
    if (
        recipe._strides[0][0] != k
        or recipe._strides[0][1] != 0
        or recipe._strides[0][2] != 1
    ):
        return (0, 0, 0)
    if (
        recipe._strides[1][0] != 0
        or recipe._strides[1][1] != 1
        or recipe._strides[1][2] != n
    ):
        return (0, 0, 0)
    return (m, n, k)


def max_einsum_into(
    recipe: EinsumRecipe,
    a: ImmSpan[Float32, _],
    b: ImmSpan[Float32, _],
    c: Span[mut=True, Float32, _],
) raises:
    """Choose MAX CPU matmul for a canonical named-axis contraction, otherwise generic execution.
    """
    var sources = _PairSources(a, b)
    var extent = recipe._validate(sources)
    if len(c) != extent[0]:
        raise Error("Contraction destination extent disagrees")
    _require_disjoint(a, c)
    _require_disjoint(b, c)
    var shape = _dense_shape(recipe)
    if shape[0] == 0:
        recipe._execute_into(sources, c)
    else:
        var ta = TileTensor(a, row_major(shape[0], shape[2]))
        var tb = TileTensor(b, row_major(shape[2], shape[1]))
        var tc = TileTensor(c, row_major(shape[0], shape[1]))
        matmul[target="cpu"](tc, ta, tb)


struct MaxDeviceEinsum(Movable):
    """Select MAX GPU dense matmul or the general native contraction at setup.

    This explicit API permits MAX's backend-default multiply precision. Generic
    contractions preserve the established DeviceEinsum API and behavior.
    """

    var _ctx: DeviceContext
    var _shape: Tuple[Int, Int, Int]
    var _recipe: EinsumRecipe
    var _generic: Optional[DeviceEinsum]
    var _count: Int

    def __init__(out self, ctx: DeviceContext, recipe: EinsumRecipe) raises:
        """Validate once and choose a kernel without uploading unused dense metadata.
        """
        _require_gpu[.float32](ctx)
        self._ctx = ctx
        self._count = recipe._extents()[0]
        if len(recipe._shapes) != 2:
            raise Error("GPU contractions require two operands")
        self._shape = _dense_shape(recipe)
        self._recipe = recipe.copy()
        self._generic = None
        if self._shape[0] == 0:
            self._generic = DeviceEinsum(ctx, recipe)
        else:
            _require_cuda_blas(ctx)

    def backend(self) -> String:
        """Report the selected implementation."""
        return "generic" if self._generic else "max_matmul"

    def output_shape(self) -> Span[Int, origin_of(self._recipe._sizes)]:
        """Borrow the output shape in named-axis order."""
        return self._recipe.output_shape()

    def execute_into(
        self,
        a: DeviceBuffer[.float32],
        b: DeviceBuffer[.float32],
        mut c: DeviceBuffer[.float32],
    ) raises:
        """Enqueue the selected kernel into an exact-size, disjoint output."""
        if self._generic:
            self._generic.value().execute_into(a, b, c)
            return
        _require_context(self._ctx, a)
        _require_context(self._ctx, b)
        _require_context(self._ctx, c)
        var m = self._shape[0]
        var n = self._shape[1]
        var k = self._shape[2]
        if (
            len(a) != _row_extent(m, k)
            or len(b) != _row_extent(k, n)
            or len(c) != self._count
        ):
            raise Error("MAX contraction extent mismatch")
        _require_device_disjoint(a, c)
        _require_device_disjoint(b, c)
        var ta = TileTensor(a, row_major(m, k))
        var tb = TileTensor(b, row_major(k, n))
        var tc = TileTensor(c, row_major(m, n))
        matmul[target="gpu"](tc, ta, tb, self._ctx)


def _validate[m: Int, n: Int, k: Int](a: Int, b: Int, c: Int) raises:
    if (
        a != _row_extent(m, k)
        or b != _row_extent(k, n)
        or c != _row_extent(m, n)
    ):
        raise Error("MAX matmul extent mismatch")


def max_matmul_into[
    m: Int, n: Int, k: Int
](
    a: ImmSpan[Float32, _],
    b: ImmSpan[Float32, _],
    c: Span[mut=True, Float32, _],
) raises:
    """Compute row-major C[m,n] = A[m,k] @ B[k,n] with MAX CPU kernels."""
    comptime assert (
        m > 0 and n > 0 and k > 0
    ), "MAX matmul requires positive dimensions"
    _validate[m, n, k](len(a), len(b), len(c))
    _require_disjoint(a, c)
    _require_disjoint(b, c)
    var ta = TileTensor(a, row_major[m, k]())
    var tb = TileTensor(b, row_major[k, n]())
    var tc = TileTensor(c, row_major[m, n]())
    matmul[target="cpu"](tc, ta, tb)


def max_matmul_into[
    m: Int, n: Int, k: Int
](
    ctx: DeviceContext,
    a: DeviceBuffer[.float32],
    b: DeviceBuffer[.float32],
    mut c: DeviceBuffer[.float32],
) raises:
    """Enqueue row-major matmul using MAX's backend-specific GPU math policy.

    This opt-in path permits the SDK's default multiply precision; it does not
    replace Axisweave's generic contraction or silently move data to the host.
    """
    comptime assert (
        m > 0 and n > 0 and k > 0
    ), "MAX matmul requires positive dimensions"
    _require_gpu[.float32](ctx)
    _require_context(ctx, a)
    _require_context(ctx, b)
    _require_context(ctx, c)
    _validate[m, n, k](len(a), len(b), len(c))
    _require_device_disjoint(a, c)
    _require_device_disjoint(b, c)
    _require_cuda_blas(ctx)
    var ta = TileTensor(a, row_major[m, k]())
    var tb = TileTensor(b, row_major[k, n]())
    var tc = TileTensor(c, row_major[m, n]())
    matmul[target="gpu"](tc, ta, tb, ctx)
