# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
"""Check MAX 26.7's CUDA BLAS dependencies before invoking its kernels."""
from std.ffi import OwnedDLHandle, _Global
from std.collections import Optional
from max.gpu.host import DeviceContext


def _library_paths(stem: String) -> List[String]:
    # Match the pinned MAX loader's order (including its CUDA toolkit fallback).
    return [
        String(stem, ".so.13"),
        String("/usr/local/cuda-13.1/lib64/", stem, ".so.13"),
        String("/usr/local/cuda-13.0/lib64/", stem, ".so.13"),
        String("/usr/local/cuda/lib64/", stem, ".so.13"),
        String(stem, ".so.12"),
        String("/usr/local/cuda-12.8/lib64/", stem, ".so.12"),
        String("/usr/local/cuda/lib64/", stem, ".so.12"),
    ]


def _open_checked(
    paths: List[String], symbols: List[String]
) raises -> OwnedDLHandle:
    for path in paths:
        var library: OwnedDLHandle
        try:
            library = OwnedDLHandle(path)
        except:
            continue
        # MAX selects the first loadable library, so do not skip a broken one.
        for symbol in symbols:
            if not library.check_symbol(symbol):
                raise Error(
                    String("CUDA BLAS symbol missing: ", symbol, " in ", path)
                )
        return library^
    raise Error(String("CUDA BLAS library unavailable: ", paths[0]))


@fieldwise_init
struct _BlasRuntime(Movable):
    var blas: Optional[OwnedDLHandle]
    var blaslt: Optional[OwnedDLHandle]
    var error: String


def _load_runtime() -> _BlasRuntime:
    try:
        var blas = _open_checked(
            _library_paths("libcublas"),
            [
                String("cublasCreate_v2"),
                String("cublasDestroy_v2"),
                String("cublasSetStream_v2"),
                String("cublasGemmEx"),
                String("cublasSgemm_v2"),
            ],
        )
        var blaslt = _open_checked(
            _library_paths("libcublasLt"),
            [
                String("cublasLtCreate"),
                String("cublasLtDestroy"),
                String("cublasLtMatmul"),
                String("cublasLtMatmulDescCreate"),
                String("cublasLtMatrixLayoutCreate"),
                String("cublasLtMatmulAlgoGetHeuristic"),
            ],
        )
        return _BlasRuntime(Optional(blas^), Optional(blaslt^), "")
    except e:
        return _BlasRuntime(None, None, String(e))


# The compiler is pinned; use the same one-time process-global facility as MAX.
# No mutable access after initialization; handles remain loaded for the process.
comptime _CUDA_BLAS = _Global["axisweave_cuda_blas_26_7", _load_runtime]


def _require_cuda_blas(ctx: DeviceContext) raises:
    if ctx.api() != "cuda":
        return
    var runtime = _CUDA_BLAS.get_or_create_ptr()
    if runtime[].error.byte_length():
        raise Error(
            String(
                runtime[].error,
                "; install compatible cuBLAS and restart the process",
            )
        )
