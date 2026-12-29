"""Require real GPU execution, independent NumPy fixtures and NVIDIA compilation."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import statistics
import warnings
from pathlib import Path

import einops
import numpy as np
from _support import (
    BUILD,
    FIXTURES,
    MOJO,
    REPORTS,
    ROOT,
    archive_reports,
    checked_module,
    reject,
    run,
    source_hash,
    verification_manifest,
    write_report,
)
from check_properties import corpus, encode


def transform_cases():
    cases = corpus(seed=20261015, count=384)
    rng = np.random.default_rng(20261015)
    for case in cases:
        if case[0] != "valid":
            continue
        storage = rng.normal(size=len(case[8])).astype(np.float32)
        if case[2] == "prod":
            storage = np.float32(1) + storage * np.float32(0.03)
        tensor = np.ndarray(
            tuple(case[4]),
            dtype=np.float32,
            buffer=storage,
            offset=case[7] * 4,
            strides=tuple(s * 4 for s in case[6]),
        )
        if case[1] == "reduce":
            expected = einops.reduce(tensor, case[3], case[2], **case[5])
        else:
            expected = getattr(einops, case[1])(tensor, case[3], **case[5])
        case[8] = storage
        case[10] = expected.reshape(-1)
    for size in (0, 1, 127, 128, 129, 255, 256, 257, 1025):
        source = rng.normal(size=size).astype(np.float32)
        cases.append(
            [
                "valid",
                "rearrange",
                "sum",
                "a -> a",
                [size],
                {},
                [1],
                0,
                source,
                [size],
                source.copy(),
                f"tail-{size}",
            ]
        )
    for kind in ("sum", "mean", "prod"):
        with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            expected = getattr(np, kind)(np.empty((3, 0), dtype=np.float32), axis=1)
        cases.append(
            [
                "valid",
                "reduce",
                kind,
                "a b -> a",
                [3, 0],
                {},
                [0, 1],
                0,
                np.empty(0, dtype=np.float32),
                [3],
                expected,
                f"empty-{kind}",
            ]
        )
    for kind in ("sum", "mean", "prod"):
        expected = [float("nan") if kind == "mean" else 1 if kind == "prod" else 0] * 4
        cases.append(
            [
                "valid",
                "reduce",
                kind,
                "a b -> a",
                [4, 0],
                {},
                [1073741824, 1],
                0,
                [],
                [4],
                expected,
                f"empty-large-stride-{kind}",
            ]
        )
    for kind in ("min", "max"):
        cases.append(
            [
                "invalid",
                "reduce",
                kind,
                "a b -> a",
                [3, 0],
                {},
                [0, 1],
                0,
                [],
                [3],
                [0, 0, 0],
                f"empty-{kind}",
            ]
        )
    return cases


def contraction_cases():
    rng = np.random.default_rng(20261016)
    definitions = [
        ([[2, 3], [3, 5]], "row k, k col -> row col"),
        ([[3], [5]], "row, col -> row col"),
        ([[], [2, 5]], ", row col -> row col"),
        ([[1, 3], [2, 3]], "batch k, batch k -> batch"),
        ([[2, 0], [0, 3]], "row k, k col -> row col"),
        ([[0, 3], [3, 4]], "row k, k col -> row col"),
        ([[2, 3], [2, 3]], "row k, row k -> k row"),
        ([[2, 3, 4], [1, 4, 5]], "... row k, ... k col -> ... row col"),
        ([[2, 3, 4], [4, 5]], "... row k, k col -> ... row col"),
        ([[2, 1, 3, 4], [5, 4, 2]], "... row k, ... k col -> ... row col"),
        ([[2, 3, 4, 5], [4, 5, 7]], "a b k l, k l c -> a b c"),
        ([[3, 2, 1, 4], [2, 1, 4, 5]], "a k l m, k l m b -> b a"),
        ([[2, 0, 3], [0, 3, 5]], "a k l, k l b -> a b"),
        ([[2, 1, 5], [1, 3, 5]], "a k l, k b l -> a b"),
        ([[2, 3], [3]], "a k, k ->"),
        ([[3, 3], [3]], "k k, k ->"),
        ([[2, 3, 3], [3]], "batch k k, k -> batch"),
        ([[], []], ", ->"),
    ]
    for _ in range(48):
        b, m, k, n = rng.integers(0, 9, size=4).tolist()
        definitions.append(([[b, m, k], [b, k, n]], "b m k, b k n -> b n m"))
    lines = []
    for shapes, pattern in definitions:
        inputs = [rng.normal(size=shape).astype(np.float32) for shape in shapes]
        wanted = einops.einsum(*inputs, pattern)
        fields = [pattern]
        fields.extend(",".join(map(str, shape)) for shape in shapes)
        fields.extend(
            ",".join(format(float(v), ".17g") for v in x.flat) for x in inputs
        )
        fields.append(",".join(map(str, wanted.shape)))
        fields.append(",".join(format(float(v), ".17g") for v in wanted.flat))
        lines.append("|".join(fields))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument(
        "--benchmark", action="store_true", help="Opt in to timed GPU workloads"
    )
    parser.add_argument(
        "--arch",
        action="append",
        help="GPU codegen target (e.g. sm_86 or gfx1100); repeat as needed",
    )
    parser.add_argument("--compiler-threads", type=int, default=1)
    parser.add_argument("--require-api", choices=("metal", "cuda", "hip"))
    parser.add_argument("--package-dir", help="Use installed/precompiled modules")
    parser.add_argument(
        "--cuda-blas-missing",
        action="store_true",
        help="Run only the missing-BLAS contract on a CUDA host without BLAS",
    )
    args = parser.parse_args()
    if args.compile_only and args.require_api:
        parser.error("--require-api needs hardware execution")
    if args.compiler_threads < 1:
        parser.error("--compiler-threads must be positive")
    if args.compile_only and args.benchmark:
        parser.error("--benchmark needs hardware execution")
    if any(
        not re.fullmatch(r"sm_[0-9]+|gfx[0-9a-z]+", arch) for arch in args.arch or []
    ):
        parser.error("--arch must be an NVIDIA (sm_86) or AMD (gfx1100) target")
    compiler_flags = ["--num-threads", str(args.compiler_threads)]
    verified = verification_manifest()
    FIXTURES.mkdir(parents=True, exist_ok=True)
    include = args.package_dir or ROOT / "src"
    if args.cuda_blas_missing:
        if args.compile_only or args.benchmark or args.require_api == "metal":
            parser.error("--cuda-blas-missing requires a CUDA runtime without BLAS")
        print(
            run(
                [
                    MOJO,
                    "run",
                    *compiler_flags,
                    "--Werror",
                    "-I",
                    include,
                    ROOT / "tests/integration/cuda_blas_missing.mojo",
                ],
                "cuda-blas-missing",
                timeout=120,
            )
        )
        return
    destination = REPORTS / "gpu-verification.json"
    archive_reports(destination, REPORTS / "gpu-benchmark.json")
    receipt = {"status": "running", "verified_inputs": verified}
    write_report(destination, receipt)
    try:
        check_gpu(args, compiler_flags, verified, include)
    except Exception as error:
        receipt.update(status="failed", error=str(error))
        write_report(destination, receipt)
        raise


def check_gpu(args, compiler_flags, verified, include):
    compiler = run([MOJO, "--version"], "gpu-version")
    module_build = checked_module(Path(include), compiler) if args.package_dir else None
    # One compiler path for every device variant; native code checks PTX.
    ptx_checker = BUILD / "ptx-contracts"
    run(
        [
            MOJO,
            "build",
            "--Werror",
            ROOT / "tests/unit/ptx_contracts.mojo",
            "-o",
            ptx_checker,
        ],
        "ptx-contracts-build",
    )
    specifications = (
        ("gpu_references", "gpu", "gpu-compile", 14, 14, "assembly_sha256", ()),
        (
            "gpu_float64",
            "gpu-float64",
            "gpu-float64-compile",
            17,
            -1,
            "float64_assembly_sha256",
            ("add.f64", "__gpu_selection__sele"),
        ),
        ("gpu_rows", "gpu-rows", "gpu-rows-compile", 3, 3, "row_assembly_sha256", ()),
        *(
            (name, name, name + "-compile", minimum, -1, name + "_assembly_sha256", ())
            for name, minimum in (
                ("gpu_mask", 9),
                ("max_matmul", 1),
                ("max_dispatch", 3),
                ("gpu_replay", 5),
                ("gpu_dynamic", 20),
                ("gpu_static_index", 5),
            )
        ),
    )
    nvidia = {}
    for arch in dict.fromkeys(args.arch or ("sm_80", "sm_86", "sm_90", "sm_120")):
        is_amd = arch.startswith("gfx")
        target_flag = f"amdgpu:{arch}" if is_amd else arch
        evidence = {
            "ptx_kernels": 14,
            "status": "compiled",
            "hardware_execution": False,
        }
        for name, stem, label, minimum, maximum, field, tokens in specifications:
            artifact = BUILD / f"{stem}-{arch}.s"
            folder = "reference" if name == "gpu_references" else "integration"
            if is_amd:
                for stale in BUILD.glob(f"{stem}-{arch}_*.amdgcn"):
                    stale.unlink()
            run(
                [
                    MOJO,
                    "build",
                    *compiler_flags,
                    "--Werror",
                    "--emit",
                    "asm",
                    "--target-accelerator",
                    target_flag,
                    "-I",
                    include,
                    "-I",
                    ROOT / "tests/reference",
                    ROOT / f"tests/{folder}/{name}.mojo",
                    "-o",
                    artifact,
                ],
                f"{label}-{arch}",
                timeout=600,
            )
            if is_amd:
                sidecars = sorted(BUILD.glob(f"{stem}-{arch}_*.amdgcn"))
                count = len(sidecars)
                if count < minimum or (maximum >= 0 and count > maximum):
                    raise RuntimeError(
                        f"Unexpected AMDGPU kernel count for {name} ({arch}): {count}"
                    )
                marker = f"amdhsa-unknown-{arch}"
                for sidecar in sidecars:
                    if marker not in sidecar.read_text():
                        raise RuntimeError(
                            f"Missing {marker} target marker in {sidecar.name}"
                        )
                evidence["amdgcn_kernels"] = evidence.get("amdgcn_kernels", 14)
            else:
                run(
                    [ptx_checker, artifact, arch, minimum, maximum, *tokens],
                    f"{stem}-ptx-{arch}",
                )
            evidence[field] = hashlib.sha256(artifact.read_bytes()).hexdigest()
        nvidia[arch] = evidence
    report = {
        "mojo": compiler,
        "platform": platform.platform(),
        "verified_inputs": verified,
        "source_sha256": source_hash("axisweave"),
        "nvidia": nvidia,
        "numpy": np.__version__,
        "einops": einops.__version__,
        "hardware_execution": False,
        "compiler_threads": args.compiler_threads,
        "benchmark_requested": args.benchmark,
    }
    if not args.compile_only:
        cases = transform_cases()
        transforms = FIXTURES / "gpu-transforms.txt"
        transforms.write_text("\n".join(encode(case) for case in cases) + "\n")
        contractions = contraction_cases()
        tensors = FIXTURES / "gpu-contractions.txt"
        tensors.write_text("\n".join(contractions) + "\n")
        executable = BUILD / "gpu-references"
        run(
            [
                MOJO,
                "build",
                *compiler_flags,
                "--Werror",
                "-I",
                include,
                "-I",
                ROOT / "tests/reference",
                ROOT / "tests/reference/gpu_references.mojo",
                "-o",
                executable,
            ],
            "gpu-references-build",
            timeout=600,
        )
        output = run(
            [executable, transforms, tensors], "gpu-references-run", timeout=600
        )
        print(output, flush=True)
        run(
            [
                MOJO,
                "run",
                *compiler_flags,
                "--Werror",
                "-I",
                include,
                ROOT / "tests/integration/gpu_rows.mojo",
            ],
            "gpu-rows-run",
            timeout=600,
        )
        report["indexed_rows"] = "native GPU contracts passed"
        for name in (
            "gpu_mask",
            "max_matmul",
            "max_dispatch",
            "gpu_replay",
            "gpu_dynamic",
            "gpu_static_index",
        ):
            result = run(
                [
                    MOJO,
                    "run",
                    *compiler_flags,
                    "--Werror",
                    "-I",
                    include,
                    "-I",
                    ROOT / "tests/reference",
                    ROOT / f"tests/integration/{name}.mojo",
                ],
                f"{name}-run",
                timeout=600,
            )
            print(result, flush=True)
            report[name] = "native GPU contracts passed"
        if (
            args.require_api
            and f"API: {args.require_api}" not in output.splitlines()[0]
        ):
            raise RuntimeError("The requested GPU backend was not executed")
        if "API: cuda" in output.splitlines()[0]:
            run(
                [
                    MOJO,
                    "run",
                    *compiler_flags,
                    "--Werror",
                    "-I",
                    include,
                    ROOT / "tests/integration/gpu_float64.mojo",
                ],
                "gpu-float64-cuda",
                timeout=600,
            )
            report["float64_cuda"] = "hardware precision contracts passed"
            report["cuda_devices"] = run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,compute_cap",
                    "--format=csv,noheader",
                ],
                "gpu-cuda-device",
            ).splitlines()
        report.update(
            {
                "hardware_execution": True,
                "device": output.splitlines()[0],
                "valid_transforms": sum(case[0] == "valid" for case in cases),
                "rejections": sum(case[0] == "invalid" for case in cases),
                "contractions": len(contractions),
                "fixtures_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (transforms, tensors)
                },
            }
        )
        application = run(
            [
                MOJO,
                "run",
                *compiler_flags,
                "--Werror",
                "-I",
                include,
                ROOT / "examples/gpu_sensor_features.mojo",
                "--values",
            ],
            "gpu-sensor-application",
            timeout=600,
        )
        image = (
            (np.arange(4 * 16 * 16 * 3) % 97 - 48).astype(np.float32) / 32
        ).reshape(4, 16, 16, 3)
        weights = ((np.arange(12 * 8) % 11 - 5).astype(np.float32) / 16).reshape(12, 8)
        patches = einops.rearrange(
            image,
            "batch (row ph) (col pw) channel -> (batch row col) (ph pw channel)",
            ph=2,
            pw=2,
        )
        wanted = np.einsum("ij,jk->ik", patches, weights, optimize=False).mean(axis=1)
        if not np.isfinite(wanted).all():
            raise RuntimeError("Non-finite independent sensor reference")
        np.testing.assert_allclose(
            json.loads(application)["values"], wanted, rtol=3e-5, atol=3e-5
        )
        report["sensor_pipeline"] = {
            "status": "passed",
            "numpy_outputs": len(wanted),
            "device_stages": 3,
        }
        for fixture in ("gpu_contracts",):
            print(
                run(
                    [
                        MOJO,
                        "run",
                        *compiler_flags,
                        "--Werror",
                        "-I",
                        include,
                        "-I",
                        ROOT / "tests/reference",
                        ROOT / "tests/integration" / f"{fixture}.mojo",
                    ],
                    fixture,
                    timeout=600,
                ),
                flush=True,
            )
    if not args.compile_only and args.benchmark:
        timings = json.loads(
            run(
                [
                    MOJO,
                    "run",
                    *compiler_flags,
                    "--Werror",
                    "-I",
                    include,
                    ROOT / "benchmarks/gpu_benchmark.mojo",
                ],
                "gpu-benchmark",
                timeout=600,
            )
        )
        timings.update(
            {
                "device": report["device"],
                "source_sha256": report["source_sha256"],
                "verified_inputs": verified,
                "allocation_and_compilation_timed": False,
                "status": "passed",
            }
        )
        timings["median_seconds"] = {
            key: statistics.median(timings[key])
            for key in (
                "cpu_seconds",
                "gpu_resident_seconds",
                "gpu_with_transfers_seconds",
            )
        }
        write_report(REPORTS / "gpu-benchmark.json", timings)
        print("Transpose median seconds:", timings["median_seconds"], flush=True)
    reject(
        "reject_gpu_float64.mojo",
        ("DeviceBuffer[.float64]", "DeviceBuffer[.float32]"),
        include=Path(include),
        compiler_flags=compiler_flags,
    )
    report["float64_device_input"] = "rejected by type checker"
    reject(
        "reject_gpu_shape_lifetime.mojo",
        "origin",
        include=Path(include),
        compiler_flags=compiler_flags,
    )
    report["shape_lifetime"] = "rejected by type checker"
    if args.package_dir:
        if checked_module(Path(include), compiler) != module_build:
            raise RuntimeError("Compiled module changed during GPU verification")
        report["module_build"] = module_build
        report["compiled_module_sha256"] = module_build["package_sha256"]
    if verified != verification_manifest():
        raise RuntimeError("GPU inputs changed during verification")
    report["status"] = "passed"
    destination = REPORTS / "gpu-verification.json"
    write_report(destination, report)
    print(f"GPU report: {destination}")


if __name__ == "__main__":
    main()
