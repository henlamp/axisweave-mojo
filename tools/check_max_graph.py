"""Optional full-MAX runtime check of the registered fused gather operator."""

import argparse
from pathlib import Path

import numpy as np
from max.driver import CPU, Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

ROOT = Path(__file__).resolve().parents[1]


def check(device, extension):
    ref = DeviceRef.from_device(device)
    input_types = [
        TensorType(dtype, shape, ref)
        for dtype, shape in [
            (DType.float32, (4, 3)),
            (DType.int32, (4,)),
            (DType.int32, (1,)),
            (DType.float32, (3,)),
            (DType.float32, (3,)),
        ]
    ]
    with Graph(
        "axisweave_masked_affine",
        input_types=input_types,
        custom_extensions=[extension],
    ) as graph:
        y = ops.custom(
            "axisweave_masked_affine_gather",
            device=ref,
            values=[value.tensor for value in graph.inputs],
            out_types=[TensorType(DType.float32, (4, 3), ref)],
        )[0].tensor
        graph.output(y)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    x = np.arange(12, dtype=np.float32).reshape(4, 3)
    scale = np.array([2, 3, 4], dtype=np.float32)
    bias = np.array([1, -1, 0], dtype=np.float32)
    for indices, count in [
        ([3, 1, -1, 0], 3),
        ([0, 2, 3, 1], 4),
        ([8, 0, 1, 2], 1),
        ([0, 0, 0, 0], 5),
        ([0, 0, 0, 0], 0),
    ]:
        inputs = [
            x,
            np.array(indices, dtype=np.int32),
            np.array([count], dtype=np.int32),
            scale,
            bias,
        ]
        actual = (
            model.execute(*(Buffer.from_numpy(value).to(device) for value in inputs))[0]
            .to(CPU())
            .to_numpy()
        )
        expected = np.zeros_like(x)
        if 0 <= count <= 4:
            for row, selected in enumerate(indices[:count]):
                if 0 <= selected < len(x):
                    expected[row] = x[selected] * scale + bias
        np.testing.assert_array_equal(actual, expected)
    print(f"PASS MAX Graph fused gather on {device}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--extension", type=Path, default=ROOT / "src/axisweave")
    args = parser.parse_args()
    check(CPU(), args.extension)
    if accelerator_count():
        check(Accelerator(), args.extension)
