"""Mojo source fragments shared by the independent reference tests."""

import math

import numpy as np


def float_literal(value):
    value = float(value)
    if math.isnan(value):
        return "(Float64(0) / Float64(0))"
    if math.isinf(value):
        return "(Float64(%s) / Float64(0))" % ("1" if value > 0 else "-1")
    return repr(value)


def mojo_list(values, element_type="Float64"):
    return (
        "["
        + ", ".join(
            str(int(v)) if element_type == "Int" else float_literal(v) for v in values
        )
        + "]"
    )


def typed_list(values, scalar):
    if scalar in {"Bool", "Scalar[.bool]"}:
        return "[" + ",".join("True" if x else "False" for x in values) + "]"
    if scalar in {"Int32", "Int64", "UInt32", "UInt64"}:
        return "[" + ",".join(str(int(x)) for x in values) + "]"
    return (
        "["
        + ",".join(
            f"({scalar}(0)/{scalar}(0))" if np.isnan(x) else repr(float(x))
            for x in values
        )
        + "]"
    )


def borrowed(scalar, count):
    return (
        f"var operands: Array[ImmSpan[{scalar}, origin_of(inputs[0])], {count}] = ["
        + ",".join(
            f"ImmSpan[{scalar}, origin_of(inputs[0])](inputs[{i}])"
            for i in range(count)
        )
        + "]"
    )


def append_case(source, count, lines):
    source.append(f"\ndef case_{count}() raises:")
    source.extend("    " + line for line in lines)
    return count + 1
