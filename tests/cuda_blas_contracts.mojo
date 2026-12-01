# SPDX-FileCopyrightText: 2026 henlamp
# SPDX-License-Identifier: MIT
from std.sys import CompilationTarget
from std.testing import assert_true
from axisweave._cuda_blas import _open_checked


def main() raises:
    var missing = False
    try:
        _ = _open_checked(
            [String("libaxisweave_nonexistent.so")], [String("getpid")]
        )
    except e:
        missing = "unavailable" in String(e)
    assert_true(missing)
    comptime library = "/usr/lib/libSystem.B.dylib" if CompilationTarget.is_macos() else "libc.so.6"
    _ = _open_checked([String(library)], [String("getpid")])
    var bad_symbol = False
    try:
        _ = _open_checked(
            [String(library)], [String("axisweave_missing_symbol")]
        )
    except e:
        bad_symbol = "symbol missing" in String(e)
    assert_true(bad_symbol)
