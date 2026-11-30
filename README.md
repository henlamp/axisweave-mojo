# Axisweave

[![CodeQL](https://github.com/henlamp/axisweave-mojo/actions/workflows/codeql.yml/badge.svg)](https://github.com/henlamp/axisweave-mojo/actions/workflows/codeql.yml)

Named-axis tensor operations in native Mojo: rearrange, repeat, reduce,
pack/unpack and contract. Borrowed views reorder indexing without copying.

## Install

With [Pixi](https://pixi.sh):

```sh
pixi init my-project
cd my-project
pixi workspace channel add https://repo.prefix.dev/modular-community https://conda.modular.com/max
pixi add axisweave-mojo
```

Save as `example.mojo`, then run `pixi run mojo run example.mojo`:

```mojo
from std.collections import ImmSpan, List
from axisweave import StaticRecipe

def main() raises:
    var values: List[Float32] = [0, 1, 2, 3, 4, 5]
    var transposed = StaticRecipe["row column -> column row", 2, 3]().view(
        ImmSpan(values)
    )
    print(transposed.materialize())  # [0, 3, 1, 4, 2, 5]
```

Published 0.1.0 packages use Mojo 1.1.0 on macOS ARM64. Development 0.2.0 targets
Mojo 1.2.0, MAX Core 26.7.0 and Linux x86-64 alongside macOS ARM64.
Development adds indexed selection, scatter and segmented sums on CPU and GPU.
Device masks stay on-device; MAX TileTensor matmul is opt-in.
Float32 targets Metal and CUDA; CUDA Float64 awaits native qualification.
Float64 on Apple uses the CPU.
See the [GPU sensor example](examples/gpu_sensor_features.mojo).
Framework adapters and autograd are outside the API.

[API](docs/libraries/axisweave.md) · [Compatibility](docs/COMPATIBILITY.md) ·
[Checks](docs/VALIDATION.md). Run `uv run python tools/check_all.py` to verify the checkout.

[MIT](LICENSE). Inspired by einops; see [notices](THIRD_PARTY_NOTICES.md)
and its unchanged [license](UPSTREAM_LICENSE).
