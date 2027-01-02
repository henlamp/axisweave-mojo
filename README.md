# axisweave-mojo

Named-axis tensor operations for Mojo: rearrange, repeat, reduce, pack and contract.

## Install

```sh
pixi init my-project
cd my-project
pixi workspace channel add https://repo.prefix.dev/modular-community https://conda.modular.com/max
pixi add axisweave-mojo
```

## Example

Save as `example.mojo`:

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

```sh
pixi run mojo run example.mojo
```

## Execution

Borrowed views avoid copying tensor elements. CPU and GPU plans support indexed
gather/scatter, masks and segmented reductions. Device inputs remain on-device.
Float32 runs on Metal and CUDA; Float64 runs on CPU and CUDA. MAX matmul on
NVIDIA requires cuBLAS.

`StaticRecipe` and `StaticEinsum` provide compile-time index math for
[your own kernels](docs/libraries/axisweave.md#staticrecipe-in-your-own-kernel).
Generic device plans accept HIP contexts. AMD targets gfx942, gfx1100 and
gfx1201 compile; hardware execution remains unverified.

Development targets Mojo 1.3.0 and MAX Core 26.8.0 on macOS ARM64 and Linux x86-64.

[API](docs/libraries/axisweave.md) · [GPU example](examples/gpu_sensor_features.mojo) ·
[Compatibility](docs/COMPATIBILITY.md) · [Tests](docs/VALIDATION.md).

[MIT](LICENSE). Inspired by einops; see [third-party notices](THIRD_PARTY_NOTICES.md).

MAX® and Mojo® are trademarks of Modular, Inc. used under license.
