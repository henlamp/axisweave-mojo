# Axisweave

Named-axis tensor transforms for Mojo. Rearrange, pack, reduce and contract arrays on the CPU or GPU.

## Install

```sh
pixi init axisweave-demo -c https://repo.prefix.dev/modular-community -c https://conda.modular.com/max -c conda-forge
cd axisweave-demo
pixi add axisweave-mojo
```

## Use

Save this program as `example.mojo`.

```mojo
from axisweave import StaticRecipe
from std.collections import ImmSpan, List

def main() raises:
    var values: List[Float32] = [0, 1, 2, 3, 4, 5]
    var transpose = StaticRecipe["row column -> column row", 2, 3]().view(ImmSpan(values))
    print(transpose.materialize())  # [0, 3, 1, 4, 2, 5]
```

```sh
pixi run mojo run example.mojo
```

## More

[API](docs/libraries/axisweave.md) · [GPU example](examples/gpu_sensor_features.mojo) · [Platforms](docs/COMPATIBILITY.md) · [Tests and benchmarks](docs/VALIDATION.md)

[MIT](LICENSE). Inspired by [einops](https://github.com/arogozhnikov/einops). [Third-party notices](THIRD_PARTY_NOTICES.md)

MAX® and Mojo® are trademarks of Modular, Inc. used under license.
