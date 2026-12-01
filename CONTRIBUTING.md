# Contributing

Develop on `development` and submit focused pull requests to `main`.

```sh
uv sync --locked
uv run python tools/check_all.py
```

See [validation](docs/VALIDATION.md) for GPU checks. Behavior changes need an
independent reference or regression test and updated public API documentation.

Build packages with `tools/release.py`. Published tags and artifacts are immutable;
increment both recipe build fields for a rebuild of the same version.
Before publishing, attach exact native compiled-module GPU reports as
`axisweave-gpu-metal.json` and `axisweave-gpu-cuda.json` to the release.
`python tools/release.py community --output DIR` exports a pinned community recipe.
Community builds start at zero; use `--build-number N` for subsequent rebuilds.
