# MetaX CI image

Image: `harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-metax-ci-20261204`

Published digest: `sha256:c4b4e368589436d0f3a7eb72c67420173038e293a2287543d90b3b7b5c606403`.

The image uses MACA 3.8.1.3 Runtime, Python 3.12, Runtime PyTorch 2.10 and
the official matching MetaX TE 2.13 wheels. CI dependencies live in `/opt/te-ci`;
the original vendor TE lives in `/flagos`. TE-FL is installed from the checkout
at CI execution time. The image contains no TE-FL checkout, namespace bridge,
Attention source adaptation or test exclusions.

## Build

Obtain the official `maca-transformerengine-2.13-py312-3.8.0.0-linux-x86_64.tar.xz`
archive from MetaX after accepting its download terms. Put only the three
Torch-2.10 wheels listed in `official-wheels.json` into `docker/metax/wheels/`.
The build verifies their SHA-256 hashes against `official-wheels.sha256`.
Wheel binaries are not committed to this repository.

From the repository root:

```bash
docker build --target test \
  -t harbor.baai.ac.cn/flagos-dev/transformer-engine-fl:v2.17.0-metax-ci-20261204 \
  docker/metax
```

The Dockerfile follows `base` / `dev` / `test` stages: `base` installs the
original vendor wheels, `dev` adds CI dependencies and tools, and `test`
inherits `dev` as the final CI image. The default build target is also `test`.
Override `BUILD_BASE_IMAGE` to select another compatible Runtime when needed.

`requirements-ci.txt` records the validated CI dependency versions. The base
Runtime is pinned by digest. Installing these dependencies with `--no-deps`
retains the Runtime's accelerator packages; the vendor wheels are also installed
without dependency resolution.

## Validation

The published image passed native extension loading, FP16/BF16 vendor Linear
forward/backward, CI tool availability, `pip check`, and a Harbor pull check.
Vendor package entrypoint and native library hashes matched the original
validated official installation. Full repository tests run through GitHub CI
with the default `FlagOS → vendor → reference` preference and existing coverage
exclusions.
