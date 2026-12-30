# Testing BeamZ

BeamZ tests are organized by the evidence they provide. Passing code coverage
is useful engineering evidence, but it is not proof that a simulated physical
quantity is correct.

## Primary evidence classes

Every collected test receives exactly one primary marker from its directory:

- `contract`: the API or an execution path behaves as promised;
- `invariant`: a mathematical or physical identity is preserved;
- `validation`: a BeamZ observable agrees with an independent oracle;
- `characterization`: the suite records current behavior without claiming that
  the behavior is physically correct.

A smoke test belongs in `characterization/` and uses the additional `smoke`
marker. “The field is finite/nonzero” is valid smoke evidence, never analytical
validation.

`differential`, `hardware`, `performance`, `compiled`, `pdk`, and `simulation`
are orthogonal scope markers. They do not replace a primary evidence class.
Collection fails when a file is outside the evidence-oriented directory tree or
when an explicit primary marker conflicts with its placement.

## Directory ownership

```text
tests/
├── unit/                    # Pure-function and local behavior contracts
├── contracts/               # Public API, immutability, caching, serialization
├── kernels/                 # Discrete operators and local-update invariants
├── integration/             # Multiple BeamZ subsystems and execution paths
├── characterization/        # Honest smoke checks and exploratory behavior
├── validation/
│   ├── analytical/          # Comparison with independently derived formulas
│   ├── invariants/          # Maxwell, energy, reciprocity, symmetry
│   ├── convergence/         # Measured refinement order
│   └── regression/          # Named historical physics failures
├── differential/            # Solver-neutral cross-solver observables
├── hardware/                # CPU/GPU, precision, sharding, multi-device
├── performance/             # Runners, records, timing and memory contracts
├── release/                 # Checks reserved for release validation
├── docs/                    # Executed documentation and examples
└── pdk/                     # External PDK-dependent cases
```

## Rules for scientific claims

1. State the observable, independent oracle, error definition, and tolerance.
2. Normalize power measurements against an incident/reference run.
3. Keep analytical helper tests in `unit/`; they test the oracle, not BeamZ.
4. A convergence claim must calculate and gate a convergence order.
5. Report measured values even when a test passes.
6. Calibrate tolerances from a documented refinement study, not a single run.
7. Use deterministic random generators and include the seed in failures.
8. Do not hide a validation case with `__test__ = False`, an unmarked skip, or
   an unbounded tolerance. Move unfinished work to a case specification or
   characterize it honestly.

Named gates live in `validation/tolerances.py`. Validation tests use the
`validation_metrics` fixture so each assertion records its measured value,
reference, absolute/relative error, resolution, backend, and tolerance
rationale:

```python
def test_observable(validation_metrics):
    validation_metrics.check(
        "reflectance",
        measured=measured_R,
        reference=analytical_R,
        tolerance="analytical_coarse",
        resolution="20 ppw",
    )
```

Emit the collected measurements as portable JSON with:

```bash
python -m pytest -m validation --validation-report=validation-results.json
```

The CI evidence job uploads this JSON alongside the coverage data. The report
inventories every executed test under `validation/` and `differential/`, records
its outcome and metric count, and explicitly lists cases that emitted no scalar
metric. Threshold metrics preserve whether a value is an equality target, upper
bound, or lower bound; a result below a −40 dB ceiling is not misreported as
being “far from the reference.”
Unexpected warnings fail the suite. Plain skips in `validation/` and
`differential/` are converted to failures so missing numerical evidence cannot
silently pass; named strict `xfail` regressions remain visible and allowed.
Hypothesis exercises randomized public-API and interpolation contracts, while
fault-sensitivity tests demonstrate that representative missing-derivative and
wrong-sign operator mutations are rejected by the numerical invariants.

## Running checks

The [pull-request workflow](../.github/workflows/tests.yml) includes slow
CPU cases and runs the hardware directory in a separate CPU sharding job.
Use the same selections locally with

```bash
python -m pytest -m "not release and not pdk and not hardware"
JAX_PLATFORMS=cpu python -m pytest tests/hardware/ -m "not release"
```

`make test` is the shorter local coverage check and omits slow cases.
Use `python -m pytest tests/` for the full selection, including optional cases.
The [release workflow](../.github/workflows/release-validation.yml) selects
`release and not pdk`, including the packaged GDSFactory smoke case.

[Performance runners](performance/README.md) are separate from pytest.
Keep explicit GPU timing and capacity sweeps on a controlled host. CPU
sharding cases use [run_on_cpu_devices](cpu_devices.py) to configure JAX
before initialization in a fresh process. The coverage configuration includes
child processes. CI combines selected sharding cases with the main coverage
report, checks [global and subsystem floors](coverage_policy.json), and
requires 85% coverage of changed lines.

## What the results establish

Numerical checks cover reference-normalized Fresnel power, Yee curl convergence,
plane-wave propagation, CPML reflection, guided modes and transmission,
reciprocity, energy and derivatives. Check the named tolerances and reported
measurements for the specific grid, duration and backend before generalizing.
Reduced notebooks check that the examples run against an installed wheel.
Device parity, multi-GPU scaling and speedups require dedicated measurements.

## Dependency security

The `Dependency Security` workflow audits `uv.lock` with every supported Python
version (3.11–3.14) on Linux, including all optional extras, and audits
`Cargo.lock` against RustSec. It runs on pull requests, pushes to `main`, weekly,
and on demand. Audit reports are uploaded even when a check fails. These checks
cover the locked Python and Rust dependencies, not system packages in CUDA or
RunPod base images.

Until a fixed Pillow release reaches PyPI, the uv lock pins the upstream
[ImageMath fix](https://github.com/python-pillow/Pillow/commit/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08).
Building it requires a C compiler and JPEG and zlib headers. The pin applies to
uv project environments. A standalone wheel install resolves registry versions
independently. To use the same pin with pip, pass the hashed source shown below.

```bash
python -m pip install "pillow @ https://github.com/python-pillow/Pillow/archive/f1d7ae17507a9131ee5f7599dd045a6ef4d40e08.tar.gz#sha256=df52016021bf423b62e56a09d5feb303d3ff429c320df4b2dbe7dff6bff25e05"
```

The audit verifies the source URL, locked digest and version before querying
OSV for that exact development version. Registry dependencies use the PyPI
service as before. Skipped packages and any known vulnerabilities fail CI.
Remove the temporary source handling and raise the public Pillow floor when a
patched release ships.

To reproduce the Python audit in the repository root, run

```bash
uv lock --check
uv export --frozen --all-extras --no-emit-project --no-emit-package beamz-cuda --no-hashes --output-file audit-requirements.txt
uv run --no-project --python 3.11 --with pip-audit==2.10.1 python scripts/audit_locked.py
```

For Rust, install `cargo-audit` 0.22.2 with `cargo install cargo-audit --version
0.22.2 --locked`, then run `cargo audit --file Cargo.lock`. Fix reported vulnerable
versions rather than adding blanket ignores. After security updates, rebuild
images and resync existing environments; merging a lockfile does not update
already installed packages.
