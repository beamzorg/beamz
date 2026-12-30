"""Installation checks must exercise the requested backends and compare fields."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamz import cli
from tests.cpu_devices import run_on_cpu_devices


def test_jax_simulation_honors_explicit_device():
    run_on_cpu_devices(
        2,
        """
        import jax
        from beamz.cli import _jax_probe, _check_fields

        first, second = jax.local_devices()
        _check_fields(_jax_probe(first), _jax_probe(second), "second device")
        """,
        timeout=120,
    )


@pytest.fixture
def packages(monkeypatch):
    installed = {}
    monkeypatch.setattr(cli, "_installed", installed.get)
    monkeypatch.setattr(cli.jax, "local_devices", lambda backend: [backend])
    monkeypatch.setattr(cli, "_jax_probe", lambda device: np.ones(2))
    return installed


def test_cpu_fallback_and_missing_cuda(packages, monkeypatch, capsys):
    def missing():
        raise ModuleNotFoundError("beamz_cuda")

    monkeypatch.setattr(cli, "_load_extension", missing)
    assert cli.main(["doctor"]) == 0
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "extension unavailable" in capsys.readouterr().out
    packages["beamz-cuda"] = cli.bz.__version__
    assert cli.main(["doctor"]) == 1


@pytest.mark.parametrize(
    "name,message",
    [("beamz-cuda-component", "pip uninstall"), ("beamz-cuda", "versions differ")],
)
def test_incompatible_package_fails_before_load(
    packages, monkeypatch, capsys, name, message
):
    packages[name] = "0.0.1"
    monkeypatch.setattr(cli, "_load_extension", lambda: pytest.fail("loaded CUDA"))
    assert cli.main(["doctor"]) == 1
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    "gpu,binding,native,expected",
    [
        (None, "native", 1, "JAX GPU execution is required"),
        (2, "native", 1, "JAX GPU fields disagree"),
        (1, "ffi", 1, "Expected native CUDA"),
        (1, "native", 2, "Native CUDA fields disagree"),
        (1, "native", 1, "binding=native"),
    ],
)
def test_strict_doctor(packages, monkeypatch, capsys, gpu, binding, native, expected):
    def devices(backend):
        return [] if backend == "gpu" and gpu is None else [backend]

    def probe(backend):
        assert backend == "cuda"
        return {"backend": backend, "binding": binding}, np.full(2, native)

    monkeypatch.setattr(cli.jax, "local_devices", devices)
    monkeypatch.setattr(
        cli, "_jax_probe", lambda d: np.full(2, gpu if d == "gpu" else 1)
    )
    monkeypatch.setattr(
        cli, "_load_extension", lambda: SimpleNamespace(__file__="cuda.so")
    )
    monkeypatch.setattr(
        cli, "cuda_backend_status", lambda: SimpleNamespace(available=True)
    )
    monkeypatch.setattr(cli, "_probe", probe)
    assert cli.main(["doctor", "--require-cuda"]) == (
        0 if expected == "binding=native" else 1
    )
    assert expected in capsys.readouterr().out
