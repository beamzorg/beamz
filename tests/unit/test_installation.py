"""Public installation checks, including failure without an optional GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from beamz import cli


@pytest.mark.parametrize(
    "result,expected",
    [
        ("RTX 3090, 610.43.03\n", "RTX 3090, 610.43.03"),
        (FileNotFoundError(), "not found"),
        (OSError("driver error"), "driver error"),
    ],
)
def test_driver_reports_device_or_diagnostic(monkeypatch, result, expected):
    def query(command, **kwargs):
        assert command[0] == "nvidia-smi"
        assert kwargs["timeout"] > 0
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(cli.subprocess, "check_output", query)
    assert expected in cli._driver()


@pytest.fixture
def cpu_only(monkeypatch):
    def no_extension():
        raise ModuleNotFoundError("beamz._cuda")

    def missing(name):
        raise cli.PackageNotFoundError(name)

    monkeypatch.setattr(cli, "version", missing)
    monkeypatch.setattr(
        cli.jax,
        "local_devices",
        lambda backend: [SimpleNamespace(platform="cpu")] if backend == "cpu" else [],
    )
    monkeypatch.setattr(cli, "_jax_probe", lambda device: np.ones(2))
    monkeypatch.setattr(cli, "_load_extension", no_extension)
    monkeypatch.setattr(cli, "_driver", lambda: "unavailable")
    monkeypatch.setattr(cli.jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(cli.jax, "devices", lambda: ["CPU"])
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")


def test_doctor_cpu_fallback_and_explicit_cuda(cpu_only, capsys):
    assert cli.main(["doctor"]) == 0
    report = capsys.readouterr().out
    assert 'pip install -U "beamz[cuda]"' in report
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "JAX GPU execution is required" in capsys.readouterr().out


def test_jax_gpu_alone_does_not_satisfy_native_requirement(
    cpu_only, monkeypatch, capsys
):
    monkeypatch.setattr(cli.jax, "local_devices", lambda backend: [backend])
    assert cli.main(["doctor"]) == 0
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "Native CUDA extension unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("release", ["0.0.1", cli.bz.__version__])
def test_mismatched_or_incomplete_wheel_fails_diagnosis(
    cpu_only, monkeypatch, release, capsys
):
    def installed(name):
        if name == "beamz-cuda":
            return release
        raise cli.PackageNotFoundError(name)

    monkeypatch.setattr(cli, "version", installed)
    assert cli.main(["doctor"]) == 1
    expected = (
        "versions differ" if release != cli.bz.__version__ else "extension unavailable"
    )
    assert expected in capsys.readouterr().out


def test_doctor_reports_incompatible_extension(cpu_only, monkeypatch, capsys):
    monkeypatch.setattr(
        cli,
        "_load_extension",
        lambda: SimpleNamespace(__version__="0.1", __abi_version__=1),
    )
    monkeypatch.setattr(
        cli,
        "cuda_backend_status",
        lambda: SimpleNamespace(available=False, reason="ABI mismatch"),
    )
    monkeypatch.setattr(cli.jax, "local_devices", lambda backend: [backend])
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "ABI mismatch" in output and "ABI 1, expected" in output
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "3D simulation passed" not in capsys.readouterr().out


def test_doctor_checks_actual_execution_after_device_discovery(
    cpu_only, monkeypatch, capsys
):
    def installed(name):
        if name == "beamz-cuda":
            return cli.bz.__version__
        raise cli.PackageNotFoundError(name)

    monkeypatch.setattr(cli.jax, "local_devices", lambda backend: [backend])
    monkeypatch.setattr(cli, "_driver", lambda: "RTX 3090")
    monkeypatch.setattr(cli, "version", installed)
    monkeypatch.setattr(
        cli, "_load_extension", lambda: SimpleNamespace(__file__="/wheel/_cuda.so")
    )
    monkeypatch.setattr(
        cli,
        "cuda_backend_status",
        lambda: SimpleNamespace(available=True, gpu_devices=("RTX 3090",)),
    )

    def native(backend):
        assert backend == "cuda"
        return {"backend": "cuda", "binding": "native"}, np.ones(2)

    monkeypatch.setattr(cli, "_probe", native)
    assert cli.main(["doctor", "--require-cuda"]) == 0
    report = capsys.readouterr().out
    assert f"beamz-cuda: {cli.bz.__version__}" in report and "/wheel/_cuda.so" in report
    assert "binding=native" in report

    for binding, fields in [("ffi", np.ones(2)), ("native", np.zeros(2))]:
        monkeypatch.setattr(
            cli, "_probe", lambda _, b=binding, f=fields: ({"binding": b}, f)
        )
        assert cli.main(["doctor", "--require-cuda"]) == 1

    def failed(backend):
        raise RuntimeError("CUDA launch failed")

    monkeypatch.setattr(cli, "_probe", failed)
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "CUDA launch failed" in capsys.readouterr().out


def test_probe_uses_real_rasterizer_and_returns_nonzero_fields():
    plan, fields = cli._probe("jax")
    assert plan["binding"] == "jax"
    assert np.isfinite(fields).all() and np.any(fields)


def test_legacy_distribution_blocks_extension_load(cpu_only, monkeypatch, capsys):
    monkeypatch.setattr(cli, "version", lambda name: "0.32.0")
    monkeypatch.setattr(
        cli, "_load_extension", lambda: pytest.fail("loaded legacy CUDA")
    )
    assert cli.main(["doctor"]) == 1
    assert "pip uninstall beamz-cuda-component" in capsys.readouterr().out


def test_jax_gpu_mismatch_fails_before_native_execution(cpu_only, monkeypatch, capsys):
    monkeypatch.setattr(cli.jax, "local_devices", lambda backend: [backend])
    monkeypatch.setattr(
        cli, "_jax_probe", lambda device: np.array([1 if device == "cpu" else 2])
    )
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "JAX GPU fields disagree" in capsys.readouterr().out


def test_jax_simulation_honors_explicit_device():
    from tests.cpu_devices import run_on_cpu_devices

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
