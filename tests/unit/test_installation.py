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

    monkeypatch.setattr(cli, "_load_extension", no_extension)
    monkeypatch.setattr(cli, "_driver", lambda: "unavailable")
    monkeypatch.setattr(cli.jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(cli.jax, "devices", lambda: ["CPU"])
    monkeypatch.setattr(cli.platform, "system", lambda: "Linux")
    monkeypatch.setattr(cli.platform, "machine", lambda: "x86_64")


def test_doctor_cpu_fallback_and_explicit_cuda(cpu_only, monkeypatch, capsys):
    def probe(backend):
        assert backend == "auto"
        return {"backend": "jax", "binding": "jax"}, None

    monkeypatch.setattr(cli, "_probe", probe)
    assert cli.main(["doctor"]) == 0
    report = capsys.readouterr().out
    assert "backend=jax" in report
    assert 'pip install -U "beamz[cuda12]"' in report
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "Native CUDA extension unavailable" in capsys.readouterr().out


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
    monkeypatch.setattr(
        cli, "_probe", lambda _: ({"backend": "jax", "binding": "jax"}, None)
    )
    assert cli.main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "ABI mismatch" in output and "ABI 1, expected" in output
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "3D simulation passed" not in capsys.readouterr().out


def test_doctor_checks_actual_execution_after_device_discovery(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_driver", lambda: "RTX 3090")
    monkeypatch.setattr(cli, "version", lambda _: "0.7.0")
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
        return {"backend": "cuda", "binding": "native", "reason": "ordinary"}, None

    monkeypatch.setattr(cli, "_probe", native)
    assert cli.main(["doctor", "--require-cuda"]) == 0
    report = capsys.readouterr().out
    assert "beamz-cuda12: 0.7.0" in report and "/wheel/_cuda.so" in report
    assert "binding=native" in report

    def failed(backend):
        raise RuntimeError("CUDA launch failed")

    monkeypatch.setattr(cli, "_probe", failed)
    assert cli.main(["doctor", "--require-cuda"]) == 1
    assert "CUDA launch failed" in capsys.readouterr().out


def test_probe_uses_real_rasterizer_and_returns_nonzero_fields():
    plan, fields = cli._probe("jax")
    assert plan["binding"] == "jax"
    assert np.isfinite(fields).all() and np.any(fields)
