"""Keep both sides of the optional CUDA FFI on one generated contract."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

from beamz.simulation import _cuda_abi as abi

ROOT = Path(__file__).resolve().parents[2]


def test_generated_cuda_abi_files_are_current():
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "generate_cuda_abi.py"), "--check"],
        cwd=ROOT,
        check=True,
    )


def test_cuda_abi_layout_relationships_are_explicit():
    schema = json.loads((ROOT / "cuda" / "abi_layout.json").read_text())
    layout = schema["layout"]

    assert layout["cpml_e_input_offset"] == (
        layout["field_count"] + layout["cpml_phase_input_count"]
    )
    assert layout["cpml_e_psi_input_offset"] == (
        layout["cpml_h_psi_input_offset"] + layout["cpml_phase_input_count"]
    )
    assert layout["temporal_field_workspace_input"] == layout["cpml_graph_input_count"]
    assert layout["temporal_psi_workspace_input"] == (
        layout["temporal_field_workspace_input"] + layout["field_count"]
    )
    assert layout["monitor_elapsed_steps_input"] == layout["monitor_input_count"] - 1
    assert (
        layout["monitor_current_step_input"] + 1
        == layout["monitor_elapsed_steps_input"]
    )
    assert {
        layout["source_group_coefficients_input"],
        layout["source_group_waveforms_input"],
        layout["source_group_starts_input"],
    } == set(range(layout["source_group_buffer_count"]))
    assert layout["cpml_e_psi_input_offset"] == abi.CPML_E_PSI_INPUT_OFFSET
    assert 1 << schema["flags"]["graph_cache"] == abi.CUDA_GRAPH_CACHE
    assert abi.CUDA_DEFAULT_FLAGS == abi.CUDA_GRAPH_CACHE


def test_cuda_wheel_matches_release_and_jax_stack():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    wheel = tomllib.loads((ROOT / "cuda" / "pyproject.toml").read_text())
    extras = project["optional-dependencies"]
    assert {name for name in extras if name.startswith("cuda")} == {"cuda"}
    extra = extras["cuda"]
    assert wheel["project"]["name"] == "beamz-cuda"
    assert wheel["project"]["version"] == project["version"]
    assert wheel["project"]["requires-python"] == project["requires-python"]
    assert f"beamz-cuda=={project['version']}" in extra
    jax_pin = next(pin for pin in extra if pin.startswith("jax[cuda12]=="))
    assert jax_pin.replace("[cuda12]", "") in wheel["build-system"]["requires"]
    assert jax_pin.replace("[cuda12]", "") in wheel["project"]["dependencies"]
    locked = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    versions = {pkg["name"]: pkg["version"] for pkg in locked}
    for name in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt"):
        assert versions[name] == jax_pin.split("==")[1]


def test_cuda_component_version_matches_abi_schema():
    schema = json.loads((ROOT / "cuda" / "abi_layout.json").read_text())
    cmake_config = (ROOT / "cuda" / "CMakeLists.txt").read_text()
    assert schema["component_version"] == abi.CUDA_COMPONENT_VERSION
    assert "install(TARGETS _cuda LIBRARY DESTINATION beamz_cuda)" in cmake_config
    assert schema["abi_version"] == abi.CUDA_ABI_VERSION


def test_beamz_sdist_owns_the_optional_cuda_sources():
    package_config = (ROOT / "pyproject.toml").read_text()

    for path in (
        "cuda/CMakeLists.txt",
        "cuda/README.md",
        "cuda/abi_layout.json",
        "cuda/pyproject.toml",
        "cuda/src/**/*",
    ):
        assert f'{{ path = "{path}", format = "sdist" }}' in package_config


def test_cuda_abi_exports_all_schema_constants_in_declaration_order():
    constants = [name for name in vars(abi) if not name.startswith("_")]
    assert abi.__all__ == constants
    assert all(name.isupper() for name in constants)
