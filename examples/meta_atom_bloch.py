"""Calibrated unit-cell transmission, phase, reflection, and diffraction orders.

Run from the repository with:
    uv run python examples/meta_atom_bloch.py --output /tmp/meta-atom.json

Each frequency has its own Bloch vector, keeping the incidence angle fixed.
The default dielectric square pillar is illustrative, not a fabricated design.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import beamz as bz
from beamz.analysis import diffraction_orders


def _powers(results, monitor):
    return [
        {"m": order.m, "n": order.n, "power_w": order.net_power}
        for order in diffraction_orders(results, monitor)
    ]


def simulate_cell(frequency, angle, spacing, *, device, period=320e-9):
    size = (period, period, 3.2e-6)
    aperture = (period, period, 0)
    vector = (2 * np.pi * frequency / bz.LIGHT_SPEED * np.sin(angle), 0, 0)
    design = bz.Design(background=bz.Material(1))
    if device:
        design += bz.Box(
            center=(0, 0, 0),
            size=(160e-9, 160e-9, 200e-9),
            material=bz.Material(2.2**2),
        )
    simulation = bz.Simulation(
        design=design,
        size=size,
        grid_spec=bz.GridSpec.uniform(spacing, courant=0.7),
        run_time=240e-15,
        sources=[
            bz.PlaneWaveSource(
                center=(0, 0, -0.9e-6),
                size=aperture,
                source_time=bz.GaussianPulse(frequency, 0.05 * frequency),
                direction="+z",
                transverse_wavevector=vector,
            )
        ],
        boundaries=[
            bz.Bloch(axes=("x", "y"), wavevector=vector),
            bz.PML(edges=("front", "back"), thickness=0.4e-6, formulation="cpml"),
        ],
        monitors=[
            bz.FluxMonitor(
                center=(0, 0, z), size=aperture, freqs=[frequency], name=name
            )
            for name, z in [("input", -0.5e-6), ("output", 0.5e-6)]
        ],
    )
    result = simulation.run(backend="jax", progress=False).renormalize(None)
    return result


def characterize(frequency, angle, spacing, *, period=320e-9):
    reference = simulate_cell(frequency, angle, spacing, device=False, period=period)
    device = simulate_cell(frequency, angle, spacing, device=True, period=period)
    incident_power = float(reference["input"].flux[0])
    # Subtract complex incident E/H before computing reflected power.
    reflected = replace(
        device["input"],
        dft_fields={
            c: device["input"].dft_fields[c] - reference["input"].dft_fields[c]
            for c in device["input"].dft_fields
        },
    )
    component = "Ey" if angle != 0 else "Ex"
    incident = reference["output"].dft_fields[component].reshape(-1)
    transmitted = device["output"].dft_fields[component].reshape(-1)
    # This projection extracts the co-polarized zeroth order; total flux may
    # include other diffraction orders and cross polarization.
    amplitude = np.vdot(incident, transmitted) / np.vdot(incident, incident)
    T = float(device["output"].flux[0] / reference["output"].flux[0])
    R = float(-reflected.flux[0] / incident_power)
    transmitted_orders = _powers(device, "output")
    reflected_orders = _powers(replace(device, monitors={"input": reflected}), "input")
    for order in transmitted_orders:
        order["efficiency"] = order["power_w"] / incident_power
    for order in reflected_orders:
        order["efficiency"] = -order["power_w"] / incident_power
    return {
        "frequency_hz": frequency,
        "angle_deg": float(np.rad2deg(angle)),
        "spacing_m": spacing,
        "transmission": T,
        "reflection": R,
        "energy_residual": 1 - R - T,
        "zeroth_order_co_polarized_transmission": {
            "real": float(amplitude.real),
            "imag": float(amplitude.imag),
        },
        "transmission_phase_rad": float(np.angle(amplitude)),
        "transmitted_orders": transmitted_orders,
        "reflected_orders": reflected_orders,
        "order_sum_residual": float(
            T + R - sum(o["efficiency"] for o in transmitted_orders + reflected_orders)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frequencies", type=float, nargs="+", default=[5e14])
    parser.add_argument("--angles", type=float, nargs="+", default=[0, 25])
    parser.add_argument("--spacings-nm", type=float, nargs="+", default=[40, 20])
    parser.add_argument("--period-nm", type=float, default=320)
    parser.add_argument("--output", type=Path, default=Path("meta-atom-bloch.json"))
    args = parser.parse_args()
    rows = []
    for frequency in args.frequencies:
        for degrees in args.angles:
            previous = None
            for spacing in sorted(args.spacings_nm, reverse=True):
                row = characterize(
                    frequency,
                    np.deg2rad(degrees),
                    spacing * 1e-9,
                    period=args.period_nm * 1e-9,
                )
                if previous is not None:
                    row["mesh_change"] = {
                        "transmission": abs(
                            row["transmission"] - previous["transmission"]
                        ),
                        "reflection": abs(row["reflection"] - previous["reflection"]),
                        "phase_rad": float(
                            abs(
                                np.angle(
                                    np.exp(
                                        1j
                                        * (
                                            row["transmission_phase_rad"]
                                            - previous["transmission_phase_rad"]
                                        )
                                    )
                                )
                            )
                        ),
                    }
                rows.append(row)
                previous = row
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "description": "Lossless dielectric pillar; phase relative to empty-cell propagation. Mesh changes are measured, not a convergence guarantee.",
                "runs": rows,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Saved {len(rows)} calibrated runs to {args.output}")


if __name__ == "__main__":
    main()
