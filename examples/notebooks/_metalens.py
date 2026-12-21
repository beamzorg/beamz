"""Field propagation and plotting shared by the two BeamZ metalens examples."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

import beamz as bz
from beamz.analysis import monitor_dft_component

BLUE, ORANGE, TEAL = "#2758a5", "#bf511d", "#007f79"
COLORS = (BLUE, ORANGE, TEAL)


def angular_spectrum(monitor, i, wavelength, dx, padding=5):
    """Return a callable evaluating outgoing waves on centered lines or planes.

    Each component is zero padded before the FFT. Only propagating orders are
    retained. Use explicit inverse Fourier sums to sample the origin exactly,
    including for planes acquired on an even number of cell centers.
    """
    volume = "Ex" in monitor.dft_fields
    names = ("Ex", "Ey", "Hx", "Hy") if volume else ("Ez",)
    fields = np.array([monitor_dft_component(monitor, c)[i] for c in names])
    k = 2 * np.pi / wavelength
    if volume:
        # BeamZ records H half a time step behind E.
        fields[2:] *= np.exp(-0.5j * k * bz.LIGHT_SPEED * monitor.dft_base_dt)
        side = round(np.sqrt(fields.shape[-1]))
        fields = fields.reshape(4, side, side)
    else:
        side = fields.shape[-1]

    n = padding * side
    q = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    indices = np.flatnonzero(abs(q) < k)
    q = q[indices]
    # The first measured point has coordinate -(side-1) dx / 2.
    phase = np.exp(0.5j * (side - 1) * dx * q) / n
    if volume:
        spectrum = np.fft.fft2(fields, s=(n, n), axes=(-2, -1))
        spectrum = spectrum[:, indices[:, None], indices] * phase[:, None] * phase
        kt2 = q[:, None] ** 2 + q**2
    else:
        spectrum = np.fft.fft(fields, n=n)[:, indices] * phase
        kt2 = q**2
    spectrum[:, kt2 >= k**2] = 0
    longitudinal = np.sqrt(np.maximum(k**2 - kt2, 0))
    if not volume:
        # For a +y TM wave, Hx = (ky/k) Ez / Z0.
        impedance = np.sqrt(bz.MU_0 / bz.EPS_0)
        spectrum = np.vstack([spectrum, spectrum * longitudinal / (k * impedance)])

    last_x = None
    basis = None

    def evaluate(distance, x, *, plane=False):
        """Return the co-polarized electric phasor and signed axial power density."""
        waves = spectrum * np.exp(1j * longitudinal * distance)
        nonlocal last_x, basis
        if x is not last_x:
            last_x = x
            basis = np.exp(1j * np.outer(q, x))
        if volume:
            waves = basis.T @ waves @ basis if plane else waves.sum(axis=1) @ basis
            ex, ey, hx, hy = waves
            return ex, 0.5 * (ex * hy.conj() - ey * hx.conj()).real
        ez, hx = waves @ basis
        return ez, 0.5 * (ez * hx.conj()).real

    return evaluate


def half_max(x, profile):
    """Interpolate the two half-height crossings adjacent to the peak."""
    peak = np.argmax(profile)
    half = profile[peak] / 2
    left = np.flatnonzero(profile[:peak] < half)
    right = np.flatnonzero(profile[peak:] < half)
    if not left.size or not right.size:
        raise ValueError("Extend the transverse window to bracket the half maximum.")
    a, b = left[-1], peak + right[0]
    return np.array(
        [
            np.interp(half, profile[[a, a + 1]], x[[a, a + 1]]),
            np.interp(half, profile[[b, b - 1]], x[[b, b - 1]]),
        ]
    )


def _finish(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e0e6ec", lw=0.7)
    ax.set_axisbelow(True)


def plot_library(sizes, wavelengths, transmission, label):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), layout="constrained")
    for wl, t, color in zip(wavelengths, transmission, COLORS, strict=True):
        kwargs = dict(color=color, marker=".", lw=1.7, label=f"{wl / bz.nm:.0f} nm")
        axes[0].plot(sizes / bz.nm, np.unwrap(np.angle(t)) / (2 * np.pi), **kwargs)
        axes[1].plot(sizes / bz.nm, abs(t) ** 2, **kwargs)
    axes[0].set(title="Phase relative to air", ylabel="Phase (cycles)")
    axes[1].set(
        title="Power in the transmitted order", ylabel="Transmission", ylim=(0, 1.06)
    )
    for ax in axes:
        ax.set_xlabel(f"{label} (nm)")
        _finish(ax)
    axes[0].legend(frameon=False)
    plt.show()


def _phase_match(ax, coord, phase, realized):
    # Put each measured phase on the branch closest to its target.
    residual = np.angle(realized * np.exp(-1j * phase))
    order = np.argsort(coord)
    ax.plot(
        coord[order] / bz.um, phase[order] / np.pi, color=BLUE, lw=2, label="Target"
    )
    ax.scatter(
        coord / bz.um,
        (phase + residual) / np.pi,
        s=23,
        c=ORANGE,
        edgecolor="white",
        lw=0.5,
        label="Chosen cell",
        zorder=3,
    )
    ax.set(ylabel="Phase (π rad)", title="Phase at 1550 nm")
    ax.legend(frameon=False)
    _finish(ax)


def plot_pillars(x, y, radii, diameter, phase, realized):
    fig, (ax, profile) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    palette = plt.cm.ScalarMappable(
        plt.Normalize(radii.min() / bz.nm, radii.max() / bz.nm), "viridis"
    )
    for xi, yi, radius in zip(x, y, radii, strict=True):
        ax.add_patch(
            Circle(
                (xi / bz.um, yi / bz.um),
                radius / bz.um,
                color=palette.to_rgba(radius / bz.nm),
                lw=0,
            )
        )
    ax.add_patch(
        Circle((0, 0), diameter / 2 / bz.um, fill=False, ls="--", ec="#8494a2")
    )
    lim = 0.55 * diameter / bz.um
    ax.set(
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        aspect="equal",
        xlabel="x (µm)",
        ylabel="y (µm)",
        title="Silicon footprint",
    )
    fig.colorbar(palette, ax=ax, label="Radius (nm)", shrink=0.85)
    _phase_match(profile, np.hypot(x, y), phase, realized)
    profile.set_xlabel("Distance from axis (µm)")
    plt.show()


def plot_ridges(x, widths, height, diameter, phase, realized):
    fig, (ax, profile) = plt.subplots(
        2,
        1,
        figsize=(10, 4.7),
        height_ratios=(1, 2.4),
        layout="constrained",
        sharex=True,
    )
    for xi, width in zip(x, widths, strict=True):
        ax.add_patch(
            Rectangle(
                ((xi - width / 2) / bz.um, 0),
                width / bz.um,
                height / bz.um,
                color=TEAL,
                lw=0,
            )
        )
    lim = diameter / 2 / bz.um
    ax.set(
        xlim=(-lim, lim),
        ylim=(0, height / bz.um),
        ylabel="Height (µm)",
        title="Silicon cross section",
    )
    _phase_match(profile, x, phase, realized)
    profile.set_xlabel("x (µm)")
    plt.show()


def plot_fields(u, distances, f, focus):
    """Show the same center cut with phase and axial power encoded separately."""
    volume = focus["spot"].ndim == 2
    axis, comp = ("z", "x") if volume else ("y", "z")
    fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), layout="constrained", sharey=True)
    field = focus["field"]
    phase = np.angle(field[focus["index"], len(u) // 2])
    snapshot = np.real(field * np.exp(-1j * phase)) / np.max(abs(field))
    for ax, values, cmap, title, low, label in [
        (
            axes[0],
            snapshot,
            "RdBu_r",
            "Wavefronts",
            -1,
            f"Re($E_{comp}$) / peak amplitude",
        ),
        (
            axes[1],
            focus["flux"],
            "inferno",
            "Forward power density",
            0,
            f"$S_{axis}$ / peak incident flux",
        ),
    ]:
        im = ax.pcolormesh(
            distances / bz.um,
            u / bz.um,
            values.T,
            shading="auto",
            cmap=cmap,
            vmin=low,
            vmax=1 if low < 0 else None,
        )
        ax.set(title=title, xlabel=f"Distance {axis} from exit (µm)", aspect="equal")
        fig.colorbar(im, ax=ax, location="bottom", shrink=0.8, pad=0.12, label=label)
    axes[0].set_ylabel("x (µm)")
    ax = axes[1]
    for location, name, color in [
        (focus["position"], "Peak", "#4ee6df"),
        (f, "Design", "white"),
    ]:
        ax.axvline(location / bz.um, color=color, ls="--", lw=1.1)
        ax.text(
            location / bz.um,
            (0.87 if name == "Peak" else -0.91) * u[-1] / bz.um,
            name,
            ha="center",
            color=color,
            fontsize=9,
            bbox=dict(fc="#161721", ec="none", pad=2),
        )
    plt.show()


def plot_focus(u, distances, f, results, wavelengths, mid, radius_limit):
    focus = results[mid]
    volume = focus["spot"].ndim == 2
    center = len(u) // 2
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.5), layout="constrained")
    for result, wl, color in zip(results, wavelengths, COLORS, strict=True):
        axial = result["flux"][:, center]
        axes[0].plot(
            distances / bz.um, axial, lw=2, color=color, label=f"{wl / bz.nm:.0f} nm"
        )
        axes[0].scatter(
            result["position"] / bz.um, axial[result["index"]], color=color, s=22
        )
    axes[0].axvline(f / bz.um, color="#586270", ls=":", lw=1.5, label="Design")
    axes[0].set(
        title="On-axis gain",
        xlabel="Distance from exit (µm)",
        ylabel="Flux / peak incident flux",
    )
    axes[0].legend(frameon=False, fontsize=9)
    ax = axes[1]
    profile = focus["flux"][focus["index"]]
    norm = profile.max()
    ax.plot(u / bz.um, profile / norm, lw=2, color=ORANGE, label="Peak plane · x")
    if volume:
        ax.plot(
            u / bz.um,
            focus["spot"][:, center] / norm,
            color=TEAL,
            ls="--",
            label="Peak plane · y",
        )
    design = focus["design"][center] if volume else focus["design"]
    ax.plot(
        u / bz.um, design / norm, lw=1.6, color=BLUE, ls=":", label="Design plane · x"
    )
    left, right = focus["bounds"] / bz.um
    ax.plot([left, right], [0.5, 0.5], color="#111d2a", marker="|", ms=10, lw=1.4)
    ax.set(
        title=f"1550 nm   ·   x FWHM {(right - left):.2f} µm",
        xlabel="Transverse position (µm)",
        ylabel="Flux / peak focal flux",
        xlim=(-2 * radius_limit / bz.um, 2 * radius_limit / bz.um),
    )
    ax.legend(frameon=False, fontsize=9)
    for ax in axes:
        _finish(ax)
    plt.show()


def plot_spots(u, focus, f, radius_limit):
    fig, axes = plt.subplots(
        1, 2, figsize=(9.5, 4.1), layout="constrained", sharey=True
    )
    for ax, spot, name, location in zip(
        axes,
        (focus["spot"], focus["design"]),
        ("Peak", "Design"),
        (focus["position"], f),
        strict=True,
    ):
        im = ax.pcolormesh(
            u / bz.um,
            u / bz.um,
            spot,
            cmap="inferno",
            shading="auto",
            vmin=0,
            vmax=focus["spot"].max(),
        )
        ax.add_patch(
            Circle((0, 0), radius_limit / bz.um, ec="white", lw=1, ls="--", fill=False)
        )
        ax.set(
            aspect="equal",
            xlabel="x (µm)",
            title=f"{name} plane at {location / bz.um:.2f} µm",
        )
    axes[0].set_ylabel("y (µm)")
    fig.colorbar(im, ax=axes, label="Flux / peak incident flux", shrink=0.85)
    plt.show()
