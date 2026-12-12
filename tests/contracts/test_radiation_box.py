"""Input contracts for the six-plane acquisition."""

import pytest

from beamz.analysis import RadiationBox


def test_box_rejects_degenerate_geometry_and_invalid_requests():
    with pytest.raises(ValueError, match="positive"):
        RadiationBox(center=(0, 0, 0), size=(1, 1, 0), freqs=[1])
    box = RadiationBox(center=(0, 0, 0), size=(1, 1, 1), freqs=[1])
    for faces in ((), ["+x", "+x"], "x"):
        with pytest.raises(ValueError, match="faces"):
            box.flux(None, faces=faces)
    with pytest.raises(ValueError, match="unit vectors"):
        box.far_field(None, [0, 0, 0])
    with pytest.raises(ValueError, match="refractive_index"):
        box.far_field(None, [1, 0, 0], refractive_index=-1)
