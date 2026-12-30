"""Short gradient API names and compatibility with the original spellings."""

import pytest

from beamz.optimization import TopologyProblem
from tests.validation.invariants.test_field_intensity_adjoint import make_field_problem

pytestmark = pytest.mark.optimization


@pytest.fixture(scope="module")
def case():
    return make_field_problem()


def test_backend_alias_has_same_identity(case):
    old, new = "adjoint", "frequency"
    sim, topo, objective, _ = case
    canonical = TopologyProblem(sim, topo, objective, gradient_backend=new)
    with pytest.warns(DeprecationWarning, match="gradient_backend"):
        legacy = TopologyProblem(sim, topo, objective, gradient_backend=old)
    assert legacy.gradient_backend == new
    assert legacy.fingerprint == canonical.fingerprint


def test_branch_only_backend_name_is_rejected(case):
    sim, topo, objective, _ = case
    with pytest.raises(ValueError, match="gradient_backend must be"):
        TopologyProblem(sim, topo, objective, gradient_backend="time_adjoint")


@pytest.mark.parametrize(
    "old",
    [
        "adjoint_sampling_stride",
        "adjoint_max_frequency",
        "adjoint_sampling_safety",
        "adjoint_overlap_form",
    ],
)
def test_branch_only_keyword_and_attribute_names_are_removed(case, old):
    sim, topo, objective, _ = case
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        TopologyProblem(sim, topo, objective, **{old: 1})
    problem = TopologyProblem(sim, topo, objective, gradient_backend="time")
    assert not hasattr(problem, old)


@pytest.mark.parametrize("backend", ["autodiff", "frequency"])
@pytest.mark.parametrize(
    "options",
    [
        dict(sampling_stride=2),
        dict(sampling_safety_factor=1.2),
        dict(overlap_form="field"),
    ],
)
def test_sampling_options_require_time_backend(case, backend, options):
    sim, topo, objective, _ = case
    with pytest.raises(ValueError, match="requires gradient_backend='time'"):
        TopologyProblem(sim, topo, objective, gradient_backend=backend, **options)


def test_unknown_keywords_are_rejected(case):
    sim, topo, objective, _ = case
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        TopologyProblem(sim, topo, objective, sampling_strde=2)
