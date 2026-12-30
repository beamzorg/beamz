from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Protocol

import numpy as np

from beamz.simulation import _cuda_abi as abi
from beamz.simulation.model import _StateContract as _StateContract

# Metric codes are positional in the native ABI.
_METRICS = ("isotropic_uniform", "axis_uniform", "rectilinear")
_FIELDS = ("hx", "hy", "hz", "ex", "ey", "ez")
_DFT = ("dft_vec_re", "dft_vec_im", "dft_weight_sum")
_PHASES = ("pre_e", "h", "e")
# One descriptor layout covers the existing CPML and no-CPML native packets.
@dataclass(frozen=True, slots=True)
class _Layout:
    source: int = 0
    monitor: int = 0
    input_count: int = 0
    output_count: int = 0
    inputs: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    outputs: Mapping[str, int] = field(default_factory=lambda: MappingProxyType({}))
    deferred: frozenset[int] = frozenset()
    zeroable: frozenset[int] = frozenset()

    def source_slots(self, offset: int) -> range:
        return range(self.source + offset, self.monitor, abi.SOURCE_GROUP_BUFFER_COUNT)

    def unpack_state(self, leaves):
        """Decode the physical banks followed by the three DFT accumulators."""
        if len(leaves) != len(self.outputs):
            raise ValueError("Unexpected CUDA checkpoint buffer count")
        return {
            **_graph_updates(leaves[:-len(_DFT)]),
            **dict(zip(_DFT, leaves[-len(_DFT):], strict=True)),
        }


def _layout(cpml: bool = True) -> _Layout:
    graph = abi.CPML_GRAPH_INPUT_COUNT if cpml else abi.YEE_GRAPH_INPUT_COUNT
    state = abi.CPML_GRAPH_OUTPUT_COUNT if cpml else abi.YEE_GRAPH_OUTPUT_COUNT
    source = graph + 2 * abi.FIELD_COUNT
    monitor = source + abi.SOURCE_GROUP_COUNT * abi.SOURCE_GROUP_BUFFER_COUNT
    count = monitor + abi.MONITOR_INPUT_COUNT + abi.MSTEP_PLAN_BUFFER_COUNT
    electric = abi.CPML_E_INPUT_OFFSET if cpml else 2 * abi.FIELD_COUNT
    metrics = (abi.CPML_H_METRIC_OFFSET, abi.CPML_E_METRIC_OFFSET) if cpml else (18,21)
    indices = {**dict(zip(_FIELDS, range(abi.FIELD_COUNT), strict=True)),
        **{f"{p}_psi_{i}":o+i for p,o in (("h",abi.CPML_H_PSI_INPUT_OFFSET),("e",abi.CPML_E_PSI_INPUT_OFFSET)) for i in range(abi.CPML_TERM_COUNT) if cpml},
        **{f"e_{kind}_{axis}":electric+k*3+i for k,kind in enumerate(("decay","source")) for i,axis in enumerate("xyz")},
        **{f"{p}_metric_{axis}":o+i for p,o in zip(("h","e"),metrics,strict=True) for i,axis in enumerate("zyx")},
        **{f"source_{p}_{axis}_coefficients":source+(k*3+i)*abi.SOURCE_GROUP_BUFFER_COUNT for k,p in enumerate(_PHASES) for i,axis in enumerate("xyz")},
        **dict(zip(_DFT, (monitor + abi.MONITOR_DFT_RE_INPUT, monitor + abi.MONITOR_DFT_IM_INPUT,
                         monitor + abi.MONITOR_DFT_WEIGHT_INPUT), strict=True)),
        **{n:monitor+i for n,i in (("monitor_frequencies",abi.MONITOR_FREQUENCIES_INPUT),("time",abi.MONITOR_TIME_INPUT),("current_step",abi.MONITOR_CURRENT_STEP_INPUT),("elapsed_steps",abi.MONITOR_ELAPSED_STEPS_INPUT))},
        "e_term_metadata":electric+abi.FIELD_COUNT, "workspace_hx":graph, "workspace_psi_0":graph+abi.FIELD_COUNT}
    deferred = frozenset((*range(graph,source), *range(monitor+abi.MONITOR_INPUT_COUNT,count)))
    physical = (*_FIELDS, *(f"{phase}_psi_{index}" for phase in ("h", "e")
                            for index in range(abi.CPML_TERM_COUNT) if cpml))
    outputs = MappingProxyType({**dict(zip(physical, range(state), strict=True)),
        **{n:state+2*abi.FIELD_COUNT+i for i,n in enumerate(_DFT)}})
    zeroable = deferred | frozenset(indices[name] for name in outputs)
    return _Layout(source,monitor,count,state+2*abi.FIELD_COUNT+2*len(_DFT),MappingProxyType(indices),outputs,deferred,zeroable)


_CPML, _YEE = _layout(), _layout(False)
_SOURCE, _MONITOR, _INPUT_COUNT, _OUTPUT_COUNT = _CPML.source, _CPML.monitor, _CPML.input_count, _CPML.output_count
_IN, _OUT, _DEFERRED, _ZEROABLE = _CPML.inputs, _CPML.outputs, _CPML.deferred, _CPML.zeroable
_H_PSI = slice(abi.FIELD_COUNT, abi.FIELD_COUNT + abi.CPML_TERM_COUNT)
_E_PSI = slice(_H_PSI.stop, abi.CPML_GRAPH_OUTPUT_COUNT)


def _fields(state):
    return tuple(getattr(state, name) for name in _FIELDS)


def _graph_leaves(state):
    return (*_fields(state), *state.cpml_psi_h_terms, *state.cpml_psi_e_terms)


def _graph_updates(outputs, *, field_start=0, cpml=True):
    fields = outputs[field_start:field_start + abi.FIELD_COUNT]
    updates: dict[str, Any] = dict(zip(_FIELDS, fields, strict=True))
    if cpml:
        updates.update(cpml_psi_h_terms=outputs[_H_PSI], cpml_psi_e_terms=outputs[_E_PSI])
    return updates


class _Buffer(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype[Any]: ...
    @property
    def nbytes(self) -> int: ...


class _ResourcePlanner(Protocol):
    compiled_program_sha256: str

    def moving_resource_plan(
        self, inputs: tuple[_Buffer, ...], *, depth: int = 16, raw_slots: int = 3,
        scatters: tuple = (), recorders: tuple = (), tensor: bool = False,
        budget: int = ..., minimum_overlap: int = 0, scheduling_sms: int = 0, macro_slab_count: int = 16,
        boundary_code: int = 0, rolling_band: int = 0, packed_only: bool = False,
    ) -> Mapping[str, Any]: ...


@dataclass(frozen=True, slots=True)
class _Packet:
    arguments: tuple[_Buffer, ...] = ()
    attributes: Mapping[str, int | float] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if len(self.arguments) not in (_CPML.input_count, _YEE.input_count): raise ValueError("Unexpected CUDA buffer contract")
        object.__setattr__(self, "attributes", MappingProxyType(dict(self.attributes)))

    @property
    def _layout(self) -> _Layout:
        return _CPML if len(self.arguments) == _CPML.input_count else _YEE

    def _buffer(self, name: str = "") -> _Buffer:
        return self.arguments[self._layout.inputs[name]]

    def _state_inputs(self) -> dict[str, Any]:
        layout = self._layout
        return layout.unpack_state(tuple(self._buffer(name) for name in layout.outputs))
