"""Simulator-agnostic in-memory representation of a simulation run.

Everything is stored in SI units (seconds, volts, amperes, ...) as plain
numpy arrays, so adapters for any simulator only need to fill this in.
"""

from __future__ import annotations

import warnings
import zlib
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class Parameter:
    """A single model parameter. ``value`` must be JSON-serialisable."""

    name: str
    value: Any
    unit: str = ""
    scope: str = "global"  # "global", a population name, a connection name, or "calcium"


@dataclass
class Population:
    name: str
    size: int
    cell_type: str = ""
    description: str = ""


@dataclass
class SpikeData:
    population: str
    neuron_ids: np.ndarray  # int, index within population
    times: np.ndarray  # float, seconds


@dataclass
class StateTrace:
    """A recorded state variable, e.g. membrane potential.

    ``data`` has shape (n_timepoints, n_recorded_neurons).
    """

    population: str
    variable: str
    times: np.ndarray
    data: np.ndarray
    neuron_ids: np.ndarray
    unit: str = ""

    @property
    def name(self) -> str:
        return f"{self.population}_{self.variable}"


@dataclass
class Connectivity:
    """Ground-truth synaptic connectivity between two populations."""

    name: str
    pre: str
    post: str
    pre_ids: np.ndarray
    post_ids: np.ndarray
    weights: np.ndarray | None = None
    weight_unit: str = ""
    delays: np.ndarray | None = None  # seconds


@dataclass
class CalciumImaging:
    """Synthetic fluorescence for one population (see :mod:`simnwb.calcium`)."""

    population: str
    neuron_ids: np.ndarray
    times: np.ndarray
    fluorescence: np.ndarray  # (n_frames, n_neurons), raw F
    dff: np.ndarray  # (n_frames, n_neurons), dF/F0
    indicator: str
    frame_rate: float
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class SimulationRecord:
    simulator: str = "unknown"
    simulator_version: str = ""
    model_name: str = "model"
    description: str = "Simulated data"
    duration: float | None = None  # seconds
    dt: float | None = None  # seconds
    seed: int | None = None

    populations: dict[str, Population] = field(default_factory=dict)
    spikes: dict[str, SpikeData] = field(default_factory=dict)
    states: list[StateTrace] = field(default_factory=list)
    connectivity: list[Connectivity] = field(default_factory=list)
    calcium: dict[str, CalciumImaging] = field(default_factory=dict)
    parameters: list[Parameter] = field(default_factory=list)

    # ---- building -----------------------------------------------------
    def add_population(self, name: str, size: int, cell_type: str = "",
                       description: str = "", params: dict | None = None) -> Population:
        if name in self.populations:
            raise ValueError(f"population {name!r} already exists")
        pop = Population(name, int(size), cell_type, description)
        self.populations[name] = pop
        for k, v in (params or {}).items():
            self.add_parameter(k, v, scope=name)
        return pop

    def add_parameter(self, name: str, value: Any, unit: str = "", scope: str = "global") -> None:
        if isinstance(value, tuple) and len(value) == 2 and isinstance(value[1], str) and not unit:
            value, unit = value
        if isinstance(value, np.generic):
            value = value.item()
        elif isinstance(value, np.ndarray):
            value = value.tolist()
        self.parameters.append(Parameter(name, value, unit, scope))

    def add_spikes(self, population: str, neuron_ids, times) -> None:
        self._require_pop(population)
        ids = np.asarray(neuron_ids, dtype=np.int64)
        t = np.asarray(times, dtype=np.float64)
        if ids.shape != t.shape:
            raise ValueError("neuron_ids and times must have the same shape")
        if ids.size and (ids.min() < 0 or ids.max() >= self.populations[population].size):
            raise ValueError("neuron id out of range for population")
        outside = ~(t >= 0)  # negative or NaN
        if self.duration is not None:
            outside |= t > self.duration * (1 + 1e-9)
        if outside.any():
            end = "" if self.duration is None else f" to {self.duration:g} s"
            warnings.warn(f"{int(outside.sum())} spike time(s) in population {population!r} are outside the "
                          f"simulation (0 s{end}); times must be in seconds", stacklevel=2)
        if population in self.spikes:
            old = self.spikes[population]
            ids = np.concatenate([old.neuron_ids, ids])
            t = np.concatenate([old.times, t])
        self.spikes[population] = SpikeData(population, ids, t)

    def add_state(self, population: str, variable: str, times, data, neuron_ids=None,
                  unit: str = "") -> StateTrace:
        self._require_pop(population)
        data = np.asarray(data, dtype=np.float64)
        if data.ndim == 1:
            data = data[:, None]
        times = np.asarray(times, dtype=np.float64)
        if data.shape[0] != times.shape[0]:
            raise ValueError("data must have shape (n_timepoints, n_neurons)")
        if neuron_ids is None:
            neuron_ids = np.arange(data.shape[1])
        neuron_ids = np.asarray(neuron_ids, dtype=np.int64)
        if neuron_ids.shape[0] != data.shape[1]:
            raise ValueError("len(neuron_ids) must equal data.shape[1]")
        tr = StateTrace(population, variable, times, data, neuron_ids, unit)
        if any(s.name == tr.name for s in self.states):
            raise ValueError(f"a state series named {tr.name!r} already exists")
        self.states.append(tr)
        return tr

    def add_connectivity(self, name: str, pre: str, post: str, pre_ids, post_ids,
                         weights=None, weight_unit: str = "", delays=None) -> None:
        self._require_pop(pre)
        self._require_pop(post)
        pre_ids = np.asarray(pre_ids, dtype=np.int64)
        post_ids = np.asarray(post_ids, dtype=np.int64)
        if pre_ids.shape != post_ids.shape:
            raise ValueError("pre_ids and post_ids must have the same shape")
        w = None if weights is None else np.broadcast_to(np.asarray(weights, float), pre_ids.shape).copy()
        d = None if delays is None else np.broadcast_to(np.asarray(delays, float), pre_ids.shape).copy()
        self.connectivity.append(Connectivity(name, pre, post, pre_ids, post_ids, w, weight_unit, d))

    def add_calcium(self, population: str, indicator: str = "GCaMP6s", frame_rate: float = 30.0,
                    neuron_ids=None, seed: int | None = None, **overrides) -> CalciumImaging:
        """Synthesise calcium imaging for ``population`` from its spikes.

        Without ``seed``, each population gets its own seed, derived from the
        record's seed and the population name, so noise is reproducible but
        independent between populations. If you pass ``seed`` yourself, use a
        different one for each population.
        """
        from .calcium import simulate_calcium

        self._require_pop(population)
        if self.duration is None:
            raise ValueError("set record.duration before adding calcium")
        sp = self.spikes.get(population, SpikeData(population, np.array([], int), np.array([])))
        if neuron_ids is None:
            neuron_ids = np.arange(self.populations[population].size)
        neuron_ids = np.asarray(neuron_ids, dtype=np.int64)
        trains = [sp.times[sp.neuron_ids == i] for i in neuron_ids]
        times, F, dff, params = simulate_calcium(
            trains, self.duration, frame_rate=frame_rate, indicator=indicator,
            seed=self._calcium_seed(population) if seed is None else seed, **overrides)
        ca = CalciumImaging(population, neuron_ids, times, F, dff, indicator, frame_rate, params)
        self.calcium[population] = ca
        return ca

    def _calcium_seed(self, population: str) -> int | None:
        if self.seed is None:
            return None
        entropy = [int(self.seed), zlib.crc32(population.encode())]
        return int(np.random.SeedSequence(entropy).generate_state(1)[0])

    # ---- access -------------------------------------------------------
    def spike_trains(self, population: str) -> list[np.ndarray]:
        """Sorted spike times per neuron, indexed by neuron id."""
        pop = self._require_pop(population)
        sp = self.spikes.get(population)
        if sp is None:
            return [np.array([]) for _ in range(pop.size)]
        order = np.argsort(sp.neuron_ids, kind="stable")
        ids, t = sp.neuron_ids[order], sp.times[order]
        bounds = np.searchsorted(ids, np.arange(pop.size + 1))
        return [np.sort(t[bounds[i]:bounds[i + 1]]) for i in range(pop.size)]

    def get_parameters(self, scope: str = "global") -> dict[str, Any]:
        return {p.name: p.value for p in self.parameters if p.scope == scope}

    def get_state(self, population: str, variable: str) -> StateTrace:
        for s in self.states:
            if s.population == population and s.variable == variable:
                return s
        raise KeyError(f"{population}.{variable}")

    def _require_pop(self, name: str) -> Population:
        if name not in self.populations:
            raise KeyError(f"unknown population {name!r}; call add_population first")
        return self.populations[name]
