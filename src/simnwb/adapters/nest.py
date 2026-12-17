"""NEST adapter (NEST 3.x).

Example::

    rec = from_nest(
        populations={"exc": E, "inh": I},
        spike_recorders=[sr],
        multimeters=[mm],
    )

``populations`` maps names to ``NodeCollection`` objects. Recorders and
multimeters may cover several populations; their events are routed to the
right population by node ID. Ground-truth connectivity between every pair of
populations is collected with ``nest.GetConnections`` (pass
``connections=None`` to skip it for very large networks, or a dict
``{name: (pre_pop, post_pop)}`` to choose pairs).

Everything is converted from NEST's units (ms, mV, pA, nS, pF) to SI.
Synaptic weight units depend on the postsynaptic model: pA for ``*_psc_*``
models, nS for ``*_cond_*`` models and mV for ``*_psc_delta*``; other models
keep NEST's raw weight with an empty unit.
"""

from __future__ import annotations

import numpy as np

from ..record import SimulationRecord

# NEST unit -> (SI factor, SI unit name)
_MV = (1e-3, "volts")
_PA = (1e-12, "amperes")
_NS = (1e-9, "siemens")
_PF = (1e-12, "farads")
_MS = (1e-3, "seconds")

# Neuron parameters stored per population (uniform values only), with units
_PARAM_UNITS = {
    "C_m": _PF, "I_e": _PA, "t_ref": _MS, "Delta_T": _MV, "a": _NS, "b": _PA,
}
_PARAM_PREFIX_UNITS = (("V_", _MV), ("E_", _MV), ("tau_", _MS), ("g_", _NS))
_PARAM_SKIP = {"V_m", "t_spike", "tau_Ca", "tau_minus", "tau_minus_triplet"}


def _param_unit(name: str):
    if name in _PARAM_SKIP:
        return None
    if name in _PARAM_UNITS:
        return _PARAM_UNITS[name]
    for prefix, unit in _PARAM_PREFIX_UNITS:
        if name.startswith(prefix):
            return unit
    return None


def _recordable_unit(name: str):
    """Unit for a multimeter recordable, by NEST naming convention."""
    if name.startswith(("V_", "E_")):
        return _MV
    if name.startswith("I_") or name == "w":
        return _PA
    if name.startswith("g_"):
        return _NS
    return (1.0, "")


def _weight_unit(post_model: str):
    if "psc_delta" in post_model:
        return _MV
    if "_psc_" in post_model or post_model.endswith("_psc"):
        return _PA
    if "_cond_" in post_model or post_model.endswith("_cond"):
        return _NS
    return (1.0, "")


def _gids(nodes) -> np.ndarray:
    return np.atleast_1d(np.asarray(nodes.global_id, dtype=np.int64))


def _model(nodes) -> str:
    models = set(np.atleast_1d(nodes.get("model")).tolist())
    if len(models) != 1:
        raise ValueError(f"population mixes neuron models {sorted(models)}; split it into one "
                         "population per model")
    return models.pop()


def _uniform_params(nodes) -> tuple[dict, list[str]]:
    status = nodes.get()
    if len(nodes) == 1:
        status = {k: [v] for k, v in status.items()}
    params, varying = {}, []
    for name, values in status.items():
        unit = _param_unit(name)
        if unit is None:
            continue
        vals = np.asarray(values, dtype=float) if np.ndim(values) else np.asarray([values], float)
        if vals.size == 0:
            continue
        if np.allclose(vals, vals[0], equal_nan=True):
            params[name] = (float(vals[0]) * unit[0], unit[1])
        else:
            varying.append(name)
    return params, sorted(varying)


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


def from_nest(populations: dict, spike_recorders=None, multimeters=None,
              connections="auto", namespace: dict | None = None,
              cell_types: dict | None = None, model_name: str = "nest_model",
              description: str = "NEST simulation") -> SimulationRecord:
    """Build a :class:`SimulationRecord` from NEST objects after ``nest.Simulate``.

    ``namespace`` holds extra global parameters as plain values or
    ``(value, unit)`` tuples; they are stored as given (no conversion).
    """
    import nest

    rec = SimulationRecord(
        simulator="nest", simulator_version=str(getattr(nest, "__version__", "")),
        model_name=model_name, description=description,
        duration=float(nest.biological_time) * 1e-3, dt=float(nest.resolution) * 1e-3,
        seed=int(nest.rng_seed))

    # gid -> (population, index within population)
    gid_pop, gid_idx = {}, {}
    models = {}
    for name, nodes in populations.items():
        model = _model(nodes)
        models[name] = model
        rec.add_population(name, len(nodes), cell_type=(cell_types or {}).get(name, model),
                           description=f"NEST model {model}")
        rec.add_parameter("model", model, scope=name)
        params, varying = _uniform_params(nodes)
        for k, (v, unit) in params.items():
            rec.add_parameter(k, v, unit=unit, scope=name)
        if varying:
            rec.add_parameter("varying_parameters", varying, scope=name)
        for i, g in enumerate(_gids(nodes)):
            if g in gid_pop:
                raise ValueError(f"node {g} is in both {gid_pop[g]!r} and {name!r}")
            gid_pop[g], gid_idx[g] = name, i

    for k, v in (namespace or {}).items():
        rec.add_parameter(k, v)

    def route(senders):
        pops = np.array([gid_pop.get(int(s), "") for s in senders], dtype=object)
        idx = np.array([gid_idx.get(int(s), -1) for s in senders], dtype=np.int64)
        return pops, idx

    # ---- spikes ----------------------------------------------------------
    for sr in _as_list(spike_recorders):
        ev = sr.get("events")
        senders, times = np.asarray(ev["senders"]), np.asarray(ev["times"], float) * 1e-3
        pops, idx = route(senders)
        for name in populations:
            m = pops == name
            if m.any():
                rec.add_spikes(name, idx[m], times[m])

    # ---- state variables -------------------------------------------------
    for mm in _as_list(multimeters):
        ev = mm.get("events")
        variables = [v for v in np.atleast_1d(mm.get("record_from")).tolist()]
        senders = np.asarray(ev["senders"])
        times = np.asarray(ev["times"], float) * 1e-3
        pops, idx = route(senders)
        for name in populations:
            m = pops == name
            if not m.any():
                continue
            neuron_ids = np.unique(idx[m])
            t_axis = np.unique(times[m])
            col = np.searchsorted(neuron_ids, idx[m])
            row = np.searchsorted(t_axis, times[m])
            for var in variables:
                factor, unit = _recordable_unit(var)
                data = np.full((t_axis.size, neuron_ids.size), np.nan)
                data[row, col] = np.asarray(ev[var], float)[m] * factor
                var_name = var
                n = 2
                while any(s.population == name and s.variable == var_name for s in rec.states):
                    var_name = f"{var}{n}"  # same variable from a second multimeter
                    n += 1
                rec.add_state(name, var_name, t_axis, data, neuron_ids=neuron_ids, unit=unit)

    # ---- ground-truth connectivity ---------------------------------------
    if connections == "auto":
        pairs = {f"{a}_to_{b}": (a, b) for a in populations for b in populations}
        skip_empty = True
    elif connections is None:
        pairs, skip_empty = {}, True
    else:
        pairs, skip_empty = dict(connections), False

    for cname, (pre, post) in pairs.items():
        conns = nest.GetConnections(source=populations[pre], target=populations[post])
        if len(conns) == 0:
            if skip_empty:
                continue
        info = conns.get(["source", "target", "weight", "delay", "synapse_model"]) if len(conns) else \
            {"source": [], "target": [], "weight": [], "delay": [], "synapse_model": []}
        if len(conns) == 1:
            info = {k: [v] for k, v in info.items()}
        factor, wunit = _weight_unit(models[post])
        rec.add_connectivity(
            cname, pre, post,
            [gid_idx[int(g)] for g in info["source"]], [gid_idx[int(g)] for g in info["target"]],
            weights=np.asarray(info["weight"], float) * factor, weight_unit=wunit,
            delays=np.asarray(info["delay"], float) * 1e-3)
        syn_models = sorted(set(info["synapse_model"]))
        rec.add_parameter("synapse_model", syn_models[0] if len(syn_models) == 1 else syn_models,
                          scope=cname)
        rec.add_parameter("n_synapses", int(len(conns)), scope=cname)
    return rec
