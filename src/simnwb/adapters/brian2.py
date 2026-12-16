"""Brian2 adapter.

Example::

    rec = from_brian2(
        groups={"exc": E, "inh": I},
        spike_monitors={"exc": spE, "inh": spI},
        state_monitors={"exc": vmE},
        synapses={"ee": S_ee},
        namespace={"tau": tau, "v_th": v_th},
    )

Captured automatically: population sizes, neuron equations / threshold /
reset code, spikes, recorded state variables (converted to SI), synaptic
connectivity with weights and delays, simulation dt and duration, and the
Brian2 version.
"""

from __future__ import annotations

import numpy as np

from ..record import SimulationRecord

_UNIT_NAMES = {"V": "volts", "A": "amperes", "S": "siemens", "s": "seconds", "Hz": "hertz",
               "F": "farads", "ohm": "ohms", "m": "meters", "mol": "moles", "M": "molar"}


def _si_unit_name(dim) -> str:
    from brian2.units.fundamentalunits import DIMENSIONLESS, get_unit

    if dim is DIMENSIONLESS:
        return ""
    s = str(get_unit(dim))
    return _UNIT_NAMES.get(s, s)


def _quantity(value):
    """Brian2 Quantity -> (SI float/list, unit name); anything else passes through."""
    from brian2.units.fundamentalunits import Quantity, get_dimensions

    if isinstance(value, Quantity):
        arr = np.asarray(value)  # already SI base values
        return (arr.item() if arr.ndim == 0 else arr.tolist()), _si_unit_name(get_dimensions(value))
    return value, ""


def _group_code(group) -> dict:
    info = {}
    try:
        info["equations"] = str(group.equations)
    except Exception:
        pass
    try:
        info["threshold"] = group.events["spike"]
    except Exception:
        pass
    try:
        info["reset"] = group.event_codes["spike"]
    except Exception:
        pass
    try:
        info["refractory"] = _quantity(group._refractory)[0] if not isinstance(group._refractory, str) \
            else group._refractory
    except Exception:
        pass
    try:
        info["method"] = str(group.state_updater.method_choice)
    except Exception:
        pass
    return info


def from_brian2(groups: dict, spike_monitors: dict | None = None, state_monitors: dict | None = None,
                synapses: dict | None = None, namespace: dict | None = None,
                cell_types: dict | None = None, model_name: str = "brian2_model",
                description: str = "Brian2 simulation", duration=None, seed: int | None = None,
                synapse_weight: str = "w") -> SimulationRecord:
    """Build a :class:`SimulationRecord` from Brian2 objects after ``run()``.

    ``groups`` maps population names to ``NeuronGroup`` (or ``Subgroup``).
    ``spike_monitors`` / ``state_monitors`` map population names to monitors.
    ``synapses`` maps connection names to ``Synapses`` objects; the variable
    named ``synapse_weight`` (if present) is stored as the weight.
    ``namespace`` holds global model parameters (Quantities are converted to SI).
    """
    import brian2

    spike_monitors = spike_monitors or {}
    state_monitors = state_monitors or {}
    synapses = synapses or {}
    cell_types = cell_types or {}

    clock_dt = float(brian2.defaultclock.dt_)
    if duration is None:
        t_end = [float(np.asarray(m.clock.t_[:]).ravel()[0]) for m in list(spike_monitors.values()) + list(state_monitors.values())]
        duration = max(t_end) if t_end else None
    elif isinstance(duration, brian2.Quantity):
        duration = float(duration / brian2.second)

    rec = SimulationRecord(simulator="brian2", simulator_version=brian2.__version__,
                           model_name=model_name, description=description,
                           duration=duration, dt=clock_dt, seed=seed)

    group_to_pop = {}
    for name, g in groups.items():
        code = _group_code(g)
        rec.add_population(name, len(g), cell_type=cell_types.get(name, "Brian2 NeuronGroup"),
                           description=code.get("equations", ""))
        for k, v in code.items():
            rec.add_parameter(k, v, scope=name)
        group_to_pop[id(g)] = name

    for k, v in (namespace or {}).items():
        val, unit = _quantity(v)
        rec.add_parameter(k, val, unit=unit)

    for pop, mon in spike_monitors.items():
        rec.add_spikes(pop, np.asarray(mon.i[:]), np.asarray(mon.t_[:]))

    for pop, mon in state_monitors.items():
        times = np.asarray(mon.t_[:])
        idx = np.asarray(mon.record) if not isinstance(mon.record, bool) else np.arange(len(mon.source))
        for var in mon.record_variables:
            data = np.asarray(getattr(mon, var + "_")).T  # (T, n_recorded)
            unit = _si_unit_name(mon.source.variables[var].dim)
            rec.add_state(pop, var, times, data, neuron_ids=idx, unit=unit)

    for cname, S in synapses.items():
        pre = group_to_pop.get(id(S.source))
        post = group_to_pop.get(id(S.target))
        if pre is None or post is None:
            raise ValueError(f"synapses {cname!r}: source/target groups must be in `groups`")
        w = wunit = None
        if synapse_weight in S.variables:
            wv = S.variables[synapse_weight]
            w = np.asarray(getattr(S, synapse_weight + "_")[:])
            wunit = _si_unit_name(wv.dim)
        delays = None
        try:
            delays = np.broadcast_to(np.asarray(S.delay_[:]), np.asarray(S.i[:]).shape)
        except Exception:
            pass
        rec.add_connectivity(cname, pre, post, np.asarray(S.i[:]), np.asarray(S.j[:]),
                             weights=w, weight_unit=wunit or "", delays=delays)
        rec.add_parameter("model", str(S.equations), scope=cname)
        for key in ("pre", "post"):
            pathway = getattr(S, key, None)
            if pathway is not None and getattr(pathway, "code", None):
                rec.add_parameter("on_" + key, str(pathway.code), scope=cname)
        rec.add_parameter("n_synapses", int(len(S)), scope=cname)
    return rec
