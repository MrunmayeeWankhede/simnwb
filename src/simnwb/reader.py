"""Read an NWB file written by simnwb back into a :class:`SimulationRecord`."""

from __future__ import annotations

import json

import numpy as np
from pynwb import NWBHDF5IO

from .record import CalciumImaging, SimulationRecord
from .writer import FORMAT_TAG, SIM_MODULE


def _col(table, name):
    return list(table[name].data[:]) if name in table.colnames else []


def from_nwbfile(nwb) -> SimulationRecord:
    try:
        meta = json.loads(nwb.data_collection or "{}")
    except json.JSONDecodeError:
        meta = {}
    if meta.get("format") != FORMAT_TAG or SIM_MODULE not in nwb.processing:
        raise ValueError("not a simnwb file (missing simulation metadata)")

    rec = SimulationRecord(
        simulator=meta.get("simulator", "unknown"), simulator_version=meta.get("simulator_version", ""),
        model_name=meta.get("model_name", "model"), description=nwb.session_description,
        duration=meta.get("duration"), dt=meta.get("dt"), seed=meta.get("seed"))
    sim = nwb.processing[SIM_MODULE]

    names = sim.data_interfaces
    pops = sim["populations"] if "populations" in names else None
    for name, size, ct, desc in zip(*(_col(pops, c) if pops is not None else [] for c in ("population", "size", "cell_type", "notes"))):
        rec.add_population(str(name), int(size), str(ct), str(desc))

    calcium_params: dict[str, dict] = {}
    p = sim["model_parameters"] if "model_parameters" in names else None
    for scope, name, value, unit in zip(*(_col(p, c) if p is not None else [] for c in ("scope", "parameter", "value", "unit"))):
        scope, value = str(scope), json.loads(value)
        if scope.startswith("calcium:"):
            calcium_params.setdefault(scope.split(":", 1)[1], {})[str(name)] = value
        else:
            rec.add_parameter(str(name), value, unit=str(unit), scope=scope)

    if nwb.units is not None and len(nwb.units) > 0:
        units = nwb.units
        pop_col = units["population"].data[:]
        nid_col = units["neuron_id"].data[:]
        per_pop: dict[str, tuple[list, list]] = {}
        for row in range(len(units)):
            st = np.asarray(units.get_unit_spike_times(row))
            ids, ts = per_pop.setdefault(str(pop_col[row]), ([], []))
            ids.append(np.full(st.size, int(nid_col[row])))
            ts.append(st)
        for pop, (ids, ts) in per_pop.items():
            ids, ts = np.concatenate(ids), np.concatenate(ts)
            order = np.argsort(ts, kind="stable")
            rec.add_spikes(pop, ids[order], ts[order])

    if "recorded_states" in sim.data_interfaces:
        rs = sim["recorded_states"]
        for series, pop, var, nids in zip(*(_col(rs, c) for c in ("series", "population", "variable", "neuron_ids"))):
            ts = nwb.acquisition[str(series)]
            data = np.asarray(ts.data[:])
            times = (np.asarray(ts.timestamps[:]) if ts.timestamps is not None
                     else ts.starting_time + np.arange(data.shape[0]) / ts.rate)
            rec.add_state(str(pop), str(var), times, data, json.loads(nids),
                          unit="" if ts.unit == "n.a." else ts.unit)

    for name, t in sim.data_interfaces.items():
        if not name.startswith("connectivity_"):
            continue
        info = json.loads(t.description)
        rec.add_connectivity(
            name[len("connectivity_"):], info["pre"], info["post"],
            t["pre_id"].data[:], t["post_id"].data[:],
            weights=t["weight"].data[:] if "weight" in t.colnames else None,
            weight_unit=info.get("weight_unit", ""),
            delays=t["delay"].data[:] if "delay" in t.colnames else None)

    if "ophys" in nwb.processing:
        ophys = nwb.processing["ophys"]
        fl, dff = ophys["Fluorescence"], ophys["DfOverF"]
        for pop, F in fl.roi_response_series.items():
            ps = F.rois.table
            data = np.asarray(F.data[:])
            rate = float(F.rate)
            times = F.starting_time + np.arange(data.shape[0]) / rate
            prm = calcium_params.get(pop, {})
            rec.calcium[pop] = CalciumImaging(
                population=pop, neuron_ids=np.asarray(ps["neuron_id"].data[:], dtype=np.int64),
                times=times, fluorescence=data, dff=np.asarray(dff[pop].data[:]),
                indicator=prm.get("indicator", ""), frame_rate=rate, params=prm)
    return rec


def read_nwb(path) -> SimulationRecord:
    """Load a simnwb-produced NWB file fully into memory."""
    with NWBHDF5IO(str(path), "r") as io:
        return from_nwbfile(io.read())
