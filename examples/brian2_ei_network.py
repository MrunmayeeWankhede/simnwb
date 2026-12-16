"""Simulate a small E/I network in Brian2, export to NWB, then analyse the
file with plain pynwb as if it were a real recording.

    python examples/brian2_ei_network.py  [out.nwb]
"""

import sys

import numpy as np
from brian2 import (Hz, NeuronGroup, Network, PoissonInput, SpikeMonitor, StateMonitor, Synapses,
                    defaultclock, ms, mV, prefs, second, seed)
from pynwb import NWBHDF5IO

from simnwb import write_nwb
from simnwb.adapters.brian2 import from_brian2

out = sys.argv[1] if len(sys.argv) > 1 else "ei_network.nwb"

# ---------------------------------------------------------------- simulate
prefs.codegen.target = "numpy"
seed(42)
defaultclock.dt = 0.1 * ms
ns = dict(tau=20 * ms, v_rest=-70 * mV, v_th=-50 * mV, v_reset=-65 * mV)
eqs = "dv/dt = (v_rest - v) / tau : volt (unless refractory)"
E = NeuronGroup(400, eqs, threshold="v > v_th", reset="v = v_reset", refractory=2 * ms,
                method="exact", namespace=ns)
I = NeuronGroup(100, eqs, threshold="v > v_th", reset="v = v_reset", refractory=1 * ms,
                method="exact", namespace=ns)
E.v = "v_rest + rand() * (v_th - v_rest)"
I.v = "v_rest + rand() * (v_th - v_rest)"
ext_E = PoissonInput(E, "v", 100, 9 * Hz, weight=1.0 * mV)
ext_I = PoissonInput(I, "v", 100, 9 * Hz, weight=1.0 * mV)

syn = {}
for name, (src, tgt, w) in {"ee": (E, E, 0.2), "ei": (E, I, 0.4),
                            "ie": (I, E, -2.0), "ii": (I, I, -2.0)}.items():
    S = Synapses(src, tgt, "w : volt", on_pre="v += w")
    S.connect(p=0.1)
    S.w = f"{w}*mV * (0.5 + rand())"
    S.delay = "1*ms + rand()*2*ms"
    syn[name] = S

spE, spI = SpikeMonitor(E), SpikeMonitor(I)
vmE = StateMonitor(E, "v", record=range(5))
net = Network(E, I, ext_E, ext_I, *syn.values(), spE, spI, vmE)
net.run(5 * second)

# ------------------------------------------------------------------ export
rec = from_brian2(
    groups={"exc": E, "inh": I}, spike_monitors={"exc": spE, "inh": spI},
    state_monitors={"exc": vmE}, synapses=syn, namespace=ns,
    cell_types={"exc": "LIF excitatory", "inh": "LIF inhibitory"},
    model_name="sparse_ei_lif", description="Sparse random E/I network of LIF neurons", seed=42)
rec.add_parameter("p_connect", 0.1)
rec.add_calcium("exc", indicator="GCaMP6s", frame_rate=30.0, neuron_ids=range(50))
write_nwb(rec, out, overwrite=True, species="Mus musculus", subject_age="P90D", brain_area="VISp")
print(f"wrote {out}")

# ------------------------------------------- analyse with plain pynwb only
with NWBHDF5IO(out, "r") as io:
    nwb = io.read()
    units = nwb.units.to_dataframe()
    dur = 5.0
    units["rate_hz"] = units["spike_times"].apply(len) / dur
    print(units.groupby("population")["rate_hz"].describe()[["count", "mean", "std"]])

    v = nwb.acquisition["exc_v"]
    print(f"exc_v: {v.data.shape} samples at {v.rate:.0f} Hz, unit={v.unit}")

    dff = nwb.processing["ophys"]["DfOverF"]["exc"]
    rois = dff.rois.table
    # ground truth: each ROI points at its units row -> correlate dF/F with binned spikes
    frame_t = np.arange(dff.data.shape[0]) / dff.rate
    r = []
    for k in range(len(rois)):
        st = units["spike_times"].iloc[int(rois["unit_index"][k])]
        counts, _ = np.histogram(st, bins=np.append(frame_t, frame_t[-1] + 1 / dff.rate))
        kernel = np.exp(-np.arange(0, 3, 1 / dff.rate) / 1.5)
        if counts.sum():
            r.append(np.corrcoef(np.convolve(counts, kernel)[:counts.size], dff.data[:, k])[0, 1])
    print(f"dF/F vs. convolved ground-truth spikes: median r = {np.median(r):.2f} over {len(r)} ROIs")
