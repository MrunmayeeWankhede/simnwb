"""Simulate a small Brunel-style balanced E/I network in NEST, export it to NWB,
then analyse the file with plain pynwb as if it were a real recording.

    python examples/nest_brunel_network.py  [out.nwb]
"""

import sys

import nest
import numpy as np
from pynwb import NWBHDF5IO

from simnwb import write_nwb
from simnwb.adapters.nest import from_nest

out = sys.argv[1] if len(sys.argv) > 1 else "brunel_network.nwb"

# ---------------------------------------------------------------- simulate
nest.set_verbosity("M_ERROR")
nest.ResetKernel()
nest.rng_seed = 42
nest.resolution = 0.1

NE, NI = 400, 100             # neurons
CE, CI = 40, 10               # in-degree (10% connectivity)
J, g, eta = 0.2, 8.0, 0.9     # EPSP (mV), relative inhibition, relative external drive
D, theta, tau = 1.5, 20.0, 20.0
nu_ext = eta * theta / (J * CE * tau) * 1000.0 * CE  # Hz, total external Poisson rate

neuron = {"C_m": 1.0, "tau_m": tau, "t_ref": 2.0, "E_L": 0.0,
          "V_reset": 10.0, "V_th": theta}
E = nest.Create("iaf_psc_delta", NE, params=neuron)
I = nest.Create("iaf_psc_delta", NI, params=neuron)
(E + I).V_m = nest.random.uniform(0.0, theta)

noise = nest.Create("poisson_generator", params={"rate": nu_ext})
sr = nest.Create("spike_recorder")
mm = nest.Create("multimeter", params={"record_from": ["V_m"], "interval": 0.1})

nest.Connect(noise, E + I, syn_spec={"weight": J, "delay": D})
nest.Connect(E, E + I, {"rule": "fixed_indegree", "indegree": CE}, {"weight": J, "delay": D})
nest.Connect(I, E + I, {"rule": "fixed_indegree", "indegree": CI}, {"weight": -g * J, "delay": D})
nest.Connect(E + I, sr)
nest.Connect(mm, E[:5])
nest.Simulate(5000.0)

# ------------------------------------------------------------------ export
rec = from_nest(
    populations={"exc": E, "inh": I}, spike_recorders=sr, multimeters=mm,
    cell_types={"exc": "LIF excitatory (iaf_psc_delta)", "inh": "LIF inhibitory (iaf_psc_delta)"},
    namespace={"J": (J * 1e-3, "volts"), "g": g, "eta": eta, "C_E": CE, "C_I": CI,
               "nu_ext": (nu_ext, "hertz")},
    model_name="brunel_balanced_network",
    description="Sparse balanced E/I network (Brunel 2000 style), NEST")
rec.add_calcium("exc", indicator="GCaMP6s", frame_rate=30.0, neuron_ids=range(50))
write_nwb(rec, out, overwrite=True, species="Mus musculus", subject_age="P90D", brain_area="VISp")
print(f"wrote {out}")

# ------------------------------------------- analyse with plain pynwb only
with NWBHDF5IO(out, "r") as io:
    nwb = io.read()
    units = nwb.units.to_dataframe()
    units["rate_hz"] = units["spike_times"].apply(len) / 5.0
    print(units.groupby("population")["rate_hz"].describe()[["count", "mean", "std"]])

    # irregularity: coefficient of variation of inter-spike intervals
    isi_cv = [np.std(np.diff(st)) / np.mean(np.diff(st))
              for st in units["spike_times"] if len(st) > 3]
    print(f"median ISI CV = {np.median(isi_cv):.2f}  (~1 means irregular, Poisson-like firing)")

    sim = nwb.processing["simulation"]
    for name in ("connectivity_exc_to_inh", "connectivity_inh_to_exc"):
        t = sim[name].to_dataframe()
        print(f"{name}: {len(t)} synapses, mean weight {t['weight'].mean() * 1e3:+.2f} mV")
