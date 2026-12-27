# simnwb

[![tests](https://github.com/MrunmayeeWankhede/simnwb/actions/workflows/tests.yml/badge.svg)](https://github.com/MrunmayeeWankhede/simnwb/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/simnwb.svg)](https://pypi.org/project/simnwb/)
[![License: BSD-3-Clause](https://img.shields.io/badge/license-BSD--3--Clause-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25307011.svg)](https://doi.org/10.5281/zenodo.25307011)

**Export simulated neural data to NWB, so the analysis code you use on real recordings works on your model unchanged, and so analysis methods can be benchmarked against known ground truth.**

![simnwb output from a Brian2 network of 500 LIF neurons: a spike raster of excitatory and inhibitory neurons, synthetic jGCaMP8m calcium traces with the true spike times marked under each trace, and one neuron's membrane potential, with a vertical line drawn at each spike. Each panel is labelled with where it is stored in the NWB file.](https://raw.githubusercontent.com/MrunmayeeWankhede/simnwb/main/docs/simnwb.png)

<sub>A Brian2 network exported with simnwb. Synthetic data: every calcium bump comes from a known spike (white ticks). In the membrane potential panel, spikes are drawn up to −42 mV so they are easy to see; the model neurons reset at threshold, so the values stored in the file stay below that.</sub>

Recorded data in neuroscience has a standard format, [NWB](https://www.nwb.org). Simulator output (Brian2, NEST, NEURON, Jaxley, ...) doesn't. simnwb closes that gap:

| What the simulation produced | Where it goes in NWB | Who can read it |
|---|---|---|
| Spike times per neuron | `units` (+ `population`, `neuron_id` columns, `resolution = dt`) | pynapple, SpikeInterface, any NWB tool |
| Recorded state variables (V<sub>m</sub>, currents, ...) | `acquisition/<pop>_<var>` `TimeSeries`, SI units | any NWB tool |
| **Synthetic calcium imaging** (forward model from spikes) | `processing/ophys` `Fluorescence` + `DfOverF` | tools that start from ROI traces, e.g. spike inference (CASCADE, OASIS). There is no raw movie, so motion correction and ROI detection don't apply |
| **Ground-truth link** from each ROI to its spikes | `unit_index` column on each ROI | benchmarking spike inference |
| **Ground-truth connectivity** (pre, post, weight, delay) | `processing/simulation/connectivity_<name>` | benchmarking connectivity inference |
| Model parameters, equations, simulator + version, seed | `processing/simulation/model_parameters`, `general/data_collection` | reproducibility |

Files open in any NWB reader, and `simnwb.read_nwb()` round-trips them back into a `SimulationRecord`.

## Install

```bash
pip install simnwb            # core
pip install "simnwb[brian2]"  # with the Brian2 adapter
```

The NEST adapter (Linux and macOS) is not on PyPI yet. Until the next release, install it from GitHub:

```bash
pip install "simnwb[nest] @ git+https://github.com/MrunmayeeWankhede/simnwb"
```

For development: `pip install -e ".[dev]"`, then `pytest`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Quick start (any simulator)

```python
from simnwb import SimulationRecord, write_nwb, read_nwb

rec = SimulationRecord(simulator="my_sim", model_name="ring_attractor", duration=10.0, dt=1e-4, seed=0)
rec.add_population("exc", 800, cell_type="LIF", params={"tau_m": (0.02, "seconds")})
rec.add_parameter("p_connect", 0.1)
rec.add_spikes("exc", neuron_ids, spike_times)                 # flat arrays, seconds
rec.add_state("exc", "v", t, v, neuron_ids=[0, 1, 2], unit="volts")  # v: (time, neurons)
rec.add_connectivity("ee", "exc", "exc", pre, post, weights=w, weight_unit="volts", delays=d)
rec.add_calcium("exc", indicator="GCaMP6s", frame_rate=30.0)   # synthetic imaging

write_nwb(rec, "sim.nwb", species="Mus musculus", subject_age="P90D", brain_area="VISp")
rec2 = read_nwb("sim.nwb")
```

## Brian2

```python
from simnwb.adapters.brian2 import from_brian2

rec = from_brian2(groups={"exc": E, "inh": I},
                  spike_monitors={"exc": spE, "inh": spI},
                  state_monitors={"exc": vm},
                  synapses={"ee": S_ee, "ei": S_ei},
                  namespace={"tau": tau, "v_th": v_th})
```

The adapter captures population sizes, neuron equations, threshold and reset code, refractoriness, the integration method, spikes, state variables (converted to SI), synaptic connectivity with weights and delays, `dt`, duration and the Brian2 version. For a full example, see [examples/brian2_ei_network.py](examples/brian2_ei_network.py). It simulates a 500-neuron E/I network, exports it, then analyses the file with plain `pynwb` only (≈8 Hz excitatory / 11 Hz inhibitory firing; synthetic dF/F correlates with ground-truth spikes at r ≈ 0.96).

## NEST

```python
from simnwb.adapters.nest import from_nest

rec = from_nest(populations={"exc": E, "inh": I},
                spike_recorders=sr,          # one recorder, or a list
                multimeters=mm)              # may span several populations
```

The adapter routes recorder and multimeter events to the right population by node ID. It converts NEST's units (ms, mV, pA, nS, pF) to SI, and stores each population's neuron model and its uniform parameters (`tau_m`, `C_m`, `V_th`, ...); parameters that vary across neurons are listed by name. It collects ground-truth connectivity between every pair of populations with `nest.GetConnections`; pass `connections=None` to skip that for very large networks, or `{name: (pre, post)}` to choose pairs. Weight units follow the postsynaptic model: amperes for `*_psc_*`, siemens for `*_cond_*`, volts for `*_psc_delta`. Tested with NEST 3.10. For a full example, see [examples/nest_brunel_network.py](examples/nest_brunel_network.py), a Brunel-style balanced network firing irregularly at ≈5–6 Hz.

## Synthetic calcium model

For each neuron, `c(t) = Σ h(t − tₛ)` is a double-exponential kernel normalised to a peak of 1 per spike. It goes through a Hill saturation, `dF/F = dff_max · cⁿ / (cⁿ + Kⁿ)`, with `K` chosen so that one isolated spike gives `dff_per_ap`. The model then adds a lognormal per-ROI baseline `F0` and Gaussian noise. The kernel is evaluated exactly at frame times, so sub-frame spike timing is kept. Presets: `GCaMP6s`, `GCaMP6f`, `jGCaMP7f`, `jGCaMP8m`. **The preset values are rough orders of magnitude for benchmarking, not calibrated sensor models**. Override any of them with a keyword argument.

Baselines and noise are reproducible: each population gets its own seed, derived from the record's `seed` and the population name, so noise is independent between populations.

## Related work

- [ndx-simulation-output](https://github.com/catalystneuro/ndx-simulation-output) is an NWB extension for large-scale simulations. It stores continuous data, such as membrane potential, from many compartments of many cells, and converts to and from SONATA. Use it for multi-compartment recordings.
- [SONATA](https://github.com/AllenInstitute/sonata) is a format for describing network models, configuring simulations and storing their output. Use it to share a model between simulators.

simnwb covers a different need: it writes standard NWB types that analysis tools read without an extension, and adds synthetic calcium imaging linked to the true spikes and connectivity.

## Status and roadmap

v0.1 covers the core writer and reader, the Brian2 adapter and the calcium model, tested by round-trip and `nwbinspector` checks. The NEST adapter is on `main` and will ship in the next release.

Next steps:
- [x] NEST adapter (spike recorders, multimeters, `GetConnections`)
- [ ] NEURON / NetPyNE and Jaxley adapters
- [ ] Synthetic extracellular recordings (e.g. via MEArec) → `ecephys` with ground-truth units, for spike-sorting benchmarks
- [ ] Stimulus and trial structure (`intervals/trials`), so trial-based analysis code works too
- [ ] Neuropil contamination, motion and photobleaching in the calcium model, and calibrated indicator presets
- [ ] Chunked / lazy writing for large networks (`H5DataIO` compression, iterative writes)
- [ ] A typed replacement for the generic `simulation` tables, building on ndx-simulation-output where it fits, proposed to the NWB community

Open question for the community: DANDI requires a biological subject (species, age, sex). In-silico data has none. For now we describe the *modelled* animal, and `sex` is set to `"U"`.

## Citing

If simnwb helps your work, please cite it via its Zenodo DOI, [10.5281/zenodo.25307011](https://doi.org/10.5281/zenodo.25307011) (always the latest version; each release also has its own version DOI on Zenodo). See also [CITATION.cff](CITATION.cff).

## License

BSD 3-Clause; see [LICENSE](LICENSE).
