# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- NEST adapter (`simnwb.adapters.nest.from_nest`) for NEST 3.x: spikes and
  multimeter recordings routed to populations by node ID, SI unit conversion,
  per-population neuron model and parameters, and ground-truth connectivity
  via `nest.GetConnections` with weight units chosen by the postsynaptic model.
- `nest` optional extra and a Brunel balanced-network example.
- README overview figure and Zenodo DOI.
- README section on related work (ndx-simulation-output, SONATA).
- Tests that exported files open in pynapple and SpikeInterface.
- `add_spikes` warns when spike times are negative, NaN or after the end of the
  simulation.

### Changed
- Population names may now contain `_`, e.g. `L23_exc`. simnwb 0.1.0 cannot read
  files that use such names; other NWB tools can.

### Fixed
- `add_calcium` reused the record's seed for every population, so populations of
  the same size got identical noise and baselines. Each population now has its
  own seed. Synthetic traces for a given `seed` therefore differ from 0.1.0.

## [0.1.0] - 2026-12-16

### Added
- `SimulationRecord`: simulator-agnostic container for populations, spikes,
  state variables, ground-truth connectivity, synthetic calcium and parameters.
- `write_nwb` / `to_nwbfile`: export to standard NWB (units, acquisition,
  ophys, and a `simulation` processing module for metadata and ground truth).
- `read_nwb` / `from_nwbfile`: lossless round-trip back to `SimulationRecord`.
- Synthetic calcium forward model with approximate GCaMP6s, GCaMP6f, jGCaMP7f
  and jGCaMP8m presets; each ROI links to its ground-truth `units` row.
- Brian2 adapter (`simnwb.adapters.brian2.from_brian2`).
- Example: sparse E/I LIF network exported and analysed with plain pynwb.
