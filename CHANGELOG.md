# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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
