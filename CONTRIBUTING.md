# Contributing to simnwb

Thanks for helping! Bug reports, adapters for new simulators and
improvements to the calcium model are all welcome.

## Development setup

```bash
git clone https://github.com/MrunmayeeWankhede/simnwb.git
cd simnwb
python -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

## Making a change

1. Open an issue first for anything larger than a small fix, so we can agree
   on the approach.
2. Create a branch, make your change, and add tests in `tests/`.
3. Make sure `pytest` passes and that files you write still pass
   `nwbinspector` with no critical issues.
4. Add a line under `[Unreleased]` in `CHANGELOG.md`.
5. Open a pull request.

## Adding a simulator adapter

Adapters live in `src/simnwb/adapters/`. An adapter only has to build a
`SimulationRecord` (see `adapters/brian2.py`): populations, spikes in seconds,
state variables in SI units, connectivity, and parameters. Keep the simulator
an optional dependency (`[project.optional-dependencies]` in `pyproject.toml`)
and skip its tests with `pytest.importorskip` when it is not installed.

## Releasing (maintainers)

1. Update the version in `pyproject.toml`, `src/simnwb/__init__.py` and
   `CITATION.cff`, and move `[Unreleased]` entries in `CHANGELOG.md`.
2. Commit, then tag: `git tag v0.X.Y && git push --tags`.
3. Publish a GitHub release from the tag; the `release` workflow uploads to PyPI.
