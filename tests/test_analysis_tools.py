"""Files must open in the analysis tools named in the README, not only in pynwb."""

import numpy as np
import pytest

from simnwb import SimulationRecord, write_nwb


@pytest.fixture
def sim(tmp_path):
    rng = np.random.default_rng(0)
    rec = SimulationRecord(simulator="numpy", model_name="toy", duration=5.0, dt=1e-4, seed=0)
    for pop, n in (("exc", 8), ("inh", 3)):
        rec.add_population(pop, n)
        # spikes on the dt grid, at least one per neuron
        ids = np.concatenate([np.arange(n), rng.integers(0, n, 100)])
        rec.add_spikes(pop, ids, rng.choice(50000, ids.size, replace=False) * 1e-4)
    t = np.arange(5000) * 1e-3
    rec.add_state("exc", "v", t, rng.standard_normal((t.size, 2)), unit="volts")
    rec.add_calcium("exc", frame_rate=30.0)
    trains = rec.spike_trains("exc") + rec.spike_trains("inh")
    return rec, trains, write_nwb(rec, tmp_path / "sim.nwb")


def test_pynapple(sim):
    nap = pytest.importorskip("pynapple")
    rec, trains, path = sim
    data = nap.load_file(path)
    units = data["units"]
    assert len(units) == len(trains)
    for row, train in enumerate(trains):
        np.testing.assert_allclose(units[row].index.values, train)
    assert data["exc_v"].shape == (5000, 2)
    dff = data["DfOverF/exc"]
    assert dff.shape == (150, 8)
    np.testing.assert_allclose(np.asarray(dff.values), rec.calcium["exc"].dff)
    data.close()  # Windows cannot delete the temporary file while it is open


def test_spikeinterface(sim):
    pytest.importorskip("spikeinterface")
    from spikeinterface.extractors import read_nwb_sorting

    rec, trains, path = sim
    sorting = read_nwb_sorting(path, sampling_frequency=1 / rec.dt, t_start=0.0)
    assert sorting.get_num_units() == len(trains)
    for unit, train in zip(sorting.unit_ids, trains):
        np.testing.assert_array_equal(sorting.get_unit_spike_train(unit), np.round(train / rec.dt))
