import warnings

import numpy as np
import pytest
from pynwb import NWBHDF5IO

from simnwb import SimulationRecord, read_nwb, simulate_calcium, write_nwb


def make_record(seed=0):
    rng = np.random.default_rng(seed)
    rec = SimulationRecord(simulator="numpy", simulator_version="test", model_name="toy",
                           duration=2.0, dt=1e-4, seed=seed)
    rec.add_population("exc", 20, cell_type="LIF", params={"tau_m": (0.02, "seconds")})
    rec.add_population("inh", 5, cell_type="LIF")
    rec.add_parameter("p_connect", 0.1)
    rec.add_parameter("v_th", -0.05, unit="volts")
    for pop, n, rate in (("exc", 20, 5.0), ("inh", 5, 20.0)):
        k = rng.poisson(rate * 2.0 * n)
        rec.add_spikes(pop, rng.integers(0, n, k), rng.uniform(0, 2.0, k))
    t = np.arange(0, 2.0, 1e-3)
    rec.add_state("exc", "v", t, -0.065 + 0.001 * rng.standard_normal((t.size, 3)),
                  neuron_ids=[0, 4, 7], unit="volts")
    pre, post = rng.integers(0, 20, 50), rng.integers(0, 5, 50)
    rec.add_connectivity("ei", "exc", "inh", pre, post, weights=rng.uniform(0, 1e-3, 50),
                         weight_unit="volts", delays=1e-3)
    rec.add_calcium("exc", indicator="GCaMP6f", frame_rate=20.0)
    return rec


def test_roundtrip(tmp_path):
    rec = make_record()
    path = write_nwb(rec, tmp_path / "sim.nwb")
    back = read_nwb(path)

    assert back.simulator == "numpy" and back.model_name == "toy"
    assert back.duration == 2.0 and back.seed == 0
    assert {p: v.size for p, v in back.populations.items()} == {"exc": 20, "inh": 5}
    for pop in ("exc", "inh"):
        for a, b in zip(rec.spike_trains(pop), back.spike_trains(pop)):
            np.testing.assert_allclose(a, b)
    assert back.get_parameters()["p_connect"] == 0.1
    assert back.get_parameters("exc")["tau_m"] == 0.02

    s0, s1 = rec.get_state("exc", "v"), back.get_state("exc", "v")
    np.testing.assert_allclose(s0.data, s1.data)
    np.testing.assert_allclose(s0.times, s1.times, atol=1e-12)
    assert list(s1.neuron_ids) == [0, 4, 7] and s1.unit == "volts"

    c0, c1 = rec.connectivity[0], back.connectivity[0]
    assert (c1.pre, c1.post) == ("exc", "inh")
    np.testing.assert_array_equal(c0.pre_ids, c1.pre_ids)
    np.testing.assert_allclose(c0.weights, c1.weights)
    np.testing.assert_allclose(c1.delays, 1e-3)

    ca0, ca1 = rec.calcium["exc"], back.calcium["exc"]
    np.testing.assert_allclose(ca0.fluorescence, ca1.fluorescence)
    np.testing.assert_allclose(ca0.dff, ca1.dff)
    assert ca1.indicator == "GCaMP6f" and ca1.frame_rate == 20.0


def test_rois_link_to_ground_truth_units(tmp_path):
    rec = make_record()
    path = write_nwb(rec, tmp_path / "sim.nwb")
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        ps = nwb.processing["ophys"]["ImageSegmentation"]["rois_exc"]
        for roi in range(len(ps)):
            row = int(ps["unit_index"][roi])
            assert nwb.units["population"][row] == "exc"
            assert nwb.units["neuron_id"][row] == ps["neuron_id"][roi]


def test_readable_by_plain_pynwb(tmp_path):
    """Generic NWB consumers need nothing from simnwb to find the data."""
    path = write_nwb(make_record(), tmp_path / "sim.nwb")
    with NWBHDF5IO(str(path), "r") as io:
        nwb = io.read()
        assert len(nwb.units) == 25
        assert nwb.acquisition["exc_v"].unit == "volts"
        assert nwb.processing["ophys"]["DfOverF"]["exc"].data.shape == (40, 20)


def test_nwbinspector_no_critical_issues(tmp_path):
    nwbinspector = pytest.importorskip("nwbinspector")
    path = write_nwb(make_record(), tmp_path / "sim.nwb", species="Mus musculus", subject_age="P90D")
    msgs = list(nwbinspector.inspect_nwbfile(nwbfile_path=str(path)))
    print("\n".join(f"{m.importance.name}: {m.message}" for m in msgs))
    critical = [m for m in msgs if m.importance.name in ("CRITICAL", "PYNWB_VALIDATION")]
    assert not critical, [m.message for m in critical]


def test_calcium_single_spike_amplitude():
    _, _, dff, p = simulate_calcium([[0.5]], duration=3.0, frame_rate=1000.0,
                                    indicator="GCaMP6s", noise_std=0.0, f0_cv=0.0)
    assert dff.max() == pytest.approx(p["dff_per_ap"], rel=0.01)
    assert dff[:499].max() == 0.0  # causal: no signal before the spike


def test_calcium_saturates():
    burst = [np.linspace(0.1, 0.2, 100)]
    _, _, dff, p = simulate_calcium(burst, duration=1.0, indicator="GCaMP6f", noise_std=0.0)
    assert dff.max() < p["dff_max"]
    assert dff.max() < 100 * p["dff_per_ap"]


def test_validation_errors():
    rec = SimulationRecord(duration=1.0)
    with pytest.raises(KeyError):
        rec.add_spikes("nope", [0], [0.1])
    rec.add_population("exc", 3)
    with pytest.raises(ValueError):
        rec.add_spikes("exc", [5], [0.1])
    with pytest.raises(ValueError):
        rec.add_population("exc", 3)


def test_calcium_noise_is_independent_between_populations():
    rec = SimulationRecord(duration=20.0, seed=0)
    for pop in ("exc", "inh"):
        rec.add_population(pop, 20)  # no spikes, so dF/F is pure noise
    exc, inh = rec.add_calcium("exc"), rec.add_calcium("inh")
    corr = np.corrcoef(exc.dff.T, inh.dff.T)[:20, 20:]
    assert np.abs(np.diag(corr)).max() < 0.25  # was 1.0 when both reused the record's seed
    assert not np.allclose(exc.params["F0"], inh.params["F0"])


def test_calcium_noise_is_reproducible():
    a, b = make_record(seed=3).calcium["exc"], make_record(seed=3).calcium["exc"]
    np.testing.assert_array_equal(a.dff, b.dff)
    assert not np.array_equal(a.dff, make_record(seed=4).calcium["exc"].dff)

    # the seed stored in the file is enough to regenerate the traces
    trains = make_record(seed=3).spike_trains("exc")
    _, _, dff, _ = simulate_calcium(trains, 2.0, frame_rate=20.0, indicator="GCaMP6f",
                                    seed=a.params["seed"])
    np.testing.assert_allclose(dff, a.dff)


def test_underscore_in_population_names(tmp_path):
    rec = SimulationRecord(duration=1.0, dt=1e-4, seed=0)
    rec.add_population("L23_exc", 3)
    rec.add_population("L23", 2)
    rec.add_spikes("L23_exc", [0, 2], [0.1, 0.2])
    t = np.arange(10) * 1e-3
    rec.add_state("L23_exc", "V_m", t, np.zeros((10, 1)), unit="volts")
    rec.add_state("L23", "V_m", t, np.ones((10, 1)), unit="volts")
    rec.add_connectivity("L23_exc_to_L23", "L23_exc", "L23", [0, 1], [1, 0])
    rec.add_calcium("L23_exc")
    back = read_nwb(write_nwb(rec, tmp_path / "names.nwb"))
    assert list(back.populations) == ["L23_exc", "L23"]
    np.testing.assert_allclose(back.spike_trains("L23_exc")[2], [0.2])
    assert back.get_state("L23_exc", "V_m").data.max() == 0
    assert back.get_state("L23", "V_m").data.min() == 1
    assert (back.connectivity[0].pre, back.connectivity[0].post) == ("L23_exc", "L23")
    assert back.calcium["L23_exc"].dff.shape == (30, 3)


def test_ambiguous_state_names_rejected():
    """'a_b' + 'c' and 'a' + 'b_c' would both be stored as 'a_b_c'."""
    rec = SimulationRecord(duration=1.0)
    rec.add_population("a_b", 1)
    rec.add_population("a", 1)
    rec.add_state("a_b", "c", [0.0], [[1.0]])
    with pytest.raises(ValueError, match="a_b_c"):
        rec.add_state("a", "b_c", [0.0], [[2.0]])


@pytest.mark.parametrize("times", [[-5.0, 0.5], [0.5, 99.0], [0.5, np.nan]])
def test_impossible_spike_times_warn(times):
    rec = SimulationRecord(duration=1.0)
    rec.add_population("exc", 1)
    with pytest.warns(UserWarning, match="1 spike time.*'exc'"):
        rec.add_spikes("exc", [0, 0], times)


def test_valid_spike_times_do_not_warn():
    rec = SimulationRecord(duration=1.0)
    rec.add_population("exc", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rec.add_spikes("exc", [0, 0], [0.0, 1.0])


def test_minimal_record(tmp_path):
    """No parameters, no states, no calcium: must still write and read back."""
    rec = SimulationRecord(duration=1.0, dt=1e-4)
    rec.add_population("exc", 2)
    rec.add_spikes("exc", [0, 1, 0], [0.1, 0.2, 0.3])
    back = read_nwb(write_nwb(rec, tmp_path / "min.nwb"))
    np.testing.assert_allclose(back.spike_trains("exc")[0], [0.1, 0.3])
    assert back.parameters == [] and back.states == [] and back.calcium == {}


def test_empty_record(tmp_path):
    back = read_nwb(write_nwb(SimulationRecord(), tmp_path / "empty.nwb"))
    assert back.populations == {}
