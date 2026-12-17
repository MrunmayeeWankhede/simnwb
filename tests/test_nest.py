import numpy as np
import pytest

nest = pytest.importorskip("nest")

from simnwb import read_nwb, write_nwb  # noqa: E402
from simnwb.adapters.nest import from_nest  # noqa: E402


@pytest.fixture
def net():
    nest.set_verbosity("M_ERROR")
    nest.ResetKernel()
    nest.rng_seed = 5
    nest.resolution = 0.1
    E = nest.Create("iaf_psc_alpha", 6, params={"I_e": 400.0})
    E.V_th = [-55.0, -54.0, -55.0, -53.0, -55.0, -55.0]  # varies -> not stored as uniform
    I = nest.Create("iaf_cond_exp", 3, params={"I_e": 600.0})
    sr = nest.Create("spike_recorder")
    mm = nest.Create("multimeter", params={"record_from": ["V_m"], "interval": 1.0})
    nest.Connect(E + I, sr)
    nest.Connect(mm, E[1:3] + I[0:1])  # one multimeter spanning both populations
    nest.Connect(E, I, {"rule": "all_to_all"}, {"weight": 2.0, "delay": 1.5})
    nest.Connect(I, E, {"rule": "fixed_indegree", "indegree": 1},
                 {"weight": -5.0, "delay": nest.random.uniform(1.0, 2.0)})
    nest.Simulate(200.0)
    return dict(E=E, I=I, sr=sr, mm=mm)


def test_metadata_and_parameters(net):
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, [net["sr"]], [net["mm"]])
    assert rec.simulator == "nest" and rec.simulator_version == nest.__version__
    assert rec.duration == pytest.approx(0.2) and rec.dt == pytest.approx(1e-4)
    assert rec.seed == 5
    assert {p: v.size for p, v in rec.populations.items()} == {"exc": 6, "inh": 3}
    pe = rec.get_parameters("exc")
    assert pe["model"] == "iaf_psc_alpha"
    assert pe["tau_m"] == pytest.approx(0.01)  # 10 ms
    assert pe["C_m"] == pytest.approx(250e-12)  # 250 pF
    assert pe["I_e"] == pytest.approx(400e-12)
    assert "V_th" not in pe and "V_th" in pe["varying_parameters"]
    assert "V_m" not in pe  # state, not a parameter
    units = {(p.scope, p.name): p.unit for p in rec.parameters}
    assert units[("exc", "tau_m")] == "seconds" and units[("exc", "C_m")] == "farads"


def test_spikes_routed_and_converted(net):
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, net["sr"])
    ev = net["sr"].get("events")
    total = sum(rec.spikes[p].times.size for p in rec.spikes)
    assert total == len(ev["times"]) > 0
    first_i = int(net["I"].global_id[0])
    gt = np.sort(ev["times"][ev["senders"] == first_i]) * 1e-3
    np.testing.assert_allclose(rec.spike_trains("inh")[0], gt)


def test_multimeter_split_across_populations(net):
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, multimeters=net["mm"])
    ve, vi = rec.get_state("exc", "V_m"), rec.get_state("inh", "V_m")
    assert list(ve.neuron_ids) == [1, 2] and list(vi.neuron_ids) == [0]
    assert ve.unit == "volts"
    assert ve.data.shape == (199, 2)  # samples at 1..199 ms
    ev = net["mm"].get("events")
    gid = int(net["E"].global_id[1])
    np.testing.assert_allclose(ve.data[:, 0], ev["V_m"][ev["senders"] == gid] * 1e-3)
    assert np.all(ve.data < -0.04) and np.all(ve.data > -0.08)


def test_connectivity_units_depend_on_postsynaptic_model(net):
    rec = from_nest({"exc": net["E"], "inh": net["I"]})
    conns = {c.name: c for c in rec.connectivity}
    assert set(conns) == {"exc_to_inh", "inh_to_exc"}  # empty pairs skipped
    ei, ie = conns["exc_to_inh"], conns["inh_to_exc"]
    assert ei.pre_ids.size == 18
    assert ei.weight_unit == "siemens"  # onto iaf_cond_exp: nS
    np.testing.assert_allclose(ei.weights, 2e-9)
    np.testing.assert_allclose(ei.delays, 1.5e-3)
    assert ie.weight_unit == "amperes"  # onto iaf_psc_alpha: pA
    np.testing.assert_allclose(ie.weights, -5e-12)
    assert np.all((ie.delays >= 1e-3) & (ie.delays <= 2e-3))
    assert sorted(ie.post_ids.tolist()) == list(range(6))  # indegree 1


def test_roundtrip_with_calcium(net, tmp_path):
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, [net["sr"]], [net["mm"]],
                    namespace={"note": "test network"})
    rec.add_calcium("exc", indicator="GCaMP6f", frame_rate=30.0)
    back = read_nwb(write_nwb(rec, tmp_path / "nest.nwb"))
    assert back.simulator == "nest"
    assert back.get_parameters()["note"] == "test network"
    for pop in ("exc", "inh"):
        for a, b in zip(rec.spike_trains(pop), back.spike_trains(pop)):
            np.testing.assert_allclose(a, b)
    np.testing.assert_allclose(back.get_state("inh", "V_m").data, rec.get_state("inh", "V_m").data)
    assert {c.name for c in back.connectivity} == {"exc_to_inh", "inh_to_exc"}
    assert back.calcium["exc"].dff.shape == (6, 6)


def test_explicit_connections_and_skip(net):
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, connections=None)
    assert rec.connectivity == []
    rec = from_nest({"exc": net["E"], "inh": net["I"]}, connections={"ee": ("exc", "exc")})
    assert rec.connectivity[0].name == "ee" and rec.connectivity[0].pre_ids.size == 0


def test_mixed_models_rejected(net):
    with pytest.raises(ValueError, match="mixes neuron models"):
        from_nest({"all": net["E"] + net["I"]})


def test_delta_synapse_weights_in_volts():
    nest.ResetKernel()
    a = nest.Create("iaf_psc_delta", 2)
    nest.Connect(a[0:1], a[1:2], syn_spec={"weight": 0.5})
    nest.Simulate(10.0)
    rec = from_nest({"pop": a})
    c = rec.connectivity[0]
    assert c.weight_unit == "volts"
    np.testing.assert_allclose(c.weights, 0.5e-3)
