import numpy as np
import pytest

b2 = pytest.importorskip("brian2")

from simnwb import read_nwb, write_nwb  # noqa: E402
from simnwb.adapters.brian2 import from_brian2  # noqa: E402


def run_network():
    from brian2 import (NeuronGroup, Network, PoissonInput, SpikeMonitor, StateMonitor, Synapses,
                        defaultclock, ms, mV, prefs, seed)
    prefs.codegen.target = "numpy"
    seed(1)
    defaultclock.dt = 0.1 * ms
    tau, v_th = 10 * ms, -50 * mV
    eqs = "dv/dt = (-70*mV - v) / tau : volt (unless refractory)"
    E = NeuronGroup(40, eqs, threshold="v > v_th", reset="v = -70*mV", refractory=2 * ms,
                    method="exact", namespace={"tau": tau, "v_th": v_th})
    I = NeuronGroup(10, eqs, threshold="v > v_th", reset="v = -70*mV", refractory=1 * ms,
                    method="exact", namespace={"tau": tau, "v_th": v_th})
    E.v = I.v = -70 * mV
    drive_e = PoissonInput(E, "v", 50, 40 * b2.Hz, weight=1.0 * mV)
    drive_i = PoissonInput(I, "v", 50, 40 * b2.Hz, weight=1.0 * mV)
    S = Synapses(E, I, "w : volt", on_pre="v += w")
    S.connect(p=0.2)
    S.w = 0.5 * mV
    S.delay = 1 * ms
    spE, spI = SpikeMonitor(E), SpikeMonitor(I)
    vm = StateMonitor(E, "v", record=[0, 1, 2])
    net = Network(E, I, drive_e, drive_i, S, spE, spI, vm)
    net.run(300 * ms)
    return dict(groups={"exc": E, "inh": I}, spike_monitors={"exc": spE, "inh": spI},
                state_monitors={"exc": vm}, synapses={"ei": S},
                namespace={"tau": tau, "v_th": v_th}), (spE, vm, S)


def test_brian2_roundtrip(tmp_path):
    kwargs, (spE, vm, S) = run_network()
    rec = from_brian2(model_name="ei_test", seed=1, **kwargs)
    assert rec.duration == pytest.approx(0.3)
    assert len(rec.spikes["exc"].times) == spE.num_spikes > 0

    rec.add_calcium("exc", indicator="GCaMP6f", frame_rate=30.0)
    back = read_nwb(write_nwb(rec, tmp_path / "b2.nwb"))

    assert back.simulator == "brian2"
    p = back.get_parameters()
    assert p["tau"] == pytest.approx(0.01)
    assert p["v_th"] == pytest.approx(-0.05)
    assert "dv/dt" in back.get_parameters("exc")["equations"]
    assert back.get_parameters("exc")["threshold"] == "v > v_th"
    assert back.get_parameters("ei")["on_pre"] == "v += w"

    v = back.get_state("exc", "v")
    assert v.unit == "volts"
    np.testing.assert_allclose(v.data, np.asarray(vm.v_).T)

    c = back.connectivity[0]
    np.testing.assert_array_equal(c.pre_ids, np.asarray(S.i[:]))
    np.testing.assert_allclose(c.weights, 0.5e-3)
    assert c.weight_unit == "volts"
    assert back.calcium["exc"].dff.shape == (9, 40)
