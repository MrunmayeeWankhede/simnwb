"""Forward model from spike trains to synthetic calcium-imaging fluorescence.

Model (per neuron):

    c(t)   = sum_spikes h(t - t_s),  h(t) = (exp(-t/tau_decay) - exp(-t/tau_rise)) / peak
    dF/F   = dff_max * c^n / (c^n + K^n)          (Hill saturation)
    F(t)   = F0 * (1 + dF/F) + F0 * noise_std * N(0, 1)

``K`` is chosen so that one isolated spike yields ``dff_per_ap``. The kernel is
evaluated exactly at frame times (sub-frame spike timing is kept), using a
two-exponential recursion, so cost is O(n_frames * n_neurons + n_spikes).

Indicator presets are rough, literature-order-of-magnitude values meant for
benchmarking pipelines, not for quantitative claims about a specific sensor.
Override any of them with keyword arguments.
"""

from __future__ import annotations

import numpy as np

INDICATORS: dict[str, dict[str, float]] = {
    # tau_rise, tau_decay in seconds; dff_per_ap and dff_max as fractions
    "GCaMP6s": dict(tau_rise=0.08, tau_decay=1.5, dff_per_ap=0.25, dff_max=10.0, hill_n=2.0),
    "GCaMP6f": dict(tau_rise=0.02, tau_decay=0.35, dff_per_ap=0.15, dff_max=6.0, hill_n=2.0),
    "jGCaMP7f": dict(tau_rise=0.015, tau_decay=0.25, dff_per_ap=0.20, dff_max=8.0, hill_n=2.0),
    "jGCaMP8m": dict(tau_rise=0.005, tau_decay=0.12, dff_per_ap=0.30, dff_max=8.0, hill_n=2.0),
}

DEFAULTS = dict(noise_std=0.05, f0_mean=100.0, f0_cv=0.2)


def _exp_state(trains, frame_times, tau):
    """s[k, i] = sum_{t_s <= frame_times[k]} exp(-(frame_times[k] - t_s) / tau)."""
    n_frames, n = len(frame_times), len(trains)
    inc = np.zeros((n_frames, n))
    for i, ts in enumerate(trains):
        ts = np.asarray(ts, float)
        ts = ts[(ts >= 0) & (ts <= frame_times[-1])]
        if ts.size == 0:
            continue
        k = np.searchsorted(frame_times, ts, side="left")  # first frame at/after the spike
        np.add.at(inc[:, i], k, np.exp(-(frame_times[k] - ts) / tau))
    decay = np.exp(-np.diff(frame_times, prepend=frame_times[0]) / tau)
    s = np.empty_like(inc)
    acc = np.zeros(n)
    for k in range(n_frames):
        acc = acc * decay[k] + inc[k]
        s[k] = acc
    return s


def simulate_calcium(spike_trains, duration, frame_rate=30.0, indicator="GCaMP6s",
                     seed=None, **overrides):
    """Return ``(frame_times, F, dff, params)``.

    ``spike_trains`` is a list of arrays of spike times (seconds), one per ROI.
    ``F`` and ``dff`` have shape (n_frames, n_rois). ``dff`` is the noisy dF/F
    computed with the true per-ROI baseline ``F0`` (stored in ``params``).
    """
    if indicator not in INDICATORS and not {"tau_rise", "tau_decay", "dff_per_ap"} <= overrides.keys():
        raise ValueError(f"unknown indicator {indicator!r}; choose from {sorted(INDICATORS)} "
                         "or pass tau_rise, tau_decay, dff_per_ap explicitly")
    p = {**DEFAULTS, **INDICATORS.get(indicator, dict(dff_max=8.0, hill_n=2.0)), **overrides}
    tr, td = p["tau_rise"], p["tau_decay"]
    if not 0 < tr < td:
        raise ValueError("need 0 < tau_rise < tau_decay")
    if not 0 < p["dff_per_ap"] < p["dff_max"]:
        raise ValueError("need 0 < dff_per_ap < dff_max")

    n_frames = int(np.floor(duration * frame_rate + 1e-9))
    if n_frames < 1:
        raise ValueError("duration too short for one frame")
    frame_times = np.arange(n_frames) / frame_rate
    n = len(spike_trains)

    t_peak = np.log(td / tr) * td * tr / (td - tr)
    peak = np.exp(-t_peak / td) - np.exp(-t_peak / tr)
    c = (_exp_state(spike_trains, frame_times, td) - _exp_state(spike_trains, frame_times, tr)) / peak
    c = np.clip(c, 0, None)

    hn = p["hill_n"]
    K = (p["dff_max"] / p["dff_per_ap"] - 1.0) ** (1.0 / hn)
    cn = c ** hn
    dff_clean = p["dff_max"] * cn / (cn + K ** hn)

    rng = np.random.default_rng(seed)
    f0 = p["f0_mean"] * rng.lognormal(0.0, p["f0_cv"], size=n) if p["f0_cv"] > 0 else np.full(n, p["f0_mean"])
    noise = rng.standard_normal((n_frames, n)) * p["noise_std"]
    dff = dff_clean + noise
    F = f0 * (1.0 + dff)

    params = {**p, "indicator": indicator, "frame_rate": frame_rate, "hill_K": K,
              "seed": seed, "F0": f0.tolist()}
    return frame_times, F, dff, params
