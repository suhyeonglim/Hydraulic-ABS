"""Replay the trained pressure operators and identify four valve capacities."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")

import numpy as np
import tensorflow as tf

from basis_lpa import BatchLPABasisMechanical, BatchLPABasisPressure
from config import ABS4_P_AMB, TF_DTYPE
from operator_net_mc_port import MCPortOperatorNet
from operator_net_wc_port import WCPortOperatorNet

DATA = Path(__file__).resolve().parents[1] / "data"
DT = getattr(tf, TF_DTYPE)
ACTIVE = slice(48, 193)


def load_network(network, prefix, checkpoint):
    with np.load(DATA / "normalization.npz") as stats:
        net = network(
            phys_mean=stats[f"{prefix}_physical_mean"],
            phys_std=stats[f"{prefix}_physical_std"],
            ext_mean=stats[f"{prefix}_external_mean"],
            ext_std=stats[f"{prefix}_external_std"],
        )
    net(tf.zeros((1, net.param_dim + net.ext_dim), DT), training=False)
    net.load_weights(checkpoint)
    return net


def make_rollout(master, wheels):
    """Exchange master- and wheel-cylinder pressures over 20 segments."""
    mechanics = BatchLPABasisMechanical(T_seg=0.05, Nt=13, gamma=1.0, max_order=8)
    pressure = BatchLPABasisPressure(T_seg=0.05, Nt=13, gamma=1.0, max_order=8)
    ambient = tf.constant(ABS4_P_AMB, DT)

    def continuous_rates(rates, previous):
        if previous is None:
            return rates
        return tf.concat([previous[:, :, None], rates[:, :, 1:]], axis=-1)

    @tf.function(reduce_retracing=True)
    def exchange(mc, wc, forces, pedal, inlet, outlet, pump, rest,
                 x, v, pm, pw, last_mc, last_wc, downstream):
        mc_input = tf.concat([mc, forces, pedal, downstream, x, v, pm - ambient], axis=1)
        rates = master(mc_input, training=False) * tf.constant([1e2, 1e7], DT)[None, :, None]
        rates = continuous_rates(rates, last_mc)
        motion = mechanics(rates[:, :1], x, v)
        pm_next = pressure(rates[:, 1:], pm)["p"][..., 0]
        pm_next = tf.where(rest, ambient, pm_next)
        x_next = tf.where(rest, tf.constant(0.0, DT), motion["x"][:, -1, :])
        v_next = tf.where(rest, tf.constant(0.0, DT), motion["xdot"][:, -1, :])
        mc_end = tf.where(rest, tf.constant(0.0, DT), rates[:, :, -1])

        boundary = tf.concat([pm_next[:, :1], pm_next[:, -1:]], axis=1) - ambient
        wc_input = tf.concat([wc, boundary, inlet, outlet, pump, pw - ambient], axis=1)
        wheel_rates = continuous_rates(wheels(wc_input, training=False) * 1e7, last_wc)
        pw_next = pressure(wheel_rates, pw)["p"]
        pw_next = tf.where(rest[:, :, None], ambient, pw_next)
        wc_end = tf.where(rest, tf.constant(0.0, DT), wheel_rates[:, :, -1])
        return x_next, v_next, pm_next, pw_next, mc_end, wc_end

    def rollout(mc, wc, force, pedal, inlet, outlet, pump, rest):
        x = tf.zeros_like(force[:, :1])
        v = tf.zeros_like(x)
        pm = tf.fill(tf.shape(x), ambient)
        pw = tf.repeat(pm, 4, axis=1)
        last_mc = last_wc = None
        segments = []
        for k in range(20):
            initial = tf.reduce_mean(pw - ambient, axis=1, keepdims=True)
            downstream = tf.repeat(initial, 2, axis=1)
            # Hold the initial state fixed during the four Picard iterations.
            for iteration in range(4):
                nx, nv, m, w, end_mc, end_wc = exchange(
                    mc, wc, force[:, k:k+2], pedal, inlet[:, k], outlet[:, k],
                    pump[:, k:k+1], rest[:, k:k+1], x, v, pm, pw, last_mc, last_wc,
                    downstream,
                )
                if iteration < 3:
                    mean_pressure = tf.reduce_mean(w - ambient, axis=-1)
                    endpoints = tf.concat([mean_pressure[:, :1], mean_pressure[:, -1:]], axis=1)
                    downstream = 0.5 * downstream + 0.5 * endpoints
            x, v, pm, pw = nx, nv, m[:, -1:], w[:, -1, :]
            last_mc, last_wc = end_mc, end_wc
            segment = tf.concat([m[..., None], w], axis=-1)
            segments.append(segment[:, 1:] if k else segment)
        return tf.concat(segments, axis=1)

    return rollout


def load_inputs():
    with np.load(DATA / "inputs.npz") as data:
        force = data["fd_bound"]
        # Keep atmospheric equilibrium only until the first nonzero input.
        rest = np.logical_and.accumulate(
            (force[:, :-1] == 0) & (force[:, 1:] == 0) & (data["pump_seg"] == 0), axis=1
        )
        keys = ("phys_mc", "phys", "fd_bound", "pedal", "u_in_seg", "u_out_seg", "pump_seg")
        return [tf.cast(data[key], DT) for key in keys] + [tf.constant(rest)]


def fit(rollout, inputs, case):
    """Start at nominal capacities and fit only the observed alternating command."""
    mc, wc, *commands = [tensor[:1] for tensor in inputs]
    with np.load(DATA / "observations.npz") as data:
        target = tf.constant(data["observed_abs_bar"][case - 1, ACTIVE][None], DT)

    log_scales = tf.Variable(tf.zeros((1, 4), DT))
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.018)
    best_rmse = np.inf
    for step in range(51):
        with tf.GradientTape(watch_accessed_variables=False) as tape:
            tape.watch(log_scales)
            capacities = wc[:, :4] * tf.exp(log_scales)
            wheel_params = tf.concat([capacities, wc[:, 4:]], axis=1)
            port = 2 * tf.reduce_sum(capacities[:, :2], axis=1, keepdims=True)
            master_params = tf.concat([mc[:, :6], port], axis=1)
            predicted = rollout(master_params, wheel_params, *commands)[:, ACTIVE] / 1e5
            loss = tf.reduce_mean(tf.square(predicted - target))
        gradient = tape.gradient(loss, log_scales)
        tf.debugging.assert_all_finite(gradient, "Nonfinite capacity gradient")
        rmse = np.sqrt(float(loss))
        if rmse < best_rmse:
            best_rmse = rmse
            best_scales = tf.exp(log_scales).numpy()[0]
        if step < 50:
            optimizer.apply_gradients([(gradient, log_scales)])
            log_scales.assign(tf.clip_by_value(log_scales, np.log(0.75), np.log(1.25)))

    report = json.loads((DATA / "capacity_results.json").read_bytes())
    archived = report["cases"][case - 1]["fit"]["scales"]
    np.testing.assert_allclose(best_scales, archived, rtol=0, atol=1e-5)
    print(f"Case {case:02d} | RMSE {best_rmse:.3f} bar | capacity scales {best_scales}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mc", type=Path, required=True, help="Master-cylinder weights")
    parser.add_argument("--wc", type=Path, required=True, help="Wheel-cylinder weights")
    parser.add_argument("--fit", type=int, choices=range(1, 6), help="Fit one held-out case")
    args = parser.parse_args()
    master = load_network(MCPortOperatorNet, "mc", args.mc)
    wheels = load_network(WCPortOperatorNet, "wc", args.wc)
    rollout = make_rollout(master, wheels)
    inputs = load_inputs()
    if args.fit:
        fit(rollout, inputs, args.fit)
        return

    predictions = rollout(*inputs).numpy()
    for name, rows in (("heldout", slice(0, 12)), ("additional18", slice(12, 30))):
        with np.load(DATA / f"forward_{name}_predictions.npz") as data:
            np.testing.assert_allclose(predictions[rows], data["pressure_abs_pa"], atol=0.01, rtol=0)
            error = (predictions[rows] - ABS4_P_AMB) / 1e5 - data["reference_gauge_bar"]
            print(f"{name} | RMSE {np.sqrt(np.mean(error[:, ACTIVE]**2)):.3f} bar")


if __name__ == "__main__":
    main()
