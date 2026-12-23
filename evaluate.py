"""Compute the paper's pressure and calibration metrics from archived simulations."""
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"


def active_window(time_s):
    np.testing.assert_allclose(time_s, np.arange(241) / 240, atol=1e-7)
    return slice(48, 193)  # 0.2 to 0.8 seconds, including both endpoints


def forward_errors():
    for name, count in (("heldout", 12), ("additional18", 18)):
        with np.load(DATA / f"forward_{name}_predictions.npz") as data:
            active = active_window(data["time_s"])
            gauge_bar = (data["pressure_abs_pa"] - 101325.0) / 1e5
            error = gauge_bar - data["reference_gauge_bar"]
        if error.shape != (count, 241, 5):
            raise ValueError(f"Unexpected pressure array in {name}")
        rmse = np.sqrt(np.mean(error[:, active] ** 2))
        print(f"Forward prediction, {count} trajectories: {rmse:.3f} bar RMSE")


def sensitivity_agreement():
    # Compare derivatives on the full 1-ms grid, pooling the five channels.
    with np.load(DATA / "pressure_derivatives.npz") as data:
        parameters = data["parameters"][:4]
        reference = data["openmodelica_FD"].reshape(4, -1)
        estimate = data["surrogate_AD"][:4].reshape(4, -1)
    ref_norm = np.linalg.norm(reference, axis=1)
    est_norm = np.linalg.norm(estimate, axis=1)
    cosines = np.sum(reference * estimate, axis=1) / (ref_norm * est_norm)
    print("Valve sensitivity       Signed cosine    Norm ratio (reference / surrogate)")
    for name, cosine, ratio in zip(parameters, cosines, ref_norm / est_norm):
        print(f"{name:<24}{cosine:.4f}           {ratio:.3f}")


def capacity_recovery():
    report = json.loads((DATA / "capacity_results.json").read_bytes())
    truth = np.array([case["true_scales"] for case in report["cases"]])
    fitted = np.array([case["fit"]["scales"] for case in report["cases"]])
    relative_error = 100 * np.abs(fitted - truth) / truth
    np.testing.assert_allclose(relative_error.mean(), report["parameter_mare_pct"])
    print(f"Valve capacities, {truth.size} estimates: {relative_error.mean():.2f}% mean absolute relative error")

    with np.load(DATA / "pressure_replays.npz") as data:
        active = active_window(data["time_s"])
        np.testing.assert_array_equal(data["vectors"], ["true", "nominal", "identified"])
        pressure = data["gauge_bar"][:, :, active]
        pairs = list(zip(data["case"], data["command"]))
    expected = {(case, cmd) for case in range(1, 6) for cmd in "FRM"} - {(4, "F")}
    if set(pairs) != expected or len(pairs) != len(expected):
        raise ValueError("Unexpected case and command combinations")

    # Each completed case–command pair contributes one RMSE to the mean.
    errors = pressure[:, 1:] - pressure[:, :1]
    paired_rmse = np.sqrt(np.mean(errors**2, axis=(2, 3)))
    nominal, identified = paired_rmse.mean(axis=0)
    np.testing.assert_allclose([nominal, identified], [
        report["mean_nominal_rmse_bar"], report["mean_fitted_rmse_bar"]
    ])
    improved = np.count_nonzero(paired_rmse[:, 1] < paired_rmse[:, 0])
    print(f"Withheld commands: {nominal:.3f} to {identified:.3f} bar mean RMSE")
    print(f"Pressure error decreased in {improved}/{len(pairs)} completed comparisons")


if __name__ == "__main__":
    forward_errors()
    sensitivity_agreement()
    capacity_recovery()
