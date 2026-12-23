# Differentiable ABS

**Pressure prediction and valve identification in electrohydraulic braking systems**

This repository accompanies *Differentiable System-Level Modeling for Inverse Parameterization of Electrohydraulic Braking Systems*. Two neural operators exchange pressure information between the master cylinder and four wheel cylinders. The coupled model estimates four valve flow capacities from simulated pressure traces. OpenModelica provides the reference trajectories.

## Results

| Experiment | Result |
| --- | --- |
| Five-channel pressure prediction | 0.652 bar RMSE on 12 held-out trajectories and 1.614 bar on 18 additional trajectories |
| Valve-capacity recovery | 2.05% mean absolute relative error across 20 estimates in five cases |
| Validation on three withheld commands | Mean pressure RMSE fell from 0.745 to 0.409 bar after calibration |

![Valve-capacity estimates, wheel pressures and pressure errors for three withheld valve commands](figures/valve-capacity-recovery.png)

Pressure errors cover 0.2–0.8 s. Calibration reduced the error in 11 of 14 completed comparisons. All three commands in case 02 had higher errors after calibration. The reference simulation for case 04 under short front release did not finish.

## Check the results

Run these commands from the repository root with Python 3. The [evaluation script](evaluate.py) reads the included [simulation data](data/) and recalculates the metrics above. It also compares the surrogate pressure derivatives with OpenModelica finite differences over the full one-second trajectory.

```sh
python -m pip install numpy
python evaluate.py
```

## Run the model

The [model code](model/reproduce.py) couples the two operators over 20 time segments with four pressure exchanges per segment. The optional fit estimates the front and rear inlet and outlet capacities from one observed pressure trajectory.

This step requires two trained weight files supplied separately. Replace the example paths with the master-cylinder and wheel-cylinder checkpoint paths. The commands were tested with Python 3.13 on Windows.

```sh
python -m pip install -r model/requirements.txt
python model/reproduce.py --mc path/to/mc.weights.h5 --wc path/to/wc.weights.h5
python model/reproduce.py --mc path/to/mc.weights.h5 --wc path/to/wc.weights.h5 --fit 1
```

The first run checks all 30 predictions against the archived pressure arrays. Use `--fit` with a case number from 1 to 5 to repeat the parameter fit and check the estimated capacities.
