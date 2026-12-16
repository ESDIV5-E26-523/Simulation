Simulation Objectives:
  Evaluate conventional program tracking performance.
  Investigate pointing error estimation and correction using conical scanning.
  Compare different active tracking triggering strategies.
  Evaluate improvements in received signal power.
  Refine existing orbital elements using angular observations obtained through active tracking.
  Evaluate the performance of refined orbital elements during subsequent satellite passes.


  ## Repository Structure

| File | Description |
| --- | --- |
| `baseline.py` | Conventional program tracking without active tracking. |
| `swarm_a_S6_single_scan.py` | Active tracking using a single conical scan. |
| `swarm_a_periodic_conscan.py` | Conical scanning at fixed time intervals. |
| `swarm_a_error_triggered.py` | Conical scanning based on an error-related triggering criterion. |
| `swarm_a_combined_conscan.py` | Combined periodic and error-triggered conical scanning. |
| `swarm_a_short_term.py` | Evaluation of short-term tracking performance. |
| `swarm_a_orbit_refinement_130s.py` | Orbit refinement using angular observations obtained through Conscan. |
| `swarm_a_pass2_to_pass3.py` | Evaluation of refined orbital elements during a subsequent satellite pass. |
| `swarm_a_pass2.csv` | Reference orbital data for the second satellite pass. |
| `swarm_a_pass3.csv` | Reference orbital data for the third satellite pass. |

The simulations are developed in Python 3 and use the following libraries:
NumPy
SciPy
Matplotlib
Pandas
Astropy
SGP4
Install the required libraries using:
pip install numpy scipy matplotlib pandas astropy sgp4


The simulation scripts support command-line arguments for
adjusting the scan timing, triggering conditions and orbit
refinement parameters. All timing parameters are given in seconds.

### Short-Term TLE Prediction

Evaluate the effect of TLE age on orbital prediction accuracy,
antenna pointing error, pointing loss and received signal power:

```bash
python swarm_a_short_term.py
```

Specify the reference data and output directory:

```bash
python swarm_a_short_term.py --reference swarm_a_pass2.csv --out results_short_term
```

Run the simulation without displaying plots:

```bash
python swarm_a_short_term.py --no-show
```

### Single Conical Scan

Perform a single conical scan 100 seconds after the pass begins:

```bash
python swarm_a_S6_single_scan.py --scan-start 100
```

### Periodic Conical Scanning

Start conical scanning at 100 seconds and repeat every 30 seconds:

```bash
python swarm_a_periodic_conscan.py --scan-start 100 --scan-interval 30
```

Repeat scanning every 10 seconds instead:

```bash
python swarm_a_periodic_conscan.py --scan-start 100 --scan-interval 10
```

### Error-Triggered Conical Scanning

Start the first scan at 100 seconds and initiate subsequent
scans when the compensated received power decreases by 1 dB:

```bash
python swarm_a_error_triggered.py --scan-start 100 --trigger-db 1 --cooldown 5 --average-window 0.2
```
### Combined Conical Scanning

Combine periodic and received-power-based triggering:

```bash
python swarm_a_combined_conscan.py --scan-start 100 --scan-interval 30 --trigger-db 1 --cooldown 5 --average-window 0.2
```

The first scan is initiated at 100 seconds. Subsequent scans
are triggered when either the periodic interval of 30 seconds
is reached or the compensated received power decreases by 1 dB.

To reduce the periodic interval to 10 seconds:

```bash
python swarm_a_combined_conscan.py --scan-start 100 --scan-interval 10 --trigger-db 1 --cooldown 5 --average-window 0.2
```

To investigate the effect of measurement noise:

```bash
python swarm_a_combined_conscan.py --scan-start 100 --scan-interval 30 --trigger-db 1 --noise-db 0.5
```


### Orbit Refinement

Perform conical scanning from 100 seconds at 5-second
intervals and refine the orbital elements at 130 seconds:

```bash
python swarm_a_orbit_refinement_130s.py --scan-start 100 --scan-interval 5 --fit-time 130
```

Alternatively, increase the scan interval to 10 seconds:

```bash
python swarm_a_orbit_refinement_130s.py --scan-start 100 --scan-interval 10 --fit-time 130
```

### Subsequent Pass Prediction

Refine the orbital elements using observations from Pass 2
and evaluate the updated orbital prediction during Pass 3:

```bash
python swarm_a_pass2_to_pass3.py --scan-start 100 --scan-interval 10 --fit-time 130
```


