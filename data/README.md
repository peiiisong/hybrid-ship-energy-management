# Simulation inputs

## Files

| File | Contents |
| --- | --- |
| `voyages.csv` | 25,200 scheduled periods, ordered by voyage and block. This is the input used by the scheduling experiments. |
| `voyage_manifest.csv` | One row per voyage with its generator ID, seed, split, training subset and load fingerprint. |
| `calibration.json` | Parameters for synthetic load generation, including the stationary load proxy, speed coefficient and operating-mode residual statistics. |

The calibration file is an input to the **voyage generator**. Forecasts, interval calibration margins and Beta shape parameters are learned separately during the experiments.

### Columns in voyages.csv

| Column | Definition |
| --- | --- |
| `voyage_id` | Study identifier, V001–V900 |
| `block` | Zero-based scheduling index, 0–27. Add 1 for the period number in the paper. |
| `equivalent_actual_kw` | Mean simulated electrical demand in kW over 15 minutes. Already scaled. Multiply by 0.25 to obtain kWh. |
| `policy_split` | Training, validation or test membership for the policy |
| `fc_must_off` | Fuel cell shutdown requirement |
| `berth_planned` | Scheduled berth indicator, true for blocks 12–15 |
| `refuel_max_kg` | Maximum hydrogen transfer in the period, 6 kg at berth and 0 otherwise |

### Manifest and data splits

`voyage_id` joins the two CSV files. `source_id` is the original simulation identifier, not an observed ship trip. Use `seed` for simulation and `split` and `subset` for the study partitions. The `sha256` fingerprint covers the 28 loads rounded to six decimal places and serialized as little-endian float64 values.

| Voyage IDs | Count | Split | Subset and use |
| --- | ---: | --- | --- |
| V001–V300 | 300 | train | `fit` — forecast fitting |
| V301–V420 | 120 | train | `calibration` — forecast errors and next-period reserve margins |
| V421–V540 | 120 | train | `beta` — Beta shape parameters |
| V541–V720 | 180 | validation | Fixed quantile and learned checkpoint selection |
| V721–V900 | 180 | test | Held-out evaluation |

All 540 training voyages are used to train the upper-layer policies. The forecasting subsets have separate roles within that training set.

## Rebuild and verify

Run the following from the repository root. Only NumPy and pandas are needed for this step.

```bash
python src/voyages.py
python src/voyages.py --rebuild
python src/voyages.py --output outputs/regenerated.csv
```

The last command writes a **new** 15-minute CSV and refuses to replace an existing file. The generator draws speed profiles, hotel load factors and correlated disturbances, discards a 60-minute warm-up and averages each group of 15 one-minute loads. Intermediate one-minute series stay in memory. Use the supplied CSV for exact replication of the study inputs. Regeneration is checked at six-decimal precision.

## Original operating data

Ha, J., Gaspar, H.M., 2026. [Gunnerus Open Data Set: Power and energy profile, 30 October–3 November 2023](https://github.com/shiplab/gunnerus/tree/main/operational/power-energy-2023). Operational data provided by Robert Skulstad.

The study uses 30 October–1 November 2023 (UTC), retaining 4,317 valid observations. Total engine load was scaled by 0.20 to construct an equivalent electrical load proxy. The stationary load and the cubic speed term were estimated from the selected records. The four source modes describe residual variation. These modes are distinct from the four scheduling conditions (departure, cruising, approach and berthing).

The original measurements are not redistributed here. Refer to the source repository for its terms and attribution. To check the calibration against a local copy of [power_1min.csv.gz](https://github.com/shiplab/gunnerus/blob/main/operational/power-energy-2023/data/power_1min.csv.gz), run

```bash
python src/voyages.py --reference path/to/power_1min.csv.gz
```

The optional input must contain one row per minute for the selected dates and the fields `time_utc`, `mode`, `sog_kn`, `azi_port_rpmfeedback`, `azi_stbd_rpmfeedback` and `load_total_kw`. The `reference_sha256` field records the original three-day CSV extract used in calibration. It does not identify the compressed upstream archive.
