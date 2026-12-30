# Two-source simulations and soil-resistance sensitivity

Use this directory to inspect how reference libraries were constructed. The eight training schedules are in [training](../training/README.md). The main comparisons use the original two-source calculation whenever a schedule calls for simulations. The schedule that omits simulations uses neither a simulated library nor simulated references. The soil-response comparison below has its own three libraries and three training schedules.

## Start with a read-only check

Run these commands from the repository root. The first uses Python 3.8+ and its standard library. The second also checks the authorized inputs in a separate directory with `simulation/` and `training/` children. Substitute your own directory for `../local_only`. These checks do not import the solver, access weights, generate predictions or fit models.

```sh
python -B simulation/prepare.py check
python -B simulation/prepare.py check --data ../local_only
```

[manifest.json](manifest.json) records the relative paths, sizes and SHA-256 values for the solver, prepared drivers, soil sensitivity libraries, training schedules, shared dependencies and expected simulation output tables. Keep the recorded line endings. Identical data read from re-exported CSVs need not have identical hashes.

The public repository supplies the implementation and provenance. The separately held files include third-party observations, derived tables and exact historical schedules. Contact the data providers listed in the study's source documentation for access. Having the upstream datasets alone does not guarantee a byte-identical copy of the processed inputs. The preparation commands use authorized copies of those inputs. Neither the regional rasters nor external validation observations are required for solving the development cases.

## Build the main library

[physics.py](C/scripts/physics.py) solves for canopy, soil and canopy-air temperatures, canopy-air vapor pressure and atmospheric stability. [source_tasks.py](C/scripts/source_tasks.py) defines resistances and screening and exports the three development folds. Both files retain the exact input-generation bytes. Neural network fitting uses their saved outputs.

The main solver reads `real.csv` from the prepared development inputs. An identical copy is used by training under `R4_validation/inputs/original/regional_flux_stage16/data/`. An authorized user can run the main simulation independently of the auxiliary radiation checks. Use a separate Python 3.10.20 environment for the solver with the numerical versions in [requirements.txt](requirements.txt). Each output directory below must be new.

```sh
python -m pip install -r simulation/requirements.txt
python -B simulation/C/scripts/source_tasks.py --input ../local_only/simulation/C/inputs/real.csv --out ../et-original --jobs 3
python -B simulation/prepare.py compare ../et-original
```

The last command compares three fold files and the screening log with the frozen reference digests. Solver tolerance, floating-point libraries, Python build and line endings can affect byte identity. Save any differences for inspection. Never replace published inputs or weights with newly generated files.

### Driver schema

The 180 development Aqua overpasses include 66 at ES_LM1, 46 at ES_LgS and 68 at FR_Pue. The 178-day development error comparison has different eligibility criteria. The solver selects `site`, `sensor`, `time` and the following numeric fields. It excludes measured radiometric temperature, tower fluxes and TSEB-PT outcomes.

| Fields | Meaning and units |
|---|---|
| `site`, `sensor`, `time` | Development site as named above, Aqua and unique ISO timestamp within site |
| `h_c`, `lai`, `fc` | Canopy height in m, leaf area index and fractional cover |
| `pressure_pa`, `ta_k`, `wind` | Pressure in Pa, air temperature in K and wind speed in m/s |
| `vpd_kpa`, `ea_kpa` | Vapor pressure deficit and actual vapor pressure in kPa |
| `sw`, `lw`, `snc`, `sns` | Incident shortwave, incident longwave, canopy and soil absorbed shortwave in W/m² |
| `wr`, `ws` | Relative root-zone and surface soil moisture |
| `emis_c`, `emis_s`, `f_theta` | Canopy and soil emissivity and directional canopy fraction |
| `albl`, `taudl` | Longwave albedo and diffuse transmittance |

For the baseline, the soil vapor resistance in s/m is `(50 + 1000*(1-ws)**2)*exp(b)`. Canopy resistance is `80*(1+vpd_kpa/1.5)*exp(ell)/(lai*sw/(sw+150)*f(wr))`. The two canopy responses use `f(wr) = wr` and `f(wr) = wr**2/(wr**2+0.0225)`. These are simulation scenarios. The estimated total fluxes do not uniquely identify local resistance parameters or component partitioning.

- A seed sequence of `[20261213,16,site_index,family_index]` draws two uniform log offsets in [−0.7, 0.7), followed by the date permutation. The solver checks both responses for each of up to 24 dates. It retains the first 12 passing both checks. Each site supplies 38 complete families.
- The residual limit is 10⁻⁷. The checks include finite values, nonnegative component latent heat fluxes, temperatures in [250, 360] K and active bounds. The log retains rejected trials.
- Each named fold excludes the named site. Each file has 1,824 records in 152 tasks. The three folds together contain 2,736 distinct simulated records, each used in two folds. Fields `h_obs`, `le_obs` and `lst_k` in these library files are simulated. The training code draws six reference and six target dates per task.
- The main files `ES_LM1.csv`, `ES_LgS.csv` and `FR_Pue.csv` correspond to the training subdirectory `R4_validation/inputs/original/regional_flux_stage16/prior/`. The separate training preparation utility should use the frozen files.

## Optional radiation and screening audit

The original solver takes precomputed absorbed shortwave as input. [radiation.py](C/scripts/radiation.py) independently checks that split, constructs alternative shortwave forcings and updates radiative terms of the observational inputs. This latter step uses measured surface temperature. The simulated temperature is still determined by the coupled solver. [alternative.json](C/inputs/alternative.json) lists all expressions, including pressure-only and near-infrared-only diagnostics.

| Branch | Potential radiation conventions |
|---|---|
| original | Historical pyTSEB implementation, pressure denominator 1313.25 hPa, visible direct term in near-infrared diffuse calculation |
| targeted | 1013.25 hPa with the near-infrared direct term |
| alternative | Weiss–Norman transcription, outer projection |
| horizontal | Consistent horizontal-plane projection |

Pressure inputs are divided by 100 to obtain hPa. Matching software behavior establishes implementation consistency only. Intermediate shortwave differences cannot be interpreted as ET errors.

### Upstream dependency

The historical radiation check reads selected named functions from two exact module snapshots of [pyTSEB v2.5.1](https://github.com/hectornieto/pyTSEB/tree/c0e60e051a991b2cd814cfebfa09e031ddf3efd3). [Source metadata](C/inputs/pytseb.json) distinguishes upstream commit `c0e60e051a991b2cd814cfebfa09e031ddf3efd3` and historical local integration `c8bf051234f2c4d1023dafc856d0645ba9684ac1`. The latter changed other modules. It is not required for the two-source solver. No upstream module is vendored in this public directory.

- [net_radiation.py](https://github.com/hectornieto/pyTSEB/blob/c0e60e051a991b2cd814cfebfa09e031ddf3efd3/pyTSEB/net_radiation.py) and [clumping_index.py](https://github.com/hectornieto/pyTSEB/blob/c0e60e051a991b2cd814cfebfa09e031ddf3efd3/pyTSEB/clumping_index.py) retain their own notices. Copyright 2016 Hector Nieto and [contributors](https://github.com/hectornieto/pyTSEB/blob/c0e60e051a991b2cd814cfebfa09e031ddf3efd3/README.md#contributors).
- Module headers specify LGPL version 3 or later. The upstream [repository license file](https://github.com/hectornieto/pyTSEB/blob/c0e60e051a991b2cd814cfebfa09e031ddf3efd3/LICENSE) contains GPL version 3. Keep both accompanying texts and all attribution. Local archived text copies are under `C/inputs/notice/`, with [LGPL text from SPDX](https://github.com/spdx/license-list-data/blob/v3.26.0/text/LGPL-3.0-or-later.txt).
- The original Windows checkout has CRLF line endings. For a separately obtained pinned checkout, `python -B simulation/prepare.py upstream ../pyTSEB --out ../checked-modules` restores that convention and checks both SHA-256 values before writing copies. It does not fetch, execute or install upstream code. The expected filenames are `C/inputs/net_radiation.py.txt` and `C/inputs/clumping_index.py.txt` in the local input set.

### Reproduce the screening procedure in a new sandbox

This optional route requires the original numerical environment. [diagnostics.json](C/inputs/diagnostics.json) identifies the exact Python build. [runtime.json](C/freeze/runtime.json) lists historical BLAS, LAPACK and MKL hashes. Set the Windows environment's library directory first in the DLL search path and use one BLAS thread. The solver invokes six worker processes. Assertions must remain enabled. The strict runner intentionally stops on build or input mismatch. Matching dependency versions alone may be insufficient.

```sh
python -B simulation/prepare.py stage --data ../local_only --out ../et-replay
cd ../et-replay/C
python -B scripts/replay_v2.py freeze original
python -B scripts/replay_v2.py run original
python -B scripts/radiation.py freeze
python -B scripts/radiation.py run
python -B scripts/replay_v2.py freeze targeted
python -B scripts/replay_v2.py run targeted
python -B scripts/replay_v2.py freeze alternative
python -B scripts/replay_v2.py run alternative
python -B scripts/replay_v2.py freeze horizontal
python -B scripts/replay_v2.py run horizontal
python -B scripts/summarize_v2.py freeze
python -B scripts/summarize_v2.py run
python -B scripts/verify.py
```

The commands generate new manifests inside the sandbox. The historical `original` attempt set contains 3,260 individual solves, including failures. `fixed_attempts.csv` holds this aligned comparison. `attempts.csv` follows each branch's own acceptance and stopping decisions. To compare accepted entries, join on site, task and timestamp. Position indices alone can refer to different dates. The original library and each sensitivity library have independent output hashes in [manifest.json](manifest.json). Time stamps, redacted runtime paths and newly generated manifests will differ.

## Optional soil response experiment

The three soil branches use the same solver. `linear` changes the squared soil term to a linear term with independent screening. `jointSq` and `jointLin` retain the dates accepted under both forms and share the reference exchanges. Training here covers Shared, Random and Matched across three branches, three folds and five seeds, giving 135 endpoint files. These sensitivity fits are separate from the main eight schedules.

The historical lock uses Windows path separators and SHA-256 values over the exact bytes. Use Windows for the strict replay. Run the following preparation command at the repository root. It stages inputs only and checks 119 locked dependencies. The required files in [training](../training/README.md) and the companion inputs are copied into their historical relative positions.

```sh
python -B simulation/prepare.py stage --soil --data ../local_only --out ../et-soil
cd ../et-soil/R11/resistance
```

To retrain using the archived schedules in this **new sandbox**, use the CPU environment in [training/requirements.txt](../training/requirements.txt) with Python 3.8.19, a single numerical thread and UTF-8 enabled. The next commands run training.

```sh
python -B experiment.py fit ES_LM1
python -B experiment.py fit ES_LgS
python -B experiment.py fit FR_Pue
python -B experiment.py seal
```

For a fresh reconstruction, stage with `--regenerate-soil` in place of `--soil` and choose a different empty destination. From its `R11/resistance` directory run `python -B generate.py` with the solver environment, `python -B experiment.py schedule` with the training environment and `python -B experiment.py match` with the solver environment. These steps generate new libraries, schedules and a local lock. Compare the file map against the archived lock before interpreting differences. The optional Windows launcher `run.py` requires `JAG_ENVS` pointing to a parent directory with `pinf_env` and `pyTSEB` environments. It performs the schedule, matching, training and sealing steps.

For inference using the published weight layout, see [frozen inference](../evaluation/frozen_inference.py). The historical inference entry required the exact original fit seal, Windows paths, 13-site query histories and preassembled retrospective inputs. The six independent sites did not select these soil scenarios.

## Release checks

The release preparation checked source identities, driver keys, historical fold files, archive readability and input staging. The original upstream line endings and the scientific code were preserved. Only the local path fields of the runtime record and the machine-specific default for the soil launcher were removed. This packaging check did not run the physical solver, train a network, load weights or generate any predictions.
