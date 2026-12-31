# Training and reference assignment

This directory contains the two training codebases used for the eight schedules in *Estimating evapotranspiration across sites with multi-date two-source simulations*. The source filenames are kept so that their original checksums remain verifiable. The check scripts never load models. No fits or predictions were regenerated for this distribution.

## Start with the source

Run from the repository root. Only Python's standard library is needed to inspect the source and enumerate the original design.

~~~sh
python -B training/check.py
python -B training/run_fits.py --scope primary --list
~~~

A source-only check verifies 44 archived code and configuration files. It also checks the nested input and schedule contracts against [manifest.json](manifest.json). The message reporting 445 uninspected files is expected without the separate input bundle. Three new utilities validate the archived files, inspect schedules and launch clean copies. The original fit, prediction and scoring code is unchanged.

## Restore the authorized inputs

The source tree alone does not supply tower observations, gridded forcing or the processed training tables. Raw downloads alone will not satisfy the frozen input checks. [input_schema.json](input_schema.json) records field names and row counts. [manifest.json](manifest.json) lists every original relative path, size, SHA256 and distribution class. The class `separate` refers to the input bundle and does not assert permission to redistribute data.

For the examples below, place the authorized input bundle outside the clone. Replace `../inputs` with the directory containing its `training/` folder. Alternatively, pass that training folder directly. Use a new destination outside the clone and the source input tree. Copying retains original bytes, including mixed line endings. Do not run formatters on the archived code.

~~~sh
python -B training/check.py --inputs ../inputs
python -B training/check.py --inputs ../inputs --stage ../et-replay
~~~

The first command checks 489 archived files. The second creates a fresh working copy with input files, archived scripts, verification utilities and empty output directories. Do not commit the overlay or the prepared copy to a public repository.

The overlay contains the following.

- Under each experiment, `inputs/original/regional_flux_stage16/data/` supplies the observed development table (180 overpasses with 178 daily labels) and history. `examples/` provides the three held-site queries, and `prior/` contains one simulation table per held site.
- The R4_validation libraries under `C/libraries/` contain Original, Alternative, Targeted and Horizontal. The original branch reads the stage16 data and prior paths. The input audit compares those files with the Original copy.
- Files under `protocol/schedules/` preserve the actual batches. The two additional controls reuse baseline batches. `R7/experiments/protocol/matched/` supplies the matching configuration records checked when forecasts are sealed.
- The locked protocols also cover provenance records, historical helper files, external queries and earlier supplementary tables. These are required for the original hash checks even when no external scoring is requested. Historic plans refer to earlier evaluation cohorts. The stored pyTSEB radiation snapshots and license notices from the shortwave audit enter the original integrity check, not the network fit.
- No checkpoints, fit seals or model outputs are needed to stage this directory. The historical supplementary tables are used only in evaluation and integrity checks. No additional download is performed.

## Software

The archived training environment used Python 3.8.19, NumPy 1.24.3 and PyTorch 2.3.1, on CPU with one thread per process. Use an isolated environment with compatible binary packages. Retain assertion checks, and run without Python optimization. In the original fit scripts the runtime strings must match exactly. A build whose PyTorch runtime reports a local version suffix may fail even when the package metadata matches. The metadata check is intentionally separate from running a network.

~~~sh
python -m pip install -r training/requirements.txt
python -B training/check.py --env
python -B training/check_schedules.py --inputs ../inputs
~~~

The schedule audit requires NumPy. It verifies 75 sets of training indices, 75 donor schedules and 30 copies for the two additional controls. It checks complete 12-day tasks, exchange reuse, source and process matching, family separation, disjoint reference and target dates, and the input and index bounds. Archived indices are used directly. Reconstructing assignments from scratch with the historical match script requires SciPy in addition. No SciPy installation is needed for the archived batches. The simulation environment is separate from this environment.

## Fit definitions

| Paper name | Code | First phase | Final phase |
|---|---|---|---|
| Short | A1 | None | 100 tower updates |
| Extended | A2 | 350 tower updates using simulated references | 100 tower updates |
| Shared | A3, also B1 | 350 simulation updates with shared parameters | 100 tower updates |
| Shuffled | A4 | 350 simulation updates with permuted flux labels | 100 tower updates |
| Random | B2 | 350 simulation updates with randomly exchanged reference sets | 100 tower updates |
| Matched | B3 | 350 simulation updates with reference exchanges matched on environmental distance | 100 tower updates |
| Direct | C1 | 350 simulation updates with the context path bypassed | 100 tower updates with full references |
| No simulation | C2 | 350 tower updates without simulations | 100 tower updates without simulations |

Shared and B1 refer to the same run. Extended retains simulated references despite its lack of simulated pretraining. No simulation excludes them in both training and inference. The three held-site keys are ES_LM1, ES_LgS and FR_Pue. The other two sites supply training observations. Each fold uses seeds 42, 103, 211, 307 and 419. The network architecture, reference retrieval and losses appear in the following files.

- [FluxNet and instantaneous loss](R4_validation/inputs/original/regional_flux_stage16/network.py), [features and context retrieval](R4_validation/inputs/original/regional_flux_stage16/episodes.py), [daily scale and loss](R4_validation/inputs/original/regional_flux_stage17/train17.py).
- [A and B fit loop](R4_validation/scripts/train.py), [task and tower batches](R4_validation/scripts/schedule.py), [donor matching](R4_validation/scripts/match.py), [design](R4_validation/protocol/design.json).
- [Direct and No simulation fit loop](R7/experiments/scripts/train.py), [control design](R7/experiments/protocol/design.json).

## Optional reproduction by researchers

The following commands start training when used without `--list`. Use a fresh staged copy per scope. The launcher checks the stage marker, hashes, dependency versions and output locations before starting. It writes to the new working directory and does not select a model from the results.

~~~sh
python -B ../et-replay/run_fits.py --scope primary --list
python -B ../et-replay/run_fits.py --scope primary
~~~

| Scope | Number of fits | Coverage |
|---|---:|---|
| primary | 120 | Original library, eight schedules × three source pairs × five seeds |
| blocked | 120 | Within-source time-blocked diagnostics, excluded from external inference |
| full | 510 | Both of the above and 270 shortwave sensitivity fits, six schedules × three alternate libraries × three pairs × five seeds |

A failed fit stops the launcher and leaves logs in the copy. Use a new directory for a subsequent clean run. Each experiment writes `runs/<branch>/<split>/<held>/<seed>/<arm>/` with the configuration, losses, development results, final state, prior phase state where applicable, and completion checks. There is no optimizer state for arbitrary-step resumption. Matching a source file or configuration hash does not guarantee bit-identical results on another platform.

### Historical evaluation only

The optional command below uses another fresh copy. It runs the full training design, then the original endpoint checks, predictions and historical scores.

~~~sh
python -B training/check.py --inputs ../inputs --stage ../et-full
python -B ../et-full/run_fits.py --scope full --historical-evaluation
~~~

The original forecast scripts require all 450 and 60 fits respectively. Their historical evaluation has 544 site-days. The control script joins its newly generated predictions to the original six schedules supplied in its locked Supplementary Data 3. These scripts do not produce the later 11-site retrospective comparison or the independent six-site test. Those evaluations used the 120 primary endpoints only. Auxiliary scripts in the archived input tree retain old project-relative paths and older model definitions for provenance. Use the launcher above for the paper's eight schedules. In particular, do not use the legacy standalone fit, preparation or lock-writing scripts to update frozen inputs.
