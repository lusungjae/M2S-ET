# Minimal inputs for the eight training schedules

The public files include 30 original integer-only schedule archives and the full training source. [files.csv](files.csv) identifies all required files and their historical SHA256. A single set of eight prepared tables provides both training projects with the same inputs. No external validation labels, auxiliary weather experiments or raw tower archives are required by this compact path.

| Relative to the table directory | Contents |
| --- | --- |
| `data/real.csv` | 180 development overpasses with 178 daily ET labels |
| `data/history.csv` | Environmental history |
| `examples/<held>_query.csv` | Three held-site queries |
| `prior/<held>.csv` | Three two-source simulation libraries |

Use ES_LM1, ES_LgS and FR_Pue for `<held>`. See [data sources](../docs/DATA.md). The first command needs only a clone. The others require access to the prepared tables.

```sh
python -B primary/prepare.py
python -B primary/prepare.py --tables ../local_only/core
python -B primary/prepare.py --tables ../local_only/core --stage ../primary-inspect
```

All three commands are read-only with respect to the archive. The last prepares an independent working copy. For a researcher intending to execute all 120 primary runs in a new location, install the [training dependencies](../training/requirements.txt) in the specified CPU environment and explicitly request fitting.

```sh
python -B primary/prepare.py --tables ../local_only/core --stage ../primary-new --fit
```

The launcher verifies all 103 destination paths for this subset, then calls the archived `make_data` and `fit` routines for the original main split. It verifies the actual subset used by these routines, separate from the broader historical lock check. To check the full historical tree or train the temporal or shortwave controls use [training](../training/README.md). The soil-response study uses [simulation](../simulation/README.md).

The compact interface has been checked through staging only. Training requires an environment where `torch.__version__` is exactly `2.3.1` and NumPy is 1.24.3. Preserve the recorded splits, ordering and reference indices.
