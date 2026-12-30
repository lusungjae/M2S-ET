# Cross-site evapotranspiration

**Estimating evapotranspiration across sites with multi-date two-source simulations**

Can the fluxes on one day help us estimate water loss on another? In the simulations, weather and water supply vary while the parameters controlling canopy and soil resistance stay fixed across a set of days. The model sees the reference fluxes and environmental conditions. The shared resistance parameters remain hidden.

This repository accompanies the study. It contains the training and simulation code, the fixed network checkpoints, original clipped MODIS inputs for both mapping areas and the code for inspecting results. **Public access does not grant a new reuse license for the authors' work.** Third-party products retain their own terms. See [Rights and provenance](RIGHTS.md).

## Check a download

From the repository root, run the following with Python 3.10. These commands require no external input tables, network connection, PyTorch or model execution.

```sh
python -B verify.py
python -B training/check.py
python -B training/run_fits.py --scope primary --list
python -B simulation/prepare.py check
python -B regional/verify.py --public
```

The first check reads the full file manifest, validates checkpoint containers without loading tensors, verifies raster hashes and recomputes equal-site summaries from the included site metrics. Keep the original file bytes and line endings. A fresh clone has no untracked input data.

## Find the materials

| Question | Entry point |
| --- | --- |
| How did the network learn from reference dates? | [Eight schedules and environments](training/README.md) · [Network](training/R4_validation/inputs/original/regional_flux_stage16/network.py) · [Reference retrieval](training/R4_validation/inputs/original/regional_flux_stage16/episodes.py) |
| How can I run just the main fits? | [Compact procedure](primary/README.md) using the original batches and eight separate development tables |
| How were fluxes simulated? | [Solver, radiation and soil response](simulation/README.md) |
| Which weights apply? | [Checkpoint guide](weights/README.md) · [Full index](weights/index.csv) |
| How do I check the paper's results? | [Site evaluation](evaluation/README.md) · [Retrospective error table](evaluation/retrospective_sites.csv) · [Independent test](evaluation/geographic_sites.csv) |
| Where are the actual input images? | [France](regional/sources/france) · [Spain](regional/sources/spain) · [Dates, grids, bands and source IDs](regional/rasters.csv) · [Map procedure](regional/README.md) |
| Which other inputs are required? | [Data access](docs/DATA.md) · [Tower credits](docs/Tower_Data_Credits.txt) · [Additional input hashes](docs/INPUTS_SHA256) |

## Scientific scope

The eight schedules used three pairs of development sites and five initializations. The 120 endpoints are shared across external evaluations. Shared resistance parameters apply to simulated pretraining tasks. Reference retrieval for real observations uses environmental similarity.

| Daily ET MAE, mm/day | Shared | Random exchange | Matched exchange | Extended tower training | No simulation |
| --- | ---: | ---: | ---: | ---: | ---: |
| 11 retrospective sites, 1,689 site-days | 0.6779 | 0.7249 | 0.7267 | 0.6798 | 0.6803 |
| Six independent sites, 260 site-days | 0.8598 | 0.8046 | 0.8089 | 0.8086 | 0.8117 |

Sites receive equal weight. The two exploratory sites are excluded from the first row. The direction of the comparison reverses in the independent region. The regional demonstration uses separate three-initialization deployment files and has no independent wall-to-wall spatial validation.

## What needs separate access

The 60 GeoTIFF files contain satellite input bands. The exact processed tower records, atmospheric and soil drivers, prepared reference libraries, field histories and mixed-source mapping tables are distributed separately subject to source terms and permission. Raw provider downloads do not by themselves reproduce these historical files. Direct training and inference therefore require additional material. The public checks above work without it.

The software was assembled from frozen materials. File checks, input staging and score checks used existing data. No training, new predictions or regional inversions were run during packaging. Use a separate work directory for any future execution. Treat all third-party model files as untrusted until you have verified their origin and integrity.

To cite a specific copy, record the paper title, repository URL, release tag and full Git commit. Use an archive DOI only after it exists. No authorship, affiliation or DOI has been assigned by this package.
