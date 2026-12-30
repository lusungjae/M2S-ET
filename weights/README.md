# Checkpoints

The [index](index.csv) maps repository-relative paths to SHA256, byte counts, method, held-out development site, seed, stage, step and per-run configuration. Paths are case-sensitive. There is no single selected winner or universal model file.

| Purpose | Final | Before final tower stage |
|---|---:|---:|
| Main comparison | 120 | 105 |
| Time-blocked validation | 120 | 105 |
| Shortwave sensitivity | 270 | 225 |
| Soil response sensitivity | 135 | 135 |
| Total | 645 | 570 |

An additional 63 historical files and nine deployment copies give 1,287 paths with 1,258 different byte digests. Equal or different file digests alone cannot establish the number of statistically independent models. The 18 files in [artifacts/regional](../artifacts/regional) are deployment assets, including those nine copies. Files under `artifacts/legacy` retain the other historical objects. They do not add independent validation sites.

## Primary model lookup

```text
weights/R4_validation/runs/original/main/ES_LM1/42/A3/final.pt
weights/R4_validation/runs/original/main/ES_LM1/42/A3/config.json
```

The folder label ES_LM1 indicates the omitted development tower. The training pair is ES-LgS and FR-Pue. The other omitted labels are ES_LgS and FR_Pue. Seeds are 42, 103, 211, 307 and 419. Use `final.pt` for inference. The prefix represents the first 350 updates, which can be tower or simulation updates. Short has no prefix. The checkpoints store parameter states without optimizer state.

| Code | Meaning | Parent relative to weights/ |
| --- | --- | --- |
| A1 | Short | R4_validation |
| A2 | Extended | R4_validation |
| A3, also called B1 | Shared, a single run | R4_validation |
| A4 | Shuffled | R4_validation |
| B2 | Random | R4_validation |
| B3 | Matched | R4_validation |
| C1 | Direct | R7/experiments |
| C2 | No simulation | R7/experiments |

For the two controls replace the parent with `R7/experiments`. The soil checks use `R11/resistance/runs/{linear,jointLin,jointSq}/<held>/<seed>/<code>/` and only A3, B2 and B3. The three additional shortwave branches use R4_validation. Never combine branches or the blocked split with primary estimates.

The [frozen site runner](../evaluation/frozen_inference.py) reads the index, validates the selected files and requests weights-only loading on CPU only with explicit prediction output. For provenance, configuration hashes refer to the historical schedule or fit contract. Different operating systems, libraries and serialization can yield different bytes.
