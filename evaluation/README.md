# Evaluating the frozen comparisons

The two public site tables report ET (mm/day) and overpass LE (W/m²) counts, MAE, RMSE and signed bias. They retain the original precision of the site statistics. `verify.py` checks station counts, equal-site metrics and simultaneous wins against Random and Matched. It does not use tower labels or execute a model. The aggregate files retain additional analysis rows. Select `cohort=Other11` in the retrospective table and `group=primary` in the geographic table.

## Reading the panels

- The retrospective evaluation includes 11 sites and 1,689 site-days. FR-Aur and ES-Cnd were exploratory. Including those two adds 423 site-days, giving the extended panel of 13 sites and 2,112 site-days.
- For the independent region, the input manifest has 309 candidate queries at six sites. Only 260 site-days satisfy the observation criteria. The unused candidate DE-RuS has no eligible query. Never evaluate 309 predictions against only 260 labels by row position.
- Each reported estimate averages the three training pairs *within an initialization* before taking errors. Estimate errors over dates and initializations within site, then give each site equal weight. Do not treat the five initializations as independent sites.

## Recheck the archived scores

With Python 3.10, NumPy 2.2.6 and pandas 2.3.3, from the repository root, use the authorized evaluation data.

```sh
python -B evaluation/check_scores.py ../local_only
```

This checks the paired records, published comparisons, exact whole-site resampling intervals and centered statistics. It also compares the geographic near-surface sensitivity. The check reads frozen files. No neural network or internet access is needed. Do not use Python optimization flags.

## Inspect inputs without generating predictions

```sh
python -B evaluation/frozen_inference.py --data ../local_only --panel retrospective
python -B evaluation/frozen_inference.py --data ../local_only --panel geographic
python -B evaluation/frozen_inference.py --data ../local_only --panel extended --branch jointLin
```

These commands verify query and history digests, the selected reference tables and the appropriate endpoint hashes. The soil comparison accepts the extended panel only. To run new inference outside the repository, use the historical CPU training environment described in [training](../training/README.md) and explicitly append `--predict-to ../new_folds.csv`. Choose an absent output file. The command produces per-source-pair, per-seed fluxes and daily ET. Its inputs exclude target flux observations. Check the provenance of every model before loading it.

This interface adapts the original evaluation loops to the release paths. It uses the original feature transformations, training-pair exclusion, historical information window, frozen state dictionaries and shortwave multiplier. Code inspection, hash checks and prepared input checks were completed during packaging. A fresh run of these networks was not performed.
