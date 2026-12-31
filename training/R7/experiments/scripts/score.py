"""Fixed endpoint comparison for R7. Standard library + NumPy.

Run after prediction endpoints are sealed, from R7:
    python -B scripts/score.py
    python -B scripts/score.py --input results/predictions.csv --out results/stats

One or several complete branches are accepted. Each included branch must have
all eight unique arms, five seeds and all 544 site-days. B1 is the A3 endpoint.
No learned parameters or model selection are involved. The only target data
source is the frozen Supplementary_Data_2.csv alongside the validation project.
"""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
from itertools import combinations_with_replacement
import json
from math import factorial, isfinite, prod
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "Supplementary_Data_2.csv"
BRANCHES = ("original", "alternative", "targeted", "horizontal")
ARMS = ("A1", "A2", "A3", "A4", "B2", "B3","C1","C2")
SEEDS = (42, 103, 211, 307, 419)
CONTRASTS = (("A1","A3"), ("A2","A3"), ("A4","A3"), ("B2","A3"), ("B3","A3"), ("A1","A2"),("C1","A3"),("C2","A3"),("C2","A2"),("C1","A2"),("C2","C1"))
UNITS = {"LE": "W m-2", "ET": "mm d-1"}
ANALYSES = {"Development": ("Development",), "Additional": ("Additional",),
            "Initial": ("Initial",), "Return": ("Return",),
            "Extended": ("Initial","Return","Additional"), "Separate": ("Separate",)}
# Per-sample counts of all, low-moisture and other site-days.
TOTALS = {
    "Development": (178,79,99), "Additional": (282,158,124), "Initial": (35,18,17),
    "Return": (48,23,25), "Extended": (365,199,166), "Separate": (1,0,1)}
REFERENCE_TYPES = ("Reference", "Adjusted")
LABELS = ("all","low","other")
METRICS = ("mae","rmse","bias","mse","ensemble_mse","r","slope")
BOOT = METRICS[:3]


def require(test, details):
    if not test:
        raise ValueError(str(details))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path, keys):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        require(set(keys) <= set(reader.fieldnames or []), ("missing fields", path, keys))
        for row in reader:
            yield row


def read_reference():
    # Ignore historical model outputs and PT. Never use existing model errors.
    fields = [r+"_"+v for r in REFERENCE_TYPES for v in UNITS]
    identity = ["Site","Date","Seed","Sample","Moisture"]
    metadata, seeds = {}, defaultdict(set)
    for row in records(REFERENCE, identity + fields):
        key = (row["Site"], row["Date"])
        seed = int(row["Seed"])
        require(seed not in seeds[key], ("duplicate reference", key, seed))
        seeds[key].add(seed)
        info = (row["Sample"], row["Moisture"].lower(), *(row[f] for f in fields))
        require(metadata.setdefault(key, info) == info, ("inconsistent reference", key))
    require(len(metadata) == 544 and all(s == {42, 103, 211} for s in seeds.values()), "reference keys")
    keys = sorted(metadata)
    sample = np.asarray([metadata[k][0] for k in keys])
    moisture = np.asarray([metadata[k][1] for k in keys])
    sites = np.asarray([k[0] for k in keys])
    refs = np.asarray([[float(x) if x else np.nan for x in metadata[k][2:]] for k in keys])
    refs = refs.reshape(len(keys), len(REFERENCE_TYPES), len(UNITS))
    require(np.isfinite(refs[:,0]).all(), "missing primary targets")
    for i, (site, day) in enumerate(keys):
        require(moisture[i] in ("low","other"), ("moisture", site, day))
        if sample[i] == "Separate":
            require((site, day) == ("ES-LM1", "2016-04-06"), ("extra day", site, day))
        for v, name in enumerate(UNITS):
            missing = (site == "FR-FBn" or sample[i] == "Separate" or
                       (site == "ES-LgS" and day == "2008-08-13" and name == "ET"))
            require(np.isnan(refs[i,1,v]) if missing else np.isfinite(refs[i,1,v]),
                    ("adjusted reference availability", name, site, day))
    return keys, sample, moisture, sites, refs


def read_predictions(path, keys):
    positions = {k:i for i,k in enumerate(keys)}
    blocks = {}
    fields = ("branch","arm","Seed","Site","Date","H","LE","ET")
    for row in records(path, fields):
        b, a, seed = row["branch"], row["arm"], int(row["Seed"])
        day = row["Site"], row["Date"]
        require(b in BRANCHES and a in ARMS and seed in SEEDS and day in positions,
                ("unknown prediction key", b, a, seed, day))
        if b not in blocks:
            blocks[b] = np.full((len(ARMS),len(SEEDS),len(keys),len(UNITS)), np.nan)
        record = blocks[b][ARMS.index(a), SEEDS.index(seed), positions[day]]
        require(np.isnan(record).all(), ("duplicate prediction", b, a, seed, day))
        record[:] = [float(row[v]) for v in UNITS]
        require(np.isfinite(record).all() and isfinite(float(row["H"])), ("invalid forecast", b, a, seed, day))
    included = [b for b in BRANCHES if b in blocks]
    require(included, "empty predictions")
    for b in included:
        missing = np.argwhere(~np.isfinite(blocks[b][:,:,:,0]))
        if len(missing):
            a,s,d = missing[0]
            raise ValueError(("incomplete branch", b, len(missing), ARMS[a], SEEDS[s], keys[d]))
    arms = [(b,a) for b in included for a in ARMS]
    return arms, np.concatenate([blocks[b] for b in included], axis=0)


def comparison_indices(arms):
    branches = list(dict.fromkeys(b for b,_ in arms))
    pairs = [(i, None) for i in range(len(arms))]
    for branch in branches:
        pairs.extend((arms.index((branch,a)), arms.index((branch,b))) for a,b in CONTRASTS)
    if "original" in branches:
        for branch in branches:
            if branch != "original":
                pairs.extend((arms.index(("original",a)),arms.index((branch,a))) for a in ARMS)
    return pairs


def center(z):
    # Subtract a common offset first so constant columns always center to zero.
    offset = z - z[..., :1]
    return offset - offset.mean(axis=-1, keepdims=True)


def association(pred, obs):
    """Last axis consists of centered daily values. No seed pseudo-replication."""
    cov = np.sum(pred*obs, axis=-1)
    ss_o = np.dot(obs, obs)
    ss_p = np.sum(pred*pred, axis=-1)
    valid = (ss_o > 0) & (ss_p > 0) & (len(obs) > 1)
    r = np.divide(cov, np.sqrt(ss_p*ss_o), where=valid, out=np.full_like(cov,np.nan))
    slope = np.divide(cov, ss_o, where=valid, out=np.full_like(cov,np.nan))
    return np.clip(r, -1., 1.), slope


def measure(pred, obs):
    """Input (arm, seed, day), (day,). Row 0 pools seeds, rows 1..5 score one each."""
    err = pred - obs
    metrics = []
    for loss in (np.abs(err), err**2, err):
        per_seed = loss.mean(axis=2)
        metrics.append(np.concatenate((per_seed.mean(axis=1, keepdims=True), per_seed), axis=1))
    mae, mse, bias = metrics
    fitted = np.concatenate((pred.mean(axis=1, keepdims=True), pred), axis=1)
    e_mse = np.mean((fitted-obs)**2, axis=2)
    require(np.all(e_mse <= mse + 1e-10 + np.abs(mse)*1e-12), "ensemble error bound")
    cx, cy = center(fitted), center(obs)
    r, slope = association(cx, cy)
    return np.stack((mae, np.sqrt(mse), bias, mse, e_mse, r, slope), axis=-1), cx, cy


def aggregate(pred, obs, sites):
    """Return site metrics, pooled statistics and corresponding site identifiers."""
    distinct = sorted(set(sites))
    counts = []
    stats, xs, ys = [], [], []
    for site in distinct:
        mask = sites == site
        result, x, y = measure(pred[:,:,mask], obs[mask])
        stats.append(result)
        xs.append(x)
        ys.append(y)
        counts.append(int(mask.sum()))
    # Site is the last axis, allowing whole-site resampling without splitting seeds.
    matrix = np.stack(stats, axis=-1)
    pooled = matrix.mean(axis=-1)
    pooled[:,:,5], pooled[:,:,6] = association(np.concatenate(xs, axis=-1), np.concatenate(ys))
    require(np.isfinite(pooled[:,:,:5]).all(), "non-finite error metric")
    return distinct, counts, matrix, pooled


@lru_cache(None)
def design(n):
    """Every ordered draw counts equally. Collapse only permutations of the same draw."""
    weights, multiplicities = [], []
    for indices in combinations_with_replacement(range(n), n):
        counts = Counter(indices)
        weights.append([counts[j] for j in range(n)])
        multiplicities.append(factorial(n) // prod(factorial(k) for k in counts.values()))
    require(sum(multiplicities) == n**n, n)
    return np.asarray(weights, dtype=float), np.asarray(multiplicities, dtype=np.int64)


def resample(x):
    """Rows are vectors of site scores or within-site paired differences."""
    n = x.shape[1]
    require(n >= 2, "at least two sites required")
    weights, mult = design(n)
    means = np.einsum("si,di->sd",x,weights) / n
    direct = x.mean(axis=1)
    require(np.allclose(np.sum(means*mult, axis=1)/(n**n), direct, atol=1e-10, rtol=1e-12),
            "resampling expectation")
    order = np.argsort(means, axis=1)
    mass = np.cumsum(mult[order], axis=1)
    q = []
    for k in (1,39):
        # Generalized inverse of the empirical CDF at k/40, without interpolation.
        rank = (k*n**n + 39)//40
        ind = np.sum(mass < rank, axis=1)
        rows = np.arange(len(x))
        q.append(means[rows,order[rows,ind]])
    omit = np.stack([np.delete(x,j,axis=1).mean(axis=1) for j in range(n)],axis=1)
    require(np.allclose(omit.mean(axis=1), direct, atol=1e-10, rtol=1e-12), "omission expectation")
    return q[0], q[1], omit


class Tables:
    def __init__(self, folder):
        self.folder = folder
        self.files, self.writers = {}, {}
        self.counts = Counter()

    def add(self, name, row):
        if name not in self.files:
            f = (self.folder / (name + ".csv")).open("w", encoding="utf-8", newline="")
            self.files[name] = f
            self.writers[name] = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
            self.writers[name].writeheader()
        self.writers[name].writerow(row)
        self.counts[name] += 1

    def close(self):
        for stream in self.files.values():
            stream.close()


def emit_metrics(out, meta, arms, names, counts, matrix, pooled, paired):
    levels = [("", sum(counts), pooled)]
    levels.extend((name, count, matrix[:,:,:,j]) for j,(name,count) in enumerate(zip(names,counts)))
    for site, days, values in levels:
        scope = dict(site=site, sites=1 if site else len(names), days=days)
        for seed_idx, seed in enumerate(("all",)+SEEDS):
            target = (("by_seed_site" if site else "by_seed") if seed_idx
                      else ("by_site" if site else "summary"))
            if paired:
                target = "paired_sensitivity"
            for i, (branch, arm) in enumerate(arms):
                row = dict(**meta, branch=branch, arm=arm, seed=seed, **scope)
                for key, val in zip(METRICS, values[i,seed_idx]):
                    row[key] = float(val) if isfinite(val) else ""
                out.add(target, row)


def emit_resampling(out, meta, arms, pairs, names, counts, matrix, paired):
    n = len(names)
    rows = []
    values = []
    for left,right in pairs:
        branch, arm = arms[left]
        b2,a2 = ("","") if right is None else arms[right]
        for j, score in enumerate(BOOT):
            vector = matrix[left,0,j,:]
            if right is not None:
                vector = vector - matrix[right,0,j,:]
            rows.append(dict(**meta, metric=score, left_branch=branch, left_arm=arm,
                             right_branch=b2, right_arm=a2, sites=n, days=sum(counts)))
            values.append(vector)
    values = np.stack(values)
    if n >= 2:
        lo,hi,remaining = resample(values)
    prefix = "paired_" if paired else ""
    for index,row in enumerate(rows):
        vector = values[index]
        contrast = bool(row["right_arm"])
        stats = dict(estimate=float(vector.mean()), draws=n**n if n>1 else 0,
                     p025=float(lo[index]) if n>1 else "", p975=float(hi[index]) if n>1 else "",
                     min_delete_one=float(remaining[index].min()) if n>1 else "",
                     max_delete_one=float(remaining[index].max()) if n>1 else "",
                     positive=int((vector>0).sum()) if contrast else "",
                     negative=int((vector<0).sum()) if contrast else "",
                     zero=int((vector==0).sum()) if contrast else "")
        out.add(prefix+"intervals",dict(**row,**stats))
        if n >= 2:
            for j,name in enumerate(names):
                out.add(prefix+"omit_one",dict(**row, excluded_site=name, excluded_days=counts[j],
                         excluded_value=float(vector[j]), remaining_sites=n-1,
                         remaining_days=sum(counts)-counts[j], remaining_mean=float(remaining[index,j])))


def compute(out, data, arms, series):
    keys, sample, moisture, site, refs = data
    pairs = comparison_indices(arms)
    for cohort, included in ANALYSES.items():
        for group,expected in zip(LABELS,TOTALS[cohort]):
            mask = np.isin(sample, included)
            if group != "all":
                mask &= moisture == group
            require(mask.sum() == expected, (cohort,group,"day counts"))
            for vi,(variable,unit) in enumerate(UNITS.items()):
                meta = dict(sample=cohort, moisture=group, variable=variable, units=unit)
                common = mask & np.isfinite(refs[:,1,vi])
                out.add("coverage", dict(**meta, sites=len(set(site[mask])), days=expected,
                        paired_sites=len(set(site[common])), paired_days=int(common.sum()),
                        excluded_from_paired=int((mask & ~common).sum())))
                for paired, ref_idx in ((False,0),(True,0),(True,1)):
                    use = common if paired else mask
                    if not np.any(use):
                        continue
                    scope = dict(**meta, reference=REFERENCE_TYPES[ref_idx])
                    names, counts, matrix, pooled = aggregate(series[:,:,use,vi], refs[use,ref_idx,vi], site[use])
                    emit_metrics(out, scope, arms, names, counts, matrix, pooled, paired)
                    emit_resampling(out, scope, arms, pairs, names, counts, matrix, paired)


def run(source, destination):
    data = read_reference()
    arms, predictions = read_predictions(source, data[0])
    destination.mkdir(parents=True, exist_ok=True)
    out = Tables(destination)
    try:
        compute(out, data, arms, predictions)
    finally:
        out.close()
    included = list(dict.fromkeys(b for b,_ in arms))
    require(out.counts["summary"] == 17 * len(UNITS) * len(arms), "sample coverage")
    require(out.counts["by_seed"] == out.counts["summary"] * len(SEEDS), "seed coverage")
    require(out.counts["by_seed_site"] == out.counts["by_site"] * len(SEEDS), "site-seed coverage")
    require(out.counts["intervals"] == len(comparison_indices(arms))*17*len(UNITS)*len(BOOT),
            "contrast coverage")
    checks = {
        "branches": included, "arms": ARMS, "B1": "A3, no duplicate fits", "seeds": SEEDS,
        "program_sha256": digest(Path(__file__)), "reference_sha256": digest(REFERENCE),
        "predictions_sha256": digest(source), "prediction_rows": len(arms)*len(SEEDS)*len(data[0]),
        "days": len(data[0]), "primary_external_sample": "Additional (282 days)",
        "reference": "Reference for primary scores. Paired tables use the intersection of Reference "
                     "and Adjusted separately by variable. No unavailable value is imputed.",
        "scope": "Extended contains Initial + Return + Additional. Separate is outside all other samples. "
                 "Empty strata are listed only in coverage.csv.",
        "keys": "Site and Date select a unique target. Each branch, arm and seed covers every key once.",
        "averaging": "Compute error per forecast, pool dates and seeds within each site, then average sites "
                     "equally. RMSE uses a site-specific root before averaging. Bias = prediction minus reference.",
        "mse": "mse averages squared errors per seed. ensemble_mse scores the daily mean forecast. "
               "Each is averaged equally over sites and has squared physical units.",
        "response": "r and slope use daily mean forecasts, or one seed in seed-specific rows. "
                    "Within-site Pearson r and OLS slope of forecast on reference have an intercept. "
                    "For pooled rows, center separately at each site and pool equally by day. "
                    "Undefined correlations and slopes are blank.",
        "resampling": "Rows with blank right arm give single-method estimates. Other rows are paired left "
                      "minus right differences. For signed bias a positive contrast does not imply improvement. "
                      "Draw sites intact with replacement, including all days and seeds. Enumerate n**n "
                      "ordered resamples using multinomial multiplicities. Inverse empirical CDF at .025 and .975, "
                      "no interpolation. For 1 site intervals and omission ranges are blank.",
        "python":sys.version.split()[0], "numpy":np.__version__, "output_rows":dict(out.counts),
        "output_sha256":{name+".csv": digest(destination/(name+".csv")) for name in out.counts},
    }
    (destination/"checks.json").write_text(
        json.dumps(checks,indent=2,sort_keys=True,allow_nan=False)+"\n", encoding="utf-8")
    print("Validated",checks["prediction_rows"],"rows for",", ".join(included),"-",destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"results/predictions.csv")
    parser.add_argument("--out", type=Path, default=ROOT/"results/stats")
    args = parser.parse_args()
    run(args.input,args.out)

