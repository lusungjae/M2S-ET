"""Inspect only archived schedule arrays and tabular inputs. No trainer or network import."""
from pathlib import Path
import argparse
import csv

import numpy as np

from check import ROOT, PROJECTS, load, check, require, digest


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def audit(base):
    check(base)
    source = base / PROJECTS[0]
    control = base / PROJECTS[1]
    design = load(ROOT / PROJECTS[0] / "protocol/design.json")
    stage = source / "inputs/original/regional_flux_stage16"
    obs = rows(stage / "data/real.csv")
    require(len(obs) == 180 and sum(bool(v["et_obs"]) for v in obs) == 178, "Tower table")
    for name in ["real", *design["folds"]]:
        p = stage / ("data" if name == "real" else "prior") / (name + ".csv")
        require(digest(p) == digest(source / "C/libraries/original" / p.name),
                "Original library disagrees with archived training table")
    core = donors = matched = 0
    for branch in design["branches"]:
        for split in (["main", "blocked"] if branch == "original" else ["main"]):
            for held in design["folds"]:
                d = source / "protocol/schedules" / branch / split / held
                meta, items = load(d / "split.json"), rows(d / "rows.csv")
                n = len(items)
                require(n == meta["n_rows"] == 12 * meta["n_tasks"], str(d))
                fields = {k: np.unique([r[k] for r in items], return_inverse=True)[1]
                          for k in ["date", "family", "site", "process", "task"]}
                require(all(r["site"] != held for r in items), "Held site in simulation")
                require(all(r["time"] < meta["cuts"].get(r["site"], "9999")
                            for r in rows(d / "observations.csv") if r["role"] == "train"),
                        "Source observation beyond training cut")
                for seed in design["seeds"]:
                    f = d / (str(seed) + ".npz")
                    if branch == "original":
                        require(digest(f) == digest(control / f.relative_to(source)),
                                "Control batches differ from baseline")
                        matched += 1
                    with np.load(f, allow_pickle=False) as batches:
                        q, ref, labels = (batches[k] for k in ("q", "ref", "labels"))
                        for k, steps in [("obs", 100), ("warm", 350)]:
                            b = batches[k]
                            require(b.shape == (steps, 48) and b.min() >= 0 and b.max() < meta["source_n"], k)
                        require(q.shape == ref.shape == (2800, 6), str(f))
                        z = np.sort(np.concatenate([q, ref], 1), axis=1)
                        require(np.all(z >= 0) and np.all(z < n) and np.all(np.diff(z, axis=1) == 1)
                                and np.all(z[:, 0] % 12 == 0), "Incomplete task")
                        require(np.array_equal(np.sort(labels), np.arange(n)) and
                                not np.any(labels == np.arange(n)), "Label permutation")
                        core += 1
                    with np.load(d / ("donors_" + f.name), allow_pickle=False) as assignments:
                        for arm in ("B2", "B3"):
                            idx = assignments[arm]
                            require(np.array_equal(np.sort(idx), np.arange(len(q))), "Reuse")
                            exchanged = ref[idx]
                            for key in ("site", "process"):
                                require(np.all(fields[key][q] == fields[key][exchanged]), key)
                            require(np.all(fields["family"][q] != fields["family"][exchanged]),
                                    "Family overlap")
                            require(not np.any(fields["date"][q][:, :, None] ==
                                               fields["date"][exchanged][:, None, :]), "Date overlap")
                        donors += 1
    require((core, donors, matched) == (75, 75, 30), "Wrong numbers of schedules")
    print("Verified 75 core schedules, 75 exchange schedules, 30 matched control schedules.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Input bundle root or its training directory")
    p = parser.parse_args().inputs.resolve()
    audit((p / "training").resolve() if (p / "training").is_dir() else p)
