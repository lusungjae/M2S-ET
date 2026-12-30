"""Run the archived CPU training code only from a freshly staged copy.

Choose one scope. The two historical forecasting passes are optional and
require every fit, including the time-blocked and shortwave experiments.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from check import PROJECTS, OUTPUT_DIRS, ROOT, check, digest, load, require, validate_environment


def plan(scope):
    for prefix in PROJECTS:
        config = load(ROOT / prefix / "protocol/design.json")
        for branch in config["branches"]:
            if scope != "full" and branch != "original":
                continue
            splits = config["split"] if branch == "original" else ["main"]
            for split in splits:
                if scope == "primary" and split != "main":
                    continue
                if scope == "blocked" and split != "blocked":
                    continue
                for held in config["folds"]:
                    yield prefix, ("train", branch, split, held), len(config["seeds"]) * len(config["arms"])


def execute(prefix, call, environment):
    location = ROOT / prefix
    logpath = location / "logs" / ("_".join(call) + ".log")
    print(prefix, *call, flush=True)
    with logpath.open("xb") as log:
        subprocess.run([sys.executable, "-B", "-u", "scripts/" + call[0] + ".py", *call[1:]],
                       cwd=location, env=environment, stdout=log, stderr=subprocess.STDOUT,
                       check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", required=True, choices=["primary", "blocked", "full"])
    ap.add_argument("--historical-evaluation", action="store_true",
                    help="After full training run both historical forecast and assessment scripts")
    ap.add_argument("--list", action="store_true", help="Only print job definitions")
    args = ap.parse_args()
    if args.historical_evaluation and args.scope != "full":
        ap.error("The original prediction seals require --scope full")
    jobs = list(plan(args.scope))
    n = sum(num for _, _, num in jobs)
    require(n == (510 if args.scope == "full" else 120), "Unexpected job count")
    print("Planned fits:", n)
    if args.list:
        for group, call, count in jobs:
            print(group, *call, count)
        return
    marker = ROOT / ".staged"
    require(marker.is_file() and marker.read_text(encoding="ascii") == digest(ROOT / "manifest.json"),
            "Use check.py --inputs <data> --stage <fresh-path> and run this command in that copy")
    require(not sys.flags.optimize and not os.getenv("PYTHONOPTIMIZE"),
            "Original checks require Python assertions. Disable optimization.")
    validate_environment()
    check(ROOT)
    for group in PROJECTS:
        for name in OUTPUT_DIRS:
            path = ROOT / group / name
            require(path.is_dir() and not any(path.iterdir()), "Non-empty or missing output " + name)
        for name in ("fit_seal.json", "prediction_seal.json"):
            require(not (ROOT / group / "protocol" / name).exists(), "Seal already present")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONUTF8="1")
    for group, call, _ in jobs:
        execute(group, call, env)
    if args.historical_evaluation:
        for group in PROJECTS:
            execute(group, ("forecast",), env)
            execute(group, ("score",), env)
        execute(PROJECTS[0], ("fold_metrics",), env)


if __name__ == "__main__":
    main()
