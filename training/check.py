"""Check the source, input overlay and environment without model access.

With --stage, build a new isolated copy containing code and verified inputs.
This script never imports the training modules or loads a checkpoint.
"""
import argparse
import ast
import hashlib
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECTS = ("R4_validation", "R7/experiments")
OUTPUT_DIRS = ("runs", "logs", "results", "checks")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def load(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def validate_environment():
    # The original code also tests torch.__version__ and np.__version__ at runtime.
    require(sys.version_info[:2] == (3, 8), "Use Python 3.8 (reference 3.8.19)")
    for name, version in [("numpy", "1.24.3"), ("torch", "2.3.1")]:
        try:
            installed = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise ValueError("Missing package: " + name)
        require(installed == version, "Required %s==%s, found %s" % (name, version, installed))
        print(name, installed)


def check(overlay=None):
    records = load(ROOT / "manifest.json")
    specs = {item["path"]: item for item in records}
    require(len(records) == len(specs) == 489, "Unexpected manifest size")
    selected = {}
    for key, item in specs.items():
        rel = Path(key)
        require(key.startswith(tuple(prefix + "/" for prefix in PROJECTS)) and
                not rel.is_absolute() and ".." not in rel.parts and "\\" not in key
                and ":" not in key, "Invalid manifest path: " + key)
        public = item["distribution"] == "git"
        if not public and overlay is None:
            continue
        base = ROOT if public else overlay
        src = (base / rel).resolve()
        require(base in src.parents, "Manifest path outside its root")
        require(src.is_file(), "Missing file: " + key)
        require(src.stat().st_size == item["bytes"] and digest(src) == item["sha256"],
                "File differs from original: " + key)
        if src.suffix == ".py":
            ast.parse(src.read_text(encoding="utf-8-sig"), filename=key)
        selected[key] = src

    for prefix in PROJECTS:
        def test(spec):
            for k, h in spec.items():
                require(specs[prefix + "/" + k]["sha256"] == h, "Lock mismatch: " + k)
        root = ROOT / prefix
        contract = root / "protocol/design.json"
        design = load(contract)
        require(len(design["seeds"]) == 5 and len(design["folds"]) == 3,
                "Unexpected run dimensions")
        baseline = root / "protocol/lock.json"
        test(load(baseline)["files"])
        if prefix == PROJECTS[0]:
            for name in design["branches"]:
                path = root / "protocol" / (name + ".json")
                branch = load(path)
                require(branch["lock"] == digest(baseline), "Mismatched baseline " + name)
                test(branch["inputs"])
                schedule = load(root / "protocol" / (name + "_schedules.json"))
                require(schedule["inputs"] == digest(path), "Mismatched schedule " + name)
                test(schedule["files"])
    print("Verified %d files. %d separate input files not inspected." %
          (len(selected), len(records) - len(selected)))
    return selected


def stage(selected, overlay, target):
    require(not target.exists(), "Stage must be a new directory")
    for forbidden in [ROOT.parent, overlay]:
        require(target != forbidden and forbidden not in target.parents,
                "Use a new folder outside the repository and the input tree")
    target.mkdir(parents=True)
    for name, source in selected.items():
        dest = target / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(source, dest)
        require(digest(source) == digest(dest), "Copy check failed: " + name)
    for f in ("manifest.json", "check.py", "run_fits.py", "requirements.txt", "README.md", "check_schedules.py", "input_schema.json"):
        shutil.copyfile(ROOT / f, target / f)
    for prefix in PROJECTS:
        for item in OUTPUT_DIRS:
            (target / prefix / item).mkdir()
    (target / ".staged").write_text(digest(ROOT / "manifest.json"), encoding="ascii")
    print("Input copy prepared. No fits, predictions or scoring were run.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, help="Folder containing training/ or the input training/ directory")
    parser.add_argument("--env", action="store_true", help="Also check installed package metadata")
    parser.add_argument("--stage", type=Path, help="Copy the verified files to a new training directory")
    args = parser.parse_args()
    inputs = args.inputs.resolve() if args.inputs else None
    if inputs and (inputs / "training").is_dir():
        inputs = (inputs / "training").resolve()
    if args.stage and not inputs:
        parser.error("--stage requires --inputs")
    payload = check(inputs)
    if args.env:
        validate_environment()
    if args.stage:
        stage(payload, inputs, args.stage.resolve())
