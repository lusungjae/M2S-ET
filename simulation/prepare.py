"""Check or stage the solver and soil-response inputs without running scientific code."""
import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
META = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def safe_path(rel):
    p = PurePosixPath(rel)
    require(not p.is_absolute() and ".." not in p.parts and "\\" not in rel and ":" not in rel, rel)
    return Path(*p.parts)


def checked_files(data, soil):
    """Resolve only manifest entries. External input roots cannot substitute code."""
    files = {}
    if data:
        data = data.resolve()
    for rel, m in META["inputs"].items():
        key = safe_path(rel)
        if not soil and m["scope"] == "soil":
            continue
        if m["type"] == "training":
            src = REPO / "training" / key
            if not src.exists() and data and key.suffix == ".csv":
                src = data / "training" / key
        elif m["type"] == "data":
            if data is None:
                continue
            src = data / "simulation" / key
        else:
            src = HERE / key
        if data is None and m["type"] == "training" and key.suffix == ".csv":
            continue
        require(src.is_file() and not src.is_symlink(), "Missing or linked input: " + str(src))
        require(src.stat().st_size == m["bytes"] and digest(src) == m["sha256"],
                "Input differs from recorded bytes: " + rel)
        files[rel] = src
    if data:
        with files["C/inputs/real.csv"].open(encoding="utf-8-sig", newline="") as stream:
            drivers = list(csv.DictReader(stream))
        counts = Counter(row["site"] for row in drivers if row["sensor"] == "Aqua")
        require(counts == {"ES_LM1": 66, "ES_LgS": 46, "FR_Pue": 68}, "Unexpected driver inventory")
        require(len({(row["site"], row["time"]) for row in drivers}) == len(drivers) == 180,
                "Unexpected driver keys")
        if soil:
            lock = json.loads(files["R11/resistance/lock.json"].read_text(encoding="utf-8"))["files"]
            for name, expected in lock.items():
                require(digest(files[name.replace("\\", "/")]) == expected, name)
            print("Verified", len(lock), "locked soil-response dependencies.")
    return files


def stage(args, files):
    require(args.data, "Supply --data with an authorized input directory.")
    dest = args.out.resolve()
    for root in (REPO, args.data.resolve()):
        require(dest != root and root not in dest.parents, "Choose a new folder outside the repository and data.")
    require(not dest.exists(), "Output already exists: " + str(dest))
    dest.mkdir(parents=True)
    for name, path in files.items():
        if args.regenerate_soil and name.startswith(("R11/resistance/lib/", "R11/resistance/schedules/",
                                                   "R11/resistance/lock.json")):
            continue
        target = dest / safe_path(name)
        if name.startswith("C/") and (args.soil or args.regenerate_soil):
            target = dest / "R4_validation" / safe_path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        require(digest(target) == META["inputs"][name]["sha256"], name)
    sub = dest / "R4_validation" if args.soil or args.regenerate_soil else dest
    for name in ("libraries", "reports", "checks", "logs"):
        (sub / "C" / name).mkdir()
    print("Staged files in", dest)
    print("No simulation, model loading, training or prediction was performed.")


def compare(folder, branch):
    expected = META["frozen_outputs"][branch]
    for name in ("ES_LM1.csv", "ES_LgS.csv", "FR_Pue.csv", "solver_audit.csv"):
        src = folder / name
        require(src.is_file() and digest(src) == expected[name], "Output missing or different: " + name)
    print(branch, "three fold tables and solver audit match the reference SHA-256 values.")


def upstream(args):
    """Match two upstream files by SHA-256 after restoring the archived line endings."""
    files = {}
    for name in ("net_radiation.py", "clumping_index.py"):
        raw = (args.checkout / "pyTSEB" / name).read_bytes()
        stored = raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
        out = name + ".txt"
        pin = META["inputs"]["C/inputs/" + out]["sha256"]
        require(hashlib.sha256(stored).hexdigest() == pin, "Unexpected upstream content: " + name)
        files[out] = stored
    dest = args.out.resolve()
    require(dest != REPO and REPO not in dest.parents, "Keep third-party copies outside the repository.")
    dest.mkdir(parents=True, exist_ok=False)
    for name, blob in files.items():
        (dest / name).write_bytes(blob)
    print("Verified the two module copies. Keep the provider notices and licenses with the copies.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    commands = ap.add_subparsers(dest="action", required=True)
    for action in ("check", "stage"):
        item = commands.add_parser(action)
        item.add_argument("--data", type=Path, required=action == "stage",
                          help="Directory containing simulation/ and training/ private inputs")
        if action == "stage":
            item.add_argument("--out", required=True, type=Path)
            choice = item.add_mutually_exclusive_group()
            choice.add_argument("--soil", action="store_true", help="Stage frozen soil schedules and libraries.")
            choice.add_argument("--regenerate-soil", action="store_true",
                                help="Stage fresh soil inputs, without the saved schedules or soil libraries.")
    item = commands.add_parser("compare")
    item.add_argument("folder", type=Path)
    item.add_argument("--branch", default="original", choices=sorted(META["frozen_outputs"]))
    item = commands.add_parser("upstream")
    item.add_argument("checkout", type=Path, help="Local checkout of the pinned pyTSEB release")
    item.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.action == "compare":
        compare(args.folder, args.branch)
    elif args.action == "upstream":
        upstream(args)
    else:
        include_soil = args.action == "check" or args.soil or args.regenerate_soil
        inputs = checked_files(args.data, include_soil)
        print("Checked", len(inputs), "files from the simulation manifest.",
              "Local inputs included." if args.data else "Public files only. Local inputs omitted.")
        if args.action == "stage":
            stage(args, inputs)


if __name__ == "__main__":
    main()
