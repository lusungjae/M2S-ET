"""Internal worker for prepare.py. Use only in a newly prepared copy."""
import sys
from pathlib import Path
from hashlib import sha256
import csv

def main():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    work=Path.cwd().resolve()
    project=Path(sys.argv[1]).resolve()
    rel=project.relative_to(work).as_posix()
    held=sys.argv[2]
    base=Path(__file__).resolve().parent
    if rel not in ["R4_validation","R7/experiments"] or base.parent in project.parents:
        raise ValueError(project)
    with (base/"files.csv").open(encoding="utf8",newline="") as f:
        for row in csv.DictReader(f):
            if sha256((work/row["destination"]).read_bytes()).hexdigest()!=row["sha256"]:
                raise ValueError(row["destination"])
    sys.path.insert(0,str(project/"scripts"))
    import train
    import common
    if held not in common.SITES or (project/"runs/original/main"/held).exists():
        raise ValueError(held)
    if rel=="R4_validation":
        seal=common.sha(project/"protocol/original_schedules.json")
        pack=train.make_data("original",held,"main")
        for seed in common.seeds:
            for arm in common.arms:
                train.fit("original","main",held,seed,arm,pack,seal)
    else:
        seal=common.sha(project/"protocol/lock.json")
        for arm in common.arms:
            pack=train.make_data("original",held,"main",arm)
            for seed in common.seeds:
                train.fit("original","main",held,seed,arm,pack,seal)

if __name__=="__main__":
    main()
