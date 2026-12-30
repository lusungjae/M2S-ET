"""Replay frozen networks and recompute tables, isolating each Python installation."""
from pathlib import Path
import argparse
import os
import sys
import subprocess

here = Path(__file__).resolve().parent


def call(exe, file, *flags):
    exe = Path(exe).absolute()
    if not exe.is_file():
        raise FileNotFoundError(exe)
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if os.name == "nt" and (exe.parent/"Library/bin").is_dir():
        root = Path(env["SystemRoot"])
        env["PATH"] = os.pathsep.join(map(str, (exe.parent, exe.parent/"Library/bin",exe.parent/"Scripts",
                                                  root/"System32", root)))
    if (exe.parent/"Library/share/gdal").is_dir():
        env["GDAL_DATA"]=str(exe.parent/"Library/share/gdal")
        env["PROJ_DATA"]=str(exe.parent/"Library/share/proj")
    result = subprocess.run([str(exe), "-B", "-X", "utf8", file, *flags], cwd=here, env=env, capture_output=True,
                            encoding="utf8", errors="replace")
    if result.returncode:
        print(result.stdout, result.stderr)
        raise RuntimeError(f"{exe} failed in {file} with code {result.returncode}")
    print("OK",file,result.stdout,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--network-python",default=sys.executable)
    cli.add_argument("--analysis-python",default=sys.executable)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    a=cli.parse_args()
    data=a.data.resolve()
    out=a.out.resolve()
    if out.exists():
        cli.error("Use a new output folder")
    if not data.is_dir():
        cli.error("Input directory missing. See regional/README.md")
    from verify import verify_assets
    groups={"weight","library"}
    for region in ("france", "spain"):
        if data == (here/"inputs"/region).resolve():
            groups.add(region)
    verify_assets(groups)
    call(a.network_python, "infer.py", "--data", data, "--out", out)
    call(a.analysis_python, "spatial.py", "--data", data, "--out", out)
