"""Verify the regional deployment by digest and (optionally) spatial checks. No model imports."""
import argparse
import csv
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = {"weight": 18, "library": 6, "training": 3, "france": 4, "spain": 5,
            "modis": 60, "partitions": 24, "weather": 2}


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def require(valid, msg):
    if not valid:
        raise ValueError(msg)


def check_manifest():
    catalog = rows("assets.csv")
    for group, number in EXPECTED.items():
        require(sum(r["scope"] == group for r in catalog) == number, group)
    require(len(catalog) == len({r["path"] for r in catalog}) == sum(EXPECTED.values()), "asset count")
    for r in catalog:
        p = Path(r["path"])
        require(not p.is_absolute() and len(r["sha256"]) == 64, r["path"])
        if r["scope"] == "weight":
            require(p.parent == Path("../artifacts/regional") and p.suffix == ".pt", r["path"])
        else:
            require(".." not in p.parts, r["path"])
    digests = {r["path"]: r["sha256"] for r in catalog}
    images = rows("rasters.csv")
    require(len(images) == len({r["path"] for r in images}) == 60, "raster slots")
    require(len({r["source_image"] for r in images}) == 38, "MODIS IDs")
    require(all(digests[r["path"]] == r["sha256"] for r in images), "raster digest")
    grids = rows("grid.csv")
    require(len(grids) == len({(r["area"], r["date"]) for r in grids}) == 12, "grid dates")
    for g in grids:
        require(sum(r["area"] == g["area"] and r["overpass"] == g["date"] for r in images) == 5, g)
    return catalog


def verify_assets(groups, root=HERE):
    """Read only bytes of local files. Weights always resolve under artifacts/regional."""
    catalog = check_manifest()
    require(set(groups) <= set(EXPECTED), "Unknown group")
    checked = 0
    errors = []
    for r in catalog:
        if r["scope"] not in groups:
            continue
        src = (HERE if r["scope"] == "weight" else root) / r["path"]
        if not src.is_file():
            errors.append(f"missing {r['path']}")
            continue
        if src.stat().st_size != int(r["bytes"]) or hashlib.sha256(src.read_bytes()).hexdigest() != r["sha256"]:
            errors.append(f"mismatch {r['path']}")
            continue
        checked += 1
    if errors:
        raise ValueError(f"{len(errors)} failures. See regional/README.md\n" + "\n".join(errors[:10]))
    print(f"Verified SHA-256 of {checked} files ({', '.join(sorted(groups))})")


def check_rasters(root):
    import numpy as np
    import rasterio as rio
    for r in rows("rasters.csv"):
        with rio.open(root / r["path"]) as image:
            require(image.crs and "Sinusoidal" in image.crs.to_wkt(), r["path"])
            require(image.read().shape == (len(r["bands"].split("|")), int(r["height"]), int(r["width"])), r["path"])
            np.testing.assert_allclose(image.transform[:6], [float(x) for x in r["affine"].split("|")], rtol=0, atol=1e-6)
    print("Read 60 input TIFFs and checked spatial metadata")


def check_grids(root):
    import numpy as np
    import pandas as pd
    for area, expected in [("france", 12610), ("spain", 5490)]:
        base = root / "inputs" / area
        sources = root / "sources" / area
        g = pd.read_parquet(base / "grid.parquet")
        q = pd.read_csv(base / "query.csv", float_precision="round_trip")
        h = pd.read_csv(base / "history.csv", float_precision="round_trip")
        e = pd.read_parquet(base / "available_energy.parquet")
        weather = pd.read_parquet(sources / "weather_15m.parquet").set_index("record_id", verify_integrity=True)
        require(len(g) == 24576 and g.record_id.is_unique and not g.duplicated(["date","row","col"]).any(), area)
        require(set(g.record_id) == set(weather.index), area + " weather IDs")
        require(not g.tower_data_read.any() and not g.is_permanent_spatial_holdout.any(), area + " eligibility")
        v = g[g.valid].reset_index(drop=True)
        require(len(q) == len(v) == expected and (q.groupby("site").size() >= 2).all(), area + " queries")
        require(set(h.site) == set(q.site) and not h.duplicated(["site","time"]).any(), area + " history")
        require(e.record_id.is_unique and set(e.record_id) == set(v.record_id), area + " energy IDs")
        require(v[["site","time"]].equals(q[["site","time"]]), area + " ordered query keys")
        np.testing.assert_array_equal(q.iloc[:,2:].values, v[q.columns[2:]].values)
        met = ["ta_k","wind","vpd_kpa"]
        np.testing.assert_allclose(weather.loc[v.record_id,met].values, v[met].values, rtol=0, atol=1e-10)
        require(v.z_u.eq(15).all() and v.z_T.eq(15).all(), area + " height")
        for r in rows("grid.csv"):
            if r["area"] != area:
                continue
            sub = g[g.date == r["date"]]
            require(len(sub) == int(r["pixels"]) == 4096 and sub.valid.sum() == int(r["valid"]), r["date"])
            require(sub.grid_crs.eq(r["crs"]).all() and sub.grid_resolution_m.eq(1000).all(), r["date"])
            np.testing.assert_array_equal(sub.x_center_m, float(r["xmin"]) + (sub.col + 0.5)*1000)
            np.testing.assert_array_equal(sub.y_center_m, float(r["ymax"]) - (sub.row + 0.5)*1000)
            for part in ("satellite", "atmosphere"):
                p = pd.read_parquet(sources / r["date"] / (part + ".parquet"), columns=["record_id", "target_row", "target_col"])
                require(len(p) == len(sub) and not p.duplicated(["target_row","target_col"]).any(), r["date"])
                expected_cells = set(zip(sub.row, sub.col))
                require(set(zip(p.target_row,p.target_col)) == expected_cells, r["date"])
                if part == "atmosphere":
                    require(set(p.record_id) == set(sub.record_id), r["date"] + " joint ID")
        print(f"{area} checked {len(g)} grid rows and {len(q)} valid pixel-days on {q.site.nunique()} pixels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--weights", action="store_true", help="Read checkpoint bytes without deserialization")
    mode.add_argument("--public", action="store_true", help="Check weights and MODIS input GeoTIFFs")
    mode.add_argument("--all", action="store_true", help="Include every input and checkpoint")
    mode.add_argument("--data", action="store_true", help="Check all local data without checkpoints")
    parser.add_argument("--spatial", action="store_true", help="Also read TIFFs, plus table alignment for --all or --data")
    parser.add_argument("--root", type=Path, default=HERE, help="Directory containing sources/, inputs/, prior/ and related data")
    args = parser.parse_args()
    if args.spatial and not (args.all or args.data or args.public):
        parser.error("Use --public, --all or --data with --spatial")
    if args.all or args.data:
        verify_assets(set(EXPECTED) - ({"weight"} if args.data else set()), args.root)
        if args.spatial:
            check_rasters(args.root)
            check_grids(args.root)
    elif args.public:
        verify_assets({"weight", "modis"}, args.root)
        if args.spatial:
            check_rasters(args.root)
    elif args.weights:
        verify_assets({"weight"})
    else:
        print(f"Validated {len(check_manifest())} regional manifest entries. Use --public or --all to check file contents.")
