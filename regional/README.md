# Regional ET demonstration

The study estimates daily evapotranspiration (ET) at 1 km in two 64 × 64 km areas. The paper maps `prior_et`, the shared-reference estimate averaged over three pairs of source towers and three initializations. These examples describe coverage and spatial variation. They do not provide independent spatial accuracy estimates.

|Area|Year|Visits|Candidate pixel-days|Valid pixel-days|Pixels with at least two valid dates|
|---|---:|---:|---:|---:|---:|
|Southwestern France|2018|6|24,576|12,610|3,296|
|Southeastern Spain|2014|6|24,576|5,490|1,377|

## What is in this repository

- `sources/{france,spain}/YYYY-MM-DD/` contains 60 original MODIS input GeoTIFFs. Each of the 12 overpasses has five files from four products. Dates in paths denote overpasses. The vegetation composite and annual land cover dates can differ. Some source images recur across overpasses. The full inventory has 38 distinct Earth Engine image IDs and 50 distinct TIFF byte sequences.
- [rasters.csv](rasters.csv) gives the provider ID, temporal window, ordered bands, grid shape, data type, nodata metadata, projection label, affine coefficients and SHA-256 of each input. Numeric zeros in quality bands can be valid. Use product-specific QA before applying masks. The native sinusoidal source grids differ from the analysis grid.
- [grid.csv](grid.csv) lists each processed grid extent and date. Both target grids use EPSG:32630, coordinates in metres, 1,000 m cells, rows from north to south and columns from west to east. [weather.csv](weather.csv) identifies temporal support and meteorological heights. [schemas.csv](schemas.csv) lists columns of processed inputs.
- `../artifacts/regional/` contains 18 regional weight files. Each of three held-out tower labels and three seeds (42, 103 and 211) identifies a pair of files. `PoolSameDaily` provides the paper's shared-reference estimates. `TSDaily` provides the base estimates retained by the regional script. Keep these three-seed map runs separate from the five-initialization site comparisons.
- [assets.csv](assets.csv) includes hashes and sizes of the public assets **and** the additional prepared inputs needed to reproduce the example. Paths are relative to this directory. The public GeoTIFFs and checkpoints alone are insufficient for a full map run.

## Check files without loading any network

Run commands from the repository root. Python 3.8 or later suffices for the first two commands. The third reads every TIFF with NumPy and Rasterio. These commands do not execute inference or download data.

```sh
python -B regional/verify.py
python -B regional/verify.py --public
python -B regional/verify.py --public --spatial
```

## How to identify and obtain the inputs

The GeoTIFFs are clipped exports of the following NASA LP DAAC MODIS Collection 6.1 products, accessed through Google Earth Engine. Source IDs and band order in [rasters.csv](rasters.csv) identify the exact imagery. To retrieve imagery independently, open each catalogue, select the listed image ID and bands, use the source TIFF grid and retain the relevant QA layers. Encoders, export settings and service changes can alter the file digest. Use the bundled TIFFs to recover the exact bytes.

|Product|Fields and spatial support|
|---|---|
|[MYD11A1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1)|Aqua daytime land surface temperature, view time, angle and quality, nominal 1 km|
|[MYD09GA](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD09GA)|Daily Aqua surface reflectance and quality, 500 m plus 1 km geometry and state flags|
|[MCD15A3H](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD15A3H)|Leaf area index and absorbed radiation fraction, four-day 500 m composite covering the overpass|
|[MCD12Q1](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD12Q1)|Annual 500 m IGBP land cover and quality|

The prepared forcing combines these observations with [ERA5 model levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete) and [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land). The regional archive records the nearest ERA5 node for each pixel. Temperature, humidity and wind were interpolated to 15 m above model terrain and the overpass time. [Hourly ERA5-Land](https://developers.google.com/earth-engine/datasets/catalog/ECMWF_ERA5_LAND_HOURLY) provided radiation and water content using four neighbouring cells. Root-zone moisture uses thickness weights 0.07, 0.21 and 0.72 for layers 1–3. Surface moisture uses layer 1. Both moisture indices were normalized by soil-specific wilting point and field capacity and clipped to 0.04–0.98. Daily shortwave radiation uses 24 hours in UTC.

Processing screened temperature, reflectance and vegetation separately at 50% valid area, selected land cover classes 10, 12 and 14, checked the green fraction and retained pixels with at least two usable visits. Canopy height was fixed at 0.5 m for grass and 1.2 m for crops and mosaics. Use the paper's mapping criteria, which differ from the tower screens. This release starts the mapping workflow from prepared inputs. It does not reconstruct every export, QA and regridding step from raw archives. Check the original providers' terms and cite the products when obtaining data.

## Additional inputs for authorized local use

Obtain the prepared tables from an authorized data holder or provide corresponding inputs. Keep them outside any public commit. In a separate working copy, overlay these directories under `regional/` without replacing the scripts or TIFFs.

|Location|Contents|
|---|---|
|`prior/<fold>.csv`|Three libraries of simulated tasks used in reference retrieval|
|`references/<fold>_references.csv`|Three reference tables from the other two towers in each fold|
|`inputs/<area>/`|Complete `grid.parquet`, valid `query.csv`, local environmental `history.csv` and `available_energy.parquet` for heat balance diagnostics. Spain also retains `coverage.csv`.|
|`training/`|Tower observations, history and scales for the optional regional fit, unused during inference|
|`sources/<area>/`|Additional provenance only, comprising `weather_15m.parquet` and the `satellite.parquet` and `atmosphere.parquet` partitions under each date. These are intermediate products, separate from the public TIFFs.|

The network needs no target flux labels. All visits must be available together for each pixel. In `query.csv`, `site` is the pixel identifier and `time` is UTC. Air and surface temperatures are in K, wind in m/s, vapour pressure deficit in kPa, downwelling shortwave and longwave fluxes in W/m², leaf area index in m²/m², moisture indices dimensionless, canopy height in m and the daily conversion factor in (mm/day)/(W/m²). History contains weather and surface observations only.

## Run the regional workflow

The archived configuration separates the CPU network environment (Python 3.8.19, [requirements-network.txt](requirements-network.txt)) from the spatial environment (Python 3.10.20, [requirements-map.txt](requirements-map.txt)). Install dependencies in separate environments using `python -m pip install -r regional/requirements-network.txt` and `python -m pip install -r regional/requirements-map.txt` respectively. Pass absolute paths to the two interpreters below. Do not reuse an existing output path.

```sh
python -B regional/verify.py --all
python -B regional/verify.py --all --spatial
python -B regional/run.py --data regional/inputs/france --out ../france-run --network-python /path/to/network/python --analysis-python /path/to/spatial/python
python -B regional/run.py --data regional/inputs/spain --out ../spain-run --network-python /path/to/network/python --analysis-python /path/to/spatial/python
```

Use the spatial Python environment for `--spatial`. The full check expects all 122 assets. For a separate data tree, use `--root /path/to/local/regional` with `--all` to check that tree, including the TIFFs. Checkpoints are always read from the repository. Inference itself requires the two reference libraries and the selected area's prepared inputs. `infer.py` creates per-fold and per-seed results. `spatial.py` writes `spatial.parquet`, `bands.csv`, summary tables and one `geotiff/flux_*.tif` per date. The `prior_et` band is the paper's daily ET in mm/day. Other estimates and diagnostic bands follow the original driver. Prediction TIFFs are outputs, never input rasters.

The optional `train.py` implements only the regional fits from the archived simulated tasks. It writes only into a new directory and compares fitted parameters against the regional checkpoints. The broader study's eight training schedules are documented separately in [training](../training/README.md).

```sh
python -B regional/train.py --out ../regional-fit --fold ES_LM1 --seed 42
```

This release preserves the numerical model, makes interpreter and checkpoint paths portable, replaces historical path checks with the file manifest and removes the obsolete lower-height example. Preparation checks covered digests, TIFF metadata, grid alignment and query rows. No model training or inference was run during packaging.
