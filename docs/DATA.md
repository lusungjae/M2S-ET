# Data access and attribution

[Full list of separate input checksums](INPUTS_SHA256) · [Tower citations and archive identifiers](Tower_Data_Credits.txt) · [Training table schema](../training/input_schema.json) · [Regional schema](../regional/schemas.csv) · [Query schema](../evaluation/query_manifest.csv)

## Satellite inputs included

The two mapping regions cover six visits each. The [raster manifest](../regional/rasters.csv) includes the Earth Engine collection/image key, acquisition or composite dates, band order, shape, projection, affine transform and checksum for each clipped GeoTIFF. Repeated image identifiers on different overpasses do not represent independent acquisitions. Source product pages list the terms for LP DAAC MODIS data, including redistribution. The following identifiers apply to these clipped regional files. Do not infer the collection version of another historical extract from this list.

| Product | Provider identifier | Product information and terms |
| --- | --- | --- |
| MYD11A1 | [10.5067/MODIS/MYD11A1.061](https://doi.org/10.5067/MODIS/MYD11A1.061) | [Daytime surface temperature, time and QC](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD11A1) |
| MYD09GA | [10.5067/MODIS/MYD09GA.061](https://doi.org/10.5067/MODIS/MYD09GA.061) | [Surface reflectance, geometry and QC](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MYD09GA) |
| MCD15A3H | [10.5067/MODIS/MCD15A3H.061](https://doi.org/10.5067/MODIS/MCD15A3H.061) | [Leaf area and absorbed radiation](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD15A3H) |
| MCD12Q1 | [10.5067/MODIS/MCD12Q1.061](https://doi.org/10.5067/MODIS/MCD12Q1.061) | [Annual land cover](https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD12Q1) |

## Additional inputs

1. **Flux observations.** Follow the individual ICOS handle or DOI for each station in [Tower_Data_Credits.txt](Tower_Data_Credits.txt), keeping the named archive version. Follow the [provider terms](https://data.icos-cp.eu/licence). ES-LM1, ES-LgS and FR-Pue supplied the model development observations. The primary training labels are unadjusted H and LE. Daily observations enter the tower-stage objective where available.
2. **Meteorology.** [ERA5 model levels](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-complete?tab=overview) and [ARCO ERA5](https://github.com/google-research/arco-era5) supply upper-air information. Use the [ARCO model-level archive](https://storage.googleapis.com/gcp-public-data-arco-era5/ar/model-level-1h-0p25deg.zarr-v1/.zmetadata) for the corresponding evaluation. Hourly levels 136 and 137 were interpolated to overpass and 15 m above model terrain. The study distinguishes the archival CDS and ARCO calculations. [ERA5-Land](https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=overview) supplies radiation, soil water and near-surface variables. Cite the applicable Copernicus products and check the license for each version. These derived study products include modified Copernicus Climate Change Service information. Neither the European Commission nor ECMWF is responsible for any use made of that information.
3. **Prepared inputs.** The eight compact training tables, complete historical input tree, environmental queries, tower references and regional forcing tables combine multiple sources. This repository lists their identities without assuming a blanket redistribution right. A researcher with permission to obtain the exact processed files can request the listed paths and checksums from the study authors. No public data DOI for those tables is asserted here.
4. **Field diagnostics.** The [tower credits](Tower_Data_Credits.txt) also describe field boundaries, footprints and Sentinel-2 processing. These auxiliary diagnostics were not required to train the primary networks.

## Layout of a separately authorized copy

Keep this directory outside version control. The parent can have any name. The examples use `../local_only`.

| Child | Scope |
| --- | --- |
| `core/` | Eight CSVs for primary training only, byte-identical to a subset of training inputs |
| `training/` | Full archival input and schedule tree required by the original integrity contracts |
| `simulation/` | Drivers, numerical provenance, sensitivity libraries and fixed schedules |
| `evaluation/` | Queries, histories, paired evaluation records and score inputs |
| `regional/` | Prepared map inputs, reference and training records, source tiles and meteorology |

Only a full copy satisfies `python -B verify.py --data ../local_only`. For a subset use its own check. Controlled access, licensing and attribution should be considered separately for each deposit. Do not publish the combined working archive. The study does not provide a general downloader that reconstructs the entire historical preprocessing chain from raw provider files.
