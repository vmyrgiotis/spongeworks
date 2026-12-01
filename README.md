# SpongeWorks

SpongeWorks is a notebook-driven Earth Observation workflow for flood monitoring and related indicators over user-defined areas of interest (AOIs).

The main workflow is implemented in the notebook `Notebook - SpongeWorks.ipynb`.

## What the Notebook Does

The notebook builds a processing chain that:

- defines AOIs and a period of interest;
- fetches EO products through openEO and STAC APIs;
- saves yearly/period outputs as GeoTIFF and NetCDF files;
- generates map images for visual inspection and reporting.

## Implemented Processing Blocks

1. Area and period setup
- Loads AOIs from site-specific vector files.
- Builds a bounding box around AOIs for EO queries.

2. Sentinel-2 NDWI
- (Optional extraction block) queries Sentinel-2 L2A, masks cloud/shadow classes, computes NDWI, and downloads GeoTIFF outputs.
- Loads NDWI rasters, builds a time-indexed xarray dataset, computes anomaly index relative to baseline mean, and writes NetCDF.
- Produces per-date NDWI PNG maps clipped/reprojected to AOI context.

3. Sentinel-1 backscatter (VV/VH)
- Loads backscatter NetCDF and prepares VV/VH channels.
- Computes VH/VV ratio and a simple water mask using threshold rules.
- Produces per-date PNG panels (VV, VH/VV ratio, water mask).

4. Soil Moisture (SSM)
- (Optional extraction block) queries `CGLS_SSM_V1_EUROPE` and downloads rasters.
- Builds a time-indexed SSM dataset and saves NetCDF.
- Produces per-date SSM PNG maps.

5. Global Flood Monitoring (GFM)
- Includes STAC-based retrieval and plotting blocks (currently commented in parts of the notebook).

### Seasonal soil-moisture anomalies

The final section of [`spongeworks_UDP_WIP.ipynb`](./spongeworks_UDP_WIP.ipynb)
reads [Eurac CGLS_SSM STAC](https://stac.eurac.edu/collections/CGLS_SSM/items)
and computes a seasonal z-score per native pixel and observation date:
`(SSM - seasonal mean) / seasonal standard deviation`.
It uses valid observations within +/-3 calendar days of the matching date in
each of the previous three years, with February 29 mapped to February 28 in
non-leap reference years. Population standard deviation (`ddof=0`) is used;
fewer than two valid samples or zero variance gives a missing z-score.
Positive anomalies indicate wetter conditions, negative anomalies drier conditions.

Run the AOI/POI setup and the two soil-moisture cells. Processing runs locally,
not as an openEO UDP: the STAC assets are Kerchunk indexes referencing original
daily NetCDFs, which are downloaded and subset to the AOI's bounding box.
Packed flags/no-data are masked before scaling to percent saturation.
The native grid and observation dates are retained, without interpolation.
Missing target observations remain missing; incomplete reference years are
allowed, with actual per-pixel support recorded in `baseline_sample_count`.

Target intervals use inclusive starts and exclusive ends. They must be inside
the collection's advertised coverage (currently 2014-10-03 through 2024-08-17);
the notebook's November 2024 POI is deliberately rejected rather than silently
clipped. The AOI must overlap the European grid. Start with a short POI because
daily files are downloaded synchronously, and history is held in local memory
for each target year.

Annual NetCDFs are written under
`eo_data/<site>/SSM_seasonal_anomaly/<year>/` with variables `ssm`,
`soil_moisture_anomaly`, `seasonal_mean`, `seasonal_std`, and
`baseline_sample_count`. Focused offline tests can be run with:

```bash
uv run python -m unittest discover -s tests -p 'test_soil_moisture_anomaly.py'
```

## Repository Outputs

Generated outputs are written to:

- `eo_data/` for downloaded/processed EO data (GeoTIFF, NetCDF)
- `images/` for generated figures

These directories are intentionally excluded from version control.

## Environment and Running

This repository uses Python 3.12+ and dependencies declared in `pyproject.toml`.

Typical workflow:

```bash
uv sync
uv run jupyter lab
```

Then open `Notebook - SpongeWorks.ipynb` and run the relevant cells for your site and time window.
