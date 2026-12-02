# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "contextily>=1.7.1",
#     "folium>=1.0.0",
#     "geopandas>=1.2.0",
#     "mapclassify>=2.8.0",
#     "marimo>=0.26.0",
#     "matplotlib>=3.11.2",
#     "netcdf4>=1.7.2",
#     "numpy>=2.5.5",
#     "openeo>=0.55.0",
#     "pandas>=3.1.2",
#     "rioxarray>=0.23.0",
#     "shapely>=2.2.0",
#     "xarray>=2026.9.0",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(
    app_title="SpongeWorks — openEO UDP workflows",
    layout_file="layouts/spongeworks_udp_webinar.slides.json",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""

    # 🌊 SpongeWorks — Water & Soil-Moisture Monitoring with openEO UDPs

    **Reusable Earth-observation workflows for sponge-landscape monitoring, packaged as
    [openEO User-Defined Processes (UDPs)](https://open-eo.github.io/openeo-python-client/udp.html)
    on the [Copernicus Data Space Ecosystem (CDSE)](https://dataspace.copernicus.eu/).**

    This notebook demonstrates four complementary wetness indicators over a study site:

    | # | Indicator | Sensor / source | UDP id |
    |---|-----------|-----------------|--------|
    | 1 | NDWI surface water | Sentinel-2 L2A | `ndwi_s2_clear_v2` |
    | 2 | Flood mask — fixed backscatter thresholds | Sentinel-1 GRD | `flood_mask_s1_vh_v2` |
    | 3 | Flood mask — per-pixel seasonal thresholds | Sentinel-1 GRD | `flood_mask_s1_seasonal_p05_v1` |
    | 4 | Soil-moisture seasonal anomaly (z-score) | CLMS SSM Europe 1 km | `ssm_seasonal_anomaly_zscore_v1` |

    **How to drive this deck** (powered by reveal.js — arrow keys to navigate,
    press `S` for speaker view, `C` to toggle code on a slide)

    1. Pick a site and period of interest — the AOI map updates reactively.
    2. Click **Connect** to authenticate with your (free) CDSE account.
    3. Each workflow has its own ▶ button that registers the UDP on the backend and
       launches batch jobs. *Nothing is submitted until you press it.*
    4. Results are downloaded as NetCDF and animated as GIFs.

    > ⚠️ Batch jobs run on CDSE infrastructure and consume processing credits.
    > Expect a few minutes per job.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 0 · Setup

    Imports, plus one shared helper that animates any of the downloaded NetCDF
    time-series over an OpenTopoMap basemap and saves it as a GIF.
    """)
    return


@app.cell
def _():
    import calendar
    import json
    import math
    import os
    from datetime import date, timedelta
    from glob import glob
    from pathlib import Path

    import contextily as ctx
    import folium
    import geopandas as gpd
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import rioxarray  # noqa: F401 -- enables the .rio accessor on xarray objects
    import xarray as xr
    from matplotlib.animation import PillowWriter
    from shapely.geometry import box

    import openeo
    from openeo import UDF
    from openeo.api.process import Parameter

    mo.md(
        "**Environment ready** — geospatial stack (`geopandas`, `xarray`, "
        "`rioxarray`, `contextily`, `folium`) and the `openeo` client are imported."
    )
    return (
        Parameter,
        Path,
        PillowWriter,
        UDF,
        box,
        calendar,
        ctx,
        date,
        folium,
        glob,
        gpd,
        json,
        math,
        mo,
        np,
        openeo,
        os,
        pd,
        plt,
        timedelta,
        xr,
    )


@app.cell
def _(Path, PillowWriter, ctx, mo, np, pd, plt, xr):
    def render_water_gif(nc_path, cbar_label, title_prefix):
        """Animate binary water/flood frames (value > 0) over an OpenTopoMap basemap."""
        gif_path = Path(nc_path).with_suffix(".gif")

        with xr.open_dataset(nc_path, decode_coords="all") as plot_ds:
            plot_variable = next(
                name for name in plot_ds.data_vars
                if plot_ds[name].ndim >= 2 and name != "crs"
            )
            plot_data = plot_ds[plot_variable].load()

        for band_axis in ("band", "bands"):
            if band_axis in plot_data.dims:
                plot_data = plot_data.isel({band_axis: 0}, drop=True)

        raster_crs = plot_data.rio.crs
        if raster_crs is None:
            raise ValueError(
                "The NetCDF has no readable CRS. Assign its known source CRS "
                "with plot_data.rio.write_crs(...) before adding the basemap."
            )

        time_axis = next(dim for dim in ("t", "time") if dim in plot_data.dims)
        plot_data = plot_data.sortby(time_axis)
        if plot_data.sizes[time_axis] == 0:
            raise ValueError("The dataset contains no time steps to animate.")

        def water_mask_at(frame_index):
            frame = plot_data.isel({time_axis: frame_index}).transpose("y", "x")
            return (frame > 0).where(frame.notnull() & (frame > 0))

        frame_fig, frame_ax = plt.subplots(figsize=(10, 6))
        try:
            water_layer = water_mask_at(0).plot.pcolormesh(
                ax=frame_ax, x="x", y="y", cmap="Blues",
                vmin=0, vmax=1, alpha=0.80, zorder=2,
                cbar_kwargs={"label": cbar_label},
            )
            ctx.add_basemap(
                frame_ax, source=ctx.providers.OpenTopoMap, crs=raster_crs, zorder=0
            )
            frame_ax.set_aspect("equal")
            frame_ax.set_axis_off()
            title = frame_ax.set_title(f"{title_prefix} - 0000-00-00")
            frame_fig.tight_layout()

            writer = PillowWriter(fps=2)
            with writer.saving(frame_fig, str(gif_path), dpi=100):
                for frame_index in range(plot_data.sizes[time_axis]):
                    timestamp = pd.Timestamp(
                        plot_data[time_axis].isel({time_axis: frame_index}).values
                    )
                    water_layer.set_array(water_mask_at(frame_index).values.ravel())
                    title.set_text(f"{title_prefix} - {timestamp:%Y-%m-%d}")
                    writer.grab_frame()
        finally:
            plt.close(frame_fig)

        print(f"Saved GIF: {gif_path}")
        return gif_path


    def render_anomaly_gif(nc_path, cbar_label, title_prefix):
        """Animate positive soil-moisture anomalies over an OpenTopoMap basemap."""
        gif_path = Path(nc_path).with_suffix(".gif")

        with xr.open_dataset(nc_path, decode_coords="all") as plot_ds:
            if "soil_moisture_anomaly" in plot_ds.data_vars:
                plot_data = plot_ds["soil_moisture_anomaly"].load()
            else:
                plot_variable = next(
                    name for name in plot_ds.data_vars
                    if plot_ds[name].ndim >= 2 and name != "crs"
                )
                plot_data = plot_ds[plot_variable].load()

        for band_axis in ("band", "bands"):
            if band_axis in plot_data.dims:
                plot_data = plot_data.isel({band_axis: 0}, drop=True)

        raster_crs = plot_data.rio.crs
        if raster_crs is None:
            raise ValueError(
                "The NetCDF has no readable CRS. Assign its known source CRS "
                "with plot_data.rio.write_crs(...) before adding the basemap."
            )

        time_axis = next(dim for dim in ("t", "time") if dim in plot_data.dims)
        plot_data = plot_data.sortby(time_axis)
        if plot_data.sizes[time_axis] == 0:
            raise ValueError("The dataset contains no time steps to animate.")

        if all(dim in plot_data.dims for dim in ("y", "x")):
            y_dim, x_dim = "y", "x"
        elif all(dim in plot_data.dims for dim in ("lat", "lon")):
            y_dim, x_dim = "lat", "lon"
        else:
            raise ValueError(
                f"Expected spatial dims ('y','x') or ('lat','lon'), found {plot_data.dims}."
            )

        # Flood indication: keep only positive anomaly (wetter than seasonal baseline).
        positive_data = plot_data.where(plot_data > 0)
        pos_q98 = float(np.nanquantile(positive_data.values, 0.98))
        if not np.isfinite(pos_q98) or pos_q98 == 0:
            pos_q98 = 1.0

        def positive_anomaly_at(frame_index):
            return positive_data.isel({time_axis: frame_index}).transpose(y_dim, x_dim)

        frame_fig, frame_ax = plt.subplots(figsize=(10, 6))
        try:
            anomaly_layer = positive_anomaly_at(0).plot.pcolormesh(
                ax=frame_ax, x=x_dim, y=y_dim, cmap="Blues",
                vmin=0, vmax=pos_q98, alpha=0.80, zorder=2,
                cbar_kwargs={"label": cbar_label},
            )
            ctx.add_basemap(
                frame_ax, source=ctx.providers.OpenTopoMap, crs=raster_crs, zorder=0
            )
            frame_ax.set_aspect("equal")
            frame_ax.set_axis_off()
            title = frame_ax.set_title(f"{title_prefix} - 0000-00-00")
            frame_fig.tight_layout()

            writer = PillowWriter(fps=2)
            with writer.saving(frame_fig, str(gif_path), dpi=100):
                for frame_index in range(plot_data.sizes[time_axis]):
                    timestamp = pd.Timestamp(
                        plot_data[time_axis].isel({time_axis: frame_index}).values
                    )
                    anomaly_layer.set_array(positive_anomaly_at(frame_index).values.ravel())
                    title.set_text(f"{title_prefix} - {timestamp:%Y-%m-%d}")
                    writer.grab_frame()
        finally:
            plt.close(frame_fig)

        print(f"Saved GIF: {gif_path}")
        return gif_path

    mo.md(
        "**Visualisation helpers defined** — `render_water_gif` and "
        "`render_anomaly_gif` animate the downloaded NetCDF time-series "
        "over an OpenTopoMap basemap."
    )
    return render_anomaly_gif, render_water_gif


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1 · Study area & period of interest

    Pick a **site** and a **period of interest (POI)**. The site's areas of interest
    (AOIs) are loaded from local vector files, then a bounding box with a 1 km margin
    is built around them (computed in the site's UTM zone, exported in EPSG:4326).

    This bounding box becomes the `spatial_extent` passed to every UDP below.
    """)
    return


@app.cell
def _(mo):
    site_picker = mo.ui.dropdown(
        options=["milton", "leze", "pinios", "vecht"],
        value="milton",
        label="Site",
    )
    poi_start = mo.ui.date(value="2024-11-20", label="POI start")
    poi_end = mo.ui.date(value="2024-11-30", label="POI end")

    mo.hstack([site_picker, poi_start, poi_end], justify="start", gap=2)
    return poi_end, poi_start, site_picker


@app.cell
def _(Path, box, gpd, mo, pd, poi_end, poi_start, site_picker):
    site_name = site_picker.value
    poi = [poi_start.value.isoformat(), poi_end.value.isoformat()]
    startYear = int(poi[0][:4])
    endYear = int(poi[1][:4])

    DATA_DIR = Path("/Users/vm/Desktop/dir.tmp/spongeworks/data")
    EO_DATA_DIR = Path("/Users/vm/Desktop/dir.tmp/spongeworks/eo_data")

    if site_name == "pinios":
        aois = gpd.read_file(DATA_DIR / "Pinios/gis_data/s7_lake_karla/s7_lake_karla.shp")
    elif site_name == "vecht":
        _a1 = gpd.read_file(DATA_DIR / "Vecht/vecht_top_aos 1.gpkg")
        _a2 = gpd.read_file(DATA_DIR / "Vecht/vecht_top_sites.gpkg")
        aois = gpd.GeoDataFrame(pd.concat([_a1, _a2], ignore_index=True), crs=_a1.crs)
    elif site_name == "leze":
        _a1 = gpd.read_file(DATA_DIR / "Leze/hedges_aos.gpkg")
        _a2 = gpd.read_file(DATA_DIR / "Leze/eval_sites_aos.gpkg")
        aois = gpd.GeoDataFrame(pd.concat([_a1, _a2], ignore_index=True), crs=_a1.crs)
    elif site_name == "milton":
        aois = gpd.read_file(DATA_DIR / "Milton/vectors/milton_points.geojson")
    else:
        raise ValueError(f"Unknown site: {site_name!r}")

    BBOX_MARGIN_M = 1000  # margin around the AOIs, in metres

    _aois_metric = aois.to_crs(aois.estimate_utm_crs())
    _minx, _miny, _maxx, _maxy = _aois_metric.total_bounds
    _bbox_metric = box(
        _minx - BBOX_MARGIN_M, _miny - BBOX_MARGIN_M,
        _maxx + BBOX_MARGIN_M, _maxy + BBOX_MARGIN_M,
    )
    bbox_gdf = gpd.GeoDataFrame(
        geometry=[_bbox_metric], crs=_aois_metric.crs
    ).to_crs("EPSG:4326")

    W, S, E, N = bbox_gdf.total_bounds

    mo.md(
        f"**Site:** `{site_name}` &nbsp;·&nbsp; **POI:** {poi[0]} → {poi[1]} "
        f"&nbsp;·&nbsp; **bbox (EPSG:4326):** "
        f"W={W:.4f}, S={S:.4f}, E={E:.4f}, N={N:.4f}"
    )
    return (
        E,
        EO_DATA_DIR,
        N,
        S,
        W,
        aois,
        bbox_gdf,
        endYear,
        poi,
        site_name,
        startYear,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Interactive AOI map

    Blue outline = query bounding box · red = areas/points of interest
    (hover for attributes, toggle layers top-right).
    """)
    return


@app.cell
def _(aois, bbox_gdf, folium):
    interactive_map = bbox_gdf.explore(
        tiles="OpenStreetMap",
        color="blue",
        style_kwds={"fill": False, "weight": 2},
        name="AOI bounding box",
    )
    aois.explore(
        m=interactive_map,
        color="red",
        tooltip=True,
        name="Areas / points of interest",
    )
    folium.LayerControl().add_to(interactive_map)

    _b = bbox_gdf.total_bounds
    interactive_map.fit_bounds([[_b[1], _b[0]], [_b[3], _b[2]]])
    interactive_map
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2 · Connect to the CDSE openEO federation

    Authentication uses OIDC: a browser window opens, you log in with your
    [CDSE account](https://dataspace.copernicus.eu/) (free registration), and the
    client caches the refresh token locally.

    **What is a UDP?** A *User-Defined Process* is a parameterised openEO process
    graph stored server-side under your account. You register it once with
    `connection.save_user_defined_process(...)` and then instantiate it — here, or
    from any other client — with `connection.datacube_from_process(process_id, ...)`.
    That makes the methods below reusable, versionable building blocks rather than
    one-off scripts.
    """)
    return


@app.cell
def _(mo):
    connect_button = mo.ui.run_button(label="🔌 Connect & authenticate to CDSE")
    connect_button
    return (connect_button,)


@app.cell
def _(connect_button, mo, openeo):
    mo.stop(
        not connect_button.value,
        mo.md("*Click the button above to connect to `openeofed.dataspace.copernicus.eu`.*"),
    )

    connection = openeo.connect("openeofed.dataspace.copernicus.eu")
    connection.authenticate_oidc()

    mo.md(f"✅ **Connected and authenticated:** `{connection.root_url}`")
    return (connection,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3 · Workflow 1 — NDWI surface water (Sentinel-2)

    **Method.** The Normalised Difference Water Index highlights open water:

    $$NDWI = \frac{B03 - B08}{B03 + B08}$$

    The UDP (`ndwi_s2_clear_v2`):

    1. Loads Sentinel-2 L2A bands **B03** (green), **B08** (NIR) and the **SCL**
       scene-classification layer, filtering scenes by a `max_cloud_cover` parameter.
    2. Applies the 1e-4 reflectance scale factor and computes NDWI.
    3. Masks pixels classified as cloud shadow (SCL 3) or cloud (SCL 8, 9) to no-data.
    4. Returns a single band named `NDWI`.

    The process graph is validated as strict JSON (no NaN/Inf) before upload, saved
    locally for reproducibility, then registered on CDSE. One batch job is created
    per calendar year in the POI; with `ndwi_wait = True` the cell waits for each
    job, downloads the NetCDF and normalises the variable name to `ndwi`.
    """)
    return


@app.cell
def _(mo):
    run_ndwi = mo.ui.run_button(label="▶ Register NDWI UDP & run batch jobs")
    run_ndwi
    return (run_ndwi,)


@app.cell
def _(
    E,
    EO_DATA_DIR,
    N,
    Parameter,
    S,
    W,
    connection,
    endYear,
    glob,
    json,
    math,
    mo,
    os,
    poi,
    run_ndwi,
    site_name,
    startYear,
    xr,
):
    mo.stop(
        not run_ndwi.value,
        mo.md("*Press the button above to register the UDP and launch the jobs.*"),
    )

    # =========================================================================
    # Settings
    # =========================================================================

    NDWI_UDP_ID = "ndwi_s2_clear_v2"
    MAX_CLOUD_COVER = 50
    ndwi_wait = True

    ndwi_output_dir = os.path.join(
        EO_DATA_DIR,
        site_name,
        "ndwi_udp",
    )
    os.makedirs(ndwi_output_dir, exist_ok=True)


    # =========================================================================
    # Utility: identify non-finite numbers before attempting an API request
    # =========================================================================

    def find_nonfinite_values(value, location="root"):
        """
        Return the locations of float NaN, +inf, or -inf values in nested data.

        Requests uses strict JSON encoding with allow_nan=False, so any such
        value would cause InvalidJSONError before CDSE receives the request.
        """
        locations = []

        if isinstance(value, float) and not math.isfinite(value):
            locations.append(f"{location} = {value!r}")

        elif isinstance(value, dict):
            for key, item in value.items():
                locations.extend(
                    find_nonfinite_values(item, f"{location}.{key}")
                )

        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                locations.extend(
                    find_nonfinite_values(item, f"{location}[{index}]")
                )

        return locations


    # =========================================================================
    # 1. Define UDP parameters
    # =========================================================================

    ndwi_temporal_param = Parameter(
        name="temporal_extent",
        description=(
            "Two-element temporal interval: start date and end date "
            "for the Sentinel-2 L2A query."
        ),
        schema={
            "type": "array",
            "subtype": "temporal-interval",
        },
    )

    ndwi_spatial_param = Parameter(
        name="spatial_extent",
        description=(
            "Spatial bounding box in EPSG:4326, supplied as west, south, "
            "east, north, and crs."
        ),
        schema={
            "type": "object",
            "subtype": "geojson",
        },
    )

    ndwi_cloud_param = Parameter(
        name="max_cloud_cover",
        description=(
            "Maximum Sentinel-2 L2A scene-level cloud-cover percentage."
        ),
        schema={
            "type": "number",
            "minimum": 0,
            "maximum": 100,
        },
    )


    # =========================================================================
    # 2. Build UDP process graph
    # =========================================================================

    s2_cube = connection.load_collection(
        collection_id="SENTINEL2_L2A",
        spatial_extent=ndwi_spatial_param,
        temporal_extent=ndwi_temporal_param,
        bands=["B03", "B08", "SCL"],
        max_cloud_cover=ndwi_cloud_param,
    )

    # Individual band selection removes the bands dimension.
    # The cubes below have dimensions: t, x, y.
    b03 = s2_cube.band("B03") * 0.0001
    b08 = s2_cube.band("B08") * 0.0001
    scl = s2_cube.band("SCL")

    # True for SCL classes that should be converted to no-data:
    #   3 = cloud shadow
    #   8 = cloud, medium probability
    #   9 = cloud, high probability
    invalid_scl = (scl == 3) | (scl == 8) | (scl == 9)

    # NDWI = (Green - NIR) / (Green + NIR)
    ndwi = (b03 - b08) / (b03 + b08)

    # The default replacement is None (JSON null / openEO no-data).
    # Omitting `replacement` entirely removes any risk of a previous NaN
    # value entering the graph.
    ndwi_masked = ndwi.mask(mask=invalid_scl)

    # Re-add a singleton output band axis because `band()` removed the source
    # `bands` dimension. This gives the output dimensions t, bands, x, y.
    ndwi_udp_graph = ndwi_masked.add_dimension(
        name="bands",
        label="NDWI",
        type="bands",
    )


    # =========================================================================
    # 3. Export and validate graph before saving it to CDSE
    # =========================================================================

    ndwi_udp_metadata = {
        "id": NDWI_UDP_ID,
        "summary": "Sentinel-2 NDWI masked using SCL cloud/shadow classes",
        "description": (
            "Loads Sentinel-2 L2A B03, B08, and SCL. Computes NDWI as "
            "(B03 - B08) / (B03 + B08), after applying scale factor 0.0001 "
            "to reflectance bands. Sets pixels classified in SCL classes 3, "
            "8, or 9 to no-data. Returns one band named NDWI."
        ),
        "parameters": [
            ndwi_temporal_param.to_dict(),
            ndwi_spatial_param.to_dict(),
            ndwi_cloud_param.to_dict(),
        ],
        "process_graph": ndwi_udp_graph.flat_graph(),
    }

    _nonfinite_locations = find_nonfinite_values(ndwi_udp_metadata)

    if _nonfinite_locations:
        raise ValueError(
            "Non-JSON numeric value(s) found in UDP metadata/process graph:\n"
            + "\n".join(_nonfinite_locations)
        )

    # This must succeed before attempting the HTTP request. If it does not,
    # Python will identify the issue here rather than inside requests.
    json.dumps(ndwi_udp_metadata, allow_nan=False)

    print("UDP metadata and process graph are valid strict JSON.")
    print("No NaN, +inf, or -inf values found.")


    # Optional: write the inspected graph locally for reproducibility/debugging.
    ndwi_debug_json = os.path.join(
        ndwi_output_dir,
        f"{NDWI_UDP_ID}_process_graph.json",
    )

    with open(ndwi_debug_json, "w", encoding="utf-8") as _file:
        json.dump(ndwi_udp_metadata, _file, indent=2, allow_nan=False)

    print(f"JSON-safe UDP graph written to: {ndwi_debug_json}")


    # =========================================================================
    # 4. Save/update the backend-side UDP
    # =========================================================================

    connection.save_user_defined_process(
        user_defined_process_id=NDWI_UDP_ID,
        process_graph=ndwi_udp_graph,
        parameters=[
            ndwi_temporal_param,
            ndwi_spatial_param,
            ndwi_cloud_param,
        ],
        summary=ndwi_udp_metadata["summary"],
        description=ndwi_udp_metadata["description"],
    )

    print(f"UDP saved/updated successfully: {NDWI_UDP_ID}")


    # =========================================================================
    # 5. Optional utility: standardize downloaded NetCDF variable name
    # =========================================================================

    def ensure_ndwi_datavar(nc_file: str) -> None:
        """
        Standardize a downloaded NetCDF to a Dataset with data variable `ndwi`.

        Handles either an NDWI data variable directly or a generic raster
        data variable with an NDWI-labelled `bands`/`band` coordinate.
        """
        with xr.open_dataset(nc_file, engine="netcdf4") as ds:
            ds_local = ds.load()

        if "ndwi" in ds_local.data_vars:
            final_ds = ds_local

        elif "NDWI" in ds_local.data_vars:
            final_ds = ds_local.rename({"NDWI": "ndwi"})

        else:
            first_var = next(
                (
                    variable
                    for variable in ds_local.data_vars
                    if variable != "crs"
                ),
                None,
            )

            if first_var is None:
                raise ValueError(
                    f"No usable raster variable in NetCDF file: {nc_file}"
                )

            da = ds_local[first_var]

            band_dim = (
                "bands"
                if "bands" in da.dims
                else ("band" if "band" in da.dims else None)
            )

            if band_dim is not None:
                labels = [str(label) for label in da.coords[band_dim].values]

                if "NDWI" in labels:
                    da = da.sel({band_dim: "NDWI"})
                elif "ndwi" in labels:
                    da = da.sel({band_dim: "ndwi"})
                else:
                    raise ValueError(
                        f"No NDWI label found in {band_dim}: {labels}"
                    )

            final_ds = xr.Dataset({"ndwi": da})

        if "crs" in ds_local.variables and "crs" not in final_ds.variables:
            final_ds["crs"] = ds_local["crs"]

        final_ds.attrs.update(ds_local.attrs)

        temporary_file = nc_file + ".tmp"
        final_ds.to_netcdf(temporary_file, engine="netcdf4")
        os.replace(temporary_file, nc_file)


    # =========================================================================
    # 6. Instantiate the stored UDP once per year and execute batch jobs
    # =========================================================================

    def _submit_ndwi_jobs():
        submitted_jobs = []

        for year in range(startYear, endYear + 1):
            year_start = max(f"{year}-01-01", poi[0])
            year_end = min(f"{year}-12-31", poi[1])

            if year_start > year_end:
                continue

            year_dir = os.path.join(ndwi_output_dir, str(year))
            os.makedirs(year_dir, exist_ok=True)

            out_nc = os.path.join(
                year_dir,
                f"{site_name}_ndwi_udp_{year}.nc",
            )

            result_cube = connection.datacube_from_process(
                process_id=NDWI_UDP_ID,
                temporal_extent=[year_start, year_end],
                spatial_extent={
                    "west": W,
                    "south": S,
                    "east": E,
                    "north": N,
                    "crs": "EPSG:4326",
                },
                max_cloud_cover=MAX_CLOUD_COVER,
            )

            job = result_cube.create_job(
                title=f"S2_NDWI_UDP_{site_name}_{year}",
                description=(
                    f"Cloud/shadow-masked Sentinel-2 NDWI, {site_name}, {year}."
                ),
                out_format="NetCDF",
            )

            submitted_jobs.append(
                {
                    "year": year,
                    "year_dir": year_dir,
                    "out_nc": out_nc,
                    "job": job,
                }
            )

            print(f"Created job for {year}: job_id={job.job_id}")

            if ndwi_wait:
                print(f"Waiting for {year} to finish; results will be saved to: {year_dir}")
                job.start_and_wait()

                job.get_results().download_files(year_dir)

                nc_candidates = sorted(
                    glob(os.path.join(year_dir, "*.nc")),
                    key=os.path.getmtime,
                )

                if not nc_candidates:
                    raise FileNotFoundError(
                        f"No NetCDF result downloaded for {year}: {year_dir}"
                    )

                latest_nc = nc_candidates[-1]

                if os.path.abspath(latest_nc) != os.path.abspath(out_nc):
                    os.replace(latest_nc, out_nc)

                ensure_ndwi_datavar(out_nc)

                with xr.open_dataset(out_nc, engine="netcdf4") as check_ds:
                    print(
                        f"{year}: completed and normalized\n"
                        f"  file: {out_nc}\n"
                        f"  variables: {list(check_ds.data_vars)}\n"
                        f"  dimensions: {dict(check_ds.sizes)}"
                    )

            else:
                job.start_job()
                print(f"Started job for {year}: job_id={job.job_id}")


        print(f"\nCreated {len(submitted_jobs)} annual UDP batch job(s).")

        if not ndwi_wait:
            print(
                "Jobs are running asynchronously. Resume the submitted jobs to "
                "wait and download; rerunning this cell submits new jobs."
            )

        return submitted_jobs


    ndwi_jobs = _submit_ndwi_jobs()
    ndwi_out_nc = ndwi_jobs[0]["out_nc"] if ndwi_jobs else None

    mo.md(
        f"✅ **NDWI UDP `{NDWI_UDP_ID}` registered** — "
        f"{len(ndwi_jobs)} batch job(s) processed."
    )
    return (ndwi_out_nc,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Animated result — NDWI water mask

    Pixels with NDWI > 0 (open-water candidates) over an OpenTopoMap basemap,
    one frame per acquisition date.
    """)
    return


@app.cell
def _(Path, mo, ndwi_out_nc, render_water_gif, site_name):
    mo.stop(
        ndwi_out_nc is None or not Path(ndwi_out_nc).exists(),
        mo.md("*No NDWI result file yet — run the NDWI workflow above first.*"),
    )
    _gif = render_water_gif(
        ndwi_out_nc,
        "Surface water candidate (NDWI > 0)",
        f"{site_name} - NDWI water",
    )
    mo.image(str(_gif))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4 · Workflow 2 — SAR flood mask, fixed thresholds (Sentinel-1)

    **Method.** Smooth open water acts as a mirror for C-band radar, so flooded
    pixels show very low backscatter. The UDP (`flood_mask_s1_vh_v2`):

    1. Loads Sentinel-1 GRD **VV** and **VH** for the selected area and dates.
    2. Applies the `sigma0-ellipsoid` backscatter correction using the Copernicus
       30 m elevation model.
    3. Converts positive linear values to decibels.
    4. Classifies pixels as flood candidates (`1`) where **VV < −13.4 dB AND
       VH < −22.2 dB** (both thresholds are UDP parameters); other valid pixels
       become `0`; invalid or missing values stay no-data.

    This is a simple threshold indicator, not a validated flood extent: it includes
    permanent water and may need threshold tuning and extra masking per site. For
    context see the
    [referenced article](https://www.sciencedirect.com/science/article/pii/S0034425726000969?via%3Dihub).
    """)
    return


@app.cell
def _(mo):
    run_sar_fixed = mo.ui.run_button(label="▶ Register fixed-threshold UDP & submit jobs")
    run_sar_fixed
    return (run_sar_fixed,)


@app.cell
def _(
    E,
    EO_DATA_DIR,
    N,
    Parameter,
    S,
    W,
    connection,
    endYear,
    json,
    mo,
    os,
    poi,
    run_sar_fixed,
    site_name,
    startYear,
    xr,
):
    mo.stop(
        not run_sar_fixed.value,
        mo.md("*Press the button above to register the UDP and submit the jobs.*"),
    )

    SAR_FIXED_UDP_ID = "flood_mask_s1_vh_v2"
    VV_WATER_THRESH = -13.4
    VH_WATER_THRESH = -22.2
    sar_fixed_wait = False

    sar_fixed_output_dir = os.path.join(
        EO_DATA_DIR,
        site_name,
        "SAR_fixed_threshold_udp",
    )
    os.makedirs(sar_fixed_output_dir, exist_ok=True)

    s1_fixed_temporal_param = Parameter(
        name="temporal_extent",
        description="Start and end dates for the Sentinel-1 GRD query.",
        schema={"type": "array", "subtype": "temporal-interval"},
    )
    s1_fixed_spatial_param = Parameter(
        name="spatial_extent",
        description="Bounding box in EPSG:4326: west, south, east, north, crs.",
        schema={"type": "object", "subtype": "geojson"},
    )
    vv_threshold_param = Parameter(
        name="vv_threshold_db",
        description="Flood candidates have VV strictly below this threshold in dB.",
        schema={"type": "number"},
    )
    vh_threshold_param = Parameter(
        name="vh_threshold_db",
        description="Flood candidates have VH strictly below this threshold in dB.",
        schema={"type": "number"},
    )
    sar_fixed_params = [
        s1_fixed_temporal_param, s1_fixed_spatial_param,
        vv_threshold_param, vh_threshold_param,
    ]

    s1_fixed_cube = connection.load_collection(
        collection_id="SENTINEL1_GRD",
        spatial_extent=s1_fixed_spatial_param,
        temporal_extent=s1_fixed_temporal_param,
        bands=["VV", "VH"],
    )
    s1_fixed_scatter = s1_fixed_cube.sar_backscatter(
        coefficient="sigma0-ellipsoid",
        elevation_model="COPERNICUS_30",
    )

    vv_linear = s1_fixed_scatter.band("VV")
    vh_linear = s1_fixed_scatter.band("VH")
    # Non-positive values cannot be converted to dB; mask them to no-data.
    vv_valid = vv_linear.mask(vv_linear <= 0)
    vh_valid = vh_linear.mask(vh_linear <= 0)
    vv_db = 10 * (vv_valid.ln() / 2.302585092994046)
    vh_db = 10 * (vh_valid.ln() / 2.302585092994046)

    # Boolean comparison gives 1/0 flags; no-data propagates.
    flood_mask_fixed = (
        vv_db.apply(lambda x: x < vv_threshold_param)
        & vh_db.apply(lambda x: x < vh_threshold_param)
    )

    flood_fixed_udp_graph = flood_mask_fixed.add_dimension(
        name="bands",
        label="flood_mask",
        type="bands",
    )

    sar_fixed_metadata = {
        "id": SAR_FIXED_UDP_ID,
        "summary": "Sentinel-1 VV and VH threshold flood mask",
        "description": (
            "Loads Sentinel-1 GRD VV and VH, computes sigma0-ellipsoid backscatter "
            "(COPERNICUS_30), converts positive VV and VH to dB and returns one "
            "flood_mask band: 1 where VV < vv_threshold_db AND VH < vh_threshold_db, "
            "otherwise 0. Missing or non-positive input is no-data. "
            "Includes permanent water."
        ),
        "parameters": [p.to_dict() for p in sar_fixed_params],
        "process_graph": flood_fixed_udp_graph.flat_graph(),
    }

    json.dumps(sar_fixed_metadata, allow_nan=False)
    sar_fixed_debug_json = os.path.join(sar_fixed_output_dir, f"{SAR_FIXED_UDP_ID}_process_graph.json")
    with open(sar_fixed_debug_json, "w", encoding="utf-8") as _file:
        json.dump(sar_fixed_metadata, _file, indent=2, allow_nan=False)

    connection.save_user_defined_process(
        user_defined_process_id=SAR_FIXED_UDP_ID,
        process_graph=flood_fixed_udp_graph,
        parameters=sar_fixed_params,
        summary=sar_fixed_metadata["summary"],
        description=sar_fixed_metadata["description"],
    )
    print(f"UDP saved/updated: {SAR_FIXED_UDP_ID}")


    def ensure_flood_mask_datavar(nc_file):
        """Normalize the backend's single raster output to variable `flood_mask_fixed`."""
        with xr.open_dataset(nc_file, engine="netcdf4") as ds:
            local = ds.load()

        if "flood_mask" in local.data_vars:
            final = local
        else:
            raster_variables = [
                name for name, da in local.data_vars.items() if da.ndim >= 2
            ]
            if len(raster_variables) != 1:
                raise ValueError(
                    f"Expected one raster in {nc_file}; found {raster_variables}"
                )
            final = local.rename({raster_variables[0]: "flood_mask"})

        da = final["flood_mask"]
        for band_dim in ("bands", "band"):
            if band_dim in da.dims:
                if da.sizes[band_dim] != 1:
                    raise ValueError(f"Expected one output band in {nc_file}.")
                da = da.isel({band_dim: 0}, drop=True)

        da.attrs.update(
            long_name="Sentinel-1 VV and VH threshold flood mask",
            units="1",
            vv_threshold_db=VV_WATER_THRESH,
            vh_threshold_db=VH_WATER_THRESH,
            threshold_combination="AND",
            description="1 = flood candidate; 0 = non-flood; missing = no-data",
        )
        final["flood_mask"] = da
        temporary_file = nc_file + ".tmp"
        final.to_netcdf(temporary_file, engine="netcdf4")
        os.replace(temporary_file, nc_file)


    def _submit_sar_fixed_jobs():
        submitted_flood_jobs = []
        for year in range(startYear, endYear + 1):
            if year < 2017:
                continue

            year_start = max(f"{year}-01-01", poi[0])
            year_end = min(f"{year}-12-31", poi[1])
            if year_start > year_end:
                continue

            year_dir = os.path.join(sar_fixed_output_dir, str(year))
            os.makedirs(year_dir, exist_ok=True)
            out_nc = os.path.join(year_dir, f"{site_name}_SAR_fixedthreshold_udp_{year}.nc")

            result_cube = connection.datacube_from_process(
                process_id=SAR_FIXED_UDP_ID,
                temporal_extent=[year_start, year_end],
                spatial_extent={
                    "west": float(W), "south": float(S),
                    "east": float(E), "north": float(N),
                    "crs": "EPSG:4326",
                },
                vv_threshold_db=VV_WATER_THRESH,
                vh_threshold_db=VH_WATER_THRESH,
            )

            job = result_cube.create_job(
                title=f"S1_FloodMask_UDP_{site_name}_{year}",
                description=(
                    f"VV < {VV_WATER_THRESH} dB AND VH < {VH_WATER_THRESH} dB: "
                    f"{site_name}, {year}."
                ),
                out_format="NetCDF",
            )
            submitted_flood_jobs.append(
                {"year": year, "out_nc": out_nc, "job": job}
            )
            print(f"Created job for {year}: job_id={job.job_id}")

            if sar_fixed_wait:
                job.start_and_wait()
                job.get_results().download_file(out_nc)
                ensure_flood_mask_datavar(out_nc)
                print(f"{year}: saved flood-mask timeseries to {out_nc}")
            else:
                job.start_job()
                print(f"{year}: started job_id={job.job_id}")

        print(f"Submitted {len(submitted_flood_jobs)} annual flood-mask job(s).")

        return submitted_flood_jobs


    sar_fixed_jobs = _submit_sar_fixed_jobs()
    sar_fixed_out_nc = sar_fixed_jobs[0]["out_nc"] if sar_fixed_jobs else None

    mo.md(
        f"✅ **Fixed-threshold UDP `{SAR_FIXED_UDP_ID}` registered** — "
        f"{len(sar_fixed_jobs)} batch job(s) started."
    )
    return ensure_flood_mask_datavar, sar_fixed_jobs, sar_fixed_out_nc


@app.cell
def _(ensure_flood_mask_datavar, mo, sar_fixed_jobs, sar_fixed_out_nc):
    mo.stop(not sar_fixed_jobs, mo.md("*No submitted fixed-threshold jobs.*"))

    sar_fixed_ready = False
    _job = sar_fixed_jobs[0]["job"]
    try:
        _job.start_and_wait()
        _job.get_results().download_file(sar_fixed_out_nc)
        ensure_flood_mask_datavar(sar_fixed_out_nc)
        sar_fixed_ready = True
        print("Saved", sar_fixed_out_nc)
    except Exception as _e:
        print("Job failed:", _e)
        for _log in _job.logs(level="error"):
            print("---", _log.get("message", "")[:3000])

    mo.md(
        f"✅ **Results downloaded:** `{sar_fixed_out_nc}`"
        if sar_fixed_ready
        else "⚠️ **Job did not complete** — see the error logs in the console."
    )
    return (sar_fixed_ready,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Animated result — fixed-threshold flood mask
    """)
    return


@app.cell
def _(mo, render_water_gif, sar_fixed_out_nc, sar_fixed_ready, site_name):
    mo.stop(
        not sar_fixed_ready,
        mo.md("*Waiting for the fixed-threshold job results.*"),
    )
    _gif = render_water_gif(
        sar_fixed_out_nc,
        "Flood candidate (VV & VH below fixed thresholds)",
        f"{site_name} - S1 fixed threshold",
    )
    mo.image(str(_gif))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5 · Workflow 3 — SAR flood mask, per-pixel seasonal thresholds (Sentinel-1)

    **Method.** Instead of one global threshold, this UDP
    (`flood_mask_s1_seasonal_p05_v1`) derives a **local threshold per pixel,
    polarisation and date** from the site's own backscatter history:

    1. Loads a reference period covering the target dates **plus the three preceding
       years** (±3 calendar days around each target day-of-year; 29 February maps to
       28 February in non-leap years).
    2. Computes sigma0-ellipsoid backscatter in dB, as in Workflow 2.
    3. A Python **UDF** running on the backend (`apply_dimension` over `t`, so each
       pixel sees its full history) estimates the per-pixel **5th percentile** of the
       pooled baseline samples for VV and VH.
    4. Flags flood candidates (`1`) where **both VV and VH fall strictly below their
       seasonal percentiles**; preserves no-data where either input or baseline is
       missing.

    Low-backscatter *anomalies* like these are candidates, not confirmed flooding —
    but they adapt to local land cover and season. The history assembly needs extra
    memory, hence the explicit `job_options`.
    """)
    return


@app.cell
def _(mo):
    run_sar_seasonal = mo.ui.run_button(label="▶ Register seasonal-threshold UDP & submit jobs")
    run_sar_seasonal
    return (run_sar_seasonal,)


@app.cell
def _(
    E,
    EO_DATA_DIR,
    N,
    Parameter,
    S,
    UDF,
    W,
    calendar,
    connection,
    date,
    endYear,
    json,
    mo,
    os,
    poi,
    run_sar_seasonal,
    site_name,
    startYear,
    timedelta,
    xr,
):
    mo.stop(
        not run_sar_seasonal.value,
        mo.md("*Press the button above to register the UDP and submit the jobs.*"),
    )

    SAR_SEASONAL_UDP_ID = "flood_mask_s1_seasonal_p05_v1"
    sar_seasonal_wait = False
    # History assembly happens before the UDF and also needs Python memory.
    sar_seasonal_job_options = {
        "executor-memoryOverhead": "4G",
        "python-memory": "3G",
        "executor-cores": 1,
        "task-cpus": 1,
    }

    sar_seasonal_output_dir = os.path.join(
        EO_DATA_DIR,
        site_name,
        "SAR_local_threshold_udp",
    )
    os.makedirs(sar_seasonal_output_dir, exist_ok=True)

    # apply_dimension on t supplies the full history, even for spatially tiled UDFs.
    seasonal_threshold_udf = '''
    import calendar
    from datetime import date, timedelta
    import numpy as np
    from openeo.udf import XarrayDataCube


    def apply_datacube(cube: XarrayDataCube, context: dict) -> XarrayDataCube:
        array = cube.get_array()
        ordered = array.transpose("t", ...)
        values = np.asarray(ordered.values, dtype=np.float32)
        days = ordered.coords["t"].values.astype("datetime64[D]")
        start, end = [np.datetime64(value, "D") for value in context["target_extent"]]
        thresholds = np.full(values.shape, np.nan, dtype=np.float32)

        for index in np.flatnonzero((days >= start) & (days < end)):
            target = date.fromisoformat(str(days[index]))
            baseline = np.zeros(days.shape, dtype=bool)
            for offset in (1, 2, 3):
                year = target.year - offset
                # Match February 29 to February 28 in non-leap reference years.
                day = min(target.day, calendar.monthrange(year, target.month)[1])
                center = date(year, target.month, day)
                lower = np.datetime64(center - timedelta(days=3), "D")
                upper = np.datetime64(center + timedelta(days=3), "D")
                baseline |= (days >= lower) & (days <= upper)

            if not baseline.any():
                continue
            samples = values[baseline].reshape(int(baseline.sum()), -1)
            samples[~np.isfinite(samples)] = np.nan
            usable = np.isfinite(samples).any(axis=0)
            if usable.any():
                thresholds[index].reshape(-1)[usable] = np.nanquantile(
                    samples[:, usable], 0.05, axis=0, method="linear"
                )

        result = ordered.copy(data=thresholds).transpose(*array.dims)
        return XarrayDataCube(result)
    '''

    s1_seasonal_temporal_param = Parameter(
        name="temporal_extent",
        description="Target observation interval, inclusive start and exclusive end.",
        schema={"type": "array", "subtype": "temporal-interval"},
    )
    s1_reference_param = Parameter(
        name="reference_temporal_extent",
        description=(
            "Load interval covering the target interval and the preceding three "
            "calendar years, extended by three days before the earliest reference date."
        ),
        schema={"type": "array", "subtype": "temporal-interval"},
    )
    s1_seasonal_spatial_param = Parameter(
        name="spatial_extent",
        description="Bounding box in EPSG:4326: west, south, east, north, crs.",
        schema={"type": "object", "subtype": "geojson"},
    )
    sar_seasonal_params = [
        s1_seasonal_temporal_param, s1_reference_param, s1_seasonal_spatial_param,
    ]

    s1_seasonal_cube = connection.load_collection(
        collection_id="SENTINEL1_GRD",
        spatial_extent=s1_seasonal_spatial_param,
        temporal_extent=s1_reference_param,
        bands=["VV", "VH"],
    )
    s1_seasonal_scatter = s1_seasonal_cube.sar_backscatter(
        coefficient="sigma0-ellipsoid",
        elevation_model="COPERNICUS_30",
    )

    # Non-positive values cannot be converted to dB; mask them to no-data.
    s1_seasonal_valid = s1_seasonal_scatter.mask(s1_seasonal_scatter <= 0)
    s1_seasonal_db = 10 * (s1_seasonal_valid.ln() / 2.302585092994046)
    seasonal_thresholds = s1_seasonal_db.apply_dimension(
        dimension="t",
        process=UDF(
            code=seasonal_threshold_udf,
            runtime="Python",
            context={"from_parameter": "context"},
        ),
        context={"target_extent": s1_seasonal_temporal_param},
    ).filter_temporal(extent=s1_seasonal_temporal_param)
    target_db = s1_seasonal_db.filter_temporal(extent=s1_seasonal_temporal_param)

    # CDSE supports subtraction, but not lt, as a merge_cubes resolver.
    difference_db = target_db - seasonal_thresholds
    below_threshold = difference_db.apply(lambda value: value < 0)
    flood_mask_seasonal = below_threshold.band("VV") & below_threshold.band("VH")
    # Explicitly preserve no-data even if the other polarization is not flooded.
    missing = (
        target_db.apply("is_nodata") | seasonal_thresholds.apply("is_nodata")
    )
    flood_mask_seasonal = flood_mask_seasonal.mask(missing.band("VV") | missing.band("VH"))

    flood_seasonal_udp_graph = flood_mask_seasonal.add_dimension(
        name="bands",
        label="flood_mask",
        type="bands",
    )

    sar_seasonal_metadata = {
        "id": SAR_SEASONAL_UDP_ID,
        "summary": "Sentinel-1 seasonal fifth-percentile VV and VH flood mask",
        "description": (
            "Computes sigma0-ellipsoid backscatter (COPERNICUS_30) in dB. For each "
            "target date, pixel and polarization, pools valid observations within "
            "+/-3 calendar days of the matching date in each of the preceding three "
            "years and estimates the fifth percentile using linear interpolation. "
            "February 29 maps to February 28 in non-leap reference years. Returns "
            "flood_mask: 1 where VV AND VH are strictly below their respective "
            "percentiles, otherwise 0. Missing/non-positive observations or no valid "
            "baseline for either polarization give no-data. Any available valid "
            "baseline samples are used; a full three years of coverage is not required. "
            "This is a low-backscatter anomaly candidate, not confirmed flooding."
        ),
        "parameters": [p.to_dict() for p in sar_seasonal_params],
        "process_graph": flood_seasonal_udp_graph.flat_graph(),
    }

    json.dumps(sar_seasonal_metadata, allow_nan=False)
    sar_seasonal_debug_json = os.path.join(sar_seasonal_output_dir, f"{SAR_SEASONAL_UDP_ID}_process_graph.json")
    with open(sar_seasonal_debug_json, "w", encoding="utf-8") as _file:
        json.dump(sar_seasonal_metadata, _file, indent=2, allow_nan=False)

    connection.save_user_defined_process(
        user_defined_process_id=SAR_SEASONAL_UDP_ID,
        process_graph=flood_seasonal_udp_graph,
        parameters=sar_seasonal_params,
        summary=sar_seasonal_metadata["summary"],
        description=sar_seasonal_metadata["description"],
    )
    print(f"UDP saved/updated: {SAR_SEASONAL_UDP_ID}")


    def ensure_seasonal_flood_mask_datavar(nc_file, reference_extent):
        """Normalize the backend's single raster output to variable `flood_mask_seasonal`."""
        with xr.open_dataset(nc_file, engine="netcdf4") as ds:
            local = ds.load()

        if "flood_mask" in local.data_vars:
            final = local
        else:
            raster_variables = [
                name for name, da in local.data_vars.items() if da.ndim >= 2
            ]
            if len(raster_variables) != 1:
                raise ValueError(
                    f"Expected one raster in {nc_file}; found {raster_variables}"
                )
            final = local.rename({raster_variables[0]: "flood_mask"})

        da = final["flood_mask"]
        for band_dim in ("bands", "band"):
            if band_dim in da.dims:
                if da.sizes[band_dim] != 1:
                    raise ValueError(f"Expected one output band in {nc_file}.")
                da = da.isel({band_dim: 0}, drop=True)

        da.attrs.update(
            long_name="Sentinel-1 seasonal fifth-percentile VV and VH flood mask",
            units="1",
            threshold_percentile=5,
            reference_years=10,
            reference_half_window_days=3,
            reference_temporal_start=reference_extent[0],
            reference_temporal_end=reference_extent[1],
            threshold_combination="AND",
            threshold_method="Per-pixel and polarization; pooled samples; linear quantile",
            leap_day_policy="February 29 maps to February 28 in non-leap years",
            baseline_coverage="Use available valid samples; none gives no-data",
            description="1 = flood candidate; 0 = non-flood; missing = no-data",
        )
        final["flood_mask"] = da
        temporary_file = nc_file + ".tmp"
        final.to_netcdf(temporary_file, engine="netcdf4")
        os.replace(temporary_file, nc_file)


    def _submit_sar_seasonal_jobs():
        submitted_flood_jobs = []
        for year in range(startYear, endYear + 1):
            if year < 2017:
                continue

            year_start = max(f"{year}-01-01", poi[0])
            year_end = min(f"{year + 1}-01-01", poi[1])
            if year_start >= year_end:
                continue

            first_date = date.fromisoformat(year_start)
            reference_year = first_date.year - 3
            reference_day = min(
                first_date.day, calendar.monthrange(reference_year, first_date.month)[1]
            )
            reference_start = date(reference_year, first_date.month, reference_day) - timedelta(days=3)
            reference_extent = [reference_start.isoformat(), year_end]

            year_dir = os.path.join(sar_seasonal_output_dir, str(year))
            os.makedirs(year_dir, exist_ok=True)
            out_nc = os.path.join(year_dir, f"{site_name}_SAR_local_threshold_udp_{year}.nc")

            result_cube = connection.datacube_from_process(
                process_id=SAR_SEASONAL_UDP_ID,
                temporal_extent=[year_start, year_end],
                spatial_extent={
                    "west": float(W), "south": float(S),
                    "east": float(E), "north": float(N),
                    "crs": "EPSG:4326",
                },
                reference_temporal_extent=reference_extent,
            )

            job = result_cube.create_job(
                title=f"S1_SeasonalP05_FloodMask_UDP_{site_name}_{year}",
                description=(
                    f"VV AND VH below per-pixel seasonal fifth percentiles from the "
                    f"previous 3 years (+/-3 days): {site_name}, {year}."
                ),
                out_format="NetCDF",
                job_options=sar_seasonal_job_options,
            )
            submitted_flood_jobs.append(
                {"year": year, "out_nc": out_nc, "reference_extent": reference_extent, "job": job}
            )
            print(f"Created job for {year}: job_id={job.job_id}")

            if sar_seasonal_wait:
                job.start_and_wait()
                job.get_results().download_file(out_nc)
                ensure_seasonal_flood_mask_datavar(out_nc, reference_extent)
                print(f"{year}: saved flood-mask timeseries to {out_nc}")
            else:
                job.start_job()
                print(f"{year}: started job_id={job.job_id}")

        print(f"Submitted {len(submitted_flood_jobs)} annual flood-mask job(s).")

        return submitted_flood_jobs


    sar_seasonal_jobs = _submit_sar_seasonal_jobs()
    sar_seasonal_out_nc = sar_seasonal_jobs[0]["out_nc"] if sar_seasonal_jobs else None

    mo.md(
        f"✅ **Seasonal-threshold UDP `{SAR_SEASONAL_UDP_ID}` registered** — "
        f"{len(sar_seasonal_jobs)} batch job(s) started."
    )
    return (
        ensure_seasonal_flood_mask_datavar,
        sar_seasonal_jobs,
        sar_seasonal_out_nc,
    )


@app.cell
def _(
    ensure_seasonal_flood_mask_datavar,
    mo,
    sar_seasonal_jobs,
    sar_seasonal_out_nc,
):
    mo.stop(not sar_seasonal_jobs, mo.md("*No submitted seasonal-threshold jobs.*"))

    sar_seasonal_ready = False
    _job = sar_seasonal_jobs[0]["job"]
    try:
        _job.start_and_wait()
        _job.get_results().download_file(sar_seasonal_out_nc)
        ensure_seasonal_flood_mask_datavar(
            sar_seasonal_out_nc, sar_seasonal_jobs[0]["reference_extent"]
        )
        sar_seasonal_ready = True
        print("Saved", sar_seasonal_out_nc)
    except Exception as _e:
        print("Job failed:", _e)
        for _log in _job.logs(level="error"):
            print("---", _log.get("message", "")[:3000])

    mo.md(
        f"✅ **Results downloaded:** `{sar_seasonal_out_nc}`"
        if sar_seasonal_ready
        else "⚠️ **Job did not complete** — see the error logs in the console."
    )
    return (sar_seasonal_ready,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Animated result — seasonal-threshold flood mask
    """)
    return


@app.cell
def _(
    mo,
    render_water_gif,
    sar_seasonal_out_nc,
    sar_seasonal_ready,
    site_name,
):
    mo.stop(
        not sar_seasonal_ready,
        mo.md("*Waiting for the seasonal-threshold job results.*"),
    )
    _gif = render_water_gif(
        sar_seasonal_out_nc,
        "Flood candidate (VV & VH below seasonal 5th percentile)",
        f"{site_name} - S1 seasonal threshold",
    )
    mo.image(str(_gif))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6 · Workflow 4 — Soil-moisture seasonal anomaly (CLMS SSM 1 km)

    **Method.** Computes a per-pixel, per-date seasonal **z-score** of surface soil
    moisture from the CDSE CLMS SSM Europe 1 km daily collection (discovered at
    runtime by searching the collection list for "soil moisture"):

    $$anomaly = \frac{SSM - \mu_{seasonal}}{\sigma_{seasonal}}$$

    - For each target date, the baseline pools the three previous years within ±3
      calendar days (29 February → 28 February in non-leap years).
    - Raw packed values outside 0–200 (flags/no-data) are masked; a 0.5 scale factor
      converts to percent saturation.
    - Z-scores require ≥ 2 finite baseline samples and strictly positive baseline
      standard deviation.

    Positive anomalies (wetter than the seasonal norm) complement the radar flood
    masks at coarser resolution. Output: annual NetCDF under
    `eo_data/<site>/SSM_seasonal_anomaly_udp/<year>/`.
    """)
    return


@app.cell
def _(mo):
    run_ssm = mo.ui.run_button(label="▶ Register SSM anomaly UDP & submit job")
    run_ssm
    return (run_ssm,)


@app.cell
def _(
    EO_DATA_DIR,
    UDF,
    bbox_gdf,
    calendar,
    connection,
    date,
    mo,
    os,
    poi,
    run_ssm,
    site_name,
    timedelta,
    xr,
):
    mo.stop(
        not run_ssm.value,
        mo.md("*Press the button above to register the UDP and submit the job.*"),
    )

    search_word = "soil moisture"
    collection_listing = connection.list_collections()
    collection_items = list(collection_listing)

    matches = [
        item for item in collection_items
        if search_word.casefold() in str(item).casefold()
    ]
    if not matches:
        raise ValueError(f"No openEO collection matched search term: {search_word!r}")

    SSM_COLLECTION_ID = matches[0]["id"]
    print(f"Using SSM collection: {SSM_COLLECTION_ID}")
    SSM_UDP_ID = "ssm_seasonal_anomaly_zscore_v1"
    ssm_wait = False
    ssm_job_options = {
        "executor-memoryOverhead": "4G",
        "python-memory": "3G",
        "executor-cores": 1,
        "task-cpus": 1,
    }

    ssm_output_dir = os.path.join(
        EO_DATA_DIR,
        site_name,
        "SSM_seasonal_anomaly_udp",
    )
    os.makedirs(ssm_output_dir, exist_ok=True)

    seasonal_ssm_anomaly_udf = """
    import calendar
    from datetime import date, timedelta
    import numpy as np
    from openeo.udf import XarrayDataCube


    def apply_datacube(cube: XarrayDataCube, context: dict) -> XarrayDataCube:
        array = cube.get_array()
        ordered = array.transpose("t", ...)
        values = np.asarray(ordered.values, dtype=np.float32)
        days = ordered.coords["t"].values.astype("datetime64[D]")
        target_extent = context.get("target_extent") if isinstance(context, dict) else None
        if target_extent is None and isinstance(context, dict):
            nested = context.get("context")
            if isinstance(nested, dict):
                target_extent = nested.get("target_extent")

        if target_extent is None:
            start = days.min()
            end = days.max() + np.timedelta64(1, "D")
        else:
            start, end = [np.datetime64(value, "D") for value in target_extent]

        anomalies = np.full(values.shape, np.nan, dtype=np.float32)

        for index in np.flatnonzero((days >= start) & (days < end)):
            target = date.fromisoformat(str(days[index]))
            baseline = np.zeros(days.shape, dtype=bool)

            for offset in (1, 2, 3):
                year = target.year - offset
                day = min(target.day, calendar.monthrange(year, target.month)[1])
                center = date(year, target.month, day)
                lower = np.datetime64(center - timedelta(days=3), "D")
                upper = np.datetime64(center + timedelta(days=3), "D")
                baseline |= (days >= lower) & (days <= upper)

            if not baseline.any():
                continue

            samples = values[baseline].reshape(int(baseline.sum()), -1)
            valid = np.isfinite(samples)
            count = valid.sum(axis=0)

            mean = np.full(count.shape, np.nan, dtype=np.float32)
            has_mean = count > 0
            if has_mean.any():
                mean[has_mean] = (
                    np.where(valid[:, has_mean], samples[:, has_mean], 0.0).sum(axis=0)
                    / count[has_mean]
                )

            std = np.full(count.shape, np.nan, dtype=np.float32)
            has_std = count >= 2
            if has_std.any():
                centered = np.where(valid[:, has_std], samples[:, has_std] - mean[has_std], 0.0)
                variance = (centered**2).sum(axis=0) / count[has_std]
                std[has_std] = np.sqrt(variance)

            target_values = values[index].reshape(-1)
            out = np.full(count.shape, np.nan, dtype=np.float32)
            usable = (
                np.isfinite(target_values)
                & np.isfinite(mean)
                & np.isfinite(std)
                & (std > 0)
                & (count >= 2)
            )
            if usable.any():
                out[usable] = (target_values[usable] - mean[usable]) / std[usable]

            anomalies[index] = out.reshape(values.shape[1:])

        result = ordered.copy(data=anomalies).transpose(*array.dims)
        return XarrayDataCube(result)
    """


    def ensure_soil_moisture_anomaly_datavar(nc_file, reference_extent):
        with xr.open_dataset(nc_file, engine="netcdf4") as ds:
            local = ds.load()

        if "soil_moisture_anomaly" in local.data_vars:
            final = local
        else:
            raster_variables = [
                name for name, da in local.data_vars.items() if da.ndim >= 2 and name != "crs"
            ]
            if len(raster_variables) != 1:
                raise ValueError(
                    f"Expected one raster in {nc_file}; found {raster_variables}"
                )
            final = local.rename({raster_variables[0]: "soil_moisture_anomaly"})

        da = final["soil_moisture_anomaly"]
        for band_dim in ("bands", "band"):
            if band_dim in da.dims:
                if da.sizes[band_dim] != 1:
                    raise ValueError(f"Expected one output band in {nc_file}.")
                da = da.isel({band_dim: 0}, drop=True)

        da.attrs.update(
            long_name="Surface soil moisture seasonal anomaly z-score",
            units="1",
            anomaly_formula="(ssm - seasonal_mean) / seasonal_std",
            reference_years=10,
            reference_half_window_days=3,
            leap_day_policy="February 29 maps to February 28 in non-leap years",
            minimum_baseline_samples=2,
            baseline_coverage="Use available valid samples; full coverage not required",
            reference_temporal_start=reference_extent[0],
            reference_temporal_end=reference_extent[1],
        )
        final["soil_moisture_anomaly"] = da

        temporary_file = nc_file + ".tmp"
        final.to_netcdf(temporary_file, engine="netcdf4")
        os.replace(temporary_file, nc_file)


    def _submit_ssm_jobs():
        target_start, target_end = poi
        if target_start >= target_end:
            raise ValueError(f"Invalid POI interval {poi}. Expect start < end.")

        west, south, east, north = [float(value) for value in bbox_gdf.total_bounds]
        if not (-180 <= west < east <= 180 and -90 <= south < north <= 90):
            raise ValueError(
                f"Invalid bbox from bbox_gdf.total_bounds: {(west, south, east, north)}"
            )

        first_date = date.fromisoformat(target_start)
        reference_year = first_date.year - 3
        reference_day = min(
            first_date.day, calendar.monthrange(reference_year, first_date.month)[1]
        )
        reference_start = date(reference_year, first_date.month, reference_day) - timedelta(days=3)
        reference_extent = [reference_start.isoformat(), target_end]

        print(f"Using POI temporal extent: [{target_start}, {target_end})")
        print(
            "Using bbox spatial extent:",
            {"west": west, "south": south, "east": east, "north": north, "crs": "EPSG:4326"},
        )

        ssm_cube = connection.load_collection(
            collection_id=SSM_COLLECTION_ID,
            spatial_extent={
                "west": west,
                "south": south,
                "east": east,
                "north": north,
                "crs": "EPSG:4326",
            },
            temporal_extent=reference_extent,
            bands=["ssm"],
        )

        ssm_raw = ssm_cube.band("ssm")
        ssm_valid = ssm_raw.mask((ssm_raw < 0) | (ssm_raw > 200))
        ssm_pct = ssm_valid * 0.5

        anomaly = ssm_pct.apply_dimension(
            dimension="t",
            process=UDF(
                code=seasonal_ssm_anomaly_udf,
                runtime="Python",
                context={"target_extent": [target_start, target_end]},
            ),
            context={"target_extent": [target_start, target_end]},
        ).filter_temporal([target_start, target_end])

        anomaly = anomaly.add_dimension(
            name="bands",
            label="soil_moisture_anomaly",
            type="bands",
        )

        year_label = date.fromisoformat(target_start).year
        year_dir = os.path.join(ssm_output_dir, str(year_label))
        os.makedirs(year_dir, exist_ok=True)
        out_nc = os.path.join(
            year_dir,
            f"{site_name}_SSM_seasonal_anomaly_udp_{target_start}_{target_end}.nc",
        )

        job = anomaly.create_job(
            title=f"SSM_SeasonalAnomaly_UDP_{site_name}_{target_start}_{target_end}",
            description=(
                f"CGLS SSM seasonal z-score anomaly for POI [{target_start}, {target_end}) "
                f"using bbox from notebook AOI and 3-year (+/-3 day) baseline: {site_name}."
            ),
            out_format="NetCDF",
            job_options=ssm_job_options,
        )

        submitted_ssm_jobs = [
            {
                "period": [target_start, target_end],
                "bbox": {"west": west, "south": south, "east": east, "north": north, "crs": "EPSG:4326"},
                "job": job,
                "out_nc": out_nc,
                "reference_extent": reference_extent,
            }
        ]

        print(f"Created job for POI [{target_start}, {target_end}): job_id={job.job_id}")
        if ssm_wait:
            job.start_and_wait()
            job.get_results().download_file(out_nc)
            ensure_soil_moisture_anomaly_datavar(out_nc, reference_extent)
            print(f"Saved anomaly timeseries to {out_nc}")
        else:
            job.start_job()
            print(f"Started job_id={job.job_id}")

        return submitted_ssm_jobs


    ssm_jobs = _submit_ssm_jobs()
    ssm_out_nc = ssm_jobs[0]["out_nc"] if ssm_jobs else None

    mo.md(
        f"✅ **SSM anomaly UDP `{SSM_UDP_ID}` registered** — "
        f"{len(ssm_jobs)} batch job(s) started."
    )
    return ensure_soil_moisture_anomaly_datavar, ssm_jobs, ssm_out_nc


@app.cell
def _(ensure_soil_moisture_anomaly_datavar, mo, ssm_jobs, ssm_out_nc):
    mo.stop(not ssm_jobs, mo.md("*No submitted SSM anomaly jobs.*"))

    ssm_ready = False
    _job = ssm_jobs[0]["job"]
    try:
        _job.start_and_wait()
        _job.get_results().download_file(ssm_out_nc)
        ensure_soil_moisture_anomaly_datavar(ssm_out_nc, ssm_jobs[0]["reference_extent"])
        ssm_ready = True
        print("Saved", ssm_out_nc)
    except Exception as _e:
        print("Job failed:", _e)
        for _log in _job.logs(level="error"):
            print("---", _log.get("message", "")[:3000])

    mo.md(
        f"✅ **Results downloaded:** `{ssm_out_nc}`"
        if ssm_ready
        else "⚠️ **Job did not complete** — see the error logs in the console."
    )
    return (ssm_ready,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Animated result — positive soil-moisture anomaly
    """)
    return


@app.cell
def _(mo, render_anomaly_gif, site_name, ssm_out_nc, ssm_ready):
    mo.stop(
        not ssm_ready,
        mo.md("*Waiting for the SSM anomaly job results.*"),
    )
    _gif = render_anomaly_gif(
        ssm_out_nc,
        "Positive SSM seasonal anomaly (z-score > 0)",
        f"{site_name} - Positive SSM anomaly",
    )
    mo.image(str(_gif))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 7 · Wrap-up

    **What we built** — four server-side, parameterised UDPs, each reusable from any
    openEO client with a one-liner:

    ```python
    cube = connection.datacube_from_process(
        process_id="ndwi_s2_clear_v2",
        temporal_extent=["2024-11-20", "2024-11-30"],
        spatial_extent={"west": W, "south": S, "east": E, "north": N, "crs": "EPSG:4326"},
        max_cloud_cover=50,
    )
    ```

    **Outputs** land in `eo_data/<site>/<workflow>/<year>/` as NetCDF plus the GIF
    animations rendered here.

    **Job management tips**

    ```python
    connection.list_jobs()                      # inspect your batch jobs
    connection.job("<job_id>").stop()           # cancel a running job
    connection.job("<job_id>").logs(level="error")
    ```

    **Links** — [openEO Python client](https://open-eo.github.io/openeo-python-client/) ·
    [CDSE openEO docs](https://documentation.dataspace.copernicus.eu/APIs/openEO/openEO.html) ·
    [SpongeWorks](https://spongeworks.eu/)
    """)
    return


if __name__ == "__main__":
    app.run()
