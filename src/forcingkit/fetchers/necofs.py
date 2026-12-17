import warnings
import logging
import hashlib
import json
import os
import threading
from pathlib import Path
import pandas as pd
import numpy as np
import xarray as xr
from typing import Any, Optional, Sequence
from scipy.spatial import Delaunay
from forcingkit import settings
from forcingkit.fetchers.necofs_slabs import (
    CHUNK_RECORDS,
    SlabCache,
    upstream_attrs,
    utc_iso,
)


logger = logging.getLogger(__name__)


def get_metadata() -> dict:
    return {
        "id": "necofs",
        "name": "NECOFS FVCOM GOM7",
        "resolution_approx_m": 200.0,
        "type_desc": "Unstructured Triangular Mesh",
        "domain_bbox": [-77.0, 35.0, -65.0, 46.0],
    }


def supports_bbox(bbox: list[float]) -> bool:
    min_lon, min_lat, max_lon, max_lat = bbox
    # Rough check for GOM3 bounds (NECOFS FVCOM)
    if max_lat < 35.0 or min_lat > 46.0 or max_lon < -77.0 or min_lon > -65.0:
        return False
    return True


NECOFS_GOM7_URL = "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Forecasts/NECOFS_GOM7_FORECAST.nc"
# The rolling wave forecast, on the GOM7 mesh's nodes (lon, lat and nv only; no x/y or element centres). Its title and
# history name WAVEWATCH III ("ww3_gom6"); SMAST does not say in the file whether it is WW3 or FVCOM-SWAVE.
NECOFS_WAVE_URL = "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Forecasts/NECOFS_WAVE_FORECAST.nc"
WAVE_VARIABLES = ("hs", "wdir", "tpeak", "fp", "wlen")
# The file's own metadata, corrected where it is wrong (hs is labelled "meters s-1"). tpeak's long name in the file is
# "mean period T0m1", so it is a mean period despite its name, not the spectral peak period.
WAVE_ATTRS = {
    "hs": {"units": "m", "long_name": "significant wave height"},
    "wdir": {
        "units": "degree",
        "long_name": "wave mean direction (as in the file; convention not stated)",
    },
    "tpeak": {
        "units": "s",
        "long_name": "mean wave period T0m1 (the file's name for it is tpeak)",
    },
    "fp": {"units": "s-1", "long_name": "peak frequency"},
    "wlen": {"units": "m", "long_name": "mean wavelength"},
}
WAVE_READ_HOURS = 24  # hours per hyperslab read: keeps one read's memory to tens of MB for a box like the Sound

# SMAST's monthly hindcast (Seaplan_33_Hindcast_v1): hourly, each file holding its month from 00:00
# on the 1st to 00:00 on the 1st of the next month. 1978 to 2016 are GOM3 runs on the coarser GOM3
# mesh (gom3_YYYYMM.nc); from 2017 the files are on the GOM7 mesh (necofs_YYYY/NECOFS_YYYYMM.nc).
# Same variable names either way.
NECOFS_HINDCAST_BASE = "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Archive/Seaplan_33_Hindcast_v1"
NECOFS_HINDCAST_GOM3_LAST_YEAR = 2016
# SMAST's monthly GOM7 archive (NECOFS_GOM/YYYY/necofs_YYYYMM.nc), from 2025, where the hindcast
# above ends: the GOM7 system's own output concatenated by month, on the same mesh (node and element
# coordinates, nv, h and siglay identical) with the same variables and time units. Each file holds
# its month from 00:00 on the 1st to 23:00 on the last day, so unlike the hindcast it lacks the
# 00:00 record of the next month; that record is read from the next month's file.
NECOFS_GOM_ARCHIVE_BASE = "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Archive/NECOFS_GOM"
NECOFS_GOM_ARCHIVE_FIRST_YEAR = 2025
# SMAST's GOM7 daily history (necofs_history/NECOFS_GOM7_YYYY_MM_DD.nc), from 2025; see get_necofs_url.
NECOFS_HISTORY_BASE = "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Archive/necofs_history"
# Monthly files seen to exist; only hits are remembered, since a month may be published later.
_HINDCAST_PRESENT: set[str] = set()


def necofs_hindcast_url(t: pd.Timestamp) -> str:
    """URL of the monthly hindcast file for the month containing `t` (whether or not it exists)."""
    ym = t.strftime("%Y%m")
    if t.year <= NECOFS_HINDCAST_GOM3_LAST_YEAR:
        return f"{NECOFS_HINDCAST_BASE}/gom3_{ym}.nc"
    return f"{NECOFS_HINDCAST_BASE}/necofs_{t.year}/NECOFS_{ym}.nc"


def necofs_gom_archive_url(t: pd.Timestamp) -> str:
    """URL of the monthly GOM7 archive file for the month containing `t` (whether or not it
    exists)."""
    return f"{NECOFS_GOM_ARCHIVE_BASE}/{t.year}/necofs_{t.strftime('%Y%m')}.nc"


def necofs_monthly_urls(t: pd.Timestamp) -> list[str]:
    """Monthly files that may hold the month containing `t`, in order of preference: the
    hindcast, then (from 2025) the GOM7 monthly archive."""
    urls = [necofs_hindcast_url(t)]
    if t.year >= NECOFS_GOM_ARCHIVE_FIRST_YEAR:
        urls.append(necofs_gom_archive_url(t))
    return urls


def _monthly_exists(url: str) -> bool:
    if url in _HINDCAST_PRESENT or _dap_exists(url, timeout=30):
        _HINDCAST_PRESENT.add(url)
        return True
    return False


def necofs_product(url: str) -> str:
    """Which NECOFS product a file URL belongs to, for provenance."""
    if url == NECOFS_GOM7_URL:
        return "GOM7 rolling forecast"
    if "/necofs_history/" in url:
        return "GOM7 daily history"
    if url.startswith(NECOFS_HINDCAST_BASE):
        gom3 = url.rsplit("/", 1)[-1].startswith("gom3_")
        return f"{'GOM3' if gom3 else 'GOM7-mesh'} monthly hindcast (Seaplan_33_Hindcast_v1)"
    if url.startswith(NECOFS_GOM_ARCHIVE_BASE):
        return "GOM7 monthly archive (NECOFS_GOM)"
    return "NECOFS file"


NECOFS_ARCHIVE_ROOT = (
    "http://www.smast.umassd.edu:8080/thredds/dodsC/models/fvcom/NECOFS/Archive/"
)


def necofs_collection(url: str) -> Optional[str]:
    """SMAST's own name for the THREDDS collection holding `url`, as its catalog lists it:
    ``Seaplan_33_Hindcast_v1``, ``NECOFS_GOM`` or ``necofs_history`` under NECOFS/Archive, and
    ``NECOFS_GOM7_FORECAST`` for the rolling forecast; None for a local file."""
    if url == NECOFS_GOM7_URL:
        return "NECOFS_GOM7_FORECAST"
    if url.startswith(NECOFS_ARCHIVE_ROOT):
        return url[len(NECOFS_ARCHIVE_ROOT) :].split("/", 1)[0]
    return None


def necofs_product_id(url: str) -> str:
    """A short, stable identifier of the NECOFS product a file URL belongs to, for provenance
    attributes and labels: ``necofs_gom7_forecast``, ``necofs_history``,
    ``necofs_seaplan_hindcast``, ``necofs_gom7_archive`` or ``necofs_file``."""
    if url == NECOFS_GOM7_URL:
        return "necofs_gom7_forecast"
    if "/necofs_history/" in url:
        return "necofs_history"
    if url.startswith(NECOFS_HINDCAST_BASE):
        return "necofs_seaplan_hindcast"
    if url.startswith(NECOFS_GOM_ARCHIVE_BASE):
        return "necofs_gom7_archive"
    return "necofs_file"


def _dap_exists(url: str, timeout: float) -> bool:
    import requests

    try:
        resp = requests.get(
            url + ".dds", headers={"User-Agent": USER_AGENT}, timeout=timeout
        )
    except requests.RequestException:
        return False
    return resp.status_code == 200


def get_necofs_url(target_dt: pd.Timestamp) -> str:
    """
    The NECOFS file to read for the day `target_dt`: the GOM7 daily history file if SMAST has it,
    else the monthly hindcast file for that month, else (from 2025) the monthly GOM7 archive file,
    else the rolling GOM7 forecast.

    SMAST daily archives (e.g. 2026_03_03.nc) contain [Mar 2 01:00 to Mar 3 00:00]; the daily
    history starts in 2025. The monthly hindcast covers 1978 to the end of its latest published
    year (2024 as of 2026-10), and the monthly GOM7 archive 2025 (as of 2026-11). Callers check
    that the file holds the hours they need; `necofs_url_for_hour` also handles the hour a
    monthly GOM7 archive file lacks.
    """
    # NECOFS GOM7 daily history files contain data for the PREVIOUS day up to 00:00 of the CURRENT day.
    # Therefore to get data forward-looking from target_dt, we must ALWAYS fetch the file for the NEXT day.
    file_dt = target_dt.normalize() + pd.Timedelta(days=1)

    date_str = file_dt.strftime("%Y_%m_%d")
    history_url = f"{NECOFS_HISTORY_BASE}/NECOFS_GOM7_{date_str}.nc"

    if _dap_exists(history_url, timeout=5):
        logger.info(f"Using historic NECOFS GOM7 archive: {history_url}")
        return history_url

    # The day's hours run from target_dt 01:00 to the next midnight, which the month's hindcast
    # file holds too (it ends at 00:00 on the 1st of the next month).
    for monthly_url in necofs_monthly_urls(target_dt.normalize()):
        if _monthly_exists(monthly_url):
            logger.info(f"Using NECOFS monthly file: {monthly_url}")
            return monthly_url

    logger.info("Falling back to NECOFS GOM7 rolling forecast.")
    return NECOFS_GOM7_URL


def necofs_url_for_hour(
    t: pd.Timestamp, url_by_day: Optional[dict[pd.Timestamp, str]] = None
) -> str:
    """The NECOFS file to read for the hourly record at `t`: `get_necofs_url` for the day file
    that holds it, remembered in `url_by_day` (keyed by that file's date) when given.

    A monthly GOM7 archive file ends at 23:00 on the last day of its month, so the 00:00 record on
    the 1st of the next month comes from the next month's file when that exists.
    """
    day = necofs_archive_file_date(t)
    if url_by_day is not None and day in url_by_day:
        url = url_by_day[day]
    else:
        url = get_necofs_url(day - pd.Timedelta(days=1))
        if url_by_day is not None:
            url_by_day[day] = url
    if url.startswith(NECOFS_GOM_ARCHIVE_BASE) and t == t.normalize() and t.day == 1:
        next_month = necofs_gom_archive_url(t)
        if next_month != url and _monthly_exists(next_month):
            return next_month
    return url


# Parent-ocean delivery schema. Bump when the layout or meaning of the boundary store changes, so
# a cached store built under an older schema can never be served for a newer request.
OBC_SCHEMA = "z-v3"


def necofs_archive_file_date(t: pd.Timestamp) -> pd.Timestamp:
    """Date stamp of the GOM7 daily history file that holds the record at time `t`.

    File D holds (D-1 01:00, D 00:00], so the record at exactly midnight lives in the file stamped
    with that same day, and every other hour in the file stamped the following day.
    """
    return (t - pd.Timedelta(hours=1)).normalize() + pd.Timedelta(days=1)


def z_levels_for_depth(
    max_depth_m: float, spacing_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed z levels covering 0 to -max_depth_m: (centres, faces), both ordered bottom to top.

    The bottom face sits at or below -max_depth_m, so every wet donor column is spanned.
    """
    if spacing_m <= 0:
        raise ValueError(f"vertical spacing must be positive, got {spacing_m}")
    nz = max(1, int(np.ceil(max_depth_m / spacing_m)))
    faces = -spacing_m * np.arange(nz, -1, -1, dtype=np.float64)
    centres = 0.5 * (faces[:-1] + faces[1:])
    return centres, faces


ZBands = Optional[Sequence[Sequence[float]]]


def normalize_z_bands(bands: ZBands) -> Optional[tuple[tuple[float, float], ...]]:
    """`bands` checked and as float pairs, or None for no bands (uniform levels).

    Each band is (spacing_m, down_to_m), from the surface down: levels every spacing_m from the
    previous band's bottom (the surface for the first) to down_to_m, both positive meters.
    Spacings must be positive, each down_to_m deeper than the last, and each band's thickness a
    whole multiple of its spacing, so level faces fall on the band edges. ValueError otherwise.
    """
    if bands is None or len(bands) == 0:
        return None
    out = []
    top = 0.0
    for band in bands:
        if len(band) != 2:
            raise ValueError(f"a z band is (spacing_m, down_to_m), got {band!r}")
        dz, down_to = float(band[0]), float(band[1])
        if not dz > 0:
            raise ValueError(f"z band spacing must be positive, got {dz:g}")
        if not down_to > top:
            raise ValueError(
                f"z bands must deepen: {down_to:g} m is not below {top:g} m"
            )
        n = (down_to - top) / dz
        if abs(n - round(n)) > 1e-6:
            raise ValueError(
                f"z band {top:g} to {down_to:g} m is not a whole number of {dz:g} m levels"
            )
        out.append((dz, down_to))
        top = down_to
    return tuple(out)


def z_bands_key(bands: ZBands) -> str:
    """The canonical text of `bands` for cache keys: "" for none, else "_zb" and
    spacing x depth pairs, such as "_zb1x10_2x60"."""
    norm = normalize_z_bands(bands)
    if norm is None:
        return ""
    return "_zb" + "_".join(f"{dz:g}x{down_to:g}" for dz, down_to in norm)


def _z_bands_attr(bands: ZBands) -> dict[str, str]:
    """The store attribute recording `bands`: {"z_bands": JSON pairs}, or {} for none."""
    norm = normalize_z_bands(bands)
    return {} if norm is None else {"z_bands": json.dumps([list(b) for b in norm])}


def z_levels_for_bands(
    max_depth_m: float, bands: ZBands, spacing_m: float
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed z levels covering 0 to -max_depth_m, with spacing set by depth band: (centres,
    faces), both ordered bottom to top, as `z_levels_for_depth` gives them.

    `bands` (see `normalize_z_bands`) set the spacing from the surface down; below the last band
    the levels continue every `spacing_m`. Bands below the sea floor add no levels. No bands
    gives `z_levels_for_depth(max_depth_m, spacing_m)`.

    Uniform levels lose near-surface shear: on 2026-12-04, NECOFS sampled at 10 m levels differed
    from its own sigma profiles by a median 6.0 cm/s (p95 20 cm/s) in the top 25 m, where its
    layers are 1 to 2 m thick; 1 m levels to 10 m and 2 m to 60 m brought that under 1 cm/s.
    """
    norm = normalize_z_bands(bands)
    if norm is None:
        return z_levels_for_depth(max_depth_m, spacing_m)
    if spacing_m <= 0:
        raise ValueError(f"vertical spacing must be positive, got {spacing_m}")
    depths = [0.0]
    top = 0.0
    for dz, down_to in norm:
        for k in range(1, int(round((down_to - top) / dz)) + 1):
            if depths[-1] >= max_depth_m:
                break
            depths.append(top + k * dz)
        top = down_to
    base, k = depths[-1], 0
    while depths[-1] < max_depth_m:
        k += 1
        depths.append(base + k * spacing_m)
    faces = -np.array(depths[::-1], dtype=np.float64)
    faces[-1] = 0.0  # not -0.0
    centres = 0.5 * (faces[:-1] + faces[1:])
    return centres, faces


def sigma_to_z(
    values: np.ndarray,
    z_layers: np.ndarray,
    z_bottom: np.ndarray,
    z_targets: np.ndarray,
) -> np.ndarray:
    """Interpolate sigma-layer columns onto fixed z levels.

    values, z_layers: (nsig, ny, nx), layer index 0 at the surface (FVCOM convention), z negative.
    z_bottom: (ny, nx), the sea floor (-h); NaN marks land.
    z_targets: (nz,) target level centres, any order.

    Returns (nz, ny, nx). Between the surface and the shallowest layer centre the shallowest value
    is used, and between the deepest layer centre and the sea floor the deepest value; levels below
    the sea floor, and land columns, are NaN.
    """
    nsig = values.shape[0]
    out = np.full((len(z_targets),) + values.shape[1:], np.nan, dtype=np.float64)
    land = ~np.isfinite(z_bottom)
    for n, zt in enumerate(z_targets):
        # Number of layer centres at or above this level; layers are ordered surface first.
        above = np.sum(z_layers >= zt, axis=0)
        upper = np.clip(above - 1, 0, nsig - 1)
        lower = np.clip(above, 0, nsig - 1)
        zu = np.take_along_axis(z_layers, upper[None], axis=0)[0]
        zl = np.take_along_axis(z_layers, lower[None], axis=0)[0]
        vu = np.take_along_axis(values, upper[None], axis=0)[0]
        vl = np.take_along_axis(values, lower[None], axis=0)[0]
        span = zu - zl
        w = np.where(span > 0, (zu - zt) / np.where(span > 0, span, 1.0), 0.0)
        w = np.clip(w, 0.0, 1.0)
        level = (1.0 - w) * vu + w * vl
        level[zt < z_bottom] = np.nan
        level[land] = np.nan
        out[n] = level
    return out


class Barycentric:
    """Linear interpolation from scattered points onto fixed targets, with the simplex search and
    barycentric weights computed once.

    Equivalent to `LinearNDInterpolator(tri, values)(targets)`, which repeats the search for every
    call: per parent hour that is one search per layer per variable (181 for 45 layers of four
    fields plus sea surface height), each over every
    target point. Values may carry leading dimensions: (..., npoints) -> (..., *shape). Targets
    outside the triangulation are NaN.
    """

    def __init__(self, tri: Delaunay, targets: np.ndarray, shape: tuple[int, ...]):
        simplex = tri.find_simplex(targets)
        self.inside = simplex >= 0
        s = np.where(self.inside, simplex, 0)
        transform = tri.transform[s]
        b = np.einsum("ijk,ik->ij", transform[:, :2], targets - transform[:, 2])
        self.weights = np.column_stack([b, 1.0 - b.sum(axis=1)])
        self.vertices = tri.simplices[s]
        self.shape = shape

    def restrict(self, inside: np.ndarray) -> "Barycentric":
        """Also treat targets outside `inside` (flat, one per target) as outside."""
        self.inside = self.inside & inside
        return self

    def columns(self) -> np.ndarray:
        """The sorted point indices the inside targets take values from."""
        return np.unique(self.vertices[self.inside])

    def localize(self, columns: np.ndarray) -> "Barycentric":
        """Index the vertices into `columns` (sorted, holding every vertex of an inside target,
        as `columns()` gives them), so values can then be given at those points alone:
        (..., columns.size) in place of (..., npoints). Same results either way."""
        pos = np.searchsorted(columns, self.vertices)
        self.vertices = np.where(self.inside[:, None], pos, 0)
        return self

    def __call__(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        out = np.einsum("...pk,pk->...p", values[..., self.vertices], self.weights)
        out[..., ~self.inside] = np.nan
        return out.reshape(values.shape[:-1] + self.shape)


class MeshBarycentric(Barycentric):
    """Linear interpolation on the triangles of an unstructured mesh, as FVCOM itself interpolates
    node values within an element.

    A Delaunay triangulation of the mesh nodes also covers land between them (a peninsula, an
    island, the coast between two estuaries) and fills it with values blended across it. Here a
    target takes values only from the mesh element that contains it, and a target inside no
    element (land, or outside the mesh) is NaN. `triangles` are zero-based node indices, one row
    per element.
    """

    def __init__(
        self,
        lon: np.ndarray,
        lat: np.ndarray,
        triangles: np.ndarray,
        targets: np.ndarray,
        shape: tuple[int, ...],
    ):
        from matplotlib.tri import Triangulation

        mesh = Triangulation(lon, lat, triangles)
        element = np.asarray(mesh.get_trifinder()(targets[:, 0], targets[:, 1]))
        self.inside = element >= 0
        self.vertices = triangles[np.where(self.inside, element, 0)]
        x, y = lon[self.vertices], lat[self.vertices]
        # Barycentric coordinates of each target in its element.
        det = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (
            y[:, 0] - y[:, 2]
        )
        det = np.where(self.inside, det, 1.0)
        dx, dy = targets[:, 0] - x[:, 2], targets[:, 1] - y[:, 2]
        b0 = ((y[:, 1] - y[:, 2]) * dx + (x[:, 2] - x[:, 1]) * dy) / det
        b1 = ((y[:, 2] - y[:, 0]) * dx + (x[:, 0] - x[:, 2]) * dy) / det
        self.weights = np.column_stack([b0, b1, 1.0 - b0 - b1])
        self.shape = shape


PARENT_RECORD_DIMS = {
    "u": ("z", "lat", "lon"),
    "v": ("z", "lat", "lon"),
    "w": ("z", "lat", "lon"),
    "temp": ("z", "lat", "lon"),
    "salt": ("z", "lat", "lon"),
    "zeta": ("lat", "lon"),
}

PARENT_UNITS = {
    "u": ("m s-1", "eastward_sea_water_velocity"),
    "v": ("m s-1", "northward_sea_water_velocity"),
    "w": ("m s-1", "upward_sea_water_velocity"),
    "temp": ("degree_Celsius", "sea_water_temperature"),
    "salt": ("1e-3", "sea_water_practical_salinity"),
    "zeta": ("m", "sea_surface_height_above_geoid"),
    "h": ("m", "sea_floor_depth_below_geoid"),
}

# w is the model's own (FVCOM ``ww``), recorded in the store as ``w_source``.
W_SOURCE = "model"


def _parent_static(lon_axis, lat_axis, z_centres, z_faces, h_grid, attrs) -> xr.Dataset:
    mask = np.isfinite(h_grid).astype(np.int8)
    ds = xr.Dataset(
        data_vars={
            "h": (("lat", "lon"), h_grid.astype(np.float32)),
            "mask": (("lat", "lon"), mask),
            "z_face": (("z_face",), z_faces),
        },
        coords={"z": z_centres, "lat": lat_axis, "lon": lon_axis},
        attrs=attrs,
    )
    ds["h"].attrs.update(units="m", standard_name="sea_floor_depth_below_geoid")
    ds["mask"].attrs.update(
        long_name="1 where NECOFS has ocean, 0 on land or outside the mesh"
    )
    ds["z"].attrs.update(
        units="m", positive="up", axis="Z", long_name="level centre depth"
    )
    ds["z_face"].attrs.update(
        units="m", positive="up", long_name="level faces, bottom to top"
    )
    ds["lat"].attrs.update(units="degrees_north", standard_name="latitude", axis="Y")
    ds["lon"].attrs.update(units="degrees_east", standard_name="longitude", axis="X")
    return ds


PARENT_SPACING_DEG = 0.002


def parent_axes(bbox, pad_cells: int) -> tuple[np.ndarray, np.ndarray]:
    """(lon, lat) of the parent grid for `bbox` plus `pad_cells` cells on every side: every
    PARENT_SPACING_DEG from the box's corner minus the pad. Boxes whose corners differ by whole
    cells share grid points, which lets a store be built from others (`store_reuse`)."""
    d = PARENT_SPACING_DEG
    pad = pad_cells * d
    lon_axis = np.arange(bbox[0] - pad, bbox[2] + pad + d / 2, d)
    lat_axis = np.arange(bbox[1] - pad, bbox[3] + pad + d / 2, d)
    return lon_axis, lat_axis


def iter_parent(
    start_date: str,
    duration_hours: int,
    bbox: list[float],
    pad_cells: int = 3,
    vertical_spacing_m: float = 2.0,
    z_bands: ZBands = None,
    upstream: Optional[list[dict[str, Any]]] = None,
):
    """NECOFS GOM7 as a parent ocean, one hourly record at a time.

    Yields `("static", Dataset)` once (lon, lat, z, z_face, h, mask and the store attributes),
    then `("record", time, {u, v, w, temp, salt, zeta})` for each of `duration_hours` hours
    starting at `start_date`, in order. u, v, w, temp and salt are (z, lat, lon) and zeta (lat, lon) on a
    regular 0.002 degree grid covering `bbox` plus `pad_cells` donor cells on every side, so the
    parent brackets the child. The vertical axis is true depth: each FVCOM sigma layer is placed at
    z = siglay * (h + zeta) + zeta for its column and interpolated onto fixed levels every
    `vertical_spacing_m` metres, ordered bottom to top; `z_bands` (`z_levels_for_bands`) sets
    finer spacing near the surface, with `vertical_spacing_m` below the last band. Land, points
    outside the mesh and levels below the sea floor are NaN. Land is what lies inside no element of the NECOFS mesh: node
    fields are interpolated within the containing element, and element fields (u, v, w) are NaN
    wherever the node mesh is. w is FVCOM's ``ww``, the upward velocity in z (not the sigma
    velocity omega); a file without ``ww`` gives NaN w.

    `upstream`, when given, receives one entry per file read (`_upstream_entry`: the file, the
    vintage of the upstream archive read and the records taken), before that file's records are
    yielded; the service writes it to the store's ``upstream`` attribute.

    Raises rather than returning a short record: an unreachable archive file, a missing hour or a
    failed interpolation ends the delivery with an error.
    """
    import concurrent.futures

    min_lon, min_lat, max_lon, max_lat = bbox
    if max_lat < 35.0 or min_lat > 46.0 or max_lon < -77.0 or min_lon > -65.0:
        raise ValueError(f"Bounding box {bbox} outside NECOFS domain.")

    target_dt = pd.to_datetime(start_date)
    if target_dt.tzinfo is not None:
        target_dt = target_dt.tz_convert("UTC").tz_localize(None)

    lon_axis, lat_axis = parent_axes(bbox, pad_cells)
    lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)
    target_pts = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
    shape = lon_grid.shape

    at_node = at_elem = None
    first_mesh: Optional[tuple[int, int]] = None
    h_grid = siglay_grid = None
    z_centres = None
    # The mesh columns the interpolation reads: only these are read from the server.
    nodes = elems = np.empty(0, dtype=np.int64)
    max_workers = settings.max_workers()

    current_dt = target_dt
    end_dt = target_dt + pd.Timedelta(hours=duration_hours - 1)
    while current_dt <= end_dt:
        dap_url = necofs_url_for_hour(current_dt)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ds_raw = _open_dap(dap_url)
        drop_vars = [v for v in ["Itime", "Itime2"] if v in ds_raw.variables]
        ds = xr.decode_cf(ds_raw.drop_vars(drop_vars))
        ds_times = pd.DatetimeIndex(ds.time.values)
        if ds_times.tz is not None:
            ds_times = ds_times.tz_convert("UTC").tz_localize(None)

        mesh_sizes = (int(ds.sizes["node"]), int(ds.sizes["nele"]))
        cache = _slab_cache(dap_url, ds, ds_times)
        if at_node is None:
            first_mesh = mesh_sizes
            logger.info(
                "Building NECOFS parent interpolation weights and vertical grid..."
            )
            node_lon = np.asarray(ds["lon"].values, dtype=np.float64)
            node_lat = np.asarray(ds["lat"].values, dtype=np.float64)
            triangles = np.asarray(ds["nv"].values).T.astype(np.int64) - 1
            at_node = MeshBarycentric(node_lon, node_lat, triangles, target_pts, shape)
            at_elem = Barycentric(
                Delaunay(np.column_stack((ds["lonc"].values, ds["latc"].values))),
                target_pts,
                shape,
            ).restrict(at_node.inside)
            if not at_node.inside.any():
                raise ValueError(f"No NECOFS ocean inside {bbox}")
            # The box's own node and element columns. GOM7's numbering scatters a shelf box's
            # columns over a span of 10^4 indices, so they are read as short runs (_read_columns);
            # on 2026-12-07 a 0.6 x 0.35 degree box read 561 node and 1,115 element columns
            # (0.8 MB per hour) where the whole domain is 275 MB per hour.
            nodes = at_node.columns()
            elems = at_elem.columns()
            # No target inside the element triangulation: u, v and w are NaN, and one column is
            # read so the arrays are not empty.
            if elems.size == 0:
                elems = np.zeros(1, dtype=np.int64)
            at_node.localize(nodes)
            at_elem.localize(elems)
            h_grid = at_node(_file_columns(ds["h"], "node", nodes, None, None, cache))
            siglay_grid = at_node(
                _file_columns(ds["siglay"], "node", nodes, None, None, cache)
            )  # surface first
            if not np.any(np.isfinite(h_grid)):
                raise ValueError(f"No NECOFS ocean inside {bbox}")
            z_centres, z_faces = z_levels_for_bands(
                float(np.nanmax(h_grid)), z_bands, vertical_spacing_m
            )
            yield (
                "static",
                _parent_static(
                    lon_axis,
                    lat_axis,
                    z_centres,
                    z_faces,
                    h_grid,
                    {
                        "type": "NECOFS/FVCOM GOM7 parent ocean",
                        "source": "UMass Dartmouth SMAST",
                        # The first file read; a window may continue into a later product.
                        "necofs_product": necofs_product(dap_url),
                        "necofs_url": dap_url,
                        "schema": OBC_SCHEMA,
                        "w_source": W_SOURCE,
                        "pad_cells": pad_cells,
                        "vertical_spacing_m": vertical_spacing_m,
                        **_z_bands_attr(z_bands),
                        "requested_bbox": list(bbox),
                    },
                ),
            )
        elif first_mesh is not None and mesh_sizes != first_mesh:
            # The interpolation weights belong to the first file's mesh (GOM3 hindcast to 2016,
            # GOM7 mesh after); a window across the change has to be requested in two parts.
            raise RuntimeError(
                f"{dap_url} is on a different NECOFS mesh ({mesh_sizes[0]} nodes) from the "
                f"start of the window ({first_mesh[0]} nodes); split the request at {current_dt}"
            )

        wanted = pd.date_range(current_dt, min(end_dt, ds_times[-1]), freq="1h")
        idx = ds_times.get_indexer(wanted)
        if len(wanted) == 0 or (idx < 0).any():
            raise RuntimeError(
                f"{dap_url} lacks hourly records from {current_dt} "
                f"(holds {ds_times[0]} to {ds_times[-1]})"
            )
        logger.info(
            f"Extracting {len(wanted)} hours from {dap_url} "
            f"({nodes.size} node and {elems.size} element columns"
            f"{'' if cache is None else ', upstream archive ' + str(cache.root)})..."
        )
        started = utc_iso()
        entry = _upstream_entry(
            dap_url, ds, ds_times, cache, wanted[0], wanted[-1], started
        )
        if upstream is not None:
            upstream.append(entry)
        has_w = "ww" in ds.variables

        # The records are read in blocks of up to CHUNK_RECORDS aligned with the file (the upstream
        # archive's entries): one hyperslab per column run and variable for the block's records
        # in the window, not one per hour.
        block_of = idx // CHUNK_RECORDS
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            for blk in np.unique(block_of):
                pos = np.flatnonzero(block_of == blk)
                t_lo, t_hi = int(idx[pos[0]]), int(idx[pos[-1]]) + 1

                def read(name, dim, cols, t_lo=t_lo, t_hi=t_hi):
                    return _file_columns(ds[name], dim, cols, t_lo, t_hi, cache)

                block = {
                    "u": read("u", "nele", elems),
                    "v": read("v", "nele", elems),
                    "w": read("ww", "nele", elems) if has_w else None,
                    "temp": read("temp", "node", nodes),
                    "salt": read("salinity", "node", nodes),
                    "zeta": read("zeta", "node", nodes),
                }
                # The block's records are read: the entry's retrieval range now covers them.
                entry["retrieved_utc"] = _retrieved_utc(cache, started)

                def process(row, block=block):
                    zeta_t = at_node(block["zeta"][row])
                    z_bottom = np.where(np.isfinite(zeta_t), -h_grid, np.nan)
                    z_layers = siglay_grid * (h_grid + zeta_t)[None] + zeta_t[None]
                    u = at_elem(block["u"][row])
                    w = block["w"]
                    fields = {
                        "u": u,
                        "v": at_elem(block["v"][row]),
                        "w": np.full_like(u, np.nan) if w is None else at_elem(w[row]),
                        "temp": at_node(block["temp"][row]),
                        "salt": at_node(block["salt"][row]),
                    }
                    out = {
                        k: sigma_to_z(v, z_layers, z_bottom, z_centres).astype(
                            np.float32
                        )
                        for k, v in fields.items()
                    }
                    out["zeta"] = zeta_t.astype(np.float32)
                    return out

                rows = idx[pos] - t_lo
                # In batches of max_workers, so at most that many records are held at once.
                for b in range(0, len(rows), max_workers):
                    batch = rows[b : b + max_workers]
                    for t, out in zip(
                        wanted[pos[b : b + len(batch)]], executor.map(process, batch)
                    ):
                        yield ("record", t, out)

        current_dt = wanted[-1] + pd.Timedelta(hours=1)


def fetch_necofs_boundary_conditions(
    start_date: str,
    duration_hours: int,
    bbox: list[float],
    pad_cells: int = 3,
    vertical_spacing_m: float = 2.0,
    z_bands: ZBands = None,
) -> Optional[xr.Dataset]:
    """`iter_parent` assembled into one in-memory Dataset, for callers that want it whole, with
    the files and vintages read in its ``upstream`` attribute (JSON). The service streams the
    records to disk instead (`dispatcher.dispatch_obc_request`)."""
    static = None
    times: list = []
    upstream: list[dict[str, Any]] = []
    collected: dict[str, list[np.ndarray]] = {k: [] for k in PARENT_RECORD_DIMS}
    for item in iter_parent(
        start_date,
        duration_hours,
        bbox,
        pad_cells,
        vertical_spacing_m,
        z_bands,
        upstream=upstream,
    ):
        if item[0] == "static":
            static = item[1]
            continue
        _, t, rec = item
        times.append(t)
        for k in collected:
            collected[k].append(rec[k])
    if static is None:
        return None
    ds_out = static.assign(
        {
            k: (("time",) + dims, np.stack(collected[k]))
            for k, dims in PARENT_RECORD_DIMS.items()
        }
    ).assign_coords(time=times)
    for name, (unit, standard_name) in PARENT_UNITS.items():
        ds_out[name].attrs.update(units=unit, standard_name=standard_name)
    ds_out.attrs.update(upstream_attrs(upstream))
    return ds_out


def _index_runs(idx: np.ndarray, max_gap: int = 2048) -> list[tuple[int, int]]:
    """Contiguous runs [start, stop] covering sorted `idx`, merging gaps up to `max_gap`.

    An OPeNDAP subset reads one hyperslab per run: a few slabs (a little extra data) are far faster than one
    request per element, and far smaller than the whole mesh.
    """
    runs: list[tuple[int, int]] = []
    for i in np.asarray(idx, dtype=np.int64):
        if runs and i - runs[-1][1] <= max_gap:
            runs[-1] = (runs[-1][0], int(i))
        else:
            runs.append((int(i), int(i)))
    return runs


def read_surface(
    bbox: list[float],
    start_time: str | pd.Timestamp,
    hours: int,
    dap_url: str | None = None,
) -> xr.Dataset:
    """Surface currents on the FVCOM mesh itself (no regridding, no vertical conversion), for the elements whose
    centres lie in `bbox` = [min_lon, min_lat, max_lon, max_lat], hourly from `start_time` for `hours`.

    Returns dims (time, element, node, vertex): `u`, `v` (time, element; m/s, top sigma layer), `lonc`, `latc`
    (element centres), `triangles` (element, vertex; indices into the returned nodes), `node_lon`, `node_lat`. For
    a map or a quick look at the flow; boundary forcing should use `iter_parent`. Reads the rolling GOM7 forecast
    unless `dap_url` names another file (for example an archive day from `get_necofs_url`).
    """
    url = dap_url or NECOFS_GOM7_URL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_raw = _open_dap(url)
    drop_vars = [v for v in ["Itime", "Itime2"] if v in ds_raw.variables]
    ds = xr.decode_cf(ds_raw.drop_vars(drop_vars))
    times = pd.DatetimeIndex(ds.time.values)
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)

    mesh = _whole_mesh(ds, url)
    min_lon, min_lat, max_lon, max_lat = bbox
    lonc = np.asarray(mesh["lonc"], dtype=np.float64)
    latc = np.asarray(mesh["latc"], dtype=np.float64)
    elems = np.flatnonzero(
        (lonc >= min_lon) & (lonc <= max_lon) & (latc >= min_lat) & (latc <= max_lat)
    )
    if elems.size == 0:
        raise ValueError(f"No NECOFS elements inside {bbox}")
    nv = (
        np.asarray(mesh["nv"]).T.astype(np.int64) - 1
    )  # (element, 3), zero-based node indices
    tri_global = nv[elems]
    nodes, tri_local = np.unique(tri_global, return_inverse=True)
    tri_local = tri_local.reshape(tri_global.shape).astype(np.int32)

    start = pd.Timestamp(start_time)
    start = start.tz_convert("UTC").tz_localize(None) if start.tzinfo else start
    wanted = pd.date_range(start.floor("h"), periods=hours, freq="1h")
    t_idx = times.get_indexer(wanted)
    keep = t_idx >= 0
    if not keep.any():
        raise RuntimeError(
            f"{url} holds {times[0]} to {times[-1]}, none of {wanted[0]} to {wanted[-1]}"
        )
    t_idx, wanted = t_idx[keep], wanted[keep]
    t0, t1 = int(t_idx.min()), int(t_idx.max())

    u = np.empty((len(wanted), elems.size), dtype=np.float32)
    v = np.empty_like(u)
    col = 0
    for a, b in _index_runs(elems):
        sel = elems[(elems >= a) & (elems <= b)]
        slab = {"time": slice(t0, t1 + 1), "siglay": 0, "nele": slice(a, b + 1)}
        us = np.asarray(ds["u"].isel(slab).values)[t_idx - t0][:, sel - a]
        vs = np.asarray(ds["v"].isel(slab).values)[t_idx - t0][:, sel - a]
        u[:, col : col + sel.size] = us
        v[:, col : col + sel.size] = vs
        col += sel.size
    logger.info(
        f"NECOFS surface: {elems.size} elements, {len(wanted)} hours from {url}"
    )

    return xr.Dataset(
        {
            "u": (
                ("time", "element"),
                u,
                {"units": "m s-1", "long_name": "eastward current, top sigma layer"},
            ),
            "v": (
                ("time", "element"),
                v,
                {"units": "m s-1", "long_name": "northward current, top sigma layer"},
            ),
            "lonc": (("element",), lonc[elems].astype(np.float32)),
            "latc": (("element",), latc[elems].astype(np.float32)),
            "triangles": (("element", "vertex"), tri_local),
            "node_lon": (
                ("node",),
                np.asarray(mesh["lon"])[nodes].astype(np.float32),
            ),
            "node_lat": (
                ("node",),
                np.asarray(mesh["lat"])[nodes].astype(np.float32),
            ),
            "element_id": (("element",), elems.astype(np.int64)),
        },
        coords={"time": wanted},
        attrs={
            "type": "NECOFS/FVCOM GOM7 surface currents on the model mesh",
            "source": "UMass Dartmouth SMAST",
            "url": url,
            "requested_bbox": list(bbox),
        },
    )


# Full-depth subset schema. Bump when the layout or meaning of a cached volume changes.
VOLUME_SCHEMA = "volume-v1"

# The time-varying fields `read_volume` and `volume` return; `variables` picks among them.
VOLUME_FIELDS = ("u", "v", "ww", "temp", "salinity", "zeta")


def _volume_selection(
    variables: Sequence[str] | None,
    layers: Sequence[int] | None,
    n_layers: int | None = None,
) -> tuple[tuple[str, ...], list[int] | None]:
    """`variables` checked against VOLUME_FIELDS, in their order there (None: all); `layers` as sorted, unique,
    zero-based sigma layer indices, surface first (None: all; negative indices count from the bottom, so -1 is the
    bottom layer, which needs `n_layers`)."""
    names: tuple[str, ...]
    if variables is None:
        names = VOLUME_FIELDS
    else:
        unknown = sorted(set(variables) - set(VOLUME_FIELDS))
        if unknown or not variables:
            raise ValueError(
                f"variables must be among {VOLUME_FIELDS}; got {list(variables)}"
            )
        names = tuple(v for v in VOLUME_FIELDS if v in set(variables))
    if layers is None:
        return names, None
    ks = [int(k) for k in layers]
    if not ks:
        raise ValueError("layers is empty")
    if n_layers is not None:
        if any(k >= n_layers or k < -n_layers for k in ks):
            raise ValueError(
                f"layers must lie in -{n_layers}..{n_layers - 1}; got {ks}"
            )
        ks = [k % n_layers for k in ks]
    elif any(k < 0 for k in ks):
        raise ValueError("negative layers need the file's layer count")
    return names, sorted(set(ks))


def read_waves(
    bbox: list[float],
    start_time: str | pd.Timestamp,
    hours: int,
    variables: tuple[str, ...] = ("hs", "wdir", "tpeak"),
    dap_url: str | None = None,
    depth: bool = False,
    depth_url: str | None = None,
) -> xr.Dataset:
    """The NECOFS wave forecast on the mesh's own nodes (no regridding), for the triangles whose three nodes lie in
    `bbox` = [min_lon, min_lat, max_lon, max_lat], hourly from `start_time` for `hours` (the hours the file holds).

    Returns dims (time, node, element, vertex): each of `variables` (time, node; from WAVE_VARIABLES, with corrected
    units, WAVE_ATTRS), `node_lon`, `node_lat`, `triangles` (element, vertex; indices into the returned nodes) and
    `node_id` (the file's zero-based node index). Wave models of this kind hold each value over the node's median dual
    cell, so a faithful map draws those cells, built from `triangles`. Reads the rolling wave forecast unless `dap_url`
    names another file.

    With `depth`, also `h` (node): the still-water depth (m, positive down) at the same nodes. The wave file carries
    no depth; it is read from the GOM7 ocean forecast (`depth_url`, default the rolling one), which holds the same
    207,081 nodes in the same order. The depth is static, so any ocean file on the mesh serves.
    """
    url = dap_url or NECOFS_WAVE_URL
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = _open_dap(url)
    out = _subset_waves(ds, bbox, start_time, hours, variables)
    out.attrs["url"] = url
    if depth:
        durl = depth_url or NECOFS_GOM7_URL
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ocean = _open_dap(durl)
        out = _with_node_depth(out, ocean)
        out.attrs["depth_url"] = durl
    logger.info(
        f"NECOFS waves: {out.sizes['node']} nodes, {out.sizes['time']} hours from {url}"
    )
    return out


def _wave_times(ds: xr.Dataset) -> pd.DatetimeIndex:
    """The file's times. FVCOM's integer pair Itime (days) and Itime2 (milliseconds) is exact; the float `time` (in
    days, stored as float32 in the wave file) is off by minutes at today's dates, so it is used only when the pair is
    missing, rounded to the minute."""
    origin = pd.Timestamp("1858-11-17")
    if "Itime" in ds.variables and "Itime2" in ds.variables:
        days = np.asarray(ds["Itime"].values, dtype=np.int64)
        msec = np.asarray(ds["Itime2"].values, dtype=np.int64)
        return pd.DatetimeIndex(
            origin + pd.to_timedelta(days, unit="D") + pd.to_timedelta(msec, unit="ms")
        )
    t = ds["time"]
    units = t.attrs.get("units", "days since 1858-11-17 00:00:00")
    if not units.startswith("days since"):
        raise ValueError(f"unexpected time units {units!r}")
    origin = pd.Timestamp(units.partition(" since ")[2])
    times = origin + pd.to_timedelta(np.asarray(t.values, dtype=np.float64), unit="D")
    return pd.DatetimeIndex(times).round("min")


def _subset_waves(
    ds: xr.Dataset, bbox, start_time, hours: int, variables
) -> xr.Dataset:
    """`read_waves` on an opened file (local or remote): the box's nodes and triangles, then the hours, read in
    hyperslabs of WAVE_READ_HOURS by contiguous node runs."""
    bad = [v for v in variables if v not in WAVE_VARIABLES]
    if bad:
        raise ValueError(f"unknown wave variables {bad}; known: {WAVE_VARIABLES}")
    missing = [v for v in variables if v not in ds.variables]
    if missing:
        raise ValueError(f"the file has no {missing}")
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    if not np.any(lon) or not np.any(lat):
        raise ValueError("the wave file's node coordinates are all zero")
    min_lon, min_lat, max_lon, max_lat = bbox
    inside = (lon >= min_lon) & (lon <= max_lon) & (lat >= min_lat) & (lat <= max_lat)
    nv = np.asarray(ds["nv"].values).T.astype(np.int64) - 1  # (element, 3), zero-based
    tri_global = nv[inside[nv].all(axis=1)]
    if tri_global.size == 0:
        raise ValueError(f"No NECOFS wave triangles inside {bbox}")
    nodes, tri_local = np.unique(tri_global, return_inverse=True)
    tri_local = tri_local.reshape(tri_global.shape).astype(np.int32)

    times = _wave_times(ds)
    start = pd.Timestamp(start_time)
    start = start.tz_convert("UTC").tz_localize(None) if start.tzinfo else start
    wanted = pd.date_range(start.floor("h"), periods=hours, freq="1h")
    t_idx = times.get_indexer(wanted)
    keep = t_idx >= 0
    if not keep.any():
        raise RuntimeError(
            f"the wave file holds {times[0]} to {times[-1]}, none of {wanted[0]} to {wanted[-1]}"
        )
    t_idx, wanted = t_idx[keep], wanted[keep]

    runs = _index_runs(nodes)
    data = {v: np.empty((len(wanted), nodes.size), dtype=np.float32) for v in variables}
    for p0 in range(0, len(wanted), WAVE_READ_HOURS):
        piece = t_idx[p0 : p0 + WAVE_READ_HOURS]
        t0, t1 = int(piece.min()), int(piece.max())
        col = 0
        for a, b in runs:
            sel = nodes[(nodes >= a) & (nodes <= b)]
            for v in variables:
                slab = np.asarray(
                    ds[v].isel(time=slice(t0, t1 + 1), node=slice(a, b + 1)).values
                )
                data[v][p0 : p0 + piece.size, col : col + sel.size] = slab[piece - t0][
                    :, sel - a
                ]
            col += sel.size

    return xr.Dataset(
        {
            **{v: (("time", "node"), data[v], WAVE_ATTRS[v]) for v in variables},
            "node_lon": (("node",), lon[nodes].astype(np.float32)),
            "node_lat": (("node",), lat[nodes].astype(np.float32)),
            "triangles": (("element", "vertex"), tri_local),
            "node_id": (("node",), nodes.astype(np.int64)),
        },
        coords={"time": wanted},
        attrs={
            "type": "NECOFS wave forecast on the GOM7 mesh nodes",
            "source": "UMass Dartmouth SMAST",
            "title_in_file": str(ds.attrs.get("title", "")),
            "requested_bbox": list(bbox),
        },
    )


def _with_node_depth(waves: xr.Dataset, ocean: xr.Dataset) -> xr.Dataset:
    """`waves` (from `_subset_waves`) with `h` from an opened GOM7 ocean file at its `node_id`s. The two files share
    the mesh; their node coordinates must agree to 1e-4 degrees."""
    d = _subset_node_depth(ocean, waves["node_id"].values)
    off = max(
        float(np.abs(d["node_lon"].values - waves["node_lon"].values).max()),
        float(np.abs(d["node_lat"].values - waves["node_lat"].values).max()),
    )
    if off > 1e-4:
        raise ValueError(
            f"the ocean file's nodes are {off:.2g} deg from the wave file's: not the same mesh"
        )
    return waves.assign(h=d["h"])


def _subset_node_depth(ds: xr.Dataset, node_ids) -> xr.Dataset:
    """The still-water depth `h` of an opened GOM7 ocean file at `node_ids` (zero-based; every node when None), read
    by contiguous node runs, with the nodes' coordinates and ids, in the order asked."""
    if "h" not in ds.variables:
        raise ValueError("the file has no h")
    if ds["h"].dims != ("node",):
        raise ValueError(f"expected h on (node,), got {ds['h'].dims}")
    n = int(ds.sizes["node"])
    ids = (
        np.arange(n, dtype=np.int64)
        if node_ids is None
        else np.asarray(node_ids, dtype=np.int64).ravel()
    )
    if ids.size == 0 or ids.min() < 0 or ids.max() >= n:
        raise ValueError(f"node_ids must lie in 0..{n - 1}")
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    uniq = np.unique(ids)
    h_u = np.empty(uniq.size, dtype=np.float64)
    col = 0
    for a, b in _index_runs(uniq):
        sel = uniq[(uniq >= a) & (uniq <= b)]
        slab = np.asarray(ds["h"].isel(node=slice(a, b + 1)).values, dtype=np.float64)
        h_u[col : col + sel.size] = slab[sel - a]
        col += sel.size
    h = h_u[np.searchsorted(uniq, ids)]
    return xr.Dataset(
        {
            "h": (
                ("node",),
                h.astype(np.float32),
                {
                    "units": "m",
                    "long_name": "still-water depth (bathymetry)",
                    "standard_name": "sea_floor_depth_below_geoid",
                },
            ),
            "node_lon": (("node",), lon[ids].astype(np.float32)),
            "node_lat": (("node",), lat[ids].astype(np.float32)),
            "node_id": (("node",), ids),
        },
        attrs={
            "type": "NECOFS GOM7 still-water depth at the mesh nodes",
            "source": "UMass Dartmouth SMAST",
        },
    )


# Neighbour codes in the `neighbours` table of `read_volume` and `volume`.
NO_NEIGHBOUR = -1  # the edge is on the mesh boundary (coast or open boundary)
OUTSIDE_SUBSET = -2  # the neighbour exists but lies outside the subset


# Every request to the model's server names this package, as the other fetchers' requests do.
USER_AGENT = "forcingkit (+https://github.com/lhzn-io/forcingkit)"
_SESSION = None
_SESSION_LOCK = threading.Lock()
_DAP_SLOTS: Optional[threading.BoundedSemaphore] = None


def _dap_slots() -> threading.BoundedSemaphore:
    """The process-wide cap on concurrent data reads from SMAST (settings.dap_max_concurrent): a
    store build's column runs and several builds at once all share it."""
    global _DAP_SLOTS
    with _SESSION_LOCK:
        if _DAP_SLOTS is None:
            _DAP_SLOTS = threading.BoundedSemaphore(settings.dap_max_concurrent())
    return _DAP_SLOTS


def _open_dap(url: str) -> xr.Dataset:
    """`url` opened lazily with xarray's pydap engine (times not decoded); a remote file through one requests
    session that sends USER_AGENT."""
    global _SESSION
    kwargs = {}
    if str(url).startswith(("http://", "https://")):
        import requests

        with _SESSION_LOCK:
            if _SESSION is None:
                _SESSION = requests.Session()
                _SESSION.headers["User-Agent"] = USER_AGENT
        kwargs["session"] = _SESSION
    return xr.open_dataset(url, engine="pydap", decode_times=False, **kwargs)


# The model's whole mesh (node and element coordinates and the triangles, about 14 MB for GOM7) is read on every open
# to find a box's elements. It does not change between the files of one mesh, so for a remote file it is kept on disk
# under settings.cache_dir("necofs", "mesh"), keyed by the file family (rolling forecast or daily archive), the node
# and element counts and the first and last few values of nv, lon and lonc; a changed or renumbered mesh misses the
# cache and is read again, with a warning. Results are the same values either way.
MESH_SCHEMA = "gom7-mesh-v1"
MESH_VARIABLES = ("lon", "lat", "x", "y", "lonc", "latc", "xc", "yc", "nv")
_MESH_PROBE = 8  # values read from each end of nv, lon and lonc for the key
_MESHES: dict[str, dict[str, np.ndarray]] = {}
_MESH_LOCK = threading.Lock()


def _mesh_key(ds: xr.Dataset, url: str) -> tuple[str, str]:
    """(family, key) for a remote file's mesh: a few small reads, no whole arrays."""
    family = "forecast" if url == NECOFS_GOM7_URL else "archive"
    n = _MESH_PROBE
    probe = {
        "schema": MESH_SCHEMA,
        "family": family,
        "node": int(ds.sizes["node"]),
        "nele": int(ds.sizes["nele"]),
    }
    for name, dim in (("nv", "nele"), ("lon", "node"), ("lonc", "nele")):
        size = int(ds.sizes[dim])
        head = np.asarray(ds[name].isel({dim: slice(0, n)}).values)
        tail = np.asarray(ds[name].isel({dim: slice(size - n, size)}).values)
        probe[name] = [head.tolist(), tail.tolist()]
    digest = hashlib.sha256(json.dumps(probe, sort_keys=True).encode()).hexdigest()[:16]
    return family, f"{family}-{digest}"


def _derive_mesh(arrays: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The whole mesh's edge neighbours and boundary nodes, from its triangles."""
    from forcingkit.mesh_frames import element_neighbours

    nv = np.asarray(arrays["nv"]).T.astype(np.int64) - 1  # (element, 3), zero-based
    nbe_all = element_neighbours(nv)
    open_edge = nbe_all < 0
    boundary_nodes = np.unique(
        np.concatenate(
            [nv[open_edge[:, j], (j + 1) % 3] for j in range(3)]
            + [nv[open_edge[:, j], (j + 2) % 3] for j in range(3)]
        )
    )
    return {**arrays, "nbe_all": nbe_all, "boundary_nodes": boundary_nodes}


# SMAST's files have at times carried all-zero longitudes and latitudes while x, y and nv were right: the rolling
# forecast on 2026-11-20 and 21, and earlier a monthly archive file. Such a mesh selects no elements in any box. A mesh
# whose geographic coordinates are unusable takes them from a mesh with the same x, y, xc, yc and nv: one already in the
# cache, else MESH_REFERENCE_URL, a published monthly archive file on the GOM7 mesh, read once (about 14 MB).
MESH_REFERENCE_URL = f"{NECOFS_GOM_ARCHIVE_BASE}/2025/necofs_202512.nc"
_GEOGRAPHIC = ("lon", "lat", "lonc", "latc")
_PLANAR = ("x", "y", "xc", "yc", "nv")


def _geographic_ok(mesh: dict[str, np.ndarray]) -> bool:
    """Whether lon, lat, lonc and latc are finite, in range and not all one value."""
    for name, limit in (("lon", 180.0), ("lat", 90.0), ("lonc", 180.0), ("latc", 90.0)):
        v = np.asarray(mesh[name], dtype=np.float64)
        if (
            v.size == 0
            or not np.isfinite(v).all()
            or np.abs(v).max() > limit
            or np.ptp(v) == 0
        ):
            return False
    return True


def _same_planar(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> bool:
    return all(
        np.asarray(a[k]).shape == np.asarray(b[k]).shape and np.array_equal(a[k], b[k])
        for k in _PLANAR
    )


def _geographic_donor(
    mesh: dict[str, np.ndarray], url: str, cache: Path
) -> tuple[dict[str, np.ndarray], str] | None:
    """(arrays, source) of a mesh with usable lon/lat and the same planar mesh as `mesh`, or None."""
    if cache.is_dir():
        for path in sorted(cache.glob("*.npz")):
            if path.name.startswith("."):
                continue  # another process's entry being written
            try:
                with np.load(path) as z:
                    donor = {k: z[k] for k in _GEOGRAPHIC + _PLANAR}
            except Exception:
                continue
            if _geographic_ok(donor) and _same_planar(mesh, donor):
                return donor, f"the cached mesh {path.name}"
    if url == MESH_REFERENCE_URL:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = _open_dap(MESH_REFERENCE_URL)
        donor = {k: np.asarray(ref[k].values) for k in _GEOGRAPHIC + _PLANAR}
    except Exception as exc:
        logger.warning(f"NECOFS mesh reference {MESH_REFERENCE_URL} not read ({exc})")
        return None
    if _geographic_ok(donor) and _same_planar(mesh, donor):
        return donor, MESH_REFERENCE_URL
    return None


def _usable_geographic(
    mesh: dict[str, np.ndarray], url: str, cache: Path
) -> dict[str, np.ndarray]:
    """`mesh` itself when its lon/lat are usable; else with lon, lat, lonc and latc from a mesh with the same x, y,
    xc, yc and nv (_geographic_donor). Raises when there is none, rather than letting a box select nothing."""
    if _geographic_ok(mesh):
        return mesh
    found = _geographic_donor(mesh, url, cache)
    if found is None:
        raise ValueError(
            f"NECOFS file {url} has no usable longitudes and latitudes, and no mesh with the same x, y and nv was found"
        )
    donor, source = found
    logger.warning(
        f"NECOFS file {url} has no usable longitudes and latitudes; taking them from {source}, which has the same x, y and nv"
    )
    return {**mesh, **{k: np.asarray(donor[k]) for k in _GEOGRAPHIC}}


def _whole_mesh(ds: xr.Dataset, url: str) -> dict[str, np.ndarray]:
    """The file's MESH_VARIABLES as stored, with `nbe_all` and `boundary_nodes`; for a remote file from the cache when
    its mesh has been read before. Safe from several threads or processes: an entry is written under a temporary name
    and renamed, and an entry that cannot be read is read from the server again."""

    def read() -> dict[str, np.ndarray]:
        return _derive_mesh(
            {name: np.asarray(ds[name].values) for name in MESH_VARIABLES}
        )

    if not str(url).startswith(("http://", "https://")):
        return _usable_geographic(
            read(), url, Path(settings.cache_dir("necofs", "mesh"))
        )
    family, key = _mesh_key(ds, url)
    with _MESH_LOCK:
        if key in _MESHES:
            return _MESHES[key]
    path = Path(settings.cache_dir("necofs", "mesh", f"{key}.npz"))
    mesh = None
    store = False  # write the entry: read afresh, or a cached entry given usable coordinates
    if path.is_file():
        try:
            with np.load(path) as z:
                mesh = {name: z[name] for name in z.files}
        except Exception as exc:  # a damaged entry: read the mesh again
            logger.warning(
                f"NECOFS mesh cache {path} not read ({exc}); reading the mesh from {url}"
            )
    if mesh is None:
        others = (
            sorted(p.name for p in path.parent.glob(f"{family}-*.npz"))
            if path.parent.is_dir()
            else []
        )
        if others:
            logger.warning(
                f"NECOFS {family} mesh differs from the cached {others}; reading the new mesh from {url}"
            )
        mesh = read()
        store = True
    repaired = _usable_geographic(mesh, url, path.parent)
    store = store or repaired is not mesh
    mesh = repaired
    if store:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(
            f".{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        )
        # As Any: numpy's stubs would read the keyword arrays as its own options.
        arrays: dict[str, Any] = mesh
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        logger.info(f"NECOFS mesh read from {url}, cached as {path}")
    with _MESH_LOCK:
        _MESHES[key] = mesh
    return mesh


def _open_archive(url: str) -> tuple[xr.Dataset, pd.DatetimeIndex]:
    """An FVCOM file opened over OPeNDAP with CF times decoded, and its times as naive UTC."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds_raw = _open_dap(url)
    drop_vars = [v for v in ["Itime", "Itime2"] if v in ds_raw.variables]
    ds = xr.decode_cf(ds_raw.drop_vars(drop_vars))
    times = pd.DatetimeIndex(ds.time.values)
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    return ds, times


def _read_columns(
    da: xr.DataArray,
    dim: str,
    idx: np.ndarray,
    t_slice: slice | None,
    layers: list[int] | None = None,
) -> np.ndarray:
    """`da` at the sorted indices `idx` of its last dimension `dim`, read in a few hyperslabs
    fetched concurrently (`settings.max_workers`).

    Node indices in a coastal box are scattered across the mesh, so runs merge only short gaps:
    for the Fishers Island box a 2048 gap reads one slab of 76,356 nodes to get 1,829, while 256
    reads 59 slabs of 1,877 in a fifth of the time. Each slab costs a server round trip of about
    0.3 to 1 s, hence the threads.

    `layers` (sorted sigma layer indices) reads those layers only: one hyperslab per run of adjacent layers, so the
    surface and the bottom are two reads per column run, not 45 layers' worth."""
    import concurrent.futures

    runs = _index_runs(idx, max_gap=256)
    layer_runs: list[slice | None]
    if layers is None:
        layer_runs = [None]
    else:
        layer_runs = [
            slice(a, b + 1) for a, b in _index_runs(np.asarray(layers), max_gap=1)
        ]

    def fetch(job):
        (a, b), ks = job
        sel = idx[(idx >= a) & (idx <= b)]
        slab = {dim: slice(a, b + 1)}
        if t_slice is not None:
            slab["time"] = t_slice
        if ks is not None:
            slab["siglay"] = ks
        with _dap_slots():
            return np.asarray(da.isel(slab).values)[..., sel - a]

    jobs = [(run, ks) for ks in layer_runs for run in runs]
    workers = max(1, min(settings.max_workers(), len(jobs)))
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        blocks = list(pool.map(fetch, jobs))
    # Columns joined within each layer run, then the layer runs stacked along the layer axis.
    per = len(runs)
    parts = [
        np.concatenate(blocks[i : i + per], axis=-1) for i in range(0, len(blocks), per)
    ]
    out = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=-2)
    return out.astype(np.float32, copy=False)


def _immutable_url(url: str) -> bool:
    """Whether `url` is an archive file SMAST writes once (the Seaplan hindcast, the monthly GOM7
    archive, the GOM7 daily history), whose columns the upstream archive keeps. The rolling forecast
    is rewritten every cycle and is not."""
    return str(url).startswith(
        tuple(
            base + "/"
            for base in (
                NECOFS_HINDCAST_BASE,
                NECOFS_GOM_ARCHIVE_BASE,
                NECOFS_HISTORY_BASE,
            )
        )
    )


def _slab_cache(
    url: str, ds: xr.Dataset, times: pd.DatetimeIndex
) -> Optional[SlabCache]:
    """The upstream archive of the opened archive file `url` at its current vintage (see
    `necofs_slabs`), or None for the rolling forecast, a local file, or with
    FORCINGKIT_NECOFS_ARCHIVE off.

    The vintage's fingerprint is the time axis (length and ends), the mesh sizes and the global
    attributes, all already read when the file was opened, so checking it costs no request.
    SMAST's ``history`` attribute names when ncrcat wrote the file, so a rewritten file changes
    it."""
    if not settings.necofs_archive() or not _immutable_url(url) or len(times) == 0:
        return None
    digest = hashlib.sha256(url.encode()).hexdigest()[:16]
    return SlabCache(
        Path(settings.upstream_archive()) / "necofs" / digest,
        _fingerprint(url, ds, times),
        meta={"url": url, "product": necofs_product(url)},
    )


def _fingerprint(url: str, ds: xr.Dataset, times: pd.DatetimeIndex) -> dict[str, Any]:
    return {
        "url": url,
        "time": [len(times), str(times[0]), str(times[-1])] if len(times) else [0],
        "sizes": {
            d: int(ds.sizes[d]) for d in ("node", "nele", "siglay") if d in ds.sizes
        },
        "attrs": {str(k): str(v) for k, v in sorted(ds.attrs.items())},
    }


def _upstream_entry(
    url: str,
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
    cache: Optional[SlabCache],
    first: pd.Timestamp,
    last: pd.Timestamp,
    started: str,
) -> dict[str, Any]:
    """One entry of a product's ``upstream`` attribute: the file, its product (``product_id``,
    see `necofs_product_id`, and a longer ``product`` name), SMAST's ``collection`` and ``file``
    names (see `necofs_collection`), ``modified_utc``: when the server last wrote the file (see
    `_modified_utc`), the vintage read (None when the file is not archived, for the rolling
    forecast and local files), the records taken from it, and ``retrieved_utc``: [first, last]
    time those records were fetched from the server (see `_retrieved_utc`). An unarchived file is
    identified by its first record and a digest of its fingerprint instead."""
    entry: dict[str, Any] = {
        "url": url,
        "product_id": necofs_product_id(url),
        "product": necofs_product(url),
        "collection": necofs_collection(url),
        "file": str(url).rsplit("/", 1)[-1],
        "modified_utc": _modified_utc(url, cache),
        "vintage": None if cache is None else cache.vintage,
        "records": [first.isoformat(), last.isoformat()],
        "retrieved_utc": _retrieved_utc(cache, started),
    }
    if cache is None:
        text = json.dumps(_fingerprint(url, ds, times), sort_keys=True, default=str)
        entry["first_record"] = times[0].isoformat() if len(times) else None
        entry["fingerprint_digest"] = hashlib.sha256(text.encode()).hexdigest()[:8]
    return entry


def _server_modified_utc(url: str, timeout: float = 10) -> Optional[str]:
    """When the server last wrote the file at the OPeNDAP `url`, ISO 8601 UTC: the
    ``Last-Modified`` header of the same file on THREDDS's HTTP file service, which is also the
    ``modified`` date the THREDDS catalog lists. One HEAD request; None for a URL not served by
    THREDDS or when the server gives no date."""
    if "/thredds/dodsC/" not in url:
        return None
    import requests
    from email.utils import parsedate_to_datetime

    file_url = url.replace("/thredds/dodsC/", "/thredds/fileServer/", 1)
    try:
        resp = requests.head(
            file_url,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            allow_redirects=True,
        )
    except requests.RequestException:
        return None
    stamp = resp.headers.get("Last-Modified")
    if resp.status_code != 200 or not stamp:
        return None
    try:
        return utc_iso(parsedate_to_datetime(stamp))
    except (TypeError, ValueError):
        return None


def _modified_utc(url: str, cache: Optional[SlabCache]) -> Optional[str]:
    """`_server_modified_utc` for `url`; for an archived file read once per vintage and kept with
    it (`SlabCache.server_modified_utc`), so a build from the archive names the file it holds."""
    if cache is None:
        return _server_modified_utc(url)
    return cache.server_modified_utc(lambda: _server_modified_utc(url))


def _retrieved_utc(cache: Optional[SlabCache], started: str) -> list[str]:
    """[first, last] time (ISO 8601 UTC) at which a file's records were fetched from the server:
    from the upstream archive, which stamps each record and column when it is fetched, so a build
    served from the archive names the original download; otherwise (the rolling forecast, a local
    file, or before any record was read) from `started`, when this read began, to now."""
    retrieved = None if cache is None else cache.retrieved_utc()
    return retrieved if retrieved is not None else [started, utc_iso()]


def _file_columns(
    da: xr.DataArray,
    dim: str,
    idx: np.ndarray,
    t_lo: Optional[int],
    t_hi: Optional[int],
    cache: Optional[SlabCache],
) -> np.ndarray:
    """`da` at the sorted column indices `idx` of `dim`, every layer, for the file's records
    t_lo to t_hi - 1: (t_hi - t_lo, ..., idx.size); for a static variable (t_lo and t_hi None),
    (..., idx.size). With `cache`, through it, reading from the server only the columns and
    records its entries lack. Without, straight from the file."""
    if t_lo is None or t_hi is None:
        if cache is None:
            return _read_columns(da, dim, idx, None)
        return cache.columns(
            str(da.name), idx, None, lambda miss, _: _read_columns(da, dim, miss, None)
        )
    if cache is None:
        return _read_columns(da, dim, idx, slice(t_lo, t_hi))
    n_time = int(da.sizes["time"])
    blocks = []
    for c in range(t_lo // CHUNK_RECORDS, (t_hi - 1) // CHUNK_RECORDS + 1):
        c0 = c * CHUNK_RECORDS
        length = min(CHUNK_RECORDS, n_time - c0)
        records = slice(max(t_lo, c0) - c0, min(t_hi, c0 + length) - c0)
        blocks.append(
            cache.columns(
                str(da.name),
                idx,
                c,
                lambda miss, rec, c0=c0: _read_columns(
                    da, dim, miss, slice(c0 + rec.start, c0 + rec.stop)
                ),
                records,
                length,
            )
        )
    return blocks[0] if len(blocks) == 1 else np.concatenate(blocks, axis=0)


VOLUME_VARIABLE_ATTRS = {
    "u": {"units": "m s-1", "long_name": "eastward current at element layer centres"},
    "v": {"units": "m s-1", "long_name": "northward current at element layer centres"},
    "ww": {
        "units": "m s-1",
        "long_name": "upward velocity in z at element layer centres (FVCOM ww, not omega)",
    },
    "temp": {
        "units": "degree_Celsius",
        "long_name": "temperature at node layer centres",
    },
    "salinity": {"units": "1e-3", "long_name": "salinity at node layer centres"},
    "zeta": {"units": "m", "long_name": "surface elevation at nodes", "positive": "up"},
    "h": {
        "units": "m",
        "long_name": "depth below the geoid at nodes",
        "positive": "down",
    },
    "siglay": {"long_name": "sigma at layer centres, surface first", "positive": "up"},
    "siglev": {
        "long_name": "sigma at layer interfaces, surface first",
        "positive": "up",
    },
    "x": {"units": "m", "long_name": "node easting, model Cartesian (EPSG:26984)"},
    "y": {"units": "m", "long_name": "node northing, model Cartesian (EPSG:26984)"},
    "xc": {"units": "m", "long_name": "element centroid easting (EPSG:26984)"},
    "yc": {"units": "m", "long_name": "element centroid northing (EPSG:26984)"},
    "triangles": {"long_name": "zero-based indices into the returned nodes"},
    "neighbours": {
        "long_name": "element across the edge opposite each vertex, as an index into the "
        "returned elements; -1 on the mesh boundary, -2 outside the subset",
    },
    "on_boundary": {
        "long_name": "node lies on the mesh boundary (coast or open boundary)"
    },
    "element_id": {"long_name": "zero-based element index in the full mesh"},
    "node_id": {"long_name": "zero-based node index in the full mesh"},
}


def _subset_volume(
    ds: xr.Dataset,
    times: pd.DatetimeIndex,
    bbox,
    wanted: pd.DatetimeIndex,
    url: str,
    variables: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    elements: Sequence[int] | None = None,
) -> xr.Dataset:
    """The full-depth subset of an opened FVCOM file (see `read_volume`)."""
    mesh = _whole_mesh(ds, url)
    lonc = np.asarray(mesh["lonc"], dtype=np.float64)
    latc = np.asarray(mesh["latc"], dtype=np.float64)
    if elements is not None:
        elems = np.unique(np.asarray(elements, dtype=np.int64))
        if elems.size == 0:
            raise ValueError("elements is empty")
        if elems[0] < 0 or elems[-1] >= lonc.size:
            raise ValueError(f"elements must lie in 0..{lonc.size - 1}")
    else:
        min_lon, min_lat, max_lon, max_lat = bbox
        elems = np.flatnonzero(
            (lonc >= min_lon)
            & (lonc <= max_lon)
            & (latc >= min_lat)
            & (latc <= max_lat)
        )
        if elems.size == 0:
            raise ValueError(f"No NECOFS elements inside {bbox}")
    names, ks = _volume_selection(variables, layers, int(ds.sizes["siglay"]))

    nv = np.asarray(mesh["nv"]).T.astype(np.int64) - 1  # (element, 3), zero-based
    tri_global = nv[elems]
    nodes, tri_local = np.unique(tri_global, return_inverse=True)
    tri_local = tri_local.reshape(tri_global.shape).astype(np.int32)

    # Neighbours and boundary nodes come from the whole mesh: on the subset alone every element
    # on the subset's edge would look like a boundary element.
    nbe_all = mesh["nbe_all"]
    nbe = nbe_all[elems]
    pos = np.clip(np.searchsorted(elems, np.where(nbe >= 0, nbe, 0)), 0, elems.size - 1)
    selected = (nbe >= 0) & (elems[pos] == nbe)
    neighbours = np.where(
        nbe < 0, NO_NEIGHBOUR, np.where(selected, pos, OUTSIDE_SUBSET)
    ).astype(np.int32)
    on_boundary = np.isin(nodes, mesh["boundary_nodes"])

    t_idx = times.get_indexer(wanted)
    keep = t_idx >= 0
    if not keep.any():
        raise RuntimeError(
            f"{url} holds {times[0]} to {times[-1]}, none of {wanted[0]} to {wanted[-1]}"
        )
    t_idx, wanted = t_idx[keep], wanted[keep]
    t0, t1 = int(t_idx.min()), int(t_idx.max())
    t_slice, rows = slice(t0, t1 + 1), t_idx - t0
    started = utc_iso()
    # Reads of every layer (and zeta, h, siglay, siglev) go through the upstream archive; a layer
    # selection reads its layers straight from the file, since the cache keeps whole columns.
    cache = _slab_cache(url, ds, times)

    def columns(name, dim, idx, layered=True):
        if ks is not None and layered:
            return _read_columns(ds[name], dim, idx, t_slice, ks)[rows]
        return _file_columns(ds[name], dim, idx, t0, t1 + 1, cache)[rows]

    def at_elements(name):
        return columns(name, "nele", elems)

    def at_nodes(name, layered=True):
        return columns(name, "node", nodes, layered)

    def static_nodes(name):
        return _file_columns(ds[name], "node", nodes, None, None, cache)

    def coord(name, idx):
        return np.asarray(mesh[name], dtype=np.float64)[idx]

    lay, lev, ele, nod = "siglay", "siglev", "element", "node"
    readers = {
        "u": lambda: (("time", lay, ele), at_elements("u")),
        "v": lambda: (("time", lay, ele), at_elements("v")),
        "ww": lambda: (("time", lay, ele), at_elements("ww")),
        "temp": lambda: (("time", lay, nod), at_nodes("temp")),
        "salinity": lambda: (("time", lay, nod), at_nodes("salinity")),
        "zeta": lambda: (("time", nod), at_nodes("zeta", layered=False)),
    }
    siglay = static_nodes("siglay")
    data = {
        **{name: readers[name]() for name in names},
        "h": ((nod,), static_nodes("h")),
        "siglay": ((lay, nod), siglay if ks is None else siglay[ks]),
        "siglev": ((lev, nod), static_nodes("siglev")),
        "x": ((nod,), coord("x", nodes)),
        "y": ((nod,), coord("y", nodes)),
        "node_lon": ((nod,), coord("lon", nodes)),
        "node_lat": ((nod,), coord("lat", nodes)),
        "xc": ((ele,), coord("xc", elems)),
        "yc": ((ele,), coord("yc", elems)),
        "lonc": ((ele,), lonc[elems]),
        "latc": ((ele,), latc[elems]),
        "triangles": ((ele, "vertex"), tri_local),
        "neighbours": ((ele, "vertex"), neighbours),
        "on_boundary": ((nod,), on_boundary),
        "element_id": ((ele,), elems.astype(np.int64)),
        "node_id": ((nod,), nodes.astype(np.int64)),
    }
    layer_index = np.arange(int(ds.sizes["siglay"])) if ks is None else np.asarray(ks)
    out = xr.Dataset(data, coords={"time": wanted})
    if (
        ks is not None
    ):  # a whole volume stays as it was, so whole volumes cached before selections existed still match
        out = out.assign_coords(layer=(lay, layer_index.astype(np.int32)))
        out["layer"].attrs["long_name"] = (
            "zero-based sigma layer index in the full model, surface first"
        )
    for name, attrs in VOLUME_VARIABLE_ATTRS.items():
        if name in out:
            out[name].attrs.update(attrs)
    out.attrs.update(
        {
            "type": "NECOFS/FVCOM GOM7 full-depth subset on the model mesh",
            "source": "UMass Dartmouth SMAST",
            "url": url,
            "requested_bbox": list(bbox) if bbox is not None else [],
            "requested_elements": int(elems.size) if elements is not None else 0,
            "variables": list(names),
            "schema": VOLUME_SCHEMA,
            "crs_xy": "EPSG:26984",
            **upstream_attrs(
                [_upstream_entry(url, ds, times, cache, wanted[0], wanted[-1], started)]
            ),
        }
    )
    logger.info(
        f"NECOFS volume: {elems.size} elements, {nodes.size} nodes, "
        f"{len(layer_index)} of {ds.sizes['siglay']} layers, {', '.join(names)}, {len(wanted)} hours from {url}"
    )
    return out


def read_volume(
    bbox: list[float] | None,
    start_time: str | pd.Timestamp,
    hours: int,
    dap_url: str | None = None,
    variables: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    elements: Sequence[int] | None = None,
) -> xr.Dataset:
    """Every sigma layer on the FVCOM mesh itself (no regridding, no vertical conversion), for the
    elements whose centres lie in `bbox` = [min_lon, min_lat, max_lon, max_lat] and the nodes of
    those elements, hourly from `start_time` for `hours` (hours the file does not hold are left
    out).

    Returns dims (time, siglay, siglev, element, node, vertex):

    - `u`, `v`, `ww` (time, siglay, element): velocities at element layer centres. `ww` is the
      vertical velocity in z, which FVCOM derives from the sigma velocity omega; omega itself is
      not in the archive.
    - `temp`, `salinity` (time, siglay, node); `zeta` (time, node); `h` (node).
    - `siglay` (siglay, node), `siglev` (siglev, node): sigma, surface first, so the depth of a
      layer centre is `siglay * (h + zeta) + zeta`.
    - `x`, `y`, `xc`, `yc`: the model's own Cartesian coordinates in metres (EPSG:26984);
      `node_lon`, `node_lat`, `lonc`, `latc` in degrees.
    - `triangles` (element, vertex): indices into the returned nodes.
    - `neighbours` (element, vertex): the element across the edge opposite each vertex (FVCOM's
      `NBE` order), as an index into the returned elements; NO_NEIGHBOUR (-1) where the edge is
      on the mesh boundary and OUTSIDE_SUBSET (-2) where the neighbour was not selected. Both are
      found on the whole mesh, so the subset's own edge is never mistaken for the coast.
    - `on_boundary` (node): the node lies on the mesh boundary.
    - `element_id`, `node_id`: indices in the full mesh.

    A selection reads less from the server (each is optional; leaving all three out reads
    everything, as before):

    - `variables`: the time-varying fields to read, among VOLUME_FIELDS (`u`, `v`, `ww`, `temp`,
      `salinity`, `zeta`); the static fields and coordinates always come.
    - `layers`: zero-based sigma layer indices, surface first; negative ones count from the
      bottom (`[0, -1]` is the surface and the bottom layer). The layered fields and `siglay` then
      hold those layers only, sorted, with their model indices in a `layer` coordinate; `siglev` keeps every
      interface, so layer `k`'s interfaces are `siglev[k]` and `siglev[k + 1]`.
    - `elements`: zero-based element indices in the full mesh (as `element_id` returns them),
      read in place of the elements of `bbox`, which may then be None. For a line or a scattered
      set, where a box around it would read far more.

    Reads the rolling GOM7 forecast unless `dap_url` names another file (for example an archive
    day from `get_necofs_url`). For a window that spans several archive files, use `volume`.
    """
    if bbox is None and elements is None:
        raise ValueError("read_volume needs a bbox or elements")
    url = dap_url or NECOFS_GOM7_URL
    ds, times = _open_archive(url)
    start = pd.Timestamp(start_time)
    start = start.tz_convert("UTC").tz_localize(None) if start.tzinfo else start
    wanted = pd.date_range(start.floor("h"), periods=hours, freq="1h")
    return _subset_volume(ds, times, bbox, wanted, url, variables, layers, elements)


def volume_cache_key(
    bbox,
    start: pd.Timestamp,
    end: pd.Timestamp,
    variables: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    elements: Sequence[int] | None = None,
) -> str:
    """Cache key of a `volume` request: the schema, the box to 1e-4 degree, the window and any
    selection. A request without a selection keeps the key it had before selections existed, so
    caches of whole volumes stay valid; one with a selection never shares a key with a whole one."""
    import hashlib
    import json

    fields = {
        "schema": VOLUME_SCHEMA,
        "bbox": [round(float(b), 4) for b in bbox] if bbox is not None else None,
        "start": start.isoformat(),
        "end": end.isoformat(),
    }
    if variables is not None:
        fields["variables"] = sorted(set(variables))
    if layers is not None:
        fields["layers"] = sorted(set(int(k) for k in layers))
    if elements is not None:
        fields["elements"] = hashlib.sha256(
            np.unique(np.asarray(elements, dtype=np.int64)).tobytes()
        ).hexdigest()[:16]
    key = json.dumps(fields, sort_keys=True)
    return "necofs_volume_" + hashlib.sha256(key.encode()).hexdigest()[:12]


def _plain_attrs(ds: xr.Dataset) -> xr.Dataset:
    """`ds` with numpy scalars and arrays in its own and its variables' attrs made plain Python
    values (in place), which zarr can write as JSON. A caller's numpy-float bbox, for example,
    reaches `requested_bbox` as float32."""

    def plain(value):
        if isinstance(value, np.generic | np.ndarray):
            return value.tolist()
        if isinstance(value, list | tuple):
            return [plain(v) for v in value]
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items()}
        return value

    for attrs in [ds.attrs, *(v.attrs for v in ds.variables.values())]:
        attrs.update({k: plain(v) for k, v in attrs.items()})
    return ds


def volume(
    bbox: list[float] | None,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    cache: bool = True,
    reader=read_volume,
    variables: Sequence[str] | None = None,
    layers: Sequence[int] | None = None,
    elements: Sequence[int] | None = None,
) -> xr.Dataset:
    """`read_volume` for every hour from `start` to `end` inclusive (UTC; naive times are UTC),
    assembled across the daily archive files that hold them.

    Raises rather than returning a short window: every requested hour must be found, and every file
    must select the same elements. With `cache`, the result is stored as a zarr store under
    `cache_dir("necofs", "volume")` and later calls with the same box and window read it from
    there. Pad `bbox` yourself if a margin beyond the area of interest is needed (for example for
    particle tracking near the edge of the subset). `variables`, `layers` and `elements` select as
    in `read_volume`, and are part of the cache key. `reader` is for tests.
    """
    if bbox is None and elements is None:
        raise ValueError("volume needs a bbox or elements")
    _volume_selection(
        variables, None
    )  # a bad name fails before any read (layers are checked per file)
    selection = {
        k: v
        for k, v in (
            ("variables", variables),
            ("layers", layers),
            ("elements", elements),
        )
        if v is not None
    }
    import os
    import shutil

    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    t0 = t0.tz_convert("UTC").tz_localize(None) if t0.tzinfo else t0
    t1 = t1.tz_convert("UTC").tz_localize(None) if t1.tzinfo else t1
    t0 = t0.floor("h")
    if t1 < t0:
        raise ValueError(f"end {t1} precedes start {t0}")
    wanted = pd.date_range(t0, t1, freq="1h")

    path = None
    if cache:
        path = settings.cache_dir(
            "necofs",
            "volume",
            volume_cache_key(bbox, t0, t1, variables, layers, elements) + ".zarr",
        )
        if os.path.isdir(path):
            logger.info(f"NECOFS volume from cache {path}")
            return xr.open_zarr(path, consolidated=True).load()

    groups: list[tuple[str, list[pd.Timestamp]]] = []
    url_by_day: dict[pd.Timestamp, str] = {}
    for t in wanted:
        url = necofs_url_for_hour(t, url_by_day)
        if groups and groups[-1][0] == url:
            groups[-1][1].append(t)
        else:
            groups.append((url, [t]))

    parts: list[xr.Dataset] = []
    upstream: list[dict[str, Any]] = []
    seen: set[pd.Timestamp] = set()
    for url, ts in groups:
        hours = int((ts[-1] - ts[0]) / pd.Timedelta(hours=1)) + 1
        part = reader(bbox, ts[0], hours, dap_url=url, **selection)
        if parts and not np.array_equal(
            part["element_id"].values, parts[0]["element_id"].values
        ):
            raise RuntimeError(f"{url} subsets a different set of elements for {bbox}")
        fresh = [
            t
            for t in pd.DatetimeIndex(part["time"].values)
            if t in ts and t not in seen
        ]
        seen.update(fresh)
        if fresh:
            parts.append(part.sel(time=fresh))
            # The part's own entry (a reader for tests may give none), narrowed to the hours used.
            for entry in json.loads(part.attrs.get("upstream", "[]")):
                entry["records"] = [min(fresh).isoformat(), max(fresh).isoformat()]
                upstream.append(entry)
    missing = wanted.difference(pd.DatetimeIndex(sorted(seen)))
    if len(missing):
        raise RuntimeError(
            f"NECOFS lacks {len(missing)} of {len(wanted)} hours from {t0} to {t1} "
            f"(first missing {missing[0]})"
        )

    static = [k for k, v in parts[0].data_vars.items() if "time" not in v.dims]
    out = xr.concat([p.drop_vars(static) for p in parts], dim="time").sortby("time")
    out = out.assign({k: parts[0][k] for k in static})
    out.attrs = dict(parts[0].attrs)
    out.attrs.pop("url", None)
    out.attrs["urls"] = [url for url, _ in groups]
    out.attrs.pop("upstream_retrieved_utc", None)
    out.attrs.update(upstream_attrs(upstream))

    if path is not None:
        tmp = path + ".partial"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        _plain_attrs(out).to_zarr(tmp, mode="w", consolidated=True, zarr_format=2)
        os.replace(tmp, path)
        logger.info(f"NECOFS volume cached at {path}")
    return out
