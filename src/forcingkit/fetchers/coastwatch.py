"""Gridded satellite surface fields from NOAA CoastWatch ERDDAP servers and NASA PO.DAAC.

Sea surface temperature, chlorophyll-a, the diffuse attenuation coefficient at 490 nm (Kd490, a water-clarity
proxy) and suspended particulate matter, as xarray Datasets on each product's own grid: dims (time, lat, lon) with
latitude ascending, float32, the product's units, and its source and attribution in the attributes. These are
surface estimates for initial conditions, light attenuation, and validation, and the observed layer of field
products (a turbidity field, chlorophyll maps).

Ocean colour is often missing under cloud (runs of days in a cloudy spell), and near the coast it is biased by land
adjacency, so `composite` keeps each pixel's most recent valid value across several sensors and days, with its age,
and `mask_coast` drops a band of pixels along the shore.

MUR SST has two access paths, built by `mur`: ``sst_mur_podaac`` reads NASA PO.DAAC, the archive that produces
it (granules found through NASA's CMR, the box read through Earthdata Cloud OPeNDAP, with an Earthdata Login bearer
token in ``EARTHDATA_TOKEN``); ``sst_mur_coastwatch`` reads CoastWatch's ERDDAP copy without a token (that server
refuses some cloud providers' addresses). The two return the same values on the same grid. ``sst`` and ``sst_mur``
are aliases of ``sst_mur_podaac`` (see `ALIASES`). Every function that takes a product id also takes a `Product`
record, such as ``mur("coastwatch")``.

Nothing is cached unless a `cache_dir` is given: a library caller (a web job, a notebook) keeps no state. The
service caches each composite as a Zarr store and prunes stores older than the retention period (see
`prune_cache`), so storage cannot grow without bound.
"""

from __future__ import annotations

import hashlib
import io
import logging
import os
import shutil
import time
from dataclasses import dataclass, replace
from urllib.parse import quote, urlencode
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import xarray as xr

logger = logging.getLogger(__name__)

PFEG = "https://coastwatch.pfeg.noaa.gov/erddap"
CWNOAA = "https://coastwatch.noaa.gov/erddap"
PODAAC = "https://opendap.earthdata.nasa.gov"  # Earthdata Cloud OPeNDAP (Hyrax), PO.DAAC's collections
CMR = "https://cmr.earthdata.nasa.gov/search"  # NASA's Common Metadata Repository: granule search, no login
# MUR v4.1's global grid: pixel centres every 0.01 deg, latitude -89.99 to 89.99, longitude -179.99 to 180.00.
MUR_LAT0, MUR_LON0, MUR_STEP, MUR_NLAT, MUR_NLON = -89.99, -179.99, 0.01, 17999, 36000
USER_AGENT = "forcingkit (+https://github.com/lhzn-io/forcingkit)"


@dataclass(frozen=True)
class Product:
    """One gridded product: where it lives, what it holds, and how to credit it."""

    server: str
    dataset: str
    variable: str
    name: str  # the variable's name in the returned Dataset
    units: str
    sensor: str
    resolution_m: float
    descending_lat: bool
    altitude: bool  # the dataset carries a singleton altitude dimension
    attribution: str
    note: str = ""
    access: str = "erddap"  # "erddap" (griddap), or "podaac" (CMR granules read through Earthdata Cloud OPeNDAP)
    collection: str = ""  # the CMR collection concept id, for access "podaac"
    id: str = (
        ""  # the registry id, which names the product in attributes and cache keys
    )


NOAA_CREDIT = "NOAA NESDIS CoastWatch"
COPERNICUS_CREDIT = (
    "Contains modified Copernicus Sentinel data, processed by NOAA NESDIS CoastWatch"
)

MUR_ACCESS = ("podaac", "coastwatch")


def mur(access: str = "podaac") -> Product:
    """MUR v4.1 SST (JPL's gap-free multi-sensor analysis, 0.01 deg) read from `access`: "podaac" (NASA PO.DAAC,
    the archive that produces it; needs an Earthdata Login bearer token in ``EARTHDATA_TOKEN``) or "coastwatch"
    (NOAA CoastWatch's ERDDAP copy; no token, but the server refuses some cloud providers' addresses). Both return
    the same values on the same grid; only the server and the attribution differ."""
    podaac = Product(
        server=PODAAC,
        dataset="MUR-JPL-L4-GLOB-v4.1",
        variable="analysed_sst",
        name="sst",
        units="degC",
        sensor="MUR multi-sensor analysis",
        resolution_m=1000.0,
        descending_lat=False,
        altitude=False,
        attribution="NASA JPL MUR SST, via NASA PO.DAAC",
        note="Gap-free analysis (optimal interpolation of several satellites); about one day behind.",
        access="podaac",
        collection="C1996881146-POCLOUD",
        id="sst_mur_podaac",
    )
    if access == "podaac":
        return podaac
    if access == "coastwatch":
        return replace(
            podaac,
            server=PFEG,
            dataset="jplMURSST41",
            attribution="NASA JPL MUR SST, via NOAA CoastWatch (PO.DAAC)",
            access="erddap",
            collection="",
            id="sst_mur_coastwatch",
        )
    raise ValueError(f"MUR access must be one of {MUR_ACCESS}, not {access!r}")


PRODUCTS: dict[str, Product] = {
    "sst_mur_podaac": mur("podaac"),
    "sst_mur_coastwatch": mur("coastwatch"),
    "chl_viirs_snpp": Product(
        CWNOAA,
        "noaacwNPPVIIRSchlaSectorVYDaily",
        "chlor_a",
        "chlor_a",
        "mg m-3",
        "S-NPP VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
        "Near real time, rolling 90 days.",
    ),
    "chl_viirs_n20": Product(
        CWNOAA,
        "noaacwN20VIIRSchlaSectorUSDaily",
        "chlor_a",
        "chlor_a",
        "mg m-3",
        "NOAA-20 VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
    ),
    "chl_viirs_n21": Product(
        CWNOAA,
        "noaacwN21VIIRSchlaSectorUSDaily",
        "chlor_a",
        "chlor_a",
        "mg m-3",
        "NOAA-21 VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
    ),
    "chl_olci_s3a": Product(
        CWNOAA,
        "noaacwS3AOLCIchlaSectorFIDaily",
        "chlor_a",
        "chlor_a",
        "mg m-3",
        "Sentinel-3A OLCI",
        300.0,
        True,
        True,
        COPERNICUS_CREDIT,
        "Experimental; rolling 90 days.",
    ),
    "kd490_viirs_snpp": Product(
        CWNOAA,
        "noaacwNPPVIIRSkd490SectorVYDaily",
        "kd_490",
        "kd_490",
        "m-1",
        "S-NPP VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
        "Near real time, rolling 90 days.",
    ),
    "kd490_viirs_n20": Product(
        CWNOAA,
        "noaacwN20VIIRSkd490SectorUSDaily",
        "kd_490",
        "kd_490",
        "m-1",
        "NOAA-20 VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
    ),
    "kd490_viirs_n21": Product(
        CWNOAA,
        "noaacwN21VIIRSkd490SectorUSDaily",
        "kd_490",
        "kd_490",
        "m-1",
        "NOAA-21 VIIRS",
        750.0,
        True,
        True,
        NOAA_CREDIT,
    ),
    "chl_dineof_2km": Product(
        CWNOAA,
        "noaacwNPPN20S3ASCIDINEOF2kmDaily",
        "chlor_a",
        "chlor_a",
        "mg m-3",
        "VIIRS and Sentinel-3A OLCI, gap-filled (DINEOF)",
        2000.0,
        True,
        True,
        COPERNICUS_CREDIT,
        "Gap-filled; about 12 days behind.",
    ),
    "kd490_dineof_2km": Product(
        CWNOAA,
        "noaacwNPPN20S3AkdSCIDINEOF2kmDaily",
        "kd_490",
        "kd_490",
        "m-1",
        "VIIRS and Sentinel-3A OLCI, gap-filled (DINEOF)",
        2000.0,
        True,
        True,
        COPERNICUS_CREDIT,
        "Gap-filled; about 12 days behind.",
    ),
    "spm_dineof_2km": Product(
        CWNOAA,
        "noaacwNPPN20S3AspmSCIDINEOF2kmDaily",
        "spm",
        "spm",
        "g m-3",
        "VIIRS and Sentinel-3A OLCI, gap-filled (DINEOF)",
        2000.0,
        True,
        True,
        COPERNICUS_CREDIT,
        "Suspended particulate matter (mg/L = g/m3); gap-filled; about 12 days behind.",
    ),
}

PRODUCTS = {pid: replace(p, id=pid) for pid, p in PRODUCTS.items()}

# Other names for products. ``sst_mur`` read CoastWatch before 0.31 and now reads PO.DAAC (``mur("coastwatch")``
# or ``sst_mur_coastwatch`` keeps the old path).
ALIASES: dict[str, str] = {"sst": "sst_mur_podaac", "sst_mur": "sst_mur_podaac"}


def product(ref: str | Product) -> Product:
    """A product from its id, an alias in `ALIASES`, or the record itself (such as ``mur("coastwatch")``)."""
    if isinstance(ref, Product):
        if not ref.id:
            raise ValueError(
                "a Product passed directly needs an id: it names the product in attributes and cache keys"
            )
        return ref
    try:
        return PRODUCTS[ALIASES.get(ref, ref)]
    except KeyError:
        raise KeyError(
            f"unknown product {ref!r}; products: {sorted(PRODUCTS)}; aliases: {sorted(ALIASES)}"
        ) from None


# Sensors of one quantity on the same 750 m grid, merged by `composite`.
GROUPS: dict[str, list[str]] = {
    "chlor_a": ["chl_viirs_snpp", "chl_viirs_n20", "chl_viirs_n21"],
    "kd_490": ["kd490_viirs_snpp", "kd490_viirs_n20", "kd490_viirs_n21"],
}

# What the service offers by quantity: the products composited for each.
QUANTITIES: dict[str, list[str]] = {
    "sst": ["sst_mur_podaac"],
    "chlor_a": GROUPS["chlor_a"],
    "kd_490": GROUPS["kd_490"],
    "spm": ["spm_dineof_2km"],
}


def _utc(t: datetime | np.datetime64 | str) -> pd.Timestamp:
    """A timestamp in UTC (a naive time is taken as UTC, as decoded CF times are)."""
    ts = pd.Timestamp(t)
    return ts.tz_convert("UTC") if ts.tzinfo else ts.tz_localize("UTC")


def _iso(t: datetime | np.datetime64 | str) -> str:
    return _utc(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _naive64(t: datetime | np.datetime64 | str) -> np.datetime64:
    return np.datetime64(_utc(t).tz_localize(None), "ns")


def griddap_url(
    product: Product, bbox: list[float], start: datetime, end: datetime
) -> str:
    """The ERDDAP griddap query for a product over `bbox` = [min_lon, min_lat, max_lon, max_lat], as NetCDF-3."""
    min_lon, min_lat, max_lon, max_lat = bbox
    lat = (
        f"[({max_lat}):({min_lat})]"
        if product.descending_lat
        else f"[({min_lat}):({max_lat})]"
    )
    alt = "[(0.0)]" if product.altitude else ""
    q = f"{product.variable}[({_iso(start)}):({_iso(end)})]{alt}{lat}[({min_lon}):({max_lon})]"
    return f"{product.server}/griddap/{product.dataset}.nc?{q}"


def _get(
    url: str, retries: int = 3, headers: dict[str, str] | None = None
) -> requests.Response | None:
    """GET with retries; None when ERDDAP says the request matched no data (a time window with no passes)."""
    delay = 5.0
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(
                url, headers={"User-Agent": USER_AGENT, **(headers or {})}, timeout=180
            )
        except requests.RequestException as exc:
            logger.warning(
                "%s request failed (%s), attempt %d",
                _host(url),
                exc.__class__.__name__,
                attempt,
            )
        else:
            if resp.status_code == 200:
                return resp
            body = resp.text[:400].lower()
            if resp.status_code == 404 and (
                "no matching results" in body or "no data" in body
            ):
                return None
            if (
                resp.status_code == 400
                and "outside of the variable's actual_range" in body
            ):
                return None  # the window is outside the rolling archive
            logger.warning(
                "%s HTTP %d, attempt %d: %s",
                _host(url),
                resp.status_code,
                attempt,
                url,
            )
            if resp.status_code < 500:
                resp.raise_for_status()
        if attempt < retries:
            time.sleep(delay)
            delay *= 2
    raise RuntimeError(f"{_host(url)}: giving up after {retries} attempts: {url}")


def _host(url: str) -> str:
    """The service a URL belongs to, for log lines and errors."""
    if url.startswith(CMR):
        return "CMR"
    return "PO.DAAC" if url.startswith(PODAAC) else "ERDDAP"


def latest_time(product_id: str | Product) -> pd.Timestamp | None:
    """The product's most recent time step (ERDDAP refuses a window that runs past it)."""
    p = product(product_id)
    if p.access == "podaac":
        found = _granules(p, newest_first=True, page_size=1)
        return found[0][0] if found else None
    resp = _get(f"{p.server}/griddap/{p.dataset}.csv?time[(last)]")
    if resp is None:
        return None
    lines = [line for line in resp.text.strip().splitlines() if line]
    return _utc(lines[-1]) if len(lines) >= 3 else None  # header, units row, value


def first_time(product_id: str | Product) -> pd.Timestamp | None:
    """The product's earliest time step (the near-real-time sectors keep a rolling window of a few months)."""
    p = product(product_id)
    if p.access == "podaac":
        found = _granules(p, page_size=1)
        return found[0][0] if found else None
    resp = _get(f"{p.server}/griddap/{p.dataset}.csv?time[0]")
    if resp is None:
        return None
    lines = [line for line in resp.text.strip().splitlines() if line]
    return _utc(lines[-1]) if len(lines) >= 3 else None


def _granules(
    p: Product,
    start: datetime | None = None,
    end: datetime | None = None,
    newest_first: bool = False,
    page_size: int = 2000,
) -> list[tuple[pd.Timestamp, str]]:
    """A PO.DAAC collection's granules from CMR, oldest first unless `newest_first`: (time, granule name). A
    granule's time is the stamp that opens its name (MUR: 09:00 UTC of the analysis day), the time ERDDAP gives
    it; with `start` and `end`, only granules stamped inside [start, end]."""
    params = {
        "collection_concept_id": p.collection,
        "page_size": page_size,
        "sort_key": "-start_date" if newest_first else "start_date",
    }
    if start is not None and end is not None:
        params["temporal"] = f"{_iso(start)},{_iso(end)}"
    resp = _get(f"{CMR}/granules.json?{urlencode(params)}")
    if resp is None:
        return []
    out = []
    for entry in resp.json().get("feed", {}).get("entry", []):
        name = entry["title"]
        t = pd.Timestamp(datetime.strptime(name[:14], "%Y%m%d%H%M%S"), tz="UTC")
        if start is None or end is None or _utc(start) <= t <= _utc(end):
            out.append((t, name))
    return out


def _earthdata_headers() -> dict[str, str]:
    token = os.environ.get("EARTHDATA_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "PO.DAAC: set EARTHDATA_TOKEN (an Earthdata Login bearer token) to read from Earthdata Cloud; "
            'sst_mur_coastwatch, or mur("coastwatch"), reads MUR from CoastWatch without one'
        )
    return {"Authorization": f"Bearer {token}"}


def _index(value: float, origin: float, n: int) -> int:
    return int(min(max(round((value - origin) / MUR_STEP), 0), n - 1))


def opendap_url(product: Product, granule: str, bbox: list[float]) -> str:
    """The Earthdata Cloud OPeNDAP (DAP4) request for one MUR granule over `bbox` = [min_lon, min_lat, max_lon,
    max_lat]: the pixels nearest each edge and all between, as NetCDF-4."""
    min_lon, min_lat, max_lon, max_lat = bbox
    i0, i1 = _index(min_lat, MUR_LAT0, MUR_NLAT), _index(max_lat, MUR_LAT0, MUR_NLAT)
    j0, j1 = _index(min_lon, MUR_LON0, MUR_NLON), _index(max_lon, MUR_LON0, MUR_NLON)
    ce = (
        f"/{product.variable}[0:1:0][{i0}:1:{i1}][{j0}:1:{j1}];"
        f"/lat[{i0}:1:{i1}];/lon[{j0}:1:{j1}];/time"
    )
    return (
        f"{product.server}/collections/{product.collection}/granules/{granule}.dap.nc4"
        f"?dap4.ce={quote(ce, safe='')}"
    )


def _podaac_read(
    p: Product, bbox: list[float], start: datetime, end: datetime
) -> xr.DataArray | None:
    """The granules stamped inside [start, end] over `bbox`: (time, latitude, longitude) in the product's units,
    like an ERDDAP griddap subset; None when there are none."""
    found = _granules(p, start, end)
    if not found:
        return None
    headers = _earthdata_headers()
    frames = []
    last_error: Exception | None = None
    for _, name in found:
        # One granule the server cannot read (PO.DAAC, 2026-12-13: "Failed to inflate data chunk" on a reprocessed
        # day) is skipped; the window's other days are kept. Raises only when every granule failed.
        try:
            resp = _get(opendap_url(p, name, bbox), headers=headers)
        except Exception as exc:
            logger.warning("PO.DAAC granule skipped, %s: %s", name, exc)
            last_error = exc
            continue
        if resp is None:
            continue
        raw = xr.open_dataset(io.BytesIO(resp.content), engine="h5netcdf")
        da = raw[p.variable].load()
        if (
            str(da.attrs.get("units", "")).lower() in ("kelvin", "k")
            and p.units == "degC"
        ):
            da = da - 273.15
        frames.append(da.rename({"lat": "latitude", "lon": "longitude"}))
    if not frames:
        if last_error is not None:
            raise last_error
        return None
    return xr.concat(frames, dim="time") if len(frames) > 1 else frames[0]


def fetch(
    product_id: str | Product, bbox: list[float], start: datetime, end: datetime
) -> xr.Dataset:
    """A product over `bbox` and `[start, end]`: dims (time, lat, lon), latitude ascending, float32.

    The window is trimmed to the product's latest time step. An empty window returns a Dataset with a zero-length
    time axis rather than raising.
    """
    return _fetch_window(product_id, bbox, start, end, latest_time(product_id))


def _fetch_window(
    product_id: str | Product,
    bbox: list[float],
    start: datetime,
    end: datetime,
    last: pd.Timestamp | None,
) -> xr.Dataset:
    """`fetch` with the product's latest time already known (None: the product has no data)."""
    p = product(product_id)
    if last is not None and _utc(end) > last:
        end = last.to_pydatetime()
    empty_window = last is None or _utc(start) > _utc(end)
    if p.access == "podaac":
        read = None if empty_window else _podaac_read(p, bbox, start, end)
        resp = None
    else:
        resp = None if empty_window else _get(griddap_url(p, bbox, start, end))
        read = (
            None
            if resp is None
            else xr.open_dataset(io.BytesIO(resp.content), engine="scipy")[p.variable]
        )
        if read is not None:
            # ERDDAP snaps each end of a time range to the nearest step, so it can return a step outside [start, end]
            # (MUR's daily 09:00 analysis: a window ending at 23:00 brings the next day's); keep only the steps inside,
            # as the PO.DAAC path does.
            t = read["time"].values
            inside = np.flatnonzero((t >= _naive64(start)) & (t <= _naive64(end)))
            read = read.isel(time=inside) if inside.size else None
    attrs = {
        "product": p.id,
        "dataset": p.dataset,
        "server": p.server,
        "sensor": p.sensor,
        "attribution": p.attribution,
        "resolution_m": p.resolution_m,
        "note": p.note,
    }
    if read is None:
        empty = xr.DataArray(
            np.zeros((0, 0, 0), dtype=np.float32),
            dims=("time", "lat", "lon"),
            attrs={"units": p.units},
        )
        return xr.Dataset(
            {p.name: empty},
            coords={"time": pd.DatetimeIndex([]), "lat": [], "lon": []},
            attrs=attrs,
        )
    da = read
    long_name = da.attrs.get("long_name", p.name)
    if "altitude" in da.dims:
        da = da.isel(altitude=0, drop=True)
    da = da.rename({"latitude": "lat", "longitude": "lon"}).sortby("lat")
    da = da.astype(np.float32)
    da.attrs = {"units": p.units, "long_name": long_name}
    return xr.Dataset({p.name: da}, attrs=attrs)


def composite(
    product_ids: list[str | Product],
    bbox: list[float],
    end: datetime | None = None,
    days: int = 7,
) -> xr.Dataset:
    """Each pixel's most recent valid value over the last `days`, across the given products (sensors of one
    quantity on one grid), with its age in days and which product supplied it.

    Returns a Dataset with `value` (lat, lon), `age_days` (lat, lon, float32, NaN where no pixel was valid) and
    `product_index` (lat, lon, int8 into the `products` attribute, -1 where none), on the first product's grid.
    """
    end = end or datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    recs = [product(p) for p in product_ids]
    frames = []
    used: list[Product] = []
    for rec in recs:
        try:
            ds = fetch(rec, bbox, start, end)
        except Exception as exc:  # one sensor's outage should not drop the others
            logger.warning("satellite fetch failed for %s: %s", rec.id, exc)
            continue
        if ds.sizes.get("time", 0) == 0:
            continue
        frames.append((len(used), ds))
        used.append(rec)
    if not frames:
        raise ValueError(
            f"no valid data for {[r.id for r in recs]} in the {days} days to {_iso(end)}"
        )
    base = frames[0][1]
    name = used[0].name
    lat, lon = base["lat"].values, base["lon"].values
    best = np.full((lat.size, lon.size), np.nan, dtype=np.float32)
    best_t = np.full((lat.size, lon.size), np.datetime64("NaT"), dtype="datetime64[ns]")
    source = np.full((lat.size, lon.size), -1, dtype=np.int8)
    for k, ds in frames:
        da = ds[name]
        if not (
            np.array_equal(da["lat"].values, lat)
            and np.array_equal(da["lon"].values, lon)
        ):
            # Same nominal grid with a different extent or float noise: match pixels to the nearest centre.
            dlat = float(np.abs(np.diff(lat)).mean()) if lat.size > 1 else 0.01
            da = da.reindex(lat=lat, lon=lon, method="nearest", tolerance=dlat / 2)
        for ti in range(da.sizes["time"]):
            t = _naive64(da["time"].values[ti])
            v = da.isel(time=ti).values
            newer = np.isfinite(v) & (np.isnat(best_t) | (best_t < t))
            best[newer] = v[newer]
            best_t[newer] = t
            source[newer] = k
    age = (
        (_naive64(end) - best_t).astype("timedelta64[s]").astype(np.float64) / 86400.0
    ).astype(np.float32)
    age[np.isnat(best_t)] = np.nan
    out = xr.Dataset(
        {
            "value": (
                ("lat", "lon"),
                best,
                {"units": base[name].attrs.get("units", ""), "long_name": name},
            ),
            "age_days": (
                ("lat", "lon"),
                age,
                {"units": "days", "long_name": "age of the pixel's value at `end`"},
            ),
            "product_index": (
                ("lat", "lon"),
                source,
                {"long_name": "index into the products attribute; -1 where none"},
            ),
        },
        coords={"lat": lat, "lon": lon},
        attrs={
            "quantity": name,
            "products": ",".join(r.id for r in used),
            "attribution": "; ".join(sorted({r.attribution for r in used})),
            "window_days": days,
            "end": _iso(end),
        },
    )
    return out


def fetch_range(
    product_id: str | Product,
    bbox: list[float],
    start: datetime,
    end: datetime,
    chunk_days: int = 10,
) -> xr.Dataset:
    """`fetch` over a long window in chunks of `chunk_days`, so each ERDDAP response stays small (the servers'
    proxies refuse long requests); the chunks are joined on time.

    The product's time range is looked up once, and the window is clamped to it (the near-real-time sectors keep
    only a few months). A chunk that still fails after its retries is logged and skipped, so one bad request costs
    those days rather than the whole series. Raises only when the time range itself cannot be read.
    """
    product_id = product(product_id)
    last = latest_time(product_id)
    first = first_time(product_id) if last is not None else None
    t0 = max(_utc(start), first) if first is not None else _utc(start)
    t1 = min(_utc(end), last) if last is not None else _utc(end)
    parts = []
    while last is not None and t0 <= t1:
        t_end = min(t1, t0 + pd.Timedelta(days=chunk_days) - pd.Timedelta(seconds=1))
        try:
            ds = _fetch_window(
                product_id, bbox, t0.to_pydatetime(), t_end.to_pydatetime(), last
            )
        except Exception as exc:
            logger.warning(
                "satellite chunk skipped for %s, %s to %s: %s",
                product_id.id,
                _iso(t0),
                _iso(t_end),
                exc,
            )
        else:
            if ds.sizes.get("time", 0):
                parts.append(ds)
        t0 = t_end + pd.Timedelta(seconds=1)
    if not parts:
        return _fetch_window(
            product_id,
            bbox,
            _utc(end).to_pydatetime(),
            _utc(start).to_pydatetime(),
            None,
        )  # empty
    out = xr.concat(parts, dim="time") if len(parts) > 1 else parts[0]
    _, keep = np.unique(out["time"].values, return_index=True)
    return out.isel(time=np.sort(keep))


def composite_series(
    product_ids: list[str | Product],
    bbox: list[float],
    frame_ends: list[datetime],
    days: int = 7,
) -> xr.Dataset:
    """`composite` at each of `frame_ends` (ascending), from one fetch per product: for every frame, each pixel's
    most recent valid value across the products within `days` before the frame's end, with its age in days.

    Returns a Dataset with `value` and `age_days` (time, lat, lon; NaN where no pixel was valid within the window),
    `time` being the frame ends, on the first available product's grid. Sensors that fail are skipped, as in
    `composite`; a frame with no valid pixel is all NaN rather than an error.
    """
    if not frame_ends:
        raise ValueError("no frame ends given")
    ends = [_utc(t) for t in frame_ends]
    if any(b <= a for a, b in zip(ends, ends[1:])):
        raise ValueError("frame_ends must be strictly ascending")
    start = ends[0] - pd.Timedelta(days=days)
    slices: list[tuple[np.datetime64, int, np.ndarray]] = []
    recs = [product(p) for p in product_ids]
    used: list[Product] = []
    lat = lon = None
    name = recs[0].name
    units = ""
    for rec in recs:
        try:
            ds = fetch_range(rec, bbox, start.to_pydatetime(), ends[-1].to_pydatetime())
        except Exception as exc:  # one sensor's outage should not drop the others
            logger.warning("satellite fetch failed for %s: %s", rec.id, exc)
            continue
        if ds.sizes.get("time", 0) == 0:
            continue
        da = ds[rec.name]
        if lat is None or lon is None:
            lat, lon = da["lat"].values, da["lon"].values
            units = da.attrs.get("units", "")
        elif not (
            np.array_equal(da["lat"].values, lat)
            and np.array_equal(da["lon"].values, lon)
        ):
            dlat = float(np.abs(np.diff(lat)).mean()) if lat.size > 1 else 0.01
            da = da.reindex(lat=lat, lon=lon, method="nearest", tolerance=dlat / 2)
        k = len(used)
        used.append(rec)
        for ti in range(da.sizes["time"]):
            slices.append((_naive64(da["time"].values[ti]), k, da.isel(time=ti).values))
    if lat is None or lon is None:
        raise ValueError(
            f"no valid data for {[r.id for r in recs]} between {_iso(start)} and {_iso(ends[-1])}"
        )
    slices.sort(key=lambda item: (item[0], item[1]))
    shape = (lat.size, lon.size)
    best = np.full(shape, np.nan, dtype=np.float32)
    best_t = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    values = np.full((len(ends),) + shape, np.nan, dtype=np.float32)
    ages = np.full((len(ends),) + shape, np.nan, dtype=np.float32)
    window = np.timedelta64(days * 86400, "s")
    i = 0
    for f, end in enumerate(ends):
        t_end = _naive64(end)
        while i < len(slices) and slices[i][0] <= t_end:
            t, _, v = slices[i]
            newer = np.isfinite(v) & (np.isnat(best_t) | (best_t <= t))
            best[newer] = v[newer]
            best_t[newer] = t
            i += 1
        age = t_end - best_t
        ok = ~np.isnat(best_t) & (age <= window)
        values[f][ok] = best[ok]
        ages[f][ok] = (
            age[ok].astype("timedelta64[s]").astype(np.float64) / 86400.0
        ).astype(np.float32)
    times = pd.DatetimeIndex([e.tz_localize(None) for e in ends])
    return xr.Dataset(
        {
            "value": (
                ("time", "lat", "lon"),
                values,
                {"units": units, "long_name": name},
            ),
            "age_days": (
                ("time", "lat", "lon"),
                ages,
                {
                    "units": "days",
                    "long_name": "age of the pixel's value at the frame's end",
                },
            ),
        },
        coords={"time": times, "lat": lat, "lon": lon},
        attrs={
            "quantity": name,
            "products": ",".join(r.id for r in used),
            "attribution": "; ".join(sorted({r.attribution for r in used})),
            "window_days": days,
        },
    )


def mask_coast(ds: xr.Dataset, pixels: int = 1, var: str = "value") -> xr.Dataset:
    """Drop `pixels` of water along the shore, where land adjacency biases ocean colour.

    Land is taken as pixels never valid in the field (the products already mask land), so the band follows the
    coast the product itself draws.
    """
    from scipy.ndimage import binary_erosion

    if pixels <= 0:
        return ds
    water = np.isfinite(ds[var].values)
    if water.ndim == 3:  # a series: each frame on its own
        keep = np.stack(
            [binary_erosion(w, iterations=pixels, border_value=1) for w in water]
        )
    else:
        keep = binary_erosion(water, iterations=pixels, border_value=1)
    out = ds.copy()
    for name in out.data_vars:
        if out[name].dims == ds[var].dims:
            arr = out[name].values.copy()
            if np.issubdtype(arr.dtype, np.floating):
                arr[~keep] = np.nan
            else:
                arr[~keep] = -1
            out[name] = (out[name].dims, arr, out[name].attrs)
    out.attrs["coast_mask_pixels"] = pixels
    return out


# ---------------------------------------------------------------------------------------------
# Service cache: one Zarr store per request, pruned by age.


def cache_key(
    product_ids: list[str | Product],
    bbox: list[float],
    end: datetime,
    days: int,
    coast_pixels: int,
) -> str:
    """Deterministic store id for a composite (the end time is rounded to the hour, so repeated requests share)."""
    hour = pd.Timestamp(end).floor("h")
    ids = ",".join(product(p).id for p in product_ids)
    raw = f"{ids}|{','.join(f'{v:.4f}' for v in bbox)}|{hour}|{days}|{coast_pixels}"
    return "sat_" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def prune_cache(cache_dir: str, max_age_days: float) -> int:
    """Delete satellite stores older than `max_age_days`; returns how many were removed."""
    if not os.path.isdir(cache_dir):
        return 0
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for entry in os.listdir(cache_dir):
        path = os.path.join(cache_dir, entry)
        if entry.startswith("sat_") and os.path.getmtime(path) < cutoff:
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
            removed += 1
    return removed
