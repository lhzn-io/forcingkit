"""Build a store from the stores already on disk, reading upstream only the hours they lack.

Stores are keyed on the exact request, so a request that differs in start, length or box from
every earlier one used to be built from upstream in full, even when earlier stores held most or
all of it. Here a request is still built as its own store under its own id, but hour by hour from
two sources: an hour that existing stores cover on the whole request grid is copied from them,
and only the remaining hours are read upstream, in runs of consecutive hours. Each store built
this way is a source for later requests.

The layer is the same for every kind of store it serves; a `Kind` holds what differs by
provider:

- which stores may serve as sources (schema, source, settings that change the content);
- the request's grid, and a stored hour's interchangeability with a new read (NECOFS: an archive
  hour always, a forecast hour only from a store built the same UTC day; HRRR: always, since a
  one-hour forecast is final once published; NWPS: only a record from the cycle a new read
  would use);
- how to read a run of hours upstream, and the static fields to recompute after assembly
  (NECOFS z levels from the deepest point in the box; the NWPS wet mask as the union of its
  pieces).

Sources must share the request's grid points (lattice coincidence, within AXIS_TOLERANCE_DEG):
callers that snap boxes to the grid get reuse, others are built from upstream as before. An hour
that stores cover only in part is read upstream in full, since an upstream read costs about the
same for a part of the box as for all of it. A source that cannot be read as indexed (removed or
rewritten during the build) abandons the derived build for a full one; an upstream failure is an
error, as in a full build. FORCINGKIT_REUSE_STORES=0 turns the layer off.
"""

import inspect
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from typing import Any, Generator, Optional, Sequence

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from forcingkit import settings
from forcingkit.zarr_stream import StreamingZarrWriter

logger = logging.getLogger(__name__)

AXIS_TOLERANCE_DEG = 1e-6
HOUR = pd.Timedelta(hours=1)

# Attributes the writer or this module sets on every store; never carried over from a source.
_OWN_ATTRS = ("complete", "records", "derived_from", "upstream_hours", "copied_hours")


class SourceError(RuntimeError):
    """A source store could not be read as indexed: removed or rewritten during the build."""


# ---------------------------------------------------------------------------------------------
# Index of the stores on disk
# ---------------------------------------------------------------------------------------------


@dataclass
class Extent:
    """What the index knows about one finished store, from its consolidated metadata."""

    path: str
    id: str
    version: str  # .zmetadata mtime_ns, as stac.store_version gives it
    built: pd.Timestamp  # UTC, naive
    attrs: dict
    dims: dict[str, tuple[str, ...]]
    var_attrs: dict[str, dict]
    first: pd.Timestamp
    records: int
    _coords: Optional[dict] = field(default=None, repr=False)

    @property
    def last(self) -> pd.Timestamp:
        return self.first + (self.records - 1) * HOUR

    def time_index(self, t: pd.Timestamp) -> Optional[int]:
        i = (t - self.first) / HOUR
        if i != int(i) or not 0 <= i < self.records:
            return None
        return int(i)

    def coords(self) -> dict[str, np.ndarray]:
        if self._coords is None:
            group = _open(self.path)
            try:
                self._coords = {
                    name: np.asarray(group[name][:], dtype=np.float64)
                    for name in ("lat", "lon", "z")
                    if name in self.dims
                }
            except Exception as e:
                raise SourceError(f"{self.path}: cannot read coordinates: {e}") from e
        return self._coords


def _open(path: str):
    try:
        return zarr.open_group(path, mode="r", zarr_format=2)
    except Exception as e:
        raise SourceError(f"{path}: cannot open: {e}") from e


def _read_extent(path: str, mtime_ns: int) -> Optional[Extent]:
    with open(os.path.join(path, ".zmetadata")) as f:
        meta = json.load(f)["metadata"]
    attrs = meta.get(".zattrs", {})
    if not attrs.get("complete"):
        return None
    units = meta.get("time/.zattrs", {}).get("units", "")
    if not units.startswith("seconds since "):
        return None
    records = int(attrs.get("records") or meta["time/.zarray"]["shape"][0])
    dims, var_attrs = {}, {}
    for key, value in meta.items():
        if key.endswith("/.zattrs"):
            name = key[: -len("/.zattrs")]
            dims[name] = tuple(value.get("_ARRAY_DIMENSIONS", ()))
            var_attrs[name] = {
                k: v
                for k, v in value.items()
                if not k.startswith("_") and k != "coordinates"
            }
    name = os.path.basename(path)
    return Extent(
        path=path,
        id=name[: -len(".zarr")],
        version=str(mtime_ns),
        built=pd.Timestamp(mtime_ns, unit="ns"),
        attrs=attrs,
        dims=dims,
        var_attrs=var_attrs,
        first=pd.Timestamp(units[len("seconds since ") :]),
        records=records,
    )


_INDEX: dict[str, tuple[int, Optional[Extent]]] = {}
_INDEX_LOCK = threading.Lock()


def _version(path: str) -> Optional[int]:
    try:
        return os.stat(os.path.join(path, ".zmetadata")).st_mtime_ns
    except OSError:
        return None


def scan(directory: str, prefix: str) -> list[Extent]:
    """Finished stores named `<prefix>_*.zarr` in `directory`. Each store's metadata is read once
    per version and kept in a module index; a store in progress (`.partial`) is never listed."""
    try:
        entries = list(os.scandir(directory))
    except OSError:
        return []
    found = []
    for entry in entries:
        if not (entry.name.startswith(prefix + "_") and entry.name.endswith(".zarr")):
            continue
        mtime = _version(entry.path)
        if mtime is None:
            continue
        with _INDEX_LOCK:
            cached = _INDEX.get(entry.path)
        if cached is not None and cached[0] == mtime:
            extent = cached[1]
        else:
            try:
                extent = _read_extent(entry.path, mtime)
            except Exception as e:
                logger.debug(f"store_reuse: skipping {entry.path}: {e}")
                extent = None
            with _INDEX_LOCK:
                _INDEX[entry.path] = (mtime, extent)
        if extent is not None:
            found.append(extent)
    return found


# ---------------------------------------------------------------------------------------------
# Grid alignment and the hour plan
# ---------------------------------------------------------------------------------------------


def align(
    req: np.ndarray, src: np.ndarray, tol: float = AXIS_TOLERANCE_DEG
) -> Optional[tuple[slice, slice]]:
    """(request slice, source slice) of the points a regular ascending source axis shares with
    a regular ascending request axis, or None when they share none or lie on different grids."""
    req, src = np.asarray(req, dtype=np.float64), np.asarray(src, dtype=np.float64)
    if req.size == 0 or src.size == 0:
        return None
    if req.size > 1:
        step = (req[-1] - req[0]) / (req.size - 1)
    elif src.size > 1:
        step = (src[-1] - src[0]) / (src.size - 1)
    else:
        return (slice(0, 1), slice(0, 1)) if abs(req[0] - src[0]) <= tol else None
    if src.size > 1:
        src_step = (src[-1] - src[0]) / (src.size - 1)
        if abs(src_step - step) * max(src.size, req.size) > tol:
            return None
    k = (src[0] - req[0]) / step
    kr = int(round(k))
    if abs(k - kr) * step > tol:
        return None
    lo, hi = max(0, kr), min(req.size, kr + src.size)
    if lo >= hi:
        return None
    dst, s = slice(lo, hi), slice(lo - kr, hi - kr)
    if np.max(np.abs(req[dst] - src[s])) > tol:
        return None
    return dst, s


@dataclass
class Source:
    """A store aligned with the request grid: where its points land (dst) and come from (src)."""

    extent: Extent
    dst: tuple[slice, slice]  # (lat, lon) in the request grid
    src: tuple[slice, slice]  # (lat, lon) in the store

    @property
    def cells(self) -> int:
        return (self.dst[0].stop - self.dst[0].start) * (
            self.dst[1].stop - self.dst[1].start
        )


@dataclass
class HourPlan:
    """One record: copied from `pieces` (time index in each), or read upstream (None)."""

    time: pd.Timestamp
    pieces: Optional[list[tuple[Source, int]]]


def plan_hours(kind: "Kind", req: "Request", axes: dict, sources: list[Source]):
    """For each record time, the sources that together cover the whole request grid at that
    hour (largest overlap first, newest on ties), or None when they do not: that hour is read
    upstream."""
    shape = (len(axes["lat"]), len(axes["lon"]))
    order = sorted(sources, key=lambda s: (-s.cells, -s.extent.built.value))
    plan = []
    for t in req.times:
        covered = np.zeros(shape, dtype=bool)
        pieces = []
        for s in order:
            ti = s.extent.time_index(t)
            if ti is None or not kind.hour_ok(s.extent, ti, t, req):
                continue
            if covered[s.dst].all():
                continue
            covered[s.dst] = True
            pieces.append((s, ti))
            if covered.all():
                break
        plan.append(HourPlan(t, pieces if covered.all() else None))
    return plan


# ---------------------------------------------------------------------------------------------
# Kinds of store
# ---------------------------------------------------------------------------------------------


@dataclass
class Request:
    """A request as the layer sees it: the box, the store's record times and the kind's own
    settings."""

    bbox: list[float]
    times: pd.DatetimeIndex
    params: dict


def _plain(attrs: dict) -> dict:
    return {k: v for k, v in attrs.items() if k not in _OWN_ATTRS}


def _naive_utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    if t.tzinfo is not None:
        t = t.tz_convert("UTC").tz_localize(None)
    return t


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC").tz_localize(None)


def _expand(bbox, dx: float, dy: float) -> Optional[tuple[float, ...]]:
    try:
        b = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if len(b) != 4:
        return None
    return (b[0] - dx, b[1] - dy, b[2] + dx, b[3] + dy)


class Kind:
    """What differs by provider. Subclasses set the class attributes and override the hooks."""

    prefix: str = ""
    record_dims: dict[str, tuple[str, ...]] = {}
    record_attrs: dict[str, dict] = {}
    # Static fields assembled as the union (logical or) of every piece and upstream run.
    union_statics: tuple[str, ...] = ()

    def matches(self, e: Extent, req: Request) -> bool:
        raise NotImplementedError

    def footprint(self, e: Extent) -> Optional[tuple[float, ...]]:
        """The store's approximate (min_lon, min_lat, max_lon, max_lat), for a quick test."""
        raise NotImplementedError

    def request_axes(self, req: Request, extents: list[Extent]) -> Optional[dict]:
        raise NotImplementedError

    def hour_ok(self, e: Extent, ti: int, t: pd.Timestamp, req: Request) -> bool:
        return True

    def fetch_run(
        self, req: Request, times: pd.DatetimeIndex, report: dict
    ) -> Generator[tuple, None, None]:
        raise NotImplementedError

    def make_static(
        self, req: Request, axes: dict, arrays: dict, template: Extent
    ) -> xr.Dataset:
        """The static Dataset from fields assembled from sources (default: lat, lon and the
        (lat, lon) fields, with the template store's variable attributes)."""
        coords = {
            d: (d, axes[d], dict(template.var_attrs.get(d, {}))) for d in ("lat", "lon")
        }
        data = {
            name: (("lat", "lon"), a, dict(template.var_attrs.get(name, {})))
            for name, a in arrays.items()
        }
        return xr.Dataset(data, coords=coords)

    def check_static(self, writer_static: xr.Dataset, fetched: xr.Dataset) -> None:
        """Raise SourceError when an upstream run's static disagrees with the store's."""

    def store_attrs(
        self, template: dict, req: Request, origins: list, report: dict
    ) -> dict:
        raise NotImplementedError

    def static_names(self, e: Extent) -> list[str]:
        return [
            name
            for name, d in e.dims.items()
            if d == ("lat", "lon") and name not in self.record_dims
        ]


def _accepts(func, name: str) -> bool:
    params = inspect.signature(func).parameters
    return name in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


class NecofsOcean(Kind):
    """NECOFS GOM7 parent-ocean stores (`obc_`, schema z-v3). Records are interpolated point by
    point from the mesh, so a grid point holds the same values in any box that contains it; z
    levels are counted from the surface, and only their number depends on the deepest point."""

    prefix = "obc"
    source = "forcingkit.fetchers.necofs"

    def __init__(self):
        from forcingkit.fetchers import necofs

        self.necofs = necofs
        self.record_dims = necofs.PARENT_RECORD_DIMS
        self.record_attrs = {
            k: {"units": u, "standard_name": sn}
            for k, (u, sn) in necofs.PARENT_UNITS.items()
        }

    def matches(self, e, req):
        a = e.attrs
        if a.get("schema") != self.necofs.OBC_SCHEMA or a.get("source") != self.source:
            return False
        if not set(self.record_dims) <= set(e.dims):
            return False  # written before the donor gained a field (w)
        try:
            if float(a.get("vertical_spacing_m")) != float(
                req.params["vertical_spacing_m"]
            ):
                return False
            bands = a.get("z_bands")
            bands = self.necofs.normalize_z_bands(json.loads(bands) if bands else None)
        except (TypeError, ValueError):
            return False
        return bands == req.params["z_bands"]

    def footprint(self, e):
        pad = float(e.attrs.get("pad_cells", 0)) * self.necofs.PARENT_SPACING_DEG
        return _expand(e.attrs.get("requested_bbox"), pad, pad)

    def request_axes(self, req, extents):
        lon, lat = self.necofs.parent_axes(req.bbox, req.params["pad_cells"])
        return {"lat": lat, "lon": lon}

    def hour_ok(self, e, ti, t, req):
        # NECOFS's rolling forecast is reissued daily and its archive replaces it later: an hour
        # within VOLUME_FORECAST_REACH_H of the store's build may have come from that day's
        # forecast, and is reused only on the same UTC day.
        from forcingkit.dispatcher import VOLUME_FORECAST_REACH_H

        if t <= e.built - pd.Timedelta(hours=VOLUME_FORECAST_REACH_H):
            return True
        return e.built.normalize() == _utc_now().normalize()

    def fetch_run(self, req, times, report):
        p = req.params
        iter_parent = self.necofs.iter_parent
        kwargs: dict[str, Any] = {}
        if p["z_bands"]:
            kwargs["z_bands"] = p["z_bands"]
        if _accepts(iter_parent, "upstream"):
            kwargs["upstream"] = report.setdefault("upstream", [])
        return iter_parent(
            times[0].strftime("%Y-%m-%dT%H:%M:%S"),
            len(times),
            req.bbox,
            p["pad_cells"],
            p["vertical_spacing_m"],
            **kwargs,
        )

    def make_static(self, req, axes, arrays, template):
        h = np.asarray(arrays["h"], dtype=np.float64)
        if not np.any(np.isfinite(h)):
            raise ValueError(f"No NECOFS ocean inside {req.bbox}")
        centres, faces = self.necofs.z_levels_for_bands(
            float(np.nanmax(h)), req.params["z_bands"], req.params["vertical_spacing_m"]
        )
        return self.necofs._parent_static(
            axes["lon"], axes["lat"], centres, faces, h, {}
        )

    def check_static(self, writer_static, fetched):
        a, b = writer_static["z"].values, fetched["z"].values
        if a.shape != b.shape or np.max(np.abs(a - b), initial=0.0) > 1e-9:
            raise SourceError("an upstream run's z levels differ from the store's")

    def static_names(self, e):
        return ["h"]

    def store_attrs(self, template, req, origins, report):
        from forcingkit.fetchers.necofs_slabs import upstream_attrs

        p = req.params
        attrs = {
            k: v
            for k, v in _plain(template).items()
            if not k.startswith("upstream") and k != "z_bands"
        }
        attrs.update(
            source=self.source,
            schema=self.necofs.OBC_SCHEMA,
            w_source=self.necofs.W_SOURCE,
            duration_hours=len(req.times),
            sponge_cells=p["sponge_cells"],
            pad_cells=p["pad_cells"],
            vertical_spacing_m=p["vertical_spacing_m"],
            requested_bbox=list(req.bbox),
            **self.necofs._z_bands_attr(p["z_bands"]),
        )
        # The files read upstream for this store, and those its sources cite.
        entries = list(report.get("upstream", []))
        for e in {id(o[1]): o[1] for o in origins if o[0] == "copy"}.values():
            try:
                entries.extend(json.loads(e.attrs.get("upstream") or "[]"))
            except (TypeError, ValueError):
                pass
        unique = list({json.dumps(x, sort_keys=True): x for x in entries if x}.values())
        if unique:
            attrs.update(upstream_attrs(unique))
        return attrs


class HrrrAtmosphere(Kind):
    """HRRR prescribed-atmosphere stores (`atm_`, schema hrrr-atm-v1). The regridder
    triangulates the native points near the box, so a point can differ from a new build by
    float32 rounding where two triangulations split a cell differently."""

    prefix = "atm"

    def __init__(self):
        from forcingkit.fetchers import hrrr_atmosphere

        self.hrrr = hrrr_atmosphere
        self.record_dims = hrrr_atmosphere.RECORD_DIMS
        self.record_attrs = {
            k: {"units": u, "standard_name": sn}
            for k, (u, sn) in hrrr_atmosphere.UNITS.items()
        }

    def matches(self, e, req):
        a = e.attrs
        if a.get("schema") != self.hrrr.HRRR_ATM_SCHEMA:
            return False
        if not set(self.record_dims) <= set(e.dims):
            return False
        try:
            return (
                abs(float(a.get("resolution_deg")) - req.params["resolution_deg"])
                < 1e-12
            )
        except (TypeError, ValueError):
            return False

    def footprint(self, e):
        m = float(e.attrs.get("margin_deg", 0.0))
        return _expand(e.attrs.get("requested_bbox"), m, m)

    def request_axes(self, req, extents):
        lon, lat = self.hrrr.target_axes(
            req.bbox, req.params["resolution_deg"], req.params["margin_deg"]
        )
        return {"lat": lat, "lon": lon}

    def fetch_run(self, req, times, report):
        p = req.params
        return self.hrrr.iter_atmosphere_records(
            times[0],
            times[-1],
            req.bbox,
            resolution_deg=p["resolution_deg"],
            margin_deg=p["margin_deg"],
            start_time=p["start"],
        )

    def static_names(self, e):
        return []

    def store_attrs(self, template, req, origins, report):
        p = req.params
        attrs = _plain(template)
        attrs.update(
            schema=self.hrrr.HRRR_ATM_SCHEMA,
            requested_bbox=list(req.bbox),
            resolution_deg=p["resolution_deg"],
            margin_deg=p["margin_deg"],
            start_time=p["start"].strftime("%Y-%m-%dT%H:%M:%S"),
            first_cycle=self.hrrr.cycle_for_valid_time(req.times[0]).strftime(
                "%Y-%m-%dT%HZ"
            ),
            last_cycle=self.hrrr.cycle_for_valid_time(req.times[-1] + HOUR).strftime(
                "%Y-%m-%dT%HZ"
            ),
        )
        return attrs


class NwpsWaves(Kind):
    """NWPS surface-wave stores (`wav_`, schema nwps-waves-v1). Records are the office grid
    cropped to the box, never regridded, so a grid point's values are the same in any crop; a
    stored record is reused only when it comes from the cycle a new read would use for that hour
    (`nwps.expected_cycle`). The wet mask is the union of the pieces' masks, so it can mark a
    cell wet that a new build would not (a cell wet only in a step of a cycle a source used for
    other hours)."""

    prefix = "wav"
    union_statics = ("wet",)

    def __init__(self):
        from forcingkit.fetchers import nwps

        self.nwps = nwps
        self.record_dims = nwps.RECORD_DIMS
        self.record_attrs = nwps.RECORD_ATTRS

    def matches(self, e, req):
        a = e.attrs
        if a.get("schema") != self.nwps.NWPS_SCHEMA:
            return False
        if a.get("wfo") != req.params["wfo"] or a.get("grid") != req.params["grid"]:
            return False
        if not set(self.record_dims) <= set(e.dims):
            return False
        cycles = a.get("record_cycles")
        return isinstance(cycles, list) and len(cycles) == e.records

    def footprint(self, e):
        try:
            dx, dy = float(e.attrs["dx"]), float(e.attrs["dy"])
        except (KeyError, TypeError, ValueError):
            return None
        return _expand(e.attrs.get("requested_bbox"), 2 * dx, 2 * dy)

    def request_axes(self, req, extents):
        """The crop a new read would make (`nwps.crop_for`), taken from the grid points the
        stores hold: None unless they hold every grid point within the crop's bounds."""
        b = req.bbox
        out = {}
        for dim, lo, hi, attr in (("lon", b[0], b[2], "dx"), ("lat", b[1], b[3], "dy")):
            try:
                steps = np.array([float(e.attrs[attr]) for e in extents])
            except (KeyError, TypeError, ValueError):
                return None
            if not np.all(np.isfinite(steps)) or steps.min() <= 0:
                return None
            if steps.max() - steps.min() > 1e-9:
                return None  # not one grid
            step = float(steps[0])
            known = np.unique(np.concatenate([e.coords()[dim] for e in extents]))
            a, z = self.nwps.crop_bounds(lo, hi, step)
            inside = known[(known >= a) & (known <= z)]
            if inside.size == 0:
                return None
            if int(round((inside[-1] - inside[0]) / step)) + 1 != inside.size:
                return None  # a point of the crop is in no store
            if inside[0] - step >= a or inside[-1] + step <= z:
                return None  # the crop runs on past the stores' points
            out[dim] = inside
        return out

    def hour_ok(self, e, ti, t, req):
        expected = self.nwps.expected_cycle(t, req.params["latest"])
        return e.attrs["record_cycles"][ti] == expected.strftime("%Y-%m-%dT%HZ")

    def fetch_run(self, req, times, report):
        p = req.params
        return self.nwps.iter_wave_records(
            times,
            req.bbox,
            wfo=p["wfo"],
            grid=p["grid"],
            latest_cycle=p["latest"],
            start_time=p["start"],
        )

    def store_attrs(self, template, req, origins, report):
        p = req.params
        # Each origin's attrs (a source store's, or an upstream run's static) list the cycle of
        # every record it holds.
        cycles = [o[1].attrs["record_cycles"][o[2]] for o in origins]
        used = sorted(set(cycles))
        names = {
            self.nwps.file_name(p["wfo"], p["grid"], pd.Timestamp(c[:-1] + ":00"))
            for c in used
        }
        urls = set()
        for o in origins:
            for url in o[1].attrs.get("source_urls", []) or []:
                if url.rsplit("/", 1)[-1] in names:
                    urls.add(url)
        origins_sorted = sorted(urls)
        attrs = _plain(template)
        attrs.update(
            schema=self.nwps.NWPS_SCHEMA,
            requested_bbox=list(req.bbox),
            start_time=p["start"].strftime("%Y-%m-%dT%H:%M:%S"),
            first_cycle=used[0],
            last_cycle=used[-1],
            record_cycles=cycles,
            source_urls=origins_sorted,
            files_from_archive=sum(
                not u.startswith("https://") for u in origins_sorted
            ),
            files_from_nomads=sum(u.startswith("https://") for u in origins_sorted),
        )
        return attrs


KINDS: dict[str, type[Kind]] = {
    "ocean": NecofsOcean,
    "atmosphere": HrrrAtmosphere,
    "waves": NwpsWaves,
}


# ---------------------------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------------------------


def _overlaps(a: Sequence[float], b: Sequence[float]) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def build(kind: Kind, req: Request, zarr_path: str) -> Optional[str]:
    """Write the store for `req` at `zarr_path` from the stores beside it and upstream runs for
    the hours they lack. Returns the path, or None when no hour can be copied (or reuse is off,
    or a source changed mid-build): the caller then builds in full, as before. An upstream
    failure raises, as a full build would."""
    if not settings.reuse_stores():
        return None
    directory = os.path.dirname(os.path.abspath(zarr_path))
    target = os.path.abspath(zarr_path)
    t0, t1 = req.times[0], req.times[-1]
    candidates = []
    for e in scan(directory, kind.prefix):
        if os.path.abspath(e.path) == target or e.last < t0 or e.first > t1:
            continue
        if not kind.matches(e, req):
            continue
        box = kind.footprint(e)
        if box is None or not _overlaps(box, req.bbox):
            continue
        candidates.append(e)
    if not candidates:
        return None
    try:
        axes = kind.request_axes(req, candidates)
        if axes is None:
            return None
        sources = []
        for e in candidates:
            c = e.coords()
            lat, lon = align(axes["lat"], c["lat"]), align(axes["lon"], c["lon"])
            if lat is not None and lon is not None:
                sources.append(Source(e, (lat[0], lon[0]), (lat[1], lon[1])))
        plan = plan_hours(kind, req, axes, sources)
    except Exception as e:  # planning only reads; any failure means a full build
        logger.warning(f"store_reuse: {e}; building {target} in full")
        return None
    copied = sum(p.pieces is not None for p in plan)
    if copied == 0:
        return None
    try:
        return _build_from_plan(kind, req, zarr_path, axes, plan)
    except SourceError as e:
        logger.warning(f"store_reuse: {e}; building {target} in full")
        return None


def _z_map(dst_z: np.ndarray, src_z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices of the levels the store and a source share, matched by depth."""
    dst, src = [], []
    for i, z in enumerate(dst_z):
        j = np.flatnonzero(np.abs(src_z - z) <= 1e-6)
        if j.size:
            dst.append(i)
            src.append(int(j[0]))
    return np.array(dst, dtype=np.int64), np.array(src, dtype=np.int64)


class _Copier:
    """Reads pieces from sources, keeping each source's group, static fields and z map."""

    def __init__(self, kind: Kind, axes: dict):
        self.kind = kind
        self.axes = axes
        self.groups: dict[str, Any] = {}
        self.statics: dict[tuple[str, str], np.ndarray] = {}
        self.zmaps: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def group(self, e: Extent):
        if e.path not in self.groups:
            self.groups[e.path] = _open(e.path)
        return self.groups[e.path]

    def read(self, e: Extent, name: str, index) -> np.ndarray:
        try:
            return np.asarray(self.group(e)[name][index])
        except SourceError:
            raise
        except Exception as err:
            raise SourceError(f"{e.path}: cannot read {name}: {err}") from err

    def static(self, e: Extent, name: str) -> np.ndarray:
        key = (e.path, name)
        if key not in self.statics:
            self.statics[key] = self.read(e, name, slice(None))
        return self.statics[key]

    def static_arrays(self, pieces, names) -> dict[str, np.ndarray]:
        shape = (len(self.axes["lat"]), len(self.axes["lon"]))
        out = {}
        for name in names:
            first = self.static(pieces[0][0].extent, name)
            fill = np.nan if first.dtype.kind == "f" else 0
            a = np.full(shape, fill, dtype=first.dtype)
            for s, _ in pieces:
                a[s.dst] = self.static(s.extent, name)[s.src]
            out[name] = a
        return out

    def record(self, pieces, z: Optional[np.ndarray]) -> dict[str, np.ndarray]:
        sizes = {"lat": len(self.axes["lat"]), "lon": len(self.axes["lon"])}
        sizes["z"] = 0 if z is None else len(z)
        out = {}
        for name, dims in self.kind.record_dims.items():
            if dims == ():
                s, ti = pieces[0]
                out[name] = self.read(s.extent, name, ti)
                continue
            shape = tuple(sizes[d] for d in dims)
            a = np.full(shape, np.nan, dtype=np.float32)
            for s, ti in pieces:
                if dims[0] == "z":
                    assert z is not None, "a record with z needs the store's levels"
                    if s.extent.path not in self.zmaps:
                        self.zmaps[s.extent.path] = _z_map(z, s.extent.coords()["z"])
                    dz, sz = self.zmaps[s.extent.path]
                    block = self.read(s.extent, name, (ti, slice(None)) + s.src)
                    a[(dz,) + s.dst] = block[sz]
                else:
                    a[s.dst] = self.read(s.extent, name, (ti,) + s.src)
            out[name] = a
        return out


def _same_axes(static: xr.Dataset, axes: dict) -> bool:
    for d in ("lat", "lon"):
        a, b = np.asarray(static[d].values, dtype=np.float64), axes[d]
        if (
            a.shape != b.shape
            or np.max(np.abs(a - b), initial=0.0) > AXIS_TOLERANCE_DEG
        ):
            return False
    return True


def _build_from_plan(
    kind: Kind, req: Request, zarr_path: str, axes: dict, plan: list[HourPlan]
) -> str:
    copier = _Copier(kind, axes)
    report: dict[str, Any] = {}
    writer: Optional[StreamingZarrWriter] = None
    template: dict = {}
    origins: list[
        tuple
    ] = []  # per record: ("copy", extent, ti) or ("fetch", static, k)
    used: dict[str, list] = {}  # source path -> [extent, hours]
    union: dict[str, np.ndarray] = {}
    upstream_hours = 0
    runs = 0

    def unite(name: str, values: np.ndarray, region=None) -> None:
        if name not in union:
            union[name] = np.zeros((len(axes["lat"]), len(axes["lon"])), dtype=bool)
        if region is None:
            union[name] |= np.asarray(values) > 0
        else:
            union[name][region] |= np.asarray(values) > 0

    try:
        i = 0
        while i < len(plan):
            hp = plan[i]
            if hp.pieces is None:
                j = i
                while j < len(plan) and plan[j].pieces is None:
                    j += 1
                run = pd.DatetimeIndex([p.time for p in plan[i:j]])
                gen = kind.fetch_run(req, run, report)
                try:
                    item = next(gen)
                    if item[0] != "static":
                        raise RuntimeError(
                            "upstream records arrived before the static fields"
                        )
                    static = item[1]
                    if not _same_axes(static, axes):
                        raise SourceError(
                            "an upstream run's grid differs from the stores'"
                        )
                    for name in kind.union_statics:
                        unite(name, static[name].values)
                    if writer is None:
                        template = dict(static.attrs)
                        writer = StreamingZarrWriter(
                            zarr_path,
                            static,
                            kind.record_dims,
                            expected_records=len(req.times),
                            record_attrs=kind.record_attrs,
                        )
                    else:
                        kind.check_static(writer.static, static)
                    for k, t in enumerate(run):
                        item = next(gen)
                        if item[0] != "record" or pd.Timestamp(item[1]) != t:
                            raise RuntimeError(
                                f"upstream gave the record at {item[1]}, not {t}"
                            )
                        writer.append(t, item[2])
                        origins.append(("fetch", static, k))
                finally:
                    gen.close()
                upstream_hours += len(run)
                runs += 1
                i = j
                continue

            if writer is None:
                e0 = hp.pieces[0][0].extent
                template = dict(e0.attrs)
                arrays = copier.static_arrays(hp.pieces, kind.static_names(e0))
                writer = StreamingZarrWriter(
                    zarr_path,
                    kind.make_static(req, axes, arrays, e0),
                    kind.record_dims,
                    expected_records=len(req.times),
                    record_attrs=kind.record_attrs,
                )
            z = writer.static["z"].values if "z" in writer.static.coords else None
            writer.append(hp.time, copier.record(hp.pieces, z))
            for s, ti in hp.pieces:
                used.setdefault(s.extent.path, [s.extent, 0])[1] += 1
                for name in kind.union_statics:
                    unite(name, copier.static(s.extent, name)[s.src], s.dst)
            origins.append(("copy", hp.pieces[0][0].extent, hp.pieces[0][1]))
            i += 1

        assert writer is not None
        for name, values in union.items():
            writer.update_static(name, values.astype(writer.static[name].dtype))
        copied = len(plan) - upstream_hours
        attrs = kind.store_attrs(template, req, origins, report)
        attrs.update(
            derived_from=json.dumps(
                [
                    {"id": e.id, "version": e.version, "hours": n}
                    for e, n in used.values()
                ]
            ),
            upstream_hours=upstream_hours,
            copied_hours=copied,
        )
        writer.attrs = attrs
        # A source rewritten while it was read may have mixed two builds.
        for e, _ in used.values():
            if str(_version(e.path)) != e.version:
                raise SourceError(f"{e.path} changed while it was read")
        path = writer.close()
    except Exception:
        if writer is not None:
            writer.abort()
        raise
    logger.info(
        f"Built {path} from {len(used)} stores: {copied} hours copied, "
        f"{upstream_hours} read upstream in {runs} runs"
    )
    return path


# ---------------------------------------------------------------------------------------------
# Entry points for the dispatchers
# ---------------------------------------------------------------------------------------------


def _on_the_hour(t) -> Optional[pd.Timestamp]:
    try:
        t = _naive_utc(t)
    except (TypeError, ValueError):
        return None
    return t if t == t.floor("h") else None


def build_ocean(
    zarr_path: str,
    start_date: str,
    duration_hours: int,
    bbox: list[float],
    pad_cells: int,
    vertical_spacing_m: float,
    z_bands,
    sponge_cells: int,
) -> Optional[str]:
    """`build` for a NECOFS parent-ocean request (dispatch_obc_request's arguments)."""
    t0 = _on_the_hour(start_date)
    if t0 is None or duration_hours < 1:
        return None
    kind = NecofsOcean()
    req = Request(
        list(bbox),
        pd.date_range(t0, periods=int(duration_hours), freq="1h"),
        {
            "pad_cells": int(pad_cells),
            "vertical_spacing_m": float(vertical_spacing_m),
            "z_bands": kind.necofs.normalize_z_bands(z_bands),
            "sponge_cells": sponge_cells,
        },
    )
    return build(kind, req, zarr_path)


def build_atmosphere(
    zarr_path: str,
    bbox: list[float],
    start_time: str,
    hours: int,
    resolution_deg: float,
    margin_deg: float,
) -> Optional[str]:
    """`build` for an HRRR atmosphere request: records from start - 1 h to start + hours + 1 h."""
    t0 = _on_the_hour(start_time)
    if t0 is None or hours < 1:
        return None
    req = Request(
        list(bbox),
        pd.date_range(t0 - HOUR, t0 + (hours + 1) * HOUR, freq="1h"),
        {
            "start": t0,
            "resolution_deg": float(resolution_deg),
            "margin_deg": float(margin_deg),
        },
    )
    return build(HrrrAtmosphere(), req, zarr_path)


def build_waves(
    zarr_path: str,
    bbox: list[float],
    start_time: str,
    hours: int,
    wfo: str,
    grid: str,
    latest_cycle=None,
) -> Optional[str]:
    """`build` for an NWPS waves request: records from start - 1 h to start + hours + 1 h, each
    from the cycle a new read would use under `latest_cycle`."""
    kind = NwpsWaves()
    nwps = kind.nwps
    t0 = _on_the_hour(start_time)
    if t0 is None or hours < 1:
        return None
    wfo, grid = nwps.check_wfo_grid(wfo, grid)
    times = nwps.record_times(t0, hours)
    latest = (
        nwps.newest_cycle(times[-1])
        if latest_cycle is None
        else pd.Timestamp(latest_cycle)
    )
    req = Request(
        list(bbox),
        times,
        {"start": t0, "wfo": wfo, "grid": grid, "latest": latest},
    )
    return build(kind, req, zarr_path)
