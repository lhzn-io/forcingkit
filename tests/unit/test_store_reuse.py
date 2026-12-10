"""Stores built from the stores already on disk (store_reuse): containment, overlap in time,
gaps, joint cover in space, the cases that must read upstream in full, and fallbacks. Fake
upstream readers record what they are asked for; no network."""

import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from forcingkit import dispatcher, settings, store_reuse
from forcingkit.fetchers import hrrr_atmosphere as ha
from forcingkit.fetchers import necofs, nwps

H = pd.Timedelta(hours=1)
EPOCH = pd.Timestamp("2026-06-01T00:00")
BOX = [-72.2, 41.2, -72.0, 41.3]


@pytest.fixture(autouse=True)
def _fresh_index():
    store_reuse._INDEX.clear()
    yield
    store_reuse._INDEX.clear()


def _attrs(path: str) -> dict:
    return dict(zarr.open_group(path, mode="r", zarr_format=2).attrs)


def _assert_same(a: str, b: str, names, exact: bool = False):
    with xr.open_zarr(a) as x, xr.open_zarr(b) as y:
        for d in ("time", "lat", "lon"):
            np.testing.assert_array_equal(x[d].values, y[d].values)
        if "z" in x.coords:
            np.testing.assert_array_equal(x["z"].values, y["z"].values)
        for name in names:
            u, v = x[name].values, y[name].values
            if exact:
                np.testing.assert_array_equal(u, v)
            else:
                np.testing.assert_allclose(u, v, rtol=1e-6, atol=1e-6)


def _hex(n: int) -> str:
    return f"{n:012x}"


# ---------------------------------------------------------------------------------------------
# NECOFS parent ocean
# ---------------------------------------------------------------------------------------------


def _fake_parent(calls: list):
    """A NECOFS donor whose values are a function of time and position alone, as the real one's
    are (point-by-point interpolation from the mesh). Depth deepens eastward, so boxes differ in
    their number of z levels; a corner of land stands in the north-west."""

    def iter_parent(
        start_date,
        duration_hours,
        bbox,
        pad_cells=3,
        vertical_spacing_m=2.0,
        z_bands=None,
        upstream=None,
    ):
        t0 = pd.Timestamp(start_date)
        calls.append((t0, duration_hours, list(bbox)))
        lon, lat = necofs.parent_axes(bbox, pad_cells)
        LON, LAT = np.meshgrid(lon, lat)
        h = 5.0 + 400.0 * (LON + 72.21) + 50.0 * (LAT - 41.19)
        h[(LAT > 41.281) & (LON < -72.171)] = np.nan
        zc, zf = necofs.z_levels_for_bands(
            float(np.nanmax(h)), z_bands, vertical_spacing_m
        )
        if upstream is not None:
            upstream.append({"url": f"fake:{t0:%Y%m%d%H}", "product_id": "fake"})
        yield (
            "static",
            necofs._parent_static(
                lon,
                lat,
                zc,
                zf,
                h,
                {
                    "type": "NECOFS/FVCOM GOM7 parent ocean",
                    "source": "fake",
                    "schema": necofs.OBC_SCHEMA,
                    "w_source": necofs.W_SOURCE,
                    "pad_cells": pad_cells,
                    "vertical_spacing_m": vertical_spacing_m,
                    **necofs._z_bands_attr(z_bands),
                    "requested_bbox": list(bbox),
                },
            ),
        )
        below = zc[:, None, None] < -h[None]
        for k in range(duration_hours):
            t = t0 + k * H
            base = (t - EPOCH) / H + 10.0 * LON + 100.0 * LAT
            field = base[None] + zc[:, None, None]
            field = np.where(below | np.isnan(h)[None], np.nan, field)
            yield (
                "record",
                t,
                {
                    "u": field.astype(np.float32),
                    "v": (2 * field).astype(np.float32),
                    "w": (field / 1000).astype(np.float32),
                    "temp": (field + 1).astype(np.float32),
                    "salt": (field + 2).astype(np.float32),
                    "zeta": np.where(np.isnan(h), np.nan, base / 1000).astype(
                        np.float32
                    ),
                },
            )

    return iter_parent


@pytest.fixture
def parent(monkeypatch):
    calls: list = []
    monkeypatch.setattr(necofs, "iter_parent", _fake_parent(calls))
    return calls


PARENT_FIELDS = tuple(necofs.PARENT_RECORD_DIMS) + ("h", "mask")


def _ocean(directory, n, start, hours, bbox=BOX, **kwargs):
    path = str(directory / f"obc_{_hex(n)}.zarr")
    return dispatcher.dispatch_obc_request(
        str(start),
        hours,
        bbox,
        cache_dir=str(directory),
        zarr_path=path,
        donor="necofs",
        **kwargs,
    )


def _fresh_ocean(tmp_path, monkeypatch, start, hours, bbox=BOX, **kwargs):
    """The same request built from upstream alone, in a directory of its own."""
    other = tmp_path / "fresh"
    other.mkdir(exist_ok=True)
    monkeypatch.setenv("FORCINGKIT_REUSE_STORES", "0")
    try:
        return _ocean(other, 999, start, hours, bbox, **kwargs)
    finally:
        monkeypatch.delenv("FORCINGKIT_REUSE_STORES")


def test_contained_request_reads_nothing_upstream(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 24)
    del parent[:]
    sub = [-72.15, 41.22, -72.05, 41.28]
    path = _ocean(tmp_path, 2, EPOCH + 6 * H, 12, sub)
    assert parent == []
    attrs = _attrs(path)
    assert attrs["complete"] and attrs["records"] == 12
    assert attrs["upstream_hours"] == 0 and attrs["copied_hours"] == 12
    assert [e["id"] for e in json.loads(attrs["derived_from"])] == ["obc_" + _hex(1)]
    assert attrs["requested_bbox"] == sub and attrs["duration_hours"] == 12
    assert attrs["source"] == "forcingkit.fetchers.necofs"
    assert attrs["upstream_products"] == ["fake"]
    fresh = _fresh_ocean(tmp_path, monkeypatch, EPOCH + 6 * H, 12, sub)
    _assert_same(path, fresh, PARENT_FIELDS)


def test_overlap_in_time_reads_only_the_missing_hours(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 24)
    del parent[:]
    path = _ocean(tmp_path, 2, EPOCH + 12 * H, 24)
    assert parent == [(EPOCH + 24 * H, 12, BOX)]
    attrs = _attrs(path)
    assert attrs["upstream_hours"] == 12 and attrs["copied_hours"] == 12
    fresh = _fresh_ocean(tmp_path, monkeypatch, EPOCH + 12 * H, 24)
    _assert_same(path, fresh, PARENT_FIELDS)


def test_a_gap_between_stores_is_read_alone(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 12)
    _ocean(tmp_path, 2, EPOCH + 18 * H, 12)
    del parent[:]
    path = _ocean(tmp_path, 3, EPOCH, 30)
    assert parent == [(EPOCH + 12 * H, 6, BOX)]
    fresh = _fresh_ocean(tmp_path, monkeypatch, EPOCH, 30)
    _assert_same(path, fresh, PARENT_FIELDS)


def test_adjacent_boxes_cover_a_request_together(tmp_path, monkeypatch, parent):
    west, east = [-72.2, 41.2, -72.1, 41.3], [-72.1, 41.2, -72.0, 41.3]
    a = _ocean(tmp_path, 1, EPOCH, 6, west)
    b = _ocean(tmp_path, 2, EPOCH, 6, east)
    with xr.open_zarr(a) as x, xr.open_zarr(b) as y:
        assert x.sizes["z"] < y.sizes["z"]  # the eastern box is deeper
    del parent[:]
    straddle = [-72.18, 41.22, -72.02, 41.28]
    path = _ocean(tmp_path, 3, EPOCH, 6, straddle)
    assert parent == []
    assert len(json.loads(_attrs(path)["derived_from"])) == 2
    fresh = _fresh_ocean(tmp_path, monkeypatch, EPOCH, 6, straddle)
    _assert_same(path, fresh, PARENT_FIELDS)


def test_sub_box_past_the_store_end_copies_then_reads(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 12)
    del parent[:]
    sub = [-72.15, 41.22, -72.05, 41.28]
    path = _ocean(
        tmp_path, 2, EPOCH + 6 * H, 12, sub
    )  # hours 6 to 17; the store ends at 11
    assert parent == [(EPOCH + 12 * H, 6, sub)]
    attrs = _attrs(path)
    assert attrs["copied_hours"] == 6 and attrs["upstream_hours"] == 6
    fresh = _fresh_ocean(tmp_path, monkeypatch, EPOCH + 6 * H, 12, sub)
    _assert_same(path, fresh, PARENT_FIELDS)


def test_a_box_crossing_a_store_is_read_in_full(tmp_path, parent):
    _ocean(tmp_path, 1, EPOCH, 6, [-72.2, 41.2, -72.1, 41.3])
    del parent[:]
    crossing = [-72.15, 41.24, -72.05, 41.34]  # past the store's east and north edges
    path = _ocean(tmp_path, 2, EPOCH, 6, crossing)
    assert parent == [(EPOCH, 6, crossing)]
    assert "derived_from" not in _attrs(path)


def test_an_hour_covered_in_part_is_read_in_full(tmp_path, parent):
    _ocean(tmp_path, 1, EPOCH, 6, [-72.2, 41.2, -72.1, 41.3])
    del parent[:]
    path = _ocean(tmp_path, 2, EPOCH, 6, BOX)
    assert parent == [(EPOCH, 6, BOX)]
    assert "derived_from" not in _attrs(path)


@pytest.mark.parametrize(
    "change",
    [
        {"bbox": [-72.199, 41.2, -71.999, 41.3]},  # off the grid by half a cell
        {"vertical_spacing_m": 5.0},
        {"z_bands": [[1.0, 10.0]]},
    ],
)
def test_stores_that_differ_are_not_sources(tmp_path, parent, change):
    _ocean(tmp_path, 1, EPOCH, 6)
    del parent[:]
    kwargs = dict(change)
    bbox = kwargs.pop("bbox", BOX)
    path = _ocean(tmp_path, 2, EPOCH, 6, bbox, **kwargs)
    assert parent == [(EPOCH, 6, bbox)]
    assert "derived_from" not in _attrs(path)


def test_unfinished_and_outdated_stores_are_not_sources(tmp_path, parent):
    first = _ocean(tmp_path, 1, EPOCH, 6)
    # In progress: the writer's partial store.
    shutil.copytree(first, str(tmp_path / f"obc_{_hex(2)}.zarr.partial"))
    # Written before NECOFS stores held w.
    old = str(tmp_path / f"obc_{_hex(3)}.zarr")
    shutil.copytree(first, old)
    shutil.rmtree(os.path.join(old, "w"))
    meta = json.load(open(os.path.join(old, ".zmetadata")))
    meta["metadata"] = {
        k: v for k, v in meta["metadata"].items() if not k.startswith("w/")
    }
    json.dump(meta, open(os.path.join(old, ".zmetadata"), "w"))
    shutil.rmtree(first)
    del parent[:]
    _ocean(tmp_path, 4, EPOCH, 6)
    assert parent == [(EPOCH, 6, BOX)]


def test_cache_bust_and_the_switch_read_upstream(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 6)
    del parent[:]
    _ocean(tmp_path, 2, EPOCH, 6, cache_bust=True)
    assert parent == [(EPOCH, 6, BOX)]
    monkeypatch.setenv("FORCINGKIT_REUSE_STORES", "off")
    assert not settings.reuse_stores()
    _ocean(tmp_path, 3, EPOCH, 6)
    assert len(parent) == 2


def test_forecast_hours_are_reused_only_on_the_day_built(tmp_path, monkeypatch, parent):
    now = store_reuse._utc_now().floor("h")
    start = now - 24 * H
    _ocean(tmp_path, 1, start, 12)
    del parent[:]
    _ocean(tmp_path, 2, start, 12)
    assert parent == []  # built today
    monkeypatch.setattr(store_reuse, "_utc_now", lambda: now + pd.Timedelta(days=2))
    _ocean(tmp_path, 3, start, 12)
    assert parent == [(start, 12, BOX)]


def test_a_source_that_fails_mid_copy_means_a_full_build(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 6)
    del parent[:]

    def broken(self, e, name, index):
        raise store_reuse.SourceError(f"{e.path} vanished")

    monkeypatch.setattr(store_reuse._Copier, "read", broken)
    path = _ocean(tmp_path, 2, EPOCH, 6)
    assert parent == [(EPOCH, 6, BOX)]
    assert _attrs(path)["complete"] and "derived_from" not in _attrs(path)
    assert not os.path.exists(path + ".partial")


def test_an_upstream_failure_is_an_error(tmp_path, monkeypatch, parent):
    _ocean(tmp_path, 1, EPOCH, 6)

    def failing(*args, **kwargs):
        raise RuntimeError("SMAST unreachable")
        yield  # pragma: no cover

    monkeypatch.setattr(necofs, "iter_parent", failing)
    path = str(tmp_path / f"obc_{_hex(2)}.zarr")
    with pytest.raises(RuntimeError, match="SMAST unreachable"):
        dispatcher.dispatch_obc_request(
            str(EPOCH + 3 * H),
            6,
            BOX,
            cache_dir=str(tmp_path),
            zarr_path=path,
            donor="necofs",
        )
    assert not os.path.exists(path) and not os.path.exists(path + ".partial")


def test_the_index_follows_a_rebuilt_store(tmp_path, parent):
    first = _ocean(tmp_path, 1, EPOCH, 6)
    (before,) = store_reuse.scan(str(tmp_path), "obc")
    os.utime(os.path.join(first, ".zmetadata"), ns=(1, 1))
    (after,) = store_reuse.scan(str(tmp_path), "obc")
    assert after.version == "1" != before.version


# ---------------------------------------------------------------------------------------------
# HRRR atmosphere
# ---------------------------------------------------------------------------------------------

ATM_BOX = [-74.0, 40.0, -73.7, 40.2]


def _native(t: pd.Timestamp) -> dict:
    """The eight fields at `t` on a skewed native grid in 0..360, each linear in position, so
    any triangulation regrids them alike to rounding."""
    j, i = np.meshgrid(np.arange(60), np.arange(60), indexing="ij")
    lon = 285.5 + 0.03 * i + 0.004 * j
    lat = 39.5 + 0.03 * j - 0.003 * i
    hours = (t - EPOCH) / H
    out = {}
    for n, name in enumerate(ha.ATM_IDX_PATTERNS):
        values = hours + n + 3.0 * (lon - 360.0) - 5.0 * lat
        out[name] = xr.DataArray(
            values,
            dims=("y", "x"),
            coords={
                "longitude": (("y", "x"), lon),
                "latitude": (("y", "x"), lat),
                "valid_time": np.datetime64(t),
            },
            attrs={
                "GRIB_gridType": "lambert",
                "GRIB_Latin1InDegrees": 38.5,
                "GRIB_Latin2InDegrees": 38.5,
                "GRIB_LoVInDegrees": 262.5,
                "GRIB_uvRelativeToGrid": 0,
            },
        )
    return out


@pytest.fixture
def hrrr(monkeypatch):
    fetched: list = []

    def fetch_hour(t, workdir):
        fetched.append(pd.Timestamp(t))
        return _native(pd.Timestamp(t))

    monkeypatch.setattr(ha, "fetch_hour", fetch_hour)
    return fetched


def _atm(directory, n, start, hours, bbox=ATM_BOX, **kwargs):
    path = str(directory / f"atm_{_hex(n)}.zarr")
    return dispatcher.dispatch_atmosphere_request(
        bbox, str(start), hours, path, **kwargs
    )


def test_atmosphere_overlap_reads_only_the_missing_hours(tmp_path, monkeypatch, hrrr):
    _atm(tmp_path, 1, EPOCH, 6)  # records 23:00 to 07:00
    del hrrr[:]
    path = _atm(tmp_path, 2, EPOCH + 3 * H, 6)  # records 02:00 to 10:00
    # Records 08 to 10 and the hour after the last, for its precipitation rate.
    assert hrrr == list(pd.date_range(EPOCH + 8 * H, EPOCH + 11 * H, freq="1h"))
    attrs = _attrs(path)
    assert attrs["upstream_hours"] == 3 and attrs["copied_hours"] == 6
    assert attrs["start_time"] == "2026-06-01T03:00:00"
    assert attrs["first_cycle"] == "2026-06-01T01Z"
    assert attrs["last_cycle"] == "2026-06-01T10Z"
    other = tmp_path / "fresh"
    other.mkdir()
    monkeypatch.setenv("FORCINGKIT_REUSE_STORES", "0")
    fresh = _atm(other, 9, EPOCH + 3 * H, 6)
    _assert_same(path, fresh, tuple(ha.RECORD_DIMS))


def test_atmosphere_one_record_run_reads_two_hours(tmp_path, hrrr):
    _atm(tmp_path, 1, EPOCH, 6)
    del hrrr[:]
    _atm(tmp_path, 2, EPOCH + H, 6)
    assert hrrr == [EPOCH + 8 * H, EPOCH + 9 * H]


def test_atmosphere_sub_box_and_other_margin(tmp_path, monkeypatch, hrrr):
    _atm(tmp_path, 1, EPOCH, 6)
    del hrrr[:]
    sub = [-73.94, 40.03, -73.76, 40.17]
    path = _atm(tmp_path, 2, EPOCH, 3, sub, margin_deg=0.1)
    assert hrrr == []
    assert _attrs(path)["margin_deg"] == 0.1
    other = tmp_path / "fresh"
    other.mkdir()
    monkeypatch.setenv("FORCINGKIT_REUSE_STORES", "0")
    fresh = _atm(other, 9, EPOCH, 3, sub, margin_deg=0.1)
    _assert_same(path, fresh, tuple(ha.RECORD_DIMS))


def test_atmosphere_box_crossing_a_store_is_read_in_full(tmp_path, hrrr):
    _atm(tmp_path, 1, EPOCH, 6)
    del hrrr[:]
    path = _atm(tmp_path, 2, EPOCH, 6, [-73.85, 40.1, -73.55, 40.3])
    assert len(hrrr) == 10  # as with no store at all
    assert "derived_from" not in _attrs(path)


def test_atmosphere_other_resolution_is_not_a_source(tmp_path, hrrr):
    _atm(tmp_path, 1, EPOCH, 6)
    del hrrr[:]
    _atm(tmp_path, 2, EPOCH, 6, resolution_deg=0.05)
    assert len(hrrr) == 10


# ---------------------------------------------------------------------------------------------
# NWPS waves
# ---------------------------------------------------------------------------------------------

WAV_BOX = [-73.8, 40.6, -73.5, 40.9]
NATIVE_LON = -75.0 + 0.05 * np.arange(60)
NATIVE_LAT = 40.0 + 0.05 * np.arange(40)


def _cycle(c: pd.Timestamp, bbox) -> nwps.CycleFields:
    """A complete cycle on a 0.05 degree office grid, with land at fixed cells; values carry the
    cycle, so records from different cycles differ."""
    crop = nwps.crop_for(NATIVE_LAT, NATIVE_LON, bbox)
    LON, LAT = np.meshgrid(crop.lon_axis, crop.lat_axis)
    land = (LAT > 40.82) & (LON < -73.72)
    fields = {}
    for lead in range(nwps.FORECAST_STEPS + 1):
        base = (c.value / 3.6e12) / 1000 + lead * 0.01 + LON + LAT
        f = {
            name: np.where(land, np.nan, base + n).astype(np.float32)
            for n, name in enumerate(nwps.FIELDS)
        }
        fields[lead] = f
    return nwps.CycleFields(
        c,
        f"/archive/{nwps.file_name('okx', 'CG1', c)}",
        crop.lat_axis,
        crop.lon_axis,
        fields,
    )


@pytest.fixture
def waves(monkeypatch):
    loads: list = []

    def load_cycle(wfo, grid, c, bbox, workdir):
        loads.append(pd.Timestamp(c))
        return _cycle(pd.Timestamp(c), bbox)

    monkeypatch.setattr(nwps, "load_cycle", load_cycle)
    return loads


def _wav(directory, n, start, hours, latest, bbox=WAV_BOX):
    path = str(directory / f"wav_{_hex(n)}.zarr")
    return dispatcher.dispatch_waves_request(
        bbox, str(start), hours, path, latest_cycle=pd.Timestamp(latest)
    )


T_WAV = pd.Timestamp("2026-10-30T02:00")
C00, C12 = pd.Timestamp("2026-10-30T00:00"), pd.Timestamp("2026-10-30T12:00")
WAVE_FIELDS = tuple(nwps.RECORD_DIMS) + ("wet",)


def test_waves_reuse_records_from_the_same_cycle(tmp_path, monkeypatch, waves):
    _wav(tmp_path, 1, T_WAV, 6, C00)  # records 01 to 09, cycle 00
    sub = [-73.75, 40.65, -73.55, 40.85]
    path = _wav(tmp_path, 2, T_WAV + 3 * H, 6, C00, sub)  # records 04 to 12
    attrs = _attrs(path)
    assert attrs["copied_hours"] == 6 and attrs["upstream_hours"] == 3
    assert attrs["record_cycles"] == ["2026-10-30T00Z"] * 9
    assert attrs["source_urls"] == ["/archive/okx_nwps_CG1_20261030_0000.grib2"]
    other = tmp_path / "fresh"
    other.mkdir()
    monkeypatch.setenv("FORCINGKIT_REUSE_STORES", "0")
    fresh = _wav(other, 9, T_WAV + 3 * H, 6, C00, sub)
    _assert_same(path, fresh, WAVE_FIELDS, exact=True)


def test_waves_a_newer_cycle_is_read_upstream(tmp_path, waves):
    _wav(tmp_path, 1, T_WAV, 12, C00)  # records 01 to 15, cycle 00
    path = _wav(tmp_path, 2, T_WAV + 3 * H, 6, C12)  # records 04 to 12
    attrs = _attrs(path)
    # Hour 12 comes from the 12 UTC cycle, which no store holds.
    assert attrs["copied_hours"] == 8 and attrs["upstream_hours"] == 1
    assert attrs["record_cycles"] == ["2026-10-30T00Z"] * 8 + ["2026-10-30T12Z"]
    assert attrs["first_cycle"] == "2026-10-30T00Z"
    assert attrs["last_cycle"] == "2026-10-30T12Z"


def test_waves_crop_past_the_stores_is_read_in_full(tmp_path, waves):
    _wav(tmp_path, 1, T_WAV, 6, C00)
    path = _wav(tmp_path, 2, T_WAV, 6, C00, [-73.8, 40.6, -73.3, 40.9])
    assert "derived_from" not in _attrs(path)


def test_waves_box_crossing_a_store_is_read_in_full(tmp_path, waves):
    _wav(tmp_path, 1, T_WAV, 6, C00)
    path = _wav(tmp_path, 2, T_WAV, 6, C00, [-73.65, 40.75, -73.35, 41.05])
    attrs = _attrs(path)
    assert attrs["complete"] and "derived_from" not in attrs


def test_crop_includes_a_grid_point_on_its_margin():
    # A box edge on a grid point puts the one-cell margin on the next point, whatever rounding
    # the grid's coordinates carry.
    lon = -75.0 + 0.05 * np.arange(60)
    crop = nwps.crop_for(NATIVE_LAT, lon, [lon[20], 40.5, lon[30], 40.8])
    assert crop.lon.start == 19 and crop.lon.stop == 32


# ---------------------------------------------------------------------------------------------
# Lattice alignment
# ---------------------------------------------------------------------------------------------


def test_align_finds_shared_points_and_refuses_other_grids():
    req = np.arange(0.0, 1.0 + 1e-9, 0.1)
    d, s = store_reuse.align(req, np.arange(0.5, 2.0, 0.1))
    assert (d, s) == (slice(5, 11), slice(0, 6))
    d, s = store_reuse.align(req, np.arange(-0.3, 0.25, 0.1))
    assert (d, s) == (slice(0, 3), slice(3, 6))
    assert store_reuse.align(req, np.arange(0.05, 1.0, 0.1)) is None  # half a cell off
    assert store_reuse.align(req, np.arange(0.0, 1.0, 0.2)) is None  # another spacing
    assert store_reuse.align(req, np.arange(1.5, 2.0, 0.1)) is None  # no overlap
