"""Satellite surface fields from ERDDAP and PO.DAAC: query construction, axis normalization, the multi-sensor composite (most
recent valid pixel and its age), the coastal mask, and cache pruning. No network: a fake `requests.get` serves
NetCDF-3 shaped like ERDDAP griddap responses."""

import io
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from forcingkit.fetchers import coastwatch

BBOX = [-73.0, 41.0, -72.97, 41.03]
LAT_DESC = np.array(
    [41.03, 41.0225, 41.015, 41.0075, 41.0]
)  # descending, as the VIIRS sectors are
LON = np.array([-73.0, -72.9925, -72.985, -72.9775, -72.97])


def griddap_nc(
    var: str, times: list[str], values: np.ndarray, altitude: bool = True
) -> bytes:
    """NetCDF-3 bytes like an ERDDAP griddap .nc response (time, [altitude], latitude, longitude)."""
    dims = (
        ("time", "altitude", "latitude", "longitude")
        if altitude
        else ("time", "latitude", "longitude")
    )
    data = values[:, None] if altitude else values
    # ERDDAP writes CF times (seconds since 1970, UTC), which decode as naive UTC.
    coords = {
        "time": pd.DatetimeIndex(times).tz_convert(None),
        "latitude": LAT_DESC,
        "longitude": LON,
    }
    if altitude:
        coords["altitude"] = [0.0]
    ds = xr.Dataset(
        {var: (dims, data.astype(np.float32), {"units": "mg m^-3"})}, coords=coords
    )
    buf = io.BytesIO()
    ds.to_netcdf(buf, engine="scipy")
    return buf.getvalue()


class FakeResponse:
    def __init__(self, status: int, content: bytes = b"", text: str = ""):
        self.status_code = status
        self.content = content
        self.text = text or content.decode("latin-1", errors="ignore")

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeERDDAP:
    """Serves `time[(last)]` and griddap subsets per dataset from canned arrays."""

    def __init__(self, data: dict[str, tuple[list[str], np.ndarray]]):
        self.data = data
        self.urls: list[str] = []

    def __call__(self, url, headers=None, timeout=None):
        self.urls.append(url)
        ds_id = url.split("/griddap/")[1].split(".")[0]
        if ds_id not in self.data:
            return FakeResponse(
                404, text="Error: Your query produced no matching results."
            )
        times, values = self.data[ds_id]
        if "time[(last)]" in url:
            return FakeResponse(200, text=f"time\nUTC\n{times[-1]}\n")
        if "time[0]" in url:
            return FakeResponse(200, text=f"time\nUTC\n{times[0]}\n")
        var = url.split("?")[1].split("[")[0]
        return FakeResponse(200, content=griddap_nc(var, times, values))


@pytest.fixture
def erddap(monkeypatch):
    def install(data):
        fake = FakeERDDAP(data)
        monkeypatch.setattr(coastwatch.requests, "get", fake)
        return fake

    return install


def test_griddap_url_orders_descending_latitude_and_altitude():
    p = coastwatch.PRODUCTS["chl_viirs_snpp"]
    url = coastwatch.griddap_url(
        p,
        BBOX,
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 2, tzinfo=timezone.utc),
    )
    assert url.startswith(
        "https://coastwatch.noaa.gov/erddap/griddap/noaacwNPPVIIRSchlaSectorVYDaily.nc?chlor_a"
    )
    assert "[(0.0)][(41.03):(41.0)][(-73.0):(-72.97)]" in url
    mur = coastwatch.griddap_url(
        coastwatch.PRODUCTS["sst_mur_coastwatch"],
        BBOX,
        datetime(2026, 10, 1),
        datetime(2026, 10, 2),
    )
    assert "[(41.0):(41.03)]" in mur and "(0.0)" not in mur


def test_fetch_normalizes_axes_and_trims_to_latest(erddap):
    vals = np.arange(2 * 5 * 5, dtype=float).reshape(2, 5, 5)
    fake = erddap(
        {
            "noaacwNPPVIIRSchlaSectorVYDaily": (
                ["2026-10-05T18:00:00Z", "2026-10-06T18:00:00Z"],
                vals,
            )
        }
    )
    ds = coastwatch.fetch(
        "chl_viirs_snpp",
        BBOX,
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 9, tzinfo=timezone.utc),
    )
    assert ds["chlor_a"].dims == ("time", "lat", "lon")
    assert ds["chlor_a"].dtype == np.float32
    assert np.all(np.diff(ds["lat"].values) > 0)  # ascending
    assert ds.attrs["attribution"] == coastwatch.NOAA_CREDIT
    # The window was trimmed to the latest time step before the subset request.
    assert "2026-10-06T18:00:00Z)]" in fake.urls[-1]


def test_fetch_keeps_only_erddap_steps_inside_the_window(erddap):
    """ERDDAP snaps a range's ends to the nearest step: a window ending at 23:00 gets the next day's 09:00 analysis
    too. The fake serves every step it has, as a snapped range can."""
    days = ["2026-12-08T09:00:00Z", "2026-12-09T09:00:00Z", "2026-12-10T09:00:00Z"]
    erddap({"jplMURSST41": (days, np.arange(3 * 5 * 5, dtype=float).reshape(3, 5, 5))})
    ds = coastwatch.fetch(
        "sst_mur_coastwatch",
        BBOX,
        datetime(2026, 12, 9, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 9, 23, tzinfo=timezone.utc),
    )
    assert [str(t)[:13] for t in ds["time"].values] == ["2026-12-09T09"]
    day = ds["sst"].isel(time=0)  # the 12-09 field (25 to 49), not 12-08's or 12-10's
    assert (float(day.min()), float(day.max())) == (25.0, 49.0)


def test_fetch_window_between_steps_is_empty(erddap):
    days = ["2026-12-08T09:00:00Z", "2026-12-09T09:00:00Z", "2026-12-10T09:00:00Z"]
    erddap({"jplMURSST41": (days, np.zeros((3, 5, 5)))})
    ds = coastwatch.fetch(
        "sst_mur_coastwatch",
        BBOX,
        datetime(2026, 12, 9, 10, tzinfo=timezone.utc),
        datetime(2026, 12, 9, 20, tzinfo=timezone.utc),
    )
    assert ds.sizes["time"] == 0


def test_fetch_missing_dataset_returns_empty(erddap):
    erddap({})
    ds = coastwatch.fetch(
        "chl_viirs_n20", BBOX, datetime(2026, 10, 1), datetime(2026, 10, 2)
    )
    assert ds.sizes["time"] == 0


def test_composite_keeps_most_recent_valid_pixel_with_age(erddap):
    nan = np.nan
    older = np.full((1, 5, 5), 1.0)
    newer = np.full((1, 5, 5), 2.0)
    newer[0, 0, 0] = nan  # cloud: the older value should show through here
    erddap(
        {
            "noaacwNPPVIIRSchlaSectorVYDaily": (["2026-10-05T12:00:00Z"], older),
            "noaacwN20VIIRSchlaSectorUSDaily": (["2026-10-07T12:00:00Z"], newer),
        }
    )
    end = datetime(2026, 10, 8, 12, tzinfo=timezone.utc)
    c = coastwatch.composite(
        ["chl_viirs_snpp", "chl_viirs_n20", "chl_viirs_n21"], BBOX, end, days=7
    )
    value, age, src = c["value"].values, c["age_days"].values, c["product_index"].values
    # Latitude ascends, so the cloudy pixel (first row of the descending input) is the last row here.
    assert (
        value[-1, 0] == pytest.approx(1.0)
        and age[-1, 0] == pytest.approx(3.0)
        and src[-1, 0] == 0
    )
    assert (
        value[0, 0] == pytest.approx(2.0)
        and age[0, 0] == pytest.approx(1.0)
        and src[0, 0] == 1
    )
    assert (
        c.attrs["products"] == "chl_viirs_snpp,chl_viirs_n20"
    )  # the sensor with no data is left out


def test_composite_raises_when_nothing_valid(erddap):
    erddap({})
    with pytest.raises(ValueError):
        coastwatch.composite(
            ["chl_viirs_snpp"], BBOX, datetime(2026, 10, 8, tzinfo=timezone.utc)
        )


def test_mask_coast_erodes_water_next_to_land():
    value = np.ones((5, 5), dtype=np.float32)
    value[:, 0] = np.nan  # a column of land
    ds = xr.Dataset(
        {
            "value": (("lat", "lon"), value),
            "age_days": (("lat", "lon"), np.zeros((5, 5), np.float32)),
            "product_index": (("lat", "lon"), np.zeros((5, 5), np.int8)),
        },
        coords={"lat": np.arange(5.0), "lon": np.arange(5.0)},
    )
    m = coastwatch.mask_coast(ds, pixels=1)
    assert np.isnan(
        m["value"].values[:, 1]
    ).all()  # the water column beside land is masked
    assert np.isfinite(m["value"].values[:, 2:]).all()
    assert (m["product_index"].values[:, 1] == -1).all()


def test_prune_cache_removes_only_old_satellite_stores(tmp_path):
    old = tmp_path / "sat_old.zarr"
    old.mkdir()
    fresh = tmp_path / "sat_new.zarr"
    fresh.mkdir()
    other = tmp_path / "riv_keep.zarr"
    other.mkdir()
    long_ago = time.time() - 40 * 86400
    os.utime(old, (long_ago, long_ago))
    os.utime(other, (long_ago, long_ago))
    assert coastwatch.prune_cache(str(tmp_path), max_age_days=30) == 1
    assert not old.exists() and fresh.exists() and other.exists()


def test_cache_key_is_stable_within_the_hour():
    a = coastwatch.cache_key(["sst_mur"], BBOX, datetime(2026, 10, 8, 12, 5), 7, 1)
    b = coastwatch.cache_key(["sst_mur"], BBOX, datetime(2026, 10, 8, 12, 55), 7, 1)
    c = coastwatch.cache_key(["sst_mur"], BBOX, datetime(2026, 10, 8, 13, 5), 7, 1)
    assert a == b != c and a.startswith("sat_")


def _three_days():
    """Three daily passes: day 1 clear (1.0), day 2 cloudy in the first row (2.0 elsewhere), day 3 all cloud."""
    v = np.stack(
        [np.full((5, 5), 1.0), np.full((5, 5), 2.0), np.full((5, 5), np.nan)]
    ).astype(np.float32)
    v[1, 0, :] = np.nan
    times = ["2026-10-01T12:00:00Z", "2026-10-02T12:00:00Z", "2026-10-03T12:00:00Z"]
    return times, v


def test_composite_series_rolls_the_window(erddap):
    erddap({"noaacwNPPVIIRSchlaSectorVYDaily": _three_days()})
    ends = [datetime(2026, 10, d, 23, 59, tzinfo=timezone.utc) for d in (1, 2, 3, 5)]
    s = coastwatch.composite_series(["chl_viirs_snpp"], BBOX, ends, days=2)
    assert s["value"].dims == ("time", "lat", "lon") and s.sizes["time"] == 4
    value, age = s["value"].values, s["age_days"].values
    # Latitude ascends, so the descending input's first row is the last row here.
    assert value[0, 0, 0] == pytest.approx(1.0)  # Oct 1: the first pass
    assert value[1, 0, 0] == pytest.approx(2.0) and value[1, -1, 0] == pytest.approx(
        1.0
    )  # Oct 2: cloud keeps day 1
    assert age[1, -1, 0] == pytest.approx(1.0 + 11.98 / 24, abs=1e-3)
    assert value[2, 0, 0] == pytest.approx(
        2.0
    )  # Oct 3 is all cloud: Oct 2 carries over
    assert np.isnan(value[3]).all()  # Oct 5: nothing within 2 days
    assert np.isnan(
        value[2, -1, 0]
    )  # Oct 3: the cloudy row's Oct 1 value is 2.5 days old, outside the window


def test_composite_series_rejects_unsorted_ends(erddap):
    erddap({"noaacwNPPVIIRSchlaSectorVYDaily": _three_days()})
    ends = [
        datetime(2026, 10, 3, tzinfo=timezone.utc),
        datetime(2026, 10, 2, tzinfo=timezone.utc),
    ]
    with pytest.raises(ValueError):
        coastwatch.composite_series(["chl_viirs_snpp"], BBOX, ends, days=2)


def test_mask_coast_on_a_series():
    v = np.ones((2, 5, 5), dtype=np.float32)
    v[:, :, 0] = np.nan  # land on the west edge
    ds = xr.Dataset({"value": (("time", "lat", "lon"), v)})
    m = coastwatch.mask_coast(ds, pixels=1)
    assert np.isnan(m["value"].values[:, :, 1]).all()  # the band next to land
    assert np.isfinite(m["value"].values[:, 2:4, 2:4]).all()


def test_fetch_range_skips_a_failing_chunk(erddap, monkeypatch):
    erddap({"noaacwNPPVIIRSchlaSectorVYDaily": _three_days()})
    real = coastwatch._fetch_window
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("ERDDAP: giving up after 3 attempts")
        return real(*args, **kwargs)

    monkeypatch.setattr(coastwatch, "_fetch_window", flaky)
    ds = coastwatch.fetch_range(
        "chl_viirs_snpp",
        BBOX,
        datetime(2026, 9, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 3, 23, tzinfo=timezone.utc),
        chunk_days=1,
    )
    assert (
        calls["n"] == 3
    )  # the window is clamped to the archive (Oct 1 to 3): three 1-day chunks, all tried
    # The later chunks still delivered their own days; the failed chunk's day stays missing (the fake serves every
    # pass to each chunk, as a snapped ERDDAP range can, and each keeps only the steps inside its window).
    assert [str(t)[:10] for t in ds["time"].values] == [
        d[:10] for d in _three_days()[0][1:]
    ]


# PO.DAAC: MUR granules from CMR, read through Earthdata Cloud OPeNDAP (DAP4 as NetCDF-4).

MUR_LAT = np.array([41.0, 41.01, 41.02, 41.03])
MUR_LON = np.array([-73.0, -72.99, -72.98, -72.97])


def dap4_nc(stamp: str, kelvin: np.ndarray) -> bytes:
    """NetCDF-4 bytes like a Hyrax DAP4 subset of one MUR granule: analysed_sst (time, lat, lon) in kelvin."""
    ds = xr.Dataset(
        {
            "analysed_sst": (
                ("time", "lat", "lon"),
                kelvin[None].astype(np.float64),
                {"units": "kelvin", "long_name": "analysed sea surface temperature"},
            )
        },
        coords={
            "time": pd.DatetimeIndex([stamp]).tz_convert(None),
            "lat": MUR_LAT,
            "lon": MUR_LON,
        },
    )
    buf = io.BytesIO()
    ds.to_netcdf(buf, engine="h5netcdf")
    return buf.getvalue()


class FakePODAAC:
    """CMR's granule search and the OPeNDAP subsets, for granules stamped at 09:00 UTC on the days given."""

    def __init__(self, days: dict[str, np.ndarray]):
        self.days = days  # YYYYMMDD -> kelvin (4, 4)
        self.calls: list[tuple[str, dict]] = []

    def __call__(self, url, headers=None, timeout=None):
        self.calls.append((url, headers or {}))
        if url.startswith(coastwatch.CMR):
            from urllib.parse import parse_qs, urlparse

            q = {k: v[0] for k, v in parse_qs(urlparse(url).query).items()}
            names = sorted(
                f"{d}090000-JPL-L4_GHRSST-SSTfnd-MUR-GLOB-v02.0-fv04.1"
                for d in self.days
            )
            if q.get("sort_key") == "-start_date":
                names = names[::-1]
            names = names[: int(q.get("page_size", 2000))]
            import json

            body = json.dumps({"feed": {"entry": [{"title": n} for n in names]}})
            resp = FakeResponse(200, text=body)
            resp.json = lambda: json.loads(body)
            return resp
        day = url.split("/granules/")[1][:8]
        return FakeResponse(
            200,
            content=dap4_nc(
                f"{day[:4]}-{day[4:6]}-{day[6:]}T09:00:00Z", self.days[day]
            ),
        )


@pytest.fixture
def podaac(monkeypatch):
    def install(days):
        fake = FakePODAAC(days)
        monkeypatch.setattr(coastwatch.requests, "get", fake)
        monkeypatch.setenv("EARTHDATA_TOKEN", "test-token")
        return fake

    return install


def test_opendap_url_selects_the_pixels_nearest_the_box_edges():
    url = coastwatch.opendap_url(
        coastwatch.PRODUCTS["sst_mur_podaac"], "G", [-77.5, 35.0, -63.0, 46.0]
    )
    assert url.startswith(
        "https://opendap.earthdata.nasa.gov/collections/C1996881146-POCLOUD/granules/G.dap.nc4?dap4.ce="
    )
    from urllib.parse import unquote

    ce = unquote(url.split("dap4.ce=")[1])
    assert (
        ce
        == "/analysed_sst[0:1:0][12499:1:13599][10249:1:11699];/lat[12499:1:13599];/lon[10249:1:11699];/time"
    )


def test_mur_reads_the_podaac_granules_inside_the_window_in_celsius(podaac):
    k = np.full((4, 4), 285.15)
    k[0, 0] = np.nan  # land
    fake = podaac({"20261207": k, "20261208": k + 1.0, "20261209": k + 2.0})
    ds = coastwatch.fetch(
        "sst_mur_podaac",
        BBOX,
        datetime(2026, 12, 7, 12, tzinfo=timezone.utc),
        datetime(2026, 12, 10, tzinfo=timezone.utc),
    )
    assert ds["sst"].dims == ("time", "lat", "lon") and ds["sst"].dtype == np.float32
    assert [str(t)[:13] for t in ds["time"].values] == [
        "2026-12-08T09",
        "2026-12-09T09",
    ]  # 12-07 09:00 is before the window
    assert np.isclose(float(ds["sst"].values[0, 1, 1]), 13.0) and np.isclose(
        float(ds["sst"].values[1, 1, 1]), 14.0
    )
    assert np.isnan(ds["sst"].values[0, 0, 0])
    assert ds.attrs["attribution"] == "NASA JPL MUR SST, via NASA PO.DAAC"
    reads = [
        (u, h) for u, h in fake.calls if "/granules/" in u and coastwatch.CMR not in u
    ]
    assert len(reads) == 2 and all(
        h.get("Authorization") == "Bearer test-token" for _, h in reads
    )
    assert all(
        "Authorization" not in h for u, h in fake.calls if u.startswith(coastwatch.CMR)
    )  # CMR needs no login


def test_mur_time_range_comes_from_cmr(podaac):
    podaac({"20021201": np.zeros((4, 4)), "20261212": np.zeros((4, 4))})
    assert coastwatch.latest_time("sst_mur_podaac") == pd.Timestamp(
        "2026-12-12T09:00:00Z"
    )
    assert coastwatch.first_time("sst_mur_podaac") == pd.Timestamp(
        "2002-12-01T09:00:00Z"
    )


def test_mur_composite_from_podaac(podaac):
    k = np.full((4, 4), 280.0)
    podaac({"20261208": k, "20261209": k + 0.5})
    out = coastwatch.composite(
        ["sst_mur_podaac"], BBOX, datetime(2026, 12, 10, 9, tzinfo=timezone.utc), days=2
    )
    assert np.allclose(out["value"].values, 280.5 - 273.15)
    assert np.allclose(out["age_days"].values, 1.0)


def test_mur_without_a_token_says_how_to_get_one(podaac, monkeypatch):
    podaac({"20261208": np.zeros((4, 4))})
    monkeypatch.delenv("EARTHDATA_TOKEN")
    with pytest.raises(RuntimeError, match="EARTHDATA_TOKEN"):
        coastwatch.fetch(
            "sst_mur_podaac", BBOX, datetime(2026, 12, 8), datetime(2026, 12, 9)
        )


def test_a_granule_the_server_cannot_read_is_skipped_and_the_others_kept(
    podaac, monkeypatch
):
    monkeypatch.setattr(coastwatch.time, "sleep", lambda s: None)
    k = np.full((4, 4), 285.15)
    fake = podaac({"20261210": k, "20261211": k + 1.0})
    serve = fake.__call__

    def broken_on_the_11th(url, headers=None, timeout=None):
        if "/granules/20261211" in url:
            return FakeResponse(500, text="Failed to inflate data chunk")
        return serve(url, headers, timeout)

    monkeypatch.setattr(coastwatch.requests, "get", broken_on_the_11th)
    ds = coastwatch.fetch(
        "sst_mur_podaac", BBOX, datetime(2026, 12, 10), datetime(2026, 12, 12)
    )
    assert [str(t)[:10] for t in ds["time"].values] == ["2026-12-10"]


def test_when_every_granule_fails_the_error_is_raised(podaac, monkeypatch):
    monkeypatch.setattr(coastwatch.time, "sleep", lambda s: None)
    podaac({"20261211": np.zeros((4, 4))})
    monkeypatch.setattr(
        coastwatch.requests,
        "get",
        lambda url, headers=None, timeout=None: (
            FakePODAAC({"20261211": np.zeros((4, 4))})(url, headers, timeout)
            if url.startswith(coastwatch.CMR)
            else FakeResponse(500, text="down")
        ),
    )
    with pytest.raises(RuntimeError, match="PO.DAAC: giving up after 3 attempts"):
        coastwatch.fetch(
            "sst_mur_podaac", BBOX, datetime(2026, 12, 10), datetime(2026, 12, 12)
        )


# The MUR builder, ids and aliases.


def test_mur_builder_gives_two_paths_to_one_analysis():
    pod, cw = coastwatch.mur("podaac"), coastwatch.mur("coastwatch")
    assert (
        pod == coastwatch.PRODUCTS["sst_mur_podaac"]
        and cw == coastwatch.PRODUCTS["sst_mur_coastwatch"]
    )
    assert (pod.access, cw.access) == ("podaac", "erddap")
    same = (
        "variable",
        "name",
        "units",
        "sensor",
        "resolution_m",
        "descending_lat",
        "altitude",
        "note",
    )
    assert all(getattr(pod, f) == getattr(cw, f) for f in same)
    with pytest.raises(ValueError, match="podaac"):
        coastwatch.mur("ftp")


def test_aliases_resolve_to_the_podaac_record():
    target = coastwatch.PRODUCTS["sst_mur_podaac"]
    assert (
        coastwatch.product("sst") is target and coastwatch.product("sst_mur") is target
    )
    assert coastwatch.QUANTITIES["sst"] == ["sst_mur_podaac"]
    assert all(p.id == pid for pid, p in coastwatch.PRODUCTS.items())
    with pytest.raises(KeyError, match="aliases"):
        coastwatch.product("sst_murr")
    with pytest.raises(ValueError, match="needs an id"):
        coastwatch.product(
            coastwatch.Product("s", "d", "v", "n", "u", "x", 1.0, False, False, "a")
        )


def test_an_alias_shares_its_targets_cache_key():
    when = datetime(2026, 10, 8, 12, 5)
    a = coastwatch.cache_key(["sst"], BBOX, when, 7, 1)
    assert a == coastwatch.cache_key(["sst_mur_podaac"], BBOX, when, 7, 1)
    assert a == coastwatch.cache_key([coastwatch.mur()], BBOX, when, 7, 1)
    assert a != coastwatch.cache_key([coastwatch.mur("coastwatch")], BBOX, when, 7, 1)


def test_fetch_and_composite_take_a_record_and_report_its_id(podaac):
    k = np.full((4, 4), 280.0)
    podaac({"20261208": k, "20261209": k + 0.5})
    ds = coastwatch.fetch(
        coastwatch.mur(), BBOX, datetime(2026, 12, 8), datetime(2026, 12, 10)
    )
    assert ds.attrs["product"] == "sst_mur_podaac"
    out = coastwatch.composite(
        ["sst"], BBOX, datetime(2026, 12, 10, 9, tzinfo=timezone.utc), days=2
    )
    assert out.attrs["products"] == "sst_mur_podaac"
