"""NECOFS reads of a box's own columns (`iter_parent`, `_subset_volume`), the upstream archive
behind them (vintages, sealing) and the ``upstream`` provenance products record, on a constructed
FVCOM file with scattered node and element numbering, as GOM7's is. No network: the file is
served from memory under a monthly GOM7 archive URL."""

import json
import os
import threading
import time

import zarr

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.spatial import Delaunay

from forcingkit.fetchers import necofs
from forcingkit.fetchers import necofs_slabs
from forcingkit.fetchers.necofs_slabs import CHUNK_RECORDS, SlabCache

ARCHIVE_URL = f"{necofs.NECOFS_GOM_ARCHIVE_BASE}/2025/necofs_202507.nc"
BBOX = [-70.1, 40.1, -69.9, 40.3]
N = 12  # nodes per side
NSIG = 5
SPACING = 10.0


def _times() -> pd.DatetimeIndex:
    return pd.date_range("2025-07-01", "2025-07-03T23:00", freq="1h")


def _file(seed: int = 0) -> xr.Dataset:
    """A FVCOM-shaped file on an N x N node grid over BBOX plus a margin, nodes and elements
    numbered in random order, every value distinct, CF times in seconds as SMAST writes them."""
    rng = np.random.default_rng(seed)
    lon1 = np.linspace(BBOX[0] - 0.2, BBOX[2] + 0.2, N)
    lat1 = np.linspace(BBOX[1] - 0.2, BBOX[3] + 0.2, N)
    lon0, lat0 = (a.ravel() for a in np.meshgrid(lon1, lat1))
    corners: list[list[int]] = []
    for j in range(N - 1):
        for i in range(N - 1):
            sw, se = j * N + i, j * N + i + 1
            corners += [[sw, se, se + N], [sw, se + N, sw + N]]
    n_node = lon0.size
    perm = rng.permutation(n_node)  # old node i is numbered perm[i]
    lon, lat = np.empty(n_node), np.empty(n_node)
    lon[perm], lat[perm] = lon0, lat0
    tri = perm[np.array(corners)][rng.permutation(len(corners))]
    n_ele, times = len(tri), _times()
    nt = len(times)
    siglay = np.repeat(-(np.arange(NSIG) + 0.5)[:, None] / NSIG, n_node, axis=1)
    siglev = np.repeat(-np.arange(NSIG + 1)[:, None] / NSIG, n_node, axis=1)
    seconds = (times - pd.Timestamp("1858-11-17")) / pd.Timedelta(seconds=1)

    def field(*shape):
        return rng.normal(size=shape).astype(np.float32)

    return xr.Dataset(
        {
            "nv": (("three", "nele"), (tri.T + 1).astype(np.int32)),
            "lon": (("node",), lon.astype(np.float32)),
            "lat": (("node",), lat.astype(np.float32)),
            "lonc": (("nele",), lon[tri].mean(axis=1).astype(np.float32)),
            "latc": (("nele",), lat[tri].mean(axis=1).astype(np.float32)),
            "x": (("node",), (1e5 * lon).astype(np.float32)),
            "y": (("node",), (1e5 * lat).astype(np.float32)),
            "xc": (("nele",), (1e5 * lon[tri].mean(axis=1)).astype(np.float32)),
            "yc": (("nele",), (1e5 * lat[tri].mean(axis=1)).astype(np.float32)),
            "h": (("node",), rng.uniform(30.0, 80.0, n_node).astype(np.float32)),
            "siglay": (("siglay", "node"), siglay.astype(np.float32)),
            "siglev": (("siglev", "node"), siglev.astype(np.float32)),
            "u": (("time", "siglay", "nele"), field(nt, NSIG, n_ele)),
            "v": (("time", "siglay", "nele"), field(nt, NSIG, n_ele)),
            "ww": (("time", "siglay", "nele"), 1e-3 * field(nt, NSIG, n_ele)),
            "temp": (("time", "siglay", "node"), 15.0 + field(nt, NSIG, n_node)),
            "salinity": (("time", "siglay", "node"), 33.0 + field(nt, NSIG, n_node)),
            "zeta": (("time", "node"), 0.3 * field(nt, n_node)),
            "time": (
                ("time",),
                seconds.values,
                {"units": "seconds since 1858-11-17 00:00:00"},
            ),
        },
        attrs={"history": "written once"},
    )


def _whole_domain(ds: xr.Dataset, start: str, hours: int, pad_cells: int = 1):
    """The records as forcingkit 0.27.0 computed them: each hour's whole-domain fields, then the
    interpolation (the algorithm of `iter_parent` before it read the box's columns alone)."""
    ds = xr.decode_cf(ds)
    d = 0.002
    pad = pad_cells * d
    lon_axis = np.arange(BBOX[0] - pad, BBOX[2] + pad + d / 2, d)
    lat_axis = np.arange(BBOX[1] - pad, BBOX[3] + pad + d / 2, d)
    lon_grid, lat_grid = np.meshgrid(lon_axis, lat_axis)
    pts = np.column_stack((lon_grid.ravel(), lat_grid.ravel()))
    shape = lon_grid.shape
    tri = np.asarray(ds["nv"].values).T.astype(np.int64) - 1
    at_node = necofs.MeshBarycentric(
        np.asarray(ds["lon"].values, np.float64),
        np.asarray(ds["lat"].values, np.float64),
        tri,
        pts,
        shape,
    )
    at_elem = necofs.Barycentric(
        Delaunay(np.column_stack((ds["lonc"].values, ds["latc"].values))), pts, shape
    ).restrict(at_node.inside)
    h_grid = at_node(ds["h"].values)
    siglay_grid = at_node(np.asarray(ds["siglay"].values))
    z_centres, _ = necofs.z_levels_for_bands(float(np.nanmax(h_grid)), None, SPACING)
    times = pd.DatetimeIndex(ds.time.values)
    out = []
    for t in pd.date_range(start, periods=hours, freq="1h"):
        snap = ds.isel(time=int(times.get_loc(t)))
        zeta_t = at_node(snap["zeta"].values)
        z_bottom = np.where(np.isfinite(zeta_t), -h_grid, np.nan)
        z_layers = siglay_grid * (h_grid + zeta_t)[None] + zeta_t[None]
        fields = {
            "u": at_elem(snap["u"].values),
            "v": at_elem(snap["v"].values),
            "w": at_elem(snap["ww"].values),
            "temp": at_node(snap["temp"].values),
            "salt": at_node(snap["salinity"].values),
        }
        rec = {
            k: necofs.sigma_to_z(v, z_layers, z_bottom, z_centres).astype(np.float32)
            for k, v in fields.items()
        }
        rec["zeta"] = zeta_t.astype(np.float32)
        out.append((t, rec))
    return h_grid, out


MODIFIED = "2025-12-10T17:43:23+00:00"


@pytest.fixture(autouse=True)
def server_dates(monkeypatch):
    """No test asks SMAST for a file date: every file was last written at MODIFIED. Returns the
    URLs asked about, in order."""
    asked: list[str] = []

    def modified(url, timeout=10):
        asked.append(url)
        return MODIFIED

    monkeypatch.setattr(necofs, "_server_modified_utc", modified)
    return asked


@pytest.fixture
def served(monkeypatch, tmp_path):
    """The file served under ARCHIVE_URL, the slab cache on in `tmp_path`; returns the file and
    a log of every column read (variable, columns, time slice)."""
    monkeypatch.setenv("FORCINGKIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FORCINGKIT_NECOFS_ARCHIVE", "1")
    monkeypatch.setattr(necofs, "_HINDCAST_PRESENT", set())
    ds = _file()
    monkeypatch.setattr(necofs, "_dap_exists", lambda url, timeout: url == ARCHIVE_URL)
    monkeypatch.setattr(necofs, "_open_dap", lambda url: ds)
    reads: list[tuple[str, int, object]] = []
    real = necofs._read_columns

    def logged(da, dim, idx, t_slice, layers=None):
        reads.append((str(da.name), int(np.asarray(idx).size), t_slice))
        return real(da, dim, idx, t_slice, layers)

    monkeypatch.setattr(necofs, "_read_columns", logged)
    return ds, reads


def _parent(start: str, hours: int):
    items = list(
        necofs.iter_parent(start, hours, BBOX, pad_cells=1, vertical_spacing_m=SPACING)
    )
    return items[0][1], [(t, rec) for _, t, rec in items[1:]]


def _assert_same_records(got, want):
    assert [t for t, _ in got] == [t for t, _ in want]
    for (_, a), (_, b) in zip(got, want):
        assert a.keys() == b.keys()
        for k in a:
            np.testing.assert_array_equal(a[k], b[k])


def test_box_columns_give_the_whole_domain_values(served):
    ds, reads = served
    # 20:00 on the 1st for 10 hours crosses the boundary of the first two record blocks.
    start, hours = "2025-07-01T20:00", 10
    static, got = _parent(start, hours)
    h_grid, want = _whole_domain(ds, start, hours)
    np.testing.assert_array_equal(static["h"].values, h_grid.astype(np.float32))
    _assert_same_records(got, want)
    # Only the box's columns were read, never a whole field.
    n_node, n_ele = ds.sizes["node"], ds.sizes["nele"]
    assert reads and all(n < min(n_node, n_ele) for _, n, _ in reads)


def test_a_cache_hit_reads_nothing_from_the_server(served, monkeypatch):
    _, reads = served
    start, hours = "2025-07-01T20:00", 10
    _, first = _parent(start, hours)
    assert reads

    def no_server(*args, **kwargs):
        raise AssertionError("read from the server on a cache hit")

    monkeypatch.setattr(necofs, "_read_columns", no_server)
    _, again = _parent(start, hours)
    _assert_same_records(again, first)


def test_a_larger_box_reads_only_the_columns_the_cache_lacks(served, tmp_path):
    ds, reads = served
    _parent("2025-07-02T01:00", 3)
    # One read per variable for the window's own records, never the rest of the block.
    assert {r[2] for r in reads if r[2] is not None} == {
        slice(CHUNK_RECORDS + 1, CHUNK_RECORDS + 4)
    }
    before = sum(n for name, n, _ in reads if name == "u")
    reads.clear()
    wider = [BBOX[0] - 0.05, BBOX[1], BBOX[2], BBOX[3]]
    items = list(
        necofs.iter_parent(
            "2025-07-02T01:00", 3, wider, pad_cells=1, vertical_spacing_m=SPACING
        )
    )
    assert len(items) == 4
    added = sum(n for name, n, _ in reads if name == "u")
    assert 0 < added < before  # the overlap came from the cache


def test_the_rolling_forecast_is_never_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("FORCINGKIT_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("FORCINGKIT_NECOFS_ARCHIVE", "1")
    ds = _file()
    times = pd.DatetimeIndex(xr.decode_cf(ds).time.values)
    assert necofs._slab_cache(necofs.NECOFS_GOM7_URL, ds, times) is None
    assert necofs._slab_cache(ARCHIVE_URL, ds, times) is not None
    for url in (
        f"{necofs.NECOFS_HISTORY_BASE}/NECOFS_GOM7_2025_08_29.nc",
        necofs.necofs_hindcast_url(pd.Timestamp("2022-08-01")),
    ):
        assert necofs._immutable_url(url)
    assert not necofs._immutable_url(necofs.NECOFS_GOM7_URL)
    assert not necofs._immutable_url("file:///tmp/necofs_202507.nc")


def test_a_rewritten_file_gets_a_new_vintage_and_the_old_one_is_sealed(tmp_path):
    reads: list[int] = []

    def read(missing, records):
        reads.append(missing.size)
        return missing.astype(np.float32)

    first = SlabCache(tmp_path / "f", {"history": "first"}, meta={"url": "u"})
    cols = np.array([3, 9, 40])
    np.testing.assert_array_equal(first.columns("h", cols, None, read), cols)
    again = SlabCache(tmp_path / "f", {"history": "first"})
    again.columns("h", cols, None, read)
    assert reads == [3] and again.vintage == first.vintage  # a hit, same vintage

    second = SlabCache(tmp_path / "f", {"history": "rewritten"})
    second.columns("h", cols, None, read)
    assert reads == [3, 3] and second.vintage != first.vintage

    index = json.loads((tmp_path / "f" / "file.json").read_text())
    assert index["url"] == "u"
    assert [v["id"] for v in index["vintages"]] == [first.vintage, second.vintage]
    assert index["current"] == second.vintage
    old = tmp_path / "f" / first.vintage
    sealed = json.loads((old / "sealed.json").read_text())
    assert list(sealed["files"]) == ["h/static.npz"]
    entry = old / "h" / "static.npz"
    assert not os.access(entry, os.W_OK)
    with np.load(entry) as z:  # the old vintage's bytes are still there
        np.testing.assert_array_equal(z["data"][0], cols)


def test_a_sealed_vintage_is_never_written(tmp_path):
    def read(missing, records):
        return missing.astype(np.float32)

    stale = SlabCache(tmp_path / "f", {"history": "first"})
    stale.columns("h", np.array([1]), None, read)
    SlabCache(tmp_path / "f", {"history": "rewritten"})  # seals the first
    got = stale.columns("h", np.array([1, 2]), None, read)  # still answers this build
    np.testing.assert_array_equal(got, [1, 2])
    with np.load(tmp_path / "f" / stale.vintage / "h" / "static.npz") as z:
        np.testing.assert_array_equal(z["cols"], [1])


def test_entries_merge_columns_and_records(tmp_path):
    reads: list[tuple[list[int], slice]] = []

    def read(missing, records):
        reads.append((missing.tolist(), records))
        rec = np.arange(records.start, records.stop)
        return np.add.outer(1000 * rec, missing).astype(np.float32)

    def want(cols, records):
        return np.add.outer(1000 * np.arange(records.start, records.stop), cols)

    cache = SlabCache(tmp_path / "f", {})
    early, late, whole = slice(0, 2), slice(1, 4), slice(0, 4)
    cache.columns("zeta", np.array([5, 20]), 1, read, early, 4)
    got = cache.columns("zeta", np.array([2, 5, 7, 20]), 1, read, early, 4)
    np.testing.assert_array_equal(got, want([2, 5, 7, 20], early))
    got = cache.columns("zeta", np.array([5, 20]), 1, read, late, 4)
    np.testing.assert_array_equal(got, want([5, 20], late))
    # Record 1 was cached: the third request reads records 2 and 3 alone.
    assert reads == [([5, 20], early), ([2, 7], early), ([5, 20], slice(2, 4))]
    np.testing.assert_array_equal(
        cache.columns("zeta", np.array([5, 20]), 1, read, whole, 4),
        want([5, 20], whole),
    )
    assert len(reads) == 3 and cache.hits == 1


def test_an_overlapping_window_reads_only_the_records_not_cached(served):
    _, reads = served
    _parent("2025-07-02T01:00", 3)
    reads.clear()
    _, got = _parent("2025-07-02T02:00", 4)  # 02:00 and 03:00 are cached
    assert {r[2] for r in reads if r[2] is not None} == {
        slice(CHUNK_RECORDS + 4, CHUNK_RECORDS + 6)
    }
    _, want = _whole_domain(_file(), "2025-07-02T02:00", 4)
    _assert_same_records(got, want)


def test_volume_reads_through_the_cache(served, monkeypatch):
    ds, reads = served
    decoded = xr.decode_cf(ds)
    times = pd.DatetimeIndex(decoded.time.values)
    wanted = pd.date_range("2025-07-01T22:00", periods=4, freq="1h")
    first = necofs._subset_volume(
        decoded, times, BBOX, wanted, ARCHIVE_URL, variables=None
    )
    # The values are the file's own, column for column.
    e = first["element_id"].values
    np.testing.assert_array_equal(
        first["u"].values, decoded["u"].sel(time=wanted).values[:, :, e]
    )

    def no_server(*args, **kwargs):
        raise AssertionError("read from the server on a cache hit")

    monkeypatch.setattr(necofs, "_read_columns", no_server)
    again = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
    xr.testing.assert_identical(again, first)


class _SlowColumns:
    """A stand-in DataArray whose reads take a while and record how many run at once."""

    def __init__(self) -> None:
        self.now = 0
        self.most = 0
        self.lock = threading.Lock()

    def isel(self, slab):
        return self

    @property
    def values(self):
        with self.lock:
            self.now += 1
            self.most = max(self.most, self.now)
        time.sleep(0.02)
        with self.lock:
            self.now -= 1
        return np.zeros((1, 4000), np.float32)


def test_concurrent_reads_are_capped(monkeypatch):
    monkeypatch.setenv("FORCINGKIT_DAP_MAX_CONCURRENT", "2")
    monkeypatch.setenv("FORCINGKIT_MAX_WORKERS", "8")
    monkeypatch.setattr(necofs, "_DAP_SLOTS", None)
    da = _SlowColumns()
    idx = np.arange(0, 1000 * 20, 1000)  # 20 runs, far apart
    necofs._read_columns(da, "node", idx, slice(0, 1))  # type: ignore[arg-type]
    assert da.most == 2


def test_a_parent_store_names_the_vintage_it_read(served, tmp_path):
    from forcingkit import dispatcher

    path = str(tmp_path / "obc_test.zarr")
    dispatcher._stream_parent(
        necofs, path, "2025-07-01T22:00", 4, BBOX, 1, SPACING, sponge_cells=0
    )
    attrs = zarr.open_group(path, mode="r").attrs
    upstream = json.loads(attrs["upstream"])
    index = next((tmp_path / "upstream" / "necofs").glob("*/file.json"))
    current = json.loads(index.read_text())["current"]
    retrieved = upstream[0]["retrieved_utc"]
    assert upstream == [
        {
            "url": ARCHIVE_URL,
            "product_id": "necofs_gom7_archive",
            "product": "GOM7 monthly archive (NECOFS_GOM)",
            "collection": "NECOFS_GOM",
            "file": ARCHIVE_URL.rsplit("/", 1)[-1],
            "modified_utc": MODIFIED,
            "vintage": current,
            "records": ["2025-07-01T22:00:00", "2025-07-02T01:00:00"],
            "retrieved_utc": retrieved,
        }
    ]
    first, last = (pd.Timestamp(t) for t in retrieved)
    assert first.tzname() == "UTC" and first <= last <= pd.Timestamp.now(tz="UTC")
    assert list(attrs["upstream_products"]) == ["necofs_gom7_archive"]
    assert list(attrs["upstream_collections"]) == ["NECOFS_GOM"]
    assert list(attrs["upstream_modified_utc"]) == [MODIFIED, MODIFIED]
    assert list(attrs["upstream_retrieved_utc"]) == retrieved


def _at(monkeypatch, when: str) -> None:
    """Fix the clock the upstream archive stamps fetches with."""
    monkeypatch.setattr(
        necofs_slabs, "_utc_now", lambda: pd.Timestamp(when).to_pydatetime()
    )


def test_a_volume_names_its_vintage_records_and_retrieval(served, monkeypatch):
    ds, _ = served
    decoded = xr.decode_cf(ds)
    times = pd.DatetimeIndex(decoded.time.values)
    wanted = pd.date_range("2025-07-01T22:00", periods=4, freq="1h")
    _at(monkeypatch, "2026-11-25T14:03:00Z")
    out = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
    (entry,) = json.loads(out.attrs["upstream"])
    assert entry["vintage"].startswith("v") and entry["url"] == ARCHIVE_URL
    assert entry["records"] == ["2025-07-01T22:00:00", "2025-07-02T01:00:00"]
    assert entry["product_id"] == "necofs_gom7_archive"
    stamp = ["2026-11-25T14:03:00+00:00"] * 2
    assert entry["retrieved_utc"] == stamp
    assert out.attrs["upstream_products"] == ["necofs_gom7_archive"]
    assert out.attrs["upstream_retrieved_utc"] == stamp

    # A later build served from the archive names when the records were downloaded, not now;
    # one that also reads new records spans both downloads.
    _at(monkeypatch, "2026-12-07T09:00:00Z")
    again = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
    assert again.attrs["upstream_retrieved_utc"] == stamp
    longer = pd.date_range("2025-07-01T22:00", periods=6, freq="1h")
    wider = necofs._subset_volume(decoded, times, BBOX, longer, ARCHIVE_URL)
    assert wider.attrs["upstream_retrieved_utc"] == [
        "2026-11-25T14:03:00+00:00",
        "2026-12-07T09:00:00+00:00",
    ]


def test_an_unarchived_file_is_cited_by_its_fingerprint():
    ds = _file()
    times = pd.DatetimeIndex(xr.decode_cf(ds).time.values)
    started = "2026-12-07T09:00:00+00:00"
    entry = necofs._upstream_entry(
        necofs.NECOFS_GOM7_URL, ds, times, None, times[0], times[1], started
    )
    assert entry["vintage"] is None and entry["product_id"] == "necofs_gom7_forecast"
    assert entry["first_record"] == "2025-07-01T00:00:00"
    assert len(entry["fingerprint_digest"]) == 8
    assert entry["retrieved_utc"][0] == started
    assert entry["retrieved_utc"][1] >= started


def test_an_archived_file_date_is_read_once_per_vintage(served, server_dates):
    ds, _ = served
    decoded = xr.decode_cf(ds)
    times = pd.DatetimeIndex(decoded.time.values)
    wanted = pd.date_range("2025-07-01T22:00", periods=2, freq="1h")
    for _ in range(3):
        out = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
        (entry,) = json.loads(out.attrs["upstream"])
        assert entry["modified_utc"] == MODIFIED
    assert server_dates == [ARCHIVE_URL]


def test_an_unread_file_date_is_asked_again(served, monkeypatch):
    ds, _ = served
    decoded = xr.decode_cf(ds)
    times = pd.DatetimeIndex(decoded.time.values)
    wanted = pd.date_range("2025-07-01T22:00", periods=2, freq="1h")
    answers = iter([None, MODIFIED])
    monkeypatch.setattr(
        necofs, "_server_modified_utc", lambda url, timeout=10: next(answers)
    )
    first = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
    assert json.loads(first.attrs["upstream"])[0]["modified_utc"] is None
    assert "upstream_modified_utc" not in first.attrs
    second = necofs._subset_volume(decoded, times, BBOX, wanted, ARCHIVE_URL)
    assert json.loads(second.attrs["upstream"])[0]["modified_utc"] == MODIFIED


def test_server_modified_reads_the_file_service_header(monkeypatch):
    import requests

    seen = {}

    class Resp:
        status_code = 200
        headers = {"Last-Modified": "Wed, 18 Feb 2026 21:39:47 GMT"}

    def head(url, **kw):
        seen["url"] = url
        return Resp()

    monkeypatch.undo()  # the autouse stub replaced the function under test
    monkeypatch.setattr(requests, "head", head)
    url = f"{necofs.NECOFS_HINDCAST_BASE}/necofs_2022/NECOFS_202208.nc"
    assert necofs._server_modified_utc(url) == "2026-02-18T21:39:47+00:00"
    assert "/thredds/fileServer/" in seen["url"] and "/dodsC/" not in seen["url"]
    assert necofs._server_modified_utc("/data/local.nc") is None

    Resp.headers = {}
    assert necofs._server_modified_utc(url) is None

    def down(url, **kw):
        raise requests.ConnectionError("no route")

    monkeypatch.setattr(requests, "head", down)
    assert necofs._server_modified_utc(url) is None


def test_collections():
    hind = f"{necofs.NECOFS_HINDCAST_BASE}/necofs_2022/NECOFS_202208.nc"
    hist = f"{necofs.NECOFS_HISTORY_BASE}/NECOFS_GOM7_2025_08_28.nc"
    assert necofs.necofs_collection(hind) == "Seaplan_33_Hindcast_v1"
    assert necofs.necofs_collection(hist) == "necofs_history"
    assert necofs.necofs_collection(ARCHIVE_URL) == "NECOFS_GOM"
    assert necofs.necofs_collection(necofs.NECOFS_GOM7_URL) == "NECOFS_GOM7_FORECAST"
    assert necofs.necofs_collection("/data/local.nc") is None


def test_product_ids():
    base = necofs.NECOFS_HISTORY_BASE
    assert necofs.necofs_product_id(f"{base}/NECOFS_GOM7_2025_08_28.nc") == (
        "necofs_history"
    )
    assert necofs.necofs_product_id(necofs.NECOFS_GOM7_URL) == "necofs_gom7_forecast"
    assert necofs.necofs_product_id(ARCHIVE_URL) == "necofs_gom7_archive"
    assert (
        necofs.necofs_product_id(f"{necofs.NECOFS_HINDCAST_BASE}/2016/gom3_201601.nc")
        == "necofs_seaplan_hindcast"
    )
    assert necofs.necofs_product_id("/data/local.nc") == "necofs_file"


def test_a_cache_purge_keeps_the_archives(monkeypatch, tmp_path):
    import asyncio
    import sys

    sys.path.insert(0, "service")
    from forcingkit_serve import main

    monkeypatch.setenv("FORCINGKIT_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("FORCINGKIT_HFRADAR_ARCHIVE", raising=False)
    # A local NWPS archive nested in a cache subdirectory keeps that directory.
    monkeypatch.setenv("FORCINGKIT_NWPS_ARCHIVE", f"file://{tmp_path}/archive/nwps")
    # The HF radar archive sits at its default place, the cache's hfradar directory.
    kept = [
        tmp_path / "upstream" / "necofs" / "0123" / "file.json",
        tmp_path / "hfradar" / "2025" / "day.nc",
        tmp_path / "archive" / "nwps" / "okx.grib2",
    ]
    for path in kept:
        path.parent.mkdir(parents=True)
        path.write_text("{}")
    (tmp_path / "obc_0123.zarr").mkdir()
    (tmp_path / "donor.nc").write_text("")
    asyncio.run(main.purge_cache())
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "archive",
        "hfradar",
        "upstream",
    ]
    assert all(path.is_file() for path in kept)
