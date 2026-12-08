"""Read-through archive of NECOFS column slabs: the values of one variable at a set of mesh columns (nodes or
elements), every layer, for a block of CHUNK_RECORDS records of one file, or the whole of a static variable.

A z-v3 parent store and a native volume subset both read a box's columns from SMAST's THREDDS server. Before this
archive, any change to a product key (a new pass's box, new z levels, dr against pin) read those columns again. Here
each file's columns are kept under ``<upstream archive>/necofs/<url digest>/<vintage>/``, one ``.npz`` per variable
and record block holding the sorted column indices read so far, when each record of each column was fetched (so a
product can name its download time), and the values. A later request reads from the server only the columns and records the entry lacks, and merges them in;
boxes that overlap share their columns. Nothing is evicted: products cite the vintages they were built from (their
``upstream`` attribute), so the bytes behind a biologger track or a coastal-sim run stay on record.

SMAST's read time follows the records and layers a request touches far more than the columns: on 2026-12-07 a 6 h
read of 25,495 columns of `u` took 7.8 s cold and 0.8 s warm, against 12.3 s for the whole domain. So a miss reads
only the records asked for, never the rest of the block.

Only SMAST's archive products are kept: the Seaplan hindcast, the monthly GOM7 archive and the GOM7 daily history,
each written once. The rolling forecast is rewritten every cycle and is not kept (the caller passes no cache).
Each file's entries belong to a vintage, identified by a fingerprint (time axis length and ends, mesh sizes and the
global attributes from ``.das``) that the caller takes from the already opened file at no extra request. A file that
SMAST rewrote gets a new vintage; the old one is sealed with a sha256 manifest and kept, never written again. Within
a vintage, entries only grow: the value of a column and record, once written, never changes.
"""

import hashlib
import json
import logging
import os
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Iterator, Optional

import numpy as np

fcntl: Optional[ModuleType]
try:
    import fcntl
except ImportError:  # Windows: threads in one process are still serialized
    fcntl = None

logger = logging.getLogger(__name__)

# Bump when the layout or meaning of an entry changes; entries of another schema are dropped.
SLAB_SCHEMA = "necofs-slabs-v1"
# Records per entry. A daily history file holds 24 records, so one entry per variable; a monthly file holds about 30.
CHUNK_RECORDS = 24

_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_LOCK = threading.Lock()

# An entry: sorted column indices (n,); when each record of each column was fetched (records, n; UTC epoch
# seconds, 0 = not held); values (records, ..., n).
Entry = tuple[np.ndarray, np.ndarray, np.ndarray]


def _lock(path: Path) -> threading.Lock:
    """One lock per entry within this process, so two threads merging into one entry do not drop each other's
    columns. Across processes the last writer wins, which loses columns but never corrupts values."""
    with _LOCKS_LOCK:
        return _LOCKS.setdefault(str(path), threading.Lock())


def _write_json(path: Path, value: Any) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(value, indent=1, sort_keys=True, default=str))
    os.replace(tmp, path)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@contextmanager
def _file_lock(directory: Path) -> Iterator[None]:
    """An exclusive lock on `directory` across threads and processes (flock on `.lock`), held
    while a file's vintages are compared, created or sealed."""
    directory.mkdir(parents=True, exist_ok=True)
    with _lock(directory):
        with open(directory / ".lock", "a") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle, fcntl.LOCK_UN)


def _changed_keys(old: Any, new: Any, prefix: str = "") -> list[str]:
    """The keys (dotted) whose values differ between two fingerprints."""
    if isinstance(old, dict) and isinstance(new, dict):
        out: list[str] = []
        for k in sorted(set(old) | set(new)):
            out += _changed_keys(old.get(k), new.get(k), f"{prefix}{k}.")
        return out
    return [] if old == new else [prefix.rstrip(".")]


def seal(vintage_dir: Path) -> None:
    """Close a vintage for good: write ``sealed.json`` (time and a sha256 manifest of its
    entries) and make the entry files read-only. A sealed vintage is never written again."""
    manifest = {}
    for path in sorted(vintage_dir.rglob("*.npz")):
        if path.name.startswith("."):
            continue
        manifest[str(path.relative_to(vintage_dir))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        path.chmod(0o444)
    _write_json(
        vintage_dir / "sealed.json",
        {"sealed_utc": _utc_now().isoformat(timespec="seconds"), "files": manifest},
    )


class SlabCache:
    """The archive of one remote file, under `file_dir`, and its current vintage for `fingerprint`
    (any JSON-able dict).

    ``file.json`` lists the file's vintages in order. When `fingerprint` matches the current
    vintage, that vintage is used (its ``last_verified`` is updated at most daily). When it does
    not, the current vintage is sealed (`seal`) and a new vintage, named for the time it was first
    seen and the fingerprint's digest, becomes current. Old vintages stay readable."""

    def __init__(
        self,
        file_dir: Path,
        fingerprint: dict[str, Any],
        meta: Optional[dict[str, Any]] = None,
    ):
        self.file_dir = Path(file_dir)
        self.fingerprint = {"schema": SLAB_SCHEMA, **fingerprint}
        self.hits = 0  # requests the entry answered whole
        self.columns_read = 0  # columns read from the server, summed over requests
        # (first, last) fetch time, UTC epoch seconds, of the records served so far.
        self.retrieved: Optional[tuple[int, int]] = None
        text = json.dumps(self.fingerprint, sort_keys=True, default=str)
        digest = hashlib.sha256(text.encode()).hexdigest()[:8]
        now = _utc_now()
        with _file_lock(self.file_dir):
            index_path = self.file_dir / "file.json"
            index: dict[str, Any] = {**(meta or {}), "vintages": [], "current": None}
            if index_path.is_file():
                index = {**index, **json.loads(index_path.read_text())}
            current = index["current"]
            entry = next((v for v in index["vintages"] if v["id"] == current), None)
            if entry is not None and entry["digest"] == digest:
                self.vintage = str(current)
                stamp = self.file_dir / self.vintage / "fingerprint.json"
                record = json.loads(stamp.read_text())
                verified = datetime.fromisoformat(record["last_verified"])
                if now - verified > timedelta(days=1):
                    record["last_verified"] = now.isoformat(timespec="seconds")
                    _write_json(stamp, record)
            else:
                self.vintage = f"v{now:%Y%m%dT%H%M%SZ}-{digest}"
                vintage_dir = self.file_dir / self.vintage
                vintage_dir.mkdir(parents=True, exist_ok=True)
                stamp_now = now.isoformat(timespec="seconds")
                _write_json(
                    vintage_dir / "fingerprint.json",
                    {
                        "fingerprint": self.fingerprint,
                        "digest": digest,
                        "first_seen": stamp_now,
                        "last_verified": stamp_now,
                    },
                )
                if entry is not None:
                    old_dir = self.file_dir / str(current)
                    old = json.loads((old_dir / "fingerprint.json").read_text())
                    changed = _changed_keys(old["fingerprint"], self.fingerprint)
                    seal(old_dir)
                    entry["superseded_utc"] = stamp_now
                    logger.warning(
                        f"NECOFS upstream file in {self.file_dir} changed ({', '.join(changed)}); "
                        f"vintage {current} sealed, {self.vintage} is current"
                    )
                index["vintages"].append(
                    {"id": self.vintage, "digest": digest, "first_seen": stamp_now}
                )
                index["current"] = self.vintage
                _write_json(index_path, index)
        self.root = self.file_dir / self.vintage

    def _path(self, name: str, chunk: Optional[int]) -> Path:
        return (
            self.root / name / ("static.npz" if chunk is None else f"{chunk:05d}.npz")
        )

    def columns(
        self,
        name: str,
        idx: np.ndarray,
        chunk: Optional[int],
        read: Callable[[np.ndarray, slice], np.ndarray],
        records: Optional[slice] = None,
        length: int = CHUNK_RECORDS,
    ) -> np.ndarray:
        """`name` at the sorted, unique column indices `idx` (last axis).

        For record block `chunk` (the file's records chunk * CHUNK_RECORDS onward, `length` of them): the block's
        `records` (a slice within the block, default all), shaped (records, ..., idx.size). For a static variable
        (`chunk` None): (..., idx.size). `read(missing, span)` reads columns `missing` of the records `span` from
        the server, shaped like the result (static: `span` is slice(0, 1) and is ignored). A miss reads only the
        span from the first to the last record that lacks a requested column, and only the columns lacking."""
        idx = np.asarray(idx, dtype=np.int64)
        static = chunk is None
        if static:
            records, length = slice(0, 1), 1
        elif records is None:
            records = slice(0, length)
        path = self._path(name, chunk)
        with _lock(path):
            entry = self._load(path)
            if entry is None:
                cols = np.empty(0, dtype=np.int64)
                fetched = np.zeros((length, 0), dtype=np.int64)
                data: Optional[np.ndarray] = None
            else:
                cols, fetched, data = entry
            pos = np.searchsorted(cols, idx)
            known = pos < cols.size
            known[known] = cols[pos[known]] == idx[known]
            # Records of the request that lack any requested column.
            if known.all() and data is not None:
                need = np.flatnonzero(~(fetched[records][:, pos] > 0).all(axis=1))
            else:
                need = np.arange(records.stop - records.start)
            if need.size == 0:
                self.hits += 1
            else:
                span = slice(records.start + need[0], records.start + need[-1] + 1)
                complete = known.copy()
                complete[known] = (fetched[span][:, pos[known]] > 0).all(axis=0)
                missing = idx[~complete]
                now = int(_utc_now().timestamp())
                new = np.asarray(read(missing, span))
                if static:
                    new = new[None]
                self.columns_read += int(missing.size)
                add = np.setdiff1d(missing, cols, assume_unique=True)
                if data is None:
                    data = np.full(
                        (length,) + new.shape[1:-1] + (0,), np.nan, new.dtype
                    )
                if add.size:
                    order = np.argsort(np.concatenate([cols, add]), kind="stable")
                    cols = np.concatenate([cols, add])[order]
                    pad = np.full(data.shape[:-1] + (add.size,), np.nan, data.dtype)
                    data = np.take(np.concatenate([data, pad], axis=-1), order, axis=-1)
                    fetched = np.concatenate(
                        [fetched, np.zeros((length, add.size), dtype=np.int64)], axis=1
                    )[:, order]
                at = np.searchsorted(cols, missing)
                data[span][..., at] = new
                fetched[span][:, at] = now
                self._store(path, (cols, fetched, data))
            assert data is not None
            pos = np.searchsorted(cols, idx)
            out = np.take(data[records], pos, axis=-1)
            if not static:
                times = fetched[records][:, pos]
                self._retrieved(int(times.min()), int(times.max()))
        return out[0] if static else out

    def _retrieved(self, first: int, last: int) -> None:
        if self.retrieved is None:
            self.retrieved = (first, last)
        else:
            self.retrieved = (
                min(self.retrieved[0], first),
                max(self.retrieved[1], last),
            )

    def server_modified_utc(self, read: Callable[[], Optional[str]]) -> Optional[str]:
        """When the server last wrote this vintage's file, kept in the vintage's
        ``fingerprint.json``. `read` asks the server, and is called only while no date is kept:
        once per vintage, or again after a read that gave none. A file the server rewrites gets a
        new fingerprint and so a new vintage, whose date is read afresh."""
        stamp = self.file_dir / self.vintage / "fingerprint.json"
        kept = json.loads(stamp.read_text()).get("server_modified_utc")
        if kept:
            return str(kept)
        value = read()
        if value:
            try:
                with _file_lock(self.file_dir):
                    record = json.loads(stamp.read_text())
                    record["server_modified_utc"] = value
                    _write_json(stamp, record)
            except OSError as exc:
                # The date is still returned; it is read again next time.
                logger.warning(f"NECOFS vintage date not kept in {stamp} ({exc})")
        return value

    def retrieved_utc(self) -> Optional[list[str]]:
        """[first, last] time (ISO 8601 UTC) at which the records this object served were fetched
        from the server, over every time-varying request so far; None before any."""
        if self.retrieved is None:
            return None
        return [
            datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds")
            for t in self.retrieved
        ]

    @staticmethod
    def _load(path: Path) -> Optional[Entry]:
        if not path.is_file():
            return None
        try:
            with np.load(path) as z:
                return z["cols"], z["fetched"], z["data"]
        except Exception as exc:  # a damaged entry: read its columns again
            logger.warning(
                f"NECOFS upstream archive entry {path} not read ({exc}); reading again"
            )
            return None

    def _store(self, path: Path, entry: Entry) -> None:
        if (self.root / "sealed.json").exists():
            # Another process sealed this vintage since it was opened: its values are still
            # returned to this build, but the sealed vintage is not written.
            logger.warning(f"NECOFS vintage {self.root} was sealed; entry not written")
            return
        cols, fetched, data = entry
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(
            f".{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz"
        )
        np.savez(tmp, cols=cols, fetched=fetched, data=data)
        os.replace(tmp, path)


def utc_iso(t: Optional[datetime] = None) -> str:
    """`t` (now when None) as ISO 8601 UTC to the second, the form provenance times take."""
    return (t or _utc_now()).astimezone(timezone.utc).isoformat(timespec="seconds")


def upstream_attrs(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """A product's provenance attributes from its ``upstream`` entries: ``upstream`` (the entries,
    JSON), ``upstream_products`` (the distinct ``product_id`` values in order of use),
    ``upstream_collections`` (the distinct SMAST collection names in order of use; absent when no
    entry has one), ``upstream_modified_utc`` ([first, last] time the server last wrote the files
    read; absent when no entry says) and ``upstream_retrieved_utc`` ([first, last] time the
    records were fetched from the server, over every entry; absent when no entry says)."""
    attrs: dict[str, Any] = {"upstream": json.dumps(entries)}
    products = [e["product_id"] for e in entries if e.get("product_id")]
    attrs["upstream_products"] = list(dict.fromkeys(products))
    collections = [e["collection"] for e in entries if e.get("collection")]
    if collections:
        attrs["upstream_collections"] = list(dict.fromkeys(collections))
    modified = [e["modified_utc"] for e in entries if e.get("modified_utc")]
    if modified:
        attrs["upstream_modified_utc"] = [min(modified), max(modified)]
    times = [t for e in entries for t in (e.get("retrieved_utc") or [])]
    if times:
        attrs["upstream_retrieved_utc"] = [min(times), max(times)]
    return attrs
