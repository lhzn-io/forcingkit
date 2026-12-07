import os

import pytest

from forcingkit import settings

ALL_NAMES = [
    "FORCINGKIT_CACHE_DIR",
    "ECODATA_CACHE_CACHE_DIR",
    "FORCINGKIT_MAX_WORKERS",
    "TOPOBATHYKIT_URL",
    "TOPOBATHYSIM_URL",
    "ECODATA_CACHE_MAX_WORKERS",
]


@pytest.fixture
def clean_env(monkeypatch, tmp_path):
    """No forcingkit variables set, HOME in a temporary directory, warnings re-armed."""
    for name in ALL_NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(settings, "_warned", set())
    return tmp_path


def test_default_cache_dir_is_forcingkit(clean_env):
    assert settings.cache_dir() == os.path.join(str(clean_env), ".cache", "forcingkit")
    assert settings.cache_dir("noaa") == os.path.join(
        str(clean_env), ".cache", "forcingkit", "noaa"
    )


def test_new_name_wins_over_legacy_names(clean_env, monkeypatch):
    monkeypatch.setenv("FORCINGKIT_CACHE_DIR", "/new")
    monkeypatch.setenv("ECODATA_CACHE_CACHE_DIR", "/old")
    assert settings.cache_dir() == "/new"


def test_legacy_cache_name_still_read_with_a_warning(clean_env, monkeypatch):
    monkeypatch.setenv("ECODATA_CACHE_CACHE_DIR", "/old")
    with pytest.warns(
        FutureWarning,
        match="ECODATA_CACHE_CACHE_DIR is deprecated; use FORCINGKIT_CACHE_DIR",
    ):
        assert settings.cache_dir("erddap") == os.path.join("/old", "erddap")


def test_legacy_cache_directory_used_until_moved(clean_env):
    legacy = clean_env / ".cache" / "ecodata-cache"
    legacy.mkdir(parents=True)
    with pytest.warns(FutureWarning, match="move the directory"):
        assert settings.cache_dir() == str(legacy)
    (clean_env / ".cache" / "forcingkit").mkdir()
    assert settings.cache_dir() == str(clean_env / ".cache" / "forcingkit")


def test_max_workers(clean_env, monkeypatch):
    assert settings.max_workers() == 4
    monkeypatch.setenv("ECODATA_CACHE_MAX_WORKERS", "2")
    with pytest.warns(FutureWarning):
        assert settings.max_workers() == 2
    monkeypatch.setenv("FORCINGKIT_MAX_WORKERS", "8")
    assert settings.max_workers() == 8


def test_topobathykit_url_reads_the_old_name(clean_env, monkeypatch):
    monkeypatch.delenv("TOPOBATHYKIT_URL", raising=False)
    monkeypatch.setenv("TOPOBATHYSIM_URL", "http://old:9595")
    with pytest.warns(
        FutureWarning, match="TOPOBATHYSIM_URL is deprecated; use TOPOBATHYKIT_URL"
    ):
        assert (
            settings.env("TOPOBATHYKIT_URL", "http://localhost:9595")
            == "http://old:9595"
        )


def test_archive_roots(clean_env, monkeypatch):
    for name in (
        "FORCINGKIT_UPSTREAM_ARCHIVE",
        "FORCINGKIT_HFRADAR_ARCHIVE",
        "FORCINGKIT_NWPS_ARCHIVE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FORCINGKIT_CACHE_DIR", "/cache")
    assert settings.archive_roots() == ["/cache/upstream", "/cache/hfradar"]
    monkeypatch.setenv("FORCINGKIT_HFRADAR_ARCHIVE", "/archive/hfradar")
    # A remote NWPS archive is not local, so the purge has nothing to keep for it.
    monkeypatch.setenv("FORCINGKIT_NWPS_ARCHIVE", "gs://bucket/nwps")
    assert settings.archive_roots() == ["/cache/upstream", "/archive/hfradar"]
    monkeypatch.setenv("FORCINGKIT_NWPS_ARCHIVE", "file:///archive/nwps")
    assert settings.archive_roots()[-1] == "/archive/nwps"
