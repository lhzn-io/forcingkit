import pytest


@pytest.fixture(autouse=True)
def _no_necofs_archive(monkeypatch):
    """Unit tests serve made-up files under real archive URLs; with the upstream archive on they
    would write vintages for those URLs into whatever archive directory is set. Tests of the
    archive turn it on with a temporary directory (test_necofs_slabs.py)."""
    monkeypatch.setenv("FORCINGKIT_NECOFS_ARCHIVE", "0")
    monkeypatch.delenv("FORCINGKIT_UPSTREAM_ARCHIVE", raising=False)
