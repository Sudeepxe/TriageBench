"""Regression tests for scripts/download_dataset.py.

`make inspect-sample` and `make download-full` used to stop with
KeyError: 'download' before any request was sent, because the script looked
for the top-level `download` section inside `dataset`. These tests resolve
every target against the real configs/dataset.yaml, with no network access.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("download_dataset", REPO_ROOT / "scripts" / "download_dataset.py")
download_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(download_dataset)

PAYLOAD = b"pinned upstream bytes"


@pytest.mark.parametrize(
    ("which", "dest", "filename"),
    [
        ("sample", "data/raw/sample_data.csv", "sample_data.csv"),
        ("full_archive", "data/raw/Eclipse_dataset.zip", "Eclipse_dataset.zip"),
        ("readme", "data/raw/upstream_README.md", "README.md"),
    ],
)
def test_every_target_resolves_against_the_real_config(which, dest, filename):
    file_cfg, path, url = download_dataset.resolve_target(download_dataset.load_config(), which)
    assert path == REPO_ROOT / dest
    assert url == f"https://zenodo.org/api/records/15348468/files/{filename}/content"
    assert len(file_cfg["md5"]) == 32


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run main() for the sample against a temporary repository root."""
    cfg = download_dataset.load_config()
    cfg["dataset"]["files"]["sample"]["md5"] = hashlib.md5(PAYLOAD).hexdigest()
    monkeypatch.setattr(download_dataset, "load_config", lambda: cfg)
    monkeypatch.setattr(download_dataset, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["download_dataset.py", "sample"])
    calls = []

    def run(served: bytes):
        def fake_download(url, dest):
            calls.append(url)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(served)

        monkeypatch.setattr(download_dataset, "download", fake_download)
        download_dataset.main()

    return run, calls, tmp_path / "data" / "raw" / "sample_data.csv"


def test_verified_file_is_kept_and_not_downloaded_again(run_main):
    run, calls, dest = run_main
    run(PAYLOAD)
    run(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD
    assert len(calls) == 1


def test_checksum_mismatch_deletes_the_file_and_exits(run_main):
    run, _, dest = run_main
    with pytest.raises(SystemExit) as exc:
        run(b"something else")
    assert exc.value.code == 1
    assert not dest.exists()


def test_corrupt_existing_file_is_replaced(run_main):
    run, calls, dest = run_main
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"truncated")
    run(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD
    assert len(calls) == 1
