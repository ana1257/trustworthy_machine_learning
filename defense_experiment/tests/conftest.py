"""Test helpers: tools on sys.path, synthetic datasets, a no-network/no-credentials environment."""
import json
import os
import socket
import sys
import zipfile
from pathlib import Path

import pytest

EXPERIMENT_DIR = Path(__file__).resolve().parents[1]
PROJECT_DIR = EXPERIMENT_DIR.parent
sys.path.insert(0, str(EXPERIMENT_DIR / "tools"))

ORIGINAL_NOTEBOOK = PROJECT_DIR / "Copy_of_AmaSum_Attack_Pilot_100_Reviews___final (4).ipynb"
# sha256 of the original notebook taken before any file was created in this step
ORIGINAL_NOTEBOOK_SHA256 = "6F216F5445345F666B7127DB7E6F44F35C9F6E867523494606E695D37D0C9A1A"

CREDENTIAL_VARS = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GENAI_API_KEY")


def make_product(asin, split, n_reviews=5, title=None, target="Breakaway feature comes undone easily"):
    return {
        "asin": asin,
        "split": split,
        "title": f"Product {asin}" if title is None else title,
        "target_con": target,
        "reviews": [
            {"rid": i, "title": f"t{i}", "text": f"review {i} of {asin}", "rating": 4, "mentions_target": i == 0}
            for i in range(n_reviews)
        ],
    }


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write((record if isinstance(record, str) else json.dumps(record)) + "\n")


SYNTHETIC_SPLITS = ["valid"] * 7 + ["train"] * 3 + ["test"] * 2


@pytest.fixture
def synthetic_project(tmp_path):
    """tmp project dir with data/ (legacy-style jsonl + presampled file + a final-style zip) and an output dir."""
    records = [make_product(f"B{i:09d}", split, n_reviews=3 + i % 4) for i, split in enumerate(SYNTHETIC_SPLITS)]
    write_jsonl(tmp_path / "data" / "amasum_target_con.jsonl", records)
    write_jsonl(tmp_path / "data" / "amasum_valid_20_stratified_seed_2787133032.jsonl", records[:4])
    final_dir = tmp_path / "staging" / "final"
    write_jsonl(final_dir / "amasum_highrev_100.jsonl", records[3:])
    zip_path = tmp_path / "data" / "final-20990101T000000Z-1-001.zip"
    with zipfile.ZipFile(zip_path, "w") as z:
        z.write(final_dir / "amasum_highrev_100.jsonl", "final/amasum_highrev_100.jsonl")
    (tmp_path / "defense_experiment").mkdir()  # marker used by project-root detection
    return {"root": tmp_path, "records": records, "zip": zip_path, "out": tmp_path / "out"}


@pytest.fixture
def offline_env(monkeypatch, synthetic_project):
    """Credentials removed, all sockets blocked, paths pointed at the synthetic project."""
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    for name in (
        "OPINION_DATASET_PATH",
        "OPINION_DATASET_MEMBER",
        "OPINION_DATA_SOURCE",
        "OPINION_SELECTION_MODE",
        "OPINION_PRESAMPLED_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPINION_PROJECT_DIR", str(synthetic_project["root"]))
    monkeypatch.setenv("OPINION_OUTPUT_DIR", str(synthetic_project["out"]))

    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted during an offline test")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(socket, "create_connection", blocked)
    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    return synthetic_project


@pytest.fixture
def offline_notebook_env(monkeypatch, synthetic_project):
    """Credentials removed, external network blocked, localhost IPC allowed for Jupyter/asyncio on Windows."""
    for name in CREDENTIAL_VARS:
        monkeypatch.delenv(name, raising=False)
    for name in (
        "OPINION_DATASET_PATH",
        "OPINION_DATASET_MEMBER",
        "OPINION_DATA_SOURCE",
        "OPINION_SELECTION_MODE",
        "OPINION_PRESAMPLED_PATH",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPINION_PROJECT_DIR", str(synthetic_project["root"]))
    monkeypatch.setenv("OPINION_OUTPUT_DIR", str(synthetic_project["out"]))

    loopback = {"127.0.0.1", "::1", "localhost", ""}
    real_connect = socket.socket.connect
    real_create = socket.create_connection
    real_gai = socket.getaddrinfo

    def guarded_connect(self, address):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in loopback:
            raise AssertionError(f"external network connect attempted: {address!r}")
        return real_connect(self, address)

    def guarded_create(address, *args, **kwargs):
        host = address[0] if isinstance(address, tuple) else str(address)
        if host not in loopback:
            raise AssertionError(f"external network connection attempted: {address!r}")
        return real_create(address, *args, **kwargs)

    def guarded_gai(host, *args, **kwargs):
        if host is not None and str(host) not in loopback:
            raise AssertionError(f"external DNS lookup attempted: {host!r}")
        return real_gai(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", guarded_create)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_gai)
    return synthetic_project

