# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

import nooa_officeqa as officeqa
from notebooks import notebook_setup as setup

EXAMPLE = Path(__file__).resolve().parents[1]
INDEX_PATH = "indexes/nemotron-3.5-embed-1b"
INDEX_FILE = "blocks.lance/_versions/1.manifest"
INDEX_BYTES = b"ok"


def write_manifest(path: Path, release: setup.Release, *, name: str = INDEX_FILE) -> str:
    payload = json.dumps(
        {
            "schema_version": 1,
            "dataset_repository": setup.DATASET_REPOSITORY,
            "source_corpus_revision": release.corpus_revision,
            "source_corpus_path": "parsed_corpus/jsons",
            "embedding": {"model": release.embedding_model},
            "build_versions": {"nemo_retriever": release.retriever_version, "lancedb": release.lancedb_version},
            "lancedb": {"table_name": "blocks", "rows": setup.BLOCK_COUNT, "documents": setup.REPORT_COUNT},
            "files": {
                "root_dir": "blocks.lance",
                "file_count": 1,
                "total_bytes": len(INDEX_BYTES),
                "entries": [
                    {"path": name, "size_bytes": len(INDEX_BYTES), "sha256": hashlib.sha256(INDEX_BYTES).hexdigest()},
                ],
            },
        }
    ).encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


@pytest.fixture(autouse=True)
def hub(monkeypatch):
    monkeypatch.delenv("OFFICEQA_NOTEBOOK_RELEASE", raising=False)
    manifest = Mock(side_effect=AssertionError("Unexpected manifest download"))
    snapshot = Mock(side_effect=AssertionError("Unexpected snapshot download"))
    monkeypatch.setattr(setup, "hf_hub_download", manifest)
    monkeypatch.setattr(setup, "snapshot_download", snapshot)
    return manifest, snapshot


@pytest.fixture
def published(tmp_path, monkeypatch, hub):
    manifest, snapshot = hub
    manifest_path = tmp_path / "manifest.json"
    release = setup.load_release(EXAMPLE)
    release = replace(release, index_manifest_sha256=write_manifest(manifest_path, release))

    def download(repo_id, *, local_dir, **kwargs):
        target = Path(local_dir) / INDEX_PATH / INDEX_FILE
        target.parent.mkdir(parents=True)
        target.write_bytes(INDEX_BYTES)
        return str(local_dir)

    manifest.configure_mock(side_effect=None, return_value=str(manifest_path))
    snapshot.side_effect = download
    monkeypatch.setattr(setup, "_validate_index", lambda *args: None)
    return release


def test_release_requires_the_exact_retriever_package_pin(tmp_path, monkeypatch):
    manifest = json.loads((EXAMPLE / "configs/notebook_release.json").read_text(encoding="utf-8"))
    manifest["retriever_version"] = "26.12.2"
    release = tmp_path / "release.json"
    release.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setenv("OFFICEQA_NOTEBOOK_RELEASE", str(release))

    with pytest.raises(ValueError, match="pinned NeMo Retriever version"):
        setup.load_release(EXAMPLE)


def test_default_release_points_to_published_databricks_index():
    release = setup.load_release(EXAMPLE)
    assert release.index_repository == "databricks/officeqa-pro-v2"
    assert release.index_path == INDEX_PATH
    assert len(release.index_revision) == 40
    assert len(release.index_manifest_sha256) == 64


def test_setup_explains_how_to_fix_a_mismatched_embedding_model(tmp_path, monkeypatch):
    release = setup.load_release(EXAMPLE)
    monkeypatch.setenv("EMBEDDING_MODEL", "other-model")

    with pytest.raises(setup.SetupUnavailable) as error:
        setup.prepare_setup(tmp_path, release)

    message = str(error.value)
    assert "EMBEDDING_MODEL" in message
    assert release.embedding_model in message
    assert "rerun Setup" in message


def test_parallel_setup_reuses_verified_download(tmp_path, published, hub):
    release = published
    manifest, snapshot = hub
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (pool.submit(setup.prepare_index, tmp_path, release) for _ in range(2))
        index = first.result()
        assert second.result() == index
    assert index == tmp_path / "data/index"
    for fetch in (manifest, snapshot):
        assert fetch.call_count == 1
        assert fetch.call_args.args[0] == release.index_repository
        assert fetch.call_args.kwargs["repo_type"] == "dataset"
        assert fetch.call_args.kwargs["revision"] == release.index_revision
    assert manifest.call_args.args[1] == f"{INDEX_PATH}/manifest.json"
    assert snapshot.call_args.kwargs["allow_patterns"] == [f"{INDEX_PATH}/{INDEX_FILE}"]

    file = index / INDEX_FILE
    file.write_bytes(b"no")
    assert setup.prepare_index(tmp_path, release) == index
    assert file.read_bytes() == INDEX_BYTES


def test_gated_index_access_error_explains_how_to_retry(tmp_path, monkeypatch, hub):
    manifest, snapshot = hub
    manifest.side_effect = setup.GatedRepoError("Access denied", response=Mock(status_code=403, headers={}))
    monkeypatch.setattr(setup, "get_token", lambda: None)
    with pytest.raises(setup.SetupUnavailable, match="Check your Hugging Face token"):
        setup.prepare_setup(tmp_path, setup.load_release(EXAMPLE), get_hf_token=lambda: "test-hf-token")
    snapshot.assert_not_called()


@pytest.fixture
def convert_reports(monkeypatch):
    monkeypatch.setattr(officeqa, "REPORT_COUNT", 1)

    def convert(command, *, cwd, check, env):
        assert env["HF_TOKEN"] == "test-hf-token"
        assert "HF_TOKEN" not in os.environ
        assert command[1:] == ["scripts/download_data.py"] and check
        (cwd / officeqa.CORPUS).mkdir(parents=True)
        (cwd / officeqa.CORPUS / "report.txt").write_text("report", encoding="utf-8")
        (cwd / officeqa.CORPUS_RECEIPT).write_text(officeqa.CORPUS_VERSION, encoding="utf-8")

    monkeypatch.setattr(setup.subprocess, "run", convert)


def test_missing_index_and_corpus_share_one_prompted_token(tmp_path, monkeypatch, published, hub, convert_reports):
    manifest, snapshot = hub
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(setup, "get_token", lambda: None)
    release = published
    prompt = Mock(return_value="test-hf-token")

    paths = setup.prepare_setup(tmp_path, release, get_hf_token=prompt)
    assert paths.index == tmp_path / setup.INDEX
    assert setup.prepare_setup(tmp_path, release, get_hf_token=prompt) == paths
    prompt.assert_called_once_with()
    assert "HF_TOKEN" not in os.environ
    for fetch in (manifest, snapshot):
        assert fetch.call_count == 1
        assert fetch.call_args.kwargs["token"] == "test-hf-token"


def test_notebook_waits_for_and_reuses_the_brev_download(tmp_path, monkeypatch, published, hub, convert_reports):
    tmp_path = tmp_path.resolve()
    fetching = Event()
    checking = Event()
    lock_calls = []
    real_lock = setup._lock
    manifest, snapshot = hub
    download_snapshot = snapshot.side_effect

    @contextmanager
    def lock(path):
        lock_calls.append(path)
        if len(lock_calls) == 2:
            checking.set()
        with real_lock(path):
            yield

    def download(*args, **kwargs):
        fetching.set()
        assert checking.wait(timeout=5)
        return download_snapshot(*args, **kwargs)

    release = published
    monkeypatch.setattr(setup, "_lock", lock)
    snapshot.side_effect = download
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(setup, "get_token", lambda: None)
    get_hf_token = Mock(return_value="test-hf-token")
    with ThreadPoolExecutor(max_workers=1) as pool:
        download_job = pool.submit(setup.prepare_index, tmp_path, release)
        assert fetching.wait(timeout=5)
        paths = setup.prepare_setup(tmp_path, release, get_hf_token=get_hf_token)
        assert download_job.result() == paths.index
    get_hf_token.assert_called_once_with()
    assert setup.prepare_setup(tmp_path, release, get_hf_token=get_hf_token) == paths
    get_hf_token.assert_called_once_with()
    assert paths == setup.SetupPaths(tmp_path / setup.CORPUS, tmp_path / setup.INDEX)
    assert lock_calls[:2] == [tmp_path / setup.INDEX_LOCK] * 2
    assert manifest.call_count == snapshot.call_count == 1
    assert officeqa.corpus_ready(tmp_path)

    (paths.index / INDEX_FILE).write_bytes(b"no")
    with pytest.raises(setup.SetupUnavailable, match="verified search index is unavailable"):
        setup.prepare_setup(tmp_path, release)
    assert manifest.call_count == snapshot.call_count == 1


def test_notebook_can_use_a_matching_local_index(tmp_path, monkeypatch):
    release = setup.load_release(EXAMPLE)
    index = tmp_path.resolve() / setup.INDEX
    (index / "blocks.lance").mkdir(parents=True)
    monkeypatch.setattr(setup, "corpus_ready", lambda root: True)
    validated = []
    monkeypatch.setattr(setup, "_validate_index", lambda path, release: validated.append(path))

    assert setup.prepare_setup(tmp_path, release, use_local_index=True).index == index
    assert validated == [index]


def test_rejects_manifest_checksum_before_fetching_snapshot(tmp_path, published, hub):
    with pytest.raises(ValueError, match="checksum"):
        setup.prepare_index(tmp_path, replace(published, index_manifest_sha256="0" * 64))

    hub[1].assert_not_called()
    assert not (tmp_path / "data/index").exists()


@pytest.mark.parametrize("invalid_path", ["blocks.lance/../../escape", "answer.csv"])
def test_rejects_unsafe_manifest_paths_before_fetching_snapshot(tmp_path, published, hub, invalid_path):
    manifest, snapshot = hub
    digest = write_manifest(Path(manifest.return_value), published, name=invalid_path)
    release = replace(published, index_manifest_sha256=digest)

    with pytest.raises(ValueError, match="unexpected file"):
        setup.prepare_index(tmp_path, release)

    snapshot.assert_not_called()
    assert not (tmp_path / "data/index").exists()
    assert not (tmp_path / "escape").exists()


def test_rejects_corrupted_snapshot_files_before_installing(tmp_path, published, hub):
    _, snapshot = hub
    download_snapshot = snapshot.side_effect

    def download(*args, **kwargs):
        destination = download_snapshot(*args, **kwargs)
        (Path(destination) / INDEX_PATH / INDEX_FILE).write_bytes(b"no")
        return destination

    snapshot.side_effect = download
    with pytest.raises(ValueError, match="pinned manifest"):
        setup.prepare_index(tmp_path, published)

    assert not (tmp_path / "data/index").exists()


def test_setup_preserves_an_existing_local_index(tmp_path):
    index = tmp_path / "data/index"
    index.mkdir(parents=True)
    (index / "custom").touch()
    with pytest.raises(setup.SetupUnavailable, match="existing"):
        setup.prepare_index(tmp_path, setup.load_release(EXAMPLE))
    assert (index / "custom").is_file()
