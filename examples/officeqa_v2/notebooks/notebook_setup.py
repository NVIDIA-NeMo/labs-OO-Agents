# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the report corpus and verify the notebook's prebuilt search index."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath

from huggingface_hub import get_token, hf_hub_download, snapshot_download
from huggingface_hub.errors import GatedRepoError

from nooa_officeqa import (
    CORPUS,
    CORPUS_FORMAT,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    INDEX,
    INDEX_LOCK,
    REPORT_COUNT,
    corpus_ready,
)

BLOCK_COUNT = 225_470
INDEX_RECEIPT = ".officeqa-index.json"
INDEX_RETRY_GUIDANCE = "Check data/notebook-logs/index.log. Rerun scripts/setup_brev.sh from the OfficeQA example directory, then retry Setup."


class SetupUnavailable(RuntimeError):
    """The current release or machine cannot supply an input required to run the notebook."""


@dataclass(frozen=True)
class Release:
    index_repository: str
    index_revision: str
    index_path: str
    index_manifest_sha256: str
    corpus_revision: str
    corpus_format: str
    index_backend: str
    cuvs_enabled: bool
    embedding_model: str
    lancedb_version: str
    retriever_version: str


@dataclass(frozen=True)
class SetupPaths:
    corpus: Path
    index: Path


def load_release(root: Path) -> Release:
    """Validate the pinned Databricks index and matching Treasury corpus settings."""
    path = root / os.environ.get("OFFICEQA_NOTEBOOK_RELEASE", "configs/notebook_release.json")
    try:
        release = Release(**json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise SetupUnavailable(f"Notebook release manifest is missing: {path}") from exc
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid notebook release manifest: {path}") from exc
    if release.index_repository != DATASET_REPOSITORY:
        raise ValueError("Use the official OfficeQA dataset for the search index.")
    if release.corpus_revision != DATASET_REVISION or release.corpus_format != CORPUS_FORMAT:
        raise ValueError("The index must match this example's pinned dataset and text converter.")
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    if f"nemo-retriever=={release.retriever_version}" not in project["project"]["dependencies"]:
        raise ValueError("The index must match this example's pinned NeMo Retriever version.")
    for name, length in (("index_revision", 40), ("index_manifest_sha256", 64)):
        value = getattr(release, name)
        if not isinstance(value, str) or not re.fullmatch(rf"[a-f0-9]{{{length}}}", value):
            raise ValueError(f"{name} must be its published {length}-character hexadecimal pin.")
    if not isinstance(release.index_path, str) or not re.fullmatch(
        r"indexes/[a-zA-Z0-9][a-zA-Z0-9._-]*", release.index_path
    ):
        raise ValueError("index_path must name a directory under indexes/.")
    if release.index_backend != "lancedb-ivf-hnsw-sq" or release.cuvs_enabled is not False:
        raise ValueError("The notebook requires a LanceDB IVF_HNSW_SQ index without cuVS.")
    return release


@contextmanager
def _lock(path: Path):
    from nooa._platform import require_posix

    require_posix("OfficeQA notebook setup")
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def _sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _receipt(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _index_files(path: Path) -> dict[str, Path]:
    return {
        file.relative_to(path).as_posix(): file
        for file in path.rglob("*")
        if file.is_file() and file != path / INDEX_RECEIPT
    }


def _index_source(release: Release) -> dict[str, str]:
    return {
        "repository": release.index_repository,
        "revision": release.index_revision,
        "manifest_sha256": release.index_manifest_sha256,
    }


def _index_ready(path: Path, release: Release, *, check_hashes: bool = False) -> bool:
    receipt = _receipt(path / INDEX_RECEIPT)
    files = _index_files(path) if receipt else {}
    expected = receipt.get("files", {})
    return (
        bool(files)
        and receipt.get("source") == _index_source(release)
        and isinstance(expected, dict)
        and files.keys() == expected.keys()
        and all(file.is_relative_to(path / "blocks.lance") and not file.is_symlink() for file in files.values())
        and (not check_hashes or all(_sha256(file) == expected[name] for name, file in files.items()))
    )


def _read_index_manifest(path: Path, release: Release) -> dict[str, str]:
    if _sha256(path) != release.index_manifest_sha256:
        raise ValueError("Index manifest checksum mismatch. Check the pinned Hugging Face revision and manifest.")
    manifest = _receipt(path)
    try:
        matches_release = (
            manifest["schema_version"] == 1
            and manifest["dataset_repository"] == DATASET_REPOSITORY
            and manifest["source_corpus_revision"] == release.corpus_revision
            and manifest["source_corpus_path"] == "parsed_corpus/jsons"
            and manifest["embedding"]["model"] == release.embedding_model
            and manifest["build_versions"]["nemo_retriever"] == release.retriever_version
            and manifest["build_versions"]["lancedb"] == release.lancedb_version
            and manifest["lancedb"]["table_name"] == "blocks"
            and manifest["lancedb"]["rows"] == BLOCK_COUNT
            and manifest["lancedb"]["documents"] == REPORT_COUNT
            and manifest["files"]["root_dir"] == "blocks.lance"
        )
        entries = manifest["files"]["entries"]
        if not matches_release or not isinstance(entries, list) or not entries:
            raise ValueError(
                "Index manifest does not match the notebook's corpus, embedding model, or package versions."
            )
    except (KeyError, TypeError) as error:
        raise ValueError("Index manifest is missing provenance or file metadata.") from error

    files = {}
    total_bytes = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Index manifest contains an invalid file entry.")
        name, digest, size = entry.get("path"), entry.get("sha256"), entry.get("size_bytes")
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"blocks\.lance/[a-zA-Z0-9._/-]+", name)
            or PurePosixPath(name).as_posix() != name
            or ".." in PurePosixPath(name).parts
            or name in files
            or not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or type(size) is not int
            or size < 0
        ):
            raise ValueError(f"Index manifest contains an unexpected file: {name!r}.")
        files[name] = digest
        total_bytes += size
    if len(files) != manifest["files"].get("file_count") or total_bytes != manifest["files"].get("total_bytes"):
        raise ValueError("Index manifest file count or size does not match its entries.")
    return files


def _validate_index(path: Path, release: Release) -> None:
    import lancedb

    if version("lancedb") != release.lancedb_version:
        raise SetupUnavailable("The installed LanceDB version differs from the index manifest. Run uv sync --frozen.")
    if version("nemo-retriever") != release.retriever_version:
        raise SetupUnavailable(
            "The installed NeMo Retriever version differs from the index manifest. Run uv sync --frozen."
        )
    table = lancedb.connect(str(path)).open_table("blocks")
    if (table.schema.metadata or {}).get(b"nemo_retriever.embedding_model_name") != release.embedding_model.encode():
        raise ValueError("The index's embedding model does not match the release manifest.")
    indexes = {index.name: index.index_type for index in table.list_indices()}
    if indexes != {"vector_idx": "IvfHnswSq", "year_idx": "BTree", "kind_idx": "Bitmap"}:
        raise ValueError("The index does not have the expected vector and filter indexes.")
    if table.count_rows() != BLOCK_COUNT:
        raise ValueError(f"Expected {BLOCK_COUNT:,} indexed blocks from the full corpus.")


def prepare_index(root: Path, release: Release, *, token: str | None = None) -> Path:
    """Download the exact files in the pinned manifest and install the verified LanceDB index."""
    path = root / INDEX
    with _lock(root / INDEX_LOCK):
        if _index_ready(path, release, check_hashes=True):
            _validate_index(path, release)
            return path
        if path.exists() and _receipt(path / INDEX_RECEIPT).get("source") != _index_source(release):
            raise SetupUnavailable(
                f"{path.relative_to(root)} already contains an existing index. Move it aside to download this index."
            )
        manifest_path = Path(
            hf_hub_download(
                release.index_repository,
                f"{release.index_path}/manifest.json",
                repo_type="dataset",
                revision=release.index_revision,
                cache_dir=path.parent / ".officeqa-hub",
                token=token,
            )
        )
        expected = _read_index_manifest(manifest_path, release)
        download = path.parent / f".officeqa-{path.name}-{release.index_manifest_sha256}.download"
        print(f"Downloading the search index ({len(expected)} files) from Hugging Face…", flush=True)
        snapshot_download(
            release.index_repository,
            repo_type="dataset",
            revision=release.index_revision,
            allow_patterns=[f"{release.index_path}/{name}" for name in expected],
            local_dir=download,
            token=token,
        )
        staging = download / release.index_path
        print("Verifying the downloaded index files…", flush=True)
        files = _index_files(staging)
        if files.keys() != expected.keys() or any(
            file.is_symlink() or _sha256(file) != expected[name] for name, file in files.items()
        ):
            shutil.rmtree(download, ignore_errors=True)
            raise ValueError("Index files do not match the pinned manifest. Rerun Brev setup to download them again.")
        _validate_index(staging, release)
        (staging / INDEX_RECEIPT).write_text(
            json.dumps({"source": _index_source(release), "files": expected}),
            encoding="utf-8",
        )
        if path.exists():
            shutil.rmtree(path)
        staging.rename(path)
        shutil.rmtree(download, ignore_errors=True)
    return path


def prepare_setup(
    root: Path,
    release: Release,
    *,
    use_local_index: bool = False,
    get_hf_token: Callable[[], str] | None = None,
) -> SetupPaths:
    """Verify the prebuilt index and reuse the example's report converter."""
    root = root.resolve()
    index = root / INDEX
    if (model := os.environ.get("EMBEDDING_MODEL")) and model != release.embedding_model:
        raise SetupUnavailable(f"Set EMBEDDING_MODEL to {release.embedding_model}, then rerun Setup.")

    # Both downloads are gated. Reuse a prompted token only for this setup call.
    prompted_token = None

    def download_token() -> str | None:
        nonlocal prompted_token
        if prompted_token is None and get_hf_token is not None and not get_token():
            prompted_token = get_hf_token().strip()
            if not prompted_token:
                raise SetupUnavailable("Enter a Hugging Face token with read access to OfficeQA Pro v2, then retry.")
        return prompted_token

    if use_local_index:
        if not (index / "blocks.lance").is_dir():
            raise SetupUnavailable("The local index option requires a blocks table in data/index.")
        _validate_index(index, release)
    else:
        if not _index_ready(index, release):
            print("Checking for the Brev index download. Progress is in data/notebook-logs/index.log.", flush=True)
        with _lock(root / INDEX_LOCK):
            missing = not index.exists()
            if not missing:
                print("Verifying the search index…", flush=True)
                if not _index_ready(index, release, check_hashes=True):
                    raise SetupUnavailable(f"The verified search index is unavailable. {INDEX_RETRY_GUIDANCE}")
                _validate_index(index, release)
        # Brev may have started without a token. prepare_index takes the same lock.
        if missing:
            try:
                prepare_index(root, release, token=download_token())
            except GatedRepoError as error:
                raise SetupUnavailable(
                    "Check your Hugging Face token and access to OfficeQA Pro v2, then retry."
                ) from error
    if not corpus_ready(root):
        print("Preparing the Treasury reports for search…", flush=True)
        download_options = {}
        if token := download_token():
            download_options["env"] = {**os.environ, "HF_TOKEN": token}
        subprocess.run([sys.executable, "scripts/download_data.py"], cwd=root, check=True, **download_options)
    return SetupPaths(root / CORPUS, index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch-index"])
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        print(prepare_index(args.root, load_release(args.root)), flush=True)
    except (SetupUnavailable, OSError, ValueError) as exc:
        parser.exit(1, f"OfficeQA setup: {exc}\n")


if __name__ == "__main__":
    main()
