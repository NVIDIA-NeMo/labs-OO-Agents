# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Download the Databricks-parsed reports (and optional prebuilt LanceDB index) of OfficeQA Pro v2
from Hugging Face.

    uv run --env-file .env python scripts/download_data.py          # reports -> data/corpus
    uv run --env-file .env python scripts/download_data.py --index  # prebuilt index -> data/index
    uv run --env-file .env python scripts/download_data.py --all    # both

HF_TOKEN, from .env, gives access to the dataset, which is gated. The questions, with their
reference answers, are downloaded only into Harbor's tasks (scripts/write_harbor_tasks.py).
"""

import argparse
import json
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

from nooa_officeqa import (
    CORPUS,
    CORPUS_RECEIPT,
    CORPUS_VERSION,
    DATA,
    DATASET,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    INDEX,
    INDEX_LOCK,
    INDEX_REVISION,
    PARSED_REPORTS,
    REPORT_COUNT,
    corpus_ready,
)

DEFAULT_INDEX_PATH = "indexes/nemotron-3.5-embed-1b/blocks.lance"


def report_text(report: Path) -> str:
    """A parsed report as text: its elements' contents in reading order, tables as HTML, a blank line between them.
    scripts/build_index.py locates the blocks of the semantic index by the same count."""
    elements = json.loads(report.read_text(encoding="utf-8"))["document"]["elements"]
    contents = (str(element.get("content") or "").strip() for element in elements)
    return "\n\n".join(content for content in contents if content)


def download_corpus(*, root: Path = Path(), force: bool = False) -> Path:
    """Download Databricks' parsed Treasury reports at DATASET_REVISION and write text files to data/corpus."""
    from nooa._platform import require_posix

    require_posix("OfficeQA corpus download")
    import fcntl

    corpus = root / CORPUS
    parsed = root / PARSED_REPORTS
    lock_path = root / DATA / ".corpus.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not force and corpus_ready(root):
            return corpus
        receipt = root / CORPUS_RECEIPT
        receipt.unlink(missing_ok=True)
        snapshot_download(
            DATASET_REPOSITORY,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=root / DATASET,
            allow_patterns=["parsed_corpus/jsons/*.json"],
        )
        corpus.mkdir(parents=True, exist_ok=True)
        reports = sorted(parsed.glob("*.json"))
        if len(reports) != REPORT_COUNT:
            raise RuntimeError(f"Expected {REPORT_COUNT:,} parsed reports, found {len(reports):,} in {parsed}.")
        for report in reports:
            (corpus / f"{report.stem}.txt").write_text(report_text(report) + "\n", encoding="utf-8")
        if len(list(corpus.glob("*.txt"))) != REPORT_COUNT:
            raise RuntimeError(f"Unexpected files in {corpus}. Move it aside and retry.")
        receipt.write_text(CORPUS_VERSION, encoding="utf-8")
        print(f"{len(reports)} reports written to {corpus}", flush=True)
        return corpus


def download_index(
    *,
    root: Path = Path(),
    revision: str | None = INDEX_REVISION,
    path: str | None = None,
) -> Path:
    """Download and atomically install the prebuilt LanceDB index into data/index (latest main by default)."""
    from nooa._platform import require_posix

    require_posix("OfficeQA index download")
    import fcntl

    index = root / INDEX
    lock_path = root / INDEX_LOCK
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prefix = DEFAULT_INDEX_PATH if path is None else path.strip("/")
        if not prefix:
            raise ValueError("index path must be non-empty")
        revision = revision or None
        if Path(prefix).name != "blocks.lance":
            prefix += "/blocks.lance"
        source = json.dumps({"revision": revision or "main", "path": prefix})
        receipt = index / ".officeqa-source.json"
        if (index / "blocks.lance").is_dir():
            if revision or path is not None:
                if not receipt.is_file() or receipt.read_text(encoding="utf-8") != source:
                    raise RuntimeError(
                        f"Cannot confirm the requested revision and path in {index}. Move it aside and retry."
                    )
            return index
        with tempfile.TemporaryDirectory(dir=index.parent, prefix=".index-") as tmp:
            download_root = Path(tmp) / "download"
            snapshot_download(
                DATASET_REPOSITORY,
                repo_type="dataset",
                revision=revision,
                local_dir=download_root,
                allow_patterns=[f"{prefix}/**"],
            )
            lance_dir = download_root / prefix
            if not lance_dir.is_dir():
                ref = revision or "main"
                raise RuntimeError(
                    f"Prebuilt index not found at {DATASET_REPOSITORY}@{ref}:{prefix!r}. "
                    "Build it locally with scripts/build_index.py or pass --index-revision."
                )
            if index.exists():
                raise RuntimeError(f"{index} already exists without blocks.lance; move it aside and retry.")
            staging = Path(tmp) / "index"
            staging.mkdir()
            lance_dir.rename(staging / "blocks.lance")
            (staging / receipt.name).write_text(source, encoding="utf-8")
            staging.rename(index)
    print(f"Prebuilt index installed in {index}", flush=True)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", action="store_true", help="download only the prebuilt LanceDB index")
    parser.add_argument("--all", action="store_true", help="download both the corpus and prebuilt LanceDB index")
    parser.add_argument("--force", action="store_true", help="re-download and regenerate data/corpus even if present")
    parser.add_argument(
        "--index-revision",
        default=INDEX_REVISION,
        help="HF revision for the prebuilt index (default: latest main)",
    )
    parser.add_argument(
        "--index-path",
        help=f"LanceDB path inside {DATASET_REPOSITORY} (default: {DEFAULT_INDEX_PATH})",
    )
    args = parser.parse_args()
    if args.all or not args.index:
        download_corpus(force=args.force)
    if args.all or args.index:
        try:
            download_index(revision=args.index_revision, path=args.index_path)
        except (RuntimeError, ValueError) as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
