# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the semantic index with NVIDIA NeMo Retriever: embed every table and long text block of the parsed reports.

    uv run --env-file .env python scripts/build_index.py

Embeddings come from EMBEDDING_MODEL at EMBEDDING_BASE_URL (see .env.example). Our published runs used NVIDIA
Nemotron 3.5 Embed 1B on an NVIDIA NIM embedding endpoint.

A block is a table, or a text, footnote, or caption of at least 200 characters, located by its character offsets in
the report text file written by scripts/download_data.py. Titles and section headers are not blocks; the most recent
ones become each block's heading. Each block is embedded from its report name, heading, and first 6,000 characters.

NeMo Retriever streams the blocks into a LanceDB table in data/index and builds its IVF_HNSW_SQ vector index; this
script then adds typed document, year, and kind columns with scalar indexes for SQL pre-filtering in semantic_search.
"""

import json
import re
from dataclasses import asdict, dataclass, fields
from datetime import timedelta
from pathlib import Path

import lance
import lancedb
import pandas as pd
import pyarrow as pa
from lancedb.index import Bitmap, BTree
from nemo_retriever import create_ingestor
from nemo_retriever.common.inline_text import inline_text_source_id
from nemo_retriever.common.params import BatchTuningParams, EmbedParams, VdbUploadParams

from nooa_officeqa import INDEX, PARSED_REPORTS
from nooa_officeqa.agent import SemanticIndex

MIN_TEXT_CHARS = 200  # shorter texts are not blocks
MAX_HEADING_CHARS = 200  # longer titles and section headers are not headings
EMBED_CHARS = 6000
# An endpoint may treat an image tag as an image input; 7 table blocks have one for a chart legend.
IMAGE_TAG = re.compile(r"<img\b[^>]*>", re.IGNORECASE)
FILTER_COLUMNS = pa.schema([("document", pa.string()), ("year", pa.int32()), ("kind", pa.string())])


@dataclass
class Block:
    """A table or long text of a report: one row of the index's table."""

    document: str  # the report's file name in the corpus
    year: int | None  # the year in that file name
    page: int  # 1-based page of the scan; 0 if the parse gives none
    start: int  # character range in the report's .txt file
    end: int
    kind: str  # "table" or "text"
    heading: str  # the title and section header before the block, joined by " / "


def report_name(stem: str) -> str:
    """A readable name from the file stem, such as 'combined statement historical cs-1950'."""
    parts = stem.split("__")
    return " ".join(p.replace("_", " ") for p in parts[:3] if not p.startswith("GOVPUB"))


def report_year(stem: str) -> int | None:
    """The year in a report's file name, such as cs-1950, 2001__c01 or annrpt99."""
    four_digits = re.search(r"(?<!\d)(1[789]\d\d|20[0-2]\d)(?!\d)", stem)
    if four_digits:
        return int(four_digits.group(1))
    two_digits = re.search(r"(?:annrpt|appendix)(\d\d)", stem)
    if two_digits:
        year = int(two_digits.group(1))
        return 1900 + year if year > 30 else 2000 + year
    return None


def read_blocks(report: Path) -> list[tuple[Block, str]]:
    """The tables and long texts of a parsed report, in reading order, each with the passage that is embedded for it.

    The report's text file holds each non-empty element's stripped content, with CRLF and CR read as LF, followed by
    two separator characters; the offsets count the same way.
    """
    blocks, start, title, section = [], 0, "", ""
    for element in json.loads(report.read_text(encoding="utf-8"))["document"]["elements"]:
        content = str(element.get("content") or "").strip()
        if not content:
            continue
        length = len(content.replace("\r\n", "\n").replace("\r", "\n"))
        kind = element.get("type", "")
        if kind == "title" and length <= MAX_HEADING_CHARS:
            title, section = content, ""
        elif kind == "section_header" and length <= MAX_HEADING_CHARS:
            section = content
        elif kind == "table" or (kind in ("text", "footnote", "caption") and length >= MIN_TEXT_CHARS):
            heading = " / ".join(h for h in (title, section) if h)
            block = Block(
                document=f"{report.stem}.txt",
                year=report_year(report.stem),
                page=page(element),
                start=start,
                end=start + length,
                kind="table" if kind == "table" else "text",
                heading=heading,
            )
            passage = IMAGE_TAG.sub(alt_text, f"{report_name(report.stem)}. {heading}. {content[:EMBED_CHARS]}")
            blocks.append((block, passage))
        start += length + 2
    return blocks


def alt_text(image_tag: re.Match) -> str:
    """An image tag's alt text, which stands for the image in the embedded passage."""
    alt = re.search(r'\balt="([^"]*)"', image_tag.group())
    return alt.group(1) if alt else ""


def page(element: dict) -> int:
    """The 1-based page of an element's first box, or 0 if the parse gives none."""
    page_id = (element.get("bbox") or [{}])[0].get("page_id")
    return page_id + 1 if page_id is not None else 0


@lance.batch_udf(output_schema=FILTER_COLUMNS)
def filter_columns(batch: pa.RecordBatch) -> pa.RecordBatch:
    """Extract typed filter columns from NeMo Retriever's JSON metadata column, streaming batch by batch."""
    parsed = [json.loads(item) for item in batch["metadata"].to_pylist()]
    return pa.RecordBatch.from_pydict(
        {name: [row.get(name) for row in parsed] for name in FILTER_COLUMNS.names},
        schema=FILTER_COLUMNS,
    )


def add_filter_indexes(directory: Path, expected_rows: int) -> None:
    """Open NeMo Retriever's LanceDB table, add typed filter columns, and build scalar indexes on year and kind.

    Row alignment does not depend on ingest order: NeMo Retriever joins sidecar metadata onto each embedded row by
    source_id key, and add_columns derives the filter columns batch-by-batch from each row's own metadata JSON.
    """
    db = lancedb.connect(directory)
    table = db.open_table(SemanticIndex.TABLE)
    if table.count_rows() != expected_rows:
        raise RuntimeError(f"NeMo Retriever indexed {table.count_rows()} of {expected_rows} blocks")
    # read_columns avoids loading vector/text columns while streaming metadata batches
    table.to_lance().add_columns(filter_columns, read_columns=["metadata"])
    table = db.open_table(SemanticIndex.TABLE)
    table.create_index("year", config=BTree())
    table.create_index("kind", config=Bitmap())
    # Compact streaming fragments and prune intermediate build versions for a clean published table.
    table.to_lance().optimize.compact_files()
    db.open_table(SemanticIndex.TABLE).to_lance().cleanup_old_versions(older_than=timedelta(0), delete_unverified=True)


def write_index(directory: Path, blocks: list[tuple[Block, str]], *, run_mode: str = "batch") -> None:
    """Ingest blocks into LanceDB via NeMo Retriever (handling batching and vector indexing), then add filter indexes."""
    if not blocks:
        raise ValueError("No blocks to index")
    metadata = pd.DataFrame([asdict(block) for block, _ in blocks], dtype=object)
    metadata.insert(0, "source", [inline_text_source_id(i) for i in range(len(blocks))])
    embedding = SemanticIndex.embedding()
    vdb = {
        "uri": str(directory),
        "table_name": SemanticIndex.TABLE,
        "hybrid": False,
        "overwrite": True,
        "on_bad_vectors": "error",
        "vector_dim": None,
        "embedding_model_name": embedding["embed_model_name"],
    }
    ingestor = (
        create_ingestor(run_mode=run_mode, allow_no_gpu=True)
        .texts([passage for _, passage in blocks])
        .extract(split_config={"text": {"max_tokens": 8192}})  # each block is already a chunk
        # Default embed_batch_size=32 sends 1 HTTP request per Ray batch; 128 passages/request × 16 concurrent
        # fills a 2,048-row Ray batch while cutting HTTP request rate 4x to stay under endpoint rate limits.
        .embed(
            EmbedParams(
                **embedding,
                inference_batch_size=128,
                nim_http_max_concurrent=16,
                batch_tuning=BatchTuningParams(embed_batch_size=2048),
            )
        )
        .vdb_upload(
            VdbUploadParams(
                vdb_kwargs=vdb,
                meta_dataframe=metadata,
                meta_source_field="source",
                meta_fields=[field.name for field in fields(Block)],
            )
        )
    )
    ingestor.ingest(return_results=(run_mode != "batch"))
    add_filter_indexes(directory, expected_rows=len(blocks))


def main() -> None:
    reports = sorted(PARSED_REPORTS.glob("*.json"), key=lambda report: report.stem)
    if not reports:
        raise SystemExit(f"No parsed reports in {PARSED_REPORTS}: run scripts/download_data.py first")
    blocks = [pair for report in reports for pair in read_blocks(report)]
    write_index(INDEX, blocks)
    print(f"index: {len(blocks)} blocks from {len(reports)} reports in {INDEX}")


if __name__ == "__main__":
    main()
