# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Source readers for the OfficeQA Pro v2 notebook walkthrough."""

from __future__ import annotations

import re
from html import unescape
from html.parser import HTMLParser
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nooa_officeqa.agent import Corpus


_HEADING = re.compile(r"\boutlays\s+by\s+function\b", re.IGNORECASE)
_TABLE = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL)
_FISCAL_YEAR = re.compile(r"(?:FY|Fiscal(?: Year)?)?\s*(19\d{2})", re.IGNORECASE)
_OUTLAY = re.compile(r"\$?\s*(\d+|\d{1,3}(?:,\d{3})+)")


def read_source_span(corpus: Corpus, hit: dict[str, Any]) -> dict[str, Any]:
    """Read a retrieval hit's complete character range using the agent's reader."""
    start, end = hit["start"], hit["end"]
    if end <= start:
        raise ValueError("Source span must be non-empty")
    span = corpus.read_document(hit["document"], start, min(end - start, corpus.MAX_READ_CHARS))
    if span["total_chars"] < end:
        raise ValueError(f"Index span ends outside {hit['document']}")
    if span["end"] < end:
        chunks = [span["text"]]
        for offset in range(span["end"], end, corpus.MAX_READ_CHARS):
            length = min(end - offset, corpus.MAX_READ_CHARS)
            chunks.append(corpus.read_document(hit["document"], offset, length)["text"])
        span.update(end=end, text="".join(chunks))
    return span


class _TableRows(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "tr":
            self.row = []
        elif tag in {"td", "th"} and self.row is not None:
            self.cell = []
        elif self.cell is not None:
            if tag == "br":
                self.cell.append(" ")
            elif tag == "sup":
                self.cell.append(" [")

    def handle_data(self, data: str) -> None:
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "sup" and self.cell is not None:
            self.cell.append("] ")
        elif tag in {"td", "th"} and self.row is not None and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None


def table_rows(source: str) -> list[list[str]]:
    """Extract table cells in printed order, preserving superscripts as note marks."""
    parser = _TableRows()
    parser.feed(source)
    parser.close()
    return parser.rows


def read_medicare_columns(corpus: Corpus, report_year: int) -> dict[int, dict[str, Any]]:
    """Read one Combined Statement's Medicare values and source details, keyed by fiscal year."""
    document = f"combined_statement__historical__cs-{report_year}.txt"
    if document not in corpus.documents:
        raise ValueError(f"The pinned parsed corpus is missing {document}")
    source = corpus.documents[document].text()
    previous_end = 0
    for table in _TABLE.finditer(source):
        # snapshot: look back at most 600 characters, never into the preceding table.
        start = max(previous_end, table.start() - 600)
        previous_end = table.end()
        text = table.group()
        if "medicare" not in text.casefold():
            continue
        context = unescape(re.sub(r"<[^>]+>", " ", source[start : table.end()]))
        if not _HEADING.search(context) or not re.search(r"\bin\s+millions\b", context, re.IGNORECASE):
            continue
        rows = table_rows(text)
        for index, row in enumerate(rows):
            if not row or row[0].strip(" .…").casefold() != "medicare":
                continue
            columns = {}
            header_rows = []
            for header in rows[:index]:
                matched = False
                for label in header:
                    if year := _FISCAL_YEAR.fullmatch(label.strip()):
                        columns.setdefault(int(year[1]), label)
                        matched = True
                if matched:
                    header_rows.append(header)
                if report_year in columns and report_year - 1 in columns:
                    break
            if tuple(columns)[:2] != (report_year, report_year - 1) or len(row) < 3:
                continue
            values = {}
            for fiscal_year, printed in zip((report_year, report_year - 1), row[1:3], strict=True):
                number = re.sub(r"\[[^\]]*\]", "", printed).strip().strip("rR").strip()
                if not (match := _OUTLAY.fullmatch(number)):
                    raise ValueError(f"Cannot read FY{fiscal_year} Medicare outlays in {document}: {printed!r}")
                values[fiscal_year] = {
                    "fiscal_year": fiscal_year,
                    "report_year": report_year,
                    "value_millions": int(match[1].replace(",", "")),
                    "printed_value": printed,
                    "document": document,
                    "start": table.start(),
                    "end": table.end(),
                    "heading": "Outlays by Function",
                    "column": columns[fiscal_year],
                    "row": row,
                    "units": "millions of dollars",
                    "source_rows": [*header_rows, row],
                }
            return values
    raise ValueError(f"Could not find the Medicare row and fiscal-year headings in {document}")
