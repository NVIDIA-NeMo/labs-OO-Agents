# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checks for notebook source selection."""

from nooa_officeqa.agent import Corpus
from notebooks.notebook_evidence import read_medicare_columns, read_source_span


def test_treasury_evidence_reads_fiscal_year_columns_and_reopens_source(tmp_path):
    for year in (1990, 1991):
        document = tmp_path / f"combined_statement__historical__cs-{year}.txt"
        document.write_text(
            "Outlays by Function (in millions)\n<table><tr><td>Other</td></tr></table>\n"
            "Unrelated table (in thousands)\n"
            f"<table><tr><th>Category</th><th>{year}</th><th>{year - 1}</th></tr>"
            "<tr><td>Medicare</td><td>0</td><td>0</td></tr></table>\n\n"
            "<b>OUTLAYS BY</b> FUNCTION\n\n(In&nbsp;Millions of Dollars)\n\n"
            "<table><tr><th>Category</th>"
            f"<th>Fiscal<br>{year}</th><th>FY {year - 1}</th><th>Change from {year - 1}</th></tr>"
            "<tr><td>Unrelated category</td><td>1991</td><td>1990</td><td>1</td></tr>"
            f"<tr><td>Medicare ...</td><td>{year + 10_000:,}</td>"
            f"<td>{year + 20_000:,}<sup>r</sup></td><td>0</td></tr></table>\n\n"
            "r—revised",
            encoding="utf-8",
        )

    corpus = Corpus(tmp_path)
    assert read_medicare_columns(corpus, 1990)[1990]["value_millions"] == 11990
    columns = read_medicare_columns(corpus, 1991)
    assert {year: row["value_millions"] for year, row in columns.items()} == {1991: 11991, 1990: 21991}
    restated = columns[1990]
    assert restated["fiscal_year"] == 1990
    assert restated["printed_value"] == "21,991 [r]"
    assert restated["report_year"] == 1991
    assert restated["units"] == "millions of dollars"
    assert restated["source_rows"] == [
        ["Category", "Fiscal 1991", "FY 1990", "Change from 1990"],
        ["Medicare ...", "11,991", "21,991 [r]", "0"],
    ]
    assert "<td>21,991<sup>r</sup></td>" in read_source_span(corpus, restated)["text"]
