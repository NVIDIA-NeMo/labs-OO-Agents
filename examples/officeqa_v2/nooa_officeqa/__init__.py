# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OfficeQA Pro v2 agent and Harbor evaluation.

Data paths, relative to the example directory: scripts/download_data.py writes the parsed reports
and text corpus, and scripts/build_index.py writes the semantic index. Reference answers stay out
of data/: scripts/write_harbor_tasks.py downloads them only into the Harbor tasks' verifiers.
"""

from pathlib import Path

DATASET_REPOSITORY = "databricks/officeqa-pro-v2"
DATASET_REVISION = "65a2b315780417bc50d7bfe6e5bdb904e63fda65"  # the dataset's revision of our runs
DATASET_FILE = "officeqa_pro_v2.csv"  # the questions, their reference answers and their sources
INDEX_REVISION: str | None = None  # HF revision for the prebuilt LanceDB index (None = latest main)

DATA = Path("data")
DATASET = DATA / "officeqa-pro-v2"  # the dataset's parsed reports
PARSED_REPORTS = DATASET / "parsed_corpus/jsons"  # the Databricks-parsed reports
CORPUS = DATA / "corpus"  # the reports as the text files that the agent reads
INDEX = DATA / "index"  # the semantic index
INDEX_LOCK = DATA / ".officeqa-index.lock"
REPORT_COUNT = 1435
CORPUS_FORMAT = "databricks-element-content-html-v1"
CORPUS_RECEIPT = CORPUS / ".officeqa-complete"
CORPUS_VERSION = f"{DATASET_REVISION}:{CORPUS_FORMAT}"


def corpus_ready(root: Path) -> bool:
    """Only reuse a complete conversion of the pinned reports."""
    try:
        version = (root / CORPUS_RECEIPT).read_text(encoding="utf-8")
    except FileNotFoundError:
        return False
    return version == CORPUS_VERSION and sum(path.is_file() for path in (root / CORPUS).glob("*.txt")) == REPORT_COUNT
