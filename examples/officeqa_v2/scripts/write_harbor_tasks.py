# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write OfficeQA Pro v2 as a Harbor dataset, one task per question, and the job that runs an evaluation config on it.

    uv run --env-file .env python scripts/write_harbor_tasks.py [--config configs/officeqa_agent.yaml] [--questions UID ...]
    uv run --env-file .env harbor run -c jobs/harbor.yaml

A task, in datasets/officeqa-pro-v2: its instruction, the benchmark's guidance with the question and the answer's format;
its environment, an image with the dependencies of the example's uv.lock; and its tests, which score the answer with
Databricks' official scorer and alone hold the reference answer: Harbor gives them to the container only once the agent
has finished. The job, jobs/harbor.yaml, is configs/harbor.yaml for this directory, the config, its concurrency and the
tasks written.
"""

import argparse
import csv
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from string import Template

from huggingface_hub import hf_hub_download

from nooa_officeqa import DATASET_FILE, DATASET_REPOSITORY, DATASET_REVISION
from nooa_officeqa.agent import SemanticIndex
from nooa_officeqa.harbor.run import CORPUS, load_config

EXAMPLE = Path(__file__).resolve().parents[1]
DATA = EXAMPLE / "data"
TEMPLATE = EXAMPLE / "nooa_officeqa/harbor/template"
TASKS = EXAMPLE / "datasets/officeqa-pro-v2"
JOB = EXAMPLE / "jobs/harbor.yaml"

# Adapted from arXiv 2603.08655, Appendix E.5, for the full-parsed corpus of OfficeQA Pro v2.
GUIDANCE = """You are an agent that is an expert in answering questions related to U.S. federal receipts, expenditures, and the economy. Given the question, use the OfficeQA Pro v2 documents located in {corpus_dir}/ and use file-system search to look through them with the tools provided. These documents are very long, so do not try to read the whole corpus. You also have access to web search in case you need to look something up.

If multiple documents report the same metric, use the most up-to-date revision unless the question specifies an exact date or document. Do not rely on the first matching value you encounter.

You must always provide an answer that is the result of any computation or reasoning to determine the answer to the question.
Use maximum precision in your calculations unless otherwise specified by the question.

Never respond with follow-up questions.

Document configuration: full-parsed. The directory contains the complete corpus as simplified text files transformed from Databricks-parsed JSON documents."""

OUTPUT_CONTRACT = (
    "REQUIRED FORMAT for completion:\n"
    "Return an OfficeQAResult with reasoning, steps, sources, and calculations "
    "in rationale and only the requested value in final_answer. "
    "Use untagged text in both fields. The runner formats the result and "
    "saves the answer file for you."
)


def download_dataset_file() -> list[dict[str, str]]:
    """The rows of the dataset's file, with the reference answers, from a download to a temporary
    directory that is deleted once they are read."""
    with tempfile.TemporaryDirectory() as directory:
        path = hf_hub_download(
            DATASET_REPOSITORY,
            DATASET_FILE,
            repo_type="dataset",
            revision=DATASET_REVISION,
            local_dir=directory,
        )
        with open(path, encoding="utf-8-sig", newline="") as file:
            return list(csv.DictReader(file))


def instruction(question: str) -> str:
    """The agent's instruction for the question: the benchmark's guidance, with the corpus' directory in the task's
    container, the question and the answer's format."""
    return f"{GUIDANCE.format(corpus_dir=CORPUS)}\n\n{question}\n\n{OUTPUT_CONTRACT}\n"


def environment_files() -> dict[str, str]:
    """Files copied beside each task's Dockerfile: dependencies exported from uv.lock, and the embedding model settings
    (without API key or host URL) needed to pre-download the tokenizer into the image."""
    requirements = subprocess.run(
        ["uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--no-hashes"],
        cwd=EXAMPLE,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    embedding = {key: value for key, value in SemanticIndex.embedding().items() if key != "api_key"}
    if embedding.get("embedding_endpoint"):
        embedding["embedding_endpoint"] = "https://placeholder.invalid"
    return {"requirements.txt": requirements, "embedding.json": json.dumps(embedding, indent=1)}


def write_task(uid: str, question: str, answer: str, files: dict[str, str]) -> Path:
    """The question's task, in place of an earlier one."""
    task = TASKS / f"officeqa-pro-v2-{uid}"
    shutil.rmtree(task, ignore_errors=True)
    shutil.copytree(TEMPLATE, task, ignore=shutil.ignore_patterns("__pycache__"))
    render(task / "task.toml", uid=uid)
    for name, text in files.items():
        (task / "environment" / name).write_text(text, encoding="utf-8")
    (task / "instruction.md").write_text(instruction(question), encoding="utf-8")
    (task / "tests/answer.json").write_text(json.dumps({"uid": uid, "answer": answer}), encoding="utf-8")
    shutil.copytree(
        EXAMPLE / "nooa_officeqa/official",
        task / "tests/official",
        ignore=shutil.ignore_patterns("__pycache__", "__init__.py"),
    )
    return task


def job(config: Path, concurrency: int, task_names: list[str]) -> str:
    """Render the job for exactly the tasks written, leaving Harbor's own ${NAME} placeholders intact."""
    template = Template((EXAMPLE / "configs/harbor.yaml").read_text(encoding="utf-8"))
    return template.safe_substitute(
        example=EXAMPLE,
        config=json.dumps(f"configs/{config.name}"),
        concurrency=concurrency,
        task_names=json.dumps(task_names),
    )


def render(path: Path, **values: str) -> None:
    path.write_text(Template(path.read_text(encoding="utf-8")).substitute(values), encoding="utf-8")


def write(config_file: Path, questions: list[str] | None = None, *, job_file: Path = JOB) -> list[Path]:
    """Write tasks for the selected questions (or all questions) and a Harbor job file."""
    if config_file.resolve().parent != EXAMPLE / "configs":
        raise ValueError("the config must be in configs/, which the containers mount")
    for directory in (DATA / "corpus", DATA / "index"):
        if not directory.is_dir():
            raise FileNotFoundError(
                f"{directory} is missing: run scripts/download_data.py and scripts/build_index.py first"
            )
    config = load_config(config_file)
    rows = {row["uid"].strip(): row for row in download_dataset_file()}
    if unknown := set(questions or []) - rows.keys():
        raise ValueError(f"no question has the uid {', '.join(sorted(unknown))}")
    files = environment_files()
    tasks = [
        write_task(uid, row["question"].strip(), row["answer"].strip(), files)
        for uid, row in rows.items()
        if not questions or uid in questions
    ]
    job_file.parent.mkdir(parents=True, exist_ok=True)
    task_names = [task.name for task in tasks]
    job_file.write_text(job(config_file, config.concurrency, task_names), encoding="utf-8")
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/officeqa_agent.yaml"),
        help="an evaluation config in configs/, which the containers mount",
    )
    parser.add_argument("--questions", nargs="+", metavar="UID", help="only these questions, by uid")
    args = parser.parse_args()
    tasks = write(args.config, args.questions)
    print(
        f"{len(tasks)} tasks in {TASKS.relative_to(EXAMPLE)}; run them with: "
        f"uv run --env-file .env harbor run -c {JOB.relative_to(EXAMPLE)}"
    )


if __name__ == "__main__":
    main()
