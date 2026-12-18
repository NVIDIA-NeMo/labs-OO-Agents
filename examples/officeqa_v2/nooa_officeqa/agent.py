# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OfficeQA Pro v2 agents and tools over U.S. Treasury reports.

OfficeQAAgent answers with the generic prompt; OfficeQAAgentWithRules adds rules for finding, reading, and verifying
values in the reports' tables. Supporting classes: Corpus (parsed reports and text search tools), WebSearch (fetches
known web pages while blocking benchmark sources), and SemanticIndex (NVIDIA NeMo Retriever embedding search over the
index built by scripts/build_index.py).
"""

import asyncio
import collections  # noqa: F401  with math, numpy and scipy, for the model: the instruction says they are available
import html
import logging
import math
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import httpx
import numpy as np  # noqa: F401
import scipy  # noqa: F401
from nemo_retriever.graph.retriever import Retriever
from pydantic import BaseModel, ConfigDict, Field

from nooa import Agent, Context, hidden, spec

# The standalone benchmark still pins NOOA 0.0.12 for reproducibility.
try:
    from nooa.llm import LLM
except ImportError:
    from nooa.unifiedllm import UnifiedLLM as LLM
from nooa.runtime.events import EventsApi
from nooa.storage.markers import nosnapshot

with hidden:
    import lancedb

# Requests that got no response, logged as warnings.
REQUEST_MISSES = logging.getLogger("nooa_officeqa.request_misses")


@hidden
@dataclass(frozen=True)
class Document:
    """A report of the corpus: one .txt file, in which tables are HTML."""

    name: str  # the file name, such as combined_statement__historical__cs-1901.txt
    path: Path = field(repr=False)

    def text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def has_in_name(self, part: str) -> bool:
        return part.lower() in self.name.lower()


@hidden
class Corpus:
    """The documents the agent answers from, by name, and the three corpus tools."""

    SNIPPET_BEFORE = 200  # a search hit's snippet starts this many characters before the match
    SNIPPET_CHARS = 1000
    MAX_READ_CHARS = 24000

    def __init__(self, directory: str | Path):
        self.directory = Path(directory).resolve()
        paths = sorted(path for path in self.directory.glob("*.txt") if path.is_file())
        self.documents = {path.name: Document(path.name, path) for path in paths}
        if not self.documents:
            raise ValueError(f"No .txt reports in {directory}")

    def list_documents(self, name_contains: str = "", offset: int = 0, limit: int = 100) -> list[str]:
        if offset < 0 or not 1 <= limit <= 100:
            raise ValueError("offset must be non-negative; limit must be 1..100")
        return [document.name for document in self._with_name(name_contains)][offset : offset + limit]

    def search(self, query: str, name_contains: str = "", limit: int = 20) -> list[dict[str, Any]]:
        if not query.strip() or not 1 <= limit <= 20:
            raise ValueError("query must be non-empty; limit must be 1..20")
        # Regex IGNORECASE preserves offsets into the original Unicode text.
        pattern = re.compile(re.escape(query), re.IGNORECASE)
        hits = []
        for document in self._with_name(name_contains):
            text = document.text()
            if match := pattern.search(text):
                start = max(0, match.start() - self.SNIPPET_BEFORE)
                snippet = text[start : start + self.SNIPPET_CHARS]
                hits.append({"document": document.name, "start": start, "snippet": snippet})
                if len(hits) == limit:
                    break
        return hits

    def read_document(self, name: str, start: int = 0, length: int = 12000) -> dict[str, Any]:
        if name not in self.documents:
            raise ValueError("Document must be a .txt file inside the parsed corpus")
        if start < 0 or not 1 <= length <= self.MAX_READ_CHARS:
            raise ValueError(f"start must be non-negative; length must be 1..{self.MAX_READ_CHARS}")
        text = self.documents[name].text()
        if start > len(text):
            raise ValueError(f"start exceeds document length {len(text)}")
        end = min(start + length, len(text))
        return {"document": name, "start": start, "end": end, "total_chars": len(text), "text": text[start:end]}

    def _with_name(self, part: str) -> list[Document]:
        return [document for document in self.documents.values() if document.has_in_name(part)]


@hidden
class BenchmarkSourceBlocked(httpx.RequestError):
    """Raised for a request to a benchmark source; fetch_url reports it like any other failed request."""


@hidden
class WebSearch:
    """Known web pages, fetched as text, with every request that names the benchmark refused."""

    BENCHMARK_SOURCES = re.compile(r"huggingface\.co|(?<![\w-])hf\.co\b|officeqa|databricks", re.IGNORECASE)
    SECONDS = 30  # for the whole fetch, redirects included
    REQUEST_SECONDS = 15
    MAX_REDIRECTS = 5
    MAX_BYTES = 1_000_000
    TEXT_TYPES = ("text/", "json", "xml", "csv")  # content types that are read; anything else is reported as binary
    NOT_TEXT = "Expected text/HTML/JSON/XML; use local evidence for binary documents."

    async def fetch_url(self, url: str, max_chars: int = 12000) -> dict[str, Any]:
        if not 1 <= max_chars <= 24000:
            raise ValueError("max_chars must be 1..24000")
        parsed = httpx.URL(url)
        if parsed.scheme not in {"http", "https"} or not parsed.host or parsed.userinfo:
            raise ValueError("url must be HTTP(S) without embedded credentials")
        try:
            async with (
                asyncio.timeout(self.SECONDS),
                self._client() as client,
                client.stream("GET", url) as response,
            ):
                response.raise_for_status()
                if not self._is_text(response):
                    return {"url": str(response.url), "error": self.NOT_TEXT}
                body, truncated = await self._read_body(response)
                text = self._decode(body, response.encoding)
        except (httpx.HTTPError, TimeoutError) as exc:
            error = f"{type(exc).__name__}: {exc}. Continue with local evidence or another source."
            return {"url": url, "error": error}
        return {"url": str(response.url), "text": text[:max_chars], "truncated": truncated or len(text) > max_chars}

    def _client(self) -> httpx.AsyncClient:
        """A client that follows up to MAX_REDIRECTS redirects and refuses every request that names the benchmark."""
        return httpx.AsyncClient(
            timeout=self.REQUEST_SECONDS,
            follow_redirects=True,
            max_redirects=self.MAX_REDIRECTS,
            event_hooks={"request": [self._refuse_benchmark_sources]},
        )

    @classmethod
    async def _refuse_benchmark_sources(cls, request: httpx.Request) -> None:
        """httpx request hook, run for the request and each redirect."""
        if cls.BENCHMARK_SOURCES.search(str(request.url)):
            raise BenchmarkSourceBlocked("This source is not available to the agent", request=request)

    @classmethod
    def _is_text(cls, response: httpx.Response) -> bool:
        content_type = response.headers.get("content-type", "").lower()
        return any(kind in content_type for kind in cls.TEXT_TYPES)

    @classmethod
    async def _read_body(cls, response: httpx.Response) -> tuple[bytes, bool]:
        """The body, up to MAX_BYTES, and whether reading stopped at that limit (a body of exactly MAX_BYTES counts)."""
        body = bytearray()
        async for chunk in response.aiter_bytes(chunk_size=8192):
            room = cls.MAX_BYTES - len(body)
            body.extend(chunk[:room])
            if len(chunk) > room or len(body) == cls.MAX_BYTES:
                return bytes(body), True
        return bytes(body), False

    @staticmethod
    def _decode(body: bytes, encoding: str | None) -> str:
        """The body in its declared encoding, or UTF-8; bytes that do not decode become U+FFFD."""
        try:
            return body.decode(encoding or "utf-8", errors="replace")
        except LookupError:  # an encoding that Python does not know
            return body.decode("utf-8", errors="replace")


@hidden
@dataclass(frozen=True, slots=True)
class Block:
    """A table, or a text of 200 or more characters, of a document: one row of the index's table."""

    PREVIEW_CHARS = 500
    PREVIEW_SOURCE_CHARS = 8000  # the part of the block that its preview is made from

    document: Document
    year: int | None  # the year in the document's file name
    page: int  # its page in the PDF
    start: int  # its character range in the document
    end: int
    kind: str  # "table" or "text"
    heading: str  # the title and section header before it

    def as_hit(self, score: float) -> dict[str, Any]:
        """What semantic_search returns for the block: where it is, its heading, its score and a preview."""
        return {
            "document": self.document.name,
            "year": self.year,
            "page": self.page,
            "start": self.start,
            "end": self.end,
            "heading": self.heading,
            "score": round(score, 3),
            "preview": self.preview(),
        }

    def preview(self) -> str:
        """The block's start as plain text: cells joined by " | ", rows as lines, note marks in brackets."""
        source = self.document.text()[self.start : min(self.end, self.start + self.PREVIEW_SOURCE_CHARS)]
        text = re.sub(r"<su[pb]>(.*?)</su[pb]>", r" [\1] ", source)
        text = re.sub(r"</t[dh]>", " | ", text)
        text = re.sub(r"</tr>", "\n", text)
        text = re.sub(r"[ \t]+", " ", html.unescape(re.sub(r"<[^>]*>", " ", text)))
        lines = (line.strip(" |") for line in text.splitlines())
        return "\n".join(line for line in lines if line)[: self.PREVIEW_CHARS]


@hidden
@dataclass
class SearchRequest:
    """One semantic search, from the tool's arguments: the queries, which blocks may come back, and how many."""

    MAX_QUERIES = 5
    MAX_TOP_K = 10
    MAX_TOP_K_PER_DOCUMENT = 40  # with per_document, every hit comes from another document

    queries: str | list[str]
    years: tuple[int, int] | None = None
    kind: str = "any"
    top_k: int = 5
    name_contains: str = ""
    per_document: bool = False

    def __post_init__(self):
        if isinstance(self.queries, str):
            self.queries = [self.queries]
        self.queries = [query for query in self.queries if query.strip()]
        max_top_k = self.MAX_TOP_K_PER_DOCUMENT if self.per_document else self.MAX_TOP_K
        if not 1 <= len(self.queries) <= self.MAX_QUERIES:
            raise ValueError(f"queries must be 1 to {self.MAX_QUERIES} non-empty strings")
        if not 1 <= self.top_k <= max_top_k:
            raise ValueError(f"top_k must be 1 to {max_top_k}")
        if self.kind not in ("any", "table", "text"):
            raise ValueError('kind must be "table", "text" or "any"')
        if self.years is not None:
            first, last = self.years
            self.years = (int(first), int(last))

    def where(self) -> str | None:
        """SQL filter over the index's top-level filter columns. Documents without a year in their file name pass any
        year filter."""
        conditions = []
        if self.kind != "any":
            conditions.append(f"kind = '{self.kind}'")
        if self.years:
            first, last = self.years
            conditions.append(f"(year IS NULL OR year BETWEEN {first} AND {last})")
        if self.name_contains:
            pattern = re.sub(r"([\\%_])", r"\\\1", self.name_contains.lower()).replace("'", "''")
            conditions.append(f"lower(document) LIKE '%{pattern}%' ESCAPE '\\'")
        return " AND ".join(conditions) or None


@hidden
class SemanticIndex:
    """Embedding search over corpus blocks via NVIDIA NeMo Retriever over an embedded LanceDB index.

    scripts/build_index.py ingests blocks with NeMo Retriever (creating the IVF_HNSW_SQ vector index) and adds typed
    document, year, and kind columns with scalar indexes for SQL pre-filtering.
    """

    TABLE = "blocks"

    def __init__(self, directory: str | Path, corpus: Corpus):
        self.corpus = corpus
        self.embed_kwargs = self.embedding()
        uri = str(Path(directory).resolve())
        lancedb.connect(uri).open_table(self.TABLE)  # fail fast if the index is missing or unreadable
        self.vdb_kwargs = {"uri": uri, "table_name": self.TABLE}
        # One Retriever per thread: a Retriever runs every query on the same graph of operators, and searches run in
        # threads at the same time, such as those that the agents sharing an index start.
        self.local = threading.local()

    @staticmethod
    def embedding() -> dict[str, Any]:
        """NeMo Retriever's settings for the embedding model and its endpoint, from the environment (.env.example).

        EMBEDDING_MODEL is the canonical model recorded in the index and used for tokenizer/input-limit lookup;
        optional EMBEDDING_SERVED_MODEL overrides the wire model ID sent to EMBEDDING_BASE_URL when an endpoint
        serves the same model under a different name (e.g. a LiteLLM proxy or plain vLLM server).
        """
        required = {"embed_model_name": "EMBEDDING_MODEL", "embedding_endpoint": "EMBEDDING_BASE_URL"}
        if missing := [name for name in required.values() if not os.environ.get(name, "").strip()]:
            raise RuntimeError(f"{', '.join(missing)} must be set")
        optional = {
            "embed_model_provider_prefix": "EMBEDDING_MODEL_PROVIDER_PREFIX",
            "embed_model_revision": "EMBEDDING_MODEL_REVISION",
        }
        settings: dict[str, Any] = {key: os.environ[name].strip() for key, name in required.items()}
        settings["model_name"] = os.environ.get("EMBEDDING_SERVED_MODEL", "").strip() or settings["embed_model_name"]
        # A self-hosted endpoint may need no key; an empty one keeps NeMo Retriever from sending NVIDIA_API_KEY.
        settings["api_key"] = os.environ.get("EMBEDDING_API_KEY", "")
        # NeMo Retriever splits a query longer than this, 128 tokens by default, and fuses the parts' rankings, which
        # the scores of semantic_search do not follow; 8,192 tokens is the model's input limit.
        settings["query_max_length"] = 8192
        return settings | {
            key: os.environ[name].strip() for key, name in optional.items() if os.environ.get(name, "").strip()
        }

    async def semantic_search(self, request: SearchRequest) -> list[dict[str, Any]]:
        try:
            best = await asyncio.to_thread(self._best_blocks, request)
        except ValueError as exc:
            if "has no vector" not in str(exc):
                raise
            REQUEST_MISSES.warning("embedding request failed: %s: %s", type(exc).__name__, exc)
            return [{"error": f"{type(exc).__name__}: {exc}. Continue with self.search."}]
        return [block.as_hit(score) for block, score in best]

    def _best_blocks(self, request: SearchRequest) -> list[tuple[Block, float]]:
        """The top_k blocks with the highest scores that the request accepts, each with its score.

        A block's score is its highest cosine similarity to any of the queries. Each query brings its nearest blocks;
        below the highest score at which a query's list was cut, a block that no list holds could still rank, so the
        search widens until top_k blocks score above it. With per_document, a document gives only its best block.
        """
        where, limit = request.where(), request.top_k
        while True:
            scored, floor = {}, -math.inf
            for hits in self._nearest(request.queries, where, limit):
                if len(hits) == limit:
                    floor = max(floor, min(hit["score"] for hit in hits))
                for hit in hits:
                    key = (hit["document"], hit["start"])
                    if key not in scored or hit["score"] > scored[key]["score"]:
                        scored[key] = hit
            best, documents_used = [], set()
            for hit in sorted(scored.values(), key=lambda hit: -hit["score"]):
                if hit["score"] < floor:
                    break
                if request.per_document and hit["document"] in documents_used:
                    continue
                best.append((self._block(hit), hit["score"]))
                documents_used.add(hit["document"])
                if len(best) == request.top_k:
                    return best
            if floor == -math.inf:  # every list held all the blocks that pass the filter
                return best
            limit *= 4

    def _nearest(self, queries: list[str], where: str | None, limit: int) -> list[list[dict[str, Any]]]:
        """For each query, the fields of the limit blocks nearest to it that pass the filter, each with its score."""
        if not hasattr(self.local, "retriever"):
            canonical, served = self.embed_kwargs["embed_model_name"], self.embed_kwargs["model_name"]
            retriever = Retriever(
                vdb_kwargs=self.vdb_kwargs, embed_kwargs={**self.embed_kwargs, "model_name": canonical}
            )
            if served != canonical:
                # If the endpoint (e.g. a proxy or local server) serves the model under a different name,
                # validate against the canonical index model and swap only the wire model_name on requests.
                resolve = retriever._resolve_embed_kwargs
                retriever._resolve_embed_kwargs = lambda *args, **kw: {**resolve(*args, **kw), "model_name": served}
            self.local.retriever = retriever
        lists = self.local.retriever.queries(
            queries, top_k=limit, vdb_kwargs={"where": where, "retrieval_mode": "dense"}
        )
        # The index ranks by squared Euclidean distance, which for unit vectors is 2 - 2 * cosine similarity.
        return [[{**hit["metadata"], "score": 1 - hit["_distance"] / 2} for hit in hits] for hits in lists]

    def _block(self, fields: dict[str, Any]) -> Block:
        return Block(
            document=self.corpus.documents[fields["document"]],
            year=fields["year"],
            page=fields["page"],
            start=fields["start"],
            end=fields["end"],
            kind=fields["kind"],
            heading=fields["heading"] or "",
        )


class OfficeQAResult(BaseModel):
    """Structured answer returned by an OfficeQA agent."""

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(description="Reasoning, evidence, and calculations used to derive the answer.")
    final_answer: str = Field(description="Only the requested final value, without XML tags or commentary.")


class OfficeQAAgent(Agent):
    """Answer questions about U.S. federal receipts and expenditures using local files."""

    events: Annotated[EventsApi, nosnapshot]
    corpus_dir: Path
    # NOOA shows the model the class of every attribute that is not hidden, even a private one's.
    _corpus: Annotated[Corpus, hidden]
    _semantic_index: Annotated[SemanticIndex, hidden]
    _web_search: Annotated[WebSearch, hidden]
    _events_guidance: str = (
        "## Keep context minimal\n"
        "After reading a document, always consider whether its retrieval output "
        "needs to remain in context. If it is irrelevant or duplicates evidence "
        "already retained, use self.events.collapse(start_tag, end_tag, summary_text) "
        "to replace its completed retrieval output with a short summary before "
        "continuing retrieval. If only part is useful, collapse the output into "
        "a concise summary that preserves important source passages verbatim, "
        "including exact values, units, dates, table/row labels, qualifications, "
        "filenames and character offsets. Preserve calculation steps and "
        "unresolved questions; retain the original output when uncertain. Inspect "
        "the entire event range before collapsing. A detailed summary can support "
        "your answer directly; revisit originals only if more detail is needed.\n\n"
        "Events API methods on self.events: keys() lists active string tags; "
        "query(type=..., query=..., limit=...) returns a list of typed event "
        "objects, not dicts; get(tag) retrieves an event or None; "
        "collapse(start_tag, end_tag, summary_text) replaces an inclusive event "
        "range with a summary and returns its tag. Use the same start and end "
        "tag for one event. Original events remain accessible by tag after collapse."
    )

    def __init__(self, llm: LLM, corpus: Corpus, index: SemanticIndex, **kwargs: Any) -> None:
        """An agent on the corpus and its semantic index, which many agents can share."""
        super().__init__(llm=llm, **kwargs)
        self.corpus_dir = corpus.directory
        self._corpus = corpus
        self._semantic_index = index
        self._web_search = WebSearch()
        self.context["events_guidance"] = Context(expr="self._events_guidance", prefix=False)

    # The model reads the instruction where NOOA's first cell prints it, which cuts the middle of a string longer than
    # max_string (2,000 by default); instructions run to about 2,400 characters.
    async def answer(self, instruction: Annotated[str, spec(max_string=10_000)]) -> OfficeQAResult:
        """Solve the task using the complete parsed corpus at self.corpus_dir.

        Use await self.semantic_search, self.list_documents, self.search and
        self.read_document to find and inspect evidence. semantic_search finds the
        tables and passages that match a description of what you need; search finds
        short literal terms, with filename filters as needed. You can also use Python
        to inspect files and calculate.
        Keep outputs focused; do not print whole documents or the entire corpus.
        Check table headings, units, periods and footnotes before calculating.
        math, numpy (as np), scipy, re and collections are already available. For a
        known web URL use await self.fetch_url(url), not urllib.request, which
        is blocked. If fetching fails, continue with local corpus evidence or
        another source. There is no dedicated web-search tool.

        Return an OfficeQAResult with evidence filenames and character ranges,
        reasoning and calculations in rationale, and only the requested answer
        in final_answer. Do not invent page numbers or unsupported values.
        """
        ...

    async def semantic_search(
        self,
        queries: str | list[str],
        years: tuple[int, int] | None = None,
        kind: str = "any",
        top_k: int = 5,
        name_contains: str = "",
        per_document: bool = False,
    ) -> list[dict[str, Any]]:
        """Find the tables and text blocks whose content is closest in meaning to your queries; call with await.

        The corpus is indexed in blocks: each table (a table printed across pages is one block per
        page) and each text block of 200 or more characters. A block is matched on its document's
        name, its section headings and its first 6,000 characters, so a row far down a long table may
        not be found this way; use search for exact labels.
        queries is one query or a list of up to 5 rewordings of the same need; a block scores by its
        best match among them, so put different needs into separate calls.
        years=(first, last) keeps documents whose file name carries a year in that range, and documents
        without one. kind is "table", "text" or "any"; name_contains keeps documents whose file name
        contains that text. per_document=True keeps only the best-scoring block of each document,
        which is not always the block you need.
        Returns up to top_k hits (1..10, or 1..40 with per_document), best first. Each hit points to one
        block: document, year, page (its page in the PDF), start and end (its character range in the
        document), heading, score and a preview of the block's first lines (table rows with " | "
        between cells), which may not show the matching row. Read the block and its surroundings with
        self.read_document(document, start, length).
        """
        request = SearchRequest(queries, years, kind, top_k, name_contains, per_document)
        return await self._semantic_index.semantic_search(request)

    def list_documents(
        self,
        name_contains: str = "",
        offset: int = 0,
        limit: int = 100,
    ) -> list[str]:
        """List filenames, optionally filtered by year/name; paginate with offset.

        Returns at most limit names (1..100), in filename order.
        """
        return self._corpus.list_documents(name_contains, offset, limit)

    def search(
        self,
        query: str,
        name_contains: str = "",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """Find a literal phrase, ignoring case, in the corpus's original text/HTML.

        Returns the first match per document, in filename order, up to limit
        (1..20). Each hit has a document, character start, and a short snippet.
        This is not ranked search: try separate short terms and filename filters
        for years. HTML tags can interrupt phrases; retry with a shorter term.
        """
        return self._corpus.search(query, name_contains, limit)

    def read_document(
        self,
        name: str,
        start: int = 0,
        length: int = 12000,
    ) -> dict[str, Any]:
        """Read original text/HTML at a character offset, at most 24,000 characters.

        Returns document, start, end, total_chars and text. Continue from end for
        more context; read earlier ranges for table headings. Offsets are not pages.
        """
        return self._corpus.read_document(name, start, length)

    async def fetch_url(self, url: str, max_chars: int = 12000) -> dict[str, Any]:
        """Fetch an HTTP(S) text/HTML/JSON page asynchronously; call with await.

        Use this instead of blocked urllib.request or synchronous HTTP calls.
        Returns url, text and truncated, or an error. Limits: 30 seconds overall,
        1 MB decoded body, and 1..24000 output characters. On errors, continue
        with local corpus evidence or try another source; do not retry forever.
        This fetches a known URL; it is not a web-search service or PDF reader.
        """
        return await self._web_search.fetch_url(url, max_chars)


@hidden
class OfficeQAAgentWithRules(OfficeQAAgent):
    """Answer questions about U.S. federal receipts and expenditures using local files."""

    async def answer(self, instruction: Annotated[str, spec(max_string=10_000)]) -> OfficeQAResult:
        """Solve the task using the complete parsed corpus at self.corpus_dir.

        Use await self.semantic_search, self.list_documents, self.search and
        self.read_document to find and inspect evidence. semantic_search finds the
        tables and passages that match a description of what you need; search finds
        short literal terms, with filename filters as needed. You can also use Python
        to inspect files and calculate.
        Describe the data, not the analysis you will run on it, in the words a report
        of its period would use; set years to the reports that print it, and use
        per_document=True to collect it from every report of a period.
        A report's year is the one in its file name, not that of the figures in it;
        reports restate earlier years, so widen years to find later printings.
        Keep outputs focused; do not print whole documents or the entire corpus.
        Check table headings, units, periods and footnotes before calculating.
        When several tables hold what you need, list them and choose by title and
        section, not by the columns you expect; a table can continue on the next page,
        which may carry the rest of its headings.
        Take every figure from a document you read or a page you fetched, never from
        memory or estimate. Use a table that covers every requested year: when one stops
        short or a year's report is missing, look for later reports that restate those
        years and use the latest printing with the breakdown you need.
        Before extracting, decide which row and column level the question means: the
        grouped heading or total rather than one component whose label happens to
        match, and the column for the stated period rather than a comparison or
        transition column. A fiscal year is named for the calendar year in which it
        ends, so a row spanning two years belongs to the later one. An item can be split across rows or agencies, or renamed over
        the years: search each of its names in every report, add up all its rows, and
        check the sum against a table that prints it on one line. Read a list to its
        closing total and add up the entries that qualify; use broader totals as checks.
        A dash or blank cell in a listed row is zero, unless the table's own totals show
        that a figure is missing.
        Check every row you use by adding its parts, including the cells you take,
        against its printed total, and check each value against other tables of the same
        report that record the same item. A later report corrects a value only where it prints
        the same item for the same period; amounts it books against an older account are
        new transactions. Where printings disagree, keep for each cell the value that
        makes its own row add up, from the latest printing that does.
        In statistics keep repeated values as separate observations unless the question
        says otherwise. An outside series must match the question's quantity, direction
        and averaging. Give one value unless the question asks for several.
        math, numpy (as np), scipy, re and collections are already available. For a
        known web URL use await self.fetch_url(url), not urllib.request, which
        is blocked. If fetching fails, continue with local corpus evidence or
        another source. There is no dedicated web-search tool.

        Return an OfficeQAResult with evidence filenames and character ranges,
        reasoning and calculations in rationale, and only the requested answer
        in final_answer. Do not invent page numbers or unsupported values.
        """
        ...
