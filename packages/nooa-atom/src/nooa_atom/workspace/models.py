# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The model configuration as one workspace sees it.

``nooa.llm``'s chain takes its project layer from the launch directory, not
from the workspace a session works in. A session in workspace ``W`` also
reads ``W/.nooa/model_config.yaml``. Priority, lowest first:

1. the user file and the launch project's file (``nooa.llm.loader.model_config_files``);
2. ``W/.nooa/model_config.yaml``, only when ``W`` is trusted
   (``nooa.workspace_trust``): an untrusted folder must not point a model
   alias, and with it the user's key, at its own server;
3. the files in ``NOOA_MODEL_CONFIG`` (an explicit environment variable still wins).

The merged entries are kept per workspace and passed to ``nooa.llm.load_llm``
as its ``config`` (``load_workspace_llm``), so one process serving several
workspaces resolves each session's aliases against its own workspace only.
They are read again when a file in the chain is added, removed or changed.
"""

from __future__ import annotations

import logging
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

from nooa.llm import ConfigError

logger = logging.getLogger(__name__)

_cache: dict[Path, tuple[tuple[Any, ...], dict[str, Any]]] = {}
"""By resolved workspace: the files' stamp and the merged entries read from them."""


class ModelConfigurationError(ConfigError):
    """A model configuration file can't be read; repair it and try again.

    Not the same as an alias the configuration does not name: that is a
    plain ``ConfigError``. A failed read is never cached, so the next call
    reads the files again.
    """


def workspace_config_file(workspace: Path) -> Path:
    """The workspace's own model configuration file (it may not exist)."""
    from nooa.llm.loader import MODEL_CONFIG_FILE

    return Path(workspace) / ".nooa" / MODEL_CONFIG_FILE


def model_config_files(workspace: Path) -> list[Path]:
    """The model configuration files of ``workspace``, lowest priority first.

    ``nooa.llm``'s chain with the workspace file placed below the
    ``NOOA_MODEL_CONFIG`` files. Only existing files, resolved; a file
    that appears twice keeps its higher-priority place. The workspace file
    is left out unless the workspace is trusted, and the launch project's
    file unless the launch directory is (``nooa.workspace_trust``).
    """
    from nooa.layered_config import layered_paths
    from nooa.llm import loader
    from nooa.workspace_trust import is_trusted, launch_project_trusted

    own = workspace_config_file(workspace)
    _check_env_files(loader.MODEL_CONFIG_ENV)
    return layered_paths(
        loader.MODEL_CONFIG_FILE,
        loader.MODEL_CONFIG_ENV,
        include_project=launch_project_trusted(),
        above_project=[own] if is_trusted(workspace) else [],
    )


def _check_env_files(env_var: str) -> None:
    """Raise ``ModelConfigurationError`` for a file in ``env_var`` that can't be checked.

    ``layered_paths`` leaves out a file it can't check (a folder on its
    path that can't be opened, say) as if it did not exist; an explicit
    override must not be replaced silently by a lower-priority file. A
    file that does not exist is still skipped.
    """
    for entry in os.environ.get(env_var, "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        path = Path(entry).expanduser()
        try:
            path.stat()
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError as exc:
            raise ModelConfigurationError(
                f"The model configuration can't be read; repair the file and try again. "
                f"Can't check model config {path} ({env_var}): {exc.strerror or exc}"
            ) from exc


def _client_safe(message: str, exc: ConfigError, files: list[Path]) -> str:
    """``message`` without the YAML source it quotes: a broken line can hold a key.

    A YAML error is told by fixed text with its file, line and column only:
    none of the parser's text, which quotes the source.
    """
    import yaml

    cause = exc.__cause__
    if not isinstance(cause, yaml.YAMLError):
        return message
    path = next((p for p in files if str(p) in message), None)
    where = str(path) if path is not None else "a model config file"
    mark = getattr(cause, "problem_mark", None)
    if mark is None:
        return f"invalid YAML in {where}"
    return f"invalid YAML at {where} line {mark.line + 1} column {mark.column + 1}"


def _stamp(files: list[Path]) -> tuple[Any, ...]:
    stamp: list[tuple[str, int, int]] = []
    for path in files:
        with suppress(OSError):
            status = path.stat()
            stamp.append((str(path), status.st_mtime_ns, status.st_size))
    return tuple(stamp)


def workspace_models(workspace: Path) -> dict[str, Any]:
    """The merged model entries of ``workspace``, by alias.

    ``nooa.llm.loader.read_llm_config`` of ``model_config_files``: a later
    file replaces an alias's whole entry, and ``null`` removes it; a file
    that can't be read or parsed is a ``ModelConfigurationError`` naming
    it, and nothing is cached. Read again only when a file was added,
    removed or changed since the last call.
    """
    from nooa.llm import loader

    files = model_config_files(workspace)
    stamp = _stamp(files)
    key = Path(workspace).resolve()
    cached = _cache.get(key)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    safe = None
    try:
        merged = loader.read_llm_config(files)
    except ConfigError as exc:
        # Not the parser's full text, in the log either: it can quote a key.
        safe = _client_safe(exc.message.rstrip(), exc, files)
    if safe is not None:
        logger.warning("The model configuration can't be read: %s", safe)
        # Raised outside the handler: neither the cause nor the context keeps the
        # parser's error, which a log with its traceback would print.
        raise ModelConfigurationError(
            "The model configuration can't be read; repair the file and try again. " + safe
        )
    _cache[key] = (stamp, merged)
    return merged


def default_model(workspace: Path) -> str | None:
    """The model alias a session of ``workspace`` uses when none is named.

    ``atom.default_model`` from the settings (``.nooa/settings.yaml``, saved
    by ``set_default_model``), else the first alias the workspace's model
    configuration names that ``load_llm`` takes (a decision-model entry is
    skipped); ``None`` when there is neither. ``NOOA_MODEL``,
    when set, wins over both: the hosts apply it
    (``WorkspaceLLMFactory(default=...)``).
    """
    from nooa_atom.workspace.options import AtomOptions

    saved = AtomOptions.load(workspace).default_model
    if saved:
        return saved
    return next(
        (alias for alias, entry in workspace_models(workspace).items() if _is_llm_entry(entry)),
        None,
    )


def _is_llm_entry(entry: Any) -> bool:
    """False for an entry whose adapter is not an LLM adapter (a decision model).

    An entry without a known adapter stays a candidate: loading it reports the error.
    """
    from collections.abc import Mapping

    from nooa.llm import ModelError
    from nooa.llm.registry import adapter_spec

    name = entry.get("adapter") if isinstance(entry, Mapping) else None
    if not isinstance(name, str):
        return True
    try:
        return adapter_spec(name).kind == "llm"
    except ModelError:
        return True


def load_workspace_llm(
    name: str,
    workspace: Path,
    *,
    reasoning_level: str | None = None,
    max_output_tokens: int | None = None,
) -> Any:
    """Load the model alias ``name`` as ``workspace`` configures it.

    ``nooa.llm.load_llm`` with the workspace's merged entries
    (``workspace_models``) and no limiter: calls are admitted at once, with
    no concurrency cap and no shared pause after a rate limit. A name
    that is not an alias there, or an entry ``load_llm`` rejects, is a
    ``nooa.llm.ConfigError`` naming it; when no model is configured and an
    old ``llm_config.yaml`` sits where a ``model_config.yaml`` would be read,
    the error says to set the models up again with ``nooa connect``.
    Loading never contacts the endpoint.
    """
    from nooa.llm import ConfigError, load_llm

    models = workspace_models(workspace)
    try:
        return load_llm(
            name,
            config=models,
            reasoning_level=reasoning_level,
            max_output_tokens=max_output_tokens,
        )
    except ConfigError as exc:
        hint = old_config_hint(workspace) if not models else ""
        if not hint:
            raise
        raise ConfigError(f"{exc.message}; {hint}") from exc


def old_config_hint(workspace: Path) -> str:
    """``nooa.llm.loader.old_config_hint`` for ``workspace``: its own ``.nooa`` and the user's.

    The workspace's old file counts only when the workspace is trusted, as
    its ``model_config.yaml`` would.
    """
    from nooa.llm import loader
    from nooa.workspace_trust import is_trusted

    return loader.old_config_hint(
        trust_project_config=is_trusted(workspace), project_dir=Path(workspace) / ".nooa"
    )
