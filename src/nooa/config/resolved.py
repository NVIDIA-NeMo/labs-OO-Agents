# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The currently-active, resolved file config as typed objects.

``resolved_config()`` is the programmatic equivalent of ``nooa config
show``: it reads the three layered config files (``settings.yaml``,
``secrets.yaml``, ``model_config.yaml``) through the shared loaders and
returns a :class:`ResolvedConfig` rather than loose dicts.

    from nooa.config import resolved_config
    print(resolved_config())

Loader imports are kept lazy (inside the functions) to avoid an
import cycle and to keep this module's load cheap.
"""

from __future__ import annotations

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from nooa.llm.capabilities import Capabilities

# (filename, env-var) for each layered config file.
_SETTINGS = ("settings.yaml", "NEMO_OO_SETTINGS")
_SECRETS = ("secrets.yaml", "NEMO_OO_SECRETS")

log = logging.getLogger(__name__)


class Secrets(BaseModel):
    """Loaded view of ``secrets.yaml`` — the ``env:`` name→value map.

    Values are :class:`pydantic.SecretStr`, so ``repr`` / ``str`` /
    ``model_dump`` mask them as ``'**********'`` — printing a
    :class:`ResolvedConfig` never leaks a key. Call ``.get_secret_value()``
    on a value to read the plaintext.

    This is the *loaded representation*; the values are still pushed into
    ``os.environ`` by :func:`nooa.secrets.load_secrets_into_env`,
    which is what providers/litellm actually read. The map is intentionally
    open-ended (any env-var name), so it stays a ``dict`` rather than typed
    per-key fields.
    """

    model_config = ConfigDict(frozen=True)
    env: dict[str, SecretStr] = Field(default_factory=dict)


class ModelEntry(BaseModel):
    """One ``model_config.yaml`` entry, split into its three parts.

    - ``adapter`` — the adapter name (``adapter:``);
    - ``capabilities`` — the ``capabilities:`` block as
      :class:`nooa.llm.Capabilities` (an entry without one supports nothing);
    - ``settings`` — every other key, the adapter's settings, kept as written.

    Only the parts every entry shares are checked here; the adapter's
    settings are validated by ``nooa.llm.load_llm`` when it loads the entry.
    """

    model_config = ConfigDict(frozen=True)
    adapter: str
    capabilities: Capabilities = Field(default_factory=Capabilities)
    settings: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_entry(cls, alias: str, entry: dict[str, Any]) -> ModelEntry:
        """Split an entry as written into a ``ModelEntry``; a bad entry is a ``ValueError`` naming ``alias``."""
        block = entry.get("capabilities")
        try:
            return cls(
                adapter=entry.get("adapter"),
                capabilities=Capabilities() if block is None else block,
                settings={k: v for k, v in entry.items() if k not in ("adapter", "capabilities")},
            )
        except ValidationError as exc:
            raise ValueError(f"model config entry {alias!r} is invalid: {exc}") from exc


class ResolvedConfig(BaseModel):
    """Everything the three config files resolve to, as typed objects.

    - ``models`` — alias → :class:`ModelEntry`, from the ``model_config.yaml``
      layers (merged, a later file replacing whole entries). An entry without
      an adapter or with invalid capabilities is left out with a logged
      warning. The adapter's settings are not validated: ``nooa.llm.load_llm``
      checks them when it loads the entry.
    - ``secrets`` — :class:`Secrets`; values are ``SecretStr`` (masked on
      print/dump; ``.get_secret_value()`` for plaintext).
    - ``settings`` — merged ``settings.yaml`` mapping. Left as a dict because
      the rich settings object (``Config``) lives in the CLI package, which
      core can't import.
    - ``sources`` — the resolved file paths that contributed to each, lowest
      priority first (the "which file is winning?" answer).
    """

    model_config = ConfigDict(frozen=True)
    models: dict[str, ModelEntry] = Field(default_factory=dict)
    secrets: Secrets = Field(default_factory=Secrets)
    settings: dict[str, Any] = Field(default_factory=dict)
    sources: dict[str, list[str]] = Field(default_factory=dict)


def resolved_config() -> ResolvedConfig:
    """Return the currently active, resolved config across all layers.

    Secret *values* are wrapped in :class:`pydantic.SecretStr`, so they're
    masked on print / ``model_dump`` — ``print(resolved_config())`` never
    leaks a key. Read a plaintext value with
    ``resolved_config().secrets.env["KEY"].get_secret_value()``.
    """
    from nooa.layered_config import layered_paths, load_layered_yaml
    from nooa.llm.loader import model_config_files, read_llm_config

    settings = load_layered_yaml(*_SETTINGS)

    secrets_raw = load_layered_yaml(*_SECRETS)
    env_raw = secrets_raw.get("env")
    env = (
        {str(k): SecretStr(str(v)) for k, v in env_raw.items()} if isinstance(env_raw, dict) else {}
    )

    models: dict[str, ModelEntry] = {}
    for alias, entry in read_llm_config().items():
        if not isinstance(entry, dict):
            log.warning("Leaving out model %r: its entry is not a mapping", str(alias))
            continue
        try:
            models[str(alias)] = ModelEntry.from_entry(str(alias), dict(entry))
        except ValueError as exc:
            # A view of the config: one bad entry must not hide the others.
            log.warning("Leaving out %s", exc)

    return ResolvedConfig(
        models=models,
        secrets=Secrets(env=env),
        settings=settings,
        sources={
            "settings": [str(p) for p in layered_paths(*_SETTINGS)],
            "secrets": [str(p) for p in layered_paths(*_SECRETS)],
            "model_config": [str(p) for p in model_config_files()],
        },
    )


__all__ = ["ModelEntry", "Secrets", "ResolvedConfig", "resolved_config"]
