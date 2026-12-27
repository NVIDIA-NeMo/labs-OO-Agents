# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What ``nooa connect`` does, shared by the stages and the guided setup; no prompts.

Each function is a small synchronous step over ``nooa.llm.connect``:
read the endpoint's metadata (``fetch_facts``), find the adapters it speaks
(``find``), build one adapter's checks (``make_plan``), send them
(``run``), build the entry from the checks that passed (``build_entry``)
and save it (``save``). The stages print each step's result as JSON; the
guided setup asks the user in between. Nothing here imports ``nooa`` at
module load, so ``nooa connect --help`` stays fast.
"""

import asyncio
import copy
import dataclasses
import re
from pathlib import Path

KINDS = ("llm", "decision")
MEDIA_KINDS = ("image", "pdf", "audio", "video")


class FlowError(ValueError):
    """A step can't go on: a wrong option or answer. The message is safe to show."""


def parse_sets(values):
    """``--set KEY=VALUE`` answers as a dict; each value is read as YAML (``null``, ``8192``...).

    Values are read as the loader reads its files (``off``/``on`` stay names).
    """
    import yaml

    from nooa.llm.loader import parse_config_text

    answers = {}
    for item in values or ():
        key, sep, raw = item.partition("=")
        key = key.strip()
        if not sep or not key:
            raise FlowError(f"--set takes KEY=VALUE, got {item!r}")
        try:
            answers[key] = parse_config_text(raw) if raw.strip() else None
        except yaml.YAMLError:
            raise FlowError(f"--set {key}: the value is not valid YAML") from None
    return answers


def parse_kinds(value):
    """A comma-separated list of media kinds; ``""`` or ``-`` is none, ``None`` not given."""
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        kinds = [str(kind).strip() for kind in value]
    else:
        text = value.strip()
        kinds = [] if text in ("", "-") else [part.strip() for part in text.split(",")]
    unknown = [kind for kind in kinds if kind not in MEDIA_KINDS]
    if unknown:
        raise FlowError(
            f"unknown media kind {', '.join(unknown)}; choose from {', '.join(MEDIA_KINDS)}"
        )
    return list(dict.fromkeys(kinds))


def parse_levels(value):
    """A comma-separated list of reasoning level names, or ``None`` when not given."""
    if value is None:
        return None
    levels = [part.strip() for part in value.split(",") if part.strip()]
    if len(set(levels)) != len(levels):
        raise FlowError("--levels: each level once")
    return levels


def adapters(kind=None):
    """The adapters that have a Connect plugin, of ``kind`` when given, in table order."""
    from nooa.llm.registry import connect_adapters

    return connect_adapters(kind)


def label(adapter):
    """The name shown for ``adapter``: its row's ``connect_label``, else the adapter's name."""
    from nooa.llm.registry import adapter_spec

    try:
        return adapter_spec(adapter).connect_label or adapter
    except Exception:  # an unknown name is shown as it is
        return adapter


def adapter_kind(adapter):
    """``"llm"`` or ``"decision"`` for ``adapter``; ``FlowError`` for an unknown one."""
    from nooa.llm.registry import adapter_spec

    try:
        spec = adapter_spec(adapter)
    except Exception:
        spec = None
    if spec is None or spec.connect is None:
        raise FlowError(f"unknown adapter {adapter!r}; choose one of {', '.join(adapters())}")
    return spec.kind


def preset(provider):
    """The provider preset, ``None`` for ``custom`` or none; ``FlowError`` if unknown."""
    from nooa.llm.connect import PROVIDERS

    if provider in (None, "", "custom"):
        return None
    if provider not in PROVIDERS:
        raise FlowError(
            f"unknown provider {provider!r}; choose one of {', '.join([*PROVIDERS, 'custom'])}"
        )
    return PROVIDERS[provider]


def listing_style(adapter, provider=None):
    """How the model listing is read, as the row of the adapter (else the preset's) says."""
    from nooa.llm.registry import adapter_spec

    found = preset(provider)
    name = adapter or (found.adapter if found else None)
    if name is None:
        return "openai"
    try:
        return adapter_spec(name).connect_listing
    except Exception:  # an unknown adapter is reported where it is used
        return "openai"


def endpoint(model, *, base_url=None, api_key_env=None, provider=None, facts=None):
    """The ``nooa.llm.connect.Endpoint`` the plugins read."""
    from nooa.llm.connect import Endpoint

    return Endpoint(
        model=model, base_url=base_url, api_key_env=api_key_env, provider=provider, metadata=facts
    )


def listing_key(base_url, models_url, api_key, key_env=None):
    """The key to send with the model listing, or ``None``.

    ``key_env`` is ``--discovery-api-key-env``: ``-`` or empty means no
    key; otherwise the named variable is read and must be set. Without it
    the endpoint's key ``api_key`` goes to the listing only on the
    endpoint's own origin (scheme, host and port): a ``models_url`` on
    another server is read without a key, so the endpoint's key never goes
    to a different server unless the user names a key for it.
    """
    import os

    if key_env is not None:
        if key_env in {"", "-"}:
            return None
        if not is_variable_name(key_env):
            raise FlowError("--discovery-api-key-env must be a variable name, or - for no key")
        value = os.environ.get(key_env)
        if not value:
            raise FlowError(f"the listing key variable {key_env} is not set")
        return value
    if models_url and _origin(models_url) != _origin(base_url):
        return None
    return api_key


def is_variable_name(name):
    """Whether ``name`` can name an environment variable (letters, digits, ``_``; no digit first)."""
    return re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) is not None


def discover(
    base_url, *, adapter=None, provider=None, api_key=None, models_url=None, listing_key_env=None
):
    """The endpoint's model listing (GETs only); ``DiscoveryError`` when it fails.

    The listing is read with ``listing_key(base_url, models_url, api_key,
    listing_key_env)``: the endpoint's key only on its own origin, unless
    ``--discovery-api-key-env`` names the listing's own key.
    """
    from nooa.llm import connect

    return asyncio.run(
        connect.discover(
            base_url,
            listing=listing_style(adapter, provider),
            api_key=listing_key(base_url, models_url, api_key, listing_key_env),
            models_url=models_url,
        )
    )


def _origin(url):
    from urllib.parse import urlsplit

    parts = urlsplit(url.strip())
    port = parts.port or {"https": 443, "http": 80}.get(parts.scheme.lower())
    return parts.scheme.lower(), (parts.hostname or "").lower(), port


@dataclasses.dataclass
class Facts:
    """What the metadata said about one model: the facts, notices, and the records behind them."""

    facts: object = None
    notices: tuple = ()
    records: tuple = ()
    requests: int = 0


def fetch_facts(
    base_url,
    model,
    *,
    adapter=None,
    provider=None,
    api_key=None,
    models_url=None,
    litellm=False,
    catalogue=True,
    catalogue_model=None,
    listing=None,
    listing_key_env=None,
):
    """The ``ModelFacts`` the listing and the public catalogue give for ``model``; GETs only.

    A failed listing or catalogue is a notice, not an error. The catalogue
    record is used only when ``catalogue_model`` names it or exactly one
    record has the model's id. The listing's key is ``listing_key`` (as for
    ``discover``).
    """
    from nooa.llm import connect

    listing_api_key = listing_key(base_url, models_url, api_key, listing_key_env)

    async def collect():
        details = await connect.server_details(
            base_url,
            model,
            listing_style=listing_style(adapter, provider),
            api_key=api_key,
            listing_api_key=listing_api_key,
            listing=listing,
            models_url=models_url,
            litellm=litellm,
            catalogue_id=catalogue_model,
        )
        notices = list(details.notices)
        record = details.catalogue_model
        requests = details.requests
        openrouter = connect.normalize_endpoint(base_url) == "https://openrouter.ai/api/v1"
        if record is None and catalogue and not openrouter:
            try:
                records = await connect.catalogue()
                requests += 1
            except Exception:
                records = []
                notices.append("The public model catalogue could not be read.")
            if catalogue_model is not None:
                matches = [item for item in records if item.get("id") == catalogue_model]
            else:
                matches = connect.match_models(model, records)
            if len(matches) == 1:
                record = matches[0]
            elif len(matches) > 1:
                notices.append("Several catalogue records match; pick one with --catalogue-model.")
        facts = connect.model_facts(
            model,
            base_url=base_url,
            endpoint_model=details.model,
            catalogue=record,
            source=base_url,
        )
        return Facts(facts, tuple(notices), tuple(details.records), requests)

    return asyncio.run(collect())


def with_overrides(facts, *, context_window=None, max_output_tokens=None, levels=None, media=None):
    """``facts`` with what the user gave instead: context window, reply limit, levels, media."""
    from nooa.llm.connect import ModelFacts

    facts = facts or ModelFacts()
    changes = {}
    if context_window is not None:
        changes["context_window"] = context_window
    if max_output_tokens is not None:
        changes["max_output_tokens"] = max_output_tokens
    if levels is not None:
        changes["reasoning_levels"] = tuple(levels)
    if media is not None:
        changes["media"] = tuple(media)
    if not changes:
        return facts
    sources = dict(facts.sources)
    sources.update({key: "user" for key in changes if key != "reasoning_levels"})
    return dataclasses.replace(facts, sources=sources, **changes)


def find(where, *, kind="llm", answers=None, budget_tokens=None, api_key=None):
    """Which adapters ``where`` speaks (``AdapterSearch``): one short call per adapter tried.

    The native adapters of ``kind`` are tried first and its fallback
    adapters (LiteLLM's) only when none of them worked; each adapter's row
    says which it is.
    """
    from nooa.llm import connect

    return asyncio.run(
        connect.find_adapters(
            where,
            kind=kind,
            answers=answers or {},
            budget_tokens=budget_tokens,
            api_key=api_key,
        )
    )


def make_plan(adapter, where, answers=None):
    """The ``Plan`` of ``adapter``: its settings, known capabilities and checks; no calls."""
    from nooa.llm import connect
    from nooa.llm.errors import ConfigError

    adapter_kind(adapter)
    try:
        return connect.plan(adapter, where, answers or {})
    except ConfigError as exc:  # a wrong --set name or an adapter Connect can't set up
        raise FlowError(exc.message) from None


def selected_checks(plan, probe="all"):
    """The plan's checks for ``probe``: ``all``, ``minimal`` (the first, basic check) or ``none``."""
    if probe == "none":
        return ()
    if probe == "minimal":
        return plan.checks[:1]
    return plan.checks


def run(plan, alias, checks, *, budget_tokens=None, api_key=None, on_result=None):
    """Send ``checks`` through the plan's adapter; return the ``CheckResult`` list.

    ``on_result`` is called with each result as it arrives (for progress).
    """
    from nooa.llm import connect

    async def collect():
        results = []
        async for result in connect.run_checks(
            plan.plugin,
            alias,
            plan.settings,
            list(checks),
            budget_tokens=budget_tokens,
            api_key=api_key,
        ):
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    return asyncio.run(collect())


def build_entry(plan, results):
    """The entry from the plan's settings, its known capabilities and the passed checks."""
    from nooa.llm.connect import merge_findings

    return merge_findings(plan.adapter, plan.settings, plan.known, results)


def _decided(plan, results):
    """What the checks that gave an answer (passed or failed) decided again.

    A check decides the capabilities its trial claims: ``tools``, each
    ``media_input`` MIME type and each reasoning level. A check that was
    skipped or gave no clear answer decides nothing.
    """
    answered = {r.name for r in results or () if r.status in ("passed", "failed")}
    decided = {"tools": False, "media_input": set(), "reasoning_levels": set()}
    for check in getattr(plan, "checks", None) or ():
        if check.name not in answered:
            continue
        trial = check.trial
        if getattr(trial, "tools", False):
            decided["tools"] = True
        decided["media_input"].update((getattr(trial, "media_input", None) or {}).keys())
        decided["reasoning_levels"].update(getattr(trial, "reasoning_levels", None) or ())
    return decided


def keep_saved(entry, saved, plan, results):
    """``entry`` with the saved evidence that no check decided again added back.

    ``saved`` holds the edited entry's ``capabilities`` and
    ``reasoning_settings``. A saved value changes only when a check for it
    passed or failed in this run: a check that was not run (``--probe none``,
    a narrower ``--probe`` list, a skipped check) keeps what was saved. A
    saved MIME pattern (``image/*``) counts as checked when a checked type
    matches it.
    """
    import fnmatch

    decided = _decided(plan, results)
    entry = copy.deepcopy(entry)
    capabilities = entry.setdefault("capabilities", {})
    old = saved.get("capabilities") or {}
    for key, value in old.items():
        if key in ("media_input", "reasoning_levels"):
            continue
        if key == "tools" and decided["tools"]:
            continue
        capabilities.setdefault(key, copy.deepcopy(value))
    media = old.get("media_input")
    if isinstance(media, dict):
        checked = decided["media_input"]
        for mime, support in media.items():
            if any(mime == c or fnmatch.fnmatch(c, mime) for c in checked):
                continue
            capabilities.setdefault("media_input", {}).setdefault(mime, copy.deepcopy(support))
    levels = old.get("reasoning_levels")
    old_settings = saved.get("reasoning_settings") or {}
    if isinstance(levels, (list, tuple)):
        for level in levels:
            if level in decided["reasoning_levels"]:
                continue
            current = capabilities.setdefault("reasoning_levels", [])
            if level not in current:
                current.append(level)
            if isinstance(old_settings, dict) and level in old_settings:
                entry.setdefault("reasoning_settings", {}).setdefault(
                    level, copy.deepcopy(old_settings[level])
                )
    return entry


def preferences(entry, passed=()):
    """The optional settings written as comments under ``entry`` (its plugin's list).

    ``passed`` names the checks that passed, so a preference is offered only
    where a check showed it works.
    """
    from nooa.llm.capabilities import Capabilities
    from nooa.llm.registry import load_connect_plugin

    adapter = entry.get("adapter")
    plugin = load_connect_plugin(adapter) if isinstance(adapter, str) else None
    if plugin is None:
        raise FlowError(f"the entry's adapter {adapter!r} has no Connect plugin")
    settings = {
        key: value for key, value in entry.items() if key not in ("adapter", "capabilities")
    }
    try:
        capabilities = Capabilities.model_validate(entry.get("capabilities") or {})
    except Exception:
        capabilities = Capabilities()
    return list(plugin.preferences(settings, capabilities, frozenset(passed)))


def passed_checks(results):
    """The names of the checks that passed, from ``CheckResult``s or their JSON records."""
    names = set()
    for result in results or ():
        status = result.get("status") if isinstance(result, dict) else result.status
        name = result.get("name") if isinstance(result, dict) else result.name
        if status == "passed" and isinstance(name, str):
            names.add(name)
    return names


def render(alias, entry, prefs=()):
    """The YAML text the entry is saved as, preferences as comments; no checks."""
    from nooa.llm.connect import render_entry

    return render_entry(alias, entry, prefs)


def check_entry(alias, entry, prefs=()):
    """Check that the entry and each preference load (no network); return its YAML text."""
    from nooa.llm.connect import check_entry as check

    return asyncio.run(check(alias, entry, prefs))


def current_entry(path, alias):
    """``alias_target`` of ``alias`` in the file ``path`` (``ALIAS_MISSING`` if not there)."""
    from nooa.llm.connect import alias_target

    return alias_target(read_models(path), alias)


def read_models(path):
    """The ``models:`` mapping of the file ``path`` (``{}`` when it doesn't exist).

    Read by the loader's own reader, so an entry compares equal to what
    ``write_entry`` sees (``off``/``on`` level names stay strings) and a
    file the loader refuses is refused here too. A YAML error names only
    its line: the parser's message quotes the file, which may hold a key.
    """
    import yaml

    from nooa.llm.errors import ConfigError
    from nooa.llm.loader import _read_file

    path = Path(path)
    if not path.exists():
        return {}
    try:
        return dict(_read_file(path))
    except ConfigError as exc:
        cause = exc.__cause__
        if isinstance(cause, yaml.YAMLError):
            mark = getattr(cause, "problem_mark", None)
            where = f" (line {mark.line + 1})" if mark is not None else ""
            raise FlowError(f"{path} is not valid YAML{where}") from None
        raise FlowError(str(exc)) from None


def missing(value):
    """Whether ``current_entry`` found no entry."""
    from nooa.llm.connect import ALIAS_MISSING

    return value is ALIAS_MISSING


def save(path, alias, entry, prefs, *, expected):
    """Write the entry to ``path`` (checked first; ``WriteError`` if the file changed)."""
    from nooa.llm.connect import write_entry

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(write_entry(path, alias, entry, expected=expected, preferences=prefs))


def facts_data(facts):
    """``ModelFacts`` as JSON data (``None`` stays ``None``)."""
    if facts is None:
        return None
    data = dataclasses.asdict(facts)
    data["reasoning"] = dict(facts.reasoning)
    data["sources"] = dict(facts.sources)
    return data
