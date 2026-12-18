# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa connect --stage``: run one step of Connect without prompts and print JSON.

Each stage prints one JSON report on standard output: ``version``,
``stage``, ``ok``, ``data`` and ``error`` (``null``, or ``type`` and
``message``). The exit code is 0 when ``ok`` is true. Stages:

- ``discover``: the endpoint's model listing (GETs only).
- ``model-info``: what the listing and the public catalogue say about MODEL (GETs only).
- ``find``: which adapters the endpoint speaks; one short call per adapter
  tried, the native adapters first and the LiteLLM adapters only when none
  of them worked (decision endpoints: the decision adapters).
- ``plan``: the adapter's settings, questions and checks; no calls.
- ``check``: send the adapter's checks (``--probe``) and print the entry built
  from the checks that passed, with its optional preferences;
  ``--save-checks`` keeps the check record.
- ``save``: write the entry of a ``check`` (or ``plan``) report given with
  ``--input`` to the model config file. A report that is not ``ok`` (or
  whose basic check did not pass) is saved only with ``--yes``; ``untested``
  in the result says no check was run (a ``plan`` report, or ``--probe
  none``).

The only prompt is the masked API key prompt of ``--prompt-key``, which
needs ``--api-key-env`` (or a preset's variable) for the entry; the key,
and the value of the key variable, never appear in a report.
"""

STAGES = ("discover", "model-info", "find", "plan", "check", "save")

VERSION = 2
_MAX_INPUT = 5 * 1024 * 1024


def _key(opts):
    """The API key for the listing: the typed key, else the variable's value."""
    import os

    if opts.api_key is not None:
        return opts.api_key
    return os.environ.get(opts.api_key_env) if opts.api_key_env else None


def _require_model(opts):
    from ._connect_flow import FlowError

    if not opts.model:
        raise FlowError("give MODEL, the exact model id the endpoint expects")
    return opts.model


def _require_base(opts):
    from ._connect_flow import FlowError

    if not opts.base_url:
        raise FlowError("give --endpoint or --provider")
    return opts.base_url


def _facts(opts, model):
    """The model's facts from metadata (unless ``--no-metadata``), with the user's overrides."""
    from . import _connect_flow as flow

    found = flow.Facts()
    if not opts.no_metadata and opts.kind != "decision" and opts.base_url:
        found = flow.fetch_facts(
            opts.base_url,
            model,
            adapter=opts.adapter,
            provider=opts.provider,
            api_key=_key(opts),
            models_url=opts.models_url,
            litellm=opts.litellm,
            catalogue=not opts.no_catalogue,
            catalogue_model=opts.catalogue_model,
        )
    facts = found.facts
    if any(
        value is not None
        for value in (opts.context_window, opts.max_output_tokens, opts.levels, opts.media)
    ):
        facts = flow.with_overrides(
            facts,
            context_window=opts.context_window,
            max_output_tokens=opts.max_output_tokens,
            levels=opts.levels,
            media=opts.media,
        )
    return facts, found


def _endpoint(opts):
    from . import _connect_flow as flow

    model = _require_model(opts)
    facts, found = _facts(opts, model)
    where = flow.endpoint(
        model,
        base_url=opts.base_url,
        api_key_env=opts.api_key_env,
        provider=opts.provider,
        facts=facts,
    )
    return where, found


def _detections(search):
    return [
        {
            "adapter": detection.adapter,
            "status": detection.result.status,
            "detail": detection.result.detail,
            "error": detection.result.error,
            "fallback": detection.fallback,
        }
        for detection in search.detections
    ]


def _search_data(search):
    return {
        "adapters": list(search.adapters),
        "fallback": search.fallback,
        "stopped": search.stopped,
        "detections": _detections(search),
    }


def _adapter(opts, where, data):
    """``(adapter, tokens spent)``: ``--adapter``, else the first one ``find`` passed (calls)."""
    from . import _connect_flow as flow

    if opts.adapter:
        return opts.adapter, 0
    search = flow.find(
        where,
        kind=opts.kind,
        answers={},
        budget_tokens=opts.budget_tokens,
        api_key=opts.api_key,
    )
    data["find"] = _search_data(search)
    if not search.adapters:
        raise flow.FlowError(
            "no adapter worked for this endpoint"
            + (f" ({search.stopped})" if search.stopped else "")
            + "; see data.find, or give --adapter"
        )
    return search.adapters[0], sum(d.result.tokens for d in search.detections)


def _plan_data(plan):
    return {
        "adapter": plan.adapter,
        "settings": plan.settings,
        "known": plan.known,
        "token_estimate": plan.token_estimate,
        "checks": [
            {"name": check.name, "needs": list(check.needs), "token_estimate": check.token_estimate}
            for check in plan.checks
        ],
    }


def _questions(plugin, where):
    return [
        {
            "key": question.key,
            "prompt": question.prompt,
            "default": question.default,
            "choices": list(question.choices) if question.choices is not None else None,
        }
        for question in plugin.questions(where)
    ]


def _preferences_data(prefs):
    return [{"key": p.key, "default": p.default, "note": p.note} for p in prefs]


def stage_discover(opts):
    from . import _connect_flow as flow

    listing = flow.discover(
        _require_base(opts),
        adapter=opts.adapter,
        provider=opts.provider,
        api_key=_key(opts),
        models_url=opts.models_url,
    )
    return {
        "base_url": listing.base_url,
        "models_url": listing.models_url,
        "request_count": listing.request_count,
        "models": list(listing.models),
    }


def stage_model_info(opts):
    from . import _connect_flow as flow

    _require_base(opts)
    where, found = _endpoint(opts)
    return {
        "model": where.model,
        "facts": flow.facts_data(where.metadata),
        "notices": list(found.notices),
        "records": list(found.records),
        "request_count": found.requests,
    }


def stage_find(opts):
    from . import _connect_flow as flow

    where, found = _endpoint(opts)
    search = flow.find(
        where,
        kind=opts.kind,
        answers={opts.adapter: opts.answers} if opts.adapter else {},
        budget_tokens=opts.budget_tokens,
        api_key=opts.api_key,
    )
    data = _search_data(search)
    data["notices"] = list(found.notices)
    data["_ok"] = bool(search.adapters)
    return data


def stage_plan(opts):
    from . import _connect_flow as flow

    where, found = _endpoint(opts)
    preset = opts.provider_preset
    adapter = opts.adapter or (
        preset.adapter if preset is not None and opts.kind == "llm" else None
    )
    if not adapter:
        raise flow.FlowError("give --adapter (or run --stage find to see which adapters work)")
    plan = flow.make_plan(adapter, where, opts.answers)
    data = _plan_data(plan)
    data["model"] = where.model
    data["alias"] = opts.alias
    data["questions"] = _questions(plan.plugin, where)
    data["facts"] = flow.facts_data(where.metadata)
    data["notices"] = list(found.notices)
    return data


def stage_check(opts):
    from nooa.llm.connect import check_record, save_checks

    from . import _connect_flow as flow

    where, found = _endpoint(opts)
    data = {"model": where.model, "alias": opts.alias, "notices": list(found.notices)}
    adapter, spent = _adapter(opts, where, data)
    plan = flow.make_plan(adapter, where, opts.answers)
    checks = flow.selected_checks(plan, opts.probe)
    budget = None if opts.budget_tokens is None else max(0, opts.budget_tokens - spent)
    results = flow.run(
        plan, opts.alias or "connect-check", checks, budget_tokens=budget, api_key=opts.api_key
    )
    entry = flow.build_entry(plan, results)
    prefs = flow.preferences(entry, flow.passed_checks(results))
    if opts.save_checks:
        data["save_checks"] = str(save_checks(opts.save_checks, results))
    data.update(_plan_data(plan))
    data["entry"] = entry
    data["preferences"] = _preferences_data(prefs)
    data["yaml"] = flow.render(opts.alias or where.model, entry, prefs)
    data["results"] = check_record(results)["checks"]
    data["_ok"] = opts.probe == "none" or (bool(results) and results[0].status == "passed")
    return data


def _read_input(path):
    import json
    from pathlib import Path

    from ._connect_flow import FlowError

    with Path(path).open("rb") as source:
        raw = source.read(_MAX_INPUT + 1)
    if len(raw) > _MAX_INPUT:
        raise FlowError("--input exceeds 5 MiB")
    try:
        document = json.loads(raw)
    except ValueError:
        raise FlowError("--input is not JSON") from None
    data = document.get("data", document) if isinstance(document, dict) else None
    if not isinstance(data, dict):
        raise FlowError("--input must be the JSON report of --stage check or plan")
    return document.get("ok") is not False, data


def stage_save(opts):
    from . import _connect_flow as flow

    if not opts.input_file:
        raise flow.FlowError("--stage save needs --input (the report of --stage check)")
    ok, data = _read_input(opts.input_file)
    results = data.get("results") if isinstance(data.get("results"), list) else []
    basic = results[0] if results and isinstance(results[0], dict) else None
    failed = not ok or (basic is not None and basic.get("status") != "passed")
    if failed and not opts.yes:
        raise flow.FlowError(
            "--input is a report whose checks failed (ok is false or the basic check did not "
            "pass), so the entry would claim nothing it was checked for; pass --yes to save it anyway"
        )
    entry = data.get("entry")
    if entry is None and isinstance(data.get("adapter"), str):
        entry = {
            "adapter": data["adapter"],
            **dict(data.get("settings") or {}),
            "capabilities": dict(data.get("known") or {}),
        }
    if not isinstance(entry, dict) or not isinstance(entry.get("adapter"), str):
        raise flow.FlowError("--input has no entry; run --stage check first")
    alias = opts.alias or data.get("alias")
    if not isinstance(alias, str) or not alias:
        raise flow.FlowError("give --as, the alias to save")
    path = opts.output
    expected = flow.current_entry(path, alias)
    if not flow.missing(expected) and not opts.yes:
        raise flow.FlowError(
            f"{path} already has {alias!r}; pass --yes to replace it, or choose another --as"
        )
    prefs = flow.preferences(entry, flow.passed_checks(results))
    flow.save(path, alias, entry, prefs, expected=expected)
    return {
        "alias": alias,
        "path": str(path),
        "adapter": entry["adapter"],
        "replaced": not flow.missing(expected),
        "untested": not results,  # a plan report, or a check report of --probe none
    }


HANDLERS = {
    "discover": stage_discover,
    "model-info": stage_model_info,
    "find": stage_find,
    "plan": stage_plan,
    "check": stage_check,
    "save": stage_save,
}


def _scrub(text, secrets):
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "[redacted]")
    return text


def run_stage(stage, opts):
    """Run ``stage`` with the command's options ``opts``; print its JSON report; return the exit code."""
    import json
    import os

    import click

    from nooa._platform import PosixOnlyFeatureError
    from nooa.llm.connect import DiscoveryError, WriteError
    from nooa.llm.errors import ModelError

    from ._connect_flow import FlowError

    report = {"version": VERSION, "stage": stage, "ok": False, "data": None, "error": None}
    try:
        data = HANDLERS[stage](opts)
        report["ok"] = bool(data.pop("_ok", True))
        report["data"] = data
    except (
        FlowError,
        DiscoveryError,
        WriteError,
        ModelError,
        PosixOnlyFeatureError,
        ValueError,
        OSError,
    ) as exc:
        message = getattr(exc, "message", None) or str(exc)
        report["error"] = {"type": type(exc).__name__, "message": message}
    secrets = [opts.api_key]
    if opts.api_key_env:
        secrets.append(os.environ.get(opts.api_key_env))
    text = _scrub(json.dumps(report, indent=2, default=str), secrets)
    click.echo(text)
    return 0 if report["ok"] else 1
