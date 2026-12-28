# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The guided ``nooa connect``: five screens from an endpoint to a saved alias.

1. Connection: the provider preset or address, and where the API key comes from.
2. Model: the model from the endpoint's listing, and what its metadata says.
3. Adapter: which API the endpoint speaks. One short call per adapter, the
   native adapters first; the LiteLLM adapters are tried only when none of
   them works, and the screen says so.
4. Settings and checks: the adapter plugin's questions, then its checks
   within the token budget.
5. Save: the entry with its optional preferences as comments, then the file.

No model call is sent before the user agrees (or passes ``--yes``); the
listing and catalogue reads are GETs. The work itself is in
``_connect_flow``; this module only asks and prints. ``--edit-model``
starts from a saved entry: its adapter and settings are kept, and the
checks run again.
"""

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import click

from . import _connect_flow as flow
from . import _connect_prompts as prompts
from . import _connect_view as view


@dataclass
class Setup:
    """What the guided setup has gathered so far."""

    opts: object
    kind: str = "llm"
    base_url: str | None = None
    api_key_env: str | None = None
    api_key: str | None = None
    model: str | None = None
    facts: object = None
    notices: tuple = ()
    adapter: str | None = None
    answers: dict = field(default_factory=dict)
    plan: object = None
    results: list = field(default_factory=list)
    spent: int = 0
    alias: str | None = None
    path: Path | None = None
    edit_source: Path | None = None
    # The entry the edit started from (``alias_target`` of its file): saving
    # back to it is refused if the file changed it since.
    edit_entry: object = None
    # The edited entry's saved capabilities and reasoning_settings: what no
    # check decides again is kept as saved.
    saved_evidence: dict = field(default_factory=dict)

    @property
    def yes(self):
        return self.opts.yes

    def secrets(self):
        """Values that must never be printed: the typed key, the variable's value and
        every other secret the answers or the plan's settings point at."""
        from nooa.llm.connect import secret_values

        values = [self.api_key]
        if self.api_key_env:
            values.append(os.environ.get(self.api_key_env))
        settings = getattr(self.plan, "settings", None) or {}
        values += secret_values([self.answers, settings])
        return sorted({v for v in values if v and len(v) >= 4}, key=len, reverse=True)

    def scrub(self, text):
        for secret in self.secrets():
            text = text.replace(secret, "[redacted]")
        return text


class Stop(Exception):
    """End the setup with a message and exit code 1; nothing is saved."""


def run_wizard(opts):
    """Run the guided setup with the command's ``Options``; exit 1 when stopped or cancelled."""
    from nooa._platform import PosixOnlyFeatureError
    from nooa.llm.connect import DiscoveryError, WriteError
    from nooa.llm.errors import ModelError

    setup = Setup(opts)
    try:
        with view.quiet_provider_messages():
            _run(setup)
    except click.Abort:
        click.echo()
        view.note("Cancelled. Nothing was saved.")
        raise click.exceptions.Exit(1) from None
    except (
        Stop,
        flow.FlowError,
        DiscoveryError,
        WriteError,
        ModelError,
        PosixOnlyFeatureError,
    ) as exc:
        message = getattr(exc, "message", None) or str(exc)
        view.warning(setup.scrub(message), err=True)
        view.note("Nothing was saved.", err=True)
        raise click.exceptions.Exit(1) from None


def _run(setup):
    opts = setup.opts
    view.intro(probe=opts.probe)
    if opts.edit_model is not None:
        _load_saved(setup)
    else:
        setup.kind = opts.kind
        setup.adapter = opts.adapter
        setup.answers = dict(opts.answers)
        setup.alias = opts.alias
    if setup.yes:
        _require_script_options(setup)
    view.step(1, "Connection")
    _connection(setup)
    view.step(2, "Model")
    _model(setup)
    view.step(3, "Adapter")
    _adapter(setup)
    view.step(4, "Settings and checks")
    _settings(setup)
    _checks(setup)
    view.step(5, "Save")
    _save(setup)


def _require_script_options(setup):
    opts = setup.opts
    missing = []
    if not (setup.model or opts.model):
        missing.append("MODEL")
    if not setup.alias:
        missing.append("--as")
    if not (setup.base_url or opts.base_url):
        missing.append("--provider or --endpoint")
    if missing:
        raise click.UsageError("--yes needs " + ", ".join(missing))
    variable = setup.api_key_env if setup.edit_source is not None else opts.api_key_env
    if opts.prompt_key and not variable:
        raise click.UsageError(
            "--prompt-key with --yes needs --api-key-env NAME: the variable the saved entry "
            "reads the key from (or a --provider preset that names one)"
        )


# ---- editing a saved entry ----


def _load_saved(setup):
    from nooa.llm.connect import alias_target

    from ._connect_registry import entries

    opts = setup.opts
    try:
        saved = entries(opts.output if opts.output and opts.output.exists() else None)
    except ValueError as exc:
        raise Stop(str(exc)) from None
    usable = {alias: found for alias, found in saved.items() if "adapter" in found[0]}
    name = opts.edit_model
    if not name:
        if not usable:
            raise Stop("No saved entry with an adapter to edit; run nooa connect to add one.")
        name = prompts.prompt(
            "Alias to edit", choices=sorted(usable), searchable=True, open_menu=True
        )
    if name not in usable:
        raise Stop(
            f"No saved entry {name!r} with an adapter"
            + (
                " (entries without adapter: are from the old format; set them up again)"
                if name in saved
                else ""
            )
        )
    _, source = usable[name]
    try:
        models = flow.read_models(source)
    except flow.FlowError as exc:
        raise Stop(str(exc)) from None
    # The edit starts from this read and the save compares against it, so
    # a change after the chain was read cannot slip in between the two.
    entry = models.get(name)
    if not isinstance(entry, dict) or "adapter" not in entry:
        raise Stop(f"{name} in {source} changed while it was read; run the edit again.")
    setup.edit_entry = alias_target(models, name)
    setup.alias = name
    setup.edit_source = source
    setup.adapter = entry["adapter"]
    setup.kind = flow.adapter_kind(entry["adapter"])
    setup.model = entry.get("model")
    setup.base_url = entry.get("base_url") or entry.get("endpoint") or entry.get("api_base")
    setup.api_key_env = entry.get("api_key_env")
    kept = {
        key: value
        for key, value in entry.items()
        if key
        not in {
            "adapter",
            "capabilities",
            "reasoning_settings",
            "model",
            "base_url",
            "endpoint",
            "api_base",
            "api_key_env",
        }
    }
    setup.answers = {**kept, **opts.answers}
    saved_capabilities = entry.get("capabilities") or {}
    for key in ("context_window", "max_output_tokens"):  # set by hand or from metadata: kept
        if getattr(opts, key) is None and isinstance(saved_capabilities.get(key), int):
            setattr(opts, key, saved_capabilities[key])
    setup.saved_evidence = {
        "capabilities": saved_capabilities if isinstance(saved_capabilities, dict) else {},
        "reasoning_settings": entry.get("reasoning_settings") or {},
    }
    view.fields([("Editing", name), ("From", str(source)), ("Adapter", entry["adapter"])])
    if opts.base_url:
        setup.base_url = opts.base_url
    if opts.api_key_env_given:
        setup.api_key_env = opts.api_key_env
    if opts.model:
        setup.model = opts.model


# ---- 1. connection ----


def _connection(setup):
    from nooa.llm.connect import PROVIDERS

    from ._connect_registry import credential_names, entries

    opts = setup.opts
    preset = opts.provider_preset
    if setup.base_url is None and opts.base_url is None and not setup.yes:
        options = [(name, found.label) for name, found in PROVIDERS.items()]
        options += [
            ("custom", "Another server (OpenAI- or Anthropic-compatible)"),
            ("decision", "A decision model (System One or OpenAI decisions)"),
        ]
        choice = prompts.labelled_choice(
            "Where is the model?",
            tuple(options),
            default="nvidia" if setup.kind == "llm" else "decision",
        )
        if choice == "decision":
            setup.kind = "decision"
        elif choice != "custom":
            preset = PROVIDERS[choice]
            opts.provider = choice
            opts.provider_preset = preset
            opts.litellm = opts.litellm or choice == "hub"
    if setup.base_url is None:
        setup.base_url = opts.base_url
    if setup.base_url is None:
        label = "Decisions URL (full request URL)" if setup.kind == "decision" else "API base URL"
        setup.base_url = prompts.prompt(label, default=preset.base_url if preset else None).strip()
    if setup.kind == "llm":
        _check_address(setup.base_url)
    if setup.edit_source is None:
        setup.api_key_env = opts.api_key_env
    view.fields([("Address", setup.base_url)])
    if opts.prompt_key:
        setup.api_key = prompts.prompt("API key", hide_input=True, show_default=False) or None
        if not setup.api_key_env and not setup.yes:
            setup.api_key_env = _variable_name(setup, preset)
        return
    if opts.api_key_env_given or setup.yes or setup.edit_source is not None and setup.api_key_env:
        _check_variable(setup)
        return
    try:
        names = credential_names(entries(), setup.base_url)
    except ValueError:
        names = []
    default = (
        setup.api_key_env
        or (names[0] if names else None)
        or (preset.api_key_env if preset else "API_KEY")
    )
    source = prompts.key_source(default, [*names, *([preset.api_key_env] if preset else [])])
    if source == "-":
        setup.api_key_env = None
    elif source == "new":
        setup.api_key = prompts.prompt("API key", hide_input=True, show_default=False) or None
        setup.api_key_env = _variable_name(setup, preset)
    else:
        setup.api_key_env = source
        _check_variable(setup)


def _check_address(base_url):
    """Stop with the reason when ``base_url`` can't be an endpoint (such as remote plain HTTP)."""
    from nooa.llm.connect import normalize_endpoint

    try:
        normalize_endpoint(base_url)
    except ValueError as exc:
        raise Stop(f"{exc}: {base_url}") from None


def _variable_name(setup, preset):
    default = setup.api_key_env or (preset.api_key_env if preset else "MODEL_API_KEY")
    while True:
        name = prompts.prompt(
            "Environment variable the entry reads the key from",
            default=default,
            suggestions=prompts.environment_names([default]),
        ).strip()
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            return name
        view.note("Enter a variable name (letters, digits, _).", err=True)


def _check_variable(setup):
    name = setup.api_key_env
    if not name:
        view.fields([("Key", "none")])
        return
    if os.environ.get(name):
        view.fields([("Key", f"from {name}")])
        return
    if setup.yes:
        raise Stop(f"The key variable {name} is not set; set it, or pass --prompt-key.")
    view.note(f"{name} is not set in this shell. Paste the key for the checks; it is not printed.")
    setup.api_key = prompts.prompt("API key", hide_input=True, show_default=False) or None
    if setup.api_key is None:
        raise Stop(f"The key variable {name} is not set.")


def _listing_key(setup):
    if setup.api_key is not None:
        return setup.api_key
    return os.environ.get(setup.api_key_env) if setup.api_key_env else None


# ---- 2. model ----


def _model(setup):
    from nooa.llm.connect import DiscoveryError

    opts = setup.opts
    model = setup.model or opts.model
    listing = None
    metadata = not opts.no_metadata and setup.kind == "llm"
    if metadata:
        try:
            listing = flow.discover(
                setup.base_url,
                adapter=setup.adapter,
                provider=opts.provider,
                api_key=_listing_key(setup),
                models_url=opts.models_url,
                listing_key_env=opts.discovery_api_key_env,
            )
            view.fields([("Listing", f"{len(listing.models):,} models")])
            if listing.base_url != setup.base_url:
                view.note(f"The listing answered under {listing.base_url}; using that address.")
                setup.base_url = listing.base_url
        except DiscoveryError as exc:
            view.warning(f"Could not read the model listing: {exc}")
            if exc.status_code in (401, 403):
                view.note("The key was refused for the listing; the checks will tell for sure.")
    ids = [item["id"] for item in listing.models] if listing else []
    if not model:
        if setup.yes:
            raise click.UsageError("--yes needs MODEL")
        model = (
            prompts.prompt("Model", choices=ids, searchable=True, open_menu=bool(ids)).strip()
            if ids
            else prompts.prompt("Model (exact id the endpoint expects)").strip()
        )
    elif ids and model not in ids:
        view.warning(f"{model} is not in the endpoint's listing; check the spelling.")
    setup.model = model
    view.fields([("Model", model)])
    facts = None
    if metadata:
        found = flow.fetch_facts(
            setup.base_url,
            model,
            adapter=setup.adapter,
            provider=opts.provider,
            api_key=_listing_key(setup),
            models_url=opts.models_url,
            listing_key_env=opts.discovery_api_key_env,
            litellm=opts.litellm,
            catalogue=not opts.no_catalogue,
            catalogue_model=opts.catalogue_model,
            listing=listing,
        )
        facts = found.facts
        setup.notices = found.notices
        for notice in found.notices:
            view.note(setup.scrub(notice))
    context = opts.context_window
    if (
        context is None
        and setup.kind == "llm"
        and not setup.yes
        and not (facts and facts.context_window)
    ):
        view.note("The metadata gives no context window. Enter it if you know it.")
        context = prompts.context_window()
    setup.facts = (
        flow.with_overrides(
            facts,
            context_window=context,
            max_output_tokens=opts.max_output_tokens,
            levels=opts.levels,
            media=opts.media,
        )
        if setup.kind == "llm"
        else facts
    )
    rows = view.facts_rows(setup.facts)
    if rows:
        view.section("Model details")
        view.fields(rows)


def _where(setup):
    return flow.endpoint(
        setup.model,
        base_url=setup.base_url,
        api_key_env=setup.api_key_env,
        provider=setup.opts.provider,
        facts=setup.facts,
    )


# ---- 3. adapter ----


def _adapter(setup):
    from nooa.llm import connect

    if setup.adapter:
        view.fields([("Adapter", f"{view.adapter_label(setup.adapter)} ({setup.adapter})")])
        return
    if setup.opts.probe == "none":
        setup.adapter = _manual_adapter(setup, "Checks are off: choose the adapter.")
        return
    from nooa.llm.registry import connect_adapters

    tried = connect.adapter_order(_where(setup), kind=setup.kind)
    view.line(
        "Connect now finds which API this endpoint speaks: one short call per adapter ("
        + ", ".join(tried)
        + ")."
    )
    fallback = connect_adapters(setup.kind, "fallback")
    if fallback:
        view.note(
            f"The fallback adapters ({', '.join(fallback)}) are tried only if none of these works."
        )
    if not setup.yes and not prompts.confirm("Send these calls?", default=True):
        setup.adapter = _manual_adapter(setup, "No calls sent: choose the adapter yourself.")
        return
    shown = set()

    search = flow.find(
        _where(setup),
        kind=setup.kind,
        answers={},
        budget_tokens=setup.opts.budget_tokens,
        api_key=setup.api_key,
    )
    for detection in search.detections:
        if detection.fallback and "fallback" not in shown:
            shown.add("fallback")
            view.line(
                "None of the native adapters worked; trying the fallback adapters.", fg="yellow"
            )
        view.result_line(detection.result, label=view.adapter_label(detection.adapter))
    setup.spent += sum(d.result.tokens for d in search.detections)
    if search.stopped:
        raise Stop(f"Stopped: {search.stopped}.")
    found = search.adapters
    if not found:
        if setup.yes:
            raise Stop(
                "No adapter worked for this endpoint; check the address and model, or pass --adapter."
            )
        setup.adapter = _manual_adapter(
            setup, "No adapter worked. Choose one to set up anyway, or cancel."
        )
        return
    if search.fallback:
        view.note("Only a fallback adapter worked: the entry uses it.")
    if len(found) == 1 or setup.yes:
        setup.adapter = found[0]
    else:
        setup.adapter = prompts.labelled_choice(
            "Which adapter should the entry use?",
            tuple((name, view.adapter_label(name)) for name in found),
            default=found[0],
        )
    view.fields([("Adapter", f"{view.adapter_label(setup.adapter)} ({setup.adapter})")])


def _manual_adapter(setup, message):
    if setup.yes:
        raise Stop("Pass --adapter with --probe none or when no adapter works.")
    view.note(message)
    names = flow.adapters(setup.kind)
    return prompts.labelled_choice(
        "Adapter",
        tuple((name, f"{view.adapter_label(name)} ({name})") for name in names),
        default=names[0],
    )


# ---- 4. settings and checks ----


def _parse_answer(text):
    import yaml

    from nooa.llm.loader import parse_config_text

    text = text.strip()
    if not text or text == "-":
        return None
    try:
        return parse_config_text(text)
    except yaml.YAMLError:
        return text


def _settings(setup):
    from nooa.llm.registry import load_connect_plugin

    plugin = load_connect_plugin(setup.adapter)
    where = _where(setup)
    for question in plugin.questions(where):
        if question.key in setup.answers or setup.yes:
            continue
        current = setup.answers.get(question.key, question.default)
        if question.choices:
            values = list(question.choices)
            answer = prompts.labelled_choice(
                question.prompt,
                tuple(
                    (str(value).lower() if isinstance(value, bool) else str(value), str(value))
                    for value in values
                ),
                default=str(current).lower() if isinstance(current, bool) else str(current),
            )
            setup.answers[question.key] = _parse_answer(answer)
        else:
            answer = prompts.prompt(
                question.prompt,
                default="" if current is None else str(current),
                show_default=current is not None,
            )
            value = _parse_answer(answer)
            if value is not None:
                setup.answers[question.key] = value
    setup.plan = flow.make_plan(setup.adapter, where, setup.answers)


def _budget(setup, estimate):
    budget = setup.opts.budget_tokens
    if budget is not None:
        budget = max(0, budget - setup.spent)
    if setup.yes:
        return budget
    while True:
        answer = prompts.prompt(
            "Token budget for the checks (Enter: unlimited)",
            default="" if budget is None else str(budget),
            show_default=budget is not None,
        ).strip()
        if not answer or answer == "unlimited":
            return None
        if answer.isascii() and answer.isdecimal() and int(answer) > 0:
            if int(answer) < estimate:
                view.note("Checks beyond the budget are skipped and leave their feature out.")
            return int(answer)
        view.note("Enter a positive whole number, or press Enter for unlimited.", err=True)


def _checks(setup):
    from nooa.llm.connect import save_checks

    opts = setup.opts
    plan = setup.plan
    checks = flow.selected_checks(plan, opts.probe)
    if not checks:
        view.note("No checks: the entry claims only what the metadata says.")
        return
    estimate = sum(check.token_estimate for check in checks)
    view.fields(
        [
            ("Checks", ", ".join(view.check_label(check.name) for check in checks)),
            ("Estimate", f"about {estimate:,} tokens"),
        ]
    )
    budget = _budget(setup, estimate)
    if not setup.yes and not prompts.confirm(
        f"Run {len(checks)} checks now (budget {view.format_budget(budget)})?", default=True
    ):
        raise Stop("No checks were run.")
    progress = view.CheckProgress()
    setup.results = flow.run(
        plan,
        setup.alias or "connect-check",
        checks,
        budget_tokens=budget,
        api_key=setup.api_key,
        on_result=progress.update,
    )
    progress.finish()
    if opts.save_checks:
        try:
            written = save_checks(opts.save_checks, setup.results)
        except OSError as exc:  # e.g. an existing file that is not a check record
            raise Stop(str(exc)) from None
        view.note(f"Check record written to {written}.")
    if any(result.stopped for result in setup.results):
        raise Stop("The endpoint refused the key. Check the key and run again.")
    first = setup.results[0] if setup.results else None
    if first is None or first.status != "passed":
        view.warning("The basic check did not pass, so the entry would claim no features.")
        if setup.yes or not prompts.confirm("Save the entry anyway?", default=False):
            raise Stop("The basic check did not pass.")


# ---- 5. save ----


def _default_alias(model):
    name = model.rsplit("/", 1)[-1]
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "model"


def _target(setup):
    from ._connect_registry import project_config_path, user_config_path

    opts = setup.opts
    if opts.output_given or opts.working_dir:
        return Path(opts.output)
    if setup.edit_source is not None:
        return Path(setup.edit_source)
    if setup.yes:
        return Path(opts.output)
    project, user = project_config_path(), user_config_path()
    choice = prompts.labelled_choice(
        "Save to",
        (("project", f"This project: {project}"), ("user", f"All your projects: {user}")),
        default="project",
    )
    return project if choice == "project" else user


def _save(setup):
    from nooa.llm.connect import alias_target

    from ._connect_registry import shadowing

    entry = flow.build_entry(setup.plan, setup.results)
    if setup.saved_evidence:  # an edit: what no check decided again stays as saved
        entry = flow.keep_saved(entry, setup.saved_evidence, setup.plan, setup.results)
    prefs = flow.preferences(entry, flow.passed_checks(setup.results))
    alias = setup.alias
    if alias is None:
        alias = prompts.prompt("Alias to save as", default=_default_alias(setup.model)).strip()
    text = flow.check_entry(alias, entry, prefs)  # the entry and each preference load
    view.section("Entry")
    view.fields(view.entry_rows(entry))
    if setup.results and not setup.yes:
        left_out = [r for r in setup.results if r.status != "passed"]
        if left_out:
            view.note(
                "Left out (not passed): " + ", ".join(view.check_label(r.name) for r in left_out)
            )
    view.section("Preview")
    view.yaml_block(setup.scrub(text))
    view.note("Commented lines are optional preferences; uncomment one to use it.")
    path = _target(setup)
    # One read: the write is refused if the file changed after this, also
    # while the replace question below is open.
    models = flow.read_models(path)
    # An edit saved back over its own entry needs no replace question (the
    # entry it started from is compared below); any other alias found in
    # the destination does, an edit saved to another file included.
    own = setup.edit_source is not None and (
        Path(path).resolve() == Path(setup.edit_source).resolve()
    )
    if not own and not setup.yes:
        existing = set(models)
        while alias in existing and not prompts.confirm(
            f"{alias} already exists in {path}. Replace it?", default=False
        ):
            alias = prompts.prompt("Alias to save as", existing=existing).strip()
    expected = alias_target(models, alias)
    if own:
        if expected != setup.edit_entry:  # changed by someone else during the edit
            raise Stop(f"{alias} in {path} changed during the edit; run the edit again.")
        expected = setup.edit_entry
    shadow = shadowing(alias, path)
    if shadow and shadow[1]:
        view.warning(
            f"{shadow[0]} removes {alias} and is read later, so this save will not take effect."
        )
    elif shadow:
        view.warning(
            f"{shadow[0]} also defines {alias} and is read later, so it wins over this save."
        )
    if not setup.yes and not prompts.confirm(f"Write model entry to {path}?", default=True):
        raise click.Abort()
    save_key = False
    if setup.api_key and setup.api_key_env and setup.api_key != os.environ.get(setup.api_key_env):
        from nooa import paths

        secrets_path = paths.get_user_dir("secrets.yaml")
        view.line(
            f"This setup used a typed key. It can be saved in {secrets_path} as plain text "
            "(not encrypted), readable only by your account."
        )
        save_key = not setup.yes and prompts.confirm(
            f"Save this key in secrets.yaml as {setup.api_key_env} for future NOOA runs?",
            default=True,
        )
    if save_key:
        _save_with_key(setup, path, alias, entry, prefs, expected)
    else:
        flow.save(path, alias, entry, prefs, expected=expected)
    view.section("Saved")
    view.fields([("Alias", alias), ("File", str(path))])
    if (
        setup.api_key
        and setup.api_key_env
        and not save_key
        and setup.api_key != os.environ.get(setup.api_key_env)
    ):
        view.note(f"The key was not saved. Set {setup.api_key_env} before using this alias.")
    loader = "load_decision_model" if setup.kind == "decision" else "load_llm"
    view.note(f'Use it in Python: {loader}("{alias}")')


def _save_with_key(setup, path, alias, entry, prefs, expected):
    from nooa import paths
    from nooa.llm.connect import registry_write_lock
    from nooa.secrets import new_secret_env

    variable = setup.api_key_env

    def readers(models):
        """The entries of ``models`` that read the new key's variable."""
        return {
            name: value
            for name, value in models.items()
            if isinstance(value, dict) and value.get("api_key_env") == variable
        }

    try:
        before = readers(flow.read_models(path))
    except flow.FlowError:
        before = {}

    def model_may_be_saved():
        # Keep the new key if an entry in the file that is new or changed
        # since before the save reads the variable (this save's entry, or one
        # another writer added meanwhile); entries that read it unchanged
        # before don't keep it. An unreadable file counts as saved.
        try:
            now = readers(flow.read_models(path))
        except flow.FlowError:
            return True
        return any(name not in before or before[name] != value for name, value in now.items())

    secrets_path = paths.get_user_dir("secrets.yaml")
    try:
        with new_secret_env(
            secrets_path,
            variable,
            setup.api_key,
            model_may_be_saved=model_may_be_saved,
            rollback_guard=lambda: registry_write_lock(path),
        ):
            flow.save(path, alias, entry, prefs, expected=expected)
    except ValueError as exc:  # the secrets helper reports both files' state
        raise Stop(f"The entry was not saved: {exc}") from None
    view.line(f"Saved the key as {variable} in {secrets_path}.")
