# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``nooa connect`` command: set up, check and save a model entry from the terminal.

This module only declares the Click command and checks that its options fit
together; it imports nothing of ``nooa`` until the command runs. ``--stage``
runs one step without prompts and prints JSON (``_connect_stages``); without
``--stage`` the guided setup runs (``_connect_wizard``). Both work through
``nooa.llm.connect``: each adapter has a Connect plugin that says what to ask
and which checks to send, and the checks go through the same adapter the
runtime uses.
"""

import dataclasses

import click

from ._connect_stages import STAGES


class ConnectCommand(click.Command):
    """Click command whose ``--help`` output uses the same look as the connect screens.

    Parsing and behaviour are those of ``click.Command``; only the help text is
    laid out for the terminal width, indented, and has its headings coloured.
    """

    def get_help(self, ctx):
        """Return Click's help text re-wrapped and styled for the connect screens.

        Lines that start a section (``Usage:`` or a line ending in ``:``) are
        bold cyan unless ``NO_COLOR`` is set in the environment.
        """
        from . import _connect_view as view

        # Let Click lay out the help at the width left after our two-space
        # margin, so option rows and their wrapped descriptions keep Click's
        # column alignment. Re-wrapping each line here would drop it.
        width = max(8, view.shutil.get_terminal_size((80, 24)).columns - 2)
        formatter = click.HelpFormatter(width=width)
        self.format_help(ctx, formatter)
        rendered = []
        for row in formatter.getvalue().rstrip("\n").splitlines():
            if not row:
                rendered.append("")
                continue
            heading = not row.startswith(" ") and (row.startswith("Usage:") or row.endswith(":"))
            # Click never breaks a long word such as the --stage choice list,
            # and keeps its columns even on very narrow terminals. Only such
            # rows are wrapped again, keeping their own indent where it fits.
            parts = [row]
            if len(row) > width:
                text = row.lstrip()
                indent = row[: min(len(row) - len(text), width // 2)]
                parts = view.textwrap.wrap(
                    text,
                    width=width,
                    initial_indent=indent,
                    subsequent_indent=indent,
                    break_on_hyphens=False,
                )
            for part in parts:
                if heading and "NO_COLOR" not in view.os.environ:
                    part = click.style(part, bold=True, fg="bright_cyan")
                rendered.append("  " + part)
        return "\n".join(rendered)


@dataclasses.dataclass
class Options:
    """The command's options after checking, as the stages and the guided setup read them.

    ``base_url`` is ``--endpoint`` or the provider preset's address,
    ``api_key_env`` the key variable (``None``: no key), ``answers`` the
    ``--set`` values, ``media`` and ``levels`` the parsed lists, and
    ``output`` the model config file to save to.
    """

    model: str | None = None
    alias: str | None = None
    edit_model: str | None = None
    provider: str | None = None
    provider_preset: object = None
    base_url: str | None = None
    api_key_env: str | None = None
    api_key_env_given: bool = False
    api_key: str | None = None
    prompt_key: bool = False
    adapter: str | None = None
    kind: str = "llm"
    answers: dict = dataclasses.field(default_factory=dict)
    models_url: str | None = None
    no_metadata: bool = False
    litellm: bool = False
    no_catalogue: bool = False
    catalogue_model: str | None = None
    levels: list | None = None
    media: list | None = None
    context_window: int | None = None
    max_output_tokens: int | None = None
    probe: str = "all"
    budget_tokens: int | None = None
    save_checks: str | None = None
    input_file: str | None = None
    output: object = None
    working_dir: str | None = None
    output_given: bool = False
    yes: bool = False
    allow_unverified: bool = False
    discovery_api_key_env: str | None = None


@click.command(cls=ConnectCommand)
@click.argument("model", required=False)
@click.option(
    "--edit-model",
    is_flag=False,
    flag_value="",
    default=None,
    help="Edit a saved alias; omit NAME to choose one.",
)
@click.option(
    "--stage", type=click.Choice(STAGES), help="Run one step without prompts; print JSON and exit."
)
@click.option(
    "--input",
    "input_file",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON report of --stage check (or plan) to write with --stage save.",
)
@click.option(
    "--provider",
    help="Connection preset: nvidia, hub (NVIDIA Inference Hub), openai, anthropic, google, openrouter, or custom.",
)
@click.option("--as", "alias", help="Alias to save the model as (otherwise prompted).")
@click.option(
    "--endpoint",
    help="API base URL; for systemone-decisions the full decisions URL (otherwise prompted).",
)
@click.option(
    "--adapter",
    help="The adapter to use, such as openai-chat, openai-responses, anthropic-messages, litellm-chat or systemone-decisions; otherwise Connect finds the adapters the endpoint speaks.",
)
@click.option(
    "--kind",
    type=click.Choice(["llm", "decision"]),
    default=None,
    help="What to set up: an LLM (default) or a decision model. Implied by --adapter.",
)
@click.option(
    "--set",
    "settings",
    multiple=True,
    metavar="KEY=VALUE",
    help="An adapter setting, such as --set max_output_tokens=8192 (value read as YAML); repeatable.",
)
@click.option(
    "--api-key-env",
    help="Name of the environment variable holding your key; empty for no key (otherwise prompted).",
)
@click.option("--prompt-key", is_flag=True, help="Read a masked key; offer to save it at the end.")
@click.option("--models-url", help="Full URL of the model listing, if not <endpoint>/models.")
@click.option(
    "--discovery-api-key-env",
    help="Key variable for the model listing; - for no key. The endpoint's key goes only to a listing on the endpoint's own server.",
)
@click.option(
    "--no-metadata",
    is_flag=True,
    help="Read no model listing or catalogue; give the exact MODEL.",
)
@click.option(
    "--server-metadata",
    type=click.Choice(["listing", "litellm"]),
    default="listing",
    help="Read the model listing, or also a LiteLLM proxy's model details (the Hub preset does this).",
)
@click.option("--no-catalogue", is_flag=True, help="Do not read the public model catalogue.")
@click.option(
    "--catalogue-model", help="The OpenRouter catalogue record to read facts from, if not MODEL."
)
@click.option("--levels", help="Comma-separated reasoning levels to check.")
@click.option(
    "--test-media-inputs",
    help="Media kinds to check (image,pdf,audio,video; - for none); default: what the listing advertises.",
)
@click.option(
    "--context-window",
    type=click.IntRange(min=1),
    help="The model's context window (tokens), if the listing doesn't say.",
)
@click.option(
    "--max-output-tokens",
    type=click.IntRange(min=1),
    help="The longest reply the model can give (tokens), if the listing doesn't say.",
)
@click.option(
    "--probe",
    type=click.Choice(["all", "minimal", "none"]),
    default="all",
    show_default=True,
    help="All checks, the basic check only, or no model calls (saves an untested entry).",
)
@click.option(
    "--budget-tokens",
    type=click.IntRange(min=1),
    help="Token budget for the checks (default: unlimited).",
)
@click.option(
    "--save-checks",
    type=click.Path(dir_okay=False),
    help="Write the check record (names, results, usage; no keys or media) to this JSON file.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    help="Model config file to save to; default: the project's .nooa/model_config.yaml. Not with --working-dir.",
)
@click.option(
    "--working-dir",
    "-w",
    # No exists=True here: Click checks the raw argument before the command
    # runs, so a literal "~" would be reported as "does not exist" although it
    # names a real directory. The command expands the path itself and then
    # checks that it exists.
    type=click.Path(file_okay=False, dir_okay=True, path_type=str),
    help="Save to this project's <working-dir>/.nooa/model_config.yaml. Not with --output.",
)
@click.option(
    "--yes",
    is_flag=True,
    help="Run the checks and save without prompting (an existing alias is replaced).",
)
@click.option(
    "--allow-unverified",
    is_flag=True,
    help="Stage save only: save a report whose checks failed; writing does not check it.",
)
def command(
    model,
    edit_model,
    stage,
    input_file,
    provider,
    alias,
    endpoint,
    adapter,
    kind,
    settings,
    api_key_env,
    prompt_key,
    models_url,
    discovery_api_key_env,
    no_metadata,
    server_metadata,
    no_catalogue,
    catalogue_model,
    levels,
    test_media_inputs,
    context_window,
    max_output_tokens,
    probe,
    budget_tokens,
    save_checks,
    output,
    working_dir,
    yes,
    allow_unverified,
):
    """Set up a model: find the adapter its endpoint speaks, check what it supports, save an alias.

    Run `nooa connect` with no arguments for guided setup. Options prefill
    the answers; --yes needs MODEL, --as and --provider or --endpoint.
    MODEL is the exact model id the endpoint expects.
    """
    from pathlib import Path

    from . import _connect_flow as flow
    from ._connect_registry import project_config_path

    try:
        answers = flow.parse_sets(settings)
        media = flow.parse_kinds(test_media_inputs)
        parsed_levels = flow.parse_levels(levels)
        found_preset = flow.preset(provider)
        if adapter:
            adapter_kind = flow.adapter_kind(adapter)
            if kind is not None and kind != adapter_kind:
                raise flow.FlowError(
                    f"--adapter {adapter} sets up a {adapter_kind} model, not {kind}"
                )
            kind = adapter_kind
    except flow.FlowError as exc:
        raise click.UsageError(str(exc)) from None
    if no_metadata and (models_url or catalogue_model):
        raise click.UsageError(
            "--no-metadata cannot be combined with --models-url or --catalogue-model"
        )
    if no_metadata and stage in {"discover", "model-info"}:
        raise click.UsageError("--no-metadata turns off the metadata stages")
    if media is not None and probe != "all":
        raise click.UsageError("--test-media-inputs needs --probe all")
    if save_checks and stage not in (None, "check"):
        raise click.UsageError("--save-checks applies to the full run or --stage check")
    if input_file and stage != "save":
        raise click.UsageError("--input requires --stage save")
    if allow_unverified and stage != "save":
        raise click.UsageError("--allow-unverified requires --stage save")
    if discovery_api_key_env not in (None, "", "-") and not flow.is_variable_name(
        discovery_api_key_env
    ):
        raise click.UsageError("--discovery-api-key-env must be a variable name, or - for no key")
    if stage and edit_model is not None:
        raise click.UsageError("--edit-model is for the guided setup, not --stage")
    if working_dir:
        if output:
            raise click.UsageError("--working-dir and --output are mutually exclusive.")
        if stage and stage != "save":
            raise click.UsageError(
                "--working-dir only applies to the full run or --stage save; "
                "other stages print JSON and never write a file."
            )
        resolved_dir = Path(working_dir).expanduser().resolve()
        # Click runs its file_okay/dir_okay checks only when the raw, unexpanded
        # argument already exists, so a "~"-relative path skips them. Check the
        # expanded path here so a real file is reported as "not a directory".
        if not resolved_dir.exists():
            raise click.UsageError(f"--working-dir directory {str(resolved_dir)!r} does not exist.")
        if not resolved_dir.is_dir():
            raise click.UsageError(f"--working-dir path {str(resolved_dir)!r} is not a directory.")
        target = project_config_path(resolved_dir)
    else:
        target = Path(output).expanduser() if output else project_config_path()
    if save_checks:
        from ._connect_registry import config_chain, save_targets

        record = Path(save_checks).expanduser().resolve()
        guarded = [path.resolve() for path in (target, *save_targets(), *config_chain())]
        if any(
            record == path or (record.exists() and path.exists() and record.samefile(path))
            for path in guarded
        ):  # the same name, or another name of the same file (a hard link)
            raise click.UsageError(
                f"--save-checks must not be a model config file ({save_checks}); "
                "the check record would replace it"
            )
        save_checks = str(record)  # written where it was checked ("~" expanded)
    opts = Options(
        model=model,
        alias=alias,
        edit_model=edit_model,
        provider=provider,
        provider_preset=found_preset,
        base_url=endpoint or (found_preset.base_url if found_preset else None),
        api_key_env=(api_key_env or None)
        if api_key_env is not None
        else (found_preset.api_key_env if found_preset else None),
        api_key_env_given=api_key_env is not None,
        prompt_key=prompt_key,
        adapter=adapter,
        kind=kind or "llm",
        answers=answers,
        models_url=models_url,
        no_metadata=no_metadata,
        litellm=server_metadata == "litellm" or provider == "hub",
        no_catalogue=no_catalogue or no_metadata,
        catalogue_model=catalogue_model,
        levels=parsed_levels,
        media=media,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        probe=probe,
        budget_tokens=budget_tokens,
        save_checks=save_checks,
        input_file=input_file,
        output=target,
        working_dir=working_dir,
        output_given=bool(output),
        yes=yes,
        allow_unverified=allow_unverified,
        discovery_api_key_env=discovery_api_key_env,
    )
    from nooa.tracing import quiet_trace_target

    # Check calls build model clients, which may turn on tracing automatically.
    # Silence the tracing setup so its "OTel tracing enabled" line does not
    # appear in the middle of the connect output.
    with quiet_trace_target():
        if stage:
            from ._connect_stages import run_stage

            if prompt_key:
                if not opts.api_key_env:
                    raise click.UsageError(
                        "--prompt-key with --stage needs --api-key-env NAME: the variable the "
                        "entry reads the key from (or a --provider preset that names one)"
                    )
                opts.api_key = click.prompt("API key", hide_input=True, err=True) or None
            raise click.exceptions.Exit(run_stage(stage, opts))
        from ._connect_wizard import run_wizard

        run_wizard(opts)
