# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``nooa connect`` command: set up, test and save a model entry from the terminal.

This module only declares the Click command and checks that its options fit
together. The work happens elsewhere: ``--stage`` runs one non-interactive step
that prints JSON (``_connect_stages``), and without ``--stage`` the guided
interactive setup runs (``_connect_wizard``). Both use the shared library
``nooa.unifiedllm.connect``, whose module docstring defines the terms used here
(model entry, API style, model listing, test call).
"""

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
            indent = row[: len(row) - len(row.lstrip())]
            if len(indent) > width // 2:
                indent = indent[: width // 2]
            parts = (
                view.textwrap.wrap(
                    row.strip(),
                    width=width,
                    initial_indent=indent,
                    subsequent_indent=indent,
                    break_on_hyphens=False,
                )
                if len(row) > width
                else [row]
            )
            for part in parts:
                if heading and "NO_COLOR" not in view.os.environ:
                    part = click.style(part, bold=True, fg="bright_cyan")
                rendered.append("  " + part)
        return "\n".join(rendered)


@click.command(cls=ConnectCommand)
@click.argument("model", required=False)
@click.option(
    "--edit-model",
    is_flag=False,
    flag_value="",
    default=None,
    help="Edit an existing alias; omit NAME to select from the registry.",
)
@click.option(
    "--stage", type=click.Choice(STAGES), help="Run one non-interactive stage; emit JSON and exit."
)
@click.option(
    "--input",
    "input_file",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON plan/result to save with --stage save.",
)
@click.option(
    "--provider",
    help="Connection preset: nvidia, hub (NVIDIA Inference Hub), openai, anthropic, google, openrouter, or custom.",
)
@click.option("--as", "alias", help="Local model alias to save (otherwise prompted).")
@click.option("--endpoint", help="API base URL, or full decision request URL (otherwise prompted).")
@click.option(
    "--systemone-endpoint",
    help="Full System One request URL to include in API discovery for a custom server.",
)
@click.option(
    "--share-interface-key",
    is_flag=True,
    help="Explicitly allow mixed interface checks to share the inference key across origins.",
)
@click.option(
    "--api-style",
    type=click.Choice(["chat", "responses", "anthropic", "systemone", "openai"]),
    help=(
        "Request interface used by this model route. systemone and openai are "
        "decision-model interfaces (System One, or OpenAI's /v1/decisions)."
    ),
)
@click.option(
    "--api-key-env",
    help="Name of the environment variable holding your key (otherwise prompted).",
)
@click.option(
    "--catalogue-model", help="Explicit OpenRouter metadata ID; stages require --catalogue-file."
)
@click.option(
    "--catalogue-file",
    type=click.Path(exists=True, dir_okay=False),
    help="Read a saved OpenRouter catalogue offline for plan/check stages; exact mapping only.",
)
@click.option(
    "--discovery-file",
    type=click.Path(exists=True, dir_okay=False),
    help="JSON output from --stage discover; reuse endpoint limits without another request.",
)
@click.option(
    "--models-url", help="Full shared catalogue GET URL; required for custom decision listing."
)
@click.option(
    "--listing-style",
    type=click.Choice(["chat", "responses", "anthropic"]),
    help="How the model list authenticates and pages results; choose separately from --api-style.",
)
@click.option(
    "--discovery-api-key-env",
    help="Catalogue key variable; - for no authentication. Required for a different origin.",
)
@click.option("--prompt-key", is_flag=True, help="Read a masked key; offer to save it at the end.")
@click.option(
    "--no-metadata",
    is_flag=True,
    help="Bypass all metadata GETs; supply the exact model and known interface. Testing remains optional.",
)
@click.option(
    "--server-metadata",
    type=click.Choice(["listing", "litellm"]),
    default="listing",
    help="Reuse model listing, or validate public LiteLLM OpenAPI then fetch one selected model group. Hub preset validates LiteLLM automatically.",
)
@click.option("--no-catalogue", is_flag=True, help="Do not fetch public model metadata.")
@click.option(
    "--reasoning-template",
    type=click.Choice(["effort", "adaptive", "budget", "toggle", "thinking"]),
    help="Reasoning settings to try on this server.",
)
@click.option("--levels", help="Comma-separated reasoning levels to check.")
@click.option(
    "--levels-file",
    type=click.Path(exists=True, dir_okay=False),
    help="YAML mapping from labels to complete request settings.",
)
@click.option(
    "--context-window",
    type=click.IntRange(min=1),
    help="Known context window size to save (tokens).",
)
@click.option(
    "--probe",
    type=click.Choice(["all", "minimal", "none"]),
    default="all",
    show_default=True,
    help="All checks, connection only, or no model calls.",
)
@click.option("--no-probe", is_flag=True, help="Save an untested entry without model calls.")
@click.option(
    "--no-cache",
    is_flag=True,
    help="Disable explicit chat cache options/markers for this profile; provider automatic caching is unchanged.",
)
@click.option(
    "--budget-tokens",
    type=click.IntRange(min=1),
    help="Token budget for tests (default: unlimited).",
)
@click.option(
    "--output-tokens",
    type=click.IntRange(1, 4096),
    # Same value as nooa.unifiedllm.connect.DISCOVERY_OUTPUT_TOKENS, written out so
    # the CLI need not import nooa.unifiedllm at load; a test keeps them equal.
    default=2048,
    show_default=True,
    help="Reply limit for chat API discovery, before choosing the saved reply limit. Decision calls have no reply limit.",
)
@click.option(
    "--reasoning-output-tokens",
    type=click.IntRange(1, 32768),
    default=4096,
    show_default=True,
    help="Deprecated compatibility option; reasoning checks use the saved reply limit.",
)
@click.option(
    "--reasoning-level",
    default=None,
    help=(
        "Effort/label probed when interfaces are also checked for reasoning. "
        "Defaults to the first --levels entry, or 'medium'."
    ),
)
@click.option(
    "--max-tokens",
    "--reply-tokens",
    "reply_tokens",
    type=click.IntRange(min=1),
    help="Chat reply limit to save and use for checks. Decision calls have no reply limit.",
)
@click.option(
    "--structured-output-mode",
    type=click.Choice(["none", "auto", "anthropic"]),
    default=None,
    help="Completion-only structured output profile. anthropic uses native output_config.format; none/auto retain the legacy carrier. Omission preserves a same-route saved declaration.",
)
@click.option(
    "--media-inputs",
    help="Enable implemented inputs without testing (comma-separated): native Messages/Responses image,pdf; Chat image,audio,video,pdf; The NOOA decision client currently supports image attachments only. Empty or - turns media off.",
)
@click.option(
    "--test-media-inputs",
    help="Test image,audio,video,pdf inputs with generated samples. Decision models can test images only.",
)
@click.option(
    "--decision-image-transport",
    type=click.Choice(["json", "typesafe_multipart"]),
    help="Choose how to send decision images: json or typesafe_multipart. System One image testing requires direct TypeSafe multipart and experimental opt-in.",
)
@click.option(
    "--typesafe-danger-zone-images/--no-typesafe-danger-zone-images",
    default=None,
    help="Approve experimental TypeSafe multipart image requests.",
)
@click.option(
    "--allow-unverified",
    is_flag=True,
    help="Stage save only: acknowledge a failed input report; writing does not verify it.",
)
@click.option("--show-config", is_flag=True, help="Show full YAML details before saving.")
@click.option(
    "--show-diagnostics",
    is_flag=True,
    help="Show the full troubleshooting handoff when wizard checks fail; stage JSON always includes it.",
)
@click.option(
    "--output",
    type=click.Path(dir_okay=False),
    help="Registry path; defaults to the user llm_config.yaml. Mutually exclusive with --working-dir.",
)
@click.option(
    "--working-dir",
    "-w",
    # No exists=True here: Click checks the raw argument before the command
    # runs, so a literal "~" would be reported as "does not exist" although it
    # names a real directory. The command expands the path itself and then
    # checks that it exists.
    type=click.Path(file_okay=False, dir_okay=True, path_type=str),
    help=(
        "Save to this project's registry (<working-dir>/.nooa/llm_config.yaml) "
        "instead of the user-global one — the project file NOOA reads when it runs "
        "in <working-dir>. Mutually exclusive with --output."
    ),
)
@click.option(
    "--yes",
    is_flag=True,
    help="Approve the checks and save without prompting; supply the connection options.",
)
def command(
    model,
    edit_model,
    stage,
    input_file,
    provider,
    alias,
    endpoint,
    systemone_endpoint,
    share_interface_key,
    api_style,
    api_key_env,
    prompt_key,
    catalogue_model,
    catalogue_file,
    discovery_file,
    models_url,
    listing_style,
    discovery_api_key_env,
    no_catalogue,
    no_metadata,
    server_metadata,
    reasoning_template,
    levels,
    levels_file,
    context_window,
    probe,
    no_probe,
    no_cache,
    budget_tokens,
    output_tokens,
    reasoning_output_tokens,
    reasoning_level,
    reply_tokens,
    structured_output_mode,
    media_inputs,
    test_media_inputs,
    decision_image_transport,
    typesafe_danger_zone_images,
    allow_unverified,
    show_config,
    show_diagnostics,
    output,
    working_dir,
    yes,
):
    """Walk through model setup, check the connection, and save an alias.

    Run `uv run nooa connect` with no arguments for guided setup. Flags prefill
    the answers; --yes requires MODEL, --as and either --provider or an
    explicit --endpoint and --api-style.
    MODEL is the exact endpoint model ID, without a LiteLLM routing prefix.
    """
    from ._connect_prompts import parse_media_inputs

    mode_set = structured_output_mode is not None
    if mode_set and stage in {"discover", "catalogue", "model-info", "interfaces", "decision"}:
        raise click.UsageError(
            "--structured-output-mode is a Completion profile control; use a plan/check/save stage"
        )
    if mode_set and api_style in {"responses", "systemone", "openai"}:
        raise click.UsageError("--structured-output-mode requires Completion (chat or anthropic)")
    mode = None if structured_output_mode == "none" else structured_output_mode

    if no_metadata and (catalogue_model or models_url or discovery_file or catalogue_file):
        raise click.UsageError("--no-metadata cannot be combined with metadata mappings/files/URLs")
    # --no-catalogue only skips automatic lookups; an explicit catalogue stage still runs.
    if no_catalogue and stage == "model-info":
        raise click.UsageError(
            "--no-catalogue disables automatic server metadata; omit it for model-info"
        )
    if no_metadata and stage in {"discover", "catalogue", "model-info"}:
        raise click.UsageError("--no-metadata disables metadata stages")
    # Older usage passed --no-catalogue with an exact MODEL to skip all metadata
    # requests; --no-metadata keeps that behaviour by also turning off the catalogue.
    no_catalogue = no_catalogue or no_metadata

    try:
        parse_media_inputs(media_inputs)
        selected_tests = parse_media_inputs(test_media_inputs)
    except ValueError as exc:
        raise click.UsageError(str(exc)) from None
    if test_media_inputs is not None:
        if not selected_tests:
            raise click.UsageError("--test-media-inputs requires at least one format")
        if media_inputs is not None:
            raise click.UsageError("Choose --test-media-inputs OR --media-inputs")
        if no_probe or probe != "all":
            raise click.UsageError("Media tests require --probe all without --no-probe")
        if stage and stage not in {"plan", "media", "all"}:
            raise click.UsageError("Media tests use --stage plan, media or all")
    if working_dir:
        if output:
            raise click.UsageError("--working-dir and --output are mutually exclusive.")
        if stage and stage != "save":
            raise click.UsageError(
                "--working-dir only applies to the full interactive run or --stage save; "
                "other stages emit JSON and never write a registry file."
            )
        from pathlib import Path

        from nooa import paths

        resolved_dir = Path(working_dir).expanduser().resolve()
        # Click runs its file_okay/dir_okay checks only when the raw, unexpanded
        # argument already exists, so a "~"-relative path skips them. Check the
        # expanded path here so a real file is reported as "not a directory"
        # instead of "does not exist".
        if not resolved_dir.exists():
            raise click.UsageError(f"--working-dir directory {str(resolved_dir)!r} does not exist.")
        if not resolved_dir.is_dir():
            raise click.UsageError(f"--working-dir path {str(resolved_dir)!r} is not a directory.")
        output = str(resolved_dir / paths.DIR_NAME / "llm_config.yaml")
    from nooa.tracing import quiet_trace_target

    # Test calls create model clients, which may turn on tracing automatically.
    # Silence the tracing setup so its "OTel tracing enabled" line does not
    # appear in the middle of the connect output.
    with quiet_trace_target():
        if stage:
            from ._connect_stages import run_stage

            code = run_stage(
                stage,
                server_metadata=server_metadata,
                no_metadata=no_metadata,
                model=model,
                alias=alias,
                endpoint=endpoint,
                systemone_endpoint=systemone_endpoint,
                share_interface_key=share_interface_key,
                api_style=api_style,
                api_key_env=api_key_env,
                budget_tokens=budget_tokens,
                output_tokens=output_tokens,
                reasoning_output_tokens=reasoning_output_tokens,
                reasoning_template=reasoning_template if stage == "interfaces" else None,
                reasoning_level=reasoning_level,
                reply_tokens=reply_tokens,
                cache_enabled=False if no_cache else None,
                structured_output_mode=mode,
                structured_output_mode_set=mode_set,
                media_inputs=media_inputs,
                test_media_inputs=test_media_inputs,
                decision_image_transport=decision_image_transport,
                typesafe_danger_zone_images=typesafe_danger_zone_images,
                levels_file=levels_file,
                context_window=context_window,
                input_file=input_file,
                output=output,
                yes=yes,
                allow_unverified=allow_unverified,
                prompt_key=prompt_key,
                catalogue_file=catalogue_file,
                catalogue_model=catalogue_model,
                discovery_file=discovery_file,
                models_url=models_url,
                listing_style=listing_style,
                discovery_api_key_env=discovery_api_key_env,
                invalid_options=[
                    name
                    for name, used in {
                        "--no-probe": no_probe,
                        "--probe": probe != "all",
                        "--provider": provider,
                        "--catalogue-model": catalogue_model and not catalogue_file,
                        "--reasoning-template": reasoning_template and stage != "interfaces",
                        "--reasoning-level": reasoning_level and stage != "interfaces",
                        "--levels": levels,
                        "--show-config": show_config,
                        "--edit-model": edit_model is not None,
                    }.items()
                    if used
                ],
                working_dir=bool(working_dir),
            )
            raise click.exceptions.Exit(code)
        if allow_unverified:
            raise click.UsageError("--allow-unverified requires --stage save")
        if input_file:
            raise click.UsageError("--input requires --stage save")
        if catalogue_file:
            raise click.UsageError("--catalogue-file requires a plan/check --stage")
        from ._connect_wizard import run_wizard

        run_wizard(
            model=model,
            edit_model=edit_model,
            provider=provider,
            alias=alias,
            endpoint=endpoint,
            systemone_endpoint=systemone_endpoint,
            share_interface_key=share_interface_key,
            api_style=api_style,
            api_key_env=api_key_env,
            prompt_key=prompt_key,
            catalogue_model=catalogue_model,
            discovery_file=discovery_file,
            models_url=models_url,
            listing_style=listing_style,
            discovery_api_key_env=discovery_api_key_env,
            no_catalogue=no_catalogue,
            no_metadata=no_metadata,
            server_metadata=server_metadata,
            reasoning_template=reasoning_template,
            reasoning_level=reasoning_level,
            levels=levels,
            levels_file=levels_file,
            context_window=context_window,
            probe=probe,
            no_probe=no_probe,
            budget_tokens=budget_tokens,
            output_tokens=output_tokens,
            reasoning_output_tokens=reasoning_output_tokens,
            reply_tokens=reply_tokens,
            cache_enabled=False if no_cache else None,
            structured_output_mode=mode,
            structured_output_mode_set=mode_set,
            media_inputs=media_inputs,
            test_media_inputs=test_media_inputs,
            decision_image_transport=decision_image_transport,
            typesafe_danger_zone_images=typesafe_danger_zone_images,
            show_config=show_config,
            show_diagnostics=show_diagnostics,
            output=output,
            working_dir=working_dir,
            yes=yes,
        )
