# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Terminal prompts for the connect wizard.

The library ``nooa.llm.connect`` never reads the terminal; all questions
to the user live here. In an interactive terminal the prompts use
prompt_toolkit (menus and completion). When standard input is not a
terminal (a pipe or script), they fall back to Click's plain line input and
accept the same typed answers as before, so scripted runs keep working.

Completion offers only names (such as environment variable names), never
environment variable values. Prompts keep no history between questions, and
prompts for secrets have neither history nor completion.
"""

import os
import sys

import click

from . import _connect_view as view


def environment_names(defaults=()):
    """Return sorted environment variable names to offer, plus ``defaults`` even if unset."""
    return sorted(set(os.environ).union(defaults))


def prompt(
    text,
    *,
    default=None,
    choices=(),
    suggestions=(),
    hide_input=False,
    show_default=True,
    labels=None,
    open_menu=False,
    existing=(),
    searchable=False,
):
    """Ask one question and return the answer as a string.

    In a terminal, a fixed list of ``choices`` is shown as a menu (unless
    ``searchable`` or ``hide_input`` is set); other questions use an editable
    text field with completion from ``choices`` or ``suggestions``. Enter
    accepts ``default``; Right Arrow copies the default into the field for
    editing; F1 shows help. ``existing`` lists names that are already taken,
    for which a warning is shown. ``hide_input`` masks the answer (for keys).

    Without a terminal, Click's line input is used with the same defaults,
    accepted answers and validation as before. Ctrl-C or end of input raises
    ``click.Abort``.
    """
    choices = tuple(choices)
    if choices and not searchable and not hide_input and sys.stdin.isatty():
        return labelled_choice(
            text,
            tuple((value, (labels or {}).get(value, choice_label(value))) for value in choices),
            default=default,
        )
    if not sys.stdin.isatty():
        if labels:
            for value, label in labels.items():
                view.fields([(value, label)])
        while True:
            label = text
            if show_default and default is not None and not hide_input:
                label += f" [{default}]"
            value = click.prompt(
                view.prompt_text(label), default=default, hide_input=hide_input, show_default=False
            )
            if not choices or value in choices:
                return value
            # Checked here instead of with click.Choice, which would print every
            # model ID in its prompt and error message.
            view.note(
                "Choose an available value; check the spelling of the model or provider name.",
                err=True,
            )

    from prompt_toolkit import prompt as terminal_prompt
    from prompt_toolkit.application import get_app
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.history import DummyHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.output import ColorDepth
    from prompt_toolkit.styles import Style
    from prompt_toolkit.validation import Validator

    class FragmentCompleter(Completer):
        """Offer every value that contains all typed fragments, in any order."""

        def get_completions(self, document, complete_event):
            text = document.text_before_cursor
            for word in words:
                if fragment_match(text, word):
                    display = (labels or {}).get(word, word)
                    yield Completion(word, start_position=-len(text), display=display)

    words = list(dict.fromkeys(choices or suggestions))
    completer = FragmentCompleter() if words and not hide_input else None
    default_text = "" if default is None else str(default)

    def effective(value):
        return value or default_text

    validator = Validator.from_callable(
        lambda value: (
            effective(value) in choices if choices else bool(effective(value)) or default == ""
        ),
        error_message="Choose a matching value." if choices else "Enter a value.",
        move_cursor_to_end=False,
    )
    help_open = False
    bindings = KeyBindings()

    @bindings.add(
        "right",
        filter=Condition(
            lambda: bool(default_text) and not hide_input and not get_app().current_buffer.text
        ),
    )
    def edit_default(event):
        event.current_buffer.insert_text(default_text)

    existing = frozenset(existing)

    def collision_hint():
        if effective(get_app().current_buffer.text) in existing:
            return FormattedText([("class:warning", "Name already exists · confirmation required")])
        return ""

    @bindings.add("f1")
    def help_toggle(event):
        nonlocal help_open
        help_open = not help_open
        event.app.invalidate()

    def toolbar():
        if help_open:
            return FormattedText(
                [
                    (
                        "class:help",
                        " Skip checks: restart with --probe none\n"
                        " Manual setup: docs/model-configuration.md\n"
                        " Agent workflow: nooa-connect\n"
                        " Enter uses the suggested default. Typing replaces it. Right Arrow edits it.\n"
                        " Arrow keys / Home / End edit. Ctrl-U clears. F1 closes help.",
                    )
                ]
            )
        return FormattedText(
            [
                (
                    "class:hint",
                    " Enter Continue   ←→ Edit   Ctrl-C Cancel   F1 Help"
                    if hide_input
                    else " ↑↓ Choose   Tab Complete   Enter Continue   Ctrl-C Cancel   F1 Help",
                )
            ]
        )

    def start_menu():
        get_app().current_buffer.start_completion(select_first=False)

    try:
        value = terminal_prompt(
            FormattedText([("class:prompt", text + ": ")]),
            default="",
            placeholder=FormattedText(
                [("class:hint", default_text + "  (Enter to use · → to edit)")]
            )
            if default_text and show_default and not hide_input
            else None,
            rprompt=collision_hint,
            completer=completer,
            complete_while_typing=True,
            reserve_space_for_menu=8,
            history=DummyHistory(),
            is_password=hide_input,
            validator=validator,
            validate_while_typing=False,
            show_frame=True,
            bottom_toolbar=toolbar,
            key_bindings=bindings,
            style=Style.from_dict(
                {
                    "prompt": "ansicyan bold",
                    "frame.border": "ansibrightblack",
                    # Terminal default colors, so the menu reads on light
                    # and dark backgrounds; the current entry is reversed.
                    "completion-menu": "bg:default",
                    "completion-menu.completion": "bg:default fg:default",
                    "completion-menu.completion.current": "fg:default bg:default reverse bold",
                    "completion-menu.meta.completion": "bg:default fg:default",
                    "completion-menu.meta.completion.current": "fg:default bg:default reverse",
                    "scrollbar.background": "bg:default",
                    "scrollbar.button": "fg:default bg:default reverse",
                    "bottom-toolbar": "noreverse",
                    "hint": "ansibrightblack",
                    "help": "ansicyan",
                    "warning": "ansiyellow",
                }
            )
            if "NO_COLOR" not in os.environ
            else Style.from_dict({}),
            color_depth=ColorDepth.DEPTH_1_BIT if "NO_COLOR" in os.environ else None,
            **({"pre_run": start_menu} if open_menu and not hide_input else {}),
        )
        return effective(value)
    except (EOFError, KeyboardInterrupt):
        raise click.Abort() from None


def fragment_match(text, value):
    """Whether ``value`` contains every space-separated fragment of ``text``.

    Case-insensitive and in any order, so ``nemo sup 3.5`` matches
    ``nemotron-3.5-super``. Empty text matches everything.
    """
    value = value.lower()
    return all(fragment in value for fragment in text.lower().split())


def confirm(text, *, default):
    """Ask a yes/no question and return the answer as a bool.

    Empty input returns ``default``. Completion only fills in text; the user
    must still press Enter, so an answer is never submitted automatically.
    """
    if not sys.stdin.isatty():
        return click.confirm(
            # Leave room for Click's echoed answer, including the full "yes".
            view.prompt_text(text + (" [Y/n]" if default else " [y/N]"), answer_width=3),
            default=default,
            show_default=False,
        )
    value = prompt(
        text + (" [Y/n]" if default else " [y/N]"),
        default="",
        choices=("yes", "no", "y", "n", ""),
        searchable=True,
    )
    return default if not value else value in {"yes", "y"}


def context_window(current=None):
    """Ask for the model's context window in tokens; Enter keeps ``current``, ``-`` leaves it unknown.

    Returns a whole number of at least 2, or ``None`` for unknown.
    """
    while True:
        value = prompt(
            "Context window (tokens; - if unknown)",
            default=str(current) if current else "-",
        ).strip()
        if value == "-":
            return None
        if value.isascii() and value.isdecimal() and int(value) > 1:
            return int(value)
        view.note("Enter a whole number of at least 2, or - for unknown.", err=True)


def choice_label(value):
    """The menu label of a choice value; adapter names get their display name, others as is."""
    from ._connect_view import adapter_label

    return {
        "-": "Unknown / not configured",
        "": "Continue without catalogue settings",
    }.get(value, adapter_label(value) if isinstance(value, str) else str(value))


def key_source(default, names):
    """Ask where the API key comes from and return the answer.

    Returns an environment variable name, ``"new"`` (paste a key now) or
    ``"-"`` (no key). In a terminal, a menu offers the variables in ``names``
    and ``default`` that are set, plus the other options. Without a terminal
    the answer is typed in, as before.
    """
    if not sys.stdin.isatty():
        return prompt(
            "Key environment variable (new to enter a key; - for no authentication)",
            default=default,
            suggestions=environment_names([*names, "-", "new"]),
        )
    found = [name for name in dict.fromkeys([*names, default]) if os.environ.get(name)]
    options = [(name, f"Use the key in {name}") for name in found]
    options += [
        ("new", "Paste a key now"),
        ("other", "Use another environment variable"),
        ("-", "No key needed"),
    ]
    choice = labelled_choice("API key", tuple(options), default=found[0] if found else "new")
    if choice == "other":
        return prompt("Environment variable name", default=default, suggestions=environment_names())
    return choice


def labelled_choice(message, options, *, default):
    """Show a menu of ``(value, label)`` options and return the chosen value.

    In a terminal all options are visible at once and Enter picks
    ``default``; if ``default`` is None the user must choose one. Without a
    terminal the options are printed with numbers, and the answer may be the
    number or the value. Ctrl-C raises ``click.Abort``.
    """
    if not sys.stdin.isatty():
        view.section(message)
        answers = {}
        view.fields(
            [(f"{number} ({value})", label) for number, (value, label) in enumerate(options, 1)]
        )
        for number, (value, _label) in enumerate(options, 1):
            answers[str(number)] = answers[value] = value
        default_number = str(next(i for i, (value, _) in enumerate(options, 1) if value == default))
        hint = " or ".join(f"{i} ({value})" for i, (value, _) in enumerate(options, 1))
        while True:
            value = (
                click.prompt(
                    view.prompt_text(f"Choice [{default_number}]"),
                    default=default_number,
                    show_default=False,
                )
                .strip()
                .lower()
            )
            if value in answers:
                return answers[value]
            view.note(f"Enter {hint}.", err=True)

    from prompt_toolkit.formatted_text import FormattedText
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.output import ColorDepth
    from prompt_toolkit.shortcuts.choice_input import ChoiceInput
    from prompt_toolkit.styles import Style

    class ConnectChoiceInput(ChoiceInput):
        """prompt_toolkit choice menu that also honours ``NO_COLOR``."""

        def _create_application(self):
            app = super()._create_application()
            if "NO_COLOR" in os.environ:
                app._color_depth = ColorDepth.DEPTH_1_BIT
            return app

    def menu_toolbar(help_open):
        text = (
            "F1 Close help\nSkip checks: restart with --probe none\nManual setup: docs/model-configuration.md\nAgent workflow: nooa-connect\n↑↓ Choose · Enter Continue · Ctrl-C Cancel"
            if help_open
            else "↑↓ Choose · Enter Continue\nCtrl-C Cancel · F1 Help"
        )
        width = max(8, view.shutil.get_terminal_size((80, 24)).columns - 2)
        return "\n".join(
            part
            for line in text.splitlines()
            for part in view.textwrap.wrap(line, width=width, break_on_hyphens=False)
        )

    help_open = False
    bindings = KeyBindings()

    @bindings.add("f1")
    def toggle_help(event):
        nonlocal help_open
        help_open = not help_open
        chooser.bottom_toolbar = menu_toolbar(help_open)
        event.app.invalidate()

    try:
        chooser = ConnectChoiceInput(
            message=FormattedText([("class:prompt", message)]),
            options=((None, "Choose an option…"), *options) if default is None else options,
            default=default,
            show_frame=True,
            bottom_toolbar=menu_toolbar(False),
            key_bindings=bindings,
            style=Style.from_dict({})
            if "NO_COLOR" in os.environ
            else Style.from_dict(
                {
                    "prompt": "ansicyan bold",
                    "selected-option": "ansicyan bold",
                    "frame.border": "ansibrightblack",
                    "bottom-toolbar": "noreverse",
                }
            ),
        )
        while True:
            value = chooser.prompt()
            if value is not None:
                return value
    except (EOFError, KeyboardInterrupt):
        raise click.Abort() from None
