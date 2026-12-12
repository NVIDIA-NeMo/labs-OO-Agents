# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Where ``nooa connect`` reads and writes model entries, without loading any model.

The file name and the chain of files come from the loader
(``nooa.llm.loader.MODEL_CONFIG_FILE`` and ``model_config_files``), so
Connect reads the files ``load_llm`` reads: the user file
``~/.config/nooa/model_config.yaml``, the project file
``<project>/.nooa/model_config.yaml`` (the default save target) and the
files in ``NOOA_MODEL_CONFIG``. The guided setup uses this module to list
saved aliases for editing, to suggest the API key variable names already
used for the same server and to warn when the saved alias would be
overridden by a later file.
"""

from pathlib import Path


def user_config_path():
    """The user's model config file (it may not exist yet)."""
    from nooa.llm.loader import MODEL_CONFIG_FILE
    from nooa.paths import get_user_dir

    return Path(get_user_dir(MODEL_CONFIG_FILE))


def project_config_path(working_dir=None):
    """The project's model config file: ``<working_dir>/.nooa/<name>``, else the current project's."""
    from nooa import paths
    from nooa.llm.loader import MODEL_CONFIG_FILE

    if working_dir is not None:
        return Path(working_dir) / paths.DIR_NAME / MODEL_CONFIG_FILE
    return Path(paths.get_project_dir(MODEL_CONFIG_FILE))


def config_chain():
    """The model config files in the order the loader reads them; later wins.

    The user and the project file come first even when they don't exist
    yet (they are where Connect saves), then the loader's other files (those
    in ``NOOA_MODEL_CONFIG``).
    """
    from nooa.llm.loader import model_config_files

    places = [user_config_path(), project_config_path()]
    known = {place.resolve() for place in places}
    return places + [path for path in model_config_files() if path.resolve() not in known]


def entries(extra_path=None):
    """``{alias: (entry, file)}`` for every alias in the chain (plus ``extra_path``, read last).

    Each alias maps to the entry that wins (the last file that has it).
    Files that don't exist are skipped; a file that is not a models mapping
    raises ``ValueError``. No model is loaded.
    """
    from ._connect_flow import read_models

    files = config_chain()
    if extra_path is not None:
        extra = Path(extra_path)
        files = [path for path in files if path.resolve() != extra.resolve()] + [extra]
    resolved = {}
    for path in files:
        for alias, entry in read_models(path).items():
            if isinstance(alias, str) and isinstance(entry, dict):
                resolved[alias] = (entry, path)
            else:
                resolved.pop(alias, None)
    return resolved


def _address(entry):
    for key in ("base_url", "endpoint", "api_base"):
        if isinstance(entry.get(key), str):
            return entry[key]
    return None


def credential_names(registry, endpoint):
    """The API key variable names saved entries use for the same server; names only, no values.

    Addresses are compared normalised and without a trailing ``/v1``, so
    ``https://host`` and ``https://host/v1`` are the same server.
    """
    from nooa.llm.connect import normalize_endpoint

    def normalized(value):
        return normalize_endpoint(value).removesuffix("/v1")

    try:
        target = normalized(endpoint)
    except ValueError:
        return []
    names = []
    for entry, _ in registry.values():
        address, name = _address(entry), entry.get("api_key_env")
        if not isinstance(address, str) or not isinstance(name, str):
            continue
        try:
            same = normalized(address) == target
        except ValueError:
            continue
        if same and name not in names:
            names.append(name)
    return names


def shadowing_source(alias, path):
    """The file that would override ``alias`` saved to ``path``, or ``None``.

    Only the user and project files are read by default, the project file
    last; any other ``path`` is overridden by a definition in either.
    """
    found = entries().get(alias)
    if not found or found[1].resolve() == Path(path).resolve():
        return None
    order = {file.resolve(): index for index, file in enumerate(config_chain())}
    target = order.get(Path(path).resolve())
    source = order.get(found[1].resolve())
    if target is None or source is None or source > target:
        return str(found[1])
    return None
