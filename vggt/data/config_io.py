"""Small configuration helpers with no mandatory YAML dependency.

Checked-in ``.yaml`` files use JSON-compatible YAML syntax, so a stock Python
installation can read them.  If PyYAML is installed, ordinary YAML is accepted
as well.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def load_config(path: str | os.PathLike) -> dict[str, Any]:
    config_path = Path(path).expanduser().resolve()
    text = config_path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError as json_error:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ValueError(
                f"{config_path} is not JSON-compatible YAML. Install PyYAML "
                "or keep the checked-in JSON-style YAML syntax."
            ) from json_error
        data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    return data


def expand_path(value: str, *, base: Path | None = None) -> str:
    expanded = os.path.expandvars(os.path.expanduser(value))
    if "$" in expanded:
        raise ValueError(f"Unresolved environment variable in path: {value}")
    path = Path(expanded)
    if base is not None and not path.is_absolute():
        path = base / path
    return str(path.resolve())
