"""Optional dependency helpers for the vendored causal discovery algorithms."""

from __future__ import annotations

import importlib


def optional_import(module_name, feature, extra="discovery"):
    """Import an optional dependency with an actionable error message."""
    try:
        return importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            "%s requires the optional dependency %s. Install it with "
            "`pip install pytbci[%s]` or install %s directly."
            % (feature, module_name, extra, module_name)
        ) from exc