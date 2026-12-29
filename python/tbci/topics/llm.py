"""Optional adapter for language-model backends used by TopicGPT.

The core package keeps a zero-dependency runtime. A caller may either supply a
callable ``str -> str`` directly or pass a model name understood by the
optional ``llm`` package (or by a compatible custom client).
"""

from __future__ import annotations


def llm_backend(model="gpt-4o-mini", *, key=None, system=None, **options):
    """Return a callable that sends a prompt to a model and returns its text."""
    try:
        import llm as _llm
    except ImportError as exc:
        raise ImportError(
            "llm_backend needs the optional `llm` package; install it or pass "
            "a callable backend directly to TopicGPT(backend=...)."
        ) from exc
    try:
        obj = _llm.get_model(model)
    except Exception as exc:
        unknown = getattr(_llm, "UnknownModelError", None)
        if unknown is not None and not isinstance(exc, unknown):
            raise
        raise ValueError(
            f"model {model!r} is not available through the `llm` package"
        ) from exc
    if key is not None:
        obj.key = key

    def call(prompt: str) -> str:
        return obj.prompt(prompt, system=system, **options).text().strip()

    return call