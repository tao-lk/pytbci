"""Composable adapters for external causal estimators.

tbci.empirical estimators are pure NumPy functions and classes. This module
lets a caller plug an external package or a custom callable into the same
modular workflow without importing that package at import time. Outputs are
normalized to tbci result containers when their shape is known; structured
``UnsupportedOperation`` refusals pass through unchanged.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional

from ._result import EmpiricalResult
from ._unsupported import UnsupportedOperation, is_unsupported
from .interop import (
    ExternalResult,
    from_linearmodels_result,
    from_statspai_result,
    from_statsmodels_result,
    to_external_result,
    to_result_dict,
)

__all__ = [
    "CallableEstimator",
    "CAUSAL_ESTIMATOR_REGISTRY",
    "normalize_external_output",
    "adapt_external_estimator",
    "register_causal_estimator",
    "unregister_causal_estimator",
    "list_causal_estimators",
    "describe_causal_estimator",
    "get_causal_estimator",
    "fit_causal_estimator",
]


def normalize_external_output(result, *, adapter=None):
    """Normalize an external estimator result into a tbci result container.

    ``adapter`` may be a callable applied first to the raw result. Structured
    refusals and native tbci results are returned unchanged. Mappings without
    an ``estimate`` key are kept as multi-parameter summaries; scalar mappings
    with ``estimate`` are converted to :class:`ExternalResult`.
    """
    if adapter is not None:
        if not callable(adapter):
            raise TypeError("adapter must be callable")
        result = adapter(result)
        adapter = None
    if is_unsupported(result):
        return result
    if isinstance(result, (ExternalResult, EmpiricalResult, UnsupportedOperation)):
        return result
    if isinstance(result, Mapping):
        if "estimate" in result:
            return to_external_result(result)
        return dict(result)
    if hasattr(result, "estimate"):
        try:
            return to_external_result(result)
        except (TypeError, ValueError, AttributeError):
            return from_statspai_result(result)
    if hasattr(result, "params") and hasattr(result, "cov"):
        return from_linearmodels_result(result)
    if hasattr(result, "params") and hasattr(result, "cov_params"):
        return from_statsmodels_result(result)
    if hasattr(result, "to_dict") and callable(result.to_dict):
        return to_result_dict(result)
    raise TypeError(
        "unsupported external estimator result type %r; pass result_adapter= "
        "to convert it to a tbci result or ExternalResult" % type(result).__name__
    )


class CallableEstimator(object):
    """Wrap an external function or estimator factory as a causal adapter.

    Calling :meth:`fit` runs the wrapped callable and normalizes its output;
    :meth:`fit_raw` returns the untouched object for callers that need the
    third-party result directly.
    """

    def __init__(
        self,
        fn,
        *,
        name=None,
        description=None,
        result_adapter=None,
        metadata=None,
    ):
        if not callable(fn):
            raise TypeError("fn must be callable")
        self.fn = fn
        self.name = str(name or getattr(fn, "__name__", type(fn).__name__))
        self.description = str(description or getattr(fn, "__doc__", "") or "")
        self.result_adapter = result_adapter
        self.metadata = dict(metadata or {})

    def fit_raw(self, *args, **kwargs):
        """Call the wrapped estimator and return its raw result."""
        return self.fn(*args, **kwargs)

    def fit(self, *args, **kwargs):
        """Call the wrapped estimator and normalize the result."""
        raw = self.fit_raw(*args, **kwargs)
        return normalize_external_output(raw, adapter=self.result_adapter)

    def __call__(self, *args, **kwargs):
        return self.fit(*args, **kwargs)

    def describe(self):
        return {
            "name": self.name,
            "description": self.description,
            "has_result_adapter": self.result_adapter is not None,
            "metadata": dict(self.metadata),
        }

    def __repr__(self):
        return "CallableEstimator(name=%r)" % self.name


CAUSAL_ESTIMATOR_REGISTRY: Dict[str, CallableEstimator] = {}


def adapt_external_estimator(
    fn,
    *,
    name=None,
    description=None,
    result_adapter=None,
    metadata=None,
):
    """Return a :class:`CallableEstimator` without registering it."""
    if isinstance(fn, CallableEstimator):
        return fn
    return CallableEstimator(
        fn,
        name=name,
        description=description,
        result_adapter=result_adapter,
        metadata=metadata,
    )


def register_causal_estimator(
    name,
    estimator=None,
    *,
    description=None,
    result_adapter=None,
    metadata=None,
    overwrite=False,
):
    """Register an external causal estimator under ``name``.

    When ``estimator`` is omitted this method returns a decorator. The entry
    can be a callable or an existing :class:`CallableEstimator`.
    """
    def _register(value):
        key = str(name)
        if not key:
            raise ValueError("estimator name must be non-empty")
        if key in CAUSAL_ESTIMATOR_REGISTRY and not overwrite:
            raise ValueError("causal estimator %r is already registered" % key)
        wrapped = adapt_external_estimator(
            value,
            name=key,
            description=description,
            result_adapter=result_adapter,
            metadata=metadata,
        )
        CAUSAL_ESTIMATOR_REGISTRY[key] = wrapped
        return wrapped

    if estimator is None:
        return _register
    return _register(estimator)


def unregister_causal_estimator(name):
    """Remove a registered estimator; return whether an entry existed."""
    return CAUSAL_ESTIMATOR_REGISTRY.pop(str(name), None) is not None


def list_causal_estimators():
    """Return registered estimator names in sorted order."""
    return sorted(CAUSAL_ESTIMATOR_REGISTRY)


def get_causal_estimator(name):
    """Return a registered estimator or raise ``KeyError`` listing names."""
    key = str(name)
    if key not in CAUSAL_ESTIMATOR_REGISTRY:
        raise KeyError(
            "unknown causal estimator %r; registered: %s"
            % (key, ", ".join(list_causal_estimators()) or "<none>")
        )
    return CAUSAL_ESTIMATOR_REGISTRY[key]


def describe_causal_estimator(name):
    """Return metadata for one registered estimator."""
    return get_causal_estimator(name).describe()


def fit_causal_estimator(name, *args, **kwargs):
    """Run a registered external estimator and normalize its output."""
    return get_causal_estimator(name).fit(*args, **kwargs)