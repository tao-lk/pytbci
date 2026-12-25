"""Structured refusal for operations the estimator does not support.

The empirical API distinguishes malformed input, which raises ValueError or
TypeError, from a well-formed request that asks for an unsupported model or
data domain. The second case returns an UnsupportedOperation instead of
raising, so a caller can inspect the refusal without exception handling and
without receiving numerical output that would imply an estimate exists.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence


class UnsupportedOperation(object):
    """A non-numeric result describing why an operation was not performed."""

    supported = False
    is_supported = False
    status = "unsupported"

    def __init__(self, operation, reason, alternatives=None, supported_options=None):
        self.operation = str(operation)
        self.reason = str(reason)
        self.alternatives = [str(item) for item in (alternatives or [])]
        self.supported_options = [
            str(item) for item in (supported_options or [])
        ]

    def __bool__(self):
        return False

    def __repr__(self):
        return "UnsupportedOperation(operation=%r, reason=%r)" % (
            self.operation, self.reason,
        )

    def summary(self):
        lines = [
            "Operation not supported",
            "Operation: %s" % self.operation,
            "Reason: %s" % self.reason,
        ]
        if self.supported_options:
            lines.append("Supported options: %s" % ", ".join(self.supported_options))
        if self.alternatives:
            lines.append("Alternatives: %s" % "; ".join(self.alternatives))
        return "\n".join(lines)

    def to_dict(self):
        return {
            "status": self.status,
            "supported": False,
            "operation": self.operation,
            "reason": self.reason,
            "supported_options": list(self.supported_options),
            "alternatives": list(self.alternatives),
        }

    def effect(self, *args, **kwargs):
        return self

    def predict(self, *args, **kwargs):
        return self

    def ate(self, *args, **kwargs):
        return self

    def score(self, *args, **kwargs):
        return self

    def fit(self, *args, **kwargs):
        return self


def is_unsupported(value):
    """Return True when value is an UnsupportedOperation refusal."""
    return isinstance(value, UnsupportedOperation)