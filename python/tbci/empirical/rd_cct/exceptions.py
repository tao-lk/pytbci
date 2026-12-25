from __future__ import annotations


class StatsPAIError(Exception):
    """Base error mirrored from the StatsPAI RD source."""

    def __init__(self, message: str = "", **details: object) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        for key, value in details.items():
            setattr(self, key, value)


class DataInsufficient(StatsPAIError, ValueError):
    pass


class MethodIncompatibility(StatsPAIError, ValueError):
    pass


class NumericalInstability(StatsPAIError, RuntimeError):
    pass


class IdentificationFailure(StatsPAIError, ValueError):
    pass


class StatsPAIWarning(UserWarning):
    pass