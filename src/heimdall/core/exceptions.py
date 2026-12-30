"""Failures that callers can handle without knowing the implementation."""


class HeimdallError(Exception):
    """Base for expected application errors."""


class InvalidInput(HeimdallError, ValueError):
    """Correct the input before resubmitting."""


class InvalidTransition(HeimdallError):
    """The job cannot enter the requested state."""


class RetryableError(HeimdallError):
    """A temporary dependency failure permits a later attempt."""
