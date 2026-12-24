"""Domain errors mapped to structured HTTP responses."""
from __future__ import annotations


class OmniError(Exception):
    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class AuthenticationError(OmniError):
    status_code = 401
    code = "unauthorized"


class AllAgentsFailedError(OmniError):
    status_code = 502
    code = "agents_failed"


class NotFoundError(OmniError):
    status_code = 404
    code = "not_found"


class InvalidFileError(OmniError):
    status_code = 400
    code = "invalid_file"


class FileTooLargeError(OmniError):
    status_code = 413
    code = "file_too_large"


class RateLimitedError(OmniError):
    status_code = 429
    code = "rate_limited"


class BadRequestError(OmniError):
    status_code = 400
    code = "bad_request"


class ConflictError(OmniError):
    status_code = 409
    code = "conflict"
