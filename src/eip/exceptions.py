"""Project-wide exception hierarchy.

Every error we raise on purpose derives from ``EIPError`` so that the API layer
(Milestone 9) can map them to HTTP responses in one place, while unexpected
exceptions still surface as 500s with a full traceback in the log.
"""


class EIPError(Exception):
    """Base class for all expected, handled errors in this project."""


class ConfigError(EIPError):
    """Configuration file or environment variables are missing or invalid."""


class DataValidationError(EIPError):
    """Input data does not match the expected schema or quality rules."""


class DataDownloadError(EIPError):
    """A dataset file could not be downloaded or failed its integrity check."""


class ModelNotFoundError(EIPError):
    """A trained model or artifact was requested but does not exist yet."""


class DocumentProcessingError(EIPError):
    """An uploaded document could not be read, parsed or chunked."""


class LLMUnavailableError(EIPError):
    """The configured LLM provider could not be reached or returned an error."""
