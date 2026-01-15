"""
Custom Exception Classes

Defines custom exceptions for different types of errors that can occur
in the image classification pipeline.
"""


class ImageClassificationError(Exception):
    """Base exception for image classification pipeline."""
    pass


class ClassificationError(ImageClassificationError):
    """Raised when image classification fails."""
    pass


class PreprocessingError(ImageClassificationError):
    """Raised when image preprocessing fails."""
    pass


class ConfigurationError(ImageClassificationError):
    """Raised when configuration is invalid or missing."""
    pass


class BatchProcessingError(ImageClassificationError):
    """Raised when batch processing fails."""
    pass


class ValidationError(ImageClassificationError):
    """Raised when result validation fails."""
    pass


class APIError(ImageClassificationError):
    """Raised when Azure OpenAI API calls fail."""
    pass


class RateLimitError(APIError):
    """Raised when API rate limits are exceeded."""
    pass


class AuthenticationError(APIError):
    """Raised when API authentication fails."""
    pass