"""Custom exceptions for image validation and processing."""


class ImageValidationError(ValueError):
    """Base class for invalid input images."""


class ImageNotFoundError(ImageValidationError):
    """Raised when the input file does not exist."""


class UnsupportedImageFormatError(ImageValidationError):
    """Raised when the file extension is not a supported image format."""


class CorruptedImageError(ImageValidationError):
    """Raised when a file cannot be decoded as an image."""


class InvalidDimensionsError(ImageValidationError):
    """Raised when image dimensions are outside the accepted range
    or do not match an expected shape."""


class QualityRejectedError(ImageValidationError):
    """Raised when an image loads but fails a quality gate.

    Carries the list of human-readable rejection reasons so callers
    can log or report exactly why the image was rejected.
    """

    def __init__(self, reasons: list[str]):
        self.reasons = list(reasons)
        super().__init__("Image rejected: " + "; ".join(self.reasons))
