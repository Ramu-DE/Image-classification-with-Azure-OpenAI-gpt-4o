"""
Image Preprocessing Module

Handles image validation, format conversion, resizing, and quality checks
to ensure consistent input for the classification pipeline.
"""

import base64
import logging
from typing import Dict, Any, Tuple
from dataclasses import dataclass
from mimetypes import guess_type
from pathlib import Path

from PIL import Image, ImageFile
from PIL.ExifTags import TAGS

from ..utils.errors import PreprocessingError


# Enable loading of truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True


@dataclass
class ValidationResult:
    """Result of image validation."""
    is_valid: bool
    errors: list[str]
    warnings: list[str]
    metadata: Dict[str, Any]


class ImagePreprocessor:
    """
    Image preprocessing component for validation, format conversion, and optimization.
    
    Features:
    - Multi-format support (JPEG, PNG, WebP, BMP)
    - Automatic resizing with aspect ratio preservation
    - Image corruption detection
    - Metadata extraction
    - Base64 encoding for API transmission
    """
    
    SUPPORTED_FORMATS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
    MAX_FILE_SIZE = 20 * 1024 * 1024  # 20MB
    MAX_DIMENSIONS = (4096, 4096)  # Max width, height
    DEFAULT_RESIZE = (1024, 1024)  # Default resize dimensions
    
    def __init__(self):
        """Initialize the image preprocessor."""
        self.logger = logging.getLogger(__name__)
        self.logger.info("ImagePreprocessor initialized")
    
    def validate_image(self, image_path: str) -> ValidationResult:
        """
        Validate image format, size, and quality.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            ValidationResult with validation status and metadata
        """
        errors = []
        warnings = []
        metadata = {}
        
        try:
            path = Path(image_path)
            
            # Check if file exists
            if not path.exists():
                errors.append(f"File does not exist: {image_path}")
                return ValidationResult(False, errors, warnings, metadata)
            
            # Check file extension
            if path.suffix.lower() not in self.SUPPORTED_FORMATS:
                errors.append(f"Unsupported format: {path.suffix}. Supported: {self.SUPPORTED_FORMATS}")
            
            # Check file size
            file_size = path.stat().st_size
            metadata['file_size'] = file_size
            
            if file_size > self.MAX_FILE_SIZE:
                errors.append(f"File too large: {file_size} bytes (max: {self.MAX_FILE_SIZE})")
            
            if file_size == 0:
                errors.append("File is empty")
                return ValidationResult(False, errors, warnings, metadata)
            
            # Try to open and validate image
            try:
                with Image.open(image_path) as img:
                    # Check if image is corrupted
                    img.verify()
                    
                # Reopen for further processing (verify() closes the image)
                with Image.open(image_path) as img:
                    metadata.update({
                        'format': img.format,
                        'mode': img.mode,
                        'size': img.size,
                        'width': img.width,
                        'height': img.height
                    })
                    
                    # Check dimensions
                    if img.width > self.MAX_DIMENSIONS[0] or img.height > self.MAX_DIMENSIONS[1]:
                        warnings.append(f"Large image dimensions: {img.size}. Will be resized.")
                    
                    # Check for very small images
                    if img.width < 32 or img.height < 32:
                        warnings.append(f"Very small image: {img.size}. May affect classification accuracy.")
                    
                    # Extract EXIF data if available
                    if hasattr(img, '_getexif') and img._getexif():
                        exif_data = {}
                        for tag_id, value in img._getexif().items():
                            tag = TAGS.get(tag_id, tag_id)
                            exif_data[tag] = value
                        metadata['exif'] = exif_data
                    
            except Exception as e:
                errors.append(f"Image corruption or format error: {str(e)}")
            
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")
        
        is_valid = len(errors) == 0
        
        if is_valid:
            self.logger.debug(f"Image validation passed: {image_path}")
        else:
            self.logger.warning(f"Image validation failed: {image_path}, errors: {errors}")
        
        return ValidationResult(is_valid, errors, warnings, metadata)
    
    def resize_image(self, image: Image.Image, max_size: Tuple[int, int] = None) -> Image.Image:
        """
        Resize image while maintaining aspect ratio.
        
        Args:
            image: PIL Image object
            max_size: Maximum dimensions (width, height)
            
        Returns:
            Resized PIL Image object
        """
        if max_size is None:
            max_size = self.DEFAULT_RESIZE
        
        original_size = image.size
        
        # Calculate new size maintaining aspect ratio
        image.thumbnail(max_size, Image.Resampling.LANCZOS)
        
        if image.size != original_size:
            self.logger.debug(f"Image resized from {original_size} to {image.size}")
        
        return image
    
    def convert_to_base64(self, image: Image.Image, format: str = "JPEG", quality: int = 85) -> str:
        """
        Convert PIL Image to base64 data URL.
        
        Args:
            image: PIL Image object
            format: Output format (JPEG, PNG)
            quality: JPEG quality (1-100)
            
        Returns:
            Base64 data URL string
        """
        try:
            import io
            
            # Convert to RGB if necessary (for JPEG)
            if format.upper() == "JPEG" and image.mode in ("RGBA", "P"):
                # Create white background for transparency
                background = Image.new("RGB", image.size, (255, 255, 255))
                if image.mode == "P":
                    image = image.convert("RGBA")
                background.paste(image, mask=image.split()[-1] if image.mode == "RGBA" else None)
                image = background
            
            # Save to bytes
            buffer = io.BytesIO()
            save_kwargs = {"format": format}
            
            if format.upper() == "JPEG":
                save_kwargs["quality"] = quality
                save_kwargs["optimize"] = True
            
            image.save(buffer, **save_kwargs)
            
            # Encode to base64
            image_bytes = buffer.getvalue()
            base64_encoded = base64.b64encode(image_bytes).decode('utf-8')
            
            # Create data URL
            mime_type = f"image/{format.lower()}"
            data_url = f"data:{mime_type};base64,{base64_encoded}"
            
            self.logger.debug(f"Image converted to base64, size: {len(base64_encoded)} chars")
            return data_url
            
        except Exception as e:
            raise PreprocessingError(f"Base64 conversion failed: {str(e)}") from e
    
    def detect_corruption(self, image_path: str) -> bool:
        """
        Detect if an image file is corrupted.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if corrupted, False if valid
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
            return False
        except Exception:
            return True
    
    def get_image_metadata(self, image_path: str) -> Dict[str, Any]:
        """
        Extract comprehensive image metadata.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary containing image metadata
        """
        metadata = {}
        
        try:
            path = Path(image_path)
            
            # File metadata
            stat = path.stat()
            metadata.update({
                'filename': path.name,
                'file_size': stat.st_size,
                'created': stat.st_ctime,
                'modified': stat.st_mtime,
                'mime_type': guess_type(image_path)[0]
            })
            
            # Image metadata
            with Image.open(image_path) as img:
                metadata.update({
                    'format': img.format,
                    'mode': img.mode,
                    'size': img.size,
                    'width': img.width,
                    'height': img.height,
                    'has_transparency': img.mode in ('RGBA', 'LA') or 'transparency' in img.info
                })
                
                # Color information
                if img.mode == 'P':
                    metadata['palette_size'] = len(img.getpalette()) // 3 if img.getpalette() else 0
                
        except Exception as e:
            self.logger.error(f"Failed to extract metadata from {image_path}: {str(e)}")
            metadata['error'] = str(e)
        
        return metadata
    
    def preprocess_image(self, image_path: str, max_size: Tuple[int, int] = None) -> Tuple[Image.Image, Dict[str, Any]]:
        """
        Complete preprocessing pipeline for an image.
        
        Args:
            image_path: Path to the image file
            max_size: Maximum dimensions for resizing
            
        Returns:
            Tuple of (processed_image, metadata)
            
        Raises:
            PreprocessingError: If preprocessing fails
        """
        try:
            # Validate image
            validation_result = self.validate_image(image_path)
            if not validation_result.is_valid:
                raise PreprocessingError(f"Image validation failed: {validation_result.errors}")
            
            # Load image
            image = Image.open(image_path)
            
            # Resize if necessary
            if max_size or image.size[0] > self.MAX_DIMENSIONS[0] or image.size[1] > self.MAX_DIMENSIONS[1]:
                image = self.resize_image(image, max_size)
            
            # Combine metadata
            metadata = validation_result.metadata
            metadata.update(self.get_image_metadata(image_path))
            
            self.logger.info(f"Successfully preprocessed image: {image_path}")
            return image, metadata
            
        except Exception as e:
            raise PreprocessingError(f"Image preprocessing failed: {str(e)}") from e