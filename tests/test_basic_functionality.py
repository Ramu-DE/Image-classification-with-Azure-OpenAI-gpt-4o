#!/usr/bin/env python3
"""
Basic functionality tests for the enhanced image classification pipeline.

These tests verify that the core components can be imported and initialized
without errors, providing a foundation for more comprehensive testing.
"""

import pytest
import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.classifier import ImageClassifier
from src.core.preprocessor import ImagePreprocessor
from src.core.config_manager import ConfigurationManager
from src.core.validator import ResultValidator
from src.batch.processor import BatchProcessor
from src.batch.progress import ProgressTracker
from src.utils.errors import *


class TestComponentInitialization:
    """Test that all components can be initialized without errors."""
    
    def test_configuration_manager_init(self):
        """Test ConfigurationManager initialization."""
        config_manager = ConfigurationManager()
        assert config_manager is not None
        
        # Test getting available domains
        domains = config_manager.get_available_domains()
        assert isinstance(domains, list)
        assert len(domains) > 0
    
    def test_image_preprocessor_init(self):
        """Test ImagePreprocessor initialization."""
        preprocessor = ImagePreprocessor()
        assert preprocessor is not None
        assert preprocessor.SUPPORTED_FORMATS is not None
        assert len(preprocessor.SUPPORTED_FORMATS) > 0
    
    def test_result_validator_init(self):
        """Test ResultValidator initialization."""
        validator = ResultValidator()
        assert validator is not None
    
    def test_progress_tracker_init(self):
        """Test ProgressTracker initialization."""
        tracker = ProgressTracker()
        assert tracker is not None
        assert not tracker.is_active
    
    def test_batch_processor_init(self):
        """Test BatchProcessor initialization without classifier."""
        # This should create its own classifier
        processor = BatchProcessor()
        assert processor is not None
        assert processor.classifier is not None


class TestConfigurationValidation:
    """Test configuration loading and validation."""
    
    def test_default_config_creation(self):
        """Test that default configuration is created when files don't exist."""
        config_manager = ConfigurationManager("nonexistent_config.yaml")
        
        # Should still work with defaults
        api_settings = config_manager.get_api_settings()
        assert isinstance(api_settings, dict)
        assert "model" in api_settings
    
    def test_domain_loading(self):
        """Test domain configuration loading."""
        config_manager = ConfigurationManager()
        
        # Test loading flowers domain (should exist by default)
        flowers_config = config_manager.load_categories("flowers")
        assert isinstance(flowers_config, dict)
        assert "classes" in flowers_config
        assert isinstance(flowers_config["classes"], list)
        assert len(flowers_config["classes"]) > 0


class TestImagePreprocessing:
    """Test image preprocessing functionality."""
    
    def test_validation_nonexistent_file(self):
        """Test validation of non-existent file."""
        preprocessor = ImagePreprocessor()
        result = preprocessor.validate_image("nonexistent_image.jpg")
        
        assert not result.is_valid
        assert len(result.errors) > 0
        assert "does not exist" in result.errors[0].lower()
    
    def test_corruption_detection_nonexistent(self):
        """Test corruption detection on non-existent file."""
        preprocessor = ImagePreprocessor()
        is_corrupted = preprocessor.detect_corruption("nonexistent_image.jpg")
        
        # Should return True for non-existent files
        assert is_corrupted
    
    def test_metadata_extraction_nonexistent(self):
        """Test metadata extraction on non-existent file."""
        preprocessor = ImagePreprocessor()
        metadata = preprocessor.get_image_metadata("nonexistent_image.jpg")
        
        assert isinstance(metadata, dict)
        assert "error" in metadata


class TestResultValidation:
    """Test result validation functionality."""
    
    def test_result_validation_empty(self):
        """Test validation of empty result."""
        validator = ResultValidator()
        categories = ["cat", "dog", "bird"]
        
        result = validator.validate_result("", categories)
        assert not result.is_valid
        assert len(result.errors) > 0
    
    def test_result_validation_valid(self):
        """Test validation of valid result."""
        validator = ResultValidator()
        categories = ["cat", "dog", "bird"]
        
        result = validator.validate_result("cat", categories)
        assert result.is_valid
        assert len(result.errors) == 0
    
    def test_confidence_extraction(self):
        """Test confidence score extraction."""
        validator = ResultValidator()
        
        # Test with simple result
        confidence = validator.extract_confidence("cat")
        assert 0.0 <= confidence <= 1.0
        
        # Test with uncertainty indicators
        confidence = validator.extract_confidence("maybe cat")
        assert confidence < 0.8  # Should be lower due to uncertainty
    
    def test_uncertainty_flagging(self):
        """Test uncertainty flagging."""
        validator = ResultValidator()
        
        # Test below threshold
        assert validator.flag_uncertain(0.5, 0.7) == True
        
        # Test above threshold
        assert validator.flag_uncertain(0.8, 0.7) == False


class TestProgressTracking:
    """Test progress tracking functionality."""
    
    def test_progress_tracking_lifecycle(self):
        """Test complete progress tracking lifecycle."""
        tracker = ProgressTracker()
        
        # Initial state
        assert not tracker.is_active
        
        # Start tracking
        tracker.start(10)
        assert tracker.is_active
        assert tracker.total_items == 10
        assert tracker.completed_items == 0
        
        # Update progress
        tracker.update(3)
        assert tracker.completed_items == 3
        
        progress = tracker.get_progress()
        assert progress["active"] == True
        assert progress["total"] == 10
        assert progress["completed"] == 3
        assert progress["percentage"] == 30.0
        
        # Finish
        final_stats = tracker.finish()
        assert not tracker.is_active
        assert "status" in final_stats


class TestErrorHandling:
    """Test custom error classes."""
    
    def test_custom_exceptions(self):
        """Test that custom exceptions can be raised and caught."""
        
        # Test base exception
        with pytest.raises(ImageClassificationError):
            raise ImageClassificationError("Test error")
        
        # Test specific exceptions
        with pytest.raises(ClassificationError):
            raise ClassificationError("Classification failed")
        
        with pytest.raises(PreprocessingError):
            raise PreprocessingError("Preprocessing failed")
        
        with pytest.raises(ConfigurationError):
            raise ConfigurationError("Configuration invalid")
        
        with pytest.raises(BatchProcessingError):
            raise BatchProcessingError("Batch processing failed")
        
        with pytest.raises(ValidationError):
            raise ValidationError("Validation failed")


if __name__ == "__main__":
    # Run tests if script is executed directly
    pytest.main([__file__, "-v"])