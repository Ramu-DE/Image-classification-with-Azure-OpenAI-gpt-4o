"""
Enhanced Image Classification Pipeline

A production-ready image classification system built on Azure OpenAI GPT-4o
with support for multiple domains, batch processing, and comprehensive monitoring.
"""

__version__ = "1.0.0"
__author__ = "Enhanced Image Classification Team"

from .core.classifier import ImageClassifier
from .batch.processor import BatchProcessor
from .core.config_manager import ConfigurationManager

__all__ = [
    "ImageClassifier",
    "BatchProcessor", 
    "ConfigurationManager"
]