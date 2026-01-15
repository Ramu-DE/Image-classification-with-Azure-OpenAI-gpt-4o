#!/usr/bin/env python3
"""
Basic Usage Example for Enhanced Image Classification Pipeline

This example demonstrates how to use the enhanced image classification system
for single image classification and basic batch processing.
"""

import sys
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.classifier import ImageClassifier
from src.batch.processor import BatchProcessor
from src.utils.logging import setup_logging


def main():
    """Main example function."""
    
    # Setup logging
    setup_logging(level="INFO", enable_console=True)
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Enhanced Image Classification Example")
    
    try:
        # Initialize classifier
        logger.info("Initializing classifier...")
        classifier = ImageClassifier()
        
        # Example 1: Single image classification
        logger.info("=== Single Image Classification ===")
        
        # Replace with actual image path
        image_path = "flowers_images/class1/dandelion (1).jpg"
        
        if Path(image_path).exists():
            result = classifier.classify_image(image_path)
            
            print(f"Image: {result.image_path}")
            print(f"Predicted Class: {result.predicted_class}")
            print(f"Confidence: {result.confidence:.2f}")
            print(f"Domain: {result.domain}")
            print(f"Processing Time: {result.processing_time:.2f}s")
            print(f"Uncertain: {result.is_uncertain}")
            
            if result.alternatives:
                print("Alternatives:")
                for alt_class, alt_conf in result.alternatives:
                    print(f"  - {alt_class}: {alt_conf:.2f}")
        else:
            logger.warning(f"Image not found: {image_path}")
        
        # Example 2: Batch processing
        logger.info("\n=== Batch Processing ===")
        
        # Initialize batch processor
        batch_processor = BatchProcessor(
            classifier=classifier,
            batch_size=5,
            rate_limit=30  # 30 requests per minute for demo
        )
        
        # Process a directory (if it exists)
        images_dir = "flowers_images"
        
        if Path(images_dir).exists():
            # Define progress callback
            def progress_callback(progress_info):
                print(f"Progress: {progress_info['completed']}/{progress_info['total']} "
                      f"({progress_info['percentage']:.1f}%) - ETA: {progress_info['eta']}")
            
            # Process all images in directory
            batch_result = batch_processor.process_directory(
                images_dir,
                progress_callback=progress_callback
            )
            
            print(f"\nBatch Processing Results:")
            print(f"Total Processed: {batch_result.total_processed}")
            print(f"Successful: {batch_result.successful}")
            print(f"Failed: {batch_result.failed}")
            print(f"Processing Time: {batch_result.processing_time:.2f}s")
            
            if batch_result.errors:
                print(f"Errors: {len(batch_result.errors)}")
                for error in batch_result.errors[:3]:  # Show first 3 errors
                    print(f"  - {error}")
            
            # Show some results
            print(f"\nSample Results:")
            for i, result in enumerate(batch_result.results[:5]):  # Show first 5 results
                if result:
                    print(f"  {i+1}. {Path(result.image_path).name}: {result.predicted_class} "
                          f"({result.confidence:.2f})")
        else:
            logger.warning(f"Images directory not found: {images_dir}")
        
        # Example 3: Domain-specific classification
        logger.info("\n=== Domain-Specific Classification ===")
        
        # Classify with specific domain
        if Path(image_path).exists():
            result = classifier.classify_image(image_path, domain="flowers")
            print(f"Flower classification: {result.predicted_class} ({result.confidence:.2f})")
        
        logger.info("Example completed successfully!")
        
    except Exception as e:
        logger.error(f"Example failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()