#!/usr/bin/env python3
"""
Advanced Batch Processing Example

This example demonstrates advanced batch processing features including:
- Large dataset processing
- Checkpoint saving and recovery
- Performance monitoring
- Result export in multiple formats
"""

import sys
import json
import time
import logging
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.classifier import ImageClassifier
from src.batch.processor import BatchProcessor
from src.core.validator import ResultValidator
from src.utils.logging import setup_logging


def main():
    """Main batch processing example."""
    
    # Setup logging
    setup_logging(level="INFO", enable_console=True, log_file="logs/batch_example.log")
    logger = logging.getLogger(__name__)
    
    logger.info("Starting Advanced Batch Processing Example")
    
    try:
        # Initialize components
        classifier = ImageClassifier()
        validator = ResultValidator()
        
        # Configure batch processor for large datasets
        batch_processor = BatchProcessor(
            classifier=classifier,
            batch_size=20,          # Larger batches for efficiency
            max_concurrent=5,       # More concurrent requests
            rate_limit=120,         # Higher rate limit
            checkpoint_dir="checkpoints"
        )
        
        # Example 1: Process with checkpoints
        logger.info("=== Processing with Checkpoints ===")
        
        images_dir = "flowers_images"
        
        if Path(images_dir).exists():
            # Create progress tracking
            start_time = time.time()
            processed_count = 0
            
            def detailed_progress_callback(progress_info):
                nonlocal processed_count
                processed_count = progress_info['completed']
                
                elapsed = time.time() - start_time
                throughput = processed_count / elapsed if elapsed > 0 else 0
                
                print(f"\rProgress: {progress_info['completed']}/{progress_info['total']} "
                      f"({progress_info['percentage']:.1f}%) | "
                      f"Speed: {throughput:.1f} img/s | "
                      f"ETA: {progress_info['eta']}", end="", flush=True)
            
            # Process with checkpoints enabled
            batch_result = batch_processor.process_directory(
                images_dir,
                progress_callback=detailed_progress_callback,
                save_checkpoints=True
            )
            
            print()  # New line after progress
            
            # Display detailed results
            print(f"\n=== Batch Processing Summary ===")
            print(f"Total Images: {batch_result.total_processed}")
            print(f"Successful: {batch_result.successful}")
            print(f"Failed: {batch_result.failed}")
            print(f"Success Rate: {(batch_result.successful/batch_result.total_processed*100):.1f}%")
            print(f"Total Time: {batch_result.processing_time:.2f}s")
            print(f"Average Time per Image: {batch_result.processing_time/batch_result.total_processed:.2f}s")
            
            if batch_result.checkpoint_file:
                print(f"Checkpoint File: {batch_result.checkpoint_file}")
            
            # Validate batch results
            validation_summary = validator.validate_batch_results(batch_result.results)
            
            print(f"\n=== Validation Summary ===")
            print(f"Valid Results: {validation_summary['valid_results']}")
            print(f"Uncertain Results: {validation_summary['uncertain_results']}")
            print(f"Average Confidence: {validation_summary['average_confidence']:.3f}")
            
            # Domain distribution
            if validation_summary['domain_distribution']:
                print(f"\nDomain Distribution:")
                for domain, count in validation_summary['domain_distribution'].items():
                    print(f"  {domain}: {count}")
            
            # Class distribution
            if validation_summary['class_distribution']:
                print(f"\nClass Distribution:")
                for class_name, count in validation_summary['class_distribution'].items():
                    print(f"  {class_name}: {count}")
            
            # Example 2: Export results in different formats
            logger.info("\n=== Exporting Results ===")
            
            # Create results directory
            results_dir = Path("results")
            results_dir.mkdir(exist_ok=True)
            
            # Export to JSON
            json_file = results_dir / "batch_results.json"
            export_results_to_json(batch_result.results, json_file)
            print(f"Results exported to JSON: {json_file}")
            
            # Export to CSV
            csv_file = results_dir / "batch_results.csv"
            export_results_to_csv(batch_result.results, csv_file)
            print(f"Results exported to CSV: {csv_file}")
            
            # Example 3: Performance analysis
            logger.info("\n=== Performance Analysis ===")
            
            # Analyze processing times
            processing_times = [r.processing_time for r in batch_result.results if r]
            if processing_times:
                avg_time = sum(processing_times) / len(processing_times)
                min_time = min(processing_times)
                max_time = max(processing_times)
                
                print(f"Processing Time Statistics:")
                print(f"  Average: {avg_time:.3f}s")
                print(f"  Minimum: {min_time:.3f}s")
                print(f"  Maximum: {max_time:.3f}s")
                print(f"  Range: {max_time - min_time:.3f}s")
            
            # Analyze confidence scores
            confidences = [r.confidence for r in batch_result.results if r]
            if confidences:
                avg_confidence = sum(confidences) / len(confidences)
                min_confidence = min(confidences)
                max_confidence = max(confidences)
                
                print(f"\nConfidence Score Statistics:")
                print(f"  Average: {avg_confidence:.3f}")
                print(f"  Minimum: {min_confidence:.3f}")
                print(f"  Maximum: {max_confidence:.3f}")
                print(f"  Range: {max_confidence - min_confidence:.3f}")
            
            # Show uncertain predictions
            uncertain_results = [r for r in batch_result.results if r and r.is_uncertain]
            if uncertain_results:
                print(f"\nUncertain Predictions ({len(uncertain_results)}):")
                for result in uncertain_results[:5]:  # Show first 5
                    print(f"  {Path(result.image_path).name}: {result.predicted_class} "
                          f"({result.confidence:.3f})")
        
        else:
            logger.warning(f"Images directory not found: {images_dir}")
        
        logger.info("Advanced batch processing example completed!")
        
    except Exception as e:
        logger.error(f"Batch processing example failed: {str(e)}")
        raise


def export_results_to_json(results, output_file):
    """Export results to JSON format."""
    json_data = []
    
    for result in results:
        if result:
            json_data.append({
                "image_path": result.image_path,
                "predicted_class": result.predicted_class,
                "confidence": result.confidence,
                "domain": result.domain,
                "processing_time": result.processing_time,
                "timestamp": result.timestamp.isoformat(),
                "is_uncertain": result.is_uncertain,
                "alternatives": [{"class": alt[0], "confidence": alt[1]} for alt in result.alternatives]
            })
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)


def export_results_to_csv(results, output_file):
    """Export results to CSV format."""
    import csv
    
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        
        # Write header
        writer.writerow([
            "image_path", "predicted_class", "confidence", "domain",
            "processing_time", "timestamp", "is_uncertain", "alternatives"
        ])
        
        # Write data
        for result in results:
            if result:
                alternatives_str = "; ".join([f"{alt[0]}:{alt[1]:.3f}" for alt in result.alternatives])
                
                writer.writerow([
                    result.image_path,
                    result.predicted_class,
                    f"{result.confidence:.3f}",
                    result.domain,
                    f"{result.processing_time:.3f}",
                    result.timestamp.isoformat(),
                    result.is_uncertain,
                    alternatives_str
                ])


if __name__ == "__main__":
    main()