"""
Batch Processing Module

Efficiently processes multiple images with rate limiting, progress tracking,
checkpoint saving, and comprehensive error handling.
"""

import time
import json
import logging
from typing import List, Dict, Any, Optional, Callable
from pathlib import Path
from dataclasses import dataclass, asdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..core.classifier import ImageClassifier, ClassificationResult
from ..utils.errors import BatchProcessingError
from .progress import ProgressTracker


@dataclass
class BatchResult:
    """Result of batch processing operation."""
    total_processed: int
    successful: int
    failed: int
    results: List[ClassificationResult]
    errors: List[str]
    processing_time: float
    checkpoint_file: Optional[str] = None


class BatchProcessor:
    """
    Batch processing engine with rate limiting and progress tracking.
    
    Features:
    - Configurable batch sizes and parallel processing
    - Rate limiting to respect API limits
    - Progress tracking with ETA calculations
    - Checkpoint saving for long-running operations
    - Exponential backoff retry strategy
    - Comprehensive error handling
    """
    
    def __init__(self, 
                 classifier: Optional[ImageClassifier] = None,
                 batch_size: int = 10,
                 max_concurrent: int = 3,
                 rate_limit: int = 60,  # requests per minute
                 checkpoint_dir: str = "checkpoints"):
        """
        Initialize batch processor.
        
        Args:
            classifier: ImageClassifier instance (created if None)
            batch_size: Number of images to process in each batch
            max_concurrent: Maximum concurrent API calls
            rate_limit: Maximum requests per minute
            checkpoint_dir: Directory for checkpoint files
        """
        self.logger = logging.getLogger(__name__)
        self.classifier = classifier or ImageClassifier()
        self.batch_size = batch_size
        self.max_concurrent = max_concurrent
        self.rate_limit = rate_limit
        self.checkpoint_dir = Path(checkpoint_dir)
        
        # Create checkpoint directory
        self.checkpoint_dir.mkdir(exist_ok=True)
        
        # Rate limiting
        self.min_interval = 60.0 / rate_limit  # seconds between requests
        self.last_request_time = 0.0
        
        # Progress tracking
        self.progress_tracker = ProgressTracker()
        
        self.logger.info(f"BatchProcessor initialized: batch_size={batch_size}, rate_limit={rate_limit}")
    
    def process_batch(self, 
                     image_paths: List[str], 
                     domain: Optional[str] = None,
                     progress_callback: Optional[Callable] = None,
                     save_checkpoints: bool = True) -> BatchResult:
        """
        Process a batch of images.
        
        Args:
            image_paths: List of image file paths
            domain: Optional domain specification
            progress_callback: Optional callback for progress updates
            save_checkpoints: Whether to save checkpoints
            
        Returns:
            BatchResult with processing summary and results
        """
        start_time = time.time()
        results = []
        errors = []
        checkpoint_file = None
        
        try:
            self.logger.info(f"Starting batch processing: {len(image_paths)} images")
            
            # Initialize progress tracking
            self.progress_tracker.start(len(image_paths))
            
            # Create checkpoint file if requested
            if save_checkpoints:
                checkpoint_file = self._create_checkpoint_file()
            
            # Process images in batches
            for i in range(0, len(image_paths), self.batch_size):
                batch_paths = image_paths[i:i + self.batch_size]
                
                self.logger.debug(f"Processing batch {i//self.batch_size + 1}: {len(batch_paths)} images")
                
                # Process current batch
                batch_results, batch_errors = self._process_single_batch(batch_paths, domain)
                
                results.extend(batch_results)
                errors.extend(batch_errors)
                
                # Update progress
                self.progress_tracker.update(len(batch_paths))
                
                # Call progress callback if provided
                if progress_callback:
                    progress_info = self.progress_tracker.get_progress()
                    progress_callback(progress_info)
                
                # Save checkpoint
                if save_checkpoints and checkpoint_file:
                    self._save_checkpoint(checkpoint_file, results, errors, i + len(batch_paths))
                
                # Log progress
                progress = self.progress_tracker.get_progress()
                self.logger.info(f"Progress: {progress['completed']}/{progress['total']} "
                               f"({progress['percentage']:.1f}%) - ETA: {progress['eta']}")
            
            # Calculate final statistics
            processing_time = time.time() - start_time
            successful = len([r for r in results if r is not None])
            failed = len(image_paths) - successful
            
            batch_result = BatchResult(
                total_processed=len(image_paths),
                successful=successful,
                failed=failed,
                results=results,
                errors=errors,
                processing_time=processing_time,
                checkpoint_file=checkpoint_file
            )
            
            self.logger.info(f"Batch processing completed: {successful}/{len(image_paths)} successful "
                           f"in {processing_time:.2f}s")
            
            return batch_result
            
        except Exception as e:
            self.logger.error(f"Batch processing failed: {str(e)}")
            raise BatchProcessingError(f"Batch processing failed: {str(e)}") from e
    
    def _process_single_batch(self, 
                             image_paths: List[str], 
                             domain: Optional[str] = None) -> tuple[List[ClassificationResult], List[str]]:
        """
        Process a single batch of images with rate limiting.
        
        Args:
            image_paths: List of image paths to process
            domain: Optional domain specification
            
        Returns:
            Tuple of (results, errors)
        """
        results = []
        errors = []
        
        # Use ThreadPoolExecutor for concurrent processing
        with ThreadPoolExecutor(max_workers=self.max_concurrent) as executor:
            # Submit all tasks
            future_to_path = {
                executor.submit(self._classify_with_rate_limit, path, domain): path 
                for path in image_paths
            }
            
            # Collect results as they complete
            for future in as_completed(future_to_path):
                image_path = future_to_path[future]
                
                try:
                    result = future.result()
                    if result:
                        results.append(result)
                    else:
                        errors.append(f"Classification failed for {image_path}")
                        
                except Exception as e:
                    error_msg = f"Error processing {image_path}: {str(e)}"
                    errors.append(error_msg)
                    self.logger.error(error_msg)
        
        return results, errors
    
    def _classify_with_rate_limit(self, 
                                 image_path: str, 
                                 domain: Optional[str] = None,
                                 max_retries: int = 3) -> Optional[ClassificationResult]:
        """
        Classify image with rate limiting and retry logic.
        
        Args:
            image_path: Path to image file
            domain: Optional domain specification
            max_retries: Maximum number of retry attempts
            
        Returns:
            ClassificationResult or None if failed
        """
        for attempt in range(max_retries + 1):
            try:
                # Apply rate limiting
                self._apply_rate_limit()
                
                # Classify image
                result = self.classifier.classify_image(image_path, domain)
                return result
                
            except Exception as e:
                if attempt < max_retries:
                    # Exponential backoff
                    wait_time = (2 ** attempt) * 1.0
                    self.logger.warning(f"Attempt {attempt + 1} failed for {image_path}: {str(e)}. "
                                      f"Retrying in {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    self.logger.error(f"All attempts failed for {image_path}: {str(e)}")
                    return None
        
        return None
    
    def _apply_rate_limit(self) -> None:
        """Apply rate limiting between API calls."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_interval:
            sleep_time = self.min_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def _create_checkpoint_file(self) -> str:
        """
        Create a checkpoint file for the current batch.
        
        Returns:
            Path to checkpoint file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_file = self.checkpoint_dir / f"batch_checkpoint_{timestamp}.json"
        
        # Initialize checkpoint file
        checkpoint_data = {
            "created": datetime.now().isoformat(),
            "total_images": 0,
            "processed": 0,
            "results": [],
            "errors": []
        }
        
        with open(checkpoint_file, 'w', encoding='utf-8') as f:
            json.dump(checkpoint_data, f, indent=2)
        
        self.logger.info(f"Created checkpoint file: {checkpoint_file}")
        return str(checkpoint_file)
    
    def _save_checkpoint(self, 
                        checkpoint_file: str, 
                        results: List[ClassificationResult], 
                        errors: List[str], 
                        processed: int) -> None:
        """
        Save current progress to checkpoint file.
        
        Args:
            checkpoint_file: Path to checkpoint file
            results: Current results
            errors: Current errors
            processed: Number of images processed
        """
        try:
            checkpoint_data = {
                "updated": datetime.now().isoformat(),
                "processed": processed,
                "results": [self._serialize_result(r) for r in results if r],
                "errors": errors
            }
            
            with open(checkpoint_file, 'w', encoding='utf-8') as f:
                json.dump(checkpoint_data, f, indent=2)
                
        except Exception as e:
            self.logger.warning(f"Failed to save checkpoint: {str(e)}")
    
    def _serialize_result(self, result: ClassificationResult) -> Dict[str, Any]:
        """
        Serialize ClassificationResult for JSON storage.
        
        Args:
            result: ClassificationResult to serialize
            
        Returns:
            Serializable dictionary
        """
        result_dict = asdict(result)
        result_dict['timestamp'] = result.timestamp.isoformat()
        return result_dict
    
    def load_checkpoint(self, checkpoint_file: str) -> Dict[str, Any]:
        """
        Load progress from checkpoint file.
        
        Args:
            checkpoint_file: Path to checkpoint file
            
        Returns:
            Checkpoint data dictionary
        """
        try:
            with open(checkpoint_file, 'r', encoding='utf-8') as f:
                checkpoint_data = json.load(f)
            
            self.logger.info(f"Loaded checkpoint: {checkpoint_data['processed']} images processed")
            return checkpoint_data
            
        except Exception as e:
            self.logger.error(f"Failed to load checkpoint: {str(e)}")
            raise BatchProcessingError(f"Checkpoint loading failed: {str(e)}") from e
    
    def process_directory(self, 
                         directory: str, 
                         domain: Optional[str] = None,
                         file_patterns: List[str] = None,
                         progress_callback: Optional[Callable] = None) -> BatchResult:
        """
        Process all images in a directory.
        
        Args:
            directory: Directory containing images
            domain: Optional domain specification
            file_patterns: File patterns to match (default: common image formats)
            progress_callback: Optional progress callback
            
        Returns:
            BatchResult with processing summary
        """
        if file_patterns is None:
            file_patterns = ['*.jpg', '*.jpeg', '*.png', '*.webp', '*.bmp']
        
        try:
            directory_path = Path(directory)
            if not directory_path.exists():
                raise BatchProcessingError(f"Directory does not exist: {directory}")
            
            # Find all image files
            image_paths = []
            for pattern in file_patterns:
                image_paths.extend(directory_path.glob(pattern))
                image_paths.extend(directory_path.glob(pattern.upper()))
            
            # Convert to strings and sort
            image_paths = sorted([str(p) for p in image_paths])
            
            if not image_paths:
                raise BatchProcessingError(f"No image files found in {directory}")
            
            self.logger.info(f"Found {len(image_paths)} images in {directory}")
            
            # Process the batch
            return self.process_batch(image_paths, domain, progress_callback)
            
        except Exception as e:
            raise BatchProcessingError(f"Directory processing failed: {str(e)}") from e
    
    def set_rate_limit(self, requests_per_minute: int) -> None:
        """
        Update rate limiting configuration.
        
        Args:
            requests_per_minute: New rate limit
        """
        self.rate_limit = requests_per_minute
        self.min_interval = 60.0 / requests_per_minute
        self.logger.info(f"Rate limit updated to {requests_per_minute} requests/minute")
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get processing statistics.
        
        Returns:
            Dictionary with processing statistics
        """
        return {
            "batch_size": self.batch_size,
            "max_concurrent": self.max_concurrent,
            "rate_limit": self.rate_limit,
            "checkpoint_dir": str(self.checkpoint_dir),
            "progress": self.progress_tracker.get_progress() if self.progress_tracker.is_active else None
        }