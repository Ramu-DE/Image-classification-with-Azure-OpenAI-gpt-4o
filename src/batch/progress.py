"""
Progress Tracking Module

Provides progress tracking capabilities for batch processing operations
with ETA calculations and status reporting.
"""

import time
import logging
from typing import Dict, Any, Optional
from datetime import datetime, timedelta


class ProgressTracker:
    """
    Progress tracking component for batch operations.
    
    Features:
    - Real-time progress calculation
    - ETA estimation based on processing speed
    - Throughput monitoring
    - Status reporting
    """
    
    def __init__(self):
        """Initialize progress tracker."""
        self.logger = logging.getLogger(__name__)
        self.reset()
    
    def reset(self) -> None:
        """Reset all tracking variables."""
        self.total_items = 0
        self.completed_items = 0
        self.start_time = None
        self.last_update_time = None
        self.is_active = False
        self.processing_times = []
        self.max_history = 100  # Keep last 100 processing times for ETA calculation
    
    def start(self, total_items: int) -> None:
        """
        Start progress tracking.
        
        Args:
            total_items: Total number of items to process
        """
        self.reset()
        self.total_items = total_items
        self.start_time = time.time()
        self.last_update_time = self.start_time
        self.is_active = True
        
        self.logger.info(f"Progress tracking started: {total_items} items")
    
    def update(self, items_completed: int = 1) -> None:
        """
        Update progress with completed items.
        
        Args:
            items_completed: Number of items completed since last update
        """
        if not self.is_active:
            return
        
        current_time = time.time()
        
        # Update counters
        self.completed_items += items_completed
        
        # Calculate processing time for this batch
        if self.last_update_time:
            batch_time = current_time - self.last_update_time
            self.processing_times.append(batch_time / items_completed)
            
            # Keep only recent processing times
            if len(self.processing_times) > self.max_history:
                self.processing_times = self.processing_times[-self.max_history:]
        
        self.last_update_time = current_time
    
    def get_progress(self) -> Dict[str, Any]:
        """
        Get current progress information.
        
        Returns:
            Dictionary with progress details
        """
        if not self.is_active:
            return {
                "active": False,
                "total": 0,
                "completed": 0,
                "percentage": 0.0,
                "eta": "N/A",
                "elapsed": "N/A",
                "throughput": 0.0
            }
        
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        # Calculate percentage
        percentage = (self.completed_items / self.total_items * 100) if self.total_items > 0 else 0
        
        # Calculate ETA
        eta_str = self._calculate_eta(current_time)
        
        # Calculate throughput (items per second)
        throughput = self.completed_items / elapsed_time if elapsed_time > 0 else 0
        
        # Format elapsed time
        elapsed_str = self._format_duration(elapsed_time)
        
        return {
            "active": True,
            "total": self.total_items,
            "completed": self.completed_items,
            "remaining": self.total_items - self.completed_items,
            "percentage": percentage,
            "eta": eta_str,
            "elapsed": elapsed_str,
            "throughput": throughput,
            "avg_processing_time": self._get_average_processing_time()
        }
    
    def _calculate_eta(self, current_time: float) -> str:
        """
        Calculate estimated time of arrival.
        
        Args:
            current_time: Current timestamp
            
        Returns:
            Formatted ETA string
        """
        if self.completed_items == 0:
            return "Calculating..."
        
        remaining_items = self.total_items - self.completed_items
        
        if remaining_items <= 0:
            return "Complete"
        
        # Use recent processing times for more accurate ETA
        if self.processing_times:
            avg_time_per_item = sum(self.processing_times) / len(self.processing_times)
        else:
            # Fallback to overall average
            elapsed_time = current_time - self.start_time
            avg_time_per_item = elapsed_time / self.completed_items
        
        estimated_remaining_time = remaining_items * avg_time_per_item
        
        return self._format_duration(estimated_remaining_time)
    
    def _get_average_processing_time(self) -> float:
        """
        Get average processing time per item.
        
        Returns:
            Average processing time in seconds
        """
        if self.processing_times:
            return sum(self.processing_times) / len(self.processing_times)
        elif self.completed_items > 0 and self.start_time:
            elapsed_time = time.time() - self.start_time
            return elapsed_time / self.completed_items
        else:
            return 0.0
    
    def _format_duration(self, seconds: float) -> str:
        """
        Format duration in human-readable format.
        
        Args:
            seconds: Duration in seconds
            
        Returns:
            Formatted duration string
        """
        if seconds < 0:
            return "N/A"
        
        if seconds < 60:
            return f"{seconds:.1f}s"
        elif seconds < 3600:
            minutes = int(seconds // 60)
            secs = int(seconds % 60)
            return f"{minutes}m {secs}s"
        else:
            hours = int(seconds // 3600)
            minutes = int((seconds % 3600) // 60)
            return f"{hours}h {minutes}m"
    
    def finish(self) -> Dict[str, Any]:
        """
        Mark progress as finished and return final statistics.
        
        Returns:
            Final progress statistics
        """
        if not self.is_active:
            return {}
        
        final_progress = self.get_progress()
        final_progress["status"] = "completed"
        
        self.is_active = False
        
        self.logger.info(f"Progress tracking finished: {self.completed_items}/{self.total_items} items "
                        f"in {final_progress['elapsed']}")
        
        return final_progress
    
    def get_status_message(self) -> str:
        """
        Get a formatted status message.
        
        Returns:
            Human-readable status message
        """
        if not self.is_active:
            return "Progress tracking inactive"
        
        progress = self.get_progress()
        
        return (f"Progress: {progress['completed']}/{progress['total']} "
                f"({progress['percentage']:.1f}%) - "
                f"ETA: {progress['eta']} - "
                f"Speed: {progress['throughput']:.1f} items/s")
    
    def is_complete(self) -> bool:
        """
        Check if processing is complete.
        
        Returns:
            True if all items are processed
        """
        return self.is_active and self.completed_items >= self.total_items
    
    def get_performance_metrics(self) -> Dict[str, Any]:
        """
        Get detailed performance metrics.
        
        Returns:
            Dictionary with performance metrics
        """
        if not self.is_active:
            return {}
        
        current_time = time.time()
        elapsed_time = current_time - self.start_time
        
        metrics = {
            "total_elapsed_time": elapsed_time,
            "items_processed": self.completed_items,
            "items_remaining": self.total_items - self.completed_items,
            "overall_throughput": self.completed_items / elapsed_time if elapsed_time > 0 else 0,
            "recent_throughput": 1 / self._get_average_processing_time() if self._get_average_processing_time() > 0 else 0,
            "processing_time_variance": self._calculate_processing_time_variance(),
            "estimated_completion": datetime.now() + timedelta(seconds=self._get_eta_seconds())
        }
        
        return metrics
    
    def _calculate_processing_time_variance(self) -> float:
        """
        Calculate variance in processing times.
        
        Returns:
            Variance in processing times
        """
        if len(self.processing_times) < 2:
            return 0.0
        
        mean_time = sum(self.processing_times) / len(self.processing_times)
        variance = sum((t - mean_time) ** 2 for t in self.processing_times) / len(self.processing_times)
        
        return variance
    
    def _get_eta_seconds(self) -> float:
        """
        Get ETA in seconds.
        
        Returns:
            ETA in seconds
        """
        if self.completed_items == 0:
            return 0.0
        
        remaining_items = self.total_items - self.completed_items
        
        if remaining_items <= 0:
            return 0.0
        
        avg_time_per_item = self._get_average_processing_time()
        return remaining_items * avg_time_per_item