"""
Result Validation Module

Validates, post-processes, and enriches classification results with
confidence scoring, uncertainty detection, and alternative suggestions.
"""

import re
import logging
from typing import Dict, List, Any, Tuple
from dataclasses import dataclass

from ..utils.errors import ValidationError


@dataclass
class ValidationResult:
    """Result of classification validation."""
    is_valid: bool
    errors: List[str]
    warnings: List[str]
    metadata: Dict[str, Any]


class ResultValidator:
    """
    Result validation and post-processing component.
    
    Features:
    - Category name matching and normalization
    - Confidence score extraction
    - Uncertainty flagging
    - Alternative suggestion generation
    - Structured output formatting
    """
    
    def __init__(self):
        """Initialize the result validator."""
        self.logger = logging.getLogger(__name__)
        self.logger.info("ResultValidator initialized")
    
    def validate_result(self, result: str, categories: List[str]) -> ValidationResult:
        """
        Validate classification result against expected categories.
        
        Args:
            result: Raw classification result from API
            categories: List of valid categories
            
        Returns:
            ValidationResult with validation status and metadata
        """
        errors = []
        warnings = []
        metadata = {}
        
        try:
            if not result or not isinstance(result, str):
                errors.append("Empty or invalid result")
                return ValidationResult(False, errors, warnings, metadata)
            
            # Clean and normalize result
            cleaned_result = self._clean_result(result)
            metadata['original_result'] = result
            metadata['cleaned_result'] = cleaned_result
            
            # Check if result matches any category
            normalized_categories = [cat.lower().strip() for cat in categories]
            
            if cleaned_result.lower() not in normalized_categories and cleaned_result.lower() != 'unknown':
                # Try fuzzy matching
                best_match = self._find_best_match(cleaned_result, categories)
                if best_match:
                    warnings.append(f"Fuzzy matched '{cleaned_result}' to '{best_match}'")
                    metadata['fuzzy_match'] = best_match
                else:
                    errors.append(f"Result '{cleaned_result}' not in valid categories: {categories}")
            
            # Extract additional information from result
            confidence_info = self._extract_confidence_info(result)
            if confidence_info:
                metadata['confidence_info'] = confidence_info
            
            is_valid = len(errors) == 0
            
            if is_valid:
                self.logger.debug(f"Result validation passed: {cleaned_result}")
            else:
                self.logger.warning(f"Result validation failed: {result}, errors: {errors}")
            
            return ValidationResult(is_valid, errors, warnings, metadata)
            
        except Exception as e:
            errors.append(f"Validation error: {str(e)}")
            return ValidationResult(False, errors, warnings, metadata)
    
    def _clean_result(self, result: str) -> str:
        """
        Clean and normalize the classification result.
        
        Args:
            result: Raw result string
            
        Returns:
            Cleaned result string
        """
        # Remove extra whitespace and newlines
        cleaned = result.strip()
        
        # Remove common prefixes/suffixes
        prefixes_to_remove = [
            "the answer is", "i think it's", "this is a", "this appears to be",
            "the image shows", "i can see", "it looks like", "this looks like"
        ]
        
        for prefix in prefixes_to_remove:
            if cleaned.lower().startswith(prefix):
                cleaned = cleaned[len(prefix):].strip()
        
        # Remove punctuation at the end
        cleaned = re.sub(r'[.!?]+$', '', cleaned)
        
        # Take only the first word if multiple words
        words = cleaned.split()
        if words:
            cleaned = words[0].lower()
        
        return cleaned
    
    def _find_best_match(self, result: str, categories: List[str]) -> str:
        """
        Find the best matching category using fuzzy matching.
        
        Args:
            result: Classification result
            categories: List of valid categories
            
        Returns:
            Best matching category or None
        """
        result_lower = result.lower()
        
        # Exact substring matching
        for category in categories:
            if result_lower in category.lower() or category.lower() in result_lower:
                return category
        
        # Levenshtein distance-based matching
        best_match = None
        min_distance = float('inf')
        
        for category in categories:
            distance = self._levenshtein_distance(result_lower, category.lower())
            if distance < min_distance and distance <= 2:  # Allow up to 2 character differences
                min_distance = distance
                best_match = category
        
        return best_match
    
    def _levenshtein_distance(self, s1: str, s2: str) -> int:
        """
        Calculate Levenshtein distance between two strings.
        
        Args:
            s1: First string
            s2: Second string
            
        Returns:
            Levenshtein distance
        """
        if len(s1) < len(s2):
            return self._levenshtein_distance(s2, s1)
        
        if len(s2) == 0:
            return len(s1)
        
        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        
        return previous_row[-1]
    
    def _extract_confidence_info(self, result: str) -> Dict[str, Any]:
        """
        Extract confidence-related information from the result.
        
        Args:
            result: Raw result string
            
        Returns:
            Dictionary with confidence information
        """
        confidence_info = {}
        
        # Look for confidence indicators in the text
        confidence_patterns = [
            r'confidence[:\s]+(\d+(?:\.\d+)?)[%]?',
            r'certainty[:\s]+(\d+(?:\.\d+)?)[%]?',
            r'probability[:\s]+(\d+(?:\.\d+)?)[%]?',
            r'(\d+(?:\.\d+)?)[%]\s*confident',
            r'(\d+(?:\.\d+)?)[%]\s*certain'
        ]
        
        for pattern in confidence_patterns:
            match = re.search(pattern, result.lower())
            if match:
                confidence_value = float(match.group(1))
                if confidence_value > 1:  # Assume percentage
                    confidence_value /= 100
                confidence_info['extracted_confidence'] = confidence_value
                break
        
        # Look for uncertainty indicators
        uncertainty_indicators = [
            'maybe', 'possibly', 'might be', 'could be', 'appears to be',
            'seems like', 'looks like', 'probably', 'likely', 'uncertain',
            'not sure', 'difficult to tell', 'hard to say'
        ]
        
        for indicator in uncertainty_indicators:
            if indicator in result.lower():
                confidence_info['uncertainty_detected'] = True
                confidence_info['uncertainty_indicator'] = indicator
                break
        
        return confidence_info
    
    def extract_confidence(self, result: str) -> float:
        """
        Extract confidence score from classification result.
        
        Args:
            result: Classification result string
            
        Returns:
            Confidence score between 0 and 1
        """
        try:
            # First try to extract explicit confidence from text
            confidence_info = self._extract_confidence_info(result)
            
            if 'extracted_confidence' in confidence_info:
                return confidence_info['extracted_confidence']
            
            # If uncertainty is detected, return lower confidence
            if confidence_info.get('uncertainty_detected', False):
                return 0.6
            
            # Default confidence based on result characteristics
            cleaned_result = self._clean_result(result)
            
            # Higher confidence for single word answers
            if len(cleaned_result.split()) == 1:
                return 0.85
            
            # Lower confidence for longer, more complex answers
            if len(result) > 50:
                return 0.7
            
            # Default confidence
            return 0.8
            
        except Exception as e:
            self.logger.warning(f"Failed to extract confidence: {str(e)}")
            return 0.5  # Default low confidence
    
    def flag_uncertain(self, confidence: float, threshold: float) -> bool:
        """
        Flag predictions as uncertain based on confidence threshold.
        
        Args:
            confidence: Confidence score (0-1)
            threshold: Uncertainty threshold (0-1)
            
        Returns:
            True if prediction is uncertain, False otherwise
        """
        return confidence < threshold
    
    def suggest_alternatives(self, result: str) -> List[Tuple[str, float]]:
        """
        Suggest alternative classifications from the result.
        
        Args:
            result: Classification result string
            
        Returns:
            List of (alternative, confidence) tuples
        """
        alternatives = []
        
        try:
            # Look for multiple options in the result
            option_patterns = [
                r'(?:or|alternatively|could be|might be)\s+(\w+)',
                r'(?:between|either)\s+(\w+)\s+(?:and|or)\s+(\w+)',
                r'(\w+)\s*[,/]\s*(\w+)'
            ]
            
            for pattern in option_patterns:
                matches = re.findall(pattern, result.lower())
                for match in matches:
                    if isinstance(match, tuple):
                        for alt in match:
                            if alt and len(alt) > 2:
                                alternatives.append((alt, 0.3))
                    else:
                        if match and len(match) > 2:
                            alternatives.append((match, 0.3))
            
            # Remove duplicates and sort by confidence
            seen = set()
            unique_alternatives = []
            for alt, conf in alternatives:
                if alt not in seen:
                    seen.add(alt)
                    unique_alternatives.append((alt, conf))
            
            return sorted(unique_alternatives, key=lambda x: x[1], reverse=True)[:3]
            
        except Exception as e:
            self.logger.warning(f"Failed to suggest alternatives: {str(e)}")
            return []
    
    def format_output(self, result: Any) -> Dict[str, Any]:
        """
        Format classification result into structured output.
        
        Args:
            result: ClassificationResult object
            
        Returns:
            Formatted dictionary
        """
        try:
            return {
                'prediction': {
                    'class': result.predicted_class,
                    'confidence': result.confidence,
                    'domain': result.domain,
                    'is_uncertain': result.is_uncertain
                },
                'alternatives': [
                    {'class': alt[0], 'confidence': alt[1]} 
                    for alt in result.alternatives
                ],
                'metadata': {
                    'image_path': result.image_path,
                    'processing_time': result.processing_time,
                    'timestamp': result.timestamp.isoformat(),
                    **result.metadata
                }
            }
            
        except Exception as e:
            self.logger.error(f"Failed to format output: {str(e)}")
            return {'error': f'Output formatting failed: {str(e)}'}
    
    def validate_batch_results(self, results: List[Any]) -> Dict[str, Any]:
        """
        Validate a batch of classification results.
        
        Args:
            results: List of ClassificationResult objects
            
        Returns:
            Batch validation summary
        """
        summary = {
            'total_results': len(results),
            'valid_results': 0,
            'uncertain_results': 0,
            'error_results': 0,
            'average_confidence': 0.0,
            'domain_distribution': {},
            'class_distribution': {}
        }
        
        try:
            total_confidence = 0.0
            
            for result in results:
                if hasattr(result, 'predicted_class'):
                    summary['valid_results'] += 1
                    total_confidence += result.confidence
                    
                    if result.is_uncertain:
                        summary['uncertain_results'] += 1
                    
                    # Track domain distribution
                    domain = result.domain
                    summary['domain_distribution'][domain] = summary['domain_distribution'].get(domain, 0) + 1
                    
                    # Track class distribution
                    pred_class = result.predicted_class
                    summary['class_distribution'][pred_class] = summary['class_distribution'].get(pred_class, 0) + 1
                else:
                    summary['error_results'] += 1
            
            # Calculate average confidence
            if summary['valid_results'] > 0:
                summary['average_confidence'] = total_confidence / summary['valid_results']
            
            self.logger.info(f"Batch validation completed: {summary['valid_results']}/{summary['total_results']} valid")
            
        except Exception as e:
            self.logger.error(f"Batch validation failed: {str(e)}")
            summary['validation_error'] = str(e)
        
        return summary