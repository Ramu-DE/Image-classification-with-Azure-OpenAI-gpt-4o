"""
Enhanced Image Classification Engine

Core classification logic using Azure OpenAI GPT-4o with enhanced prompting,
domain detection, and confidence scoring.
"""

import base64
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from mimetypes import guess_type

from openai import AzureOpenAI
from PIL import Image

from .config_manager import ConfigurationManager
from .preprocessor import ImagePreprocessor
from .validator import ResultValidator
from ..utils.errors import ClassificationError, ConfigurationError


@dataclass
class ClassificationResult:
    """Result of image classification."""
    image_path: str
    predicted_class: str
    confidence: float
    domain: str
    processing_time: float
    timestamp: datetime
    alternatives: List[tuple[str, float]]
    metadata: Dict[str, Any]
    is_uncertain: bool


class ImageClassifier:
    """
    Enhanced image classification engine with multi-domain support.
    
    Features:
    - Multi-domain classification (flowers, animals, objects)
    - Confidence scoring and uncertainty detection
    - Domain auto-detection
    - Enhanced prompting with few-shot examples
    - Comprehensive error handling
    """
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        """
        Initialize the image classifier.
        
        Args:
            config_path: Path to configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config_manager = ConfigurationManager(config_path)
        self.preprocessor = ImagePreprocessor()
        self.validator = ResultValidator()
        
        # Initialize Azure OpenAI client
        api_settings = self.config_manager.get_api_settings()
        self.client = AzureOpenAI(
            api_key=api_settings["api_key"],
            api_version=api_settings["api_version"],
            azure_endpoint=api_settings["azure_endpoint"]
        )
        self.model = api_settings["model"]
        
        self.logger.info("ImageClassifier initialized successfully")
    
    def classify_image(self, image_path: str, domain: Optional[str] = None) -> ClassificationResult:
        """
        Classify a single image.
        
        Args:
            image_path: Path to the image file
            domain: Optional domain specification (auto-detected if None)
            
        Returns:
            ClassificationResult with prediction and metadata
            
        Raises:
            ClassificationError: If classification fails
        """
        start_time = datetime.now()
        
        try:
            # Preprocess image
            validation_result = self.preprocessor.validate_image(image_path)
            if not validation_result.is_valid:
                raise ClassificationError(f"Image validation failed: {validation_result.errors}")
            
            # Load and encode image
            image = Image.open(image_path)
            image_data = self.preprocessor.convert_to_base64(image)
            
            # Detect domain if not specified
            if domain is None:
                domain = self.detect_domain(image_data)
            
            # Get domain configuration
            domain_config = self.config_manager.load_categories(domain)
            if not domain_config:
                raise ConfigurationError(f"Domain '{domain}' not configured")
            
            # Generate classification prompt
            prompt = self.generate_prompt(domain_config["classes"], domain)
            
            # Call Azure OpenAI API
            response = self._call_api(image_data, prompt)
            
            # Validate and process result
            validation_result = self.validator.validate_result(
                response, domain_config["classes"]
            )
            
            if not validation_result.is_valid:
                raise ClassificationError(f"Result validation failed: {validation_result.errors}")
            
            # Extract confidence and alternatives
            confidence = self.validator.extract_confidence(response)
            alternatives = self.validator.suggest_alternatives(response)
            is_uncertain = self.validator.flag_uncertain(
                confidence, domain_config.get("confidence_threshold", 0.7)
            )
            
            # Calculate processing time
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Create result
            result = ClassificationResult(
                image_path=image_path,
                predicted_class=response.strip().lower(),
                confidence=confidence,
                domain=domain,
                processing_time=processing_time,
                timestamp=start_time,
                alternatives=alternatives,
                metadata=validation_result.metadata,
                is_uncertain=is_uncertain
            )
            
            self.logger.info(f"Successfully classified {image_path}: {result.predicted_class}")
            return result
            
        except Exception as e:
            self.logger.error(f"Classification failed for {image_path}: {str(e)}")
            raise ClassificationError(f"Classification failed: {str(e)}") from e
    
    def detect_domain(self, image_data: str) -> str:
        """
        Automatically detect the appropriate domain for an image.
        
        Args:
            image_data: Base64 encoded image data
            
        Returns:
            Detected domain name
        """
        # Simple domain detection prompt
        domain_prompt = """
        Analyze this image and determine which category it belongs to:
        - flowers: if the image contains flowers or plants
        - animals: if the image contains animals or pets
        - objects: if the image contains everyday objects or items
        
        Respond with only one word: flowers, animals, or objects.
        """
        
        try:
            response = self._call_api(image_data, domain_prompt)
            detected_domain = response.strip().lower()
            
            # Validate detected domain
            available_domains = self.config_manager.get_available_domains()
            if detected_domain in available_domains:
                return detected_domain
            else:
                # Default to flowers if detection fails
                self.logger.warning(f"Unknown domain detected: {detected_domain}, defaulting to 'flowers'")
                return "flowers"
                
        except Exception as e:
            self.logger.warning(f"Domain detection failed: {str(e)}, defaulting to 'flowers'")
            return "flowers"
    
    def generate_prompt(self, categories: List[str], domain: str) -> str:
        """
        Generate an enhanced classification prompt with few-shot examples.
        
        Args:
            categories: List of classification categories
            domain: Domain name for context
            
        Returns:
            Enhanced prompt string
        """
        domain_config = self.config_manager.load_categories(domain)
        
        # Use custom prompt template if available
        if "prompt_template" in domain_config:
            base_prompt = domain_config["prompt_template"].format(classes=categories)
        else:
            base_prompt = f"Analyze the provided image and classify it into one of these {domain} categories: {categories}."
        
        # Add enhanced instructions
        enhanced_prompt = f"""
        {base_prompt}
        
        Instructions:
        1. Look carefully at all visual details in the image
        2. Consider the shape, color, texture, and context
        3. Choose the most appropriate category from the list
        4. If uncertain, choose the closest match
        5. Respond with only the category name (one word)
        6. If you cannot determine the category, respond with 'unknown'
        
        Categories: {', '.join(categories)}
        
        Your response should be exactly one word from the categories above.
        """
        
        return enhanced_prompt
    
    def _call_api(self, image_data: str, prompt: str) -> str:
        """
        Call Azure OpenAI API with image and prompt.
        
        Args:
            image_data: Base64 encoded image data
            prompt: Classification prompt
            
        Returns:
            API response content
            
        Raises:
            ClassificationError: If API call fails
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful assistant specialized in image classification."
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": prompt
                            },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": image_data
                                }
                            }
                        ]
                    }
                ],
                max_tokens=800,
                temperature=0.0,
                top_p=1,
                presence_penalty=1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            raise ClassificationError(f"Azure OpenAI API call failed: {str(e)}") from e