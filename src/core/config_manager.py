"""
Configuration Management Module

Handles loading, validation, and management of system configurations
including domain definitions, API settings, and processing parameters.
"""

import os
import yaml
import logging
from typing import Dict, List, Any, Optional
from pathlib import Path

from ..utils.errors import ConfigurationError


class ConfigurationManager:
    """
    Centralized configuration management for the image classification pipeline.
    
    Features:
    - YAML-based configuration files
    - Domain-specific settings
    - Hot-reload capability
    - Configuration validation
    - Environment-specific overrides
    """
    
    def __init__(self, config_path: str = "config/settings.yaml"):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to main configuration file
        """
        self.logger = logging.getLogger(__name__)
        self.config_path = Path(config_path)
        self.config_dir = self.config_path.parent
        
        # Cache for loaded configurations
        self._config_cache = {}
        self._domains_cache = {}
        
        # Load main configuration
        self._load_main_config()
        self.logger.info("ConfigurationManager initialized")
    
    def _load_main_config(self) -> None:
        """Load the main configuration file."""
        try:
            if not self.config_path.exists():
                self.logger.warning(f"Config file not found: {self.config_path}, using defaults")
                self._config_cache = self._get_default_config()
                return
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config_cache = yaml.safe_load(f)
            
            self.logger.info(f"Loaded configuration from {self.config_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to load configuration: {str(e)}")
            raise ConfigurationError(f"Configuration loading failed: {str(e)}") from e
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration when config file is missing."""
        return {
            "api": {
                "api_key": os.getenv("AZURE_OPENAI_API_KEY", ""),
                "azure_endpoint": os.getenv("AZURE_OPENAI_ENDPOINT", ""),
                "api_version": "2024-10-21",
                "model": "gpt-4o",
                "rate_limit": 60,
                "timeout": 30,
                "max_retries": 3
            },
            "batch": {
                "default_size": 10,
                "checkpoint_interval": 100,
                "max_concurrent": 5
            },
            "monitoring": {
                "enable_metrics": True,
                "alert_thresholds": {
                    "accuracy": 0.8,
                    "response_time": 5.0,
                    "error_rate": 0.1
                }
            },
            "preprocessing": {
                "max_file_size": 20971520,  # 20MB
                "max_dimensions": [4096, 4096],
                "default_resize": [1024, 1024],
                "supported_formats": [".jpg", ".jpeg", ".png", ".webp", ".bmp"]
            }
        }
    
    def load_categories(self, domain: str) -> Dict[str, Any]:
        """
        Load classification categories for a specific domain.
        
        Args:
            domain: Domain name (e.g., 'flowers', 'animals')
            
        Returns:
            Domain configuration dictionary
            
        Raises:
            ConfigurationError: If domain configuration is invalid
        """
        if domain in self._domains_cache:
            return self._domains_cache[domain]
        
        try:
            domains_file = self.config_dir / "domains.yaml"
            
            if not domains_file.exists():
                # Create default domains configuration
                self._create_default_domains_config(domains_file)
            
            with open(domains_file, 'r', encoding='utf-8') as f:
                domains_config = yaml.safe_load(f)
            
            if domain not in domains_config:
                raise ConfigurationError(f"Domain '{domain}' not found in configuration")
            
            domain_config = domains_config[domain]
            
            # Validate domain configuration
            self._validate_domain_config(domain, domain_config)
            
            # Cache the configuration
            self._domains_cache[domain] = domain_config
            
            self.logger.debug(f"Loaded domain configuration for '{domain}'")
            return domain_config
            
        except Exception as e:
            raise ConfigurationError(f"Failed to load domain '{domain}': {str(e)}") from e
    
    def _create_default_domains_config(self, domains_file: Path) -> None:
        """Create default domains configuration file."""
        default_domains = {
            "flowers": {
                "classes": ["dandelion", "rose", "sunflower", "daisy"],
                "prompt_template": "Analyze this flower image and classify it into one of: {classes}",
                "confidence_threshold": 0.7,
                "max_retries": 3,
                "description": "Flower classification domain"
            },
            "animals": {
                "classes": ["cat", "dog", "bird", "fish", "horse"],
                "prompt_template": "Identify the animal in this image from: {classes}",
                "confidence_threshold": 0.8,
                "max_retries": 3,
                "description": "Animal classification domain"
            },
            "objects": {
                "classes": ["car", "bicycle", "chair", "table", "book"],
                "prompt_template": "Classify this object image into one of: {classes}",
                "confidence_threshold": 0.75,
                "max_retries": 3,
                "description": "Common objects classification domain"
            }
        }
        
        try:
            # Ensure config directory exists
            domains_file.parent.mkdir(parents=True, exist_ok=True)
            
            with open(domains_file, 'w', encoding='utf-8') as f:
                yaml.dump(default_domains, f, default_flow_style=False, indent=2)
            
            self.logger.info(f"Created default domains configuration: {domains_file}")
            
        except Exception as e:
            self.logger.error(f"Failed to create default domains config: {str(e)}")
    
    def _validate_domain_config(self, domain: str, config: Dict[str, Any]) -> None:
        """
        Validate domain configuration.
        
        Args:
            domain: Domain name
            config: Domain configuration dictionary
            
        Raises:
            ConfigurationError: If configuration is invalid
        """
        required_fields = ["classes"]
        
        for field in required_fields:
            if field not in config:
                raise ConfigurationError(f"Domain '{domain}' missing required field: {field}")
        
        # Validate classes
        classes = config["classes"]
        if not isinstance(classes, list) or len(classes) == 0:
            raise ConfigurationError(f"Domain '{domain}' must have at least one class")
        
        # Validate confidence threshold
        if "confidence_threshold" in config:
            threshold = config["confidence_threshold"]
            if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1:
                raise ConfigurationError(f"Domain '{domain}' confidence_threshold must be between 0 and 1")
        
        # Validate max_retries
        if "max_retries" in config:
            retries = config["max_retries"]
            if not isinstance(retries, int) or retries < 0:
                raise ConfigurationError(f"Domain '{domain}' max_retries must be a non-negative integer")
    
    def get_api_settings(self) -> Dict[str, str]:
        """
        Get API configuration settings.
        
        Returns:
            Dictionary containing API settings
        """
        api_config = self._config_cache.get("api", {})
        
        # Override with environment variables if available
        return {
            "api_key": os.getenv("AZURE_OPENAI_API_KEY", api_config.get("api_key", "")),
            "azure_endpoint": os.getenv("AZURE_OPENAI_ENDPOINT", api_config.get("azure_endpoint", "")),
            "api_version": api_config.get("api_version", "2024-10-21"),
            "model": api_config.get("model", "gpt-4o"),
            "rate_limit": api_config.get("rate_limit", 60),
            "timeout": api_config.get("timeout", 30),
            "max_retries": api_config.get("max_retries", 3)
        }
    
    def get_processing_settings(self) -> Dict[str, Any]:
        """
        Get processing configuration settings.
        
        Returns:
            Dictionary containing processing settings
        """
        return {
            "batch": self._config_cache.get("batch", {}),
            "preprocessing": self._config_cache.get("preprocessing", {}),
            "monitoring": self._config_cache.get("monitoring", {})
        }
    
    def get_available_domains(self) -> List[str]:
        """
        Get list of available domains.
        
        Returns:
            List of domain names
        """
        try:
            domains_file = self.config_dir / "domains.yaml"
            
            if not domains_file.exists():
                return ["flowers"]  # Default domain
            
            with open(domains_file, 'r', encoding='utf-8') as f:
                domains_config = yaml.safe_load(f)
            
            return list(domains_config.keys())
            
        except Exception as e:
            self.logger.error(f"Failed to get available domains: {str(e)}")
            return ["flowers"]
    
    def validate_configuration(self) -> bool:
        """
        Validate the complete configuration.
        
        Returns:
            True if configuration is valid, False otherwise
        """
        try:
            # Validate API settings
            api_settings = self.get_api_settings()
            required_api_fields = ["api_key", "azure_endpoint"]
            
            for field in required_api_fields:
                if not api_settings.get(field):
                    self.logger.error(f"Missing required API setting: {field}")
                    return False
            
            # Validate domains
            domains = self.get_available_domains()
            for domain in domains:
                try:
                    self.load_categories(domain)
                except ConfigurationError as e:
                    self.logger.error(f"Invalid domain configuration '{domain}': {str(e)}")
                    return False
            
            self.logger.info("Configuration validation passed")
            return True
            
        except Exception as e:
            self.logger.error(f"Configuration validation failed: {str(e)}")
            return False
    
    def update_category(self, domain: str, categories: List[str]) -> None:
        """
        Update categories for a domain.
        
        Args:
            domain: Domain name
            categories: List of category names
            
        Raises:
            ConfigurationError: If update fails
        """
        try:
            domains_file = self.config_dir / "domains.yaml"
            
            # Load current configuration
            if domains_file.exists():
                with open(domains_file, 'r', encoding='utf-8') as f:
                    domains_config = yaml.safe_load(f)
            else:
                domains_config = {}
            
            # Update domain categories
            if domain not in domains_config:
                domains_config[domain] = {
                    "classes": categories,
                    "confidence_threshold": 0.7,
                    "max_retries": 3
                }
            else:
                domains_config[domain]["classes"] = categories
            
            # Save updated configuration
            with open(domains_file, 'w', encoding='utf-8') as f:
                yaml.dump(domains_config, f, default_flow_style=False, indent=2)
            
            # Clear cache to force reload
            if domain in self._domains_cache:
                del self._domains_cache[domain]
            
            self.logger.info(f"Updated categories for domain '{domain}': {categories}")
            
        except Exception as e:
            raise ConfigurationError(f"Failed to update domain '{domain}': {str(e)}") from e
    
    def reload_configuration(self) -> None:
        """Reload configuration from files."""
        try:
            # Clear caches
            self._config_cache.clear()
            self._domains_cache.clear()
            
            # Reload main configuration
            self._load_main_config()
            
            self.logger.info("Configuration reloaded successfully")
            
        except Exception as e:
            self.logger.error(f"Failed to reload configuration: {str(e)}")
            raise ConfigurationError(f"Configuration reload failed: {str(e)}") from e