#!/usr/bin/env python3
"""
Quick Start Script for Enhanced Image Classification Pipeline

This script provides a simple way to test the enhanced image classification system
with the original flower dataset and demonstrates the new multi-domain capabilities.
"""

import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    """Quick start demonstration."""
    
    print("🌸 Enhanced Image Classification Pipeline - Quick Start")
    print("=" * 60)
    
    try:
        # Check if Azure credentials are configured
        if not os.path.exists("azure.env"):
            print("❌ Azure credentials not found!")
            print("Please create 'azure.env' file with your Azure OpenAI credentials:")
            print("   api_key=your_api_key_here")
            print("   azure_endpoint=your_endpoint_here")
            return
        
        # Import after path setup
        from core.classifier import ImageClassifier
        
        print("✅ Initializing classifier...")
        classifier = ImageClassifier()
        
        # Test with original flower dataset
        test_image = "flowers_images/class1/dandelion (1).jpg"
        
        if Path(test_image).exists():
            print(f"🔍 Testing with: {test_image}")
            
            # Test original flower classification
            result = classifier.classify_image(test_image, domain="flowers")
            
            print("\n📊 Classification Results:")
            print(f"   Predicted Class: {result.predicted_class}")
            print(f"   Confidence: {result.confidence:.2f}")
            print(f"   Domain: {result.domain}")
            print(f"   Processing Time: {result.processing_time:.2f}s")
            print(f"   Uncertain: {result.is_uncertain}")
            
            # Test automatic domain detection
            print("\n🤖 Testing automatic domain detection...")
            auto_result = classifier.classify_image(test_image)
            print(f"   Auto-detected domain: {auto_result.domain}")
            
            print("\n✅ Quick start completed successfully!")
            print("\n🚀 Next Steps:")
            print("   1. Try batch processing: python examples/batch_processing.py")
            print("   2. Test other domains by adding animal/object images")
            print("   3. Customize domains in config/domains.yaml")
            print("   4. Run comprehensive tests: pytest tests/")
            
        else:
            print(f"❌ Test image not found: {test_image}")
            print("Please ensure the flowers_images directory contains the original dataset")
            
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Please install required dependencies: pip install -r requirements.txt")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        print("Please check your Azure OpenAI configuration and try again")


if __name__ == "__main__":
    main()