# Deployment Guide - Enhanced Image Classification Pipeline

## 🚀 Quick Deployment

### Prerequisites
- Python 3.8+
- Azure OpenAI API access with GPT-4o model
- Git (for cloning the repository)

### 1. Clone Repository
```bash
git clone https://github.com/Ramu-DE/Image-classification.git
cd Image-classification
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure Azure OpenAI
Create `azure.env` file with your credentials:
```bash
cp azure.env.example azure.env
# Edit azure.env with your actual credentials
```

Required environment variables:
```env
api_key=your_azure_openai_api_key
azure_endpoint=https://your-resource.openai.azure.com/
```

### 4. Quick Test
```bash
python quick_start.py
```

## 📁 File Structure Overview

### Core Files (Required)
```
├── src/                           # Main source code
│   ├── core/                      # Core classification components
│   ├── batch/                     # Batch processing
│   └── utils/                     # Utilities and helpers
├── config/                        # Configuration files
├── examples/                      # Usage examples
├── tests/                         # Test suite
├── flowers_images/                # Original dataset (40 images)
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
├── README.md                      # Main documentation
└── azure.env                      # Azure credentials (create this)
```

### Optional Files
```
├── ENHANCEMENT_SUMMARY.md         # Detailed enhancement overview
├── DEPLOYMENT_GUIDE.md           # This deployment guide
├── quick_start.py                # Quick start script
├── Image classification...ipynb   # Original notebook
└── flowers_images.zip            # Compressed dataset
```

## 🔧 Configuration

### Domain Configuration (config/domains.yaml)
The system supports 5 pre-configured domains:
- **flowers**: dandelion, rose, sunflower, daisy
- **animals**: cat, dog, bird, fish, horse
- **objects**: car, bicycle, chair, table, book
- **food**: pizza, burger, salad, pasta, dessert
- **vehicles**: car, truck, motorcycle, bus, airplane

### System Settings (config/settings.yaml)
Key configuration options:
- API rate limits and timeouts
- Batch processing settings
- Logging configuration
- Performance monitoring

## 🧪 Testing

### Run All Tests
```bash
pytest tests/
```

### Run Specific Test Categories
```bash
# Unit tests only
pytest tests/test_basic_functionality.py

# Property-based tests (if implemented)
pytest tests/property/ -v

# Performance benchmarks
pytest tests/performance/ --benchmark-only
```

## 📊 Usage Examples

### 1. Single Image Classification
```python
from src.core.classifier import ImageClassifier

# Initialize classifier
classifier = ImageClassifier()

# Classify with automatic domain detection
result = classifier.classify_image("path/to/image.jpg")
print(f"Class: {result.predicted_class}")
print(f"Confidence: {result.confidence}")
print(f"Domain: {result.domain}")

# Classify with specific domain
result = classifier.classify_image("path/to/flower.jpg", domain="flowers")
```

### 2. Batch Processing
```python
from src.batch.processor import BatchProcessor

# Initialize batch processor
processor = BatchProcessor(
    batch_size=10,
    rate_limit=30  # requests per minute
)

# Process directory of images
results = processor.process_directory("path/to/images/")

# Export results
processor.export_results(results, format="json", output="results.json")
```

### 3. Custom Domain
Add to `config/domains.yaml`:
```yaml
custom_domain:
  classes: [class1, class2, class3]
  prompt_template: "Classify this image into: {classes}"
  confidence_threshold: 0.8
  max_retries: 3
```

## 🔍 Troubleshooting

### Common Issues

#### 1. Azure OpenAI Authentication Error
```
Error: Azure OpenAI API call failed
```
**Solution**: Check your `azure.env` file credentials

#### 2. Import Errors
```
ImportError: No module named 'src.core'
```
**Solution**: Ensure you're running from the project root directory

#### 3. Image Not Found
```
Error: Image file does not exist
```
**Solution**: Check file paths and ensure images exist

#### 4. Rate Limiting
```
Error: Rate limit exceeded
```
**Solution**: Reduce batch size or increase rate limit delays in config

### Performance Optimization

#### For Large Datasets
1. **Increase batch size**: Edit `config/settings.yaml`
2. **Enable checkpointing**: Saves progress for large batches
3. **Adjust rate limits**: Balance speed vs API limits

#### For Better Accuracy
1. **Customize prompts**: Edit domain-specific templates
2. **Adjust confidence thresholds**: Fine-tune per domain
3. **Add domain-specific examples**: Enhance prompt templates

## 📈 Monitoring

### Built-in Metrics
- Classification accuracy by domain
- Processing times and throughput
- API usage and costs
- Error rates and patterns

### Logging
Logs are written to:
- Console (configurable level)
- File logs (if enabled)
- Performance metrics (if monitoring enabled)

## 🔄 Upgrading from Original Notebook

### Migration Steps
1. **Backup original work**: Save your notebook and results
2. **Install enhanced system**: Follow deployment steps above
3. **Test compatibility**: Run with original flower dataset
4. **Migrate custom code**: Adapt any custom modifications
5. **Validate results**: Ensure accuracy is maintained

### Compatibility Notes
- **100% backward compatible** with original flower classification
- **Same accuracy**: 97% on original 40-image dataset
- **Same model**: Azure OpenAI GPT-4o
- **Enhanced features**: Additional domains and capabilities

## 🚀 Production Deployment

### Recommended Setup
1. **Virtual Environment**: Use isolated Python environment
2. **Environment Variables**: Store credentials securely
3. **Monitoring**: Enable performance tracking
4. **Logging**: Configure appropriate log levels
5. **Error Handling**: Review error handling configuration

### Scaling Considerations
- **API Limits**: Monitor Azure OpenAI usage quotas
- **Batch Sizes**: Optimize for your use case
- **Parallel Processing**: Consider multiple workers for large datasets
- **Caching**: Implement result caching for repeated classifications

## 📞 Support

### Getting Help
1. **Check Documentation**: README.md and this guide
2. **Review Examples**: See `examples/` directory
3. **Run Tests**: Validate your setup with test suite
4. **Check Issues**: GitHub repository issues section

### Reporting Issues
When reporting issues, include:
- Python version and OS
- Error messages and stack traces
- Configuration files (without credentials)
- Steps to reproduce the issue

---

**Ready to classify images at scale! 🎯**