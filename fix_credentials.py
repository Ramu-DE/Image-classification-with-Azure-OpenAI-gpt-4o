import os
from dotenv import load_dotenv

# Load environment variables from azure.env
load_dotenv("azure.env")

# Set environment variables for the session
aoai_key = os.getenv("api_key")
aoai_endpoint = os.getenv("azure_endpoint")

if aoai_key and aoai_endpoint:
    os.environ["AZURE_OPENAI_API_KEY"] = aoai_key
    os.environ["AZURE_OPENAI_ENDPOINT"] = aoai_endpoint
    print("Credentials loaded successfully!")
    print(f"API Key: {'*' * 20}...{aoai_key[-4:]}")
    print(f"Endpoint: {aoai_endpoint}")
else:
    print("Failed to load credentials from azure.env")