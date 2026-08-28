"""
Configuration settings for the Compressor module.
"""

import os
from dotenv import load_dotenv
from logger_config import logger

# Load environment variables
load_dotenv()

# Azure OpenAI settings
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2025-03-01-preview")
DEFAULT_MODEL = os.getenv("COMPRESSION_MODEL", "o3-mini")
DEPLOYMENT_NAME = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME")  # Defaults to model name if not specified

# MongoDB settings
MONGODB_URI = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
MONGO_USERNAME = os.getenv('MONGO_INITDB_ROOT_USERNAME')
MONGO_PASSWORD = os.getenv('MONGO_INITDB_ROOT_PASSWORD')
DB_NAME = 'stiftungs_sammler'

# Collection names
EXTRACT_RESULTS_COLLECTION = 'extract_results'
PROJECTS_COLLECTION = 'summaries'
BATCH_JOBS_COLLECTION = 'batch_jobs'
BATCH_ITEMS_COLLECTION = 'batch_items'

# Processing settings
TOKEN_CUTOFF = int(os.getenv('COMPRESSOR_TOKEN_CUTOFF', '1000'))
DEFAULT_BATCH_SIZE = 5
BATCH_POLL_INTERVAL = int(os.getenv('BATCH_POLL_INTERVAL_SECONDS', '30'))
