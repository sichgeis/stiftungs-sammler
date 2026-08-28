"""
Batch manager for the Compressor module.
Handles all batch operations with Azure OpenAI API.
"""

import uuid
import time
import json
import os
import tempfile
from openai import AzureOpenAI

from .config import (
    AZURE_ENDPOINT, AZURE_API_KEY, AZURE_API_VERSION,
    DEFAULT_MODEL, DEPLOYMENT_NAME, DEFAULT_BATCH_SIZE,
    BATCH_POLL_INTERVAL, logger
)

class BatchManager:
    """Handles batch operations with Azure OpenAI API."""
    
    def __init__(self, model=None, batch_size=None, deployment_name=None):
        """
        Initialize the batch manager.
        
        Args:
            model (str): The model to use, defaults to configured DEFAULT_MODEL
            batch_size (int): Batch size for API calls, defaults to DEFAULT_BATCH_SIZE or None for unlimited
            deployment_name (str): Azure deployment name, defaults to DEPLOYMENT_NAME or model
        """
        self.model = model or DEFAULT_MODEL
        # If batch_size is explicitly set to None, keep it as None (unlimited)
        # Otherwise, use the provided value or the default
        self.batch_size = batch_size if batch_size is not None else DEFAULT_BATCH_SIZE
        self.deployment_name = deployment_name or DEPLOYMENT_NAME or self.model
        self.poll_interval = BATCH_POLL_INTERVAL
        
        # Initialize Azure OpenAI client
        self.client = AzureOpenAI(
            azure_endpoint=AZURE_ENDPOINT,
            api_key=AZURE_API_KEY,
            api_version=AZURE_API_VERSION
        )
    
    def generate_batch_id(self):
        """Generate a unique batch ID."""
        return str(uuid.uuid4())
    
    def submit_batch(self, batch_requests):
        """
        Submit a batch of requests to Azure OpenAI API using file-based batch API.
        
        Args:
            batch_requests (list): List of request objects
            
        Returns:
            obj: API response or None if submission failed
        """
        if not batch_requests:
            logger.warning("No requests to submit in batch")
            return None
        
        try:
            # Convert batch requests to the format expected by the file-based batch API
            batch_api_requests = []
            for i, request in enumerate(batch_requests):
                batch_api_request = {
                    "custom_id": request.get("custom_id", f"request-{i}"),
                    "method": "POST",
                    "url": "/chat/completions",  # Correct URL format per Azure docs
                    "body": {
                        "model": self.deployment_name,
                        "messages": request.get("messages", []),
                        "reasoning_effort": "medium"
                    }
                }
                batch_api_requests.append(batch_api_request)
            
            # Create a temporary file to store the batch requests
            with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as temp_file:
                batch_file_path = temp_file.name
                for obj in batch_api_requests:
                    temp_file.write(json.dumps(obj) + "\n")
            
            logger.info(f"Created batch file with {len(batch_api_requests)} requests at {batch_file_path}")
            
            # Upload the file to Azure OpenAI
            with open(batch_file_path, "rb") as file:
                batch_file = self.client.files.create(
                    file=file,
                    purpose="batch"
                )
            
            # Create a batch job using the uploaded file
            batch_job = self.client.batches.create(
                input_file_id=batch_file.id,
                endpoint="/chat/completions",
                completion_window="24h"  # Required parameter per Azure docs
            )
            
            # Clean up the temporary file
            try:
                os.unlink(batch_file_path)
            except Exception as e:
                logger.warning(f"Failed to delete temporary file {batch_file_path}: {str(e)}")
            
            logger.info(f"Successfully submitted batch with {len(batch_api_requests)} items, Azure batch ID: {batch_job.id}")
            return batch_job
            
        except Exception as e:
            logger.error(f"Failed to submit batch to Azure: {str(e)}")
            return None
    
    def check_batch_status(self, azure_batch_id):
        """
        Check the status of a batch job in Azure OpenAI.
        
        Args:
            azure_batch_id (str): The Azure batch ID to check
            
        Returns:
            obj: Batch status object or None if check failed
        """
        try:
            # Check batch status with Azure OpenAI API
            response = self.client.batches.retrieve(azure_batch_id)
            logger.info(f"Batch status: {response.status}")
            return response
            
        except Exception as e:
            logger.error(f"Failed to check status of batch {azure_batch_id}: {str(e)}")
            return None
    
    def poll_until_complete(self, azure_batch_id, max_wait_time=3600, check_interval=None):
        """
        Poll a batch job until it completes or times out.
        
        Args:
            azure_batch_id (str): The Azure batch ID to poll
            max_wait_time (int): Maximum time to wait in seconds (default: 1 hour)
            check_interval (int): Time between checks in seconds
            
        Returns:
            obj: Completed batch response or None if polling failed/timed out
        """
        interval = check_interval or self.poll_interval
        start_time = time.time()
        end_time = start_time + max_wait_time
        
        while time.time() < end_time:
            response = self.check_batch_status(azure_batch_id)
            
            if not response:
                logger.error("Failed to check batch status during polling")
                return None
                
            # Check for terminal states according to Azure docs
            if response.status in ["completed", "failed", "canceled", "expired"]:
                logger.info(f"Batch job status: {response.status} after {time.time() - start_time:.2f}s")
                return response
                
            # Sleep before checking again (Azure recommends 60s between checks)
            logger.info(f"Batch status: {response.status}, waiting {interval}s before checking again...")
            time.sleep(interval)
        
        logger.error(f"Batch polling timed out after {max_wait_time}s")
        return None
    
    def create_batch_request(self, item):
        """
        Create a batch request object from an item.
        
        Args:
            item (dict): Item data with prompt (either directly or in request_data)
            
        Returns:
            dict: Batch request object
        """
        # Handle both direct prompt access and nested in request_data
        if "prompt" in item:
            prompt = item["prompt"]
        elif "request_data" in item and "prompt" in item["request_data"]:
            prompt = item["request_data"]["prompt"]
        else:
            raise KeyError(f"Could not find prompt in item: {item.keys()}")
        
        if "request_data" in item and "display_name" in item["request_data"]:
            display_name = item["request_data"]["display_name"]
        else:
            raise KeyError(f"Could not find display-name in item: {item/keys()}")
            
        return {
            "messages": [
                {"role": "system", "content": f"""Du bist ein Experte für die Stiftungen in Deutschland.
Du extrahierst aus gescrapten Website-Texten relevante Informationen über die Stiftung "{display_name}".
Der User gibt dir eine Sammlung von Dokumenten, die Informationen über die Stiftung enthalten.
Der User gibt dir auch Recherche-Aspekte der Stiftung, die für den User von besonders hohem Interesse sind.
Deine Aufgabe besteht darin, Informationen und Textpassagen aus den Dokumenten zu identifizieren und aus den Dokumenten zu zitieren und ggf. zusammenzufassen.
Deine Antwort besteht aus deinen Extraktionen, Zitaten und ggf. Zusammenfassungen die alle relevanten Informationen über die Stiftung enthalten.
Antworte immer in deutscher Sprache."""},
                {"role": "user", "content": prompt}
            ],
            "custom_id": str(item["_id"]) if "_id" in item else None
        }
    
    def format_batch_requests(self, items):
        """
        Format a list of items into batch requests.
        
        Args:
            items (list): List of items with prompts
            
        Returns:
            list: List of formatted batch requests
        """
        return [self.create_batch_request(item) for item in items]
