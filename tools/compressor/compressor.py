"""
Main Compressor class that integrates all components.
"""

import uuid
import json
from datetime import datetime, UTC, timedelta

from .mongo_handler import MongoHandler
from .batch_manager import BatchManager
from .content_processor import ContentProcessor
from .config import logger

class Compressor:
    """
    Compresses foundation documents using Azure OpenAI Batch API to create project summaries.
    Support batching multiple foundation requests into a single API call for efficiency.
    """
    
    def __init__(self, model=None, batch_size=5):
        """
        Initialize the Compressor with the given model and batch size.
        
        Args:
            model (str): The OpenAI model to use for compression
            batch_size (int or None): The number of foundation requests to batch together. 
                                      If None, process all pending items in a batch.
        """
        self.mongo = MongoHandler()
        self.batch_manager = BatchManager(model=model, batch_size=batch_size)
        self.content_processor = ContentProcessor()
        self.batch_size = batch_size
    
    def compress_foundation(self, foundation_name):
        """
        Compress a single foundation's project documents into a summary.
        Uses batch processing for API efficiency.
        
        Args:
            foundation_name (str): Name of the foundation to compress
            
        Returns:
            dict: The batch job ID and status information
        """
        logger.info(f"Compressing foundation projects: {foundation_name} (using batch processing)")
        
        # Check if we already have a project summary for this foundation
        existing = self.mongo.get_foundation_project(foundation_name)
        if existing:
            logger.info(f"Project summary already exists for foundation: {foundation_name}")
            return existing
        
        # Create a batch with just this foundation
        batch_id = self.create_batch_job(foundation_names=[foundation_name], missing_only=False)
        if not batch_id:
            logger.warning(f"Failed to create batch job for foundation: {foundation_name}")
            return None
            
        # Submit the batch job
        response = self.submit_batch_job(batch_id)
        if not response:
            logger.warning(f"Failed to submit batch job {batch_id} for foundation: {foundation_name}")
            return None
            
        logger.info(f"Successfully submitted batch job {batch_id} for foundation: {foundation_name}")
        return {"batch_id": batch_id, "status": "submitted"}
    
    def _prepare_foundation_data(self, foundation_name):
        """
        Prepare foundation data for processing.
        
        Args:
            foundation_name (str): Name of the foundation to prepare
            
        Returns:
            dict: Prepared data or None if preparation failed
        """
        # Check if this foundation is already in a batch
        existing_batch_item = self.mongo.check_foundation_in_batch(foundation_name)
        if existing_batch_item:
            batch_status = existing_batch_item.get("status")
            if batch_status == "completed":
                logger.info(f"Foundation {foundation_name} already processed in a batch")
                return None
            elif batch_status in ["pending", "in_progress"]:
                # Check if the batch is still valid (not too old)
                batch_created_at = existing_batch_item.get("created_at")
                if batch_created_at:
                    created_at_dt = datetime.fromisoformat(batch_created_at)
                    if datetime.now(UTC) - created_at_dt < timedelta(days=7):
                        logger.info(f"Foundation {foundation_name} already in an active batch")
                        return None
        
        # Get foundation data from MongoDB
        data = self.mongo.get_foundation_data(foundation_name)
        if not data:
            logger.warning(f"No data found for foundation: {foundation_name}")
            return None
        
        display_name = data.get("display_name", foundation_name)
        
        # Get project results
        standard_results = data.get("standard_results", [])
        if not standard_results:
            logger.warning(f"No standard results found for foundation: {foundation_name}")
            return None
        
        # Prepare documents
        doc_result = self.content_processor.prepare_documents(standard_results, foundation_name)
        if not doc_result:
            return None
        
        # Build the prompt
        prompt = self.content_processor.build_compression_prompt(display_name, doc_result["text"])
        
        return {
            "foundation_name": foundation_name,
            "display_name": display_name,
            "prompt": prompt,
            "document_count": doc_result["document_count"],
            "token_count": doc_result["token_count"]
        }
    
    def create_batch_job(self, foundation_names=None, missing_only=True, limit=None):
        """
        Create a batch job for processing multiple foundations.
        
        Args:
            foundation_names (list): List of foundation names to process
            missing_only (bool): If True, only process foundations without summaries
            limit (int): Optional limit to the number of foundations to process
            
        Returns:
            str: Batch ID if created successfully, None otherwise
        """
        if not foundation_names:
            # Get all foundation names
            foundation_names = self.mongo.get_all_foundation_names()
            logger.info(f"Found {len(foundation_names)} foundations in extract_results collection")
            
            if limit and len(foundation_names) > limit:
                foundation_names = foundation_names[:limit]
                logger.info(f"Limited to first {limit} foundations")
        
        # Prepare foundations for batch processing
        batch_items = []
        for name in foundation_names:
            item_data = self._prepare_foundation_data(name)
            if item_data:
                batch_items.append(item_data)
        
        if not batch_items:
            logger.warning("No foundations to process in batch")
            return None
        
        # Create a batch ID
        batch_id = self.batch_manager.generate_batch_id()
        
        # Create a batch record in MongoDB
        self.mongo.create_batch_job(batch_id, len(batch_items))
        
        # Insert batch items into MongoDB
        batch_items_docs = []
        now = datetime.now(UTC).isoformat()
        
        for item in batch_items:
            batch_items_docs.append({
                "batch_id": batch_id,
                "foundation_name": item["foundation_name"],
                "status": "pending",
                "created_at": now,
                "updated_at": now,
                "request_data": item,
                "response_data": None,
                "error": None
            })
        
        if batch_items_docs:
            self.mongo.create_batch_items(batch_items_docs)
        
        logger.info(f"Created batch job {batch_id} with {len(batch_items_docs)} items")
        return batch_id
    
    def submit_batch_job(self, batch_id):
        """
        Submit a batch job to Azure OpenAI for processing.
        
        Args:
            batch_id (str): The batch job ID to submit
            
        Returns:
            dict: Batch submission response or None if submission failed
        """
        # Get the batch job from MongoDB
        batch_job = self.mongo.get_batch_job(batch_id)
        if not batch_job or batch_job["status"] != "pending":
            logger.error(f"Batch job {batch_id} not found or not in pending status")
            return None
        
        # Get batch items from MongoDB (all pending items if batch_size is None, otherwise up to batch_size)
        limit = None if self.batch_size is None else self.batch_size
        batch_items = self.mongo.get_pending_batch_items(batch_id, limit)
        
        if not batch_items:
            logger.warning(f"No pending items found for batch job {batch_id}")
            return None
        
        # Update batch job status
        self.mongo.update_batch_job(
            batch_id,
            {"status": "in_progress"}
        )
        
        # Update batch items status
        for item in batch_items:
            self.mongo.update_batch_item(
                item["_id"],
                {"status": "in_progress"}
            )
        
        # Format the batch requests
        batch_requests = self.batch_manager.format_batch_requests(batch_items)
        
        # Submit the batch
        response = self.batch_manager.submit_batch(batch_requests)
        
        if not response:
            # Update batch job and items as failed
            self.mongo.update_batch_job(
                batch_id,
                {"status": "failed", "error": "Failed to submit batch to Azure OpenAI"}
            )
            
            for item in batch_items:
                self.mongo.update_batch_item(
                    item["_id"],
                    {"status": "failed", "error": "Batch submission failed"}
                )
            return None
        
        # Update batch job with Azure batch ID
        self.mongo.update_batch_job(
            batch_id,
            {"azure_batch_id": response.id}
        )
        
        logger.info(f"Successfully submitted batch job {batch_id} to Azure")
        return response
    
    def check_batch_status(self, batch_id):
        """
        Check the status of a batch job in Azure OpenAI.
        
        Args:
            batch_id (str): The batch job ID to check
            
        Returns:
            dict: Batch status or None if check failed
        """
        # Get the batch job from MongoDB
        batch_job = self.mongo.get_batch_job(batch_id)
        if not batch_job or "azure_batch_id" not in batch_job:
            logger.error(f"Batch job {batch_id} not found or not submitted to Azure")
            return None
        
        azure_batch_id = batch_job["azure_batch_id"]
        
        # Check the status with the batch manager
        response = self.batch_manager.check_batch_status(azure_batch_id)
        
        if not response:
            return None
        
        # Update batch job with status from Azure
        self.mongo.update_batch_job(
            batch_id,
            {"azure_status": response.status}
        )
        
        if response.status == "completed":
            logger.info(f"Batch job {batch_id} completed in Azure")
            
            # Mark batch job as ready for processing
            self.mongo.update_batch_job(
                batch_id,
                {"status": "ready_for_processing"}
            )
        
        return response
    
    def process_completed_batch(self, batch_id):
        """
        Process a completed batch job by fetching the results from Azure OpenAI 
        and writing them to MongoDB.
        
        Args:
            batch_id (str): The batch job ID to process
            
        Returns:
            int: Number of successfully processed items
        """
        # Get the batch job from MongoDB
        batch_job = self.mongo.get_batch_job(batch_id)
        if not batch_job or batch_job["status"] != "ready_for_processing":
            logger.error(f"Batch job {batch_id} not found or not ready for processing")
            return 0
        
        if "azure_batch_id" not in batch_job:
            logger.error(f"Batch job {batch_id} does not have an Azure batch ID")
            return 0
        
        azure_batch_id = batch_job["azure_batch_id"]
        
        # Check status with batch manager
        response = self.batch_manager.check_batch_status(azure_batch_id)
        
        if not response or response.status != "completed":
            logger.warning(f"Batch job {batch_id} not completed in Azure (status: {response.status if response else 'unknown'})")
            return 0
        
        # Update batch job status
        self.mongo.update_batch_job(
            batch_id,
            {"status": "processing"}
        )
        
        # Download the batch results
        try:
            # Get the output file ID from the batch job
            if not hasattr(response, "output_file_id") or not response.output_file_id:
                logger.error(f"No output file ID found in completed batch job {batch_id}")
                return 0
                
            output_file_id = response.output_file_id
            
            # Download the output file content
            output_content = self.batch_manager.client.files.content(output_file_id)
            output_text = output_content.read().decode('utf-8')
            
            # Parse the JSONL content - each line is a separate JSON object
            results = []
            for line in output_text.strip().split('\n'):
                if line.strip():
                    try:
                        results.append(json.loads(line))
                    except json.JSONDecodeError as e:
                        logger.warning(f"Failed to parse line as JSON: {e}")
                        continue
            
            if not results:
                logger.error(f"No results found in output file for batch job {batch_id}")
                return 0
                
        except Exception as e:
            logger.error(f"Failed to download or parse batch results for {batch_id}: {str(e)}")
            
            # Update batch job status
            self.mongo.update_batch_job(
                batch_id,
                {"status": "failed", "error": f"Failed to download results: {str(e)}"}
            )
            return 0
        
        # Process each result
        success_count = 0
        for result in results:
            # Extract the custom_id from the result
            if "custom_id" not in result:
                logger.warning("Skipping result without custom_id")
                continue
            
            item_id = result["custom_id"]
            
            # Find the corresponding batch item
            batch_item = self.mongo.get_batch_item(item_id)
            if not batch_item:
                logger.warning(f"Batch item with ID {item_id} not found")
                continue
            
            foundation_name = batch_item["foundation_name"]
            
            # Check for errors in the result
            if "error" in result and result["error"]:
                logger.warning(f"Error in result for {foundation_name}: {result['error']}")
                
                # Update batch item status
                self.mongo.update_batch_item(
                    item_id,
                    {
                        "status": "failed",
                        "error": result["error"],
                        "response_data": result
                    }
                )
                continue
            
            # Extract the response content from the result
            if "response" not in result or "body" not in result["response"]:
                logger.warning(f"No response body found in result for {foundation_name}")
                continue
            
            response_body = result["response"]["body"]
            
            # Parse the response body if it's a string
            if isinstance(response_body, str):
                try:
                    response_body = json.loads(response_body)
                except Exception as e:
                    logger.warning(f"Failed to parse response body for {foundation_name}: {str(e)}")
                    continue
            
            # Extract the message content
            if "choices" not in response_body or not response_body["choices"]:
                logger.warning(f"No choices found in result for {foundation_name}")
                continue
            
            choice = response_body["choices"][0]
            if "message" not in choice or "content" not in choice["message"]:
                logger.warning(f"No message content found in choice for {foundation_name}")
                continue
            
            compressed_content = choice["message"]["content"]
            
            # Validate the compressed content
            if not self.content_processor.validate_compressed_content(compressed_content):
                logger.warning(f"Invalid compressed content for {foundation_name}")
                
                # Update batch item status
                self.mongo.update_batch_item(
                    item_id,
                    {
                        "status": "failed",
                        "error": "Invalid compressed content",
                        "response_data": compressed_content
                    }
                )
                continue
            
            # Create the result document for projects collection
            project_doc = {
                "foundation_name": foundation_name,
                "compressed_content": compressed_content,
                "source_count": batch_item["request_data"]["document_count"],
                "created_at": datetime.now(UTC).isoformat(),
                "model_used": self.batch_manager.deployment_name,
                "batch_id": batch_id
            }
            
            try:
                # Insert into projects collection
                project_id = self.mongo.save_project_summary(project_doc)
                
                # Update batch item status
                self.mongo.update_batch_item(
                    item_id,
                    {
                        "status": "completed",
                        "project_id": project_id,
                        "response_data": compressed_content
                    }
                )
                
                success_count += 1
                logger.info(f"Successfully processed batch item for {foundation_name}")
                
            except Exception as e:
                logger.error(f"Failed to insert project document for {foundation_name}: {str(e)}")
                
                # Update batch item status
                self.mongo.update_batch_item(
                    item_id,
                    {
                        "status": "failed",
                        "error": str(e),
                        "response_data": compressed_content
                    }
                )
        
        # Update batch job status
        self.mongo.update_batch_job(
            batch_id,
            {
                "status": "completed",
                "completed_items": success_count,
                "processing_time": (datetime.now(UTC) - datetime.fromisoformat(batch_job["created_at"])).total_seconds()
            }
        )
        
        logger.info(f"Successfully processed {success_count} items from batch job {batch_id}")
        return success_count
    
    def process_all(self, missing_only=False, batch_size=None):
        """
        Process all foundations in the extract_results collection using batch processing.
        
        Args:
            missing_only (bool): If True, only process foundations without existing summaries
            batch_size (int): Optional batch size override
            
        Returns:
            str: Batch ID if created and submitted successfully, None otherwise
        """
        # Use the provided batch size or the default
        actual_batch_size = batch_size or self.batch_size
        
        # Create a batch job
        batch_id = self.create_batch_job(missing_only=missing_only, limit=actual_batch_size)
        if not batch_id:
            logger.warning("Failed to create batch job")
            return None
        
        # Submit the batch job
        response = self.submit_batch_job(batch_id)
        if not response:
            logger.warning(f"Failed to submit batch job {batch_id}")
            return None
        
        logger.info(f"Successfully created and submitted batch job {batch_id}")
        return batch_id
        
    def check_all_batch_status(self):
        """
        Check the status of all batch jobs in MongoDB.
        
        Returns:
            dict: A dictionary with batch job IDs as keys and their status information as values
        """
        logger.info("Checking status of all batch jobs")
        
        # Get all batch jobs from MongoDB
        batch_jobs = self.mongo.get_all_batch_jobs()
        
        if not batch_jobs:
            logger.info("No batch jobs found in the database")
            return {}
            
        results = {}
        updated_batch_ids = []
        
        for batch_job in batch_jobs:
            batch_id = batch_job.get("batch_id")
            if not batch_id:
                continue
                
            # Skip completed or failed batch jobs
            status = batch_job.get("status")
            if status in ["completed", "failed"]:
                results[batch_id] = {
                    "status": status,
                    "created_at": batch_job.get("created_at"),
                    "updated_at": batch_job.get("updated_at"),
                    "total_items": batch_job.get("total_items", 0),
                    "completed_items": batch_job.get("completed_items", 0)
                }
                continue
                
            # Check status with Azure for in-progress jobs
            if "azure_batch_id" in batch_job:
                azure_response = self.check_batch_status(batch_id)
                if azure_response:
                    # Add to list of updated batch IDs
                    updated_batch_ids.append(batch_id)
                    # We'll fetch the updated data later
                else:
                    results[batch_id] = {
                        "status": batch_job.get("status"),
                        "azure_status": "unknown",
                        "created_at": batch_job.get("created_at"),
                        "updated_at": batch_job.get("updated_at"),
                        "total_items": batch_job.get("total_items", 0),
                        "completed_items": batch_job.get("completed_items", 0)
                    }
            else:
                results[batch_id] = {
                    "status": batch_job.get("status"),
                    "created_at": batch_job.get("created_at"),
                    "updated_at": batch_job.get("updated_at"),
                    "total_items": batch_job.get("total_items", 0),
                    "completed_items": batch_job.get("completed_items", 0)
                }
        
        # Fetch the updated data for batch jobs that were checked with Azure
        for batch_id in updated_batch_ids:
            # Get the updated batch job data from MongoDB
            updated_batch_job = self.mongo.get_batch_job(batch_id)
            if updated_batch_job:
                results[batch_id] = {
                    "status": updated_batch_job.get("status"),
                    "azure_status": updated_batch_job.get("azure_status", "unknown"),
                    "created_at": updated_batch_job.get("created_at"),
                    "updated_at": updated_batch_job.get("updated_at"),
                    "total_items": updated_batch_job.get("total_items", 0),
                    "completed_items": updated_batch_job.get("completed_items", 0)
                }
                
        logger.info(f"Checked status of {len(results)} batch jobs")
        return results
        
    def process_all_ready_batches(self):
        """
        Process all batch jobs that are in the 'ready_for_processing' state.
        This allows processing all unprocessed jobs with a single command.
        
        Returns:
            dict: A dictionary with batch job IDs as keys and processing results as values
        """
        logger.info("Processing all batch jobs in 'ready_for_processing' state")
        
        # Get all batch jobs from MongoDB
        batch_jobs = self.mongo.get_all_batch_jobs()
        
        if not batch_jobs:
            logger.info("No batch jobs found in the database")
            return {}
        
        results = {}
        processed_count = 0
        
        # Filter for jobs in 'ready_for_processing' state
        ready_jobs = [job for job in batch_jobs if job.get("status") == "ready_for_processing"]
        
        if not ready_jobs:
            logger.info("No batch jobs in 'ready_for_processing' state found")
            return {}
        
        logger.info(f"Found {len(ready_jobs)} batch jobs ready for processing")
        
        # Process each ready job
        for job in ready_jobs:
            batch_id = job.get("batch_id")
            if not batch_id:
                continue
                
            logger.info(f"Processing batch job {batch_id}")
            
            # Process the batch job
            success_count = self.process_completed_batch(batch_id)
            
            results[batch_id] = {
                "success": success_count > 0,
                "processed_items": success_count,
                "total_items": job.get("total_items", 0)
            }
            
            if success_count > 0:
                processed_count += 1
        
        logger.info(f"Successfully processed {processed_count} out of {len(ready_jobs)} ready batch jobs")
        return results
