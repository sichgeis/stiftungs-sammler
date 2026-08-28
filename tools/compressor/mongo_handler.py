"""
MongoDB handler for the Compressor module.
Manages all database interactions.
"""

import logging
from pymongo import MongoClient
from bson.objectid import ObjectId
from datetime import datetime, UTC

from .config import (
    MONGODB_URI, MONGO_USERNAME, MONGO_PASSWORD, DB_NAME,
    EXTRACT_RESULTS_COLLECTION, PROJECTS_COLLECTION,
    BATCH_JOBS_COLLECTION, BATCH_ITEMS_COLLECTION, logger
)

class MongoHandler:
    """Handler for all MongoDB operations in the Compressor module."""
    
    def __init__(self):
        """Initialize MongoDB connection and collections."""
        try:
            self.client = MongoClient(
                MONGODB_URI,
                username=MONGO_USERNAME,
                password=MONGO_PASSWORD,
                authSource='admin',
                serverSelectionTimeoutMS=5000  # 5 second timeout
            )
            # Test the connection
            self.client.server_info()
            self.db = self.client[DB_NAME]
            
            # Set up collections
            self.extract_results = self.db[EXTRACT_RESULTS_COLLECTION]
            self.projects = self.db[PROJECTS_COLLECTION]
            self.batch_jobs = self.db[BATCH_JOBS_COLLECTION]
            self.batch_items = self.db[BATCH_ITEMS_COLLECTION]
            
            # Create indexes
            self._create_indexes()
            
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
    
    def _create_indexes(self):
        """Create necessary indexes for all collections."""
        # Project collection indexes
        self.projects.create_index([('foundation_name', 1)])
        
        # Batch jobs indexes
        self.batch_jobs.create_index([('batch_id', 1)], unique=True)
        self.batch_jobs.create_index([('status', 1)])
        
        # Batch items indexes
        self.batch_items.create_index([('foundation_name', 1)])
        self.batch_items.create_index([('batch_id', 1)])
        self.batch_items.create_index([('status', 1)])
    
    # Foundation data methods
    def get_foundation_data(self, foundation_name):
        """Get foundation data from extract_results collection."""
        return self.extract_results.find_one({"name": foundation_name})
    
    def get_foundation_project(self, foundation_name):
        """Check if a project summary already exists for the foundation."""
        return self.projects.find_one({"foundation_name": foundation_name})
    
    def get_all_foundation_names(self):
        """Get all foundation names from extract_results collection."""
        pipeline = [{"$group": {"_id": "$name"}}]
        return [doc["_id"] for doc in self.extract_results.aggregate(pipeline)]
    
    def save_project_summary(self, project_doc):
        """Save project summary to projects collection."""
        result = self.projects.insert_one(project_doc)
        return str(result.inserted_id)
    
    # Batch job methods
    def create_batch_job(self, batch_id, total_items):
        """Create a new batch job record."""
        batch_job = {
            "batch_id": batch_id,
            "status": "pending",
            "created_at": datetime.now(UTC).isoformat(),
            "updated_at": datetime.now(UTC).isoformat(),
            "total_items": total_items,
            "completed_items": 0,
            "processing_time": None
        }
        self.batch_jobs.insert_one(batch_job)
        return batch_job
    
    def create_batch_items(self, batch_items_docs):
        """Create batch items in MongoDB."""
        if batch_items_docs:
            return self.batch_items.insert_many(batch_items_docs)
        return None
    
    def get_batch_job(self, batch_id):
        """Get batch job by ID."""
        return self.batch_jobs.find_one({"batch_id": batch_id})
        
    def get_all_batch_jobs(self):
        """Get all batch jobs from the collection."""
        return list(self.batch_jobs.find())
    
    def get_pending_batch_items(self, batch_id, limit=None):
        """Get pending batch items for a batch job."""
        query = {"batch_id": batch_id, "status": "pending"}
        cursor = self.batch_items.find(query)
        if limit:
            cursor = cursor.limit(limit)
        return list(cursor)
    
    def get_batch_item(self, item_id):
        """Get a batch item by its ID."""
        try:
            # Convert string ID to ObjectId if it's a string
            if isinstance(item_id, str):
                item_id = ObjectId(item_id)
            return self.batch_items.find_one({"_id": item_id})
        except Exception as e:
            logger.error(f"Failed to get batch item with ID {item_id}: {str(e)}")
            return None
    
    def check_foundation_in_batch(self, foundation_name):
        """Check if foundation is already in an active batch."""
        item = self.batch_items.find_one({"foundation_name": foundation_name})
        return item
    
    def update_batch_job(self, batch_id, update_data):
        """Update a batch job with new data."""
        update_data["updated_at"] = datetime.now(UTC).isoformat()
        self.batch_jobs.update_one(
            {"batch_id": batch_id},
            {"$set": update_data}
        )
    
    def update_batch_item(self, item_id, update_data):
        """Update a batch item with new data."""
        try:
            # Convert string ID to ObjectId if it's a string
            if isinstance(item_id, str):
                item_id = ObjectId(item_id)
                
            update_data["updated_at"] = datetime.now(UTC).isoformat()
            self.batch_items.update_one(
                {"_id": item_id},
                {"$set": update_data}
            )
        except Exception as e:
            logger.error(f"Failed to update batch item with ID {item_id}: {str(e)}")
    
    def close(self):
        """Close the MongoDB connection."""
        if hasattr(self, 'client') and self.client:
            self.client.close()
