import json

from typing import Dict, List
from openai import OpenAI
from dotenv import load_dotenv
from pydantic import BaseModel
import os
from tenacity import retry, stop_after_attempt, wait_exponential
from logger_config import logger
from pymongo import MongoClient
from datetime import datetime

class RerankingResponse(BaseModel):
    indices: list[int]

class RerankerError(Exception):
    """Custom exception for reranking errors"""
    pass

class Reranker:
    def __init__(self, model="gpt-4o-mini"):
        load_dotenv()  # Load environment variables from .env file
        api_key = os.getenv('OPENAI_API_KEY')
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in environment variables")

        self.client = OpenAI(api_key=api_key)
        self.model = model
        
        # MongoDB setup
        mongo_uri = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
        mongo_username = os.getenv('MONGO_INITDB_ROOT_USERNAME')
        mongo_password = os.getenv('MONGO_INITDB_ROOT_PASSWORD')
        
        try:
            self.mongo_client = MongoClient(
                mongo_uri,
                username=mongo_username,
                password=mongo_password,
                authSource='admin',
                serverSelectionTimeoutMS=5000  # 5 second timeout
            )
            # Test the connection
            self.mongo_client.server_info()
            self.db = self.mongo_client['stiftungs_sammler']
            self.search_results_collection = self.db['search_results']
            self.rerank_results_collection = self.db['rerank_results']
            
            # Create indexes if they don't exist
            self.rerank_results_collection.create_index([('name', 1), ('timestamp', -1)])
            
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
        
        logger.info("Initialized Reranker with model: %s", model)
        
    def _validate_reranked_results(self, result: Dict[str, List[int]], original_results: List) -> bool:
        """
        Validate that the reranked results are valid and relevant.
        
        Args:
            result: Dictionary containing the reranked results (indices)
            original_results: Original search results list
            
        Returns:
            bool: True if results are valid, False otherwise
            
        Raises:
            RerankerError: If the results are invalid with specific reason
        """
        if not result or not isinstance(result, dict):
            raise RerankerError("Reranked results are None or not a dictionary")
            
        if 'indices' not in result:
            raise RerankerError("Reranked results missing 'indices' key")
            
        if not isinstance(result['indices'], list):
            raise RerankerError("'indices' is not a list in reranked results")
            
        if len(result['indices']) == 0:
            raise RerankerError(f"Got 0 result indices")
            
        # Get the total number of original results for range checking
        total_results = len(original_results)
        
        # Verify all returned indices are within the valid range
        invalid_indices = [idx for idx in result['indices'] if idx < 0 or idx >= total_results]
        if invalid_indices:
            logger.error("Found %d indices out of range: %s", len(invalid_indices), invalid_indices)
            raise RerankerError(f"Found {len(invalid_indices)} indices out of valid range")
            
        return True
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def generate(self, prompt: str) -> Dict[str, List[int]]:
        try:
            completion = self.client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                response_format=RerankingResponse,
            )
            result = completion.choices[0].message.parsed

            result_dict = {"indices": result.indices}
            logger.info("Received response from API: %s", json.dumps(result_dict, indent=2))
            return result_dict
            
        except Exception as e:
            logger.error("Error calling OpenAI API: %s", str(e))
            raise RerankerError(f"OpenAI API error: {str(e)}")

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def rerank_results(self, search_results_dict: Dict[str, List], foundation_name: str) -> Dict[str, Dict[str, List[str]]]:
        """
        Rerank search results using the OpenAI API.
        
        Args:
            search_results_dict: Dictionary containing 'standard_results' and 'project_results' lists
            foundation_name: Name of the foundation being searched
            
        Returns:
            Dictionary with reranked results containing two sub-dictionaries:
            'standard_urls': Dictionary with URLs from standard search
            'project_urls': Dictionary with URLs from project search
            
        Raises:
            RerankerError: If reranking fails or produces invalid results
        """
        standard_results = search_results_dict.get("standard_results", [])
        project_results = search_results_dict.get("project_results", [])
        
        result_dict = {}
        
        # Process standard search results
        if standard_results:
            result_dict["standard_urls"] = self._rerank_single_result_set(standard_results, foundation_name, "standard")
        else:
            result_dict["standard_urls"] = {"urls": []}
            logger.warning("No standard search results found for foundation: %s", foundation_name)
        
        # Process project search results
        if project_results:
            result_dict["project_urls"] = self._rerank_single_result_set(project_results, foundation_name, "project")
        else:
            result_dict["project_urls"] = {"urls": []}
            logger.warning("No project search results found for foundation: %s", foundation_name)
        
        return result_dict

    def _rerank_single_result_set(self, search_results: List, foundation_name: str, result_type: str) -> Dict[str, List[str]]:
        """
        Helper method to rerank a single set of search results.
        
        Args:
            search_results: List containing search results
            foundation_name: Name of the foundation
            result_type: Type of results ("standard" or "project")
            
        Returns:
            Dictionary with 'urls' key containing reranked URLs
        """
        if not search_results:
            return {"urls": []}
            
        # Check number of search results
        results_count = len(search_results)
        
        # If 10 or fewer results, include all of them without reranking
        if results_count <= 10:
            logger.info("Only %d %s results found for foundation '%s'. Bypassing reranking and including all results.", 
                       results_count, result_type, foundation_name)
            
            # Extract all URLs from the search results
            all_urls = [result.get('link') for result in search_results 
                       if result.get('link')]
            
            # Return as dictionary with 'urls' key
            return {"urls": all_urls}
        
        # For more than 10 results, proceed with reranking
        logger.info("Reranking %d %s search results for foundation: %s", 
                   results_count, result_type, foundation_name)
        
        # Create a numbered list of results to avoid URL reproduction issues
        numbered_results = []
        for i, result in enumerate(search_results):
            numbered_results.append({
                "index": i,
                "title": result.get("title", ""),
                "url": result.get("link", ""),
                "description": result.get("snippet", "")
            })
        
        # Replace the original results with the numbered list
        query_suffix = " geförderte Projekte" if result_type == "project" else ""
        numbered_search_results = {
            "query": f"{foundation_name}{query_suffix}",
            "results": numbered_results
        }
        
        prompt_purpose = "einen Steckbrief für die Stiftung" if result_type == "standard" else "eine Übersicht über die geförderten Projekte der Stiftung"
        
        prompt = f"""Du hilfst mir dabei die besten Urls auszuwählen, um {prompt_purpose} "{foundation_name}" zu erstellen. 
Wähle aus den folgenden nummerierten Quellen die passendsten 10 aus, die wahrscheinlich die besten Informationen liefern und die ich für die Erstellung verwenden kann.

Hier sind die genauen Anweisungen:
- Gib NUR die Index-Nummern der besten 10 Quellen zurück.
- Antworte nur mit Quellen, die sich wirklich mit {'den Projekten der ' if result_type == 'project' else ''}Stiftung {foundation_name} befassen.
- Verwende für deine Entscheidung nur "index", "title", "url" und "description" aus dem JSON Objekt in Input data.
- Deine Antwort sollte NUR eine Liste von Index-Nummern (z.B. [3, 7, 1, 9, 0, 5, 8, 4, 2, 6]) enthalten.
- Die Reihenfolge ist wichtig - sortiere sie von der besten zur am wenigsten relevanten Quelle.

Input data:
{json.dumps(numbered_search_results, indent=2)}
""".strip()

        # Get indices from the LLM
        indices_result = self.generate(prompt)
        
        # Validate the results
        if not self._validate_reranked_results(indices_result, search_results):
            raise RerankerError(f"Failed to validate reranked {result_type} results")
            
        # Convert indices to URLs
        urls = []
        for idx in indices_result.get('indices', []):
            if idx >= 0 and idx < len(search_results):
                urls.append(search_results[idx].get('link', ''))
        
        # Log the actual URLs we're using (for debugging)
        logger.info("Final reranked %s URLs (mapped from indices): %s", result_type, json.dumps(urls, indent=2))
            
        # Return in the same format as before, with 'urls' key
        return {"urls": urls}

    def write_results_to_mongodb(self, name: str, reranked_results: Dict[str, Dict[str, List[str]]], display_name: str = None) -> str:
        """
        Write reranked results to MongoDB
        
        Args:
            name: Name of the foundation (friendly name)
            reranked_results: Dictionary with standard_urls and project_urls dictionaries
            display_name: Original display name of the foundation
            
        Returns:
            ID of the inserted document
        """
        # Extract standard and project URLs
        standard_urls = reranked_results.get('standard_urls', {}).get('urls', [])
        project_urls = reranked_results.get('project_urls', {}).get('urls', [])
        
        # Don't create output if there are no valid results
        if not standard_urls and not project_urls:
            logger.warning("No reranked results to write for %s", name)
            return None
        
        try:
            timestamp = datetime.now()
            
            document = {
                "name": name,
                "timestamp": timestamp
            }
            
            # Add URLs if available
            if standard_urls:
                document["standard_urls"] = standard_urls
            
            if project_urls:
                document["project_urls"] = project_urls
            
            # Add display_name if provided
            if display_name:
                document["display_name"] = display_name
            
            result = self.rerank_results_collection.insert_one(document)
            logger.info("Successfully wrote %d standard URLs and %d project URLs to MongoDB with ID %s", 
                        len(standard_urls), len(project_urls), result.inserted_id)
            return str(result.inserted_id)
                
        except Exception as e:
            logger.error("Error writing reranked results: %s", str(e))
            return None



    def get_foundations_without_rerank_results(self):
        """
        Get list of foundation names that have search results but no rerank results yet.
        
        Returns:
            List of dictionaries containing foundation names and display names that need reranking
        """
        logger.info("Finding foundations with search results but no rerank results")
        
        try:
            # Get all foundation names that have search results (either standard or project results)
            pipeline = [
                {"$match": {"$or": [{"results": {"$exists": True, "$ne": []}}, {"project_results": {"$exists": True, "$ne": []}}]}},
                {"$group": {"_id": "$name", "display_name": {"$first": "$display_name"}}}
            ]
            foundations_with_search = list(self.search_results_collection.aggregate(pipeline))
            
            # Get all foundation names that have rerank results
            pipeline = [
                {"$group": {"_id": "$name"}}
            ]
            foundations_with_rerank = list(self.rerank_results_collection.aggregate(pipeline))
            
            # Convert to sets for faster lookup
            search_names = {doc["_id"] for doc in foundations_with_search}
            rerank_names = {doc["_id"] for doc in foundations_with_rerank}
            
            # Find names that are in search but not in rerank
            missing_names = search_names - rerank_names
            
            # Create result list with name and display_name
            result = []
            for doc in foundations_with_search:
                if doc["_id"] in missing_names:
                    result.append({
                        "name": doc["_id"],
                        "display_name": doc.get("display_name", doc["_id"])
                    })
                    
            logger.info("Found %d foundations with search results but no rerank results", len(result))
            return result
            
        except Exception as e:
            logger.error("Error finding foundations without rerank results: %s", str(e))
            return []

    def get_latest_search_results(self, foundation_name: str) -> Dict[str, List]:
        """
        Get the latest search results for a foundation from MongoDB.
        
        Args:
            foundation_name: Name of the foundation (friendly name)
            
        Returns:
            Dictionary with 'standard_results' and 'project_results' keys containing lists of search results
        """
        try:
            # Get the most recent search results document for this foundation
            latest_result = self.search_results_collection.find_one(
                {"name": foundation_name},
                sort=[("timestamp", -1)]
            )
            
            if not latest_result:
                logger.warning("No search results found for foundation: %s", foundation_name)
                return {"standard_results": [], "project_results": []}
                
            # Get standard search results
            standard_results = latest_result.get("results", [])
            
            # Get project search results
            project_results = latest_result.get("project_results", [])
            
            return {
                "standard_results": standard_results,
                "project_results": project_results
            }
            
        except Exception as e:
            logger.error("Error getting latest search results for %s: %s", foundation_name, str(e))
            return {"standard_results": [], "project_results": []}

    def _process_single_foundation(self, foundation_data: Dict, total: int, idx: int) -> bool:
        """
        Process reranking for a single foundation and save results.
        
        Args:
            foundation_data: Dictionary containing name and display_name of the foundation
            total: Total number of foundations to process
            idx: Current index for logging
            
        Returns:
            True if successful, False otherwise
        """
        name = foundation_data.get('name')
        display_name = foundation_data.get('display_name', name)  # Use display_name if available, otherwise fallback to name
        
        logger.info("Processing %d/%d: %s (display name: %s)", idx, total, name, display_name)
        
        try:
            # Get the latest search results for this foundation using the friendly name
            search_results_dict = self.get_latest_search_results(name)
            
            # Check if we have any results (either standard or project)
            has_standard_results = len(search_results_dict.get("standard_results", [])) > 0
            has_project_results = len(search_results_dict.get("project_results", [])) > 0
            
            if not has_standard_results and not has_project_results:
                logger.warning("No search results found for foundation: %s", name)
                return False
                
            # Rerank the results using the display_name for the query
            reranked_results = self.rerank_results(search_results_dict, display_name)
            
            # Check if we have any reranked results
            has_standard_reranked = len(reranked_results.get("standard_urls", {}).get("urls", [])) > 0
            has_project_reranked = len(reranked_results.get("project_urls", {}).get("urls", [])) > 0
            
            # Save results to MongoDB using the friendly name and display name
            if has_standard_reranked or has_project_reranked:
                self.write_results_to_mongodb(name, reranked_results, display_name=display_name)
                return True
            else:
                logger.warning("No reranked results for foundation: %s", name)
                return False
                
        except RerankerError as e:
            logger.error("Reranking error for %s: %s", name, str(e))
            return False
        except Exception as e:
            logger.error("Unexpected error processing %s: %s", name, str(e))
            logger.error("Error type: %s", type(e).__name__)
            logger.error("Traceback:\n%s", traceback.format_exc())
            return False

    def process_all_search_results(self, missing_only: bool = False):
        """
        Process search results from MongoDB and rerank them.
        
        Args:
            missing_only: If True, only process foundations that don't have rerank results yet
        """
        logger.info("Starting rerank processing with model: %s", self.model)
        
        # Get names to process
        if missing_only:
            foundation_data = self.get_foundations_without_rerank_results()
            logger.info("Found %d foundations without rerank results", len(foundation_data))
        else:
            # Process all foundations with search results
            pipeline = [
                {"$group": {"_id": "$name"}}
            ]
            foundation_names = [doc["_id"] for doc in self.search_results_collection.aggregate(pipeline)]
            
            # Get display names for all foundation names
            foundation_names_collection = self.db['foundation_names']
            foundation_data = []
            
            for name in foundation_names:
                # Find the corresponding document in foundation_names collection
                foundation_doc = foundation_names_collection.find_one({"name": name}, {"name": 1, "display_name": 1, "_id": 0})
                if foundation_doc:
                    foundation_data.append(foundation_doc)
                else:
                    # If not found in foundation_names, just use the name as both name and display_name
                    foundation_data.append({"name": name, "display_name": name})
                    
            logger.info("Found %d total foundations to process", len(foundation_data))
        
        if not foundation_data:
            logger.info("No foundations to process for reranking")
            return
            
        successful_rerankings = 0
        total = len(foundation_data)
        
        # Process each foundation
        for idx, foundation_item in enumerate(foundation_data, 1):
            if self._process_single_foundation(foundation_item, total, idx):
                successful_rerankings += 1
        
        logger.info("Rerank processing completed. Successfully processed %d out of %d foundations.", 
                   successful_rerankings, total)