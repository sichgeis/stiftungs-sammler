import os
import json
from openai import OpenAI
import openai
from dotenv import load_dotenv
from pymongo import MongoClient
from datetime import datetime, UTC
from concurrent.futures import ThreadPoolExecutor
import backoff
from logger_config import logger

class Transformer:
    """
    Transforms foundation documents into semantic search data using OpenAI model.
    """
    def __init__(self, model=None):
        """
        Initialize the Transformer with the given model.
        
        Args:
            model (str): The OpenAI model to use for transformation. If None, uses TRANSFORM_MODEL from env
        """
        load_dotenv()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model or os.getenv("TRANSFORM_MODEL", "gpt-4o-mini")
        
        # For tracking rate limit issues across threads
        self._rate_limit_counter = 0
        
        # MongoDB setup with authentication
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
            self.foundations_collection = self.db['foundations']
            self.search_data_collection = self.db['foundation_search_data']
            
            # Create indexes if they don't exist
            self.search_data_collection.create_index([('foundation_name', 1)])
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
        
        # Determine project root (two levels up from this script)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            
        # Load the schema using path from environment variable
        schema_path = os.getenv('FOUNDATION_SEARCH_SCHEMA', 'foundation-search-schema.json')
        
        # Resolve schema path relative to project root
        absolute_schema_path = os.path.join(project_root, schema_path)
        
        try:
            with open(absolute_schema_path, 'r', encoding='utf-8') as f:
                self.schema = json.load(f)
            logger.info(f"Successfully loaded schema from: {absolute_schema_path}")
        except FileNotFoundError:
            error_msg = (
                f"Schema file not found: {absolute_schema_path}\n"
                f"Please ensure the file exists relative to project root: {project_root}"
            )
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        except json.JSONDecodeError as e:
            error_msg = f"Invalid JSON in schema file {absolute_schema_path}: {str(e)}"
            logger.error(error_msg)
            raise
        except Exception as e:
            error_msg = f"Error loading schema from {absolute_schema_path}: {str(e)}"
            logger.error(error_msg)
            raise
        
    @backoff.on_exception(backoff.expo, 
    openai.RateLimitError, max_tries=8, factor=2, jitter=backoff.full_jitter,
    on_backoff=lambda details: logger.warning(
        f"Rate limit hit, backing off for {details['wait']:.2f}s (attempt {details['tries']})"))
    def _call_openai_with_backoff(self, model, messages, response_format):
        """
        Call OpenAI API with exponential backoff for rate limit errors.
        
        Args:
            model (str): The OpenAI model to use
            messages (list): List of message dictionaries
            response_format (dict): Response format specification
            
        Returns:
            The API response
        """
        try:
            logger.info(f"Calling OpenAI API with model {model}")
            return self.client.chat.completions.create(
                model=model,
                messages=messages,
                response_format=response_format
            )
        except openai.RateLimitError as e:
            # Increment the rate limit counter to track how often we're hitting limits
            self._rate_limit_counter += 1
            if self._rate_limit_counter % 5 == 0:
                logger.warning(f"Hit rate limit {self._rate_limit_counter} times so far")
            # Re-raise to let the backoff decorator handle it
            raise
        
    def transform_foundation(self, foundation_name):
        """
        Transform a single foundation's data into semantic search data.
        
        Args:
            foundation_name (str): Name of the foundation to transform
            
        Returns:
            dict: The semantic search data
        """
        logger.info(f"Transforming foundation: {foundation_name}")
        
        # Get the foundation data from MongoDB
        foundation_data = self.foundations_collection.find_one({"foundation_name": foundation_name})
        if not foundation_data:
            logger.warning(f"No data found in MongoDB for foundation: {foundation_name}")
            return None
        
        # Get the display name if available
        display_name = foundation_data.get("display_name", foundation_name)
        
        # Get the factsheet data
        factsheet_data = foundation_data.get("factsheet_data")
        if not factsheet_data:
            logger.warning(f"No factsheet data found for foundation: {foundation_name}")
            return None
        
        # Remove the properties `verwirklichung` and `antragsmöglichkeit` from the property `identificationData` from factsheet_data
        factsheet_data["identificationData"].pop("verwirklichung", None)
        factsheet_data["identificationData"].pop("antragsmöglichkeit", None)

        # Create prompt for the LLM
        prompt = f"""Hier sind die Informationen über die Stiftung "{display_name}".
Erstelle semantische Suchdaten für diese Stiftung basierend auf dem Steckbrief.
        
Stiftungsinformationen:
        
{json.dumps(factsheet_data, indent=2, ensure_ascii=False)}
"""

        try:
            # Call the OpenAI API with structured output using backoff
            response = self._call_openai_with_backoff(
                model=self.model,
                messages=[
                    {"role": "system", "content": """Du bist ein Experte für Stiftungen in Deutschland.
Deine Aufgabe ist es, aus den gegebenen Stiftungsinformationen semantische Suchdaten als JSON-Objekt zu erstellen.
Diese Daten werden für die Suche nach passenden Stiftungen verwendet.
Erstelle die Suchdaten so präzise wie möglich basierend auf den verfügbaren Informationen.
Verwende ausschließlich Informationen aus den bereitgestellten Quellen.
Wenn du keine Informationen aus den Quellen findest, antworte mit "Unbekannt" in der JSON-Antwort.
Sei insbesondere bei der Verwirklichung und den Antragsmöglichkeiten vorsichtig. Falls du dir unsicher bist, dann antworte mit "Unbekannt".
Antworte immer in deutscher Sprache."""},
                    {"role": "user", "content": prompt}
                ],
                response_format={"type": "json_schema", "json_schema": self.schema}
            )
            
            # Log token usage
            prompt_tokens = response.usage.prompt_tokens
            completion_tokens = response.usage.completion_tokens
            total_tokens = response.usage.total_tokens
            
            # Calculate cost based on model
            if self.model == "o3-mini":
                prompt_cost = (prompt_tokens / 1_000_000) * 1.10  # $1.10 per 1M tokens
                completion_cost = (completion_tokens / 1_000_000) * 4.40  # $4.40 per 1M tokens
            elif self.model == "gpt-4o-mini":
                prompt_cost = (prompt_tokens / 1_000_000) * 0.15  # $0.15 per 1M tokens
                completion_cost = (completion_tokens / 1_000_000) * 0.60  # $0.60 per 1M tokens
            else:
                logger.warning(f"Unknown model {self.model}, using o3-mini pricing")
                prompt_cost = (prompt_tokens / 1_000_000) * 1.10
                completion_cost = (completion_tokens / 1_000_000) * 4.40
                
            total_cost = prompt_cost + completion_cost
            
            logger.info(f"Token usage for {foundation_name}: prompt={prompt_tokens}, completion={completion_tokens}, total={total_tokens}")
            logger.info(f"Request cost for {foundation_name} ({self.model}): ${total_cost:.6f} (prompt=${prompt_cost:.6f}, completion=${completion_cost:.6f})")
            
            # Parse the JSON response
            search_data = json.loads(response.choices[0].message.content)
            
            # Validate the search data
            if not self._validate_search_data(search_data):
                logger.warning(f"Generated search data for {foundation_name} failed validation")
                return None
            
            # Create metadata JSON
            metadata = {
                "model_used": self.model,
                "created_at": datetime.now(UTC),
                "token_usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": total_tokens,
                    "estimated_cost_usd": total_cost
                }
            }
            
            # Save to MongoDB
            # Create update document with search_data as flat top-level properties
            # and keep metadata as an object
            update_doc = {
                "$set": {
                    "foundation_name": foundation_name,
                    "display_name": display_name,
                    **search_data,  # Flatten search_data as top-level properties
                    "metadata": metadata  # Keep metadata as an object
                }
            }
            
            result = self.search_data_collection.update_one(
                {"foundation_name": foundation_name},
                update_doc,
                upsert=True
            )
                
            logger.info(f"Search data created for {foundation_name} and saved to MongoDB")
            return search_data
            
        except Exception as e:
            logger.error(f"Error creating search data for {foundation_name}: {e}")
            return None
    
    def _process_foundation(self, foundation_name, missing_only=False):
        """
        Process a single foundation, checking if it should be skipped.
        
        Args:
            foundation_name (str): Name of the foundation to process
            missing_only (bool): If True, only process if no existing search data
            
        Returns:
            bool: True if processed successfully, False otherwise
        """
        # Skip if search data exists in MongoDB and missing_only is True
        if missing_only:
            existing_data = self.search_data_collection.find_one({"foundation_name": foundation_name})
            if existing_data:
                logger.info(f"Skipping {foundation_name} - search data already exists in MongoDB")
                return False
                
        result = self.transform_foundation(foundation_name)
        return result is not None
    
    def process_all(self, missing_only=False):
        """
        Process all foundations in the foundations collection using parallel execution.
        
        Args:
            missing_only (bool): If True, only process foundations without existing search data
            
        Returns:
            int: Number of foundations processed
        """
        # Get all foundation names from foundations collection
        pipeline = [
            {"$group": {"_id": "$foundation_name"}}
        ]
        foundation_names = [doc["_id"] for doc in self.foundations_collection.aggregate(pipeline)]
        logger.info(f"Found {len(foundation_names)} foundations in MongoDB foundations collection")
        
        # Reset rate limit counter before starting batch processing
        self._rate_limit_counter = 0
        
        # Process foundations in parallel using ThreadPoolExecutor
        # Adjust max_workers to avoid overwhelming the API
        max_workers = min(20, len(foundation_names))
        logger.info(f"Processing foundations in parallel with {max_workers} threads")
        
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks to the executor
            future_to_name = {executor.submit(self._process_foundation, name, missing_only): name 
                             for name in foundation_names}
            
            # Process results as they complete
            for future in future_to_name:
                name = future_to_name[future]
                try:
                    result = future.result()
                    if result:
                        results.append(name)
                        logger.info(f"Successfully processed foundation: {name}")
                    else:
                        logger.info(f"Foundation not processed (skipped or failed): {name}")
                except Exception as e:
                    logger.error(f"Error processing foundation {name}: {e}")
            
            # Log rate limit statistics after all tasks complete
            if self._rate_limit_counter > 0:
                logger.warning(f"Hit rate limits {self._rate_limit_counter} times during processing")
        
        count = len(results)
        logger.info(f"Processed {count} foundations in parallel")
        return count

    def _validate_search_data(self, search_data):
        """
        Validate the search data to ensure it contains meaningful information.
        
        Args:
            search_data (dict): The search data to validate
            
        Returns:
            bool: True if valid, False otherwise
        """
        # Check if data is None or empty
        if not search_data:
            logger.error("Search data is None or empty")
            return False
            
        if not isinstance(search_data, dict):
            logger.error("Search data is not a dictionary")
            return False
            
        # Check if the dictionary is empty
        if not search_data.keys():
            logger.error("Search data dictionary is empty")
            return False
            
        # Check for required fields (based on the schema)
        required_fields = ['zusammenfassung', 'stichworte', 'verwirklichung', 'zielgruppe']
        for field in required_fields:
            if not search_data.get(field):
                logger.error(f"Missing or empty required field: {field}")
                return False
        
        # Validate stichworte is a non-empty array
        stichworte = search_data.get('stichworte', [])
        if not isinstance(stichworte, list) or not stichworte:
            logger.error("stichworte must be a non-empty array")
            return False
            
        # Remove duplicate entries from stichworte list
        if len(stichworte) != len(set(stichworte)):
            original_count = len(stichworte)
            # Use dict.fromkeys to preserve order while removing duplicates
            search_data['stichworte'] = list(dict.fromkeys(stichworte))
            new_count = len(search_data['stichworte'])
            logger.info(f"Removed {original_count - new_count} duplicate entries from stichworte list")
            
        # Check if there's meaningful content (at least some fields with non-empty values)
        non_empty_fields = 0
        for key, value in search_data.items():
            # Skip None values
            if value is None:
                continue
                
            # Check if string values are not just whitespace
            if isinstance(value, str) and not value.strip():
                continue
                
            # Check if lists/dicts are not empty
            if isinstance(value, (list, dict)) and not value:
                continue
                
            non_empty_fields += 1
            
        if non_empty_fields < 3:  # Require at least 3 non-empty fields
            logger.error(f"Insufficient meaningful content in search data (found {non_empty_fields} non-empty fields)")
            return False
            
        # Log successful validation with field count
        logger.info(f"Search data validation successful with {non_empty_fields} non-empty fields")
        return True

def main():
    """
    Main function to run the transformer.
    """
    transformer = Transformer()
    count = transformer.process_all(missing_only=True)
    logger.info(f"Transformer completed. Processed {count} foundations.")

if __name__ == "__main__":
    main()
