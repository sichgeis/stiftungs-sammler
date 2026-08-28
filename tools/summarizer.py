import os
import json
from openai import OpenAI
from dotenv import load_dotenv
from pymongo import MongoClient
from datetime import datetime, UTC
from concurrent.futures import ThreadPoolExecutor
from logger_config import logger

class Summarizer:
    """
    Summarizes foundation documents using OpenAI model to create fact sheets.
    """
    def __init__(self, model=None):
        """
        Initialize the Summarizer with the given model.
        
        Args:
            model (str): The OpenAI model to use for summarization. If None, uses SUMMARY_MODEL from env
        """
        load_dotenv()
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model = model or os.getenv("SUMMARY_MODEL", "o4-mini")
        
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
            self.foundation_names_collection = self.db['foundation_names']
            self.summaries_collection = self.db['summaries']
            self.projects_collection = self.db['projects']
            self.foundations_collection = self.db['foundations']
            
            # Create indexes if they don't exist
            self.foundations_collection.create_index([('foundation_name', 1)])
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
        
        # Determine project root (two levels up from this script)
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
            
        # Load the schema using path from environment variable
        schema_path = os.getenv('FOUNDATION_FACTSHEET_SCHEMA', 'foundation-search-schema.json')
        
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
        
    def summarize_foundation(self, foundation_name):
        """
        Summarize a single foundation's documents into a fact sheet.
        
        Args:
            foundation_name (str): Name of the foundation to summarize
            
        Returns:
            dict: The summarized fact sheet and metadata
        """
        logger.info(f"Summarizing foundation: {foundation_name}")
        
        # Get the foundation name, projects and raw summary data from MongoDB
        foundation_name_doc = self.foundation_names_collection.find_one({"name": foundation_name})
        if not foundation_name_doc:
            logger.warning(f"No foundation name found in MongoDB for foundation: {foundation_name}")
            return None

        projects = self.projects_collection.find_one({"foundation_name": foundation_name})
        if not projects:
            logger.warning(f"No projects data found in MongoDB for foundation: {foundation_name}")
            return None

        summary = self.summaries_collection.find_one({"foundation_name": foundation_name})
        if not summary:
            logger.warning(f"No summary data found in MongoDB for foundation: {foundation_name}")
            return None

        # Get the display name, projects and raw summary if available
        display_name = foundation_name_doc.get("display_name", foundation_name)
        projects_content = projects.get("compressed_content", "")
        if not projects_content:
            logger.warning(f"No projects compressed content found in MongoDB for foundation: {foundation_name}")
        summary_content = summary.get("compressed_content", "")
        if not summary_content:
            logger.warning(f"No summary compressed content found in MongoDB for foundation: {foundation_name}")
        if not projects_content and not summary_content:
            logger.warning(f"No projects or summary compressed content found in MongoDB for foundation: {foundation_name}")
            return None
        
        # Create prompt for the LLM
        prompt = f"""<ALLGEMEINE STIFTUNGSDATEN>
{summary_content}
</ALLGEMEINE STIFTUNGSDATEN>

<PROJEKTE>
{projects_content}
</PROJEKTE>

<DEINE AUFGABE>
Erstelle einen ausführlichen Steckbrief für die Stiftung "{display_name}".
Achte darauf, dass keine relevante Informationen verloren gehen
Deine Antwort soll in form eines JSON-Objekts sein.
Die genaue Beschreibung der JSON-Objekte Properties findest du im Schema.
</DEINE AUFGABE>"""

        try:
            # Call the OpenAI API with structured output
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": """Du bist ein Experte für Stiftungen in Deutschland.
Deine Aufgabe ist es, aus den gegebenen Informationen einen strukturierten Steckbrief einer Stiftung als JSON-Objekt zu erstellen.
Erstelle den Steckbrief so detailliert wie möglich basierend auf den verfügbaren Informationen.
Wenn du zu einer interessanten Information keine passende Property findest, schreibe diese Information in die Property "additionalInformation".
Verwende ausschließlich Informationen aus den bereitgestellten Quellen.
Wenn du keine Informationen aus den Quellen findest, dann schreibe 'Unbekannt' für diese Property in der JSON-Antwort.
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
            factsheet_data = json.loads(response.choices[0].message.content)

            # Add the `bundesland` from foundation_names collection
            factsheet_data["bundesland"] = foundation_name_doc.get("bundesland", "Unbekannt")
            
            # Create metadata JSON
            metadata = {
                "foundation_name": foundation_name,
                "display_name": display_name,
                "factsheet_data": factsheet_data,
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
            self.foundations_collection.update_one(
                {"foundation_name": foundation_name},
                {"$set": metadata},
                upsert=True
            )
                
            logger.info(f"Factsheet created for {foundation_name} and saved to MongoDB")
            return metadata
            
        except Exception as e:
            logger.error(f"Error creating factsheet for {foundation_name}: {e}")
            return None
    
    def _process_foundation(self, foundation_name, missing_only=False):
        """
        Process a single foundation, checking if it should be skipped.
        
        Args:
            foundation_name (str): Name of the foundation to process
            missing_only (bool): If True, only process if no existing summary
            
        Returns:
            bool: True if processed successfully, False otherwise
        """
        # Skip if summary exists in MongoDB and missing_only is True
        if missing_only:
            existing_summary = self.foundations_collection.find_one({"foundation_name": foundation_name})
            if existing_summary:
                logger.info(f"Skipping {foundation_name} - summary already exists in MongoDB")
                return False
                
        result = self.summarize_foundation(foundation_name)
        return result is not None
    
    def process_all(self, missing_only=False, batch_size=None):
        """
        Process foundations in the extract_results collection using parallel execution.
        
        Args:
            missing_only (bool): If True, only process foundations without existing summaries
            batch_size (int, optional): If provided, only process up to this many foundations
                that haven't been summarized yet. If None, process all foundations.
        
        Returns:
            int: Number of foundations processed
        """
        # Get all foundation names from foundation_names collection
        pipeline = [
            {"$group": {"_id": "$name"}}
        ]
        all_foundation_names = [doc["_id"] for doc in self.foundation_names_collection.aggregate(pipeline)]
        logger.info(f"Found {len(all_foundation_names)} foundations in MongoDB foundation_names collection")
        
        # If batch_size is specified and missing_only is True, filter to get only foundations without summaries
        if batch_size is not None and missing_only:
            foundation_names = []
            for name in all_foundation_names:
                existing_summary = self.foundations_collection.find_one({"foundation_name": name})
                if not existing_summary:
                    foundation_names.append(name)
                    if len(foundation_names) >= batch_size:
                        break
            logger.info(f"Selected {len(foundation_names)} foundations without existing summaries (batch size: {batch_size})")
        elif batch_size is not None:
            # If missing_only is False but batch_size is specified, just take the first batch_size foundations
            foundation_names = all_foundation_names[:batch_size]
            logger.info(f"Selected first {len(foundation_names)} foundations (batch size: {batch_size})")
        else:
            # Process all foundations
            foundation_names = all_foundation_names
        
        # Process foundations in parallel using ThreadPoolExecutor with 20 threads
        max_workers = 10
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
        
        count = len(results)
        logger.info(f"Processed {count} foundations in parallel")
        return count

    def _validate_factsheet(self, factsheet_data):
        """
        Validate the factsheet data to ensure it contains meaningful information.
        
        Args:
            factsheet_data (dict): The factsheet data to validate
            
        Returns:
            bool: True if valid, False otherwise
        """
        # Check if data is None or empty
        if not factsheet_data:
            logger.error("Factsheet data is None or empty")
            return False
            
        if not isinstance(factsheet_data, dict):
            logger.error("Factsheet data is not a dictionary")
            return False
            
        # Check if the dictionary is empty
        if not factsheet_data.keys():
            logger.error("Factsheet data dictionary is empty")
            return False
            
        # Check for required fields (adjust these based on your schema requirements)
        required_fields = ['identificationData', 'sources']
        for field in required_fields:
            if not factsheet_data.get(field):
                logger.error(f"Missing or empty required field: {field}")
                return False
                
        # Check if there's meaningful content (at least some fields with non-empty values)
        non_empty_fields = 0
        for key, value in factsheet_data.items():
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
            logger.error(f"Insufficient meaningful content in factsheet (found {non_empty_fields} non-empty fields)")
            return False
            
        # Log successful validation with field count
        logger.info(f"Factsheet validation successful with {non_empty_fields} non-empty fields")
        return True