import json
import http.client
from datetime import datetime
import os
import re
from tenacity import retry, stop_after_attempt, wait_exponential
from pymongo import MongoClient
from concurrent.futures import ThreadPoolExecutor
from logger_config import logger

class Searcher:
    def __init__(self):

        # MongoDB setup with authentication
        mongo_uri = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
        mongo_username = os.getenv('MONGO_INITDB_ROOT_USERNAME')
        mongo_password = os.getenv('MONGO_INITDB_ROOT_PASSWORD')

        # Serper API key
        api_key = os.getenv('SERPER_API_KEY')

        self.api_key = api_key
        self.language = os.getenv('SEARCH_LANGUAGE', 'de')
        self.country = os.getenv('SEARCH_COUNTRY', 'de')
        self.num_results = os.getenv('SEARCH_NUM_RESULTS', 10)

        # MongoDB setup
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
            self.names_collection = self.db['foundation_names']
            self.results_collection = self.db['search_results']
            
            # Create indexes if they don't exist
            self.results_collection.create_index([('name', 1), ('timestamp', -1)])
            
            logger.info("Successfully connected to MongoDB")
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise
            
        logger.info("Initialized Searcher with language: %s, country: %s", self.language, self.country)

    def sanitize_query(self, query):
        """Sanitize the search query by replacing special characters with whitespace"""
        # Define a regex pattern with all the symbols to replace.
        # Here we replace +, -, ", *, ~, :, (, ), [, ], {, }, |, &, !, ? with a space
        pattern = r'[+\-"*~:\(\)\[\]\{\}|&!?]'

        # Replace any occurrence of the pattern with a space
        cleaned = re.sub(pattern, ' ', query)

        # Normalize whitespace (remove extra spaces)
        return ' '.join(cleaned.split())
        
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def search_with_serper(self, query):
        """Perform search using serper.dev Google Search API"""
        logger.info("Searching for query: %s", query)
        
        # Sanitize the query before sending it to the API
        sanitized_query = self.sanitize_query(query)
        logger.info("Sanitized query: %s", sanitized_query)
        
        try:
            conn = http.client.HTTPSConnection("google.serper.dev")
            payload = json.dumps({
                "q": sanitized_query,
                "location": self.country,
                "gl": self.country,
                "hl": self.language,
                "num": self.num_results
            })
            headers = {
                'X-API-KEY': self.api_key,
                'Content-Type': 'application/json'
            }
            
            conn.request("POST", "/search", payload, headers)
            res = conn.getresponse()
            data = res.read()
            response_data = json.loads(data.decode("utf-8"))
            
            # Extract organic results
            organic_results = response_data.get('organic', [])
            
            # Also include answer box if available
            answer_box = response_data.get('answerBox')
            if answer_box and answer_box.get('title') and answer_box.get('link') and answer_box.get('snippet'):
                # Format answer box to match organic results structure
                answer_box_result = {
                    'title': answer_box.get('title'),
                    'link': answer_box.get('link'),
                    'snippet': answer_box.get('snippet'),
                    'position': 0  # Give it top position
                }
                # Insert at the beginning of results
                organic_results.insert(0, answer_box_result)
            
            # Validate that we have meaningful results
            if not organic_results:
                logger.warning("No results found for query: %s", query)
                return None
            
            # Transform results to match expected format
            valid_results = []
            for result in organic_results:
                # skip youtube results
                if "youtube" in result["link"]:
                    continue
                if result.get("title") and result.get("link") and result.get("snippet"):
                    valid_results.append({
                        "title": result.get("title"),
                        "link": result.get("link"),
                        "snippet": result.get("snippet")
                    })
            
            if not valid_results:
                logger.warning("No valid results (with title, URL, and content) found for query: %s", query)
                return None
                
            logger.info("Found %d valid results for query: %s", len(valid_results), query)
            # Return both the results and the query information
            return {
                "results": valid_results,
                "display_name": query,
                "sanitized_query": sanitized_query
            }
            
        except http.client.HTTPException as e:
            logger.error("HTTP Error: Could not connect to serper.dev: %s", str(e))
            return None
        except json.JSONDecodeError as e:
            logger.error("JSON Decode Error: Could not parse serper.dev response: %s", str(e))
            return None
        except Exception as e:
            logger.error("Unexpected error during search: %s", str(e))
            return None

    def read_names_from_mongodb(self):
        """Read foundation names from MongoDB"""
        logger.info("Reading foundation names from MongoDB")
        try:
            # Get all foundation names from the collection
            cursor = self.names_collection.find({}, {'name': 1, '_id': 0})
            names = [doc['name'] for doc in cursor]
            
            if not names:
                logger.warning("No foundation names found in MongoDB")
            else:
                logger.info("Successfully read %d names from MongoDB", len(names))
            return names
        except Exception as e:
            logger.error("Error reading names from MongoDB: %s", str(e))
            return []

    def write_results_to_mongodb(self, name, results, project_results=None, display_name=None, sanitized_query=None, project_sanitized_query=None):
        """Write search results to MongoDB"""
        # Don't create output if there are no valid results for either search
        if not results and not project_results:
            logger.warning("No results to write for %s", name)
            return
        
        try:
            timestamp = datetime.now()
            
            # Format standard search results
            formatted_results = []
            if results:
                formatted_results = [
                    {
                        "title": result.get("title", "N/A"),
                        "link": result.get("link", "N/A"),
                        "snippet": result.get("snippet", "N/A")
                    }
                    for result in results
                ]
            
            # Format project search results
            formatted_project_results = []
            if project_results:
                formatted_project_results = [
                    {
                        "title": result.get("title", "N/A"),
                        "link": result.get("link", "N/A"),
                        "snippet": result.get("snippet", "N/A")
                    }
                    for result in project_results
                ]
            
            # Check if a record already exists for this foundation
            existing_record = self.results_collection.find_one({"name": name})
            
            if existing_record:
                # Update existing record
                update_data = {"timestamp": timestamp}
                
                # Only update fields that have new data
                if formatted_results:
                    update_data["results"] = formatted_results
                if formatted_project_results:
                    update_data["project_results"] = formatted_project_results
                if display_name:
                    update_data["display_name"] = display_name
                if sanitized_query:
                    update_data["sanitized_query"] = sanitized_query
                if project_sanitized_query:
                    update_data["project_sanitized_query"] = project_sanitized_query
                
                result = self.results_collection.update_one(
                    {"_id": existing_record["_id"]},
                    {"$set": update_data}
                )
                logger.info("Updated record for %s with %d standard results and %d project results", 
                           name, len(formatted_results) if formatted_results else 0, 
                           len(formatted_project_results) if formatted_project_results else 0)
            else:
                # Create new record
                document = {
                    "name": name,
                    "timestamp": timestamp
                }
                
                # Add results if available
                if formatted_results:
                    document["results"] = formatted_results
                if formatted_project_results:
                    document["project_results"] = formatted_project_results
                
                # Add query information if provided
                if display_name:
                    document["display_name"] = display_name
                if sanitized_query:
                    document["sanitized_query"] = sanitized_query
                if project_sanitized_query:
                    document["project_sanitized_query"] = project_sanitized_query
                
                result = self.results_collection.insert_one(document)
                logger.info("Created new record for %s with %d standard results and %d project results (ID: %s)", 
                           name, len(formatted_results) if formatted_results else 0, 
                           len(formatted_project_results) if formatted_project_results else 0,
                           result.inserted_id)
                
        except Exception as e:
            logger.error("Error writing results: %s", str(e))

    def get_missing_names(self):
        """Return list of names from MongoDB that are missing either standard or project search results"""
        logger.info("Checking for names with missing search results in MongoDB")
        
        # Get all foundation names from the collection with both name and display_name fields
        cursor = self.names_collection.find({}, {'name': 1, 'display_name': 1, '_id': 0})
        names_data = list(cursor)
        
        missing_names_data = []
        
        for name_data in names_data:
            name = name_data.get('name')
            # Get the record for this foundation if it exists
            record = self.results_collection.find_one({"name": name})
            
            # Add to missing list if:
            # 1. No record exists at all, or
            # 2. Record exists but is missing standard results, or
            # 3. Record exists but is missing project results
            if not record:
                logger.debug("No record found for %s, adding to missing list", name)
                missing_names_data.append(name_data)
            elif not record.get('results') or len(record.get('results', [])) == 0:
                logger.debug("Standard search results missing for %s, adding to missing list", name)
                missing_names_data.append(name_data)
            elif not record.get('project_results') or len(record.get('project_results', [])) == 0:
                logger.debug("Project search results missing for %s, adding to missing list", name)
                missing_names_data.append(name_data)
                
        logger.info("Found %d names with missing results out of %d total names", len(missing_names_data), len(names_data))
        return missing_names_data

    def _process_single_name(self, name_data, total_names, idx):
        """Process search for a single name and write results to MongoDB"""
        name = name_data.get('name')
        display_name = name_data.get('display_name', name)  # Use display_name if available, otherwise fallback to name
        
        logger.info("Processing %d/%d: %s (display name: %s)", idx, total_names, name, display_name)
        
        # Check if the foundation already exists in the database
        existing_record = self.results_collection.find_one({"name": name})
        
        # Initialize flags to track what searches need to be performed
        needs_standard_search = True
        needs_project_search = True
        
        if existing_record:
            # Check if standard search results already exist
            if existing_record.get('results') and len(existing_record.get('results')) > 0:
                needs_standard_search = False
                logger.info("Standard search results already exist for %s", name)
            
            # Check if project search results already exist
            if existing_record.get('project_results') and len(existing_record.get('project_results')) > 0:
                needs_project_search = False
                logger.info("Project search results already exist for %s", name)
        
        # Perform standard search if needed
        standard_search_result = None
        if needs_standard_search:
            logger.info("Performing standard search for %s", display_name)
            standard_search_result = self.search_with_serper(display_name)
        
        # Perform project search if needed
        project_search_result = None
        if needs_project_search:
            project_query = f"{display_name} geförderte Projekte"
            logger.info("Performing project search for %s", project_query)
            project_search_result = self.search_with_serper(project_query)
        
        # Write results to MongoDB
        if standard_search_result or project_search_result:
            self.write_results_to_mongodb(
                name,  # Store results under the friendly name
                standard_search_result["results"] if standard_search_result else (existing_record.get('results', []) if existing_record else []),
                project_results=project_search_result["results"] if project_search_result else (existing_record.get('project_results', []) if existing_record else []),
                display_name=display_name,
                sanitized_query=standard_search_result["sanitized_query"] if standard_search_result else (existing_record.get('sanitized_query') if existing_record else None),
                project_sanitized_query=project_search_result["sanitized_query"] if project_search_result else None
            )
            return True
        elif existing_record:
            # If we have an existing record but no new searches were performed, consider it a success
            return True
        else:
            logger.warning("Skipping output creation for %s due to invalid or missing results", name)
            return False
            
    def process_search(self, sleep_duration, missing_only=False):
        """Process search for all names or only missing ones based on missing_only flag
        using parallel execution with ThreadPoolExecutor"""
        if missing_only:
            names_data = self.get_missing_names()
        else:
            # Get all foundation names from the collection with both name and display_name fields
            cursor = self.names_collection.find({}, {'name': 1, 'display_name': 1, '_id': 0})
            names_data = list(cursor)
        
        if not names_data:
            logger.warning("No names found to process" if not missing_only else "No missing names found - all names have search results")
            return
            
        total_names = len(names_data)
        logger.info("Found %d %snames to process", total_names, 'missing ' if missing_only else '')
        
        successful_searches = 0
        
        # Use ThreadPoolExecutor to run searches in parallel
        with ThreadPoolExecutor(max_workers=5) as executor:
            # Create a list of tuples with (name_data, total_names, idx) for each name
            tasks = [(name_data, total_names, idx) for idx, name_data in enumerate(names_data, 1)]
            
            # Submit all tasks to the executor
            futures = [executor.submit(self._process_single_name, name_data, total_names, idx) 
                      for name_data, total_names, idx in tasks]
            
            # Process results as they complete
            for future in futures:
                try:
                    result = future.result()
                    if result:
                        successful_searches += 1
                except Exception as e:
                    logger.error(f"Error in parallel search execution: {e}")
        
        logger.info("Search completed. Successfully processed %d out of %d %snames.", 
                   successful_searches, total_names, 'missing ' if missing_only else '')