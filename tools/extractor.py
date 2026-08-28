import time
import os
import random
from typing import List, Literal, Tuple, Dict, Optional, Union
from pymongo import MongoClient
from datetime import datetime, UTC
from concurrent.futures import ThreadPoolExecutor

from .scraper.beautiful_soup.beautiful_soup import BeautifulSoupScraper
from .scraper.firecrawl.firecrawl import FirecrawlScraper
from .scraper.tavily_extract.tavily_extract import TavilyExtract
from .scraper.pymupdf.pymupdf import PyMuPDFScraper
import requests

from logger_config import logger

class Extractor:
    def __init__(self):
        # MongoDB setup with authentication
        mongo_uri = os.getenv('MONGODB_URI', 'mongodb://localhost:27017')
        mongo_username = os.getenv('MONGO_INITDB_ROOT_USERNAME')
        mongo_password = os.getenv('MONGO_INITDB_ROOT_PASSWORD')
        
        # Minimum content length for valid extraction (in characters)
        self.MIN_CONTENT_LENGTH = 100
        # Maximum content length to prevent storing excessive data (in characters)
        self.MAX_CONTENT_LENGTH = 1_000_000_000
        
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
            self.scrapes_collection = self.db['successful_scrapes']
            self.rerank_results_collection = self.db['rerank_results']
            self.extract_results_collection = self.db['extract_results']
            
            # Create indexes if they don't exist
            self.extract_results_collection.create_index([('name', 1)])
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise

        # Create a session for reuse
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })

    def is_valid_content(self, content: str, title: str, url: str = None) -> Tuple[bool, str]:
        """
        Validate the extracted content and title.
        
        Args:
            content: The extracted content to validate
            title: The extracted title
            url: The URL of the document, used as fallback if title is missing
            
        Returns:
            Tuple[bool, str]: (is_valid, reason)
        """
        # If title is missing but URL is provided, use URL as the title
        if not title and url:
            title = url
            
        if not content:
            return False, "Missing content"
            
        if len(content.strip()) < self.MIN_CONTENT_LENGTH:
            return False, f"Content too short (min {self.MIN_CONTENT_LENGTH} chars)"
            
        if len(content) > self.MAX_CONTENT_LENGTH:
            return False, f"Content too long (max {self.MAX_CONTENT_LENGTH} chars)"
            
        # Check for common invalid content patterns
        if content.count('404') > 0 and len(content) < 1000:
            return False, "Likely 404 error page"
            
        if content.lower().count('access denied') > 0 or content.lower().count('forbidden') > 0:
            return False, "Access denied/forbidden content"
            
        # Check if content is mostly HTML/JavaScript
        if content.count('<') > len(content) / 100 or content.count('{') > len(content) / 100:
            return False, "Content appears to be mostly HTML/JavaScript"
            
        return True, "Content valid"

    def store_successful_scrape(self, url: str, title: str, scraper_type: str, content: str) -> bool:
        """
        Store a successful scrape in MongoDB if content is valid.
        
        Returns:
            bool: Whether the storage was successful
        """
        # If title is missing or empty, use URL instead
        if not title:
            title = url
            
        is_valid, reason = self.is_valid_content(content, title, url)
        if not is_valid:
            logger.warning(f"Content validation failed for {url}: {reason}")
            return False
            
        try:
            scrape_record = {
                'url': url,
                'title': title,
                'content': content,
                'scraper_type': scraper_type,
                'scraped_at': datetime.now(UTC),
            }
            self.scrapes_collection.update_one(
                {'url': url},
                {'$set': scrape_record},
                upsert=True
            )
            return True
        except Exception as e:
            logger.error(f"Failed to store scrape in MongoDB for {url}: {e}")
            return False

    def get_scraper(self, url: str, scraper_type: Literal['tavily', 'firecrawl', 'beautifulsoup', 'pymupdf']):
        """Get the appropriate scraper instance based on the type"""
        if scraper_type == 'tavily':
            return TavilyExtract(url, session=self.session)
        elif scraper_type == 'firecrawl':
            return FirecrawlScraper(url)
        elif scraper_type == 'pymupdf':
            return PyMuPDFScraper(url, session=self.session)
        else:  # beautifulsoup
            return BeautifulSoupScraper(url, session=self.session)

    def get_existing_scrape(self, url: str) -> dict | None:
        """Check if a URL has already been successfully scraped and stored in MongoDB"""
        existing_scrape = self.scrapes_collection.find_one({'url': url})
        if existing_scrape:
            title = existing_scrape['title']
            # If title is missing or empty in the cached result, use URL instead
            if not title:
                title = url
                
            return {
                'url': existing_scrape['url'],
                'content': existing_scrape['content'],
                'title': title,
                'status': 'success',
                'from_cache': True
            }
        return None

    def scrape_single_url(self, url: str, max_retries: int = 3, retry_delay: int = 2) -> Optional[Dict[str, Union[str, bool]]]:
        """Scrape content from a single URL with retry mechanism
        
        Args:
            url: The URL to scrape
            max_retries: Maximum number of retry attempts
            retry_delay: Initial delay between retries in seconds (will increase exponentially)
            
        Returns:
            Dictionary with scraped content or None if all attempts failed
        """
        # First check if we already have this URL in MongoDB
        existing_result = self.get_existing_scrape(url)
        if existing_result:
            logger.info(f"Using cached result from MongoDB for URL: {url}")
            is_valid, reason = self.is_valid_content(existing_result['content'], existing_result['title'], existing_result['url'])
            if is_valid:
                return existing_result
            else:
                logger.warning(f"Cached content validation failed for {url}: {reason}")
                return None

        # Determine scraper type based on URL
        scraper_type = 'pymupdf' if '.pdf' in url.lower() else 'beautifulsoup'
        
        # Implement retry with exponential backoff
        retry_count = 0
        current_delay = retry_delay
        
        while retry_count <= max_retries:
            try:
                if retry_count > 0:
                    logger.info(f"Retry attempt {retry_count}/{max_retries} for URL: {url}")
                else:
                    logger.info(f"Scraping URL with {scraper_type}: {url}")
                
                # Add a small random delay to avoid overwhelming the server
                if retry_count > 0:
                    jitter = random.uniform(0.5, 1.5)  # Add randomness to avoid thundering herd
                    time.sleep(current_delay * jitter)
                
                scraper = self.get_scraper(url, scraper_type)
                content, title = scraper.scrape()
                
                # Validate content before storing
                is_valid, reason = self.is_valid_content(content, title, url)
                if not is_valid:
                    logger.warning(f"Content validation failed for {url}: {reason}")
                    # Some validation failures are permanent (like content too short)
                    # Don't retry these
                    if "too short" in reason or "too long" in reason:
                        return None
                    # For other validation failures, retry
                    retry_count += 1
                    current_delay *= 2  # Exponential backoff
                    continue
                
                # If title is missing or empty, use URL instead
                if not title:
                    title = url
                    
                # Store successful scrape in MongoDB
                if self.store_successful_scrape(url, title, scraper_type, content):
                    return {
                        'url': url,
                        'content': content,
                        'title': title,
                        'status': 'success',
                        'from_cache': False
                    }
                return None
                
            except Exception as e:
                retry_count += 1
                if retry_count <= max_retries:
                    logger.warning(f"Error scraping URL {url} (attempt {retry_count}/{max_retries}): {e}")
                    current_delay *= 2  # Exponential backoff
                else:
                    logger.error(f"Failed to scrape URL {url} after {max_retries} attempts: {e}")
                    return None
        
        return None

    def scrape_urls(self, urls: List[str], max_retries: int = 2, retry_delay: int = 2) -> List[dict]:
        """Scrape content from a list of URLs with retry mechanism
        
        Args:
            urls: List of URLs to scrape
            max_retries: Maximum number of retry attempts per URL
            retry_delay: Initial delay between retries in seconds (will increase exponentially)
            
        Returns:
            List of dictionaries with scraped content
        """
        results = []
        valid_results = 0
        
        logger.info(f"Preparing to extract text from {len(urls)} URLs")
        
        for url in urls:
            result = self.scrape_single_url(url, max_retries, retry_delay)
            if result:
                results.append(result)
                valid_results += 1
        
        logger.info(f"Successfully extracted {valid_results} valid results out of {len(urls)} URLs")
        return results if valid_results > 0 else []



    def get_latest_rerank_result(self, name: str) -> dict:
        """
        Get the latest rerank result for a foundation from MongoDB
        
        Args:
            name: Name of the foundation (friendly name)
            
        Returns:
            Dictionary containing the rerank result document
        """
        try:
            # Get the most recent rerank result document for this foundation
            latest_result = self.rerank_results_collection.find_one(
                {"name": name},
                sort=[("timestamp", -1)]
            )
            
            if not latest_result:
                logger.warning(f"No rerank results found for foundation: {name}")
                return None
                
            return latest_result
            
        except Exception as e:
            logger.error(f"Error getting latest rerank results for {name}: {e}")
            return None

    def write_extraction_to_mongodb(self, name: str, results: Dict[str, List[dict]], display_name: str = None) -> str:
        """
        Write extraction results to MongoDB
        
        Args:
            name: Name of the foundation (friendly name)
            results: Dictionary with 'standard_results' and 'project_results' lists
            display_name: Original display name of the foundation
            
        Returns:
            ID of the inserted document
        """
        # Get standard and project results
        standard_results = results.get('standard_results', [])
        project_results = results.get('project_results', [])
        
        # Don't create output if there are no valid results in either category
        if not standard_results and not project_results:
            logger.warning(f"No extraction results to write for {name}")
            return None
        
        try:
            timestamp = datetime.now(UTC)
            
            document = {
                "name": name,
                "timestamp": timestamp
            }
            
            # Add results if available
            if standard_results:
                document["standard_results"] = standard_results
            
            if project_results:
                document["project_results"] = project_results
            
            # Add display_name if provided
            if display_name:
                document["display_name"] = display_name
            
            result = self.extract_results_collection.update_one(
                {"name": name},
                {"$set": document},
                upsert=True
            )
            
            logger.info(f"Successfully wrote {len(standard_results)} standard extraction results and {len(project_results)} project extraction results to MongoDB for {name}")
            return str(result.upserted_id if result.upserted_id else result.modified_count)
                
        except Exception as e:
            logger.error(f"Error writing extraction results: {e}")
            return None

    def process(self, name: str, display_name: str = None) -> None:
        """
        Process the latest rerank result for a given foundation
        
        Args:
            name: Name of the foundation (friendly name)
            display_name: Display name of the foundation
        """
        logger.info(f"Processing latest rerank for: {name}")
        
        try:
            # Get the latest rerank result from MongoDB
            rerank_data = self.get_latest_rerank_result(name)
            if not rerank_data:
                logger.warning(f"No rerank data found for {name}")
                return
                
            # If display_name wasn't provided, try to get it from rerank data
            if not display_name and "display_name" in rerank_data:
                display_name = rerank_data["display_name"]
            
            # Initialize results dictionary
            all_results = {
                'standard_results': [],
                'project_results': []
            }
            
            # Process standard URLs if available
            standard_urls = rerank_data.get('standard_urls', [])
            if standard_urls:
                logger.info(f"Found {len(standard_urls)} standard URLs in rerank results")
                standard_results = self.scrape_urls(standard_urls)
                if standard_results:
                    all_results['standard_results'] = standard_results
                else:
                    logger.warning("No valid content was extracted from standard URLs")
            else:
                logger.warning("No standard URLs found in rerank results")
            
            # Process project URLs if available
            project_urls = rerank_data.get('project_urls', [])
            if project_urls:
                logger.info(f"Found {len(project_urls)} project URLs in rerank results")
                project_results = self.scrape_urls(project_urls)
                if project_results:
                    all_results['project_results'] = project_results
                else:
                    logger.warning("No valid content was extracted from project URLs")
            else:
                logger.warning("No project URLs found in rerank results")
            
            # Save to MongoDB if we have any results
            if all_results['standard_results'] or all_results['project_results']:
                self.write_extraction_to_mongodb(name, all_results, display_name)
            else:
                logger.warning("No valid content was extracted from any URLs")
                
        except Exception as e:
            logger.error(f"Error processing rerank results: {e}")
            raise

    def get_foundations_without_extraction_results(self) -> List[Dict]:
        """
        Get list of foundation names that have rerank results but no extraction results yet.
        
        Returns:
            List of dictionaries containing foundation names and display names that need extraction
        """
        logger.info("Finding foundations with rerank results but no extraction results")
        
        try:
            # Find all foundation names with rerank results (either standard or project URLs)
            rerank_pipeline = [
                {"$match": {"$or": [{"standard_urls": {"$exists": True, "$ne": []}}, {"project_urls": {"$exists": True, "$ne": []}}]}},
                {"$group": {"_id": "$name", "display_name": {"$first": "$display_name"}}}
            ]
            foundations_with_rerank = list(self.rerank_results_collection.aggregate(rerank_pipeline))
            
            # Find all foundation names with extraction results
            extract_pipeline = [
                {"$group": {"_id": "$name"}}
            ]
            foundations_with_extract = list(self.extract_results_collection.aggregate(extract_pipeline))
            
            # Convert to sets for faster lookup
            rerank_names = {doc["_id"] for doc in foundations_with_rerank}
            extract_names = {doc["_id"] for doc in foundations_with_extract}
            
            # Find names that have rerank results but no extraction results
            missing_names = rerank_names - extract_names
            
            # Create result list with name and display_name
            missing_names_data = []
            for name in missing_names:
                # Find the corresponding rerank document to get the display_name
                rerank_doc = next((doc for doc in foundations_with_rerank if doc["_id"] == name), None)
                if rerank_doc and "display_name" in rerank_doc:
                    missing_names_data.append({"name": name, "display_name": rerank_doc["display_name"]})
                else:
                    # If no display_name found, just use the name as both name and display_name
                    missing_names_data.append({"name": name, "display_name": name})
            
            logger.info(f"Found {len(missing_names_data)} foundations with rerank results that need extraction")
            return missing_names_data
            
        except Exception as e:
            logger.error(f"Error finding foundations without extraction results: {e}")
            return []

    def _process_single_foundation(self, foundation, total, idx):
        """
        Process a single foundation's rerank results
        Args:
            foundation: Dictionary containing foundation data
            total: Total number of foundations to process
            idx: Current index for logging purposes
            
        Returns:
            bool: Whether processing was successful
        """
        name = foundation.get('name')
        display_name = foundation.get('display_name', name)
        
        logger.info(f"Processing extractions for: {name} (display name: {display_name}) ({idx}/{total})")
        
        try:
            self.process(name, display_name)
            return True
        except Exception as e:
            logger.error(f"Error processing {name}: {str(e)}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            return False

    def process_all(self, missing_only: bool = False) -> None:
        """
        Process all rerank results from MongoDB in parallel using ThreadPoolExecutor
        
        Args:
            missing_only: If True, only process rerank results that don't have extraction results yet
        """
        logger.info(f"\nStarting to process {'missing' if missing_only else 'all'} rerank results...")
        
        if missing_only:
            foundations_to_process = self.get_foundations_without_extraction_results()
            if not foundations_to_process:
                logger.info("No missing extractions found - all rerank results have been processed")
                return
        else:
            # Process all foundations with rerank results
            pipeline = [
                {"$group": {"_id": "$name", "display_name": {"$first": "$display_name"}}}
            ]
            
            foundations_to_process = []
            for doc in self.rerank_results_collection.aggregate(pipeline):
                foundation = {"name": doc["_id"]}
                if "display_name" in doc:
                    foundation["display_name"] = doc["display_name"]
                else:
                    foundation["display_name"] = doc["_id"]
                foundations_to_process.append(foundation)
        
        total = len(foundations_to_process)
        successful_extractions = 0
        
        # Use ThreadPoolExecutor to run extractions in parallel
        with ThreadPoolExecutor(max_workers=100) as executor:
            # Create a list of tuples with (foundation, total, idx) for each foundation
            tasks = [(foundation, total, idx) for idx, foundation in enumerate(foundations_to_process, 1)]
            
            # Submit all tasks to the executor
            futures = [executor.submit(self._process_single_foundation, foundation, total, idx) 
                      for foundation, total, idx in tasks]
            
            # Process results as they complete
            for future in futures:
                try:
                    result = future.result()
                    if result:
                        successful_extractions += 1
                except Exception as e:
                    logger.error(f"Error in parallel extraction execution: {e}")
        
        logger.info(f"\nAll extractions completed. Successfully processed {successful_extractions} out of {total} {'missing ' if missing_only else ''}foundations.")