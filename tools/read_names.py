import os
import re
import unicodedata
from pymongo import MongoClient
from datetime import datetime
from logger_config import logger

class NameReader:
    def __init__(self):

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
            self.names_collection = self.db['foundation_names']
            
            # Create a unique index on the name field if it doesn't exist
            self.names_collection.create_index('name', unique=True)
        except Exception as e:
            logger.error(f"Failed to connect to MongoDB: {e}")
            raise

    def clean_international_text(self, text):
        """
        Simplify text to more compatible format while preserving German umlauts.
        
        Args:
            text (str): The text to simplify
            
        Returns:
            str: Simplified version of the text with German characters preserved
        """
        # Define mapping for German umlauts and other special characters
        char_map = {
            'ä': 'ae', 'ö': 'oe', 'ü': 'ue', 'ß': 'ss',
            'Ä': 'Ae', 'Ö': 'Oe', 'Ü': 'Ue',
            # Add more mappings as needed
        }
        
        # First replace German umlauts with their ASCII equivalents
        for char, replacement in char_map.items():
            text = text.replace(char, replacement)
            
        # Then normalize and remove remaining non-ASCII characters
        normalized = unicodedata.normalize('NFKD', text)
        ascii_text = normalized.encode('ASCII', 'ignore').decode('ASCII')
        
        return ascii_text
        
    def create_key_friendly_name(self, text):
        """
        Create a key-friendly version of a name by:
        1. Converting to ASCII
        2. Removing all non-alphanumeric characters
        3. Replacing whitespace with underscores
        
        Args:
            text (str): The original name
            
        Returns:
            str: A key-friendly version of the name
        """
        # First convert to ASCII using our existing method
        ascii_text = self.clean_international_text(text)
        
        # Convert to lowercase for consistency
        ascii_text = ascii_text.lower()
        
        # Replace whitespace with underscores
        # Replace dashes with underscores
        underscored = re.sub(r'\s+', '_', ascii_text)
        underscored = re.sub(r'\-', '_', underscored)
        
        # Remove all non-alphanumeric and non-underscore characters
        key_friendly = re.sub(r'[^a-z0-9_]', '', underscored)
        
        # Ensure we don't have multiple consecutive underscores
        key_friendly = re.sub(r'_+', '_', key_friendly)
        
        # Remove leading/trailing underscores
        key_friendly = key_friendly.strip('_')
        
        return key_friendly

    def process_file(self, input_file):
        """
        Read foundation names from a file and store them in MongoDB.
        Ensures that names are unique in the collection.
        Extracts the filename without extension as 'bundesland' property.
        Simplifies names to ASCII with minimal information loss.
        """
        try:
            with open(input_file, 'r', encoding='utf-8') as file:
                names = [line.strip() for line in file if line.strip()]
            
            # Get existing names from the database
            existing_names = set(doc['name'] for doc in self.names_collection.find({}, {'name': 1}))
            
            # Convert names from file to friendly names for comparison
            friendly_names = [(name, self.create_key_friendly_name(name)) for name in names]
            
            # Filter out names that already exist in the database by comparing friendly names
            unique_names = [original for original, friendly in friendly_names if friendly not in existing_names]
            
            if not unique_names:
                logger.info("No new unique foundation names to insert")
                return
            
            # Extract the filename without extension as bundesland
            filename = os.path.basename(input_file)
            bundesland = os.path.splitext(filename)[0]
            
            # Add timestamp, bundesland, and prepare documents
            documents = [{
                'name': self.create_key_friendly_name(name),  # Key-friendly name for easy reference
                'display_name': name,  # Original name for display purposes
                'ascii_name': self.clean_international_text(name),  # Store the ASCII version
                'bundesland': bundesland,
                'created_at': datetime.now()
            } for name in unique_names]
            
            # Insert documents into MongoDB
            result = self.names_collection.insert_many(documents)
            logger.info(f"Successfully inserted {len(result.inserted_ids)} unique foundation names from {bundesland}")
            
            # Log skipped names
            skipped_count = len(names) - len(unique_names)
            if skipped_count > 0:
                logger.info(f"Skipped {skipped_count} duplicate foundation names")
            
        except FileNotFoundError:
            logger.error(f"Input file not found: {input_file}")

        except Exception as e:
            logger.error(f"Error processing file: {str(e)}")
