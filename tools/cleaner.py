import os
from logger_config import logger

class Cleaner:
    def __init__(self, search_dir, rerank_dir, extract_dir):
        self.search_dir = search_dir
        self.rerank_dir = rerank_dir
        self.extract_dir = extract_dir
        logger.info("Initialized Cleaner with directories: search=%s, rerank=%s, extract=%s", 
                   search_dir, rerank_dir, extract_dir)

    def clean_all(self):
        """Clean all results directories"""
        logger.info("Cleaning search results...")
        self._clean_directory(self.search_dir)
        
        logger.info("Cleaning rerank results...")
        self._clean_directory(self.rerank_dir)
        
        logger.info("Cleaning extract results...")
        self._clean_directory(self.extract_dir)

    def _clean_directory(self, directory):
        """Removes all but latest JSON file for each search in the given directory"""
        if not os.path.exists(directory):
            logger.warning("Results directory '%s' does not exist", directory)
            return

        for query_dir in os.listdir(directory):
            dir_path = os.path.join(directory, query_dir)
            if not os.path.isdir(dir_path):
                continue

            # Get all JSON files and their timestamps
            json_files = [f for f in os.listdir(dir_path) if f.endswith('.json')]
            if not json_files:
                continue

            # Sort files by timestamp (newest first)
            json_files.sort(reverse=True)
            
            # Keep the first (newest) file, remove the rest
            files_to_remove = json_files[1:]
            if files_to_remove:
                logger.info("Cleaning directory for: %s", query_dir)
                logger.info("Keeping: %s", json_files[0])
                for file in files_to_remove:
                    file_path = os.path.join(dir_path, file)
                    try:
                        os.remove(file_path)
                        logger.info("Removed: %s", file)
                    except Exception as e:
                        logger.error("Error removing %s: %s", file, str(e)) 