import os
import time
from dotenv import load_dotenv
import argparse
from tools import Searcher, Reranker, Extractor, Cleaner, TokenCounter, Summarizer, NameReader, Transformer
from tools.compressor import Compressor
from logger_config import logger

# Load environment variables from .env file
load_dotenv()

# Configuration constants
SEARCH_SEARXNG_URL = os.getenv('SEARCH_SEARXNG_URL', "http://localhost:8081")
SEARCH_LANGUAGE = os.getenv('SEARCH_LANGUAGE', "de")
SEARCH_ENGINES = os.getenv('SEARCH_ENGINES', "google,bing")
SEARCH_RESULTS_DIR = os.getenv('SEARCH_RESULTS_DIR', "results/search")
SEARCH_CSV_FILENAME = os.getenv('SEARCH_CSV_FILENAME', "names.csv")
FOUNDATION_NAMES = os.getenv('FOUNDATION_NAMES', "names.csv")
SEARCH_SLEEP_DURATION = int(os.getenv('SEARCH_SLEEP_DURATION', "2"))
RERANK_RESULTS_DIR = os.getenv('RERANK_RESULTS_DIR', "results/rerank")
RERANK_MODEL = os.getenv('RERANK_MODEL', "llama3.2")
EXTRACT_RESULTS_DIR = os.getenv('EXTRACT_RESULTS_DIR', "results/extract")
SUMMARY_RESULTS_DIR = os.getenv('SUMMARY_RESULTS_DIR', "results/summary")
SUMMARY_MODEL = os.getenv('SUMMARY_MODEL', "o4-mini")
COMPRESSION_MODEL = os.getenv('COMPRESSION_MODEL', "o4-mini")
TRANSFORM_MODEL = os.getenv('TRANSFORM_MODEL', "o4-mini")
MONGODB_URI = os.getenv('MONGODB_URI', "mongodb://localhost:27017/")

def search_command(args):
    """Handle the search command with optional missing-only flag"""
    logger.info("Starting search command%s", " (missing-only)" if args.missing_only else "")
    searcher = Searcher()
    searcher.process_search(SEARCH_SLEEP_DURATION, missing_only=args.missing_only)

def clean_command(args):
    """Handle the clean subcommand - removes all but latest JSON file for each search"""
    logger.info("Starting clean command")
    cleaner = Cleaner(SEARCH_RESULTS_DIR, RERANK_RESULTS_DIR, EXTRACT_RESULTS_DIR)
    cleaner.clean_all()

def rerank_command(args):
    """Handle the rerank command with optional missing-only flag"""
    logger.info("Starting rerank command%s", " (missing-only)" if args.missing_only else "")
    reranker = Reranker(model=RERANK_MODEL)
    reranker.process_all_search_results(missing_only=args.missing_only)

def extract_command(args):
    """Handle the extract subcommand - extracts text content from URLs in rerank results"""
    logger.info("Starting extract command%s", " (missing-only)" if args.missing_only else "")
    extractor = Extractor()
    extractor.process_all(missing_only=args.missing_only)

def count_tokens_command(args):
    """Handle the count-tokens subcommand - counts tokens in extracted text"""
    logger.info("Starting token counting")
    counter = TokenCounter(EXTRACT_RESULTS_DIR)
    counter.process_all()

def summarize_command(args):
    """Handle the summarize subcommand - creates fact sheets from extracted text using OpenAI"""
    batch_size = args.batch_size if hasattr(args, 'batch_size') else None
    batch_info = ""
    if args.missing_only:
        batch_info += " (missing-only)"
    if batch_size:
        batch_info += f" (batch-size: {batch_size})"
    logger.info(f"Starting summarize command{batch_info}")
    summarizer = Summarizer(model=SUMMARY_MODEL)
    summarizer.process_all(missing_only=args.missing_only, batch_size=batch_size)

def read_names_command(args):
    """Handle the read-names command - reads foundation names from file into MongoDB"""
    input_file = args.input_file if hasattr(args, 'input_file') and args.input_file else FOUNDATION_NAMES
    logger.info(f"Starting read-names command with file: {input_file}")
    reader = NameReader()
    reader.process_file(input_file)

def compress_command(args):
    """Handle the compress command - creates project summaries from extracted text using OpenAI"""
    logger.info("Starting compress command%s", " (missing-only)" if args.missing_only else "")
    compressor = Compressor(model=COMPRESSION_MODEL)
    compressor.process_all(missing_only=args.missing_only)

def batch_create_command(args):
    """Handle the batch-create command - creates a new batch job"""
    batch_size = args.batch_size if hasattr(args, 'batch_size') else None
    logger.info(f"Starting batch-create command with batch size: {batch_size or 'default'}")
    compressor = Compressor(model=COMPRESSION_MODEL, batch_size=batch_size)
    batch_id = compressor.create_batch_job(missing_only=True, limit=batch_size)
    if batch_id:
        logger.info(f"Created batch job: {batch_id}")
        print(f"\nBatch job created successfully. Batch ID: {batch_id}\n")
        print(f"Use this to submit the batch job:  task batch-submit BATCH_ID={batch_id} BATCH_SIZE={batch_size}")
    else:
        logger.error("Failed to create batch job")

def batch_submit_command(args):
    """Handle the batch-submit command - submits a batch job to Azure OpenAI"""
    if not args.batch_id:
        logger.error("No batch ID provided")
        return
    
    batch_size = args.batch_size if hasattr(args, 'batch_size') and args.batch_size is not None else None
    batch_size_info = f" with batch size: {batch_size}" if batch_size else ""
    logger.info(f"Starting batch-submit command for batch ID: {args.batch_id}{batch_size_info}")
    
    compressor = Compressor(model=COMPRESSION_MODEL, batch_size=batch_size)
    response = compressor.submit_batch_job(args.batch_id)
    
    if response:
        logger.info(f"Successfully submitted batch job {args.batch_id} to Azure OpenAI")
        print(f"\nBatch job {args.batch_id} submitted successfully.")
        print(f"Use this to check status:  task batch-status BATCH_ID={args.batch_id}\n")
    else:
        logger.error(f"Failed to submit batch job {args.batch_id}")

def batch_status_command(args):
    """Handle the batch-status command - checks the status of a batch job"""
    batch_id = args.batch_id
    if not batch_id:
        logger.error("No batch ID provided")
        return
    
    logger.info(f"Checking status of batch job: {batch_id}")
    compressor = Compressor(model=COMPRESSION_MODEL)
    
    # Check the batch status
    response = compressor.check_batch_status(batch_id)
    
    if not response:
        logger.error(f"Failed to get status for batch job {batch_id}")
        return
    
    # Print the status
    logger.info(f"Batch job {batch_id} status: {response.status}")
    
    # If the batch is completed, ask if they want to process it
    if response.status == "completed":
        logger.info(f"Batch job {batch_id} is completed. You can process it with: python main.py batch-process {batch_id}")

def batch_status_all_command(args):
    """Handle the batch-status-all command - checks the status of all batch jobs"""
    logger.info("Checking status of all batch jobs")
    compressor = Compressor(model=COMPRESSION_MODEL)
    
    # Check all batch statuses
    results = compressor.check_all_batch_status()
    
    if not results:
        logger.info("No batch jobs found or all checks failed")
        return
    
    # Print a summary of all batch jobs
    logger.info(f"Found {len(results)} batch jobs:")
    
    # Group by status for a better overview
    status_groups = {}
    for batch_id, info in results.items():
        status = info.get("status", "unknown")
        if status not in status_groups:
            status_groups[status] = []
        status_groups[status].append((batch_id, info))
    
    # Print summary by status
    for status, jobs in status_groups.items():
        logger.info(f"\n{status.upper()} jobs ({len(jobs)}):\n{'-' * 40}")
        for batch_id, info in jobs:
            created_at = info.get("created_at", "unknown")
            azure_status = info.get("azure_status", "N/A")
            total = info.get("total_items", 0)
            completed = info.get("completed_items", 0)
            logger.info(f"Batch ID: {batch_id}")
            logger.info(f"  Created: {created_at}")
            logger.info(f"  Status: {status} (Azure: {azure_status})")
            logger.info(f"  Progress: {completed}/{total} items")
            logger.info(f"  {'-' * 30}")

def batch_process_command(args):
    """Handle the batch-process command - processes a completed batch job"""
    batch_id = args.batch_id
    logger.info(f"Processing batch job: {batch_id}")
    
    compressor = Compressor(model=COMPRESSION_MODEL)
    
    # Process the batch job
    success_count = compressor.process_completed_batch(batch_id)
    
    if success_count > 0:
        logger.info(f"Successfully processed {success_count} items from batch job {batch_id}")
    else:
        logger.warning(f"Failed to process any items from batch job {batch_id}")


def batch_process_all_command(args):
    """Handle the batch-process-all command - processes all batch jobs that are ready for processing"""
    logger.info("Processing all ready batch jobs")
    
    compressor = Compressor(model=COMPRESSION_MODEL)
    
    # Process all ready batch jobs
    results = compressor.process_all_ready_batches()
    
    if results:
        total_processed = sum(1 for batch_id, result in results.items() if result.get("success"))
        logger.info(f"Successfully processed {total_processed} out of {len(results)} ready batch jobs")
    else:
        logger.info("No ready batch jobs found to process")


def transform_command(args):
    """Handle the transform command - transforms foundation data into semantic search data"""
    logger.info("Starting transform command%s", " (missing-only)" if args.missing_only else "")
    transformer = Transformer(model=TRANSFORM_MODEL)
    transformer.process_all(missing_only=args.missing_only)

def setup_argparse():
    """Setup argument parser with subcommands"""
    parser = argparse.ArgumentParser(
        description='Search tool with multiple functions'
    )
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    # Clean command
    subparsers.add_parser('clean', help='Remove all but latest JSON file for each search')

    # Search command
    search_parser = subparsers.add_parser('search', help='Search using SearXNG')
    search_parser.add_argument('--missing-only', action='store_true', help='Only search for names without existing results')

    # Rerank command
    rerank_parser = subparsers.add_parser('rerank', help='Rerank search results using local LLM')
    rerank_parser.add_argument('--missing-only', action='store_true', help='Only rerank search results without existing rerank results')

    # Extract command
    extract_parser = subparsers.add_parser('extract', help='Extract text from URLs using BeautifulSoup')
    extract_parser.add_argument('--missing-only', action='store_true', help='Only extract from rerank results without existing extraction results')

    # Count tokens command
    subparsers.add_parser('count-tokens', help='Count tokens in extracted text files')
    
    # Summarize command
    summarize_parser = subparsers.add_parser('summarize', help='Create fact sheets from extracted content using OpenAI')
    summarize_parser.add_argument('--missing-only', action='store_true', help='Only summarize extracted results without existing summaries')
    summarize_parser.add_argument('--batch-size', type=int, help='Maximum number of foundations to process in this run')

    # Read names command
    read_names_parser = subparsers.add_parser('read-names', help='Read foundation names from file into MongoDB')
    read_names_parser.add_argument('input_file', nargs='?', default=None, help='Path to the input file containing foundation names (defaults to FOUNDATION_NAMES env var)')
    
    # Compress command
    compress_parser = subparsers.add_parser('compress', help='Create project summaries from extracted content using OpenAI')
    compress_parser.add_argument('--missing-only', action='store_true', help='Only compress extracted results without existing project summaries')
    
    # Batch create command
    batch_create_parser = subparsers.add_parser('batch-create', help='Create a new batch job (without submitting it)')
    batch_create_parser.add_argument('--batch-size', type=int, help='Maximum number of foundations to include in the batch')
    
    # Batch submit command
    batch_submit_parser = subparsers.add_parser('batch-submit', help='Submit a batch job to Azure OpenAI')
    batch_submit_parser.add_argument('batch_id', help='ID of the batch job to submit')
    batch_submit_parser.add_argument('--batch-size', type=int, help='Number of items to process in this batch submission (default: process all pending items)')
    
    # Batch status command
    batch_status_parser = subparsers.add_parser('batch-status', help='Check the status of a batch job')
    batch_status_parser.add_argument('batch_id', help='ID of the batch job to check')
    
    # Batch status all command
    subparsers.add_parser('batch-status-all', help='Check the status of all batch jobs')
    
    # Batch process command
    batch_process_parser = subparsers.add_parser('batch-process', help='Process a completed batch job')
    batch_process_parser.add_argument('batch_id', help='ID of the batch job to process')
    
    # Batch process all command
    subparsers.add_parser('batch-process-all', help='Process all batch jobs that are ready for processing')
    
    # Transform command
    transform_parser = subparsers.add_parser('transform', help='Transform foundation data into semantic search data using OpenAI')
    transform_parser.add_argument('--missing-only', action='store_true', help='Only transform foundations without existing search data')

    return parser

def main():
    parser = setup_argparse()
    args = parser.parse_args()

    logger.info("Starting stiftungs-sammler with command: %s", args.command if args.command else "no command")

    if args.command == 'search':
        search_command(args)
    elif args.command == 'clean':
        clean_command(args)
    elif args.command == 'rerank':
        rerank_command(args)
    elif args.command == 'extract':
        extract_command(args)
    elif args.command == 'count-tokens':
        count_tokens_command(args)
    elif args.command == 'summarize':
        summarize_command(args)
    elif args.command == 'read-names':
        read_names_command(args)
    elif args.command == 'compress':
        compress_command(args)
    elif args.command == 'batch-create':
        batch_create_command(args)
    elif args.command == 'batch-submit':
        batch_submit_command(args)
    elif args.command == 'batch-status':
        batch_status_command(args)
    elif args.command == 'batch-status-all':
        batch_status_all_command(args)
    elif args.command == 'batch-process':
        batch_process_command(args)
    elif args.command == 'batch-process-all':
        batch_process_all_command(args)
    elif args.command == 'transform':
        transform_command(args)
    elif not args.command:
        parser.print_help()
        logger.warning("No command specified")
    else:
        logger.error("Unknown command: %s", args.command)
        parser.print_help()

    logger.info("Finished execution")

if __name__ == "__main__":
    main()