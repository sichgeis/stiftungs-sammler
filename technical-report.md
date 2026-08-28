# Technical Report: Core Capabilities and Pipeline Architecture of Stiftungs-Sammler

## Overview

Stiftungs-Sammler is a robust, multi-stage data processing pipeline designed to transform a large, unstructured list of foundation names into a comprehensive, structured database of foundation fact sheets. The system leverages advanced web search, scraping, natural language processing, and summarization technologies, integrating parallelization and error handling to process thousands of foundations efficiently. This report details the technical implementation and architecture of each pipeline stage, serving as a foundation for technical blog posts or documentation.

---

## Pipeline Stages and Technical Details

### 1. Foundation Name Import
- **Input:** CSV file (~12,500 foundation names)
- **Process:**
  - The `read-names` command uses the `NameReader` class (`tools/read_names.py`) to read and normalize names.
  - Names are cleaned (ASCII conversion, removal of non-alphanumeric characters, whitespace normalization) for key-friendly storage.
  - Duplicates are filtered out before insertion.
  - Each name is stored with metadata (original name, ASCII version, source filename as `bundesland`, timestamp).
  - MongoDB is used as the persistent backend, with unique indexes to ensure data integrity.
  - **Environment:** Requires `MONGODB_URI`, `MONGO_INITDB_ROOT_USERNAME`, `MONGO_INITDB_ROOT_PASSWORD`.
- **Output:** MongoDB collection `foundation_names` with normalized and display-friendly names.

### 2. Web Search
- **Input:** Foundation names from MongoDB.
- **Process:**
  - The `search` command is handled by the `Searcher` class (`tools/searcher.py`).
  - For each foundation, two searches are performed using the Serper Google Search API: a standard and a project-specific search.
  - API credentials (`SERPER_API_KEY`) and search parameters (language, country, number of results) are configurable via environment.
  - Parallelization is achieved using Python’s `ThreadPoolExecutor` for efficient batch processing.
  - Results are filtered for validity (title, URL, snippet) and deduplicated.
  - Robust error handling and rate limiting are implemented to manage API constraints and failures.
- **Output:** Raw search results (URLs and snippets) stored in MongoDB (`search_results`).

### 3. Result Reranking
- **Input:** Raw search results from MongoDB.
- **Process:**
  - The `rerank` command is managed by the `Reranker` class (`tools/rerank.py`).
  - OpenAI (via Azure OpenAI Service) is used to evaluate and prioritize search results for each foundation.
  - The reranking process filters out irrelevant or low-quality results and ranks them by estimated information value.
  - Only the most relevant URLs are retained for downstream processing.
  - Logging and statistics are maintained for rerank coverage and quality.
- **Output:** Prioritized list of URLs stored in MongoDB for each foundation.

### 4. Content Extraction
- **Input:** Reranked URLs from MongoDB.
- **Process:**
  - The `extract` command is managed by the `Extractor` class (`tools/extractor.py`).
  - Multiple scraping backends are supported:
    - HTML: `BeautifulSoupScraper`, `FirecrawlScraper` (Firecrawl API), `TavilyExtract` (Tavily API)
    - PDF: `PyMuPDFScraper`
  - The system selects the appropriate scraper based on URL/file type.
  - Scraping includes retry logic, exponential backoff, and caching of previously extracted content.
  - Extracted content is validated (minimum length, format checks) and cleaned.
  - Parallel processing is used for efficiency, and results are stored with metadata (source URL, status, title).
  - **Environment:** Requires API keys for Firecrawl (`FIRECRAWL_API_KEY`) and Tavily (`TAVILY_API_KEY`) if used.
- **Output:** Raw text content stored in MongoDB (`extract_results`).

### 5. Token Counting and Optimization
- **Input:** Extracted raw content from MongoDB.
- **Process:**
  - The `count-tokens` command is handled by the `TokenCounter` class (`tools/token_counter.py`).
  - Uses the `tiktoken` library (GPT-4 encoding) to count tokens in all extracted documents.
  - Generates token distribution statistics, cumulative cost charts, and percentile data.
  - Identifies optimal cutoff thresholds to balance context length and information content for downstream AI tasks.
  - Results are exported as JSON summaries for further analysis.
- **Output:** Token statistics and optimized content selection, stored as files and in MongoDB.

### 6. Content Compression
- **Input:** Extracted raw text content from MongoDB.
- **Process:**
  - The `compressor` module (`tools/compressor/Compressor.py`, `content_processor.py`, `batch_manager.py`) uses Azure OpenAI Batch API and the `o3-mini` model.
  - Batches multiple foundation requests for efficient processing (configurable batch size).
  - Compresses raw text content into concise summaries (~2,000 tokens) with minimal information loss.
  - Handles batch job creation, submission, polling, error handling, and result integration.
  - Stores both generic and project-specific compressed summaries in MongoDB.
  - **Environment:** Requires `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION`, and `AZURE_OPENAI_DEPLOYMENT_NAME`.
- **Output:** Compressed generic and project summaries for each foundation in MongoDB.

### 7. Content Summarization
- **Input:** Compressed summaries for each foundation.
- **Process:**
  - The `summarize` module (`tools/summarizer.py`) uses the `o4-mini` model via Azure OpenAI to create structured fact sheets.
  - Both generic and project summaries are injected into the summarization prompt (~2,000 tokens each).
  - The system extracts key information according to a predefined fact sheet schema (e.g., foundation name, summary, legal form, etc.).
  - Output is validated for completeness and quality, and structured as standardized JSON.
  - Fact sheets are stored in MongoDB for downstream use or export.
- **Output:** Structured foundation fact sheets in MongoDB.

---

## Technologies and Integrations
- **Database:** MongoDB (with authentication and indexed collections for performance and integrity)
- **Web Search:** Serper Google Search API (configurable, with rate limiting)
- **Web Scraping:** BeautifulSoup, Firecrawl API, Tavily API, PyMuPDF (for PDFs)
- **NLP/AI:** Azure OpenAI Service (models: o3-mini, o4-mini; batch and standard endpoints)
- **Tokenization:** tiktoken (GPT-4 compatible encoding)
- **Parallelization:** ThreadPoolExecutor, batch job management
- **Error Handling:** Extensive logging, retry logic, exponential backoff, duplicate and failure detection
- **Configuration:** Environment variables for all external services and credentials

---

## Environment and Configuration Requirements
- MongoDB credentials and URI
- Serper, Firecrawl, Tavily API keys (as required)
- Azure OpenAI Service credentials and deployment configuration
- All configuration is managed via environment variables and `.env` files for security and flexibility

---

## Summary

Stiftungs-Sammler’s core capability is the automated, scalable transformation of unstructured foundation name lists into a rich, structured database of foundation fact sheets. The pipeline combines robust data engineering, web automation, and state-of-the-art AI summarization, designed for extensibility and reliability across large-scale datasets. Each stage is modular, parallelized, and instrumented for monitoring and error recovery, making the system suitable for both research and production environments.

---

*This technical report provides the background and process description required to create a comprehensive technical blog post about Stiftungs-Sammler.*
