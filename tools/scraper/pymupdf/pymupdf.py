import os
import requests
import tempfile
import logging
from urllib.parse import urlparse
from langchain_community.document_loaders import PyMuPDFLoader
from tenacity import retry, stop_after_attempt, wait_exponential


# Configure logging
logger = logging.getLogger(__name__)

class PyMuPDFScraper:

    def __init__(self, link, session=None):
        """
        Initialize the scraper with a link and an optional session.

        Args:
          link (str): The URL or local file path of the PDF document.
          session (requests.Session, optional): An optional session for making HTTP requests.
        """
        self.link = link
        self.session = session
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'de-DE,de;q=0.9,en;q=0.8',
            'Connection': 'keep-alive',
        }

    def is_url(self) -> bool:
        """
        Check if the provided `link` is a valid URL.

        Returns:
          bool: True if the link is a valid URL, False otherwise.
        """
        try:
            result = urlparse(self.link)
            return all([result.scheme, result.netloc])  # Check for valid scheme and network location
        except Exception:
            return False

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def _download_pdf(self, url: str) -> str:
        """
        Download PDF from URL with retry logic.
        
        Args:
            url (str): URL to download PDF from
            
        Returns:
            str: Path to temporary file containing the PDF
        """
        response = requests.get(url, timeout=10, stream=True, headers=self.headers)
        response.raise_for_status()

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
        for chunk in response.iter_content(chunk_size=8192):
            temp_file.write(chunk)
        temp_file.close()
        return temp_file.name

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        reraise=True
    )
    def _load_pdf(self, file_path: str) -> tuple[str, str]:
        """
        Load PDF file with retry logic and extract text from each page.
        
        Args:
            file_path (str): Path to PDF file
            
        Returns:
            tuple[str, str]: Tuple of concatenated text from all pages and title
        """
        loader = PyMuPDFLoader(file_path)
        doc = loader.load()
        
        title = ''
        text = ''
        
        if doc and len(doc) > 0:
            title = doc[0].metadata.get('title', '')
            # Extract text from each page and concatenate
            text = '\n\n'.join(page.page_content for page in doc)
            
        return text, title

    def scrape(self) -> tuple[str, str]:
        """
        The `scrape` function uses PyMuPDFLoader to load a document from the provided link (either URL or local file),
        extracts text from each page, and returns the concatenated text content and title. 
        It includes retry logic for both downloading and loading the PDF.

        Returns:
          tuple[str, str]: A tuple containing (document_text, document_title)
        """
        try:
            temp_filename = None
            if self.is_url():
                temp_filename = self._download_pdf(self.link)
                file_to_load = temp_filename
            else:
                file_to_load = self.link

            text, title = self._load_pdf(file_to_load)

            if temp_filename:
                os.remove(temp_filename)

            return text, title

        except Exception as e:
            logger.error(f"Error processing PDF: {self.link} - {str(e)}")
            return "", ""
