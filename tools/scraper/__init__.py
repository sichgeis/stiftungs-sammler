
from .beautiful_soup.beautiful_soup import BeautifulSoupScraper
from .pymupdf.pymupdf import PyMuPDFScraper
from .tavily_extract.tavily_extract import TavilyExtract
from .scraper import Scraper
from .firecrawl.firecrawl import FirecrawlScraper

__all__ = [
    "BeautifulSoupScraper",
    "PyMuPDFScraper",
    "TavilyExtract",
    "FirecrawlScraper"
    "Scraper",
]