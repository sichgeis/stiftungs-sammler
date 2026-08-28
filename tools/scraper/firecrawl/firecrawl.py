from firecrawl import FirecrawlApp
import os
from logger_config import logger

class FirecrawlScraper:
    def __init__(self, link, api_key=None):
        self.link = link
        self.api_key = api_key or os.getenv('FIRECRAWL_API_KEY')
        if not self.api_key:
            raise ValueError("FIRECRAWL_API_KEY not found in environment variables")
        self.app = FirecrawlApp(api_key=self.api_key)

    def scrape(self):
        """
        This function scrapes content from a webpage using the Firecrawl API.
        
        Returns:
            A tuple containing (content, title) where content is the extracted text
            and title is the page title. Returns empty strings if scraping fails.
        """
        try:
            # Scrape the URL using Firecrawl with markdown format
            result = self.app.scrape_url(
                self.link, 
                params={'formats': ['markdown']}
            )

            if isinstance(result, dict):
                content = result.get('content', '')
                title = result.get('title', '')
            else:
                content = result
                title = ''  # Firecrawl might not always return a title

            return content, title

        except Exception as e:
            logger.error("Error! : " + str(e))
            return "", "" 